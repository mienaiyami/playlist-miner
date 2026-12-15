"""Generate playlists from the local database.

Families (file name prefix):
  Sound  - every song, grouped by how it sounds (clusters of audio embeddings)
  Style  - Discogs styles predicted from audio, backed by MusicBrainz tags
  Mood   - happy / sad / relaxed / aggressive / party / acoustic / instrumental / danceable
  Vibe   - mood-theme tags (dreamy, dark, epic, ...)
  Tempo  - workout, wind down, focus
  Era    - decades from the date tag
  You    - from ListenBrainz plays: on repeat, hidden gems, forgotten favourites
  Radio  - songs that sound like your most played songs

Every playlist is ordered for flow: each next song is the closest in sound,
tempo and key to the previous one, and an artist rarely plays twice in a row.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import DATA, FORMAT_RANK, ArtistNames, LIBRARY, OUT, PL_BASE, REPORTS, SLASH, artist_key, db, host, kv_get, kv_set, mark_output, norm, safe_name, text_key

MANIFEST = DATA / "generated.json"
# Marks playlists that `build` refills every run. Remove it from a file name to keep that playlist as it is.
AUTO_PREFIX = "~ "
MOODS = {  # feature column -> playlist name
    "happy": "Happy", "sad": "Sad", "relaxed": "Relaxed", "aggressive": "Aggressive",
    "party": "Party", "acoustic": "Acoustic", "instrumental": "Instrumental", "danceable": "Danceable",
}
# Mood-theme labels that describe use in media rather than how music feels, or repeat a Mood.
THEME_SKIP = {"advertising", "corporate", "commercial", "documentary", "trailer", "background", "movie", "film",
              "game", "children", "sport", "fast", "slow", "happy", "sad", "party", "relaxing", "holiday", "fun", "funny",
              "christmas", "drama"}
# Styles the audio model over-predicts; only trusted when MusicBrainz tags agree.
NEEDS_TAG = {"K-pop"}
SCALARS = ["bpm", "key_strength", "loudness", "danceable", "instrumental", "happy", "sad", "relaxed",
           "aggressive", "party", "acoustic", "electronic", "approachability", "engagement"]


# ------------------------------------------------------------------ data


@dataclass
class Lib:
    ids: list[int]
    paths: list[str]
    artist: list[str]
    title: list[str]
    year: list
    keys: list[tuple[str, str]]
    E: np.ndarray  # similarity space: EffNet + CLAP embeddings, L2-normalised
    G: np.ndarray  # Discogs style scores (MAEST when available, else EffNet)
    T: np.ndarray  # mood-theme scores
    f: dict[str, np.ndarray]  # scalar features
    styles: list[str]
    themes: list[str]
    C: np.ndarray | None = None  # CLAP audio embeddings (zeros where missing), for text search
    tags: list[dict] = field(default_factory=list)
    plays: np.ndarray | None = None
    rating: np.ndarray | None = None  # user's RATING 1-10, NaN when not rated
    last: np.ndarray | None = None
    credits: list[list[str]] = field(default_factory=list)  # ARTISTS tag per song ([] when missing)
    lead: list[str] = field(default_factory=list)  # lead artist per song (ArtistNames)
    names: ArtistNames | None = None
    dur: np.ndarray | None = None  # seconds
    Cw: dict = field(default_factory=dict)  # song index -> (windows, 512) CLAP per window, when analysed
    Gw: dict = field(default_factory=dict)  # song index -> (windows, styles) MAEST per window
    windowed: bool = False  # [build] use_windows: C/G are window averages and text matches use the windows

    @property
    def n(self):
        return len(self.ids)

    def akey(self, i):
        """The song's lead artist as a key: "Gorillaz ft Popcaan" and
        "Gorillaz; De La Soul" are both Gorillaz (caps, flow, grouping)."""
        return norm(self.lead[i]) if self.lead else artist_key(self.artist[i])


def load(con=None, for_playlists: bool = False) -> Lib:
    """The analysed library, one copy per song. for_playlists: leave out files
    longer than [build] skip_longer_than (hour-long mixes)."""
    con = con or db()
    from . import settings as S
    from .deep import ensure_columns

    bcfg = S.load()["build"]
    ensure_columns(con)
    rows = con.execute("SELECT t.*, f.*, f.genre AS genre_vec FROM tracks t JOIN features f ON f.track_id = t.id WHERE f.ok = 1").fetchall()
    if for_playlists and bcfg["skip_longer_than"]:
        rows = [r for r in rows if (r["duration"] or 0) <= bcfg["skip_longer_than"]]
    # Keep one copy per song (flac beats mp3).
    best = {}
    for r in rows:
        k = r["mbid"] or text_key(r["artist"], r["title"])
        rank = FORMAT_RANK.get(Path(r["path"]).suffix.lower(), 9)
        if k not in best or rank < best[k][0]:
            best[k] = (rank, r)
    rows = [r for _, r in best.values()]
    rows, dupes = _drop_same_audio(rows)
    for k, (rank, r) in list(best.items()):
        if r["id"] in dupes:
            best[k] = (rank, dupes[r["id"]])  # copies' plays and tags go to the kept song
    E = np.stack([np.frombuffer(r["emb"], np.float16) for r in rows]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    C = np.stack([np.frombuffer(r["clap"], np.float16) if r["clap"] else np.zeros(512, np.float16) for r in rows]).astype(np.float32)
    # Optional windows across the song ([analysis] windows); used when [build] use_windows is on.
    Cw = {i: np.frombuffer(r["clap_w"], np.float16).astype(np.float32).reshape(r["windows"], -1)
          for i, r in enumerate(rows) if r["clap_w"] and r["windows"]}
    Gw = {i: np.frombuffer(r["maest_w"], np.float16).astype(np.float32).reshape(r["windows"], -1)
          for i, r in enumerate(rows) if r["maest_w"] and r["windows"]}
    windowed = bool(bcfg["use_windows"]) and bool(Cw)
    if windowed:
        for i, W in Cw.items():  # the song's sound: average of its windows instead of the middle alone
            m = W.mean(0)
            C[i] = m / (np.linalg.norm(m) + 1e-9)
    has_clap = np.linalg.norm(C, axis=1) > 0
    # Similarity uses both embeddings equally (EffNet: timbre/production, CLAP: broader character).
    X = np.hstack([E * np.sqrt(0.5), C * np.sqrt(0.5)])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    use_maest = all(r["maest"] for r in rows)
    styles = kv_get(con, "maest_styles", []) if use_maest else kv_get(con, "styles", [])
    G = np.stack([np.frombuffer(r["maest"] if use_maest else r["genre_vec"], np.float16) for r in rows]).astype(np.float32)
    if windowed and use_maest:
        for i, W in Gw.items():
            G[i] = W.mean(0)
    lib = Lib(
        ids=[r["id"] for r in rows], paths=[r["path"] for r in rows],
        artist=[r["artist"] or "" for r in rows], title=[r["title"] or "" for r in rows],
        year=[r["year"] for r in rows], keys=[(r["key"] or "", r["scale"] or "") for r in rows], E=X, G=G,
        T=np.stack([np.frombuffer(r["themes"], np.float16) for r in rows]).astype(np.float32),
        f={c: np.array([r[c] if r[c] is not None else np.nan for r in rows], dtype=np.float32) for c in SCALARS},
        styles=styles, themes=kv_get(con, "themes", []), C=C if has_clap.any() else None,
    )
    lib.dur = np.array([r["duration"] or 0 for r in rows], dtype=np.float32)
    lib.Cw, lib.Gw, lib.windowed = Cw, Gw, windowed
    # Lead artists, from Picard's ARTISTS tag where present, else from the credit text.
    every = con.execute("SELECT artist, artists FROM tracks").fetchall()
    lib.names = ArtistNames([r["artist"] for r in every], [a for r in every if r["artists"] for a in json.loads(r["artists"])])
    lib.credits = [json.loads(r["artists"]) if r["artists"] else [] for r in rows]
    lib.lead = [lib.names.lead(a, c) for a, c in zip(lib.artist, lib.credits)]
    # Map every copy of a song (e.g. an mp3 twin) onto the kept copy.
    pos = {tid: i for i, tid in enumerate(lib.ids)}
    canon = {}
    for r in con.execute("SELECT id, artist, title, mbid FROM tracks"):
        k = r["mbid"] or text_key(r["artist"], r["title"])
        if k in best:
            canon[r["id"]] = pos[best[k][1]["id"]]
    lib.canon = canon  # every track id (incl. flac/mp3 twins) -> index of the copy used
    # Tags: the song's own MusicBrainz tags plus its artist's tags gathered across the library.
    own = [defaultdict(float) for _ in rows]
    by_artist = defaultdict(lambda: defaultdict(float))
    for r in con.execute("SELECT track_id, tag, weight, source FROM tags WHERE tag != ''"):
        i = canon.get(r["track_id"])
        if i is None:
            continue
        target = by_artist[lib.akey(i)] if r["source"] == "mb-artist" else own[i]
        target[r["tag"]] = max(target[r["tag"]], r["weight"])
    for i in range(lib.n):
        d = dict(by_artist.get(lib.akey(i), {}))
        for t, w in own[i].items():
            d[t] = max(d.get(t, 0), w)
        lib.tags.append(d)
    plays, last = np.zeros(lib.n), np.zeros(lib.n)
    for r in con.execute("SELECT track_id, count, last_ts FROM listens"):
        i = canon.get(r["track_id"])
        if i is not None:
            plays[i] += r["count"]
            last[i] = max(last[i], r["last_ts"])
    lib.plays, lib.last = plays, last
    lib.rating = np.array([r["rating"] if r["rating"] is not None else np.nan for r in rows], dtype=np.float32)
    return lib


def _drop_same_audio(rows):
    """Drop copies the tags don't reveal, e.g. one song with the artist written
    in romaji and in Japanese: same title, same length and very similar audio.
    Returns the kept rows and {dropped id: kept row}."""
    from .common import title_key

    groups = defaultdict(list)
    for r in rows:
        groups[title_key(r["title"] or "")].append(r)
    drop = {}
    for g in groups.values():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda r: FORMAT_RANK.get(Path(r["path"]).suffix.lower(), 9))
        vec = [np.frombuffer(r["emb"], np.float16).astype(np.float32) for r in g]
        vec = [v / (np.linalg.norm(v) + 1e-9) for v in vec]
        for j in range(1, len(g)):
            for k in range(j):
                # Different releases/encodes shift the analysed segment a little, so the
                # audio match is loose (0.93) but the length must agree within 3 s.
                same_len = abs((g[j]["duration"] or 0) - (g[k]["duration"] or 0)) <= 3
                if g[k]["id"] not in drop and same_len and float(vec[j] @ vec[k]) >= 0.93:
                    drop[g[j]["id"]] = g[k]
                    break
    return [r for r in rows if r["id"] not in drop], drop


# ------------------------------------------------------------------ maths helpers


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=float(np.nanmean(x)))
    return (x - x.mean()) / (x.std() + 1e-9)


def pca(X: np.ndarray, dims: int) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:dims].T


def kmeans(X: np.ndarray, k: int, iters: int = 60, seed: int = 7) -> np.ndarray:
    """k-means++ with a few restarts; returns a cluster label per row."""
    best, best_inertia = None, np.inf
    sq = (X ** 2).sum(1)
    for run in range(4):
        rng = np.random.default_rng(seed + run)
        C = [X[rng.integers(len(X))]]
        d2 = ((X - C[0]) ** 2).sum(1)
        for _ in range(k - 1):
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
            d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
        C = np.array(C)
        for _ in range(iters):
            dist = sq[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]
            lab = dist.argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = dist[np.arange(len(X)), lab].sum()
        if inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


def kmeans_from(X: np.ndarray, init: np.ndarray, k: int, iters: int = 30, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """k-means started from earlier centroids (plus k-means++ picks if k grew),
    so clusters keep their identity between builds. Returns labels, centroids."""
    rng = np.random.default_rng(seed)
    C = [c for c in init]
    d2 = np.min([((X - c) ** 2).sum(1) for c in C], axis=0)
    while len(C) < k:
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    sq = (X ** 2).sum(1)
    for _ in range(iters):
        lab = (sq[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(len(C))])
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


_MAJOR = ["B", "F#", "C#", "G#", "D#", "A#", "F", "C", "G", "D", "A", "E"]  # Camelot 1B..12B
_MINOR = ["G#", "D#", "A#", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"]  # Camelot 1A..12A
_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def _camelot(k):
    key, scale = k
    key = _ENHARMONIC.get(key, key)
    table = _MAJOR if scale == "major" else _MINOR if scale == "minor" else None
    return (table.index(key) + 1, scale) if table and key in table else None


def _key_dist(a, b) -> float:
    ca, cb = _camelot(a), _camelot(b)
    if not ca or not cb:
        return 0.5
    steps = min((ca[0] - cb[0]) % 12, (cb[0] - ca[0]) % 12)
    if ca[1] == cb[1]:
        return min(steps, 3) / 3
    return 0.15 if steps == 0 else min(1.0, 0.4 + steps / 3)


def _tempo_dist(a: float, b: float) -> float:
    if not a or not b or math.isnan(a) or math.isnan(b):
        return 0.5
    d = min(abs(a - b), abs(2 * a - b), abs(a - 2 * b)) / max(a, b)
    return min(d / 0.25, 1.0)


def _transition_costs(lib: Lib, idx: list[int], bonus: dict | None) -> np.ndarray:
    """Cost of playing song b right after song a, for every pair (symmetric).

    sound (1 - cosine of the embeddings) + tempo (half/double-time aware) +
    key (Camelot wheel) + loudness jump, minus a bonus for pairs that are known
    to go together (e.g. adjacent in public playlists).
    """
    X = lib.E[idx]
    D = 1 - X @ X.T
    bpm = np.nan_to_num(lib.f["bpm"][idx], nan=0.0)
    a, b = bpm[:, None], bpm[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.minimum(np.minimum(np.abs(a - b), np.abs(2 * a - b)), np.abs(a - 2 * b)) / np.maximum(a, b)
    t = np.where((a > 0) & (b > 0), np.minimum(t / 0.25, 1.0), 0.5)
    cam = [_camelot(lib.keys[i]) for i in idx]
    num = np.array([c[0] if c else -1 for c in cam])
    major = np.array([c[1] == "major" if c else False for c in cam])
    known = num > 0
    steps = np.abs(num[:, None] - num[None, :]) % 12
    steps = np.minimum(steps, 12 - steps)
    k = np.where(major[:, None] == major[None, :], np.minimum(steps, 3) / 3,
                 np.where(steps == 0, 0.15, np.minimum(1.0, 0.4 + steps / 3)))
    k = np.where(known[:, None] & known[None, :], k, 0.5)
    loud = np.nan_to_num(lib.f["loudness"][idx], nan=float(np.nanmean(lib.f["loudness"])))
    lj = np.minimum(np.abs(loud[:, None] - loud[None, :]) / 6.0, 1.0)
    D = D + 0.12 * t + 0.06 * k + 0.05 * lj
    if bonus:
        pos = {g: n for n, g in enumerate(idx)}
        for (g1, g2), c in bonus.items():
            if g1 in pos and g2 in pos:
                D[pos[g1], pos[g2]] -= 0.06 * min(c, 3)
                D[pos[g2], pos[g1]] -= 0.06 * min(c, 3)
    return np.maximum(D, 0.0)


def _two_opt(C: np.ndarray, order: list[int], fixed_start: bool, budget: float = 3.0) -> list[int]:
    """Reverse stretches of the chain while that lowers the total transition cost."""
    o = np.array(order)
    n = len(o)
    deadline = time.time() + budget
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for i in range(0 if not fixed_start else 1, n - 2):
            # Reversing o[i..k] swaps edges (o[i-1], o[i]) and (o[k], o[k+1]).
            ks = np.arange(i + 1, n)
            left = o[i - 1] if i > 0 else None
            before = (C[left, o[i]] if left is not None else 0.0) + np.where(ks + 1 < n, C[o[ks], o[np.minimum(ks + 1, n - 1)]], 0.0)
            after = (C[left, o[ks]] if left is not None else 0.0) + np.where(ks + 1 < n, C[o[i], o[np.minimum(ks + 1, n - 1)]], 0.0)
            gain = before - after
            j = int(np.argmax(gain))
            if gain[j] > 1e-9:
                k = ks[j]
                o[i : k + 1] = o[i : k + 1][::-1]
                improved = True
            if time.time() > deadline:
                break
    return o.tolist()


def flow_order(lib: Lib, idx: list[int], start: int | None = None, bonus: dict | None = None) -> list[int]:
    """Order songs so each flows into the next.

    Cost = transition cost + 0.35 when both songs are by the same artist. A
    greedy nearest-neighbour chain is built on it, then 2-opt reverses stretches
    while the total of cost^1.5 drops (one big jump weighs more than several
    small ones). Measured against greedy alone on 7 playlists: lower mean,
    95th-percentile and worst transition in all, and no same-artist neighbours.
    """
    idx = list(dict.fromkeys(int(i) for i in idx))
    if len(idx) <= 2:
        return idx
    artists = [lib.akey(i) for i in idx]
    same = np.array([[a == b for b in artists] for a in artists], dtype=float)
    C = _transition_costs(lib, idx, bonus) + 0.35 * same
    n = len(idx)
    sim = lib.E[idx] @ lib.E[idx].T
    cur = idx.index(start) if start in idx else int(sim.sum(1).argmax())  # most typical song first
    order, left = [cur], np.ones(n, bool)
    left[cur] = False
    while left.any():
        cand = np.where(left)[0]
        nxt = int(cand[np.argmin(C[cur, cand])])
        order.append(nxt)
        left[nxt] = False
        cur = nxt
    order = _two_opt(C ** 1.5, order, fixed_start=start in idx)
    order = _split_artist_runs(order, artists, C)
    return [idx[j] for j in order]


def _split_artist_runs(order: list[int], artists: list[str], C: np.ndarray) -> list[int]:
    """Move the second song of any same-artist pair to the cheapest place where
    it touches neither neighbour's artist. The cost penalty makes pairs rare;
    this removes the rest whenever any such place exists."""
    order = list(order)
    for _ in range(len(order)):
        k = next((k for k in range(len(order) - 1) if artists[order[k]] == artists[order[k + 1]]), None)
        if k is None:
            break
        song = order.pop(k + 1)
        best, best_cost = None, np.inf
        for pos in range(1, len(order) + 1):
            prev, nxt = order[pos - 1], order[pos] if pos < len(order) else None
            if artists[prev] == artists[song] or (nxt is not None and artists[nxt] == artists[song]):
                continue
            cost = C[prev, song] + (C[song, nxt] - C[prev, nxt] if nxt is not None else 0.0)
            if cost < best_cost:
                best, best_cost = pos, cost
        if best is None:  # one artist dominates: no place left, keep it where it was
            order.insert(k + 1, song)
            break
        order.insert(best, song)
    return order


def cap_artists(lib: Lib, idx, per_artist: int) -> list[int]:
    seen, out = Counter(), []
    for i in idx:
        a = lib.akey(i)
        if seen[a] < per_artist:
            seen[a] += 1
            out.append(int(i))
    return out


def leaf(style: str) -> str:
    return style.split("---")[-1]


def top_artists(lib: Lib, idx, k: int = 2) -> list[str]:
    c = Counter(lib.lead[i] for i in idx if lib.lead[i])
    return [a for a, _ in c.most_common(k)]


# ------------------------------------------------------------------ generators


@dataclass
class Playlist:
    name: str
    idx: list[int]
    note: str = ""
    start: int | None = None
    bonus: dict | None = None  # {(song, song): count} pairs that go well together


def gen_sound(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """Cluster every song by sound, so the whole library is covered.

    `groups` clusters (settings.toml). Starts from the previous build's clusters
    (kept in the database) when their number matches, so groups and names stay
    stable; new songs join the nearest group. Each playlist keeps the songs most
    typical of its group (outliers more than 1 standard deviation below the
    group's mean similarity are left out), at most max_songs.
    """
    prev = kv_get(db(), "sound_clusters", None)
    prev_items = prev["items"] if prev and prev.get("dim") == lib.E.shape[1] else []
    k = max(2, int(cfg["groups"]))
    if len(prev_items) == k:
        init = np.array([it["c"] for it in prev_items], dtype=np.float32)
        lab, _ = kmeans_from(lib.E, init, k)
    else:
        lab = kmeans(pca(lib.E, 48), k)
    # Fold tiny clusters into the nearest bigger one.
    C = np.array([lib.E[lab == j].mean(0) if (lab == j).any() else np.zeros(lib.E.shape[1]) for j in range(k)])
    sizes = np.bincount(lab, minlength=k)
    for j in np.where((sizes > 0) & (sizes < 8))[0]:
        sims = C @ C[j]
        sims[sizes < 8] = -9
        lab[lab == j] = int(sims.argmax())
    mood_cols = ["sad", "happy", "relaxed", "aggressive", "party", "instrumental", "acoustic"]
    mood_z = {c: zscore(lib.f[c]) for c in mood_cols}
    out, names, state = [], Counter(), []
    for j in np.unique(lab):
        idx = [int(i) for i in np.where(lab == j)[0]]
        centre = lib.E[idx].mean(0)
        old = prev_items[j] if j < len(prev_items) else None
        old_c = np.array(old["c"], dtype=np.float32) if old else None
        # Keep last build's name while the group is still about the same music.
        if old and float(centre @ old_c / (np.linalg.norm(centre) * np.linalg.norm(old_c) + 1e-9)) >= 0.9 and not names[old["name"]]:
            name = old["name"]
        else:
            g = lib.G[idx].mean(0)
            top = [leaf(lib.styles[s]) for s in g.argsort()[::-1][:6]]
            top = list(dict.fromkeys(t for t in top if t not in NEEDS_TAG))[:2]
            mood = max(mood_cols, key=lambda c: mood_z[c][idx].mean())
            tag = f" ({mood})" if mood_z[mood][idx].mean() > 0.6 else ""
            name = f"Sound - {' + '.join(top)}{tag}"
            if names[name]:
                name += f" - {top_artists(lib, idx, 1)[0] if top_artists(lib, idx, 1) else len(names)}"
        names[name] += 1
        state.append({"name": name, "c": [round(float(x), 4) for x in centre]})
        sim = lib.E[idx] @ (centre / (np.linalg.norm(centre) + 1e-9))
        floor = sim.mean() - sim.std()
        typical = [idx[j] for j in np.argsort(-sim) if sim[j] >= floor]
        out.append(Playlist(name, cap_artists(lib, typical, 8)[:max_songs], note=", ".join(top_artists(lib, idx, 3))))
    lib.sound_state = {"dim": int(lib.E.shape[1]), "items": state}
    return out


def gen_styles(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """Discogs styles (MAEST, else EffNet) with MusicBrainz tags as a second opinion.
    A song counts when the style is in its top 3 with score >= 0.15 (or its tags
    name the style). Biggest styles first, leaving out umbrella styles covering
    more than max_share of the library (the Sound groups cover those), labels in
    `skip`, and styles that mostly repeat a bigger one (max_overlap)."""
    by_leaf = defaultdict(list)  # styles sharing a leaf name under different parents are merged
    for s, name in enumerate(lib.styles):
        by_leaf[leaf(name)].append(s)
    top3 = np.argsort(-lib.G, axis=1)[:, :3]
    members = {}
    for lf, cols in by_leaf.items():
        score = lib.G[:, cols].max(1)
        nlf = norm(lf)
        tagged = {i for i in range(lib.n) if lib.tags[i].get(nlf, 0) >= 1 and score[i] >= 0.05}
        if lf in NEEDS_TAG:
            sel = tagged
        else:
            sel = set(np.where(np.isin(top3, cols).any(1) & (score >= 0.15))[0].tolist())
            # MusicBrainz tags agree with the style: include even if the audio model was less sure.
            sel |= tagged
        if lf in cfg["skip"] or len(sel) > cfg["max_share"] * lib.n:
            continue
        if len(sel) >= cfg["min_songs"]:
            members[lf] = sorted(sel, key=lambda i: -score[i])
    out, kept = [], []
    for lf in sorted(members, key=lambda lf: -len(members[lf])):
        if len(out) >= cfg["max"]:
            break
        s = set(members[lf])
        if any(len(s & k) / min(len(s), len(k)) >= cfg["max_overlap"] for k in kept):
            continue
        kept.append(s)
        out.append(Playlist(f"Style - {lf}", cap_artists(lib, members[lf], 8)[:max_songs]))
    return out


def energy_score(lib: Lib) -> np.ndarray:
    f = lib.f
    return zscore(zscore(f["danceable"]) + zscore(f["party"]) + zscore(f["aggressive"])
                  + zscore(f["engagement"]) + zscore(f["loudness"]))


def gen_moods(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """Songs above both 0.6 and the library's 88th percentile for a mood
    (energetic: combined energy z-score >= 1), strongest first."""
    out = []
    for mood in cfg["moods"]:
        if mood == "energetic":
            v = energy_score(lib)
            n_ok = int((v >= 1.0).sum())
        elif mood in MOODS:
            v = np.nan_to_num(lib.f[mood])
            n_ok = int((v >= max(0.6, float(np.quantile(v, 0.88)))).sum())
        else:
            print(f"build: unknown mood '{mood}' in settings.toml (skipped)")
            continue
        idx = cap_artists(lib, np.argsort(-v)[:n_ok], 6)[:max_songs]
        if len(idx) >= 15:
            out.append(Playlist(f"Mood - {mood.title()}", idx))
    return out


_clap = None


def clap_text(texts: list[str]) -> np.ndarray:
    global _clap
    if _clap is None:
        from .deep import Clap

        _clap = Clap()
    return _clap.text(texts)


def text_scores(lib: Lib, query: str) -> np.ndarray:
    """How well each song matches a description (CLAP), as z-scores over the library.

    With use_windows, a song analysed in windows scores what at least 60 % of
    its windows reach (3 of 5): it has to fit most of the way through, so a
    quiet intro doesn't make a loud song "Sleep" and one drop doesn't make a
    calm song "Hype"."""
    t = clap_text([query])[0]
    s = lib.C @ t
    s[np.linalg.norm(lib.C, axis=1) == 0] = s.min()
    z = zscore(s)
    if lib.windowed:
        mu, sd = s.mean(), s.std() + 1e-9
        for i, W in lib.Cw.items():
            wz = np.sort((W @ t - mu) / sd)
            z[i] = wz[-int(np.ceil(0.6 * len(wz)))]
    return z


def seed_songs(lib: Lib, seeds: list[str], min_rating: float) -> list[int]:
    """Songs for a seed vibe: "Artist - Title" picks one song; a plain name picks
    every song with that artist credited (features included) rated min_rating+."""
    out = []
    for s in seeds:
        if " - " in s:
            i = find_seed(lib, s)
            if i is not None:
                out.append(i)
            continue
        k = norm(s)
        out += [i for i in range(lib.n) if lib.rating[i] >= min_rating and (
            any(norm(a) == k for a in lib.credits[i]) if lib.credits[i] else f" {k} " in f" {norm(lib.artist[i])} ")]
    return list(dict.fromkeys(out))


def seed_scores(lib: Lib, seeds: list[int], text: str = "") -> np.ndarray:
    """How well each song fits a set of seeds, as z-scores. Sound alone puts a
    mixed seed set next to polished pop, so four signals are blended:
    sound (mean of the three closest seeds), the seeds' average style profile,
    shared MusicBrainz tags (songs without tags count as average) and, when
    given, a CLAP match to a text description."""
    snd = zscore(np.sort(lib.E @ lib.E[seeds].T, axis=1)[:, -min(3, len(seeds)):].mean(1))
    g = lib.G / (np.linalg.norm(lib.G, axis=1, keepdims=True) + 1e-9)
    centre = g[seeds].mean(0)
    sty = zscore(g @ (centre / (np.linalg.norm(centre) + 1e-9)))
    want = Counter()
    for i in seeds:
        want.update(lib.tags[i])
    total = sum(want.values()) or 1.0
    aff = np.array([sum(want.get(t, 0) * w for t, w in d.items()) / (total * sum(d.values())) if d else np.nan
                    for d in lib.tags])
    tags = zscore(np.nan_to_num(aff, nan=np.nanmedian(aff) if np.isfinite(aff).any() else 0.0))
    if text and lib.C is not None:
        return zscore(0.4 * snd + 0.2 * sty + 0.15 * tags + 0.25 * text_scores(lib, text))
    return zscore(0.5 * snd + 0.3 * sty + 0.2 * tags)


def gen_vibes(lib: Lib, cfg: dict, max_songs: int, vibes: dict) -> list[Playlist]:
    """One playlist per entry in settings.toml [vibes].

    "Name" = "description": matched by CLAP; songs at least `threshold`
    standard deviations above average.
    [vibes."Name"] with seeds = [artists or "Artist - Title"]: those songs
    (artists: only ones rated min_rating+) plus the songs that fit them best as
    a group (seed_scores; optional `text` steers it), at least `threshold` (1.5)
    standard deviations above average. The seeds always stay in; songs rated
    1-4 never get in.
    """
    out = []
    for name, v in vibes.items():
        if isinstance(v, dict):
            seeds = seed_songs(lib, list(v.get("seeds", [])), float(v.get("min_rating", 8)))
            if not seeds:
                print(f"vibe {name}: no songs match the seeds (check names and min_rating)")
                continue
            z = seed_scores(lib, seeds, str(v.get("text", "")))
            z[np.nan_to_num(lib.rating, nan=10) <= 4] = -np.inf  # songs you rated 1-4: a real "no"
            own = set(seeds)
            near = [i for i in np.argsort(-z) if z[i] >= float(v.get("threshold", 1.5)) and i not in own]
            idx = (seeds + cap_artists(lib, near, int(v.get("per_artist", 3))))[:max_songs]
            out.append(Playlist(f"Vibe - {name}", idx, note=f"{len(seeds)} seeds; " + ", ".join(top_artists(lib, idx[len(seeds):], 3))))
            continue
        if lib.C is None:
            continue
        z = text_scores(lib, v)
        idx = cap_artists(lib, [i for i in np.argsort(-z) if z[i] >= cfg["threshold"]], 4)[:max_songs]
        if len(idx) >= cfg["min_songs"]:
            out.append(Playlist(f"Vibe - {name}", idx))
    if lib.C is None and not out:
        return gen_themes(lib)
    return out


def gen_themes(lib: Lib, max_lists: int = 16) -> list[Playlist]:
    """Fallback before the deep pass: MTG-Jamendo mood/theme labels."""
    cands = []
    for t, label in enumerate(lib.themes):
        if label in THEME_SKIP:
            continue
        z = zscore(lib.T[:, t])
        idx = cap_artists(lib, [i for i in np.argsort(-z) if z[i] >= 2.0], 5)[:150]
        if len(idx) >= 15:
            cands.append((float(z[idx].mean()), label, idx))
    cands.sort(key=lambda c: -c[0])
    return [Playlist(f"Vibe - {label.title()}", idx) for _, label, idx in cands[:max_lists]]


def gen_tempo(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """workout: high energy at 115-180 BPM (half/double aware); wind down: relaxed
    and acoustic, low energy; focus: instrumental and calm. Each keeps songs whose
    combined score is at least 1 standard deviation above the library's."""
    f = lib.f
    bpm = np.nan_to_num(f["bpm"], nan=100)
    beat = np.where(bpm < 90, bpm * 2, bpm)
    energy = energy_score(lib)
    calm = zscore(zscore(f["relaxed"]) + zscore(f["acoustic"]) - 0.5 * energy)
    focus = zscore(2 * zscore(f["instrumental"]) - zscore(f["aggressive"]) - 0.5 * zscore(f["sad"]))
    lists = {
        "workout": [i for i in np.argsort(-energy) if energy[i] >= 1.0 and 115 <= beat[i] <= 180],
        "wind down": [i for i in np.argsort(-calm) if calm[i] >= 1.0],
        "focus": [i for i in np.argsort(-focus) if focus[i] >= 1.0 and f["instrumental"][i] >= 0.6],
    }
    out = []
    for name in cfg["lists"]:
        if name not in lists:
            print(f"build: unknown tempo list '{name}' in settings.toml (skipped)")
            continue
        idx = cap_artists(lib, lists[name], 4)[:max_songs]
        if len(idx) >= 15:
            out.append(Playlist(f"Tempo - {name.title()}", idx))
    return out


def gen_eras(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """One per decade (date tag) with 15+ songs; the songs most typical of the
    decade's sound come first."""
    dec = defaultdict(list)
    for i, y in enumerate(lib.year):
        if y and 1900 < y < 2100:
            dec[y // 10 * 10].append(i)
    out = []
    for d, idx in sorted(dec.items()):
        if len(idx) < 15:
            continue
        centre = lib.E[idx].mean(0)
        idx = sorted(idx, key=lambda i: -float(lib.E[i] @ centre))
        out.append(Playlist(f"Era - {d}s", cap_artists(lib, idx, 6)[:max_songs]))
    return out


def radio(lib: Lib, seed: int, size: int, per_artist: int = 3) -> list[int]:
    """The songs most like the seed: mostly sound embedding, partly style profile.
    Only songs at least 1 standard deviation more similar than average, so a
    seed with few close matches gives a shorter list rather than filler."""
    g = lib.G / (np.linalg.norm(lib.G, axis=1, keepdims=True) + 1e-9)
    sim = zscore(0.75 * (lib.E @ lib.E[seed]) + 0.25 * (g @ g[seed]))
    order = [i for i in np.argsort(-sim) if i != seed and sim[i] >= 1.0]
    return [seed] + cap_artists(lib, order, per_artist)[: size - 1]


def gen_you(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """On repeat (played 3+ times), hidden gems (unplayed songs whose sound is at
    least 1 standard deviation closer than average to what you play) and
    forgotten favourites (played 4+ times, not in the last 45 days)."""
    if lib.plays is None or lib.plays.sum() == 0:
        return []
    out = []
    played = np.where(lib.plays > 0)[0]
    repeat = [int(i) for i in np.argsort(-lib.plays) if lib.plays[i] >= 3]
    if len(repeat) >= 10:
        out.append(Playlist("You - On Repeat", repeat[:max_songs]))
    w = np.log1p(lib.plays[played])
    taste = (lib.E[played] * w[:, None]).sum(0)
    taste /= np.linalg.norm(taste)
    unplayed = np.where(lib.plays == 0)[0]
    if len(unplayed):
        sim = zscore(lib.E[unplayed] @ taste)
        gems = [int(unplayed[j]) for j in np.argsort(-sim) if sim[j] >= 1.0]
        if len(gems) >= 15:
            out.append(Playlist("You - Hidden Gems", cap_artists(lib, gems, 3)[:max_songs]))
    cutoff = time.time() - 45 * 86400
    forgotten = [int(i) for i in np.argsort(-lib.plays) if lib.plays[i] >= 4 and lib.last[i] < cutoff]
    if len(forgotten) >= 10:
        out.append(Playlist("You - Forgotten Favourites", forgotten[:max_songs]))
    return out


def gen_radio(lib: Lib, cfg: dict, max_songs: int) -> list[Playlist]:
    """Songs that sound like each of your `count` most played songs (one per artist)."""
    if lib.plays is None or lib.plays.sum() == 0:
        return []
    out, used = [], set()
    for i in np.argsort(-lib.plays):
        if len(used) >= cfg["count"] or lib.plays[i] < 2:
            break
        if lib.akey(i) in used:
            continue
        used.add(lib.akey(i))
        out.append(Playlist(f"Radio - {lib.artist[i]} - {lib.title[i]}",
                            radio(lib, int(i), min(cfg["size"], max_songs)), start=int(i)))
    return out


# ------------------------------------------------------------------ output


def _rel(path: str) -> str:
    rel = os.path.relpath(LIBRARY / path, PL_BASE)
    return rel.replace(os.sep, SLASH)


def write_playlist(lib: Lib, pl: Playlist, auto: bool = False) -> str:
    idx = flow_order(lib, pl.idx, pl.start, pl.bonus)
    fname = (AUTO_PREFIX if auto else "") + safe_name(pl.name) + ".m3u8"
    # Plain list of paths: foobar2000 and Poweramp read titles from the files themselves.
    lines = [_rel(lib.paths[i]) for i in idx]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return fname


def record(group: str, files: list[str], replace: bool) -> None:
    """Remember files this tool wrote. With replace, delete this group's old files that were not rewritten."""
    m = json.loads(MANIFEST.read_text("utf-8")) if MANIFEST.exists() else {}
    old = set(m.get(group, []))
    if replace:
        for f in old - set(files):
            if (OUT / f).exists():
                (OUT / f).unlink()
        m[group] = sorted(set(files))
    else:
        m[group] = sorted(old | set(files))
    DATA.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=1, ensure_ascii=False), "utf-8")


def relink(moves: dict[str, str]) -> None:
    """Follow moved/converted files in the playlists of the output folder.

    Every .m3u8 in the output folder gets moved paths rewritten, including
    playlists you kept (prefix removed) or made from copies; their songs are
    never changed otherwise. Playlists this tool still owns (in the manifest)
    also lose entries whose file was deleted. Nothing outside the output
    folder is touched. `moves` maps old to new library paths ('/'-separated).
    """
    m = json.loads(MANIFEST.read_text("utf-8")) if MANIFEST.exists() else {}
    owned = {f for files in m.values() for f in files}
    fixed = dropped = 0
    for p in sorted(OUT.glob("*.m3u8")):
        fname = p.name
        lines, changed = [], False
        for line in p.read_text("utf-8").splitlines():
            if not line or line.startswith("#"):
                lines.append(line)
                continue
            try:
                lib_rel = Path(os.path.normpath(PL_BASE / line.replace("\\", "/"))).relative_to(LIBRARY).as_posix()
            except ValueError:  # a path outside the library (hand-made playlist): leave it
                lines.append(line)
                continue
            if lib_rel in moves:
                lines.append(_rel(moves[lib_rel]))
                fixed += 1
                changed = True
            elif fname in owned and not (LIBRARY / lib_rel).exists():
                dropped += 1
                changed = True
            else:
                lines.append(line)
        if changed:
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if fixed or dropped:
        print(f"relink: {fixed} moved entries updated, {dropped} entries for deleted files removed")


def build(dry_run: bool = False, only: list[str] | None = None) -> None:
    """Build the automatic playlists enabled in settings.toml.

    only: build just these families, enabled or not, once: files without the
    "~ " prefix that are never refilled (on demand). Otherwise the enabled
    families are built as "~ " files, replacing the previous build's.
    """
    from . import settings as S
    from .crowd import for_build as crowd_for_build  # local: crowd.py imports from this module

    cfg = S.load()
    b = cfg["build"]
    if only:
        bad = [f for f in only if f not in S.FAMILIES]
        if bad:
            print(f"build: unknown family {', '.join(bad)}; choose from {', '.join(S.FAMILIES)}")
            return
    lib = load(for_playlists=True)
    if lib.n < 50:
        print("build: not enough analysed songs yet; run `mine analyze` first")
        return
    max_songs = int(b["max_songs"])
    gens = {
        "vibe": lambda: gen_vibes(lib, b["vibe"], max_songs, cfg["vibes"]),
        "crowd": lambda: crowd_for_build(lib, b["crowd"]["themes"], max_songs),
        "sound": lambda: gen_sound(lib, b["sound"], max_songs),
        "style": lambda: gen_styles(lib, b["style"], max_songs),
        "mood": lambda: gen_moods(lib, b["mood"], max_songs),
        "tempo": lambda: gen_tempo(lib, b["tempo"], max_songs),
        "era": lambda: gen_eras(lib, b["era"], max_songs),
        "you": lambda: gen_you(lib, b["you"], max_songs),
        "radio": lambda: gen_radio(lib, b["radio"], max_songs),
    }
    families = only or [f for f in S.FAMILIES if b[f]["enabled"]]
    playlists, skipped, kept_sets = [], [], []
    for fam in families:  # vibes first: your own lists are never skipped for an automatic one
        for pl in gens[fam]():
            s = set(pl.idx)
            dup = next((k for k, ks in kept_sets if len(s & ks) / max(1, min(len(s), len(ks))) >= b["skip_overlap"]), None)
            if dup and fam != "vibe":
                skipped.append(f"{pl.name} (mostly the same songs as {dup})")
                continue
            kept_sets.append((pl.name, s))
            playlists.append(pl)
    covered, report, files = set(), [], []
    auto = not only
    for pl in playlists:
        covered |= set(pl.idx)
        report.append(f"{len(pl.idx):4}  {pl.name}" + (f"   [{pl.note}]" if pl.note else ""))
        if not dry_run:
            files.append(write_playlist(lib, pl, auto=auto))
    if skipped:
        report += ["", "Skipped (overlap with an earlier playlist):"] + [f"      {x}" for x in skipped]
    if not dry_run:
        if auto:
            record("build", files, replace=True)
            con = db()
            kv_set(con, "last_build", int(time.time()))
            if getattr(lib, "sound_state", None):
                kv_set(con, "sound_clusters", lib.sound_state)
            con.commit()
        else:
            record("ondemand", files, replace=False)
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "build.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    what = f"{', '.join(families)} (on demand, not refilled)" if only else f"{', '.join(families)}"
    print(f"\nbuild: {len(playlists)} playlists from {what}, {len(covered)}/{lib.n} songs covered"
          + ("" if dry_run else f" -> {host(OUT)}"))
    if not dry_run:
        from .html import Table, write_page

        page = write_page(REPORTS / "build.html", "Playlists", [
            f"{len(playlists)} playlists ({what}) covering {len(covered)} of {lib.n} songs, written to {host(OUT)}.",
            "Automatic files start with '~ ' and are refilled on every build; remove the prefix to keep one as it is. "
            "Families, sizes and vibes are set in settings.toml.",
        ], [Table("Playlists", ["Songs", "Family", "Playlist", "Top artists"],
                  [[len(pl.idx), pl.name.split(" - ", 1)[0], pl.name.split(" - ", 1)[-1], pl.note] for pl in playlists],
                  numeric={0})])
        print(f"report -> {host(page)}  (text: {host(REPORTS / 'build.txt')})")
        mark_output(REPORTS / "build.txt", page)
        if auto:  # keep the dashboard current with every full build
            from .dashboard import build_page

            build_page(mark=False)


def find_seed(lib: Lib, query: str) -> int | None:
    q = norm(query)
    best, best_score = None, 0.0
    for i in range(lib.n):
        hay = norm(f"{lib.artist[i]} {lib.title[i]}")
        if q == norm(lib.title[i]) or q == hay:
            score = 3.0
        elif q in hay:
            score = 2.0 + len(q) / (len(hay) + 1)
        else:
            words = q.split()
            score = sum(w in hay.split() for w in words) / max(len(words), 1)
        score += 0.001 * lib.plays[i]
        if score > best_score:
            best, best_score = i, score
    return best if best_score >= 0.6 else None


def radio_cmd(query: str, size: int | None) -> None:
    from .settings import load as load_settings

    size = size or load_settings()["build"]["radio"]["size"]
    lib = load(for_playlists=True)
    seed = find_seed(lib, query)
    if seed is None:
        print(f"radio: no song matches '{query}'")
        return
    pl = Playlist(f"Radio - {lib.artist[seed]} - {lib.title[seed]}", radio(lib, seed, size), start=seed)
    f = write_playlist(lib, pl)
    record("radio", [f], replace=False)
    print(f"radio: {len(pl.idx)} songs like '{lib.artist[seed]} - {lib.title[seed]}' -> {host(OUT / f)}")
    mark_output(OUT / f)


def find_cmd(queries: list[str], size: int) -> None:
    lib = load(for_playlists=True)
    if lib.C is None:
        print("find: run `mine deep` first (CLAP embeddings are missing)")
        return
    for query in queries:
        z = text_scores(lib, query)
        idx = cap_artists(lib, np.argsort(-z), 3)[:size]
        f = write_playlist(lib, Playlist(f"Find - {query}", idx))
        record("find", [f], replace=False)
        print(f"find: {len(idx)} songs for '{query}' -> {host(OUT / f)}")
        mark_output(OUT / f)
        for i in idx[:8]:
            print(f"   {z[i]:4.1f}  {lib.artist[i]} - {lib.title[i]}")


def stats() -> None:
    con = db()
    q = lambda s: con.execute(s).fetchone()[0]
    print(f"tracks:   {q('SELECT COUNT(*) FROM tracks')}")
    print(f"analysed: {q('SELECT COUNT(*) FROM features WHERE ok = 1')}   failed: {q('SELECT COUNT(*) FROM features WHERE ok = 0')}")
    print(f"tagged:   {q('SELECT COUNT(DISTINCT track_id) FROM tags WHERE tag != ' + chr(39) * 2)}")
    print(f"played:   {q('SELECT COUNT(*) FROM listens')}")
    from .deep import ensure_columns

    ensure_columns(con)
    print(f"deep:     {q('SELECT COUNT(*) FROM features WHERE clap IS NOT NULL')}   failed: {q('SELECT COUNT(*) FROM features WHERE deep_err IS NOT NULL')}")
    for r in con.execute("SELECT t.path, f.err FROM features f JOIN tracks t ON t.id = f.track_id WHERE f.ok = 0 LIMIT 10"):
        print(f"  failed: {r[0]}: {r[1]}")
