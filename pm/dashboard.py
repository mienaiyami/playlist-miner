"""Dashboard: data/dashboard.html, a self-contained page about the library.

Tabs: Overview (summary, tag health, recent changes), Explore (a sound map of
every song next to a searchable song table with similar songs), Stats (styles,
moods, tempo, keys, eras, ratings, storage, playlists) and Reports (links to
every report and doc). The page is the template pm/dashboard.html with the data
injected as JSON; it needs no server and makes no network requests.

The sound map is a t-SNE of the songs' combined EffNet + CLAP embeddings,
computed with torch and stored in the database (table map_xy). New songs are
placed at the average position of their nearest mapped neighbours, so the map
stays stable; it is recomputed only when over 10 % of songs are unmapped or on
`mine dashboard --remap`.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import recommend, storage
from .build import MANIFEST, leaf, load
from .common import APP, DATA, LIBRARY, OUT, PL_BASE, REPORTS, db, host, kv_get, mark_output

TEMPLATE = Path(__file__).with_name("dashboard.html")
PAGE = DATA / "dashboard.html"
MAP_VERSION = 1
MOOD_COLS = ["happy", "sad", "relaxed", "aggressive", "party"]


# ------------------------------------------------------------------ sound map


def tsne(X: np.ndarray, perplexity: float = 30.0, iters: int = 750, seed: int = 7) -> np.ndarray:
    """Exact t-SNE (van der Maaten 2008) in torch: fine for a few thousand songs.
    X should be PCA-projected (columns in order of variance)."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    x = torch.tensor(X, dtype=torch.float32, device=dev)
    n = x.shape[0]
    d = torch.cdist(x, x).pow(2)
    d.fill_diagonal_(float("inf"))
    # Per-point bandwidth by bisection so each row's entropy matches the perplexity.
    target = float(np.log(perplexity))
    lo = torch.full((n, 1), 1e-20, device=dev)
    hi = torch.full((n, 1), 1e20, device=dev)
    beta = torch.ones((n, 1), device=dev)
    for _ in range(64):
        p = torch.exp(-d * beta)
        s = p.sum(1, keepdim=True).clamp_min(1e-12)
        h = torch.log(s) + beta * (torch.nan_to_num(d * p, posinf=0.0).sum(1, keepdim=True)) / s
        too_flat = h > target  # entropy too high: narrow the kernel
        lo = torch.where(too_flat, beta, lo)
        hi = torch.where(too_flat, hi, beta)
        beta = torch.where(hi >= 1e19, beta * 2, (lo + hi) / 2)
    p = torch.exp(-d * beta)
    p = p / p.sum(1, keepdim=True)
    P = ((p + p.T) / (2 * n)).clamp_min(1e-12)
    # Start from the first two principal components (deterministic, small). X comes
    # from build.pca, so those are its first two columns; no torch SVD needed (the
    # trimmed GPU build has no cuSOLVER).
    Y = x[:, :2] - x[:, :2].mean(0)
    Y = Y / Y.std() * 1e-4
    vel = torch.zeros_like(Y)
    gains = torch.ones_like(Y)
    lr = max(n / 12 / 4, 50.0)
    for it in range(iters):
        exag = 12.0 if it < 250 else 1.0
        mom = 0.5 if it < 250 else 0.8
        num = 1.0 / (1.0 + torch.cdist(Y, Y).pow(2))
        num.fill_diagonal_(0.0)
        Q = (num / num.sum()).clamp_min(1e-12)
        pq = (exag * P - Q) * num
        grad = 4.0 * (pq.sum(1, keepdim=True) * Y - pq @ Y)
        same = torch.sign(grad) == torch.sign(vel)
        gains = torch.where(same, gains * 0.8, gains + 0.2).clamp_min(0.01)
        vel = mom * vel - lr * gains * grad
        Y = Y + vel
        Y = Y - Y.mean(0)
    return Y.cpu().numpy()


def sound_map(lib, con, remap: bool = False) -> np.ndarray:
    """(n, 2) map positions for the library's songs, reusing stored ones."""
    con.execute("CREATE TABLE IF NOT EXISTS map_xy (track_id INTEGER PRIMARY KEY, x REAL, y REAL, version INTEGER)")
    stored = {r[0]: (r[1], r[2]) for r in con.execute("SELECT track_id, x, y FROM map_xy WHERE version = ?", (MAP_VERSION,))}
    have = np.array([tid in stored for tid in lib.ids])
    if remap or not len(have) or have.mean() < 0.9:
        print(f"dashboard: computing the sound map for {lib.n} songs (t-SNE, about a minute)...", flush=True)
        from .build import pca

        Y = tsne(pca(lib.E, 50))
        Y = (Y - Y.mean(0)) / (np.abs(Y).max() + 1e-9)  # roughly -1..1
        con.execute("DELETE FROM map_xy")
        con.executemany("INSERT INTO map_xy VALUES (?, ?, ?, ?)",
                        [(tid, float(a), float(b), MAP_VERSION) for tid, (a, b) in zip(lib.ids, Y)])
        con.commit()
        return Y
    Y = np.array([stored.get(tid, (np.nan, np.nan)) for tid in lib.ids], dtype=np.float32)
    missing = np.where(~have)[0]
    if len(missing):
        # New songs sit at the average position of their 5 nearest mapped songs.
        placed = np.where(have)[0]
        sims = lib.E[missing] @ lib.E[placed].T
        nn = np.argsort(-sims, axis=1)[:, :5]
        rng = np.random.default_rng(1)
        Y[missing] = Y[placed][nn].mean(1) + rng.normal(0, 0.004, (len(missing), 2))
        con.executemany("INSERT OR REPLACE INTO map_xy VALUES (?, ?, ?, ?)",
                        [(lib.ids[i], float(Y[i, 0]), float(Y[i, 1]), MAP_VERSION) for i in missing])
        con.commit()
        print(f"dashboard: placed {len(missing)} new songs on the sound map", flush=True)
    return Y


# ------------------------------------------------------------------ data


def _camelot(key: str, scale: str) -> str:
    from .build import _camelot as cam

    c = cam((key, scale))
    return f"{c[0]}{'B' if c[1] == 'major' else 'A'}" if c else ""


def _playlists(lib, con) -> list[dict]:
    """Every playlist this tool wrote, with its songs as indices into the
    dashboard's song arrays (in playlist order) and what it was built from."""
    from . import settings as S

    vibes = S.load()["vibes"]
    by_path = {r["path"]: r["id"] for r in con.execute("SELECT id, path FROM tracks")}
    m = json.loads(MANIFEST.read_text("utf-8")) if MANIFEST.exists() else {}
    out = []
    for group, files in m.items():
        for f in files:
            p = OUT / f
            if not p.exists():
                continue
            name = p.stem[2:] if p.stem.startswith("~ ") else p.stem
            idx, missing = [], 0
            for line in p.read_text("utf-8").splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                try:
                    rel = Path(os.path.normpath(PL_BASE / line.strip().replace("\\", "/"))).relative_to(LIBRARY).as_posix()
                except ValueError:
                    missing += 1
                    continue
                i = lib.canon.get(by_path.get(rel, -1))
                if i is None:
                    missing += 1
                else:
                    idx.append(i)
            family, _, rest = name.partition(" - ")
            v = vibes.get(rest) if family == "Vibe" else None
            about = ""
            if isinstance(v, str):
                about = f'Matched to "{v}"'
            elif isinstance(v, dict):
                about = (f"Your songs rated {v.get('min_rating', 8)}+ by {', '.join(v.get('seeds', []))}, plus the songs that fit them"
                         + (f'; steered by "{v["text"]}"' if v.get("text") else ""))
            out.append(dict(name=name, family=family if rest else "", auto=p.stem.startswith("~ "), songs=len(idx) + missing,
                            missing=missing, idx=idx, about=about, group=group, modified=int(p.stat().st_mtime)))
    return sorted(out, key=lambda x: (not x["auto"], x["family"], x["name"].lower()))


def _reports() -> list[dict]:
    """Report pages and docs, linked relative to data/dashboard.html."""
    out = []
    def add(path: Path, title: str, kind: str, rel: str):
        if path.exists():
            out.append(dict(title=title, kind=kind, href=rel, modified=int(path.stat().st_mtime)))
    add(DATA / "recommendations.html", "Try these: songs to get", "report", "recommendations.html")
    for p in sorted(REPORTS.glob("*.html"), key=lambda p: p.name.lower()):
        title = {"build.html": "Playlists (latest build)", "storage.html": "Storage: FLAC to MP3 candidates"}.get(p.name)
        if not title:
            title = p.stem.replace("crowd - ", "Crowd: ").replace("recommendations - ", "Try these: ")
        add(p, title, "report", f"reports/{p.name}")
    add(APP / "README.md", "README: setup and commands", "doc", "../README.md")
    add(APP / "docs" / "how-it-works.md", "How it works: methods and measurements", "doc", "../docs/how-it-works.md")
    add(APP / "settings.toml", "settings.toml: what gets built", "doc", "../settings.toml")
    for p in APP.glob("NOTES*.md"):
        add(p, "Local notes", "doc", f"../{p.name}")
    return out


def gather(remap: bool = False) -> dict:
    con = db()
    lib = load(con)
    Y = sound_map(lib, con, remap)
    rows = {r["id"]: r for r in con.execute("SELECT id, path, album, sig, duration FROM tracks")}

    # Songs, column-wise (compact JSON).
    g_arg = lib.G.argmax(1)
    styles = [leaf(lib.styles[s]) for s in g_arg]
    parents = [lib.styles[s].split("---")[0] for s in g_arg]
    f = lib.f
    energy = (f["danceable"] + f["party"] + f["aggressive"]) / 3
    moods = np.stack([np.nan_to_num(f[c]) for c in MOOD_COLS], 1)
    mood = [MOOD_COLS[j] if moods[i, j] >= 0.5 else "" for i, j in enumerate(moods.argmax(1))]
    # Songs analysed in windows: main style per window, and how much the sound changes
    # (1 - mean similarity between its windows; the library median was ~0.13).
    win = [[] for _ in range(lib.n)]
    change = [-1.0] * lib.n
    for i, W in lib.Cw.items():
        P = W @ W.T
        change[i] = round(float(1 - P[np.triu_indices(len(W), 1)].mean()), 3)
        if i in lib.Gw and lib.Gw[i].shape[1] == len(lib.styles):
            win[i] = [leaf(lib.styles[int(g.argmax())]) for g in lib.Gw[i]]
    sims = lib.E @ lib.E.T
    np.fill_diagonal(sims, -1)
    nn = np.argsort(-sims, axis=1)[:, :10]
    songs = dict(
        artist=lib.artist, lead=lib.lead, title=lib.title,
        album=[rows[t]["album"] or "" for t in lib.ids],
        path=[rows[t]["path"] for t in lib.ids],
        fmt=[Path(rows[t]["path"]).suffix.lower().lstrip(".") for t in lib.ids],
        dur=[int(rows[t]["duration"] or 0) for t in lib.ids],
        mtime=[int(rows[t]["sig"].split(":")[1]) if rows[t]["sig"] else 0 for t in lib.ids],
        year=[y or 0 for y in lib.year],
        rating=[0 if np.isnan(r) else int(r) for r in lib.rating],
        plays=[int(p) for p in lib.plays],
        bpm=[int(round(b)) if b == b else 0 for b in f["bpm"]],
        key=[_camelot(k, s) for k, s in lib.keys],
        style=styles, parent=parents, mood=mood,
        energy=[round(float(e), 3) for e in np.nan_to_num(energy)],
        valence=[round(float(v), 3) for v in np.nan_to_num(f["happy"] - f["sad"])],
        x=[round(float(v), 4) for v in Y[:, 0]], y=[round(float(v), 4) for v in Y[:, 1]],
        nn=nn.tolist(), win=win, change=change,
    )

    # Library totals and tag health (all files, including flac/mp3 copies).
    q = lambda sql, *a: con.execute(sql, a).fetchone()[0]
    files = q("SELECT COUNT(*) FROM tracks")
    fmts = Counter()
    sizes = Counter()
    for r in rows.values():
        e = Path(r["path"]).suffix.lower().lstrip(".")
        fmts[e] += 1
        sizes[e] += int(r["sig"].split(":")[0]) if r["sig"] else 0
    health = [
        dict(label="Analysed (tempo, key, EffNet)", have=q("SELECT COUNT(*) FROM features WHERE ok = 1"), of=files,
             note=f"{q('SELECT COUNT(*) FROM features WHERE ok = 0')} could not be read"),
        dict(label="Analysed (CLAP, MAEST)", have=q("SELECT COUNT(*) FROM features WHERE clap IS NOT NULL"), of=files),
        dict(label="MusicBrainz recording ID", have=q("SELECT COUNT(*) FROM tracks WHERE mbid != ''"), of=files,
             note="exact matching; add with Picard"),
        dict(label="ISRC", have=q("SELECT COUNT(*) FROM tracks WHERE isrc != ''"), of=files),
        dict(label="Year", have=q("SELECT COUNT(*) FROM tracks WHERE year IS NOT NULL"), of=files),
        dict(label="Rated (RATING tag)", have=q("SELECT COUNT(*) FROM tracks WHERE rating IS NOT NULL"), of=files,
             note="unrated means not rated yet"),
        dict(label="MusicBrainz genre tags", have=q("SELECT COUNT(DISTINCT track_id) FROM tags WHERE tag != ''"), of=files),
    ]
    st = storage.flac_items(con)
    store = recommend.load_store()
    top_recs = sorted(store.values(), key=recommend.score, reverse=True)[:12]
    playlists = _playlists(lib, con)
    in_auto = {i for pl in playlists if pl["auto"] for i in pl["idx"]}
    return dict(
        generated=int(time.time()),
        last_build=kv_get(con, "last_build", None),
        summary=dict(songs=lib.n, files=files, copies=files - lib.n, hours=round(sum(songs["dur"]) / 3600, 1),
                     bytes=sum(sizes.values()), artists=len({lib.akey(i) for i in range(lib.n) if lib.lead[i]}),
                     played=int((lib.plays > 0).sum()), listens=int(lib.plays.sum())),
        formats=[dict(fmt=k, files=fmts[k], bytes=sizes[k]) for k, _ in fmts.most_common()],
        health=health,
        storage=dict(measured=len(st), groups=[dict(group=g, files=sum(1 for i in st if i["group"] == g),
                                                    saves=sum(i["saves"] for i in st if i["group"] == g))
                                               for g in storage.GROUPS],
                     verdicts=dict(Counter(i["verdict"] for i in st))),
        playlists=playlists,
        auto_entries=len(in_auto),
        recs=dict(count=len(store), top=[dict(artist=e["artist"], title=e["title"], mbid=e["mbid"],
                                              why=", ".join(sorted(e["sources"]))) for e in top_recs]),
        reports=_reports(),
        folder=dict(playlists=host(OUT)),
        songs=songs,
    )


def build_page(remap: bool = False, mark: bool = True) -> Path:
    """Write data/dashboard.html. mark: make it the page -b opens (off when a build calls it)."""
    data = gather(remap)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text("utf-8").replace("/*__DATA__*/{}", blob)
    PAGE.write_text(html, encoding="utf-8")
    print(f"dashboard: {data['summary']['songs']} songs, {len(data['playlists'])} playlists, "
          f"{len(data['reports'])} reports -> {host(PAGE)}  ({PAGE.stat().st_size // 1024} KB)")
    if mark:
        mark_output(PAGE, PAGE)
    return PAGE
