"""Theme playlists from public playlists (Deezer, ListenBrainz) plus the library's own evidence.

1. Fetch public playlists for the theme and match their tracks to the library
   (MusicBrainz ID, ISRC, then normalised artist + title).
2. Weigh each public playlist by its content, not its title: how much of it is
   shared with the other playlists (consensus) and how on-theme its matched
   songs are (CLAP fit to the theme text, theme tags). Off-topic playlists that
   only share a search keyword count for little.
3. Score every song in the library on several signals:
   votes (weighted playlist appearances, bonus near the top of a playlist) +
   theme tags (MusicBrainz tags or MAEST styles naming the theme) +
   CLAP fit to the theme text + the user's RATING (bonus only when rated high;
   unrated is neutral).
4. Keep songs with real evidence, drop sound outliers, cap per artist, and fill
   up to --size best-first, stopping where scores get weak.
5. Order for flow, with a bonus for pairs that sit next to each other in public
   playlists. Songs the public playlists share that are not in the library go
   to the "try these" list (pm/recommend.py).
"""

from __future__ import annotations

import time
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .build import Lib, Playlist, cap_artists, leaf, load, record, text_scores, write_playlist
from .common import OUT, REPORTS, db, host, http_json, mark_output, norm, safe_name, text_key
from .recommend import record_crowd, song_key

_t0 = 0.0


def log(msg: str) -> None:
    print(f"[{time.time() - _t0:5.0f}s] {msg}", flush=True)


@dataclass
class Remote:
    source: str
    title: str
    url: str
    tracks: list[dict] = field(default_factory=list)  # artist, title, mbid, isrc, link
    weight: float = 1.0
    matched: list[int] = field(default_factory=list)


def deezer(query: str, limit: int, max_tracks: int = 400) -> list[Remote]:
    res = http_json(f"https://api.deezer.com/search/playlist?q={urllib.parse.quote(query)}&limit={limit}", min_gap=0.15) or {}
    found = res.get("data", [])
    log(f"deezer: {len(found)} playlists found, reading their tracks...")
    out = []
    for n, p in enumerate(found, 1):
        pl = Remote("deezer", p["title"], p["link"])
        nxt = f"https://api.deezer.com/playlist/{p['id']}/tracks?limit=100"
        while nxt and len(pl.tracks) < max_tracks:
            page = http_json(nxt, min_gap=0.15) or {}
            pl.tracks += [{"artist": t.get("artist", {}).get("name", ""), "title": t.get("title", ""), "mbid": "",
                           "isrc": (t.get("isrc") or "").upper(), "link": t.get("link", "")} for t in page.get("data", [])]
            nxt = page.get("next")
        out.append(pl)
        if n % 5 == 0 or n == len(found):
            log(f"  deezer {n}/{len(found)}: {sum(len(x.tracks) for x in out)} tracks so far")
    return out


def listenbrainz(query: str, limit: int) -> list[Remote]:
    res = http_json(f"https://api.listenbrainz.org/1/playlist/search?query={urllib.parse.quote(query)}&count={limit}", min_gap=0.5) or {}
    found = res.get("playlists", [])
    log(f"listenbrainz: {len(found)} playlists found, reading their tracks...")
    out = []
    for n, p in enumerate(found, 1):
        meta = p["playlist"]
        mbid = meta["identifier"].rstrip("/").rsplit("/", 1)[-1]
        data = http_json(f"https://api.listenbrainz.org/1/playlist/{mbid}", min_gap=0.5) or {}
        tracks = []
        for t in data.get("playlist", {}).get("track", []):
            ident = t.get("identifier", "")
            ident = ident[0] if isinstance(ident, list) else ident
            rec = ident.rsplit("/", 1)[-1].lower()
            tracks.append({"artist": t.get("creator", ""), "title": t.get("title", ""), "mbid": rec, "isrc": "",
                           "link": f"https://musicbrainz.org/recording/{rec}" if rec else ""})
        out.append(Remote("listenbrainz", meta.get("title", ""), meta["identifier"], tracks))
        if n % 5 == 0 or n == len(found):
            log(f"  listenbrainz {n}/{len(found)}: {sum(len(x.tracks) for x in out)} tracks so far")
    return out


def dedupe(remotes: list[Remote], threshold: float = 0.7) -> list[Remote]:
    """Drop re-posted copies: playlists sharing >= threshold of their tracks
    (Jaccard) with one already kept. Copies would vote several times and look
    like consensus with each other."""
    kept, keys = [], []
    for pl in remotes:
        ks = {song_key(t["artist"], t["title"], t["mbid"], t["isrc"]) for t in pl.tracks}
        if any(len(ks & k) / max(1, len(ks | k)) >= threshold for k in keys):
            continue
        kept.append(pl)
        keys.append(ks)
    if len(kept) < len(remotes):
        log(f"dropped {len(remotes) - len(kept)} duplicate playlists (re-posted copies)")
    return kept


def _index(lib: Lib, con):
    """Lookups from MBID / ISRC / artist+title to the copy of each song used in playlists."""
    by_mbid, by_isrc, by_text = {}, {}, {}
    for r in con.execute("SELECT id, artist, title, mbid, isrc FROM tracks"):
        i = lib.canon.get(r["id"])
        if i is None:
            continue
        if r["mbid"]:
            by_mbid.setdefault(r["mbid"], i)
        if r["isrc"]:
            by_isrc.setdefault(r["isrc"], i)
        by_text.setdefault(text_key(r["artist"], r["title"]), i)
    return by_mbid, by_isrc, by_text


def theme_tags(lib: Lib, theme: str) -> np.ndarray:
    """1 where a MusicBrainz tag (song, release or artist) or one of the song's
    top MAEST/EffNet styles names the theme, else 0."""
    phrase = norm(theme)
    words = phrase.split()
    if not words:
        return np.zeros(lib.n)

    def names_theme(label: str) -> bool:
        t = norm(label)
        return t == phrase or f" {phrase} " in f" {t} " or (len(words) > 1 and all(w in t.split() for w in words))

    out = np.zeros(lib.n)
    style_hits = [s for s, name in enumerate(lib.styles) if names_theme(leaf(name))]
    if style_hits:
        top5 = np.argsort(-lib.G, axis=1)[:, :5]
        strong = np.isin(top5, style_hits).any(1) & (lib.G[:, style_hits].max(1) >= 0.12)
        out[strong] = 0.6
    for i in range(lib.n):
        if any(names_theme(t) for t, w in lib.tags[i].items() if w >= 1):
            out[i] = 1.0
    return out


def _write_html(page, theme, size, eligible, picked, lib, S, votes, tags, fit, rated, remotes, missing) -> None:
    from .html import Table, bar, chips, find_links, link, write_page

    songs = []
    for n, i in enumerate(picked, 1):
        why = [f"votes {votes[i]:.2f}" if votes[i] else "", ("tag" if tags[i] >= 1 else "style") if tags[i] else "",
               f"fit {fit[i]:.1f}" if fit[i] > 0.5 else ""]
        songs.append([n, bar(float(S[i]), 3.2), lib.artist[i], lib.title[i], chips(why),
                      int(lib.rating[i]) if rated[i] else ""])
    lists = [[bar(pl.weight), len(pl.matched), len(pl.tracks), pl.source, link(pl.title or "(untitled)", pl.url)]
             for pl in sorted(remotes, key=lambda p: -p.weight)]
    shared = [[round(m["weight"], 2), m["artist"], m["title"],
               " ".join(x for x in (m["mbid"], f"ISRC {m['isrc']}" if m["isrc"] else "") if x),
               find_links(m["artist"], m["title"], m["mbid"], m.get("link", "") if "deezer" in m.get("link", "") else "")]
              for m in sorted(missing.values(), key=lambda m: -m["weight"])]
    write_page(page, f"Crowd: {theme}", [
        f"{len(picked)} songs in the playlist, of {eligible} with enough evidence (--size {size}).",
        "Score = 1.6 × votes + 1.0 × theme tag/style + 0.8 × CLAP fit + rating bonus. Votes come from public "
        "playlists, each weighted by its content (consensus with the others and how on-theme it is), not its title.",
    ], [
        Table("Songs in the playlist", ["#", "Score", "Artist", "Title", "Why", "Rating"], songs, numeric={0, 1, 5}),
        Table("Public playlists by weight", ["Weight", "Matched", "Tracks", "Source", "Playlist"], lists, numeric={0, 1, 2}),
        Table("Shared by these playlists but not in your library", ["Weight", "Artist", "Title", "IDs", "Find"], shared,
              numeric={0}, note="Also merged into the try-these list (recommendations.html)."),
    ])


def crowd(theme: str, playlists: int = 25, size: int = 80, expand: bool = True) -> None:
    global _t0
    _t0 = time.time()
    print(f"=== {theme}", flush=True)
    log("loading the library...")
    con = db()
    lib = load(con)
    by_mbid, by_isrc, by_text = _index(lib, con)
    log(f"library: {lib.n} songs")

    remotes = dedupe([p for p in deezer(theme, playlists) + listenbrainz(theme, playlists) if p.tracks])
    log(f"matching {sum(len(p.tracks) for p in remotes)} tracks from {len(remotes)} playlists to the library...")

    # Match, and count in how many playlists each song (owned or not) appears.
    freq: Counter = Counter()
    keys_of: list[list] = []
    for pl in remotes:
        keys = []
        for t in pl.tracks:
            i = by_mbid.get(t["mbid"]) if t["mbid"] else None
            if i is None and t["isrc"]:
                i = by_isrc.get(t["isrc"])
            if i is None:
                i = by_text.get(text_key(t["artist"], t["title"]))
            t["local"] = i
            keys.append(("L", i) if i is not None else ("R", song_key(t["artist"], t["title"], t["mbid"], t["isrc"])))
        uniq = list(dict.fromkeys(keys))
        freq.update(uniq)
        keys_of.append(uniq)
        pl.matched = list(dict.fromkeys(t["local"] for t in pl.tracks if t["local"] is not None))

    # Theme evidence from the library itself.
    log("scoring songs: CLAP fit to the theme, tags, styles...")
    fit = text_scores(lib, theme) if lib.C is not None else np.zeros(lib.n)
    tags = theme_tags(lib, theme)

    # Weigh each public playlist by its content (titles are unreliable).
    for pl, keys in zip(remotes, keys_of):
        cons = np.mean([freq[k] >= 2 for k in keys]) if keys else 0.0
        rel = []
        if len(pl.matched) >= 3:
            rel.append(min(float(np.mean(np.clip(fit[pl.matched], 0, None))) / 1.5, 1.0))
            rel.append(float(np.mean(tags[pl.matched] > 0)))
        relevance = float(np.mean(rel)) if rel else 0.5
        pl.weight = float(np.clip(0.2 + 0.5 * min(cons / 0.3, 1.0) + 0.3 * relevance, 0.1, 1.0))

    votes = np.zeros(lib.n)
    bonus: Counter = Counter()
    missing: dict = {}
    for pl in remotes:
        n = len(pl.tracks)
        seen = set()
        prev = None
        for pos, t in enumerate(pl.tracks):
            i = t["local"]
            if i is None:
                k = song_key(t["artist"], t["title"], t["mbid"], t["isrc"])
                m = missing.setdefault(k, {"artist": t["artist"], "title": t["title"], "mbid": t["mbid"],
                                           "isrc": t["isrc"], "link": t["link"], "weight": 0.0, "lists": set()})
                if pl.url not in m["lists"]:
                    m["lists"].add(pl.url)
                    m["weight"] += pl.weight
                m["mbid"] = m["mbid"] or t["mbid"]
                m["isrc"] = m["isrc"] or t["isrc"]
                prev = None
                continue
            if i not in seen:
                seen.add(i)
                votes[i] += pl.weight * (1.0 + 0.25 * (1 - pos / max(n, 1)))
            if prev is not None and prev != i:
                bonus[tuple(sorted((prev, i)))] += 1  # adjacent in a public playlist
            prev = i

    rated = ~np.isnan(lib.rating)
    rating_term = np.where(rated, np.clip((np.nan_to_num(lib.rating, nan=6) - 6) / 4, -1, 1) * 0.25, 0.0)
    vote_term = 1 - np.exp(-votes / 1.5)
    fit_term = np.clip(fit, 0, 3) / 3
    S = 1.6 * vote_term + 1.0 * tags + 0.8 * fit_term + rating_term

    # Core: songs public playlists or tags vouch for. Its sound centre rejects outliers.
    vouched = (votes > 0) | (tags > 0)
    core = [int(i) for i in np.argsort(-S) if vouched[i]][:40]
    picked: list[int] = []
    added_by_sound = 0
    if len(core) >= 5:
        centre = lib.E[core].mean(0)
        centre /= np.linalg.norm(centre)
        sims = lib.E @ centre
        floor_out = sims[core].mean() - 2.0 * sims[core].std()
        typical = float(np.median(sims[core]))
        ok = vouched & (sims >= floor_out)
        if expand:
            # Songs nobody listed and no tag names: only if CLAP strongly says the theme
            # and they sound like the core.
            sound_only = (~vouched) & (fit >= 2.0) & (sims >= typical)
            added_by_sound = int(sound_only.sum())
            ok |= sound_only
        order = [int(i) for i in np.argsort(-S) if ok[i] and S[i] >= 0.75]
        picked = cap_artists(lib, order, 4)[:size]
    if len(picked) < 8:
        log(f"only {len(picked)} songs with enough evidence; no playlist written")
        return

    log(f"ordering {len(picked)} songs for flow...")
    f = write_playlist(lib, Playlist(f"Crowd - {theme}", picked, bonus=dict(bonus)))
    record("crowd", [f], replace=False)
    from_votes = sum(1 for i in picked if votes[i] > 0)
    from_tags = sum(1 for i in picked if votes[i] == 0 and tags[i] > 0)
    from_sound = len(picked) - from_votes - from_tags
    log(f"wrote {len(picked)} songs -> {host(OUT / f)}  ({from_votes} from public playlists, {from_tags} from tags/styles, "
        f"{from_sound} by sound + theme fit)")

    # Report.
    REPORTS.mkdir(parents=True, exist_ok=True)
    eligible = int(((vouched | ((fit >= 2.0) if expand else False)) & (S >= 0.75)).sum())
    L = [f"# {theme}", "", f"{len(picked)} songs (of {eligible} with enough evidence; --size {size}).", "",
         "## Songs (score = votes + tags + CLAP fit + rating)", ""]
    for i in picked:
        why = []
        if votes[i]:
            why.append(f"votes {votes[i]:.2f}")
        if tags[i]:
            why.append("tag" if tags[i] >= 1 else "style")
        if fit[i] > 0.5:
            why.append(f"fit {fit[i]:.1f}")
        if rated[i]:
            why.append(f"rated {int(lib.rating[i])}")
        L.append(f"{S[i]:5.2f}  {lib.artist[i]} - {lib.title[i]}   [{', '.join(why)}]")
    L += ["", "## Public playlists by weight (content, not title)", ""]
    for pl in sorted(remotes, key=lambda p: -p.weight):
        L.append(f"{pl.weight:4.2f}  {len(pl.matched):3}/{len(pl.tracks):<4} [{pl.source}] {pl.title}  {pl.url}")
    missing = {k: m for k, m in missing.items() if len(m["lists"]) >= 2}
    L += ["", "## Shared by these playlists but not in the library (also in recommendations.md)", ""]
    for m in sorted(missing.values(), key=lambda m: -m["weight"])[:40]:
        L.append(f"{m['weight']:4.1f}  {m['artist']} - {m['title']}" + (f"  ISRC {m['isrc']}" if m["isrc"] else "")
                 + (f"  MBID {m['mbid']}" if m["mbid"] else ""))
    report = REPORTS / f"crowd - {safe_name(theme)}.txt"
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    page = report.with_suffix(".html")
    _write_html(page, theme, size, eligible, picked, lib, S, votes, tags, fit, rated, remotes, missing)
    log(f"report -> {host(page)}  (text: {host(report)})")
    mark_output(report, page)
    for m in missing.values():
        m.pop("lists", None)
    record_crowd(theme, missing, con)
    log("done")
