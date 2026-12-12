"""Playlists from public playlists on Deezer and ListenBrainz, matched to the library.

Each public playlist votes for the songs in it. Songs you own with the most votes
make the playlist; then songs that sound like those picks (by audio embedding)
are added, so lesser-known songs that no public playlist lists can join in.
"""

from __future__ import annotations

import re
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .build import Lib, Playlist, cap_artists, load, record, write_playlist
from .common import REPORTS, db, http_json, norm, safe_name, text_key


@dataclass
class Remote:
    source: str
    title: str
    url: str
    tracks: list[tuple[str, str, str, str]] = field(default_factory=list)  # artist, title, mbid, isrc


def deezer(query: str, limit: int, max_tracks: int = 400) -> list[Remote]:
    res = http_json(f"https://api.deezer.com/search/playlist?q={urllib.parse.quote(query)}&limit={limit}", min_gap=0.15) or {}
    out = []
    for p in res.get("data", []):
        pl = Remote("deezer", p["title"], p["link"])
        nxt = f"https://api.deezer.com/playlist/{p['id']}/tracks?limit=100"
        while nxt and len(pl.tracks) < max_tracks:
            page = http_json(nxt, min_gap=0.15) or {}
            pl.tracks += [(t.get("artist", {}).get("name", ""), t.get("title", ""), "", t.get("isrc", "")) for t in page.get("data", [])]
            nxt = page.get("next")
        out.append(pl)
    return out


def listenbrainz(query: str, limit: int) -> list[Remote]:
    res = http_json(f"https://api.listenbrainz.org/1/playlist/search?query={urllib.parse.quote(query)}&count={limit}", min_gap=0.5) or {}
    words = norm(query).split()
    out = []
    for p in res.get("playlists", []):
        meta = p["playlist"]
        # LB search is fuzzy ("rainy day" also finds "rainbow"); keep titles containing every word.
        title = norm(meta.get("title", ""))
        if not all(re.search(rf"\b{re.escape(w)}\b", title) for w in words):
            continue
        mbid = meta["identifier"].rstrip("/").rsplit("/", 1)[-1]
        data = http_json(f"https://api.listenbrainz.org/1/playlist/{mbid}", min_gap=0.5) or {}
        tracks = []
        for t in data.get("playlist", {}).get("track", []):
            ident = t.get("identifier", "")
            ident = ident[0] if isinstance(ident, list) else ident
            tracks.append((t.get("creator", ""), t.get("title", ""), ident.rsplit("/", 1)[-1].lower(), ""))
        out.append(Remote("listenbrainz", meta.get("title", ""), meta["identifier"], tracks))
    return out


def _index(lib: Lib, con):
    """Lookups from MBID / ISRC / artist+title to the copy of each song used in playlists."""
    pos = {tid: i for i, tid in enumerate(lib.ids)}
    keep = {text_key(lib.artist[i], lib.title[i]): i for i in range(lib.n)}
    by_mbid, by_isrc, by_text = {}, {}, {}
    for r in con.execute("SELECT id, artist, title, mbid, isrc FROM tracks"):
        i = pos.get(r["id"])
        if i is None:
            i = keep.get(text_key(r["artist"], r["title"]))
        if i is None:
            continue
        if r["mbid"]:
            by_mbid.setdefault(r["mbid"], i)
        if r["isrc"]:
            by_isrc.setdefault(r["isrc"], i)
        by_text.setdefault(text_key(r["artist"], r["title"]), i)
    return by_mbid, by_isrc, by_text


def crowd(theme: str, playlists: int = 25, expand: bool = True) -> None:
    con = db()
    lib = load(con)
    by_mbid, by_isrc, by_text = _index(lib, con)
    print(f"=== {theme}")
    remotes = [p for p in deezer(theme, playlists) + listenbrainz(theme, playlists) if p.tracks]
    print(f"{len(remotes)} playlists, {sum(len(p.tracks) for p in remotes)} tracks")
    votes = defaultdict(float)
    missing = defaultdict(lambda: [0, ""])
    overlap = []
    for pl in remotes:
        seen, hits, n = set(), 0, len(pl.tracks)
        for pos, (artist, title, mbid, isrc) in enumerate(pl.tracks):
            i = by_mbid.get(mbid) if mbid else None
            if i is None and isrc:
                i = by_isrc.get(isrc.upper())
            if i is None:
                i = by_text.get(text_key(artist, title))
            if i is None:
                k = text_key(artist, title)
                if k not in seen:
                    seen.add(k)
                    missing[k][0] += 1
                    missing[k][1] = f"{artist} - {title}"
                continue
            if i in seen:
                continue
            seen.add(i)
            hits += 1
            # One vote per playlist, a little more when the curator put it near the top.
            votes[i] += 1.0 + 0.25 * (1 - pos / max(n, 1))
        overlap.append((hits, n, pl))
    picked = sorted(votes, key=lambda i: -votes[i])
    # A song listed by only one playlist is weak evidence once enough songs have 2+ votes.
    strong = [i for i in picked if votes[i] >= 2]
    core = cap_artists(lib, strong if len(strong) >= 25 else picked, 4)
    if len(core) < 8:
        print(f"only {len(core)} matches; no playlist written")
        return
    added = []
    if expand:
        w = np.array([votes[i] for i in core])
        centre = (lib.E[core] * w[:, None]).sum(0)
        centre /= np.linalg.norm(centre)
        sims = lib.E @ centre
        floor = float(np.quantile(sims[core], 0.5))  # at least as close as a typical crowd pick
        if lib.C is not None:
            # Also require that the song fits the theme's words (CLAP), not just the picks' sound.
            from .build import text_scores

            fit = text_scores(lib, theme)
            sims = np.where(fit >= 0.5, sims, -1.0)
        others = [int(i) for i in np.argsort(-sims) if sims[i] >= floor and i not in votes]
        added = cap_artists(lib, others, 2)[: max(10, len(core) // 2)]
    f = write_playlist(lib, Playlist(f"Crowd - {theme}", core + added))
    record("crowd", [f], replace=False)
    print(f"wrote {len(core)} crowd picks + {len(added)} sound-alikes -> {f}")
    REPORTS.mkdir(parents=True, exist_ok=True)
    overlap.sort(key=lambda x: -x[0])
    L = [f"# {theme}", "", "## Crowd picks (votes)", ""]
    L += [f"{votes[i]:5.2f}  {lib.artist[i]} - {lib.title[i]}" for i in core]
    L += ["", "## Added because they sound like the picks", ""] + [f"       {lib.artist[i]} - {lib.title[i]}" for i in added]
    L += ["", "## Public playlists sharing the most with your library", ""]
    L += [f"{h:3}/{n:<4} [{pl.source}] {pl.title}  {pl.url}" for h, n, pl in overlap[:15] if h]
    L += ["", "## Popular in these playlists but not in your library", ""]
    L += [f"{c:3}x  {name}" for c, name in sorted(missing.values(), key=lambda x: -x[0])[:40] if c > 1]
    (REPORTS / f"crowd - {safe_name(theme)}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
