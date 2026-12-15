"""Read tags of every audio file into the database (read-only; files are never written)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import json

import mutagen
from mutagen.easyid3 import EasyID3
from mutagen.easymp4 import EasyMP4Tags

from .common import AUDIO_EXT, IGNORE_FILE, LIBRARY, OUT, db, kv_get, kv_set, text_key

TAGS_VERSION = 3  # 2: RATING, 3: ARTISTS
from .ignore import Ignore

# The user's own RATING (1-10): FLAC "RATING", MP3 "TXXX:rating".
EasyID3.RegisterTXXXKey("rating", "rating")
# Picard's ARTISTS: every credited artist as its own value ("Post Malone", "Swae Lee").
EasyID3.RegisterTXXXKey("artists", "ARTISTS")
EasyMP4Tags.RegisterFreeformKey("artists", "ARTISTS")


def _first(tags, key: str) -> str:
    v = tags.get(key) if tags else None
    if not v:
        return ""
    return str(v[0]).strip() if isinstance(v, list) else str(v).strip()


def read_tags(path: Path) -> dict | None:
    try:
        m = mutagen.File(path, easy=True)
    except Exception:
        return None
    if m is None:
        return None
    t = m.tags or {}
    artist = _first(t, "artist") or _first(t, "albumartist")
    title = _first(t, "title")
    if not title:
        # Fall back to the "Title - Artist" file naming used in this library.
        if " - " in path.stem:
            title, artist = (x.strip() for x in path.stem.rsplit(" - ", 1))
        else:
            title = path.stem
    year = re.match(r"\d{4}", _first(t, "date") or _first(t, "originaldate"))
    rating = re.match(r"\d+", _first(t, "rating"))
    artists = [str(a).strip() for a in (t.get("artists") or []) if str(a).strip()]
    return dict(
        artist=artist,
        title=title,
        album=_first(t, "album"),
        albumartist=_first(t, "albumartist"),
        genre=_first(t, "genre"),
        year=int(year.group()) if year else None,
        mbid=_first(t, "musicbrainz_trackid").lower(),
        isrc=_first(t, "isrc").upper().replace("-", ""),
        artist_mbid=_first(t, "musicbrainz_artistid").lower(),
        artists=json.dumps(artists, ensure_ascii=False) if artists else "",
        duration=float(getattr(m.info, "length", 0) or 0),
        # Missing means "not rated yet", not "bad"; kept as NULL.
        rating=int(rating.group()) if rating and 1 <= int(rating.group()) <= 10 else None,
    )


def scan(rescan: bool = False) -> None:
    con = db()
    # A newly added tag column needs every file's tags read once.
    if kv_get(con, "tags_version", 0) < TAGS_VERSION:
        rescan = True
    known = {r["path"]: (r["id"], r["sig"]) for r in con.execute("SELECT id, path, sig FROM tracks")}
    seen, read, new_ids, ignored_new = set(), 0, [], 0
    skip = {".stfolder", ".stversions", OUT.name, "mined-playlists"}
    # Skip what the ignore file (IGNORE_FILE, default .minerignore) lists. Songs already in the database stay
    # (they are not treated as deleted); only new files are kept out.
    ignore = Ignore.load(LIBRARY, IGNORE_FILE)
    for dirpath, dirnames, filenames in os.walk(LIBRARY):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.suffix.lower() not in AUDIO_EXT:
                continue
            rel = p.relative_to(LIBRARY).as_posix()
            if ignore.ignored(rel):
                if rel in known:
                    seen.add(rel)
                else:
                    ignored_new += 1
                continue
            st = p.stat()
            sig = f"{st.st_size}:{int(st.st_mtime)}"
            seen.add(rel)
            old = known.get(rel)
            if old and old[1] == sig and not rescan:
                continue
            tags = read_tags(p)
            read += 1
            if tags is None:
                continue
            if old:
                # Re-tagged file (e.g. by Picard): update tags; the audio analysis stays valid.
                con.execute(
                    "UPDATE tracks SET sig=:sig, artist=:artist, title=:title, album=:album, albumartist=:albumartist,"
                    " genre=:genre, year=:year, mbid=:mbid, isrc=:isrc, artist_mbid=:artist_mbid, duration=:duration,"
                    " rating=:rating, artists=:artists"
                    " WHERE id=:id",
                    dict(tags, sig=sig, id=old[0]),
                )
            else:
                cur = con.execute(
                    "INSERT INTO tracks (path, sig, artist, title, album, albumartist, genre, year, mbid, isrc, artist_mbid, duration, rating, artists)"
                    " VALUES (:path, :sig, :artist, :title, :album, :albumartist, :genre, :year, :mbid, :isrc, :artist_mbid, :duration,"
                    " :rating, :artists)",
                    dict(tags, path=rel, sig=sig),
                )
                new_ids.append(cur.lastrowid)
    reused, moves = reuse_analysis(con, new_ids, seen)
    gone = [known[p][0] for p in known if p not in seen]
    con.executemany("DELETE FROM tracks WHERE id=?", [(i,) for i in gone])
    kv_set(con, "tags_version", TAGS_VERSION)
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    print(f"scan: {total} tracks ({read} read, {len(new_ids)} new, {reused} of them already analysed"
          f" as a moved/converted copy, {len(gone)} gone"
          + (f", {ignored_new} skipped by {IGNORE_FILE}" if ignored_new else "") + ")")
    if moves or gone:
        # Playlists that build does not regenerate (crowd, radio, find) still hold old paths.
        from .build import relink

        relink(moves)


def _identities(r) -> list[tuple[str, str]]:
    """Every key a song can be recognised by. A file that was moved *and*
    re-tagged (new size, maybe a new MusicBrainz ID) still matches on the rest."""
    keys = [("name", r["path"].rsplit("/", 1)[-1]), ("text", text_key(r["artist"], r["title"]))]
    if r["mbid"]:
        keys.append(("mbid", r["mbid"]))
    if r["isrc"]:
        keys.append(("isrc", r["isrc"]))
    return keys


def reuse_analysis(con, new_ids: list[int], seen: set[str]) -> tuple[int, dict[str, str]]:
    """Give new files the analysis of a song already analysed, so moves and
    flac->mp3 conversions are not analysed again.

    A match is the same file name and size (a plain move), or any shared
    identity (file name, MusicBrainz recording, ISRC, artist + title) with a
    length within 2 seconds (a move plus re-tag, a conversion, another copy). Runs before vanished files are removed,
    so a moved file's old entry is still there to copy from.

    Returns the number of reused analyses and {old path: new path} for songs
    whose old file is gone (moved, renamed, or converted and the original removed).
    """
    if not new_ids:
        return 0, {}
    by_file, by_ident = {}, {}
    for r in con.execute("SELECT t.* FROM tracks t JOIN features f ON f.track_id = t.id WHERE f.ok = 1"):
        by_file.setdefault((r["path"].rsplit("/", 1)[-1], r["sig"].split(":")[0]), r["id"])
        for key in _identities(r):
            by_ident.setdefault(key, []).append((r["id"], r["duration"] or 0))
    # Every analysis column (both passes), whatever the schema holds now.
    cols = ", ".join(r[1] for r in con.execute("PRAGMA table_info(features)") if r[1] != "track_id")
    reused, moves = 0, {}
    path_of = {}
    for tid in new_ids:
        r = con.execute("SELECT * FROM tracks WHERE id = ?", (tid,)).fetchone()
        src = by_file.get((r["path"].rsplit("/", 1)[-1], r["sig"].split(":")[0]))
        if src is None:
            src = next((i for key in _identities(r) for i, d in by_ident.get(key, [])
                        if abs(d - (r["duration"] or 0)) <= 2), None)
        if src is not None:
            con.execute(f"INSERT OR REPLACE INTO features (track_id, {cols}) SELECT ?, {cols} FROM features WHERE track_id = ?", (tid, src))
            reused += 1
            if src not in path_of:
                path_of[src] = con.execute("SELECT path FROM tracks WHERE id = ?", (src,)).fetchone()[0]
            if path_of[src] not in seen:
                moves[path_of[src]] = r["path"]
    return reused, moves
