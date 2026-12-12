"""Pull data from ListenBrainz: your play counts and MusicBrainz community genre tags."""

from __future__ import annotations

from collections import defaultdict

from .common import LB_USER, db, http_json, kv_set, text_key

API = "https://api.listenbrainz.org/1"


def _lookup(con):
    by_mbid, by_isrc, by_text = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in con.execute("SELECT id, artist, title, mbid, isrc FROM tracks"):
        if r["mbid"]:
            by_mbid[r["mbid"]].append(r["id"])
        if r["isrc"]:
            by_isrc[r["isrc"]].append(r["id"])
        by_text[text_key(r["artist"], r["title"])].append(r["id"])
    return by_mbid, by_isrc, by_text


def listens(con) -> None:
    if not LB_USER:
        print("enrich: LB_USER not set, skipping play counts")
        return
    by_mbid, by_isrc, by_text = _lookup(con)
    counts, last = defaultdict(int), {}
    max_ts, total, unmatched = None, 0, 0
    while True:
        url = f"{API}/user/{LB_USER}/listens?count=1000" + (f"&max_ts={max_ts}" if max_ts else "")
        page = (http_json(url, min_gap=1.0, ttl=0) or {}).get("payload", {}).get("listens", [])
        if not page:
            break
        for l in page:
            total += 1
            md = l.get("track_metadata", {})
            info, mapping = md.get("additional_info", {}), md.get("mbid_mapping") or {}
            mbid = (info.get("recording_mbid") or mapping.get("recording_mbid") or "").lower()
            ids = by_mbid.get(mbid) or by_isrc.get((info.get("isrc") or "").upper()) \
                or by_text.get(text_key(md.get("artist_name", ""), md.get("track_name", "")))
            if not ids:
                unmatched += 1
                continue
            for i in ids:
                counts[i] += 1
                last[i] = max(last.get(i, 0), l["listened_at"])
        max_ts = page[-1]["listened_at"]
    con.execute("DELETE FROM listens")
    con.executemany("INSERT INTO listens VALUES (?, ?, ?)", [(i, c, last[i]) for i, c in counts.items()])
    print(f"enrich: {total} listens, {len(counts)} local files played, {unmatched} listens not in library")


def tags(con) -> None:
    rows = con.execute(
        "SELECT id, mbid FROM tracks WHERE mbid != '' AND id NOT IN (SELECT DISTINCT track_id FROM tags WHERE source LIKE 'mb-%')"
    ).fetchall()
    ids = defaultdict(list)
    for r in rows:
        ids[r["mbid"]].append(r["id"])
    mbids = list(ids)
    added = 0
    for i in range(0, len(mbids), 50):
        batch = mbids[i : i + 50]
        res = http_json(f"{API}/metadata/recording/", {"recording_mbids": batch, "inc": "tag"}, min_gap=1.0, ttl=30 * 86400) or {}
        for mbid, meta in res.items():
            tg = meta.get("tag") or {}
            for source, items in (("mb-rec", tg.get("recording")), ("mb-artist", tg.get("artist")), ("mb-rg", tg.get("release_group"))):
                for it in items or []:
                    for tid in ids.get(mbid, []):
                        con.execute("INSERT OR REPLACE INTO tags VALUES (?, ?, ?, ?)",
                                    (tid, it["tag"].lower(), float(it.get("count", 1)), source))
                        added += 1
        # Mark songs that MusicBrainz has no tags for, so they are not asked again.
        for mbid in batch:
            for tid in ids[mbid]:
                con.execute("INSERT OR IGNORE INTO tags VALUES (?, '', 0, 'mb-none')", (tid,))
        con.commit()
        print(f"  tags: {min(i + 50, len(mbids))}/{len(mbids)}", end="\r")
    print(f"enrich: {added} MusicBrainz tags added for {len(mbids)} songs")


def enrich() -> None:
    con = db()
    listens(con)
    con.commit()
    tags(con)
    con.commit()
