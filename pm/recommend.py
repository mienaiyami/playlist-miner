"""Try these: songs you don't own, collected from public playlists and ListenBrainz.

Kept locally in data/recommendations.json (one entry per song, merged across
runs) and written out as data/recommendations.md for reading. Each entry has
the artist, full title, MusicBrainz recording ID and/or ISRC, links to find it
online, and why it was suggested.

Sources
- crowd: songs that appeared in public playlists for a theme but are not in the
  library (weighted by how on-theme those playlists were).
- similar: songs ListenBrainz users play in the same sessions as songs you like
  (labs.api.listenbrainz.org similar-recordings). "Like" = rated 6+ or played
  3+ times, weighted by whichever is stronger. Owning a song, or one random
  play, is not taken as liking it.

Songs that are now in the library are dropped from the list automatically.
"""

from __future__ import annotations

import json
import math
from collections import Counter
import time
import urllib.parse

from .common import DATA, LB_TOKEN, db, host, http_json, mark_output, text_key

STORE = DATA / "recommendations.json"
REPORT = DATA / "recommendations.md"
PAGE = DATA / "recommendations.html"
LB = "https://api.listenbrainz.org/1"
SIMILAR_ALGO = "session_based_days_9000_session_300_contribution_5_threshold_15_limit_50_skip_30"


def log(msg: str) -> None:
    print(msg, flush=True)


def song_key(artist: str, title: str, mbid: str = "", isrc: str = "") -> str:
    if isrc:
        return "isrc:" + isrc.upper()
    if mbid:
        return "mbid:" + mbid.lower()
    return "text:" + text_key(artist, title)


def load_store() -> dict:
    return json.loads(STORE.read_text("utf-8")) if STORE.exists() else {}


def save_store(store: dict) -> None:
    DATA.mkdir(exist_ok=True)
    STORE.write_text(json.dumps(store, ensure_ascii=False, indent=1), "utf-8")


def _owned(con) -> tuple[set, set, set]:
    mbids, isrcs, texts = set(), set(), set()
    for r in con.execute("SELECT artist, title, mbid, isrc FROM tracks"):
        if r["mbid"]:
            mbids.add(r["mbid"].lower())
        if r["isrc"]:
            isrcs.add(r["isrc"].upper())
        texts.add(text_key(r["artist"], r["title"]))
    return mbids, isrcs, texts


def merge(store: dict, artist: str, title: str, *, mbid: str = "", isrc: str = "", source: str,
          detail: str, weight: float, links: dict | None = None) -> None:
    """Add evidence for one song. Entries with the same ISRC, MBID or artist+title merge."""
    k = song_key(artist, title, mbid, isrc)
    # Find an existing entry by any identity (a song seen via Deezer has an ISRC,
    # via ListenBrainz an MBID; artist+title links them when names agree).
    tk = "text:" + text_key(artist, title)
    for cand in (k, "isrc:" + isrc.upper() if isrc else None, "mbid:" + mbid.lower() if mbid else None, tk):
        if cand and cand in store:
            k = cand
            break
    else:
        for ek, e in store.items():
            if (mbid and e.get("mbid") == mbid.lower()) or (isrc and e.get("isrc") == isrc.upper()) or e.get("text") == tk[5:]:
                k = ek
                break
    e = store.setdefault(k, {"artist": artist, "title": title, "mbid": "", "isrc": "", "text": tk[5:],
                             "sources": {}, "links": {}, "first_seen": time.strftime("%Y-%m-%d")})
    if mbid and not e["mbid"]:
        e["mbid"] = mbid.lower()
    if isrc and not e["isrc"]:
        e["isrc"] = isrc.upper()
    if links:
        e["links"].update({k2: v for k2, v in links.items() if v})
    src = e["sources"].setdefault(source, {})
    src[detail] = round(max(src.get(detail, 0.0), weight), 3)  # re-runs replace, not add up
    e["last_seen"] = time.strftime("%Y-%m-%d")


def lookup_mbid(isrc: str) -> str:
    """MusicBrainz recording ID for an ISRC, from MusicBrainz itself (1 request/s,
    cached 30 days). ListenBrainz's name lookup needs a login, so it is not used."""
    if not isrc:
        return ""
    res = http_json(f"https://musicbrainz.org/ws/2/isrc/{isrc}?fmt=json", min_gap=1.1, ttl=30 * 86400, quiet=True) or {}
    recs = res.get("recordings") or []
    return recs[0]["id"].lower() if recs else ""


def lookup_by_name(entries: list[dict]) -> None:
    """Fill MBIDs by artist + title with ListenBrainz's bulk lookup (needs LB_TOKEN)."""
    todo = [e for e in entries if not e["mbid"] and e["artist"] and e["title"]]
    if not LB_TOKEN or not todo:
        return
    for i in range(0, len(todo), 50):
        batch = todo[i : i + 50]
        res = http_json(f"{LB}/metadata/lookup/", {"recordings": [{"artist_name": e["artist"], "recording_name": e["title"]}
                                                                   for e in batch]}, min_gap=0.5, ttl=30 * 86400, quiet=True,
                        auth=True)  # the only call that needs the token
        for r in res if isinstance(res, list) else []:
            # Each result echoes the request's position in "index"; unmatched ones have no MBID.
            if isinstance(r, dict) and r.get("recording_mbid") and isinstance(r.get("index"), int) and r["index"] < len(batch):
                batch[r["index"]]["mbid"] = r["recording_mbid"].lower()


def popularity(mbids: list[str]) -> dict:
    """{mbid: listener count} from ListenBrainz (50 per request, cached 7 days)."""
    out = {}
    for i in range(0, len(mbids), 50):
        res = http_json(f"{LB}/popularity/recording", {"recording_mbids": mbids[i : i + 50]},
                        min_gap=0.5, ttl=7 * 86400, quiet=True) or []
        for r in res if isinstance(res, list) else []:
            if isinstance(r, dict):
                out[r["recording_mbid"]] = r.get("total_user_count") or 0
    return out


def add_popularity(store: dict, keys: list[str], lookups: int = 40) -> None:
    """Fill ListenBrainz listener counts for the given entries; missing MBIDs are
    looked up (by name with LB_TOKEN, else by ISRC) for the first `lookups` only."""
    need = [k for k in keys if "lb_users" not in store[k]]
    lookup_by_name([store[k] for k in need[:lookups]])
    for k in need[:lookups]:
        e = store[k]
        if not e["mbid"]:
            e["mbid"] = lookup_mbid(e["isrc"])
    with_mbid = [k for k in need if store[k]["mbid"]]
    for i in range(0, len(with_mbid), 50):
        batch = with_mbid[i : i + 50]
        res = http_json(f"{LB}/popularity/recording", {"recording_mbids": [store[k]["mbid"] for k in batch]},
                        min_gap=0.5, ttl=7 * 86400, quiet=True) or []
        by = {r["recording_mbid"]: r for r in res if isinstance(r, dict)}
        for k in batch:
            r = by.get(store[k]["mbid"], {})
            store[k]["lb_users"] = r.get("total_user_count") or 0
            store[k]["lb_listens"] = r.get("total_listen_count") or 0


def score(e: dict) -> float:
    """Evidence for this listener, not global popularity.

    Per source, the strongest single link counts fully and further links only a
    little (log of the rest): evergreen hits are weak neighbours of many songs,
    and many weak links must not beat one strong, specific one. Songs past ~5k
    ListenBrainz listeners are penalised (-0.6 per tenfold)."""
    s = 0.0
    for source, details in e["sources"].items():
        if source == "crowd":
            # Summed playlist weights (can reach 15+): to 0-1, saturating near 8 playlists.
            details = {k: min(1.0, math.log1p(w) / math.log1p(8)) for k, w in details.items()}
        v = sorted(details.values(), reverse=True)
        if not v:
            continue
        ev = v[0] + 0.3 * math.log1p(sum(v[1:]))
        s += {"crowd": 1.0, "similar": 1.2}.get(source, 0.5) * ev
    users = e.get("lb_users", 0)
    return s - 0.6 * max(0.0, math.log10(users + 1) - 3.7)


def prune_owned(store: dict, con) -> int:
    mbids, isrcs, texts = _owned(con)
    gone = [k for k, e in store.items() if e["mbid"] in mbids or e["isrc"] in isrcs or e["text"] in texts]
    for k in gone:
        del store[k]
    return len(gone)


def write_report(store: dict, limit: int = 300) -> None:
    rows, per_artist = [], Counter()
    for e in sorted(store.values(), key=score, reverse=True):
        a = text_key(e["artist"], "").split("|")[0]
        if per_artist[a] < 2:  # variety in the readable list; the JSON keeps everything
            per_artist[a] += 1
            rows.append(e)
        if len(rows) >= limit:
            break
    L = ["# Try these", "",
         f"Songs not in the library, best evidence first ({len(store)} known, top {len(rows)} shown).",
         "Generated by playlist-miner; the full list is recommendations.json. At most 2 songs per artist shown.", "",
         "| # | Artist | Title | Why | Listeners | IDs | Find |", "|---|---|---|---|---|---|---|"]
    for n, e in enumerate(rows, 1):
        why = "; ".join(f"{src}: " + ", ".join(sorted(d, key=lambda x: -d[x])[:3]) for src, d in e["sources"].items())
        ids = " ".join(x for x in (f"MBID `{e['mbid']}`" if e["mbid"] else "", f"ISRC `{e['isrc']}`" if e["isrc"] else "") if x)
        q = urllib.parse.quote(f"{e['artist']} {e['title']}")
        finds = [f"[YouTube](https://www.youtube.com/results?search_query={q})"]
        if e["mbid"]:
            finds.insert(0, f"[MusicBrainz](https://musicbrainz.org/recording/{e['mbid']})")
            finds.append(f"[ListenBrainz](https://listenbrainz.org/player/?recording_mbids={e['mbid']})")
        if e["links"].get("deezer"):
            finds.append(f"[Deezer]({e['links']['deezer']})")
        cell = lambda x: str(x).replace("|", "/")
        L.append(f"| {n} | {cell(e['artist'])} | {cell(e['title'])} | {cell(why)} | {e.get('lb_users', '')} | {ids} | {' '.join(finds)} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    write_page_html(store)


def write_page_html(store: dict) -> None:
    """recommendations.html: every suggestion, filterable and sortable."""
    from .html import Raw, Table, chips, find_links, write_page

    ranked = sorted(store.values(), key=score, reverse=True)
    rows = []
    for n, e in enumerate(ranked, 1):
        why = []
        for src, d in e["sources"].items():
            top = sorted(d, key=lambda x: -d[x])[:3]
            why.append(Raw(f"<b>{src}</b> ") + chips(top))
        ids = " ".join(x for x in (f"<code>{e['mbid']}</code>" if e["mbid"] else "",
                                   f"<code>ISRC {e['isrc']}</code>" if e["isrc"] else "") if x)
        rows.append([n, round(score(e), 2), e["artist"], e["title"], Raw("<br>".join(why)),
                     e.get("lb_users", ""), Raw(ids), find_links(e["artist"], e["title"], e["mbid"], e["links"].get("deezer", ""))])
    write_page(PAGE, "Try these", [
        f"{len(store)} songs not in the library, best evidence first.",
        "Evidence: crowd = shared by public playlists of a theme you ran; similar = played alongside songs you "
        "rated 6+ or played 3+ times (strongest link counts most). Very widely played songs are penalised.",
    ], [Table("Suggestions", ["#", "Score", "Artist", "Title", "Why", "LB listeners", "IDs", "Find"], rows,
              numeric={0, 1, 5}, artist_col=2)])


def record_crowd(theme: str, missing: dict, con) -> None:
    """Save a crowd run's missing songs. missing: key -> {artist, title, mbid, isrc, weight, link}."""
    store = load_store()
    for m in missing.values():
        merge(store, m["artist"], m["title"], mbid=m["mbid"], isrc=m["isrc"], source="crowd", detail=theme,
              weight=m["weight"], links={"deezer": m.get("link", "")})
    prune_owned(store, con)
    top = sorted(store, key=lambda k: score(store[k]), reverse=True)[:40]
    log(f"recommend: looking up MusicBrainz IDs and listener counts for the top {len(top)} suggestions (~1 s each the first time)...")
    add_popularity(store, top)
    save_store(store)
    write_report(store)


def liking(rating, plays: int, min_rating: int = 6, min_plays: int = 3) -> float:
    """0-1 strength of "the user likes this song": from RATING (6 -> 0.2, 10 -> 1.0)
    or repeated listening (3 plays -> ~0.4, 8 -> 0.75, 16+ -> 1.0); the stronger wins."""
    r = (rating - 5) / 5 if rating is not None and rating >= min_rating else 0.0
    p = min(1.0, math.log2(plays) / 4) if plays >= min_plays else 0.0
    return max(r, p)


def recommend(seeds: int = 150, min_rating: int = 6, min_plays: int = 3) -> None:
    """Refresh suggestions from ListenBrainz: songs played alongside songs you like
    (rated min_rating+ or played min_plays+ times)."""
    con = db()
    store = load_store()
    # "similar" evidence is rebuilt from scratch each run (seeds change); crowd
    # evidence is kept. Older runs also used listen-based "for-you" recs: dropped.
    for e in store.values():
        e["sources"].pop("for-you", None)
        e["sources"].pop("similar", None)
    for k in [k for k, e in store.items() if not e["sources"]]:
        del store[k]
    rows = con.execute(
        "SELECT t.artist, t.title, t.mbid, t.rating, COALESCE(l.count, 0) AS plays FROM tracks t"
        " LEFT JOIN listens l ON l.track_id = t.id WHERE t.mbid != ''"
        " AND (t.rating >= ? OR COALESCE(l.count, 0) >= ?)", (min_rating, min_plays)).fetchall()
    rows = sorted(rows, key=lambda r: -liking(r["rating"], r["plays"], min_rating, min_plays))
    # Best-liked first, at most 2 seeds per artist so the seeds span your taste.
    seen, picks, per_artist = set(), [], Counter()
    for r in rows:
        a = text_key(r["artist"], "").split("|")[0]
        if r["mbid"] not in seen and per_artist[a] < 2:
            seen.add(r["mbid"])
            per_artist[a] += 1
            picks.append(r)
        if len(picks) >= seeds:
            break
    log(f"recommend: {len(picks)} seed songs (of {len(rows)} rated {min_rating}+ or played {min_plays}+ times, with an MBID)")
    # Mega-hit seeds say little about this listener's taste (their neighbours are
    # other mega-hits), so they count less: full weight up to ~3k listeners.
    seed_users = popularity([r["mbid"] for r in picks])
    for n, r in enumerate(picks, 1):
        res = http_json(f"https://labs.api.listenbrainz.org/similar-recordings/json?recording_mbids={r['mbid']}"
                        f"&algorithm={SIMILAR_ALGO}", min_gap=0.5, ttl=14 * 86400, quiet=True) or []
        like = liking(r["rating"], r["plays"], min_rating, min_plays)
        like /= 1 + max(0.0, math.log10(seed_users.get(r["mbid"], 0) + 1) - 3.5)
        why = ", ".join(x for x in (f"rated {r['rating']}" if r["rating"] else "", f"{r['plays']} plays" if r["plays"] >= min_plays else "") if x)
        res = res if isinstance(res, list) else []
        # Scores are much larger for popular seeds; scale each seed to its own best
        # neighbour so every liked song has a comparable say.
        top_score = max((float(x.get("score", 0)) for x in res), default=0.0) or 1.0
        for s in res:
            merge(store, s.get("artist_credit_name", ""), s.get("recording_name", ""), mbid=s.get("recording_mbid", ""),
                  source="similar", detail=f"{r['artist']} - {r['title']} ({why})",
                  weight=float(s.get("score", 0)) / top_score * like)
        if n % 25 == 0 or n == len(picks):
            log(f"  similar songs: {n}/{len(picks)} seeds")
    dropped = prune_owned(store, con)
    top = sorted(store, key=lambda k: score(store[k]), reverse=True)[:300]
    log(f"recommend: looking up listener counts for the top {len(top)}...")
    add_popularity(store, top)
    save_store(store)
    write_report(store)
    log(f"recommend: {len(store)} songs to try ({dropped} already owned, dropped) -> {host(PAGE)}  (text: {host(REPORT)})")
    mark_output(REPORT, PAGE)
