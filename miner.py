"""playlist-miner command line. Run through mine.cmd (Docker)."""

import argparse
import os
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))


def main():
    ap = argparse.ArgumentParser(prog="mine", description="Local music database and playlist generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    # -o / -b: the launcher opens the text result in $EDITOR / the HTML page in the browser.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-o", "--open", action="store_true", help="open the text result in $EDITOR when done")
    common.add_argument("-b", "--browser", action="store_true", help="open the HTML page in the default browser when done")
    common.add_argument("--offline", action="store_true", help="no network: use saved copies of web data only")
    common.add_argument("--refresh", action="store_true", help="fetch web data again even if the saved copy is recent")
    _add = sub.add_parser
    sub.add_parser = lambda *a, **k: _add(*a, parents=[common], **k)

    p = sub.add_parser("update", help="scan + enrich + analyze + build (the usual command)")
    p.add_argument("--workers", type=int, default=0, help="analysis worker processes (fewer = less memory)")

    p = sub.add_parser("scan", help="read tags into the database")
    p.add_argument("--rescan", action="store_true")

    # One pass per song: DSP + EffNet, then CLAP + MAEST from the same read.
    # "deep" is kept as an alias of "analyze" for older habits.
    for name in ("analyze", "deep"):
        p = sub.add_parser(name, help="analyse the audio of new songs: tempo/key, EffNet, CLAP, MAEST (resumable)")
        p.add_argument("--workers", type=int, default=0, help="worker processes (fewer = less memory)")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--retry-failed", action="store_true")

    sub.add_parser("enrich", help="fetch ListenBrainz play counts and MusicBrainz genre tags")

    p = sub.add_parser("build", help="regenerate the automatic playlists set in settings.toml")
    p.add_argument("families", nargs="*", help="build only these once, even if turned off (e.g. era); not refilled")
    p.add_argument("--dry-run", action="store_true", help="print what would be made, write nothing")

    p = sub.add_parser("radio", help="playlist of songs that sound like a seed song")
    p.add_argument("seed", help="part of a title or 'artist - title'")
    p.add_argument("--size", type=int, default=None, help="most songs (default: settings.toml [build.radio] size)")

    p = sub.add_parser("find", help="playlists from descriptions, e.g. 'sad piano for late night'")
    p.add_argument("queries", nargs="+")
    p.add_argument("--size", type=int, default=60)

    p = sub.add_parser("crowd", help="playlist from public Deezer/ListenBrainz playlists on a theme")
    p.add_argument("themes", nargs="+")
    p.add_argument("--playlists", type=int, default=None, help="public playlists per source (default: settings.toml [crowd])")
    p.add_argument("--size", type=int, default=None, help="most songs (default: settings.toml [crowd]); fewer if evidence runs out")
    p.add_argument("--no-expand", action="store_true", help="only songs public playlists or tags vouch for")

    p = sub.add_parser("recommend", help="'try these' suggestions; optionally around a theme, artist or song")
    p.add_argument("query", nargs="?", help='e.g. "dreamy shoegaze" or an artist/song in your library')
    p.add_argument("--seeds", type=int, default=150, help="how many of your rated songs to find neighbours for")
    p.add_argument("--min-rating", type=int, default=6, help="lowest RATING used as a seed (1-10)")
    p.add_argument("--min-plays", type=int, default=3, help="plays that make a song a seed (one-off listens don't)")

    p = sub.add_parser("storage", help="report which FLACs could become MP3 (lossy-source check + ratings); changes nothing")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="only measure this many new FLACs (for a quick look)")

    sub.add_parser("stats", help="show what the database knows")

    p = sub.add_parser("dashboard", help="write data/dashboard.html: library overview, sound map, stats, report links")
    p.add_argument("--remap", action="store_true", help="recompute the sound map from scratch (new layout)")

    a = ap.parse_args()
    if a.open:
        os.environ["MINE_OPEN"] = "1"
    if a.browser:
        os.environ["MINE_BROWSER"] = "1"
    # Read by pm.common at import, so set before the imports below.
    if a.offline:
        os.environ["MINE_OFFLINE"] = "1"
    if a.refresh:
        os.environ["MINE_REFRESH"] = "1"
    from pm import build, crowd, enrich, pipeline, scan

    if a.cmd in ("scan", "update"):
        scan.scan(getattr(a, "rescan", False))
    if a.cmd in ("enrich", "update"):
        enrich.enrich()
    if a.cmd in ("analyze", "deep", "update"):
        pipeline.run(a.workers, getattr(a, "limit", 0), getattr(a, "retry_failed", False))
    if a.cmd in ("build", "update"):
        build.build(dry_run=getattr(a, "dry_run", False), only=getattr(a, "families", None) or None)
    if a.cmd == "radio":
        build.radio_cmd(a.seed, a.size)
    if a.cmd == "find":
        build.find_cmd(a.queries, a.size)
    if a.cmd == "crowd":
        for t in a.themes:
            crowd.crowd(t, a.playlists, a.size, expand=not a.no_expand)
    if a.cmd == "recommend":
        from pm import recommend

        if a.query:
            recommend.focus(a.query, min(a.seeds, 40) if a.seeds == 150 else a.seeds, a.min_rating, a.min_plays)
        else:
            recommend.recommend(a.seeds, a.min_rating, a.min_plays)
    if a.cmd == "storage":
        from pm import storage

        storage.report(a.workers, a.limit)
    if a.cmd == "stats":
        build.stats()
    if a.cmd == "dashboard":
        from pm import dashboard

        dashboard.build_page(a.remap)


if __name__ == "__main__":
    main()
