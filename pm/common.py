"""Shared paths, text normalisation, the SQLite database and a cached HTTP client."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
DATA = APP / "data"
REPORTS = DATA / "reports"
# Docker sets these to its mount points (library is mounted read-only).
LIBRARY = Path(os.environ.get("LIBRARY", "/music"))
OUT = Path(os.environ.get("OUT", LIBRARY / "mined-playlists"))
# Where the playlists sit as seen from the library, used for relative paths.
PL_BASE = Path(os.environ.get("PL_BASE", LIBRARY / "mined-playlists"))
MODELS = Path(os.environ.get("MODELS", APP / "models"))
LB_USER = os.environ.get("LB_USER", "")
# File in the library root listing what scan skips (Syncthing .stignore syntax).
IGNORE_FILE = os.environ.get("IGNORE_FILE") or ".minerignore"
# Optional ListenBrainz user token (config.env, passed as an environment variable;
# never stored in the repo). Needed for metadata lookups by name.
LB_TOKEN = os.environ.get("LB_TOKEN", "")
SLASH = os.environ.get("PL_SLASH", "\\")
# Windows paths of the Docker mounts (set by mine.ps1 / mine.sh), so messages show paths
# that can be opened on the host instead of /app/..., /out/...
HOST_PATHS = [(Path(c), os.environ.get(h, "")) for c, h in (("/app", "HOST_APP"), ("/out", "HOST_OUT"), ("/music", "HOST_MUSIC"))]


def host(path) -> str:
    """Show a container path as the host (Windows) path when known."""
    p = Path(path)
    for cont, h in HOST_PATHS:
        if h:
            try:
                rel = p.relative_to(cont)
            except ValueError:
                continue
            return h.rstrip("\\/") + ("\\" + str(rel).replace("/", "\\") if str(rel) != "." else "")
    return str(p)


def mark_output(text_path, html_path=None) -> None:
    """Remember a command's main output for the launcher to open afterwards:
    -o the text version (in $EDITOR), -b the HTML page (in the default browser;
    falls back to the text file when the command has no page)."""
    paths = []
    if os.environ.get("MINE_OPEN"):
        paths.append(text_path)
    if os.environ.get("MINE_BROWSER"):
        paths.append(html_path or text_path)
    if paths:
        DATA.mkdir(exist_ok=True)
        (DATA / "open-after.txt").write_text("\n".join(dict.fromkeys(host(p) for p in paths)) + "\n", encoding="utf-8")


AUDIO_EXT = {".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wv", ".ape"}
# When one song exists in several formats, the lowest rank is used in playlists.
FORMAT_RANK = {".flac": 0, ".wv": 1, ".ape": 1, ".m4a": 2, ".opus": 3, ".ogg": 3, ".mp3": 4}
USER_AGENT = "playlist-miner/2.0 (personal script)"
HTTP_TTL = 7 * 24 * 3600


# ------------------------------------------------------------------ text keys

_PAREN_NOISE = re.compile(
    r"[\(\[][^\)\]]*(feat|ft\.|with |remaster|version|edit|mix|mono|stereo|live|explicit|deluxe|bonus|from |soundtrack)[^\)\]]*[\)\]]",
    re.I,
)
_DASH_NOISE = re.compile(r"\s+-\s+.*(remaster|version|edit|mix|mono|stereo|live).*$", re.I)
_ARTIST_SPLIT = re.compile(r"\s*(?:,|&|\bfeat\.?|\bft\.?|\bfeaturing\b|\bx\b|\band\b|;|/)\s*", re.I)
# Credits: these always separate artists ("Gorillaz; De La Soul", "Gorillaz ft Popcaan",
# "Odetari w/ Don Toliver", "Cuco × Clairo", "Crystal Castles vs. HEALTH")...
_CREDIT_STRONG = re.compile(r"\s*(?:;|\s/\s|×|\(?\bfeat\.?|\(?\bft\.?|\(?\bfeaturing\b|\bw/|\bvs\.?(?=\s)|\bmeets\b)\s*", re.I)
# ...these only sometimes ("Kendrick Lamar & SZA", but "Tyler, The Creator", "Florence + the Machine", "RY X").
_CREDIT_WEAK = re.compile(r"\s*(?:,|&|\+|\band\b|\bx\b|\bwith\b)\s*", re.I)
# Not artists: "(produced by Vaundy)"; "SawanoHiroyuki[nZk]:Aimer" credits the singer after the colon.
_CREDIT_NOISE = re.compile(r"\s*\((?:prod\.|produced by)[^)]*\)|(?<=\])\s*:.*$", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold()
    return " ".join(re.sub(r"[^\w]+", " ", s).split())


def title_key(title: str) -> str:
    t = _DASH_NOISE.sub("", _PAREN_NOISE.sub(" ", title or ""))
    return norm(t) or norm(title)


def artist_key(artist: str) -> str:
    first = _ARTIST_SPLIT.split((artist or "").strip(), maxsplit=1)[0]
    return norm(first) or norm(artist)


class ArtistNames:
    """The lead artist of a credit, using the library to tell names from lists.

    Picard's ARTISTS tag answers it exactly and is used when present. Without
    it: ";", feat./ft./featuring, "w/", "×", "vs.", "meets" and " / " always end
    the lead artist. "&", ",", "+", "and", "x" and "with" end it only when the
    part before it or the part right after it is credited on its own in
    the library: "Kendrick Lamar & SZA" is led by Kendrick Lamar, "Lady Gaga &
    Bruno Mars" by Lady Gaga when Bruno Mars has solo songs, while "Tyler, The
    Creator", "Florence + the Machine" and "Simon & Garfunkel" stay whole.
    Used for grouping and display; matching songs across sources keeps the
    context-free artist_key, whose values are stored.
    """

    def __init__(self, credits, named=()):
        """credits: every ARTIST credit; named: individual artist names known for
        sure (Picard's ARTISTS tag), which count as solo names too."""
        self.solo = {norm(self._first(c)) for c in credits if c} | {norm(n) for n in named if n}

    @staticmethod
    def _first(credit: str) -> str:
        credit = _CREDIT_NOISE.sub("", (credit or "").strip()).strip()
        return _CREDIT_STRONG.split(credit, maxsplit=1)[0].strip(" ,(") or credit

    def lead(self, credit: str, artists: list[str] | None = None) -> str:
        """artists: the file's ARTISTS tag; when present, its first name is the lead."""
        if artists:
            return artists[0].strip()
        first = self._first(credit)
        cuts = list(_CREDIT_WEAK.finditer(first))
        for k, m in enumerate(cuts):  # each connector in turn: "Sidewalks and Skeletons with X"
            left = first[:m.start()].strip()
            right = first[m.end():cuts[k + 1].start() if k + 1 < len(cuts) else None].strip()
            if left and (norm(left) in self.solo or norm(right) in self.solo):
                return left
        return first

    def key(self, credit: str, artists: list[str] | None = None) -> str:
        return norm(self.lead(credit, artists)) or norm(credit)


def text_key(artist: str, title: str) -> str:
    return f"{artist_key(artist)}|{title_key(title)}"


def safe_name(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", s).strip(" .") or "playlist"


# ------------------------------------------------------------------ database

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
  id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, sig TEXT,
  artist TEXT, title TEXT, album TEXT, albumartist TEXT, genre TEXT, year INTEGER,
  mbid TEXT, isrc TEXT, artist_mbid TEXT, duration REAL
);
CREATE TABLE IF NOT EXISTS features (
  track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
  version INTEGER, ok INTEGER, err TEXT,
  bpm REAL, bpm_conf REAL, key TEXT, scale TEXT, key_strength REAL, loudness REAL,
  danceable REAL, instrumental REAL, happy REAL, sad REAL, relaxed REAL, aggressive REAL,
  party REAL, acoustic REAL, electronic REAL, approachability REAL, engagement REAL,
  emb BLOB, genre BLOB, themes BLOB
);
CREATE TABLE IF NOT EXISTS tags (
  track_id INTEGER REFERENCES tracks(id) ON DELETE CASCADE,
  tag TEXT, weight REAL, source TEXT,
  PRIMARY KEY (track_id, tag, source)
);
CREATE TABLE IF NOT EXISTS listens (
  track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
  count INTEGER, last_ts INTEGER
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


def db() -> sqlite3.Connection:
    DATA.mkdir(exist_ok=True)
    con = sqlite3.connect(DATA / "library.db", timeout=120)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(tracks)")}
    if "rating" not in have:  # added later; scan fills it (TAGS_VERSION)
        con.execute("ALTER TABLE tracks ADD COLUMN rating INTEGER")
        con.commit()
    if "artists" not in have:  # Picard's ARTISTS tag as a JSON list; scan fills it (TAGS_VERSION 3)
        con.execute("ALTER TABLE tracks ADD COLUMN artists TEXT")
        con.commit()
    return con


def kv_get(con, key, default=None):
    r = con.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else default


def kv_set(con, key, value):
    con.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value)))


# ------------------------------------------------------------------ http

_last_call: dict[str, float] = {}


def _respect_rate_limit(host: str, headers) -> None:
    """ListenBrainz-style X-RateLimit headers: when few requests are left in the
    window, wait for it to reset instead of running into HTTP 429."""
    try:
        remaining = int(headers.get("X-RateLimit-Remaining", ""))
        reset_in = float(headers.get("X-RateLimit-Reset-In", "") or 0)
    except ValueError:
        return
    if remaining <= 5 and reset_in > 0:
        time.sleep(min(reset_in, 30) + 0.5)


# Network modes for this run (set by the --offline / --refresh options).
NET = {"offline": os.environ.get("MINE_OFFLINE") == "1", "refresh": os.environ.get("MINE_REFRESH") == "1"}
# How requests were answered this run: cache (fresh copy), fetched, stale (an
# old copy used because the site was unreachable), failed (no copy at all).
STATS: dict[str, int] = {"cache": 0, "fetched": 0, "stale": 0, "failed": 0}
_down: set[str] = set()  # sites found unreachable this run: no more waiting on them


def _cache_file(url: str, body: dict | None) -> Path:
    raw_key = url + (json.dumps(body, sort_keys=True) if body else "")
    return DATA / "http" / (hashlib.sha1(raw_key.encode()).hexdigest() + ".json")


def cache_age(url: str, body: dict | None = None) -> float | None:
    """Seconds since this request was last saved, or None if never."""
    f = _cache_file(url, body)
    return time.time() - f.stat().st_mtime if f.exists() else None


def _saved(f: Path, kind: str):
    if f.exists():
        STATS[kind] += 1
        return json.loads(f.read_text("utf-8"))
    STATS["failed"] += 1
    return None


def http_json(url: str, body: dict | None = None, min_gap: float = 0.2, ttl: int = HTTP_TTL, quiet: bool = False,
              auth: bool = False):
    """GET (or POST JSON) with a disk cache and a per-host delay; None on failure.

    A saved copy younger than ttl is used without asking the network. When a
    site cannot be reached, a saved copy of any age is used instead (the run
    keeps working offline), and the site is not tried again during this run.
    NET["offline"] uses saved copies only; NET["refresh"] ignores their age.
    quiet: don't print failures (for optional lookups).
    auth: send the ListenBrainz token. Only for endpoints that require it: LB
    counts token requests against the user's own allowance, which the scrobbler
    shares, while anonymous requests count against the IP address."""
    f = _cache_file(url, body)
    f.parent.mkdir(parents=True, exist_ok=True)
    host = urllib.parse.urlparse(url).netloc
    if NET["offline"]:
        return _saved(f, "cache")
    if ttl and f.exists() and not NET["refresh"] and time.time() - f.stat().st_mtime < ttl:
        return _saved(f, "cache")
    if host in _down:
        return _saved(f, "stale")
    data = None
    for attempt in range(4):
        wait = _last_call.get(host, 0) + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        try:
            headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
            if auth and LB_TOKEN and host == "api.listenbrainz.org":
                headers["Authorization"] = f"Token {LB_TOKEN}"
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as r:
                _last_call[host] = time.time()
                _respect_rate_limit(host, r.headers)
                if r.status == 204:
                    return None
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            _last_call[host] = time.time()
            if e.code in (429, 502, 503, 504) and attempt < 3:
                # Prefer the server's own hint for how long to wait.
                hint = e.headers.get("Retry-After") or e.headers.get("X-RateLimit-Reset-In") if e.headers else None
                try:
                    delay = min(float(hint), 60) + 0.5 if hint else 5 * (attempt + 1)
                except ValueError:
                    delay = 5 * (attempt + 1)
                time.sleep(delay)
                continue
            if not quiet:
                print(f"  ! HTTP {e.code} {url}", file=sys.stderr)
            return _saved(f, "stale") if e.code >= 500 else None
        except Exception as e:  # no connection, DNS, timeout
            if attempt == 0:
                time.sleep(2)
                continue
            _down.add(host)
            if not quiet:
                print(f"  ! {host} unreachable ({type(e).__name__}); using saved copies for the rest of this run",
                      file=sys.stderr)
            return _saved(f, "stale")
        # Deezer reports quota errors inside a 200 response.
        if isinstance(data, dict) and isinstance(data.get("error"), dict) and data["error"].get("code") == 4:
            time.sleep(5)
            continue
        break
    if data is None:
        return _saved(f, "stale")
    STATS["fetched"] += 1
    if ttl:
        f.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    return data
