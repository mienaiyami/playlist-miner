"""Storage report: which FLACs could become MP3 (V0 / 320) with little or no loss.

Report only: music files are never changed (convert with your own tools; scan
then follows the new file and keeps its analysis and playlist entries).

Per FLAC, three short slices (at 25 %, 50 % and 75 % of the song) are read and
their average power spectrum is measured. Lossy encoders (MP3, AAC, Opus...)
discard everything above a fixed frequency, which leaves a sharp "shelf"; a
FLAC with such a shelf was made from a lossy source, so converting it loses
nothing. Genuine recordings fade out gradually and reach near the top of the
band. Hi-res files whose content stops at ~22 kHz were upsampled from CD.

Groups (with the space each would save at V0, ~245 kb/s):
- safe: lossy source (shelf at <= 19.5 kHz): no quality to lose;
- probably fine: genuine, rated 1-5;
- your call: unrated (not rated yet, not "disliked"), rated 6-7, or a shelf
  near 20 kHz (likely a 320/V0 source);
- keep: rated 8-10.
"""

from __future__ import annotations

import os
import time
from multiprocessing import Pool

import numpy as np

from .common import LIBRARY, REPORTS, db, host, mark_output

VERSION = 1
SLICE = 20.0  # seconds per slice
FRAME = 8192
V0_KBPS = 245


def ensure_table(con) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS spectrum (
        track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
        version INTEGER, sig TEXT, rate INTEGER, cutoff REAL, cliff REAL, verdict TEXT, err TEXT)""")


def spectrum_db(path: str, duration: float) -> tuple[np.ndarray, int]:
    """Average power spectrum (dB per bin) of three slices, and the sample rate."""
    import soundfile as sf

    win = np.hanning(FRAME).astype(np.float32)
    acc, n = None, 0
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        for at in (0.25, 0.5, 0.75):
            start = max(0, int((duration or f.frames / rate) * at * rate) - int(SLICE * rate / 2))
            f.seek(min(start, max(0, f.frames - 1)))
            x = f.read(int(SLICE * rate), dtype="float32", always_2d=True).mean(axis=1)
            for i in range(0, len(x) - FRAME, FRAME // 2):
                p = np.abs(np.fft.rfft(x[i : i + FRAME] * win)) ** 2
                acc = p if acc is None else acc + p
                n += 1
    if not n:
        raise ValueError("audio too short")
    return 10 * np.log10(acc / n + 1e-20), rate


def find_shelf(p_db: np.ndarray, rate: int) -> tuple[float, float]:
    """(cutoff Hz, cliff dB): the highest frequency still carrying real content,
    and how far the spectrum drops just above it into near-silence (a lossy
    shelf drops tens of dB within a few hundred Hz; natural roll-off fades)."""
    hz = np.arange(len(p_db)) * rate / FRAME
    # Smooth over ~100 Hz; pad with edge values (zero padding would read as loud in dB).
    k = max(1, int(100 / (rate / FRAME))) | 1
    s = np.convolve(np.pad(p_db, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    ref = np.median(s[(hz > 2000) & (hz < 8000)])  # typical music level
    usable = hz < rate / 2 - 300  # the very top bins are edge effects
    content = np.where(usable & (s > ref - 60))[0]
    if not len(content):
        return float(hz[usable][-1]), 0.0
    cut = float(hz[content[-1]])
    below = s[(hz > cut - 700) & (hz < cut - 150)]
    above = s[usable & (hz > cut + 150) & (hz < cut + 700)]
    if not len(below) or not len(above):
        return cut, 0.0  # content reaches the top of the band: no shelf
    # A shelf ends in near-silence; a dip in genuine audio does not.
    cliff = float(below.mean() - above.mean()) if above.mean() < ref - 45 else 0.0
    return cut, cliff


def verdict(cut: float, cliff: float, rate: int) -> str:
    """Conservative: only clear shelves count, since 'lossy' invites conversion.
    Typical lossy cut-offs: ~16 kHz 128k, ~19 kHz 192k, ~20 kHz V0, ~20.5 kHz 320.
    A sharp edge at 21 kHz or above can be a mastering filter, so it stays genuine."""
    sharp = cliff >= 25
    if rate > 48000 and sharp and cut < 23000:
        return "upsampled"  # hi-res container, CD-rate content
    if sharp and cut <= 19500:
        return "lossy"
    if sharp and cut <= 20800:
        return "maybe-lossy"
    return "genuine"


def check_one(job):
    tid, rel, duration = job
    try:
        p, rate = spectrum_db(str(LIBRARY / rel), duration)
        cut, cliff = find_shelf(p, rate)
        return tid, rate, cut, cliff, verdict(cut, cliff, rate), None
    except Exception as e:
        return tid, None, None, None, None, f"{type(e).__name__}: {e}"[:300]


def measure(con, paths_like: str = "%.flac", workers: int = 0, limit: int = 0) -> None:
    """Measure files matching the pattern that are new or changed since last time."""
    ensure_table(con)
    jobs = [tuple(r) for r in con.execute(
        "SELECT t.id, t.path, t.duration FROM tracks t LEFT JOIN spectrum s ON s.track_id = t.id"
        " WHERE lower(t.path) LIKE ? AND (s.track_id IS NULL OR s.version < ? OR s.sig != t.sig)", (paths_like, VERSION))]
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        return
    workers = workers or max(1, (os.cpu_count() or 4) - 2)
    print(f"storage: measuring the spectrum of {len(jobs)} files with {workers} workers...", flush=True)
    sig = {r[0]: r[1] for r in con.execute("SELECT id, sig FROM tracks")}
    t0 = time.time()
    with Pool(workers) as pool:
        for n, (tid, rate, cut, cliff, v, err) in enumerate(pool.imap_unordered(check_one, jobs, chunksize=4), 1):
            con.execute("INSERT OR REPLACE INTO spectrum VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (tid, VERSION, sig.get(tid), rate, cut, cliff, v, err))
            if n % 100 == 0 or n == len(jobs):
                con.commit()
                rate_s = n / (time.time() - t0)
                print(f"  {n}/{len(jobs)}  {rate_s:.1f} files/s  ~{(len(jobs) - n) / rate_s / 60:.0f} min left", flush=True)
    con.commit()


GROUPS = ["safe", "probably fine", "your call", "keep"]


def flac_items(con) -> list[dict]:
    """Every measured FLAC with its verdict, group and the space V0 would save.
    Empty when `storage` has never run (the table does not exist yet)."""
    ensure_table(con)
    rows = con.execute(
        "SELECT t.path, t.artist, t.title, t.rating, t.duration, t.sig, COALESCE(l.count, 0) AS plays,"
        " s.rate, s.cutoff, s.cliff, s.verdict, s.err FROM tracks t JOIN spectrum s ON s.track_id = t.id"
        " LEFT JOIN listens l ON l.track_id = t.id WHERE lower(t.path) LIKE '%.flac'").fetchall()

    def group(r) -> str:
        if r["verdict"] in ("lossy", "upsampled"):
            return "safe"
        if r["rating"] is not None and r["rating"] >= 8:
            return "keep"
        if r["verdict"] == "genuine" and r["rating"] is not None and r["rating"] <= 5:
            return "probably fine"
        return "your call"

    out = []
    for r in rows:
        size = int(r["sig"].split(":")[0]) if r["sig"] else 0
        mp3 = int((r["duration"] or 0) * V0_KBPS * 1000 / 8)
        out.append(dict(group=group(r), path=r["path"], artist=r["artist"], title=r["title"], rating=r["rating"],
                        plays=r["plays"], rate=r["rate"], cutoff=r["cutoff"], cliff=r["cliff"],
                        verdict=r["verdict"] or "error", err=r["err"], size=size, saves=max(0, size - mp3)))
    return out


def report(workers: int = 0, limit: int = 0) -> None:
    con = db()
    measure(con, "%.flac", workers, limit)
    items = flac_items(con)
    order = GROUPS
    totals = {g: (sum(1 for i in items if i["group"] == g), sum(i["saves"] for i in items if i["group"] == g)) for g in order}

    REPORTS.mkdir(parents=True, exist_ok=True)
    txt = REPORTS / "storage.txt"
    L = ["# Storage: FLACs that could become MP3 (V0)", "",
         f"{len(items)} FLACs checked. Space saved at V0 (~{V0_KBPS} kb/s) per group:", ""]
    L += [f"  {g:14} {n:5} files  saves {b / 1e9:5.1f} GB" for g, (n, b) in totals.items()]
    for g in order:
        L += ["", f"## {g}", ""]
        for i in sorted((i for i in items if i["group"] == g), key=lambda i: -i["saves"]):
            L.append(f"{i['saves'] / 1e6:6.1f} MB  {i['verdict']:11} cut {(i['cutoff'] or 0) / 1000:4.1f} kHz"
                     f"  {'r' + str(i['rating']) if i['rating'] else '  '}  {i['path']}")
    txt.write_text("\n".join(L) + "\n", encoding="utf-8")

    from .html import Table, bar, write_page

    sections = []
    notes = {"safe": "Made from a lossy source (sharp cut-off), or a hi-res file with CD content: converting loses nothing.",
             "probably fine": "Genuine lossless that you rated 1-5.",
             "your call": "Unrated (not rated yet), rated 6-7, or a cut-off near 20 kHz (likely from a 320/V0 file).",
             "keep": "Rated 8-10."}
    for g in order:
        rows_g = sorted((i for i in items if i["group"] == g), key=lambda i: -i["saves"])
        sections.append(Table(f"{g}: {totals[g][0]} files, saves {totals[g][1] / 1e9:.1f} GB",
                              ["Saves MB", "Artist", "Title", "Rating", "Verdict", "Cut-off kHz", "Cliff dB", "File"],
                              [[round(i["saves"] / 1e6, 1), i["artist"], i["title"], i["rating"] or "", i["verdict"],
                                round((i["cutoff"] or 0) / 1000, 1), bar(max(0.0, i["cliff"] or 0), 60, f"{(i['cliff'] or 0):.0f}"),
                                i["path"]] for i in rows_g],
                              numeric={0, 3, 5, 6}, note=notes[g]))
    page = write_page(REPORTS / "storage.html", "Storage: FLAC to MP3 candidates", [
        f"{len(items)} FLACs checked; space each group would save as MP3 V0 (~{V0_KBPS} kb/s):",
        "  ·  ".join(f"{g}: {n} files, {b / 1e9:.1f} GB" for g, (n, b) in totals.items()),
        "Report only: nothing is changed. The verdict comes from the spectrum: lossy encoders leave a sharp "
        "cut-off ('cliff') where genuine recordings fade out gradually.",
    ], sections)
    for g, (n, b) in totals.items():
        print(f"  {g:14} {n:5} files  saves {b / 1e9:5.1f} GB")
    print(f"report -> {host(page)}  (text: {host(txt)})")
    mark_output(txt, page)
