"""One analysis pass per song: both model passes from a single read of the file.

Each worker process reads the middle of a song once (at the file's own sample
rate), runs the first pass on it (Essentia DSP + Discogs-EffNet, see
analyze.py) and prepares the inputs for CLAP and MAEST from the central 30 s of
the same audio (see deep.py). One process runs CLAP and MAEST, on the GPU when
there is one, else on the CPU. Songs only do the parts they still need, so
results are identical to running the two passes separately, with half the
file reads and one start-up.

Optional ([analysis] windows in settings.toml, off by default): CLAP and MAEST
also hear several 30 s windows spread over each song, for songs whose middle
may not be typical (long songs, songs with very different sections).
"""

from __future__ import annotations

import os
import time
from multiprocessing import Pool

from . import analyze as A
from . import deep as D
from .audio import load_native, resample
from .common import LIBRARY, db, kv_set

_W = None  # per worker: (analysis models, CLAP features, MAEST features)


def _init_worker():
    global _W
    import torch

    D._quiet_essentia()
    torch.set_num_threads(1)
    _W = (A.Models(1), D.Clap(model=False), D.Maest(model=False))


def prepare(job) -> dict:
    """Read once; first-pass results and/or CLAP/MAEST inputs for one song."""
    tid, rel, duration, need_a, need_d = job
    m, clap, maest = _W
    out = {"track_id": tid}
    try:
        start, length = A.segment(duration)
        x, sr = load_native(str(LIBRARY / rel), start, length)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:300]
        if need_a:
            out["a"] = {"version": A.VERSION, "ok": 0, "err": err}
        if need_d:
            out["d"] = (None, None, err)
        return out
    ok = True
    if need_a:
        try:
            out["a"] = dict(A.compute(m, resample(x, sr, 44100)), version=A.VERSION, ok=1, err=None)
        except Exception as e:
            out["a"] = {"version": A.VERSION, "ok": 0, "err": f"{type(e).__name__}: {e}"[:300]}
            ok = False
    if need_d and ok:
        try:
            # The deep pass's own slice: middle 30 s (or from the start of short songs),
            # cut from the audio already read.
            d_start = max(0.0, (duration or 0) / 2 - D.SEGMENT / 2)
            a = int(round((d_start - start) * sr))
            a48 = resample(x[a : a + int(D.SEGMENT * sr)], sr, 48000)
            if len(a48) < 48000:
                raise ValueError("audio too short")
            a16 = resample(a48, 48000, 16000)
            out["d"] = (clap.features(a48), maest.features(a16), None)
        except Exception as e:
            out["d"] = (None, None, f"{type(e).__name__}: {e}"[:300])
    return out


def window_starts(duration: float, n: int) -> list[float]:
    """Starts of n 30 s windows centred at evenly spread points (10/30/50/70/90 %
    for five); the middle one is the window the main pass uses."""
    return [max(0.0, min(duration - D.SEGMENT, duration * (k + 0.5) / n - D.SEGMENT / 2)) for k in range(n)]


def prepare_windows(job) -> tuple:
    """CLAP/MAEST inputs for every window of one song (optional, [analysis] windows)."""
    tid, rel, duration, n = job
    _, clap, maest = _W
    try:
        cx, mx = [], []
        for start in window_starts(duration, n):
            x, sr = load_native(str(LIBRARY / rel), start, D.SEGMENT)
            a48 = resample(x, sr, 48000)
            if len(a48) < 48000:
                raise ValueError("audio too short")
            cx.append(clap.features(a48))
            mx.append(maest.features(resample(a48, 48000, 16000)))
        return tid, cx, mx, None
    except Exception as e:
        return tid, None, None, f"{type(e).__name__}: {e}"[:300]


A_COLS = [c for c in A.COLS if c != "track_id"]


def _window_jobs(con) -> tuple[list, int]:
    """Songs that need windows under the current [analysis] settings."""
    from .settings import load as settings

    cfg = settings()["analysis"]
    n = int(cfg["windows"])
    if n <= 1:
        return [], n
    lo, hi = float(cfg["windows_min_length"]), float(cfg["windows_max_length"]) or 1e9
    rows = con.execute(
        "SELECT t.id, t.path, t.duration FROM tracks t JOIN features f ON f.track_id = t.id"
        " WHERE f.ok = 1 AND f.clap IS NOT NULL AND t.duration >= ? AND t.duration <= ?"
        " AND (f.windows IS NULL OR f.windows != ?) ORDER BY t.id", (lo, hi, n)).fetchall()
    return [(r[0], r[1], r[2], n) for r in rows], n


def run(workers: int = 0, limit: int = 0, retry_failed: bool = False) -> None:
    con = db()
    D.ensure_columns(con)
    kv_set(con, "styles", A.labels(A.EFFNET))
    kv_set(con, "themes", A.labels(A.THEMES))
    retry = " OR f.ok = 0" if retry_failed else ""
    rows = con.execute(
        "SELECT t.id, t.path, t.duration,"
        f" (f.track_id IS NULL OR COALESCE(f.version, 0) < ?{retry}) AS need_a,"
        " (f.deep_version IS NULL OR f.deep_version < ?) AS need_d,"
        " COALESCE(f.ok, 0) AS ok"
        " FROM tracks t LEFT JOIN features f ON f.track_id = t.id ORDER BY t.id",
        (A.VERSION, D.DEEP_VERSION)).fetchall()
    # Deep only for songs whose first pass succeeded (or is about to run).
    jobs = [(r[0], r[1], r[2], bool(r[3]), bool(r[4]) and (bool(r[3]) or r[5] == 1)) for r in rows]
    jobs = [j for j in jobs if j[3] or j[4]]
    if limit:
        jobs = jobs[:limit]
    # Optional windows: only for songs already analysed (new songs get theirs on the next run).
    wjobs, n_win = _window_jobs(con)
    if limit:
        wjobs = wjobs[: max(0, limit - len(jobs))]
    if not jobs and not wjobs:
        print("analyze: everything is up to date")
        return
    n_a, n_d = sum(j[3] for j in jobs), sum(j[4] for j in jobs)
    cpus = os.cpu_count() or 4
    workers = workers or max(1, cpus - 2)
    # Workers start before CUDA is touched (forking after it breaks them).
    pool = Pool(workers, initializer=_init_worker)
    device = D.gpu_device() or "cpu"
    clap = maest = None
    if n_d or wjobs:
        import torch

        if device == "cpu":
            torch.set_num_threads(max(2, cpus // 2))
        clap, maest = D.Clap(device), D.Maest(device)
    if jobs:
        print(f"analyze: {len(jobs)} songs ({n_a} first pass, {n_d} CLAP/MAEST on the {device.upper()}),"
              f" {workers} workers (safe to stop; it resumes)", flush=True)
    upsert = (f"INSERT INTO features (track_id, {', '.join(A_COLS)}) VALUES (:track_id, {', '.join(':' + c for c in A_COLS)})"
              f" ON CONFLICT(track_id) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in A_COLS)}")
    t0, done, failed = time.time(), 0, 0
    with pool:
        for out in pool.imap_unordered(prepare, jobs, chunksize=2) if jobs else ():
            if "a" in out:
                # Update in place: a whole-row replace would wipe the CLAP/MAEST columns.
                con.execute(upsert, {"track_id": out["track_id"], **{c: out["a"].get(c) for c in A_COLS}})
                failed += out["a"]["ok"] == 0
            if "d" in out:
                cx, mx, err = out["d"]
                res = D.infer(clap, maest, ((out["track_id"],), cx, mx, err))
                con.execute("UPDATE features SET clap = :clap, maest = :maest, deep_version = :deep_version,"
                            " deep_err = :deep_err WHERE track_id = :track_id", res)
                failed += res["deep_err"] is not None and "a" not in out
            done += 1
            if done % 25 == 0 or done == len(jobs):
                con.commit()
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)}  {rate:.1f} songs/s  ~{(len(jobs) - done) / rate / 60:.0f} min left"
                      f"  ({failed} failed)", flush=True)
        if wjobs:
            _run_windows(con, pool, clap, maest, wjobs, n_win, device)
    if n_d and not con.execute("SELECT 1 FROM kv WHERE key = 'maest_styles'").fetchone():
        cfg = maest.model.config
        kv_set(con, "maest_styles", [cfg.id2label[i] for i in range(len(cfg.id2label))])
    con.commit()


def _run_windows(con, pool, clap, maest, wjobs, n, device) -> None:
    """CLAP and MAEST for n windows across each song: stored next to the middle-only
    results (which stay), so `[build] use_windows` can be switched either way."""
    import numpy as np

    print(f"analyze: {n} windows for {len(wjobs)} songs ([analysis] windows, CLAP/MAEST on the {device.upper()};"
          " safe to stop, it resumes)", flush=True)
    t0, done, failed = time.time(), 0, 0
    for tid, cx, mx, err in pool.imap_unordered(prepare_windows, wjobs, chunksize=1):
        if err is None:
            try:
                W = np.stack([clap.embed(c) for c in cx]).astype(np.float16)
                G = np.stack([maest.styles(m) for m in mx]).astype(np.float16)
                con.execute("UPDATE features SET clap_w = ?, maest_w = ?, windows = ?, windows_err = NULL WHERE track_id = ?",
                            (W.tobytes(), G.tobytes(), n, tid))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:300]
        if err is not None:
            # Marked done with an error so it isn't retried every run (cleared when settings change n).
            con.execute("UPDATE features SET windows = ?, windows_err = ? WHERE track_id = ?", (n, err, tid))
            failed += 1
        done += 1
        if done % 25 == 0 or done == len(wjobs):
            con.commit()
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(wjobs)}  {rate:.1f} songs/s  ~{(len(wjobs) - done) / rate / 60:.0f} min left"
                  f"  ({failed} failed)", flush=True)
    con.commit()
