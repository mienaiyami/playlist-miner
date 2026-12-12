"""Second analysis pass with larger Hugging Face models (PyTorch, CPU).

- CLAP (laion/larger_clap_general): maps audio and text into one space, so a
  description like "sad piano ballad" can be matched against songs. Its audio
  embedding also complements the EffNet one for similarity.
  (laion/larger_clap_music is not used: its text branch is broken on the Hub,
  every sentence gets the same embedding.)
- MAEST (mtg-upf/discogs-maest-30s-pw-129e-519l): a transformer trained on
  Discogs; scores 519 styles and is more accurate than EffNet's 400.

Both look at the middle 30 seconds. Results are stored next to the first
pass's in `features`; songs are processed once. The MAEST input is computed
here with transformers' audio utilities instead of running the repo's custom
feature-extractor code.
"""

from __future__ import annotations

import os
import time
from multiprocessing import Pool

import numpy as np

from .common import LIBRARY, db, kv_set

DEEP_VERSION = 1
CLAP_ID = "laion/larger_clap_general"
MAEST_ID = "mtg-upf/discogs-maest-30s-pw-129e-519l"
SEGMENT = 30.0
_W = None  # per-worker models


def ensure_columns(con) -> None:
    have = {r[1] for r in con.execute("PRAGMA table_info(features)")}
    for col, typ in (("clap", "BLOB"), ("maest", "BLOB"), ("deep_version", "INTEGER"), ("deep_err", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE features ADD COLUMN {col} {typ}")
    con.commit()


class Clap:
    """CLAP model wrapper; text encoding is also used by build/find."""

    def __init__(self):
        from transformers import ClapModel, ClapProcessor

        self.proc = ClapProcessor.from_pretrained(CLAP_ID)
        self.model = ClapModel.from_pretrained(CLAP_ID, use_safetensors=True).eval()

    def text(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            t = self.model.get_text_features(**self.proc(text=texts, return_tensors="pt", padding=True))
        return torch.nn.functional.normalize(t, dim=-1).numpy()

    def audio(self, a48: np.ndarray) -> np.ndarray:
        import torch

        # Three 10 s windows, averaged.
        chunks = [a48[i : i + 480000] for i in range(0, max(1, len(a48) - 240000), 480000)][:3]
        with torch.no_grad():
            e = self.model.get_audio_features(**self.proc(audio=chunks, sampling_rate=48000, return_tensors="pt")).mean(0)
        return torch.nn.functional.normalize(e, dim=-1).numpy()


class Maest:
    def __init__(self):
        from transformers import ASTForAudioClassification
        from transformers.audio_utils import mel_filter_bank, window_function

        self.model = ASTForAudioClassification.from_pretrained(MAEST_ID, use_safetensors=True).eval()
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]
        self.window = window_function(512, "hann")
        # Same mel settings as the model's preprocessor_config.json / feature_extraction_maest.py.
        self.fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=96, min_frequency=0, max_frequency=8000,
                                  sampling_rate=16000, norm="slaney", mel_scale="slaney")

    def styles(self, a16: np.ndarray) -> np.ndarray:
        import torch
        from transformers.audio_utils import spectrogram

        m = spectrogram(a16, window=self.window, frame_length=512, hop_length=256, power=2, mel_filters=self.fb,
                        min_value=1e-30, mel_floor=1e-30, pad_mode="constant").T
        m = np.log10(1 + m * 10000)[:1876]
        m = np.pad(m, ((0, 1876 - len(m)), (0, 0)))
        x = (m - 2.06755686098554) / (1.268292820667291 * 2)
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.tensor(x, dtype=torch.float32)[None]).logits[0]).numpy()


def _init(threads: int):
    global _W
    import essentia

    # Quiet before essentia.standard loads, or it prints an INFO line per process.
    essentia.log.infoActive = False
    essentia.log.warningActive = False
    import essentia.standard as es
    import torch
    torch.set_num_threads(threads)
    _W = (es, Clap(), Maest())


def deep_one(job):
    tid, rel, duration = job
    es, clap, maest = _W
    res = {"track_id": tid, "deep_version": DEEP_VERSION, "clap": None, "maest": None, "deep_err": None}
    try:
        start = max(0.0, (duration or 0) / 2 - SEGMENT / 2)
        a48 = es.EasyLoader(filename=str(LIBRARY / rel), sampleRate=48000, startTime=start, endTime=start + SEGMENT, replayGain=0)()
        if len(a48) < 48000:
            raise ValueError("audio too short")
        a16 = es.Resample(inputSampleRate=48000, outputSampleRate=16000)(a48)
        res["clap"] = clap.audio(a48).astype(np.float16).tobytes()
        res["maest"] = maest.styles(a16).astype(np.float16).tobytes()
    except Exception as e:
        # Left without a version so the next run tries again (e.g. a file moved mid-run).
        res["deep_err"] = f"{type(e).__name__}: {e}"[:300]
        res["deep_version"] = None
    return res


def deep(workers: int = 0, threads: int = 0, limit: int = 0) -> None:
    con = db()
    ensure_columns(con)
    jobs = [tuple(r) for r in con.execute(
        "SELECT t.id, t.path, t.duration FROM tracks t JOIN features f ON f.track_id = t.id"
        " WHERE f.ok = 1 AND (f.deep_version IS NULL OR f.deep_version < ?) ORDER BY t.id", (DEEP_VERSION,))]
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        print("deep: everything is up to date")
        return
    cpus = os.cpu_count() or 4
    # Several small workers beat a few big ones here (measured: 7x2 threads ~0.8 songs/s on 16 cores).
    threads = threads or 2
    workers = workers or max(1, (cpus - 2) // threads)
    print(f"deep: {len(jobs)} songs, {workers} workers x {threads} threads (safe to stop; it resumes)")
    t0, done, failed = time.time(), 0, 0
    with Pool(workers, initializer=_init, initargs=(threads,)) as pool:
        for res in pool.imap_unordered(deep_one, jobs, chunksize=1):
            con.execute("UPDATE features SET clap = :clap, maest = :maest, deep_version = :deep_version,"
                        " deep_err = :deep_err WHERE track_id = :track_id", res)
            done += 1
            failed += res["deep_err"] is not None
            if done % 25 == 0 or done == len(jobs):
                con.commit()
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)}  {rate:.1f} songs/s  ~{(len(jobs) - done) / rate / 60:.0f} min left  ({failed} failed)")
    if not con.execute("SELECT 1 FROM kv WHERE key = 'maest_styles'").fetchone():
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(MAEST_ID)
        kv_set(con, "maest_styles", [cfg.id2label[i] for i in range(len(cfg.id2label))])
    con.commit()
