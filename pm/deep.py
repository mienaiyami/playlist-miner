"""Second analysis pass with larger Hugging Face models (PyTorch; GPU when available).

- CLAP (laion/larger_clap_general): maps audio and text into one space, so a
  description like "sad piano ballad" can be matched against songs. Its audio
  embedding also complements the EffNet one for similarity.
  (laion/larger_clap_music is not used: its text branch is broken on the Hub,
  every sentence gets the same embedding.)
- MAEST (mtg-upf/discogs-maest-30s-pw-129e-519l): a transformer trained on
  Discogs; scores 519 styles and is more accurate than EffNet's 400.

Both look at the middle 30 seconds. On CPU, several worker processes each
decode and run the models. With a GPU (`mine gpu ...`), workers decode and prepare
model inputs and one process runs the models on the GPU. Results are stored next to the first
pass's in `features`; songs are processed once. The MAEST input is computed
here with transformers' audio utilities instead of running the repo's custom
feature-extractor code.
"""

from __future__ import annotations

import os
import time
from multiprocessing import Pool

import numpy as np

from .audio import load_segment
from .common import LIBRARY, db, kv_set

DEEP_VERSION = 2  # 2: audio at its own level (1 was +6 dB and clipped)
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

    def __init__(self, device: str = "cpu", model: bool = True):
        from transformers import ClapModel, ClapProcessor

        self.device = device
        self.proc = ClapProcessor.from_pretrained(CLAP_ID)
        self.model = ClapModel.from_pretrained(CLAP_ID, use_safetensors=True).eval().to(device) if model else None

    def text(self, texts: list[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = {k: v.to(self.device) for k, v in self.proc(text=texts, return_tensors="pt", padding=True).items()}
            t = self.model.get_text_features(**x)
        return torch.nn.functional.normalize(t, dim=-1).cpu().numpy()

    def features(self, a48: np.ndarray) -> dict:
        """Model input (CPU work, done in the decoding workers): three 10 s windows."""
        chunks = [a48[i : i + 480000] for i in range(0, max(1, len(a48) - 240000), 480000)][:3]
        return {k: v.numpy() for k, v in self.proc(audio=chunks, sampling_rate=48000, return_tensors="pt").items()}

    def embed(self, feats: dict) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = {k: torch.from_numpy(v).to(self.device) for k, v in feats.items()}
            e = self.model.get_audio_features(**x).mean(0)  # average of the windows
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


class Maest:
    def __init__(self, device: str = "cpu", model: bool = True):
        from transformers import ASTForAudioClassification
        from transformers.audio_utils import mel_filter_bank, window_function

        self.device = device
        self.model = ASTForAudioClassification.from_pretrained(MAEST_ID, use_safetensors=True).eval().to(device) if model else None
        self.window = window_function(512, "hann")
        # Same mel settings as the model's preprocessor_config.json / feature_extraction_maest.py.
        self.fb = mel_filter_bank(num_frequency_bins=257, num_mel_filters=96, min_frequency=0, max_frequency=8000,
                                  sampling_rate=16000, norm="slaney", mel_scale="slaney")

    def features(self, a16: np.ndarray) -> np.ndarray:
        """Model input (CPU work, done in the decoding workers)."""
        from transformers.audio_utils import spectrogram

        m = spectrogram(a16, window=self.window, frame_length=512, hop_length=256, power=2, mel_filters=self.fb,
                        min_value=1e-30, mel_floor=1e-30, pad_mode="constant").T
        m = np.log10(1 + m * 10000)[:1876]
        m = np.pad(m, ((0, 1876 - len(m)), (0, 0)))
        return ((m - 2.06755686098554) / (1.268292820667291 * 2)).astype(np.float32)

    def styles(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return torch.sigmoid(self.model(torch.from_numpy(x)[None].to(self.device)).logits[0]).cpu().numpy()


def _quiet_essentia():
    import essentia

    # Quiet before essentia.standard loads, or it prints an INFO line per process.
    essentia.log.infoActive = False
    essentia.log.warningActive = False
    import essentia.standard as es

    return es


def prepare(job):
    """Decode the middle 30 s and compute both models' inputs (all CPU work).
    Returns (job, clap input, maest input, error). Runs in the worker processes."""
    es, clap, maest = _W[0], _W[1], _W[2]
    tid, rel, duration = job
    try:
        start = max(0.0, (duration or 0) / 2 - SEGMENT / 2)
        a48 = load_segment(str(LIBRARY / rel), start, SEGMENT, 48000)
        if len(a48) < 48000:
            raise ValueError("audio too short")
        a16 = es.Resample(inputSampleRate=48000, outputSampleRate=16000)(a48)
        return job, clap.features(a48), maest.features(a16), None
    except Exception as e:
        return job, None, None, f"{type(e).__name__}: {e}"[:300]


def infer(clap: Clap, maest: Maest, prepared) -> dict:
    job, cx, mx, err = prepared
    res = {"track_id": job[0], "deep_version": DEEP_VERSION, "clap": None, "maest": None, "deep_err": err}
    if err is None:
        try:
            res["clap"] = clap.embed(cx).astype(np.float16).tobytes()
            res["maest"] = maest.styles(mx).astype(np.float16).tobytes()
        except Exception as e:
            res["deep_err"] = f"{type(e).__name__}: {e}"[:300]
    if res["deep_err"]:
        # Left without a version so the next run tries again (e.g. a file moved mid-run).
        res["deep_version"] = None
    return res


def _init_preparer():
    global _W
    import torch

    torch.set_num_threads(1)
    _W = (_quiet_essentia(), Clap(model=False), Maest(model=False))


def _init_cpu(threads: int):
    global _W
    import torch

    es = _quiet_essentia()
    torch.set_num_threads(threads)
    _W = (es, Clap(), Maest())


def _prepare_and_infer(job):
    return infer(_W[1], _W[2], prepare(job))


def gpu_device() -> str | None:
    """'cuda' when a usable GPU is visible (needs `mine gpu ...`), else None."""
    try:
        import torch

        if torch.cuda.is_available():
            # The GPU runtime ships without cuDNN's engine libraries (see mine.ps1 / mine.sh);
            # torch's own kernels are used instead, with identical results.
            torch.backends.cudnn.enabled = False
            return "cuda"
    except Exception:
        pass
    return None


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
    device = gpu_device()
    if device:
        # Workers decode and prepare model inputs; the models run once, on the GPU, here.
        workers = workers or max(1, cpus - 2)
        print(f"deep: {len(jobs)} songs on the GPU, {workers} CPU workers preparing audio (safe to stop; it resumes)")
        pool = Pool(workers, initializer=_init_preparer)  # started before CUDA is touched
        clap, maest = Clap(device), Maest(device)
        results = (infer(clap, maest, d) for d in pool.imap_unordered(prepare, jobs, chunksize=2))
    else:
        # Several small workers beat a few big ones here (measured: 7x2 threads ~0.8 songs/s on 16 cores).
        threads = threads or 2
        workers = workers or max(1, (cpus - 2) // threads)
        print(f"deep: {len(jobs)} songs on the CPU, {workers} workers x {threads} threads (safe to stop; it resumes)")
        pool = Pool(workers, initializer=_init_cpu, initargs=(threads,))
        results = pool.imap_unordered(_prepare_and_infer, jobs, chunksize=1)
    t0, done, failed = time.time(), 0, 0
    with pool:
        for res in results:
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
