"""The larger models (Hugging Face, PyTorch; GPU when available), used by pipeline.py.

- CLAP (laion/larger_clap_general): maps audio and text into one space, so a
  description like "sad piano ballad" can be matched against songs. Its audio
  embedding also complements the EffNet one for similarity.
  (laion/larger_clap_music is not used: its text branch is broken on the Hub,
  every sentence gets the same embedding.)
- MAEST (mtg-upf/discogs-maest-30s-pw-129e-519l): a transformer trained on
  Discogs; scores 519 styles and is more accurate than EffNet's 400.

Both look at the middle 30 seconds. Model inputs are prepared on the CPU
(`features`) and the models run separately (`embed` / `styles`), so worker
processes can prepare while one process runs the models. The MAEST input is
computed here with transformers' audio utilities instead of running the repo's
custom feature-extractor code.
"""

from __future__ import annotations

import numpy as np

DEEP_VERSION = 2  # 2: audio at its own level (1 was +6 dB and clipped)
CLAP_ID = "laion/larger_clap_general"
MAEST_ID = "mtg-upf/discogs-maest-30s-pw-129e-519l"
SEGMENT = 30.0


def ensure_columns(con) -> None:
    have = {r[1] for r in con.execute("PRAGMA table_info(features)")}
    # clap_w / maest_w: per-window results ([analysis] windows), `windows` of them, float16.
    for col, typ in (("clap", "BLOB"), ("maest", "BLOB"), ("deep_version", "INTEGER"), ("deep_err", "TEXT"),
                     ("clap_w", "BLOB"), ("maest_w", "BLOB"), ("windows", "INTEGER"), ("windows_err", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE features ADD COLUMN {col} {typ}")
    con.commit()


def pretrained(cls, model_id: str, **kw):
    """Load from the local Hugging Face cache first; download only if it was
    never fetched. Hugging Face otherwise checks online on every load, which
    retries for minutes (and then fails) without internet."""
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kw)
    except Exception:  # not cached yet (or incomplete): download once
        return cls.from_pretrained(model_id, **kw)


class Clap:
    """CLAP model wrapper; text encoding is also used by build/find."""

    def __init__(self, device: str = "cpu", model: bool = True):
        from transformers import ClapModel, ClapProcessor

        self.device = device
        self.proc = pretrained(ClapProcessor, CLAP_ID)
        # No use_safetensors here: this repo's main revision ships pytorch_model.bin only,
        # and forcing safetensors pulls them from a separate conversion revision, which
        # then can't be loaded without internet.
        self.model = pretrained(ClapModel, CLAP_ID).eval().to(device) if model else None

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
        self.model = pretrained(ASTForAudioClassification, MAEST_ID, use_safetensors=True).eval().to(device) if model else None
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


