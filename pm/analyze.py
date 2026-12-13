"""First-pass audio features, used by pipeline.py: tempo, key, loudness, EffNet.

Uses Essentia (DSP) and ONNX versions of Essentia's Discogs-EffNet models:
the network gives a 1280-d "sound" embedding and 400 Discogs style scores per
3-second patch, and small heads turn the embedding into moods, danceability,
voice/instrumental, etc. Only a central segment of each song is analysed
(`segment`); `compute` turns 44.1 kHz audio into the stored features.
"""

from __future__ import annotations

import json

import numpy as np

from .common import MODELS

VERSION = 2  # 2: audio at its own level (1 was +6 dB and clipped)
SEGMENT = 120.0  # seconds analysed from the middle of each song
# Binary heads: model file stem -> (column, positive class label)
BINARY = {
    "danceability-discogs-effnet-1": ("danceable", "danceable"),
    "voice_instrumental-discogs-effnet-1": ("instrumental", "instrumental"),
    "mood_happy-discogs-effnet-1": ("happy", "happy"),
    "mood_sad-discogs-effnet-1": ("sad", "sad"),
    "mood_relaxed-discogs-effnet-1": ("relaxed", "relaxed"),
    "mood_aggressive-discogs-effnet-1": ("aggressive", "aggressive"),
    "mood_party-discogs-effnet-1": ("party", "party"),
    "mood_acoustic-discogs-effnet-1": ("acoustic", "acoustic"),
    "mood_electronic-discogs-effnet-1": ("electronic", "electronic"),
}
REGRESSION = {
    "approachability_regression-discogs-effnet-1": "approachability",
    "engagement_regression-discogs-effnet-1": "engagement",
}
EFFNET = "discogs-effnet-bsdynamic-1"
THEMES = "mtg_jamendo_moodtheme-discogs-effnet-1"


def labels(stem: str) -> list[str]:
    return json.loads((MODELS / f"{stem}.json").read_text())["classes"]


class Models:
    def __init__(self, threads: int):
        import essentia

        # Quiet before essentia.standard loads, or it prints an INFO line per process.
        essentia.log.infoActive = False
        essentia.log.warningActive = False
        import essentia.standard as es
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        load = lambda stem: ort.InferenceSession(str(MODELS / f"{stem}.onnx"), so, providers=["CPUExecutionProvider"])
        self.es = es
        self.effnet = load(EFFNET)
        self.effnet_in = self.effnet.get_inputs()[0].name
        # ONNX outputs: "activations" = 400 Discogs style scores, "embeddings" = 1280-d sound vector.
        self.out_pred, self.out_emb = "activations", "embeddings"
        self.heads = {}
        for stem in list(BINARY) + list(REGRESSION) + [THEMES]:
            s = load(stem)
            self.heads[stem] = (s, s.get_inputs()[0].name, s.get_outputs()[0].name)
        self.mel = es.TensorflowInputMusiCNN()
        self.resample = es.Resample(inputSampleRate=44100, outputSampleRate=16000, quality=1)
        self.rhythm = es.RhythmExtractor2013(method="degara")
        self.key = es.KeyExtractor()

    def patches(self, audio16: np.ndarray) -> np.ndarray:
        frames = [self.mel(f) for f in self.es.FrameGenerator(audio16, frameSize=512, hopSize=256, startFromZero=True)]
        mel = np.asarray(frames, dtype=np.float32)
        if len(mel) < 128:
            mel = np.pad(mel, ((0, 128 - len(mel)), (0, 0)))
        starts = range(0, len(mel) - 128 + 1, 62)
        return np.stack([mel[s : s + 128] for s in starts])


def segment(duration: float) -> tuple[float, float]:
    """(start, length) in seconds of the part analysed: the middle SEGMENT
    seconds, or the whole song when it is shorter."""
    if duration and duration > SEGMENT:
        return duration / 2 - SEGMENT / 2, SEGMENT
    return 0.0, duration or 600.0


def compute(m: "Models", audio: np.ndarray) -> dict:
    """First-pass features for 44.1 kHz mono audio: DSP (tempo, key, loudness)
    and Discogs-EffNet (embedding, 400 styles) with its mood/theme heads."""
    res = {}
    if len(audio) < 44100 * 5:
        raise ValueError("audio too short")
    bpm, _, conf, _, _ = m.rhythm(audio)
    key, scale, strength = m.key(audio)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-9)
    x = m.patches(m.resample(audio))
    pred, emb = m.effnet.run([m.out_pred, m.out_emb], {m.effnet_in: x})
    res.update(bpm=float(bpm), bpm_conf=float(conf), key=key, scale=scale, key_strength=float(strength),
               loudness=20 * np.log10(rms))
    for stem, (s, i, o) in m.heads.items():
        p = s.run([o], {i: emb.astype(np.float32)})[0].mean(axis=0)
        if stem in BINARY:
            col, pos = BINARY[stem]
            res[col] = float(p[labels_cache(stem).index(pos)])
        elif stem in REGRESSION:
            res[REGRESSION[stem]] = float(p[0])
        else:
            res["themes"] = p.astype(np.float16).tobytes()
    res["emb"] = emb.mean(axis=0).astype(np.float16).tobytes()
    res["genre"] = pred.mean(axis=0).astype(np.float16).tobytes()
    return res


_labels: dict[str, list[str]] = {}


def labels_cache(stem: str) -> list[str]:
    if stem not in _labels:
        _labels[stem] = labels(stem)
    return _labels[stem]


COLS = ["track_id", "version", "ok", "err", "bpm", "bpm_conf", "key", "scale", "key_strength", "loudness",
        "danceable", "instrumental", "happy", "sad", "relaxed", "aggressive", "party", "acoustic", "electronic",
        "approachability", "engagement", "emb", "genre", "themes"]


