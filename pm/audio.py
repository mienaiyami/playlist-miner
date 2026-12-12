"""Read a slice of a song as mono float32 at a given sample rate.

Docker Desktop reads Windows drives slowly (~37 MB/s measured), and decoders
that start at the beginning of the file read most of it to reach the middle.
soundfile (libsndfile) seeks straight to the slice for FLAC, WAV, Ogg/Opus and
MP3, reading only those bytes (~4x more songs/s here). Other formats (e.g.
m4a) fall back to Essentia's decoder.
"""

from __future__ import annotations

import numpy as np

# Audio is analysed at its own level: no gain, no clipping, as the models were
# trained. (Essentia's EasyLoader scales by 10^((replayGain + 6) / 20) and clips
# at +-1, so replayGain=0 meant +6 dB with clipped peaks; the fallback below
# passes -6 to get 0 dB. Analysis versions 1 used that boosted, clipped audio.)
_resamplers: dict[tuple[int, int], object] = {}


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    import essentia.standard as es

    key = (sr_in, sr_out)
    if key not in _resamplers:
        _resamplers[key] = es.Resample(inputSampleRate=sr_in, outputSampleRate=sr_out)
    return _resamplers[key](x)


def load_segment(path: str, start: float, length: float, sr: int) -> np.ndarray:
    """`length` seconds from `start` (seconds), mono, float32, at `sr` Hz."""
    try:
        import soundfile as sf

        with sf.SoundFile(path) as f:
            f.seek(min(int(start * f.samplerate), max(0, f.frames - 1)))
            x = f.read(int(length * f.samplerate), dtype="float32", always_2d=True)
            x = np.ascontiguousarray(x.mean(axis=1), dtype=np.float32)
            return _resample(x, f.samplerate, sr)
    except Exception:
        import essentia.standard as es

        return es.EasyLoader(filename=path, sampleRate=sr, startTime=start, endTime=start + length, replayGain=-6.0)()
