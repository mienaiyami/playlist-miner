"""settings.toml: what to build and how (separate from config.env, which holds
machine-specific paths and secrets). Missing keys fall back to the defaults
here, so an older or partial file keeps working."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "settings.toml"

DEFAULTS = {
    "build": {
        "max_songs": 150,
        "skip_overlap": 0.75,
        "use_windows": False,  # use [analysis] windows where they exist
        "skip_longer_than": 0,  # seconds; longer files (mixes) stay out of generated playlists; 0 = off
        "vibe": {"enabled": True, "min_songs": 15, "threshold": 1.8},
        "sound": {"enabled": True, "groups": 15},
        "style": {"enabled": True, "max": 12, "min_songs": 40, "max_overlap": 0.6, "max_share": 0.08,
                  "skip": ["Vocal", "Ballad", "Instrumental", "Theme", "Experimental"]},
        "mood": {"enabled": True, "moods": ["happy", "sad", "relaxed", "energetic"]},
        "tempo": {"enabled": True, "lists": ["workout", "wind down", "focus"]},
        "era": {"enabled": False},
        "you": {"enabled": True},
        "radio": {"enabled": True, "count": 5, "size": 150},
        "crowd": {"enabled": False, "themes": []},
    },
    "crowd": {"playlists": 25, "size": 150, "cache_days": 7},
    # CLAP/MAEST hear the middle 30 s of each song. windows > 1 adds that many 30 s
    # windows spread over songs between the two lengths (seconds; 0 = no limit).
    "analysis": {"windows": 1, "windows_min_length": 0, "windows_max_length": 1200},
    "vibes": {},
}
FAMILIES = ["vibe", "crowd", "sound", "style", "mood", "tempo", "era", "you", "radio"]


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


def load() -> dict:
    s = copy.deepcopy(DEFAULTS)
    if FILE.exists():
        with open(FILE, "rb") as f:
            _merge(s, tomllib.load(f))
    return s
