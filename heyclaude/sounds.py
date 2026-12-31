"""The chimes, generated rather than shipped as files."""
from typing import Literal

import numpy as np

RATE = 22050


def _note(hz: float, seconds: float, volume: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    fade = np.minimum(1.0, np.minimum(t, seconds - t) / 0.02)      # 20 ms in and out: no clicks
    return (volume * fade * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def tone(name: Literal["wake", "sleep", "error", "working", "heard"]) -> np.ndarray:
    if name == "wake":
        return np.concatenate([_note(660, 0.14, 0.25), _note(990, 0.2, 0.25)])
    if name == "sleep":
        return np.concatenate([_note(660, 0.14, 0.25), _note(440, 0.2, 0.25)])
    if name == "error":
        return np.concatenate([_note(220, 0.15, 0.25), _note(220, 0.15, 0.25)])
    if name == "heard":
        return _note(880, 0.07, 0.12)          # a soft blip: "got it"
    if name == "working":
        return _note(520, 0.08, 0.08)
    raise ValueError(name)
