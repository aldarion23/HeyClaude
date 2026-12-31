"""Tells speech from silence, one 32 ms frame at a time (the Silero model, run directly)."""
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE

MODEL = Path(__file__).resolve().parent / "assets" / "silero_vad.onnx"
_CONTEXT = 64                  # samples of the previous frame the model wants in front of each frame


class Vad:
    """vad(frame) -> how likely the 512-sample frame is speech, 0..1. Keeps state between frames."""

    def __init__(self, path: Path = MODEL) -> None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._rate = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset_states()

    def reset_states(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros((1, _CONTEXT), np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, np.asarray(frame, np.float32).reshape(1, -1)], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._rate})
        self._context = x[:, -_CONTEXT:]
        return float(np.asarray(out).reshape(-1)[0])
