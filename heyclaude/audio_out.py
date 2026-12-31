"""Blocking playback that can be cut short from another thread."""
import logging
import threading
import weakref
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

_BLOCK_S = 0.05
_audio_system = threading.RLock()          # held while writing audio and while restarting the audio system
_outputs: "weakref.WeakSet[Output]" = weakref.WeakSet()


def _open_stream(rate: int):
    import sounddevice as sd
    return sd.OutputStream(samplerate=rate, channels=1, dtype="float32")


def _reinitialize() -> None:
    import sounddevice as sd
    sd._terminate()
    sd._initialize()


def refresh_devices(reinitialize: Callable[[], None] = _reinitialize) -> None:
    """Restart the audio system so newly plugged devices are seen. Every loudspeaker stream is
    closed first (restarting underneath an open stream would leave it broken) and reopens on
    its next use."""
    with _audio_system:
        for output in list(_outputs):
            output.close()
        reinitialize()


class Output:
    """One loudspeaker stream. play() blocks until the clip ends or halt() is called."""

    def __init__(self, open_stream: Callable[[int], object] = _open_stream) -> None:
        self._open = open_stream
        self._halt = threading.Event()
        self._stream = None
        self._rate = 0
        _outputs.add(self)

    def play(self, samples: np.ndarray, rate: int) -> None:
        self._halt.clear()
        samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1, 1)
        try:
            self._write(samples, rate)
        except Exception as exc:
            # The device went away or the stream broke: start over once with a new stream.
            log.error("loudspeaker stream failed, reopening: %s: %s", type(exc).__name__, exc)
            self.close()
            self._write(samples, rate)

    def _write(self, samples: np.ndarray, rate: int) -> None:
        block = max(1, int(rate * _BLOCK_S))
        latency = 0.0
        for i in range(0, len(samples), block):
            if self._halt.is_set():
                with _audio_system:
                    if self._stream is not None:
                        self._stream.abort()            # drop what is buffered: silence now
                return
            with _audio_system:
                if self._stream is None or self._rate != rate:
                    self.close()
                    self._stream, self._rate = self._open(rate), rate
                if not self._stream.active:
                    self._stream.start()
                self._stream.write(samples[i:i + block])
                latency = self._stream.latency
        self._halt.wait(latency)                        # let the last buffered audio be heard

    def halt(self) -> None:
        self._halt.set()

    def close(self) -> None:
        with _audio_system:
            stream, self._stream = self._stream, None
            if stream is not None:
                try:
                    stream.close()
                except Exception as exc:
                    log.error("closing a loudspeaker stream failed: %s", exc)
