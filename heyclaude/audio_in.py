"""Microphone capture, cut into utterances by a voice-activity detector."""
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import PAUSE_S, SAMPLE_RATE

log = logging.getLogger(__name__)

FRAME = 512                    # samples per frame (32 ms); the size the detector expects
PRE_ROLL_S = 0.2               # audio kept from just before speech was detected
TAIL_S = 0.2                   # silence kept after the last speech
SPEECH_THRESHOLD = 0.5
RETRY_S = 5.0                  # how often to retry a missing microphone
SILENT_STREAM_S = 2.0          # no frames for this long means the microphone is gone
SPEECH_START_S = 0.3           # this much speech counts as "the user has started talking"
PEEK_EVERY_S = 0.6             # while Claude speaks: how often to look for a spoken command
PEEK_WINDOW_S = 2.5            # ...and how much recent audio to look at


@dataclass
class Clip:
    samples: np.ndarray        # float32 mono at SAMPLE_RATE
    started: float             # when the speech began (time.monotonic)
    ended: float               # when the speech ended


class Segmenter:
    """Groups frames into utterances. Pure: no device, no model."""

    def __init__(self, pause_s: float | Callable[[], float] = PAUSE_S, min_speech_s: float = 0.25, max_s: float = 30.0) -> None:
        self._pause_s = pause_s if callable(pause_s) else lambda: pause_s      # may change while running
        self._min_speech_s = min_speech_s
        self._max_s = max_s
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, round(PRE_ROLL_S * SAMPLE_RATE / FRAME)))
        self.reset()

    def reset(self) -> None:
        self._pre_roll.clear()
        self._frames: list[np.ndarray] | None = None
        self._started = 0.0
        self._speech_end = 0.0
        self._speech_s = 0.0
        self._speech_frames = 0        # frames up to and including the last speech frame
        self._now = 0.0                # end time of the latest frame

    def push(self, frame: np.ndarray, is_speech: bool, t: float) -> Clip | None:
        """Add one frame that started at time t. Returns a Clip when an utterance is complete."""
        dt = len(frame) / SAMPLE_RATE
        self._now = t + dt
        if self._frames is None:
            if not is_speech:
                self._pre_roll.append(frame)
                return None
            self._frames = [*self._pre_roll, frame]
            self._pre_roll.clear()
            self._started, self._speech_end, self._speech_s = t, t + dt, dt
            self._speech_frames = len(self._frames)
            return None

        self._frames.append(frame)
        if is_speech:
            self._speech_end = t + dt
            self._speech_s += dt
            self._speech_frames = len(self._frames)
        paused = (t + dt) - self._speech_end >= self._pause_s()
        too_long = self._speech_end - self._started >= self._max_s
        if not (paused or too_long):
            return None
        clip = None
        if self._speech_s >= self._min_speech_s:
            keep = self._speech_frames + round(TAIL_S * SAMPLE_RATE / FRAME)
            samples = np.concatenate(self._frames[:keep]).astype(np.float32, copy=False)
            clip = Clip(samples, self._started, self._speech_end)
        self.reset()
        return clip

    @property
    def speech_seconds(self) -> float:
        """How much speech the utterance in progress has had so far (0 between utterances)."""
        return self._speech_s if self._frames is not None else 0.0

    def peek(self, window_s: float) -> Clip | None:
        """The last `window_s` seconds of the utterance in progress, or None between utterances."""
        if self._frames is None:
            return None
        count = max(1, round(window_s * SAMPLE_RATE / FRAME))
        frames = self._frames[-count:]
        samples = np.concatenate(frames).astype(np.float32, copy=False)
        return Clip(samples, self._now - len(samples) / SAMPLE_RATE, self._now)


class Microphone:
    """Listens on the default microphone and calls on_clip for each utterance.
    on_error(True) when the microphone is missing or lost, on_error(False) when it is back.

    While peeking() is true (Claude is speaking, so its voice may keep the utterance open),
    on_peek also gets the last PEEK_WINDOW_S seconds every PEEK_EVERY_S, so "Claude, stop"
    can be heard without waiting for a pause."""

    def __init__(self, on_clip: Callable[[Clip], None], on_error: Callable[[bool], None],
                 on_peek: Callable[[Clip], None] | None = None, peeking: Callable[[], bool] = lambda: False,
                 on_speech_start: Callable[[], None] | None = None,
                 listen: Callable[[Callable[[], None]], None] | None = None, retry_s: float = RETRY_S,
                 refresh: Callable[[], None] | None = None,
                 pause: Callable[[], float] | float = PAUSE_S) -> None:
        self._pause = pause
        self._on_clip = on_clip
        self._on_error = on_error
        self._on_peek = on_peek
        self._on_speech_start = on_speech_start
        self._peeking = peeking
        self._listen_once = listen or self._listen
        self._retry_s = retry_s
        self._refresh = refresh
        self.muted = False
        self._frames: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="microphone", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    def _run(self) -> None:
        failing = False

        def working_again() -> None:
            nonlocal failing
            if failing:
                failing = False
                self._on_error(False)

        while not self._stop.is_set():
            try:
                self._listen_once(working_again)
            except Exception as exc:               # no device, device unplugged, driver error
                log.error("microphone problem: %s: %s", type(exc).__name__, exc)
                if not failing:
                    failing = True
                    self._on_error(True)
                try:
                    (self._refresh or _refresh_devices)()
                except Exception as refresh_exc:
                    log.error("could not refresh audio devices: %s", refresh_exc)
                self._stop.wait(self._retry_s)

    def _listen(self, on_open: Callable[[], None]) -> None:
        import sounddevice as sd
        from .vad import Vad

        def callback(indata, _frames, _time, _status) -> None:
            self._frames.put((indata[:, 0].copy(), time.monotonic() - FRAME / SAMPLE_RATE))

        vad = Vad()
        segmenter = Segmenter(pause_s=self._pause)
        last_peek = 0.0
        announced = False              # on_speech_start already called for this utterance
        while not self._frames.empty():
            self._frames.get_nowait()
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=FRAME, callback=callback):
            opened = False
            while not self._stop.is_set():
                try:
                    frame, t = self._frames.get(timeout=SILENT_STREAM_S)
                except queue.Empty:
                    raise RuntimeError("the microphone stopped delivering audio") from None
                if not opened:
                    opened = True
                    on_open()
                if self.muted:
                    segmenter.reset()
                    continue
                is_speech = vad(frame) >= SPEECH_THRESHOLD
                clip = segmenter.push(frame, is_speech, t)
                if segmenter.speech_seconds == 0.0:
                    announced = False
                elif not announced and segmenter.speech_seconds >= SPEECH_START_S and self._on_speech_start:
                    announced = True
                    self._on_speech_start()
                if clip is not None:
                    vad.reset_states()
                    self._on_clip(clip)
                elif self._on_peek and t - last_peek >= PEEK_EVERY_S and self._peeking():
                    window = segmenter.peek(PEEK_WINDOW_S)
                    if window is not None and window.ended - window.started >= 1.0:
                        last_peek = t
                        self._on_peek(window)


def _refresh_devices() -> None:
    """Make the audio system look for devices again, so a re-plugged microphone is found."""
    from .audio_out import refresh_devices
    refresh_devices()


def main() -> None:
    """Manual check: print one line per utterance."""
    from .transcriber import Transcriber
    transcriber = Transcriber()
    clips: queue.Queue = queue.Queue()
    mic = Microphone(clips.put, lambda lost: print("mic lost" if lost else "mic back", flush=True))
    mic.start()
    print("Listening - speak; Ctrl+C to quit.", flush=True)
    try:
        while True:
            clip = clips.get()
            t = time.monotonic()
            utt = transcriber.transcribe(clip)
            print(f"{clip.ended - clip.started:4.1f}s speech, {time.monotonic() - t:.2f}s to transcribe: "
                  f"{utt.text if utt else '(dropped)'}", flush=True)
    except KeyboardInterrupt:
        mic.stop()


if __name__ == "__main__":
    main()
