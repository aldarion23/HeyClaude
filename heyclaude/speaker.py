"""Speaks sentences in order with a local neural voice; can be cut off at any moment."""
import asyncio
import logging
import math
import queue
import sys
import threading
import time
from typing import Callable

import numpy as np

from .config import VOICE, VOICE_DIR

log = logging.getLogger(__name__)

Synth = Callable[[str], tuple[np.ndarray, int]]


def _piper_synth() -> Synth:
    from piper_tts import PiperVoice
    from piper_tts.download_voices import download_voice
    path = VOICE_DIR / f"{VOICE}.onnx"
    if not path.exists():
        VOICE_DIR.mkdir(parents=True, exist_ok=True)
        download_voice(VOICE, VOICE_DIR)
    voice = PiperVoice.load(path)

    def synth(text: str) -> tuple[np.ndarray, int]:
        chunks = list(voice.synthesize(text))
        return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate

    return synth


class PiperSpeaker:
    """Implements SpeakerPort. The next sentence is synthesized while the current one plays."""

    def __init__(self, synth: Synth | None = None, play: Callable[[np.ndarray, int], None] | None = None,
                 halt: Callable[[], None] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        if play is None or halt is None:
            from .audio_out import Output
            output = Output()
            play, halt = output.play, output.halt
        self._synth = synth or _piper_synth()
        self._play, self._halt, self._clock = play, halt, clock
        self._convert: Callable[[np.ndarray, int], tuple[np.ndarray, int]] | None = None
        self._convert_failed: Callable[[], None] = lambda: None
        self._lock = threading.Lock()
        self._generation = 0                 # bumped by stop(); older work is discarded
        self._pending = 0                    # sentences queued or playing
        self._last_end = -math.inf
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        self._texts: queue.Queue = queue.Queue()
        self._clips: queue.Queue = queue.Queue()
        threading.Thread(target=self._synth_loop, name="speaker-synth", daemon=True).start()
        threading.Thread(target=self._play_loop, name="speaker-play", daemon=True).start()

    @property
    def last_audio_end(self) -> float:
        with self._lock:
            return math.inf if self._pending else self._last_end

    def say(self, sentence: str) -> None:
        with self._lock:
            self._pending += 1
            generation = self._generation
        self._texts.put((generation, sentence))

    def set_converter(self, convert: Callable[[np.ndarray, int], tuple[np.ndarray, int]] | None,
                      on_failure: Callable[[], None] = lambda: None) -> None:
        """Speak through a voice pack (see rvc.py), or None for the normal voice. If the pack
        fails, the sentence is spoken normally, the pack is dropped and on_failure is called."""
        self._convert, self._convert_failed = convert, on_failure

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            was_busy, self._pending = self._pending > 0, 0
            if was_busy:
                self._last_end = self._clock()
            waiters, self._waiters = self._waiters, []
        self._halt()
        self._release(waiters)

    async def drained(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            if not self._pending:
                return
            future = loop.create_future()
            self._waiters.append((loop, future))
        await future

    # ---- worker threads ------------------------------------------------------------

    def _synth_loop(self) -> None:
        while True:
            generation, text = self._texts.get()
            if generation != self._generation:
                continue
            try:
                samples, rate = self._synth(text)
            except Exception as exc:
                log.error("could not synthesize a sentence: %s: %s", type(exc).__name__, exc)
                self._finished(generation)
                continue
            convert = self._convert
            if convert is not None and generation == self._generation:
                try:
                    samples, rate = convert(samples, rate)
                except Exception as exc:
                    log.error("the voice pack failed, back to the normal voice: %s: %s", type(exc).__name__, exc)
                    if self._convert is convert:
                        self._convert = None
                    try:
                        self._convert_failed()
                    except Exception as failure:
                        log.error("could not report the voice pack failure: %s", failure)
            self._clips.put((generation, samples, rate))

    def _play_loop(self) -> None:
        while True:
            generation, samples, rate = self._clips.get()
            if generation != self._generation:
                continue
            try:
                self._play(samples, rate)
            except Exception as exc:
                log.error("playback failed: %s: %s", type(exc).__name__, exc)
            self._finished(generation)

    def _finished(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation:      # stop() already accounted for it
                return
            self._pending -= 1
            if self._pending:
                return
            self._last_end = self._clock()
            waiters, self._waiters = self._waiters, []
        self._release(waiters)

    @staticmethod
    def _release(waiters) -> None:
        for loop, future in waiters:
            loop.call_soon_threadsafe(lambda f=future: f.done() or f.set_result(None))


def main() -> None:
    """Manual check: python -m heyclaude.speaker "First sentence. Second sentence." """
    from .sentences import SentenceBuffer
    speaker = PiperSpeaker()
    buffer = SentenceBuffer()
    t = time.monotonic()
    for sentence in buffer.feed(" ".join(sys.argv[1:])) + buffer.flush():
        speaker.say(sentence)
    asyncio.run(speaker.drained())
    print(f"spoke in {time.monotonic() - t:.1f}s")


if __name__ == "__main__":
    main()
