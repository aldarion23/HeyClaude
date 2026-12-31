import asyncio
import math
import threading
import time

import numpy as np

from heyclaude.speaker import PiperSpeaker


class Stage:
    """A fake voice and loudspeaker the test controls clip by clip."""

    def __init__(self):
        self.played: list[str] = []
        self.release = threading.Semaphore(0)     # one permit lets one clip finish
        self.halted = threading.Event()
        self.now = 100.0

    def synth(self, text: str):
        if text == "BROKEN":
            raise RuntimeError("cannot say that")
        return np.full(4, len(self.played), dtype=np.float32), 22050, text

    def play(self, samples, rate) -> None:
        self.played.append(self._texts.pop(0))
        while not self.halted.is_set():
            if self.release.acquire(timeout=0.01):
                return

    def halt(self) -> None:
        self.halted.set()


def make():
    stage = Stage()
    stage._texts = []

    def synth(text):
        samples, rate, _ = stage.synth(text)
        stage._texts.append(text)
        return samples, rate

    speaker = PiperSpeaker(synth=synth, play=stage.play, halt=stage.halt, clock=lambda: stage.now)
    return stage, speaker


def wait_until(condition, timeout=2.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_never_spoken_means_minus_infinity():
    _, speaker = make()
    assert speaker.last_audio_end == -math.inf


def test_sentences_play_in_order_and_end_time_is_recorded():
    stage, speaker = make()
    for s in ("one", "two", "three"):
        speaker.say(s)
    assert speaker.last_audio_end == math.inf
    stage.release.release(); stage.release.release()
    wait_until(lambda: stage.played == ["one", "two", "three"])
    assert speaker.last_audio_end == math.inf           # the third is still playing
    stage.now = 123.0
    stage.release.release()
    wait_until(lambda: speaker.last_audio_end == 123.0)


def test_stop_drops_the_queue_and_cuts_the_audio():
    stage, speaker = make()
    for s in ("one", "two", "three"):
        speaker.say(s)
    wait_until(lambda: stage.played == ["one"])
    stage.now = 111.0
    speaker.stop()
    assert stage.halted.is_set()
    assert speaker.last_audio_end == 111.0
    time.sleep(0.1)
    assert stage.played == ["one"]


def test_speaking_again_after_stop_works():
    stage, speaker = make()
    speaker.say("one")
    wait_until(lambda: stage.played == ["one"])
    speaker.stop()
    time.sleep(0.05)                 # let the fake loudspeaker notice the halt, as a real one does
    stage.halted.clear()
    speaker.say("again")
    wait_until(lambda: stage.played == ["one", "again"])
    assert speaker.last_audio_end == math.inf
    stage.release.release()
    wait_until(lambda: speaker.last_audio_end != math.inf)


def test_a_sentence_that_cannot_be_synthesized_is_skipped():
    stage, speaker = make()
    for s in ("one", "BROKEN", "three"):
        speaker.say(s)
    stage.release.release(); stage.release.release()
    wait_until(lambda: speaker.last_audio_end != math.inf)
    assert stage.played == ["one", "three"]


async def test_drained_resolves_when_everything_was_spoken():
    stage, speaker = make()
    speaker.say("one")
    waiter = asyncio.ensure_future(speaker.drained())
    await asyncio.sleep(0.05)
    assert not waiter.done()
    stage.release.release()
    await asyncio.wait_for(waiter, 2)


async def test_drained_resolves_on_stop():
    stage, speaker = make()
    speaker.say("one")
    waiter = asyncio.ensure_future(speaker.drained())
    await asyncio.sleep(0.05)
    speaker.stop()
    await asyncio.wait_for(waiter, 2)


async def test_drained_on_an_idle_speaker_returns_at_once():
    _, speaker = make()
    await asyncio.wait_for(speaker.drained(), 0.5)
