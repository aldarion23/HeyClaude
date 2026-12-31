import asyncio

import numpy as np

from heyclaude.speaker import PiperSpeaker


def _speaker(played):
    return PiperSpeaker(synth=lambda text: (np.zeros(10, np.float32), 22050),
                        play=lambda samples, rate: played.append((len(samples), rate)), halt=lambda: None)


async def _say(speaker, *sentences):
    for s in sentences:
        speaker.say(s)
    await asyncio.wait_for(speaker.drained(), 5)


async def test_a_chosen_voice_changes_what_is_played():
    played = []
    speaker = _speaker(played)
    speaker.set_converter(lambda samples, rate: (np.zeros(20, np.float32), 40000))
    await _say(speaker, "hi")
    assert played == [(20, 40000)]


async def test_back_to_normal_voice():
    played = []
    speaker = _speaker(played)
    speaker.set_converter(lambda samples, rate: (np.zeros(20, np.float32), 40000))
    speaker.set_converter(None)
    await _say(speaker, "hi")
    assert played == [(10, 22050)]


async def test_a_failing_voice_falls_back_to_normal_and_reports_once():
    played, reports = [], []

    def broken(samples, rate):
        raise RuntimeError("model broke")

    speaker = _speaker(played)
    speaker.set_converter(broken, on_failure=lambda: reports.append(1))
    await _say(speaker, "one", "two")
    assert played == [(10, 22050), (10, 22050)]
    assert reports == [1]
