import numpy as np
import pytest

from heyclaude.audio_in import Segmenter

FRAME = 512
DT = FRAME / 16000          # 0.032 s


def run(pattern, **kw):
    """pattern: list of (seconds, is_speech). Returns the clips and the end time."""
    seg = Segmenter(**kw)
    clips, t = [], 100.0
    for seconds, is_speech in pattern:
        for _ in range(round(seconds / DT)):
            clip = seg.push(np.zeros(FRAME, dtype=np.float32), is_speech, t)
            if clip is not None:
                clips.append(clip)
            t += DT
    return clips


def test_speech_then_a_pause_makes_one_clip():
    clips = run([(0.5, False), (1.0, True), (1.0, False)])
    assert len(clips) == 1
    clip = clips[0]
    first_speech = 100.0 + round(0.5 / DT) * DT
    assert clip.started == pytest.approx(first_speech)
    assert clip.ended == pytest.approx(first_speech + round(1.0 / DT) * DT)


def test_clip_is_emitted_once_the_pause_is_long_enough():
    assert run([(1.0, True), (0.7, False)]) == []
    assert len(run([(1.0, True), (0.9, False)])) == 1


def test_a_short_blip_is_not_an_utterance():
    assert run([(0.1, True), (1.5, False)]) == []


def test_a_short_gap_inside_speech_does_not_split():
    clips = run([(1.0, True), (0.5, False), (1.0, True), (1.0, False)])
    assert len(clips) == 1
    assert clips[0].ended - clips[0].started == pytest.approx(2.5, abs=0.05)


def test_two_utterances_make_two_clips():
    assert len(run([(1.0, True), (1.0, False), (1.0, True), (1.0, False)])) == 2


def test_very_long_speech_is_cut_at_the_maximum():
    clips = run([(31.0, True), (1.0, False)])
    assert len(clips) == 2
    assert clips[0].ended - clips[0].started == pytest.approx(30.0, abs=0.05)


def test_clip_audio_includes_a_little_before_the_speech_started():
    clip = run([(1.0, False), (1.0, True), (1.0, False)])[0]
    seconds = len(clip.samples) / 16000
    assert 1.0 + 0.15 <= seconds <= 1.0 + 0.2 + 0.35      # pre-roll, plus a short tail of silence
    assert clip.samples.dtype == np.float32


def test_peek_gives_the_latest_audio_of_the_utterance_in_progress():
    seg = Segmenter()
    assert seg.peek(2.0) is None
    t = 100.0
    for _ in range(round(3.0 / DT)):
        seg.push(np.ones(FRAME, dtype=np.float32), True, t)
        t += DT
    clip = seg.peek(2.0)
    assert len(clip.samples) / 16000 == pytest.approx(2.0, abs=0.04)
    assert clip.ended == pytest.approx(t, abs=0.04)
    assert clip.started == pytest.approx(t - 2.0, abs=0.04)


def test_peek_is_none_between_utterances():
    seg = Segmenter()
    seg.push(np.zeros(FRAME, dtype=np.float32), False, 1.0)
    assert seg.peek(2.0) is None


def test_how_long_the_current_utterance_has_had_speech():
    seg = Segmenter()
    assert seg.speech_seconds == 0.0
    for i in range(10):
        seg.push(np.zeros(FRAME, dtype=np.float32), True, 1.0 + i * DT)
    assert seg.speech_seconds == pytest.approx(10 * DT)


def test_the_pause_that_ends_an_utterance_can_change_while_running():
    from heyclaude.audio_in import FRAME, Segmenter
    import numpy as np
    pause = [2.0]
    seg = Segmenter(pause_s=lambda: pause[0])
    dt, t, frame = FRAME / 16000, 0.0, np.zeros(FRAME, np.float32)

    def feed(seconds, speech):
        nonlocal t
        clip = None
        for _ in range(round(seconds / dt)):
            clip = seg.push(frame, speech, t) or clip
            t += dt
        return clip

    assert feed(1.0, True) is None
    assert feed(1.5, False) is None                 # a thinking pause does not end the turn
    assert feed(1.0, True) is None
    assert feed(2.1, False) is not None
    pause[0] = 0.8
    feed(1.0, True)
    assert feed(0.9, False) is not None
