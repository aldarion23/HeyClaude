import numpy as np
import pytest

from heyclaude import audio_out
from heyclaude.audio_out import Output


class FakeStream:
    def __init__(self, fail: bool = False):
        self.fail, self.active, self.closed, self.written, self.latency = fail, False, False, 0, 0.0

    def start(self): self.active = True
    def abort(self): self.active = False
    def close(self): self.closed = True

    def write(self, block):
        if self.fail or self.closed:
            raise RuntimeError("device lost")
        self.written += len(block)


def test_a_broken_stream_is_replaced_and_the_clip_still_plays():
    streams = [FakeStream(fail=True), FakeStream()]
    made = []
    out = Output(open_stream=lambda rate: made.append(streams[len(made)]) or made[-1])
    out.play(np.zeros(1000, np.float32), 22050)
    assert streams[0].closed
    assert streams[1].written == 1000


def test_a_stream_that_keeps_failing_raises_instead_of_looping():
    out = Output(open_stream=lambda rate: FakeStream(fail=True))
    with pytest.raises(RuntimeError):
        out.play(np.zeros(1000, np.float32), 22050)


def test_refreshing_devices_closes_open_streams_first_and_playback_recovers():
    made, order = [], []
    out = Output(open_stream=lambda rate: made.append(FakeStream()) or made[-1])
    out.play(np.zeros(100, np.float32), 22050)
    audio_out.refresh_devices(reinitialize=lambda: order.append(made[0].closed))
    assert order == [True]                      # the stream was closed before the audio system restarted
    out.play(np.zeros(100, np.float32), 22050)
    assert len(made) == 2 and made[1].written == 100
