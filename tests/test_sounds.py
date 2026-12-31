import numpy as np
import pytest

from heyclaude.sounds import RATE, tone


def dominant_hz(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return float(np.fft.rfftfreq(len(samples), 1 / RATE)[spectrum.argmax()])


def halves(samples: np.ndarray):
    mid = len(samples) // 2
    return dominant_hz(samples[:mid]), dominant_hz(samples[mid:])


def test_wake_chime_rises():
    first, second = halves(tone("wake"))
    assert first < second


def test_sleep_chime_falls():
    first, second = halves(tone("sleep"))
    assert first > second


@pytest.mark.parametrize("name, max_seconds, max_peak", [
    ("wake", 0.4, 0.3), ("sleep", 0.4, 0.3), ("error", 0.5, 0.3), ("working", 0.15, 0.1), ("heard", 0.12, 0.15)])
def test_tones_are_short_quiet_and_click_free(name, max_seconds, max_peak):
    samples = tone(name)
    assert samples.dtype == np.float32
    assert 0.03 < len(samples) / RATE <= max_seconds
    assert 0.02 < np.abs(samples).max() <= max_peak
    assert abs(samples[0]) < 0.01 and abs(samples[-1]) < 0.01


def test_rate_is_22050():
    assert RATE == 22050
