import json

import numpy as np
import pytest

from heyclaude import rvc


def _pack_files(folder, slug="Test-voice", **settings):
    data = {"name": "Test voice", "version": "v2", "pitch": True, "sample_rate": 40000, "frames": 600,
            "semitones": 0} | settings
    (folder / f"{slug}.rvc.json").write_text(json.dumps(data))
    (folder / f"{slug}.rvc.onnx").write_bytes(b"x")


def _sine(hz, seconds, rate):
    return (0.5 * np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


# ---- finding packs ------------------------------------------------------------------

def test_discover_finds_exported_packs_sorted_by_name(tmp_path):
    _pack_files(tmp_path, "b", name="Zed")
    _pack_files(tmp_path, "a", name="Alpha", semitones=-3, sample_rate=48000)
    packs = rvc.discover(tmp_path)
    assert [p.name for p in packs] == ["Alpha", "Zed"]
    assert packs[0].semitones == -3 and packs[0].sample_rate == 48000 and packs[0].frames == 600
    assert packs[0].path == tmp_path / "a.rvc.onnx"


def test_discover_skips_settings_without_a_model_file(tmp_path):
    _pack_files(tmp_path)
    (tmp_path / "Test-voice.rvc.onnx").unlink()
    assert rvc.discover(tmp_path) == []


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"name": "x"}',
                                  '{"name": "x", "version": "v9", "pitch": true, "sample_rate": 40000, "frames": 600}',
                                  '{"name": "x", "version": "v2", "pitch": true, "sample_rate": 0, "frames": 600}',
                                  '{"name": "x", "version": "v2", "pitch": true, "sample_rate": 40000, "frames": 600, "semitones": "high"}'])
def test_discover_skips_broken_settings(tmp_path, text):
    _pack_files(tmp_path)
    (tmp_path / "Test-voice.rvc.json").write_text(text)
    assert rvc.discover(tmp_path) == []


def test_discover_of_a_missing_folder_is_empty(tmp_path):
    assert rvc.discover(tmp_path / "nope") == []


# ---- sound helpers ------------------------------------------------------------------

def test_resample_keeps_duration_and_tone():
    out = rvc.resample(_sine(440, 1.0, 22050), 22050, 16000)
    assert len(out) == 16000
    expected = _sine(440, 1.0, 16000)
    assert np.corrcoef(out[500:-500], expected[500:-500])[0, 1] > 0.99


def test_resample_to_the_same_rate_changes_nothing():
    samples = _sine(440, 0.1, 16000)
    assert rvc.resample(samples, 16000, 16000) is samples


@pytest.mark.parametrize("hz", [90, 150, 240])
def test_pitch_of_a_steady_tone(hz):
    tone = _sine(hz, 0.5, 16000) + 0.3 * _sine(2 * hz, 0.5, 16000)
    f0 = rvc.track_pitch(tone, 50)
    assert len(f0) == 50
    assert np.all(np.abs(f0[5:-5] - hz) < 0.03 * hz)


def test_pitch_of_silence_and_noise_is_unvoiced():
    assert not rvc.track_pitch(np.zeros(8000, np.float32), 50).any()
    noise = np.random.default_rng(0).normal(0, 0.1, 8000).astype(np.float32)
    assert (rvc.track_pitch(noise, 50) == 0).mean() > 0.9


def test_coarse_pitch_is_1_for_unvoiced_and_rises_with_pitch():
    coarse = rvc.coarse_pitch(np.array([0, 50, 100, 200, 400, 1100, 5000], np.float32))
    assert coarse.dtype == np.int64
    assert coarse[0] == 1 and coarse[1] == 1 and coarse[-2] == 255 and coarse[-1] == 255
    assert list(coarse) == sorted(coarse) and len(set(coarse[1:5])) == 4


# ---- conversion ---------------------------------------------------------------------

class FakeModels:
    """Stands in for the two ONNX models: content gives 50 frames per second, the voice
    model returns its whole fixed window as a constant so the pieces can be told apart."""

    def __init__(self, pack):
        self.pack, self.feeds = pack, []

    def content(self, audio):
        assert audio.dtype == np.float32 and audio.ndim == 1
        return np.ones(((len(audio) - 400) // 320 + 1, 768), np.float32)

    def voice(self, feed):
        self.feeds.append(feed)
        return np.full(self.pack.frames * self.pack.sample_rate // 100, 0.1 * len(self.feeds), np.float32)


def _converter(tmp_path, **settings):
    _pack_files(tmp_path, **settings)
    pack = rvc.discover(tmp_path)[0]
    models = FakeModels(pack)
    return rvc.Converter(pack, models.content, models.voice), models


def test_convert_pads_a_short_sentence_to_the_window(tmp_path):
    convert, models = _converter(tmp_path)
    out, rate = convert(_sine(150, 2.0, 22050), 22050)
    assert rate == 40000
    assert abs(len(out) - 80000) <= 800                       # still two seconds
    feed, = models.feeds
    n = int(feed["phone_lengths"][0])
    assert 195 <= n <= 200
    assert feed["phone"].shape == (1, 600, 768) and feed["phone"].dtype == np.float32
    assert feed["phone"][0, :n].all() and not feed["phone"][0, n:].any()
    assert feed["pitch"].shape == (1, 600) and feed["pitch"].dtype == np.int64
    assert feed["pitchf"].shape == (1, 600) and feed["pitchf"].dtype == np.float32
    assert np.all(np.abs(feed["pitchf"][0, 10:n - 10] - 150) < 5)
    assert not feed["pitchf"][0, n:].any() and np.all(feed["pitch"][0, n:] == 1)
    assert feed["sid"].tolist() == [0]


def test_convert_shifts_pitch_by_the_packs_semitones(tmp_path):
    convert, models = _converter(tmp_path, semitones=12)
    convert(_sine(150, 1.0, 16000), 16000)
    assert np.all(np.abs(models.feeds[0]["pitchf"][0, 10:80] - 300) < 10)


def test_convert_without_pitch_feeds_no_pitch(tmp_path):
    convert, models = _converter(tmp_path, pitch=False)
    convert(_sine(150, 1.0, 16000), 16000)
    assert set(models.feeds[0]) == {"phone", "phone_lengths", "sid"}


def test_convert_splits_a_long_sentence_and_joins_the_pieces(tmp_path):
    convert, models = _converter(tmp_path)
    out, rate = convert(_sine(150, 14.0, 16000), 16000)
    assert len(models.feeds) == 3
    assert abs(len(out) - 14 * 40000) <= 800
    assert out[1000] == pytest.approx(0.1) and out[-1000] == pytest.approx(0.3)
    assert np.all(np.diff(out) >= -1e-6)                       # cross-faded, no jump back
    assert np.max(np.abs(np.diff(out))) < 0.001                # and no click


def test_convert_keeps_loud_output_within_range(tmp_path):
    _pack_files(tmp_path)
    pack = rvc.discover(tmp_path)[0]
    convert = rvc.Converter(pack, FakeModels(pack).content, lambda feed: np.full(240000, 3.0, np.float32))
    out, _ = convert(_sine(150, 1.0, 16000), 16000)
    assert np.max(np.abs(out)) <= 1.0


def test_convert_of_almost_nothing_returns_the_input(tmp_path):
    convert, models = _converter(tmp_path)
    tiny = np.zeros(100, np.float32)
    out, rate = convert(tiny, 16000)
    assert out is tiny and rate == 16000 and not models.feeds
