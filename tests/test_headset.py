import pytest

from heyclaude.app import same_headset


@pytest.mark.parametrize("mic, speakers, expected", [
    ("Microphone (PRO X 2 LIGHTSPEED)", "Speakers (PRO X 2 LIGHTSPEED)", True),
    ("Headset Microphone (Jabra Evolve 65)", "Headset Earphone (Jabra Evolve 65)", True),
    ("Microphone (Realtek USB Audio)", "Speakers (Realtek USB Audio)", False),      # a sound card, not a headset
    ("Microphone (Realtek(R) Audio)", "Speakers (Realtek(R) Audio)", False),
    ("Microphone (Yeti Stereo Microphone)", "Speakers (PRO X 2 LIGHTSPEED)", False),
    ("Microphone (HD Webcam)", "LG ULTRAGEAR (NVIDIA High Definition Audio)", False),
    ("", "", False),
])
def test_same_device_for_microphone_and_sound_means_a_headset(mic, speakers, expected):
    assert same_headset(mic, speakers) is expected
