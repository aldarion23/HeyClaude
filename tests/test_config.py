from pathlib import Path

from heyclaude import config


def test_config_values_match_the_design():
    assert config.PAUSE_S == 0.8
    assert config.WORKING_SOUND_DELAY_S == 2.0
    assert config.RESUME_WINDOW_S == 900
    assert config.ECHO_GUARD_S == 0.3
    assert config.SAMPLE_RATE == 16000
    assert config.WHISPER_MODEL == "large-v3-turbo"
    assert config.LANGUAGE == "en"
    assert config.VOICE.startswith("en_")
    assert not hasattr(config, "VOICES")
    assert config.CWD == Path.home()
