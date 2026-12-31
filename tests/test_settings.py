from heyclaude import settings


def test_missing_file_gives_no_settings(tmp_path):
    assert settings.load(tmp_path / "settings.json") == {}


def test_saved_settings_come_back(tmp_path):
    path = tmp_path / "deep" / "settings.json"
    settings.save({"voice": "Test voice"}, path)
    assert settings.load(path) == {"voice": "Test voice"}


def test_a_damaged_file_gives_no_settings(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{oops")
    assert settings.load(path) == {}
    path.write_text("[1]")
    assert settings.load(path) == {}
