import sys
from pathlib import Path

import pytest

from heyclaude import autostart

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@pytest.fixture(autouse=True)
def startup_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(autostart, "startup_dir", lambda: tmp_path)
    return tmp_path


def test_enable_creates_the_shortcut(startup_folder):
    assert not autostart.is_enabled()
    autostart.enable()
    assert (startup_folder / "HeyClaude.lnk").is_file()
    assert autostart.is_enabled()


def test_shortcut_starts_the_program_without_a_console(startup_folder):
    autostart.enable()
    target, arguments, working_dir = autostart.read_shortcut(startup_folder / "HeyClaude.lnk")
    assert Path(target).name.lower() == "pythonw.exe"
    assert arguments == "-m heyclaude"
    assert (Path(working_dir) / "heyclaude" / "__init__.py").is_file()


def test_disable_removes_it_and_is_safe_to_repeat():
    autostart.enable()
    autostart.disable()
    assert not autostart.is_enabled()
    autostart.disable()
