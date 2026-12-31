"""What the speech models run on, and falling back when the graphics card cannot be used."""
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from heyclaude import autostart, config, hardware, rvc, signin


def test_with_an_nvidia_card_recognition_tries_the_card_then_the_processor(monkeypatch):
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: ["somewhere"])
    monkeypatch.setattr(hardware, "prepare", lambda again=False: None)
    assert hardware.whisper_choices() == [(config.WHISPER_MODEL, "cuda", "float16"),
                                          (config.WHISPER_MODEL_CPU, "cpu", "int8")]


def test_without_an_nvidia_card_recognition_runs_on_the_processor(monkeypatch):
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 0)
    assert hardware.whisper_choices() == [(config.WHISPER_MODEL_CPU, "cpu", "int8")]


def test_an_nvidia_card_without_its_libraries_is_not_tried(monkeypatch):
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: [])
    assert hardware.whisper_choices() == [(config.WHISPER_MODEL_CPU, "cpu", "int8")]


def test_the_libraries_are_fetched_only_for_an_nvidia_card_that_lacks_them(monkeypatch):
    from heyclaude import nvidia_libs
    fetched = []
    monkeypatch.setattr(nvidia_libs, "fetch", lambda progress: fetched.append(1))
    monkeypatch.setattr(hardware, "prepare", lambda again=False: None)

    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 0)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: [])
    assert hardware.ensure_nvidia() is False and not fetched          # no card: nothing to fetch

    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: ["somewhere"])
    assert hardware.ensure_nvidia() is True and not fetched           # already there

    monkeypatch.setattr(hardware, "nvidia_folders", lambda: ["somewhere"] if fetched else [])
    assert hardware.ensure_nvidia() is True and fetched == [1]        # fetched once


def test_a_failed_download_means_the_processor_not_a_crash(monkeypatch):
    from heyclaude import nvidia_libs

    def fail(progress):
        raise OSError("no internet")

    monkeypatch.setattr(nvidia_libs, "fetch", fail)
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: [])
    assert hardware.ensure_nvidia() is False


def _library_package(tmp_path, contents: bytes = b"library"):
    import hashlib
    import io
    import zipfile
    from heyclaude import nvidia_libs
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("nvidia/cublas/bin/cublas64_12.dll", contents)
        archive.writestr("nvidia/cublas/bin/nvblas64_12.dll", b"not needed")
        archive.writestr("nvidia/cublas/include/cublas.h", b"not a library")
        archive.writestr("nvidia/cublas/bin/../../../escape.dll", b"must not leave the folder")
    raw = data.getvalue()
    package = nvidia_libs.Package("cublas", "cublas.whl", "https://example.invalid/cublas.whl",
                                  hashlib.sha256(raw).hexdigest(), len(raw), ("nvblas",))
    return package, lambda url: io.BytesIO(raw)


def test_fetching_unpacks_only_the_needed_libraries(tmp_path):
    from heyclaude import nvidia_libs
    package, open_url = _library_package(tmp_path)
    seen = []
    assert not nvidia_libs.downloaded(tmp_path, (package,))
    nvidia_libs.fetch(seen.append, tmp_path, (package,), open_url)
    assert sorted(p.name for p in (tmp_path / "cublas" / "bin").iterdir()) == ["cublas64_12.dll", "escape.dll"]
    assert not (tmp_path.parent / "escape.dll").exists() and not (tmp_path / "escape.dll").exists()
    assert not (tmp_path / "download.part").exists()
    assert seen[-1] == 1.0
    assert nvidia_libs.downloaded(tmp_path, (package,))


def test_a_download_that_fails_its_checksum_is_not_used(tmp_path):
    import dataclasses
    from heyclaude import nvidia_libs
    package, open_url = _library_package(tmp_path)
    wrong = dataclasses.replace(package, sha256="0" * 64)
    with pytest.raises(ValueError):
        nvidia_libs.fetch(lambda fraction: None, tmp_path, (wrong,), open_url)
    assert not nvidia_libs.downloaded(tmp_path, (wrong,))
    assert not (tmp_path / "cublas").exists() and not (tmp_path / "download.part").exists()


def test_force_cpu_hides_the_graphics_card(monkeypatch):
    monkeypatch.setenv(hardware.FORCE_CPU, "1")
    assert hardware._nvidia_cards() == 0
    assert hardware.onnx_choices() == [["CPUExecutionProvider"]]


def test_voice_packs_always_end_with_the_processor():
    choices = hardware.onnx_choices()
    assert choices[-1] == ["CPUExecutionProvider"]
    assert all(choice[-1] == "CPUExecutionProvider" for choice in choices)


def _fake_whisper(monkeypatch, broken_devices):
    made = []

    class Model:
        def __init__(self, name, device, compute_type):
            if device in broken_devices:
                raise RuntimeError("library not found")
            made.append((name, device))

        def transcribe(self, samples, **_options):
            return iter(()), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    return made


def test_recognition_falls_back_to_the_processor_when_the_card_fails(monkeypatch):
    from heyclaude.transcriber import Transcriber
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: ["somewhere"])
    monkeypatch.setattr(hardware, "prepare", lambda again=False: None)
    made = _fake_whisper(monkeypatch, {"cuda"})
    transcriber = Transcriber()
    assert made == [(config.WHISPER_MODEL_CPU, "cpu")]
    assert transcriber.device == "cpu"


def test_recognition_fails_loudly_when_nothing_works(monkeypatch):
    from heyclaude.transcriber import Transcriber
    monkeypatch.setattr(hardware, "_nvidia_cards", lambda: 1)
    monkeypatch.setattr(hardware, "nvidia_folders", lambda: ["somewhere"])
    monkeypatch.setattr(hardware, "prepare", lambda again=False: None)
    _fake_whisper(monkeypatch, {"cuda", "cpu"})
    with pytest.raises(RuntimeError):
        Transcriber()


def test_a_voice_pack_falls_back_to_the_processor(monkeypatch, tmp_path):
    (tmp_path / rvc.CONTENT_MODEL).write_bytes(b"x")
    pack = rvc.Pack("Test", tmp_path / "t.rvc.onnx", "v2", True, 40000, 200, 0)
    tried = []

    def open_on(_pack, _content, use):
        tried.append(use[0])
        if use[0] != "CPUExecutionProvider":
            raise RuntimeError("the card cannot run this")
        return "converter"

    monkeypatch.setattr(hardware, "onnx_choices", lambda: [["DmlExecutionProvider", "CPUExecutionProvider"],
                                                           ["CPUExecutionProvider"]])
    monkeypatch.setattr(rvc, "_open", open_on)
    assert rvc.load(pack, tmp_path) == "converter"
    assert tried == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_the_speech_detector_tells_silence_from_a_voice_like_sound():
    from heyclaude.vad import Vad
    vad = Vad()
    assert max(vad(np.zeros(512, np.float32)) for _ in range(10)) < 0.3
    vad.reset_states()
    assert vad._context.shape == (1, 64) and not vad._context.any()


# ---- the installed program ---------------------------------------------------------

def test_the_installed_program_starts_itself(monkeypatch, tmp_path):
    program = tmp_path / "HeyClaude.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(program))
    assert autostart.start_command() == (str(program), "", str(tmp_path))


def test_uninstalling_leaves_another_copys_shortcut_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(autostart, "startup_dir", lambda: tmp_path)
    autostart.enable()                                   # the shortcut of this (source) copy
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "elsewhere" / "HeyClaude.exe"))
    autostart.disable_if_ours()
    assert autostart.is_enabled()


def test_uninstalling_removes_its_own_shortcut(monkeypatch, tmp_path):
    monkeypatch.setattr(autostart, "startup_dir", lambda: tmp_path)
    autostart.enable()
    autostart.disable_if_ours()
    assert not autostart.is_enabled()


# ---- signing in --------------------------------------------------------------------

def test_signed_in_follows_what_claude_code_reports(monkeypatch):
    monkeypatch.setattr(signin, "cli", lambda: r"C:\somewhere\claude.exe")
    asked = []

    def run(command, **_options):
        asked.append(command)
        return subprocess.CompletedProcess(command, 0)

    assert signin.signed_in(run) is True
    assert asked == [[r"C:\somewhere\claude.exe", "auth", "status"]]
    assert signin.signed_in(lambda command, **_: subprocess.CompletedProcess(command, 1)) is False


def test_signed_in_is_unknown_when_it_cannot_be_asked(monkeypatch):
    def broken(command, **_options):
        raise OSError("cannot start")

    monkeypatch.setattr(signin, "cli", lambda: r"C:\somewhere\claude.exe")
    assert signin.signed_in(broken) is None
    monkeypatch.setattr(signin, "cli", lambda: None)
    assert signin.signed_in() is None
    assert signin.open_window(lambda *a, **k: pytest.fail("nothing to start")) is False


def test_the_sign_in_window_runs_the_bundled_claude_code(monkeypatch):
    monkeypatch.setattr(signin, "cli", lambda: r"C:\Program Files\x\claude.exe")
    started = []
    assert signin.open_window(lambda command, **options: started.append((command, options))) is True
    command, options = started[0]
    assert r'"C:\Program Files\x\claude.exe" auth login' in command
    assert options["creationflags"] == subprocess.CREATE_NEW_CONSOLE
