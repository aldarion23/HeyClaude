"""Decides what the speech models run on: an NVIDIA card, any other graphics card, or the processor."""
import logging
import os
import sys
from pathlib import Path

from .config import WHISPER_MODEL, WHISPER_MODEL_CPU

log = logging.getLogger(__name__)

FORCE_CPU = "HEYCLAUDE_FORCE_CPU"      # set to 1 to behave as if there were no graphics card (for testing)
_prepared = False


def frozen() -> bool:
    """True in the installed program, False when run from the source folder."""
    return bool(getattr(sys, "frozen", False))


def _library_roots() -> list[Path]:
    from . import nvidia_libs
    roots = [Path(p) for p in sys.path if p and Path(p).name == "site-packages"]
    if frozen():
        roots.insert(0, Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)))
    if nvidia_libs.downloaded():
        roots.append(nvidia_libs.FOLDER.parent)
    return roots


def nvidia_folders() -> list[str]:
    """The folders with NVIDIA's libraries, or [] unless both kinds are there."""
    found = {}
    for root in _library_roots():
        for name, library in (("cublas", "cublas64_12.dll"), ("cudnn", "cudnn_ops64_9.dll")):
            folder = root / "nvidia" / name / "bin"
            if name not in found and (folder / library).is_file():
                found[name] = str(folder)
    return list(found.values()) if len(found) == 2 else []


def ensure_nvidia(progress=lambda fraction: None) -> bool:
    """On a PC with an NVIDIA card, fetch NVIDIA's libraries if they are missing (once, about 1.3 GB).
    True if the card can be used."""
    if _nvidia_cards() == 0:
        return False
    if nvidia_folders():
        return True
    from . import nvidia_libs
    try:
        log.info("fetching the NVIDIA libraries")
        nvidia_libs.fetch(progress)
    except Exception as exc:
        log.error("could not fetch the NVIDIA libraries, using the processor: %s: %s", type(exc).__name__, exc)
        return False
    prepare(again=True)
    return bool(nvidia_folders())


def prepare(again: bool = False) -> None:
    """Let Windows find NVIDIA's libraries. Safe to call often."""
    global _prepared
    if _prepared and not again:
        return
    _prepared = True
    found = nvidia_folders()
    for folder in found:
        try:
            os.add_dll_directory(folder)
        except OSError:
            pass
    if found:
        os.environ["PATH"] = os.pathsep.join(found + [os.environ.get("PATH", "")])


def _nvidia_cards() -> int:
    if os.environ.get(FORCE_CPU):
        return 0
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count()
    except Exception as exc:
        log.info("no NVIDIA card usable: %s: %s", type(exc).__name__, exc)
        return 0


def whisper_choices() -> list[tuple[str, str, str]]:
    """(model, device, number format) to try for speech recognition, best first."""
    prepare()
    choices = []
    if _nvidia_cards() > 0 and nvidia_folders():
        choices.append((WHISPER_MODEL, "cuda", "float16"))
    choices.append((WHISPER_MODEL_CPU, "cpu", "int8"))
    return choices


def onnx_choices() -> list[list[str]]:
    """Provider lists to try for a voice pack, best first; the last one always works."""
    import onnxruntime as ort
    prepare()
    available = [] if os.environ.get(FORCE_CPU) else ort.get_available_providers()
    choices = []
    if "CUDAExecutionProvider" in available and _nvidia_cards() > 0:
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as exc:
                log.error("could not preload the graphics card libraries: %s", exc)
        choices.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
    if "DmlExecutionProvider" in available:           # DirectX 12: NVIDIA, AMD and Intel cards
        choices.append(["DmlExecutionProvider", "CPUExecutionProvider"])
    choices.append(["CPUExecutionProvider"])
    return choices
