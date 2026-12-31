# PyInstaller recipe for the shareable Hey Claude. Run through packaging\build.ps1.
import sysconfig
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent
site_packages = Path(sysconfig.get_paths()["purelib"])

datas = [(str(root / "heyclaude" / "assets"), "heyclaude/assets")]
datas += collect_data_files("piper_tts")
datas += collect_data_files("faster_whisper")
datas += collect_data_files("_sounddevice_data")
# The Claude Code that the program talks through.
for name in ("claude.exe", "claude.version"):
    datas.append((str(site_packages / "claude_agent_sdk" / "_bundled" / name), "claude_agent_sdk/_bundled"))
# NVIDIA's libraries (1.5 GB) are not included: a PC with an NVIDIA card fetches them on first start
# (heyclaude\nvidia_libs.py).
for package in ("claude_agent_sdk", "huggingface_hub", "faster_whisper", "ctranslate2", "tokenizers", "tqdm", "mcp", "hf_xet"):
    try:
        datas += copy_metadata(package)
    except Exception:
        pass

binaries = collect_dynamic_libs("ctranslate2") + collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("piper_tts")

analysis = Analysis(
    [str(root / "packaging" / "launch.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["pystray._win32", "hf_xet", "heyclaude.selftest", "heyclaude.signin", "heyclaude.screen",
                   "heyclaude.nvidia_libs"],
    excludes=["torch", "silero_vad", "pytest", "sympy", "matplotlib", "IPython"],
)
archive = PYZ(analysis.pure)
program = EXE(archive, analysis.scripts, [], exclude_binaries=True, name="HeyClaude", console=False,
              icon=str(root / "packaging" / "heyclaude.ico"))
COLLECT(program, analysis.binaries, analysis.datas, name="HeyClaude")
