"""Hey Claude: a spoken conversation with the locally installed Claude Code."""
import os
import sys
from pathlib import Path


def _expose_nvidia_dlls() -> None:
    """Let the speech model find the CUDA libraries that pip installed into the venv."""
    root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not root.is_dir():
        return
    for bin_dir in root.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


if sys.platform == "win32":
    _expose_nvidia_dlls()
