"""Start with Windows: a shortcut in the user's Startup folder."""
import os
import sys
from pathlib import Path

SHORTCUT = "HeyClaude.lnk"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def startup_dir() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _shell():
    from win32com.client import Dispatch
    return Dispatch("WScript.Shell")


def is_enabled() -> bool:
    return (startup_dir() / SHORTCUT).is_file()


def start_command() -> tuple[str, str, str]:
    """(program, arguments, working directory) that starts Hey Claude without a console window."""
    if getattr(sys, "frozen", False):                  # the installed program
        program = Path(sys.executable)
        return str(program), "", str(program.parent)
    return str(Path(sys.prefix) / "Scripts" / "pythonw.exe"), "-m heyclaude", str(PROJECT_ROOT)


def enable() -> None:
    shortcut = _shell().CreateShortCut(str(startup_dir() / SHORTCUT))
    shortcut.Targetpath, shortcut.Arguments, shortcut.WorkingDirectory = start_command()
    shortcut.Description = "Hey Claude voice conversation"
    shortcut.save()


def disable() -> None:
    (startup_dir() / SHORTCUT).unlink(missing_ok=True)


def disable_if_ours() -> None:
    """Remove the shortcut only if it starts this copy of the program (used when uninstalling)."""
    path = startup_dir() / SHORTCUT
    if path.is_file() and Path(read_shortcut(path)[0]).resolve() == Path(start_command()[0]).resolve():
        path.unlink(missing_ok=True)


def read_shortcut(path: Path) -> tuple[str, str, str]:
    """(target, arguments, working directory) of a shortcut."""
    shortcut = _shell().CreateShortCut(str(path))
    return shortcut.Targetpath, shortcut.Arguments, shortcut.WorkingDirectory
