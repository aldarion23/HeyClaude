"""Signing in to the user's own Claude account, with the Claude Code that comes with the program."""
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

_STATUS_TIMEOUT_S = 30


def cli() -> str | None:
    """The Claude Code program: the one that came with Hey Claude, else one installed on this PC."""
    try:
        import claude_agent_sdk
        bundled = Path(claude_agent_sdk.__file__).resolve().parent / "_bundled" / "claude.exe"
        if bundled.is_file():
            return str(bundled)
    except Exception as exc:
        log.error("could not look for the bundled Claude Code: %s", exc)
    installed = Path.home() / ".local" / "bin" / "claude.exe"
    return str(installed) if installed.is_file() else shutil.which("claude.exe")


def signed_in(run=subprocess.run) -> bool | None:
    """True or False, or None if it could not be found out."""
    program = cli()
    if program is None:
        return None
    try:
        done = run([program, "auth", "status"], capture_output=True, timeout=_STATUS_TIMEOUT_S,
                   stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception as exc:
        log.error("could not ask Claude Code whether it is signed in: %s", type(exc).__name__)
        return None
    return done.returncode == 0


def open_window(start=subprocess.Popen) -> bool:
    """Open a window in which the user signs in. Returns False if Claude Code is missing."""
    program = cli()
    if program is None:
        return False
    # The window stays open afterwards, so a problem can be read.
    start(f'cmd.exe /c ""{program}" auth login & pause"', creationflags=subprocess.CREATE_NEW_CONSOLE)
    return True
