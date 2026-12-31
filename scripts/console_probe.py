"""Run under pythonw: does talking to Claude pop up a console window?  args: patch|nopatch outfile"""
import asyncio
import ctypes
import sys
from ctypes import wintypes

from heyclaude.app import _no_console_windows
from heyclaude.claude_link import ClaudeLink

user32 = ctypes.windll.user32
CONSOLE_CLASSES = {"ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow"}


def visible_consoles() -> set[int]:
    found = set()

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, name, 256)
        if user32.IsWindowVisible(hwnd) and name.value in CONSOLE_CLASSES:
            found.add(hwnd)
        return True

    user32.EnumWindows(each, 0)
    return found


async def main() -> str:
    before, appeared = visible_consoles(), set()

    async def no(_):
        return False

    link = ClaudeLink(no)

    async def watch():
        while True:
            appeared.update(visible_consoles() - before)
            await asyncio.sleep(0.1)

    watcher = asyncio.create_task(watch())
    reply = "".join([c async for c in link.send("Say only the word: ready.")])
    await asyncio.sleep(0.5)
    watcher.cancel()
    await link.reset()
    return f"reply={reply.strip()!r} new_console_windows={len(appeared)}"


if sys.argv[1] == "patch":
    _no_console_windows()
try:
    result = asyncio.run(main())
except Exception as exc:
    result = f"ERROR {type(exc).__name__}: {exc}"
open(sys.argv[2], "w").write(f"{sys.argv[1]}: {result}\n")
