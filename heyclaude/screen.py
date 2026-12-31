"""Takes a picture of the screen for Claude, only when Claude asks for one."""
import ctypes
import io
import logging
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger(__name__)

LONGEST_SIDE = 2000            # pixels; larger pictures are scaled down before they are sent
_MIN_WINDOW = 120              # smaller than this is not a window worth looking at
_MAX_BYTES = 3_500_000
_SHELL_WINDOWS = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}    # desktop and taskbar

Box = tuple[int, int, int, int]                                                       # left, top, right, bottom


@dataclass(frozen=True)
class Shot:
    data: bytes
    mime: str
    what: str                  # 'the window "..."' or "the whole screen"


def fit(width: int, height: int, limit: int = LONGEST_SIDE) -> tuple[int, int]:
    longest = max(width, height)
    if longest <= limit:
        return width, height
    return max(1, round(width * limit / longest)), max(1, round(height * limit / longest))


def look(whole: bool, grab: Callable[[Box], object] | None = None,
         window: Callable[[], tuple[Box, str] | None] | None = None,
         monitor: Callable[[], Box] | None = None, desktop: Callable[[], Box] | None = None) -> Shot:
    """The window in use, or the whole screen the mouse is on."""
    grab, window, monitor, desktop = grab or _grab, window or _foreground_window, monitor or _monitor, desktop or _desktop
    box, what = monitor(), "the whole screen"
    found = None if whole else window()
    if found is not None:
        (left, top, right, bottom), title = found
        area = desktop()
        left, top, right, bottom = max(left, area[0]), max(top, area[1]), min(right, area[2]), min(bottom, area[3])
        if right - left >= _MIN_WINDOW and bottom - top >= _MIN_WINDOW:
            box, what = (left, top, right, bottom), f'the window "{title[:80]}"' if title else "the window in use"
    image = grab(box).convert("RGB")
    size = fit(*image.size)
    if size != image.size:
        image = image.resize(size)
    data, mime = _encode(image, "PNG"), "image/png"
    if len(data) > _MAX_BYTES:
        data, mime = _encode(image, "JPEG"), "image/jpeg"
    return Shot(data, mime, what)


def _encode(image, kind: str) -> bytes:
    out = io.BytesIO()
    image.save(out, kind, **({"quality": 85} if kind == "JPEG" else {"optimize": True}))
    return out.getvalue()


# ---- Windows -----------------------------------------------------------------------

def _grab(box: Box):
    from PIL import ImageGrab
    return ImageGrab.grab(bbox=box, all_screens=True)


def _desktop() -> Box:
    metric = ctypes.windll.user32.GetSystemMetrics
    left, top = metric(76), metric(77)
    return left, top, left + metric(78), top + metric(79)


def _monitor() -> Box:
    """The monitor the mouse pointer is on."""
    user32 = ctypes.WinDLL("user32")

    class Info(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT), ("work", wintypes.RECT),
                    ("flags", wintypes.DWORD)]

    user32.MonitorFromPoint.restype, user32.MonitorFromPoint.argtypes = ctypes.c_void_p, [wintypes.POINT, wintypes.DWORD]
    user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(Info)]
    point, info = wintypes.POINT(), Info()
    info.size = ctypes.sizeof(Info)
    user32.GetCursorPos(ctypes.byref(point))
    if not user32.GetMonitorInfoW(user32.MonitorFromPoint(point, 2), ctypes.byref(info)):
        return _desktop()
    area = info.monitor
    return area.left, area.top, area.right, area.bottom


def _foreground_window() -> tuple[Box, str] | None:
    user32, dwm = ctypes.WinDLL("user32"), ctypes.WinDLL("dwmapi")
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    for function in (user32.GetWindowTextW, user32.GetClassNameW):
        function.argtypes = [ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int]
    user32.IsIconic.argtypes = [ctypes.c_void_p]
    user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.RECT)]
    dwm.DwmGetWindowAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    handle = user32.GetForegroundWindow()
    if not handle or user32.IsIconic(handle):
        return None
    name = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(handle, name, 256)
    if name.value in _SHELL_WINDOWS:
        return None
    rect = wintypes.RECT()
    # The visible frame, without the invisible resize border Windows adds around it.
    if dwm.DwmGetWindowAttribute(handle, 9, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
        if not user32.GetWindowRect(handle, ctypes.byref(rect)):
            return None
    title = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(handle, title, 512)
    return (rect.left, rect.top, rect.right, rect.bottom), title.value
