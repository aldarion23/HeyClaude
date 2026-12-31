"""A small see-through window, always on top: what was heard and what Claude is saying.

Drag it anywhere; the place is remembered. It never takes the keyboard away from the program
in use. Everything that touches the window runs on the overlay's own thread."""
import ctypes
import logging
import queue
import threading
from typing import Callable

from . import settings
from .ports import State
from .tray import look

log = logging.getLogger(__name__)

WIDTH = 520                    # pixels at 100 % display scaling
MAX_CHARS = 600                # a longer reply shows only its end
HIDE_AFTER_REPLY_MS = 5000     # after Claude has finished answering
HIDE_AFTER_SLEEP_MS = 4000     # the last words stay readable for a moment
OPACITY = 0.8
_BACKGROUND, _DIM, _BRIGHT = "#1b1b1f", "#a8a8b0", "#ffffff"
_POLL_MS = 40
_NO_ACTIVATE, _TOOL_WINDOW, _EX_STYLE = 0x08000000, 0x00000080, -20


def tail(text: str, limit: int = MAX_CHARS) -> str:
    """The end of a long text, cut at a word, so the newest words stay in view."""
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    space = cut.find(" ")
    return "… " + (cut[space + 1:] if 0 <= space < len(cut) - 1 else cut)


def keep_on_screen(x: int, y: int, width: int, height: int, screen: tuple[int, int, int, int]) -> tuple[int, int]:
    """Where to put a window of this size so all of it is inside screen (left, top, right, bottom)."""
    left, top, right, bottom = screen
    return max(left, min(x, right - width)), max(top, min(y, bottom - height))


class Showing:
    """When the text is on screen. Pure: the window asks it and runs the timer it returns."""

    def __init__(self) -> None:
        self.state = State.ASLEEP
        self.visible = False

    def on_state(self, state: State) -> int | None:
        """A new state. Returns after how many milliseconds to call timer_fired(), or None."""
        previous, self.state = self.state, state
        if state in (State.THINKING, State.SPEAKING, State.ERROR):
            self.visible = True
            return None
        if state is State.LISTENING and previous is State.ASLEEP:
            self.visible = True                  # just woken up
        if not self.visible:
            return None
        return HIDE_AFTER_SLEEP_MS if state is State.ASLEEP else HIDE_AFTER_REPLY_MS

    def on_text(self) -> None:
        self.visible = True

    def timer_fired(self) -> None:
        self.visible = False

    dismiss = timer_fired                        # the user said "OK" or "Thank you"


class Overlay:
    """Safe to call from any thread; the calls return at once."""

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._commands: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="overlay", daemon=True)
        self._gone = False

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._put("quit", None)
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def show(self, state: State) -> None:
        self._put("state", state)

    def user_said(self, text: str) -> None:
        self._put("user", text)

    def claude_said(self, sentence: str) -> None:
        self._put("claude", sentence)

    def clear_text(self) -> None:
        """Take the text off the screen now."""
        self._put("dismiss", None)

    def set_enabled(self, on: bool) -> None:
        self._put("enabled", on)

    def _put(self, what: str, value) -> None:
        if not self._gone:
            self._commands.put((what, value))

    def _run(self) -> None:
        try:
            _Window(self._enabled, self._commands).run()
        except Exception as exc:            # no text on screen must never break the conversation
            log.error("the text on screen stopped: %s: %s", type(exc).__name__, exc)
        finally:
            self._gone = True


class _Window:
    def __init__(self, enabled: bool, commands: queue.Queue,
                 read: Callable[[], dict] = settings.load) -> None:
        import tkinter as tk
        self._commands, self._enabled = commands, enabled
        self._state = State.ASLEEP
        self._showing = Showing()
        self._said, self._reply_text = "", ""
        self._hiding = None                  # the timer that takes the text off the screen
        self._grip = (0, 0)
        self._visible = False

        root = self._root = tk.Tk()
        root.withdraw()
        root.overrideredirect(True)          # no title bar, not in the taskbar
        root.attributes("-topmost", True)
        root.attributes("-alpha", OPACITY)
        root.configure(bg=_BACKGROUND, cursor="fleur")
        scale = root.winfo_fpixels("1i") / 96
        width, pad = round(WIDTH * scale), round(12 * scale)
        root.columnconfigure(0, minsize=width)

        def label(row: int, size: int, color: str, above: int, below: int):
            made = tk.Label(root, bg=_BACKGROUND, fg=color, font=("Segoe UI", size), justify="left",
                            anchor="w", wraplength=width - 2 * pad)
            made.grid(row=row, column=0, sticky="we", padx=pad, pady=(above, below))
            return made

        self._status = label(0, 9, _DIM, pad // 2, pad // 2)
        self._user = label(1, 10, _DIM, 0, pad // 2)
        self._reply = label(2, 12, _BRIGHT, 0, pad)
        for widget in (root, self._status, self._user, self._reply):
            widget.bind("<ButtonPress-1>", self._grab)
            widget.bind("<B1-Motion>", self._drag)
            widget.bind("<ButtonRelease-1>", self._drop)

        saved = read().get("captions_at")
        if isinstance(saved, list) and len(saved) == 2 and all(isinstance(n, int) for n in saved):
            self._at = (saved[0], saved[1])
        else:                                # bottom middle of the main screen
            self._at = ((root.winfo_screenwidth() - width) // 2, root.winfo_screenheight() - round(300 * scale))
        self._never_take_focus()
        self._draw()

    def run(self) -> None:
        self._root.after(_POLL_MS, self._poll)
        self._root.mainloop()

    # ---- what the app asked for ----------------------------------------------------

    def _poll(self) -> None:
        try:
            while True:
                what, value = self._commands.get_nowait()
                if what == "quit":
                    self._root.destroy()
                    return
                getattr(self, f"_on_{what}")(value)
        except queue.Empty:
            pass
        self._root.after(_POLL_MS, self._poll)

    def _on_state(self, state: State) -> None:
        self._state = state
        self._arm(self._showing.on_state(state))
        self._draw()

    def _on_user(self, text: str) -> None:
        self._said, self._reply_text = text, ""
        self._shown_again()

    def _on_claude(self, sentence: str) -> None:
        self._reply_text = f"{self._reply_text} {sentence}".strip()
        self._shown_again()

    def _on_dismiss(self, _value) -> None:
        self._showing.dismiss()
        self._arm(None)
        self._draw()

    def _shown_again(self) -> None:
        self._showing.on_text()
        if self._state in (State.LISTENING, State.ASLEEP):      # nothing more may follow
            self._arm(HIDE_AFTER_REPLY_MS)
        self._draw()

    def _arm(self, after_ms: int | None) -> None:
        if self._hiding is not None:
            self._root.after_cancel(self._hiding)
            self._hiding = None
        if after_ms is not None:
            self._hiding = self._root.after(after_ms, self._timer_fired)

    def _timer_fired(self) -> None:
        self._hiding = None
        self._showing.timer_fired()
        self._draw()

    def _on_enabled(self, on: bool) -> None:
        self._enabled = on
        self._draw()

    # ---- drawing -------------------------------------------------------------------

    def _draw(self) -> None:
        color, _tooltip = look(self._state)
        self._status.config(text=f"●  {self._state.value}", fg=color)
        self._fill(self._user, f"You: {tail(self._said, 200)}" if self._said else "")
        self._fill(self._reply, tail(self._reply_text))
        if not self._enabled or not self._showing.visible:
            self._hide()
            return
        self._place()
        if not self._visible:
            self._visible = True
            self._root.deiconify()
            self._root.attributes("-topmost", True)
            self._never_take_focus()
        self._root.lift()

    @staticmethod
    def _fill(label, text: str) -> None:
        label.config(text=text)
        if text:
            label.grid()
        else:
            label.grid_remove()

    def _hide(self) -> None:
        if self._visible:
            self._visible = False
            self._root.withdraw()

    def _place(self) -> None:
        """At the chosen spot, moved only as far as needed to keep all of the text on a screen."""
        root = self._root
        root.update_idletasks()
        x, y = keep_on_screen(*self._at, root.winfo_reqwidth(), root.winfo_reqheight(), _screen(root))
        root.geometry(f"+{x}+{y}")

    def _never_take_focus(self) -> None:
        """Showing or clicking the window must not pull the keyboard out of the program in use."""
        try:
            user32 = ctypes.WinDLL("user32")
            user32.GetParent.restype, user32.GetParent.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
            get, change = user32.GetWindowLongPtrW, user32.SetWindowLongPtrW
            get.restype, get.argtypes = ctypes.c_ssize_t, [ctypes.c_void_p, ctypes.c_int]
            change.restype, change.argtypes = ctypes.c_ssize_t, [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            self._root.update_idletasks()
            window = user32.GetParent(self._root.winfo_id()) or self._root.winfo_id()
            change(window, _EX_STYLE, get(window, _EX_STYLE) | _NO_ACTIVATE | _TOOL_WINDOW)
            user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            user32.SetWindowDisplayAffinity(window, 0x11)      # not in screenshots, so Claude sees what is behind it
        except Exception as exc:
            log.error("could not stop the text window from taking focus: %s", exc)

    # ---- dragging ------------------------------------------------------------------

    def _grab(self, event) -> None:
        self._grip = (event.x_root - self._root.winfo_x(), event.y_root - self._root.winfo_y())

    def _drag(self, event) -> None:
        self._at = (event.x_root - self._grip[0], event.y_root - self._grip[1])
        self._root.geometry(f"+{self._at[0]}+{self._at[1]}")

    def _drop(self, _event) -> None:
        self._place()
        self._at = (self._root.winfo_x(), self._root.winfo_y())
        try:
            settings.save(settings.load() | {"captions_at": list(self._at)})
        except OSError as exc:
            log.error("could not remember where the text window is: %s", exc)


def _screen(root) -> tuple[int, int, int, int]:
    """All monitors together, as (left, top, right, bottom)."""
    try:
        metric = ctypes.windll.user32.GetSystemMetrics
        left, top, width, height = metric(76), metric(77), metric(78), metric(79)
        if width > 0 and height > 0:
            return left, top, left + width, top + height
    except Exception:
        pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
