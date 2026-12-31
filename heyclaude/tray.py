"""The tray icon, its menu, and the chimes."""
import logging
import queue
import threading
from typing import Callable

from . import autostart
from .ports import Chime, State
from .sounds import RATE, tone

log = logging.getLogger(__name__)

_COLORS = {State.ASLEEP: "#808080", State.LISTENING: "#2e9e4f", State.THINKING: "#e0a020",
           State.SPEAKING: "#e0a020", State.ERROR: "#c0392b"}
_WORKING_EVERY_S = 1.2


def look(state: State) -> tuple[str, str]:
    """(icon colour, tooltip) for a state."""
    return _COLORS[state], f"Hey Claude - {state.value}"


def _image(color: str):
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((6, 6, 58, 58), fill=color)
    return image


class Tray:
    """Implements UiPort. Menu clicks arrive on the tray's own thread via the callbacks."""

    def __init__(self, on_wake: Callable[[], None], on_sleep: Callable[[], None],
                 on_mute: Callable[[bool], None], on_quit: Callable[[], None],
                 on_headset: Callable[[bool], None] = lambda on: None, headset: bool = False,
                 on_diagnostics: Callable[[bool], None] = lambda on: None,
                 voices: Callable[[], list[str]] = lambda: [],
                 on_voice: Callable[[str | None], None] = lambda name: None,
                 on_captions: Callable[[bool], None] = lambda on: None, captions: bool = True,
                 on_sign_in: Callable[[], None] = lambda: None) -> None:
        import pystray
        self.captions = captions            # the text window on screen
        self._on_captions = on_captions
        self.muted = False                  # the app reads this when it creates the microphone
        self._on_mute = on_mute
        self.headset = headset              # headset mode: talk over Claude to interrupt
        self._on_headset = on_headset
        self.diagnostics = False
        self._on_diagnostics = on_diagnostics
        self.voice: str | None = None       # the voice pack in use; None is the normal voice
        self._voices, self._on_voice = voices, on_voice

        def voice_items():
            def item(label: str, name: str | None):
                return pystray.MenuItem(label, lambda: on_voice(name), radio=True,
                                        checked=lambda _item: self.voice == name)
            try:
                names = voices()
            except Exception as exc:
                log.error("could not list the voice packs: %s", exc)
                names = []
            return [item("Normal", None), *(item(name, name) for name in names), pystray.Menu.SEPARATOR,
                    pystray.MenuItem("Look for new voices", lambda: self._icon.update_menu())]

        color, tooltip = look(State.ASLEEP)
        menu = pystray.Menu(
            pystray.MenuItem("Wake", lambda: on_wake()),
            pystray.MenuItem("Sleep", lambda: on_sleep()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Voice", pystray.Menu(voice_items)),
            pystray.MenuItem("Mute microphone", self._toggle_mute, checked=lambda _item: self.muted),
            pystray.MenuItem("Headset mode (say Hey Claude to interrupt)", self._toggle_headset,
                             checked=lambda _item: self.headset),
            pystray.MenuItem("Show text on screen", self._toggle_captions,
                             checked=lambda _item: self.captions),
            pystray.MenuItem("Diagnostics: log short phrases it hears", self._toggle_diagnostics,
                             checked=lambda _item: self.diagnostics),
            pystray.MenuItem("Start with Windows", self._toggle_autostart,
                             checked=lambda _item: autostart.is_enabled()),
            pystray.MenuItem("Sign in to Claude...", lambda: on_sign_in()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: on_quit()),
        )
        self._icon = pystray.Icon("HeyClaude", _image(color), "Hey Claude - starting", menu)
        self._sounds: queue.Queue = queue.Queue()
        self._working = threading.Event()
        threading.Thread(target=self._sound_loop, name="chimes", daemon=True).start()

    def start(self) -> None:
        self._icon.run_detached()

    def stop(self) -> None:
        self._working.clear()
        self._icon.stop()

    # ---- UiPort --------------------------------------------------------------------

    def show(self, state: State) -> None:
        color, tooltip = look(state)
        try:
            self._icon.icon = _image(color)
            self._icon.title = tooltip
        except Exception as exc:            # a tray hiccup must never break the conversation
            log.error("could not update the tray icon: %s", exc)

    def status(self, text: str) -> None:
        """What the icon says when the mouse rests on it, while starting."""
        try:
            self._icon.title = f"Hey Claude - {text}"
        except Exception as exc:
            log.error("could not update the tray icon: %s", exc)

    def notify(self, message: str) -> None:
        """A Windows notification next to the icon."""
        try:
            self._icon.notify(message, "Hey Claude")
        except Exception as exc:
            log.error("could not show a notification: %s", exc)

    def show_voice(self, name: str | None) -> None:
        self.voice = name
        try:
            self._icon.update_menu()
        except Exception as exc:
            log.error("could not update the tray menu: %s", exc)

    def chime(self, name: Chime) -> None:
        self._sounds.put(name)

    def heard(self) -> None:
        self._sounds.put("heard")

    def working(self, on: bool) -> None:
        if on:
            self._working.set()
        else:
            self._working.clear()

    # ---- internals -----------------------------------------------------------------

    def _toggle_mute(self) -> None:
        self.muted = not self.muted
        self._on_mute(self.muted)

    def _toggle_headset(self) -> None:
        self.headset = not self.headset
        self._on_headset(self.headset)

    def _toggle_captions(self) -> None:
        self.captions = not self.captions
        self._on_captions(self.captions)

    def _toggle_diagnostics(self) -> None:
        self.diagnostics = not self.diagnostics
        self._on_diagnostics(self.diagnostics)

    @staticmethod
    def _toggle_autostart() -> None:
        try:
            autostart.disable() if autostart.is_enabled() else autostart.enable()
        except Exception as exc:
            log.error("could not change start-with-Windows: %s", exc)

    def _sound_loop(self) -> None:
        from .audio_out import Output
        output = Output()
        while True:
            try:
                name = self._sounds.get(timeout=_WORKING_EVERY_S)
            except queue.Empty:
                name = "working" if self._working.is_set() else None
            if name is None:
                continue
            try:
                output.play(tone(name), RATE)
            except Exception as exc:
                log.error("could not play a chime: %s", exc)
