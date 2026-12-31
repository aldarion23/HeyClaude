"""Which voice Claude speaks with: the normal one or an exported voice pack. Remembered between starts."""
import asyncio
import logging
from typing import Callable

from . import rvc, settings

log = logging.getLogger(__name__)


class VoiceChoice:
    """Lives on the event loop. on_change(name or None) tells the tray what is in use now."""

    def __init__(self, speaker, discover: Callable[[], list] = rvc.discover, load: Callable = rvc.load,
                 read: Callable[[], dict] = settings.load, write: Callable[[dict], None] | None = None,
                 on_change: Callable[[str | None], None] = lambda name: None) -> None:
        self._speaker, self._discover, self._load = speaker, discover, load
        self._read, self._write, self._on_change = read, write or self._write_file, on_change
        self._turn = 0                       # only the latest choice may take effect
        self.current: str | None = None

    @staticmethod
    def _write_file(changes: dict) -> None:
        settings.save(settings.load() | changes)

    def names(self) -> list[str]:
        return [pack.name for pack in self._discover()]

    async def restore(self) -> None:
        """At start: bring back the voice chosen last time, if it is still there."""
        name = self._read().get("voice")
        if isinstance(name, str):
            await self._switch(name)

    async def choose(self, name: str | None) -> None:
        try:
            self._write({"voice": name})
        except OSError as exc:
            log.error("could not remember the voice: %s", exc)
        await self._switch(name)

    async def _switch(self, name: str | None) -> None:
        self._turn += 1
        turn = self._turn
        converter = None
        if name is not None:
            pack = next((p for p in self._discover() if p.name == name), None)
            try:
                if pack is None:
                    raise FileNotFoundError("the pack is no longer in the voices folder")
                converter = await asyncio.to_thread(self._load, pack)
            except Exception as exc:
                log.error("voice pack %r cannot be used, normal voice instead: %s: %s", name, type(exc).__name__, exc)
                name = None
        if turn != self._turn:
            return
        loop = asyncio.get_running_loop()

        def failed() -> None:                # speaker thread
            loop.call_soon_threadsafe(self._show, None, turn)

        self._speaker.set_converter(converter, on_failure=failed)
        self._show(name, turn)
        log.info("voice: %s", name or "normal")

    def _show(self, name: str | None, turn: int) -> None:
        if turn == self._turn:
            self.current = name
            self._on_change(name)
