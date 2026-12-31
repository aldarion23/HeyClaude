"""The shapes the conversation logic talks to. Real and fake implementations both follow these."""
from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterator, Literal, Protocol


class State(Enum):
    ASLEEP = "asleep"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "microphone problem"


@dataclass(frozen=True)
class Utterance:
    """One thing the user said. Times are time.monotonic() seconds."""
    text: str
    started: float
    ended: float


class ClaudeUnavailable(Exception):
    """Claude Code could not be reached (not installed, not logged in, no network)."""


class ClaudePort(Protocol):
    def send(self, text: str) -> AsyncIterator[str]:
        """Send a message; yield the reply as text chunks. Raises ClaudeUnavailable."""
    async def cancel(self) -> None:
        """Stop the reply in progress."""
    async def reset(self) -> None:
        """Forget the conversation; the next send starts a fresh one."""


class SpeakerPort(Protocol):
    def say(self, sentence: str) -> None:
        """Queue a sentence to be spoken; returns at once."""
    def stop(self) -> None:
        """Drop everything queued and cut the audio now."""
    async def drained(self) -> None:
        """Return when everything queued has been spoken (or stopped)."""
    @property
    def last_audio_end(self) -> float:
        """When playback last ended; math.inf while playing; -math.inf if never."""


Chime = Literal["wake", "sleep", "error"]


class UiPort(Protocol):
    def show(self, state: State) -> None: ...
    def chime(self, name: Chime) -> None: ...
    def working(self, on: bool) -> None:
        """Start or stop the looping 'working' sound."""
    def heard(self) -> None:
        """A soft blip: the user's message was understood and is on its way to Claude."""
    def user_said(self, text: str) -> None:
        """Show on screen what was understood."""
    def clear_text(self) -> None:
        """Take the text off the screen now."""

    def claude_said(self, sentence: str) -> None:
        """Show on screen a sentence that Claude is about to speak."""
