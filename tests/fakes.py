"""Stand-ins for Claude, the speaker, the tray and the clock."""
import asyncio
import math

from heyclaude.ports import ClaudeUnavailable, State, Utterance  # noqa: F401  (re-exported for tests)


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeClaude:
    """Replies are lists of text chunks, or an exception to raise."""

    def __init__(self, replies=None, *, permission: str | None = None, delay: float = 0.0,
                 gate: asyncio.Event | None = None, gate_after: int = 1) -> None:
        self.replies = list(replies or [])
        self.permission = permission      # ask this before replying
        self.delay = delay                # seconds before the first chunk
        self.gate = gate                  # hold the reply open after `gate_after` chunks
        self.gate_after = gate_after
        self.ask = None                   # set to Conversation.ask_permission
        self.sent: list[str] = []
        self.cancelled = 0
        self.resets = 0
        self.permission_results: list[bool] = []

    async def send(self, text: str):
        self.sent.append(text)
        reply = self.replies.pop(0) if self.replies else ["Okay."]
        if isinstance(reply, Exception):
            raise reply
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.permission:
            # Like the real thing, the question is asked outside the reply task.
            asking = asyncio.ensure_future(self.ask(self.permission))
            asking.add_done_callback(lambda t: self.permission_results.append(t.result()))
            await asyncio.shield(asking)
        if self.gate and self.gate_after == 0:
            await self.gate.wait()
        for i, chunk in enumerate(reply, 1):
            yield chunk
            if self.gate and i == self.gate_after:
                await self.gate.wait()

    async def cancel(self) -> None:
        self.cancelled += 1

    async def reset(self) -> None:
        self.resets += 1


class FakeSpeaker:
    """By default speech 'finishes' instantly. With auto_finish=False it plays until finish(t)."""

    def __init__(self, auto_finish: bool = True) -> None:
        self.auto_finish = auto_finish
        self.said: list[str] = []
        self.stopped = 0
        self.last_audio_end = -math.inf
        self._done = asyncio.Event()
        self._done.set()

    def say(self, sentence: str) -> None:
        self.said.append(sentence)
        if not self.auto_finish:
            self.last_audio_end = math.inf
            self._done.clear()

    def finish(self, at: float) -> None:
        self.last_audio_end = at
        self._done.set()

    def stop(self) -> None:
        self.stopped += 1
        if self.last_audio_end == math.inf:
            self.last_audio_end = -math.inf
        self._done.set()

    async def drained(self) -> None:
        await self._done.wait()


class FakeUi:
    def __init__(self) -> None:
        self.shown: list[State] = []
        self.chimes: list[str] = []
        self.working_calls: list[bool] = []
        self.heard_count = 0
        self.user_texts: list[str] = []
        self.claude_texts: list[str] = []
        self.cleared = 0

    def heard(self) -> None:
        self.heard_count += 1

    def clear_text(self) -> None:
        self.cleared += 1

    def user_said(self, text: str) -> None:
        self.user_texts.append(text)

    def claude_said(self, sentence: str) -> None:
        self.claude_texts.append(sentence)

    def show(self, state: State) -> None:
        self.shown.append(state)

    def chime(self, name: str) -> None:
        self.chimes.append(name)

    def working(self, on: bool) -> None:
        self.working_calls.append(on)
