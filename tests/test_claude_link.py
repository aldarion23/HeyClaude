import asyncio

import pytest
from claude_agent_sdk import ResultMessage, StreamEvent

from heyclaude.claude_link import ClaudeLink, decide
from heyclaude.ports import ClaudeUnavailable


@pytest.mark.parametrize("name, tool_input, expected", [
    ("Read", {"file_path": "a.txt"}, "allow"),
    ("Glob", {}, "allow"), ("Grep", {}, "allow"), ("WebSearch", {}, "allow"), ("WebFetch", {}, "allow"),
    ("TodoWrite", {}, "allow"),
    ("Edit", {"file_path": "a.txt"}, "ask"),
    ("Write", {"file_path": "a.txt"}, "ask"),
    ("Bash", {"command": "ls"}, "ask"),
    ("PowerShell", {"command": "Get-Date"}, "ask"),
    ("mcp__gmail__send_message", {}, "ask"),
    ("SomethingNew", {}, "ask"),
    ("Agent", {}, "deny"), ("Task", {}, "deny"),
    ("Bash", {"command": "sleep 100", "run_in_background": True}, "deny"),
])
def test_what_needs_a_spoken_yes(name, tool_input, expected):
    assert decide(name, tool_input) == expected


def text_event(kind: str, **fields) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s", event={"type": kind, **fields}, parent_tool_use_id=None)


def delta(text: str) -> StreamEvent:
    return text_event("content_block_delta", index=0, delta={"type": "text_delta", "text": text})


def result(is_error: bool = False, subtype: str = "success") -> ResultMessage:
    return ResultMessage(subtype=subtype, duration_ms=1, duration_api_ms=1, is_error=is_error,
                         num_turns=1, session_id="s")


class FakeClient:
    """Each query releases the next scripted turn into one continuous message stream."""

    def __init__(self, turns, connect_gate=None):
        self.turns, self.connect_gate = list(turns), connect_gate
        self.queries, self.interrupts = [], 0
        self.stream: asyncio.Queue = asyncio.Queue()

    async def __aenter__(self):
        if self.connect_gate:
            await self.connect_gate.wait()
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, text):
        self.queries.append(text)
        for message in self.turns.pop(0):
            self.stream.put_nowait(message)

    async def receive_messages(self):
        while True:
            yield await self.stream.get()

    async def interrupt(self):
        self.interrupts += 1


async def never_ask(description):
    return False


async def collect(link, text):
    return [chunk async for chunk in link.send(text)]


async def test_reply_text_is_passed_on():
    client = FakeClient([[delta("Hello "), delta("there."), result()]])
    link = ClaudeLink(never_ask, client_factory=lambda options: client)
    assert "".join(await collect(link, "hi")) .strip() == "Hello there."
    assert client.queries == ["hi"]
    await link.reset()


async def test_each_passage_ends_with_a_line_break_so_it_is_spoken_before_tools_run():
    start = text_event("content_block_start", index=0, content_block={"type": "text"})
    stop = text_event("content_block_stop", index=0)
    client = FakeClient([[start, delta("Let me check."), stop, result()]])
    link = ClaudeLink(never_ask, client_factory=lambda options: client)
    assert await collect(link, "hi") == ["Let me check.", "\n"]
    await link.reset()


async def test_a_message_cancelled_while_connecting_is_never_sent():
    gate = asyncio.Event()
    client = FakeClient([[delta("first"), result()], [delta("second"), result()]], connect_gate=gate)
    link = ClaudeLink(never_ask, client_factory=lambda options: client)
    abandoned = asyncio.ensure_future(collect(link, "tidy my downloads"))
    await asyncio.sleep(0.01)
    await link.cancel()
    abandoned.cancel()
    gate.set()
    assert "".join(await collect(link, "what time is it")) == "first"
    assert client.queries == ["what time is it"]
    await link.reset()


async def test_a_failed_connection_raises_claude_unavailable():
    class Broken:
        async def __aenter__(self):
            raise OSError("claude not found")
        async def __aexit__(self, *exc):
            return False

    link = ClaudeLink(never_ask, client_factory=lambda options: Broken())
    with pytest.raises(ClaudeUnavailable):
        await collect(link, "hi")


async def test_messages_left_over_after_a_turn_do_not_become_the_next_answer():
    leftover = [delta("LEFTOVER "), result()]
    client = FakeClient([[delta("first"), result(), *leftover], [delta("second"), result()]])
    link = ClaudeLink(never_ask, client_factory=lambda options: client)
    assert "".join(await collect(link, "one")) == "first"
    await asyncio.sleep(0.01)
    assert "".join(await collect(link, "two")) == "second"
    await link.reset()


async def test_an_interrupted_turn_does_not_break_the_session():
    made = []
    gate = asyncio.Event()

    class Slow(FakeClient):
        async def query(self, text):
            self.queries.append(text)
            if len(self.queries) == 1:
                asyncio.get_running_loop().call_later(
                    0.05, self.stream.put_nowait, result(is_error=True, subtype="error_during_execution"))
            else:
                await super_query(self, text)

    async def super_query(client, text):
        for message in client.turns.pop(0):
            client.stream.put_nowait(message)

    def factory(options):
        made.append(Slow([[delta("Madrid."), result()]]))
        return made[-1]

    link = ClaudeLink(never_ask, client_factory=factory)
    story = asyncio.ensure_future(collect(link, "tell me a long story"))
    await asyncio.sleep(0.01)
    await link.cancel()
    story.cancel()
    assert "".join(await collect(link, "capital of Spain?")) == "Madrid."
    assert len(made) == 1                           # same session: the conversation is remembered
    assert made[0].interrupts == 1
    await link.reset()
