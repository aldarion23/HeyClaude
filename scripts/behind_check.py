"""Do replies ever arrive instantly (i.e. left over from the previous turn)?"""
import asyncio
import time

from heyclaude.claude_link import ClaudeLink


async def main() -> None:
    asked = []

    async def yes(description):
        asked.append(description)
        return True

    link = ClaudeLink(yes)

    async def say(text, stop_after=None):
        t, first, parts = time.monotonic(), None, []
        async def consume():
            nonlocal first
            async for chunk in link.send(text):
                first = first or time.monotonic() - t
                parts.append(chunk)
        task = asyncio.create_task(consume())
        if stop_after:
            await asyncio.sleep(stop_after)
            await link.cancel(); task.cancel()
            try: await task
            except asyncio.CancelledError: pass
        else:
            try: await task
            except Exception as exc: parts.append(f" !!ERROR {exc}")
        print(f"> {text}\n< [{(first or 0):.2f}s to first text{', STOPPED' if stop_after else ''}] {''.join(parts).strip()[:160]!r}\n", flush=True)

    await say("What is two plus two?")
    await say("Run the command echo hello in the shell and tell me what it printed.")
    await say("What is the capital of France?")
    await say("Tell me a very long story about a dragon.", stop_after=5)
    await say("What is the capital of Italy?")
    await say("Tell me another very long story about a ship.", stop_after=0.3)
    await say("What is the capital of Spain?")
    await say("And of Portugal?")
    print("asked:", asked)
    await link.reset()

asyncio.run(main())
