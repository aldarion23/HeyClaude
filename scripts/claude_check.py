"""Scripted check of the Claude connection: free read, denied write, allowed write, memory, cancel."""
import asyncio
import time
from pathlib import Path

from heyclaude.claude_link import ClaudeLink

TARGET = Path.home() / "Desktop" / "voice-test.txt"


async def main() -> None:
    answers, asked = [], []

    async def ask(description: str) -> bool:
        asked.append(description)
        return answers.pop(0) if answers else False

    link = ClaudeLink(ask)

    async def say(text: str) -> str:
        t, first, parts = time.monotonic(), None, []
        async for chunk in link.send(text):
            first = first or time.monotonic() - t
            parts.append(chunk)
        reply = "".join(parts).strip()
        print(f"> {text}\n< {reply}\n  (first text after {first or 0:.1f}s, asked: {asked})\n")
        return reply

    await say("How many files are directly in my Documents folder? Just the number.")
    print("  permission asked for a read-only question:", bool(asked)); asked.clear()
    answers[:] = [False]
    await say("Create a file called voice-test.txt on my desktop containing the word hello.")
    print("  file exists after NO:", TARGET.exists()); asked.clear()
    answers[:] = [True, True, True]
    await say("Okay, I changed my mind. Please do create that file now.")
    print("  file exists after YES:", TARGET.exists()); asked.clear()
    TARGET.unlink(missing_ok=True)
    await say("What was the name of the file I asked you to create?")

    async def consume():
        async for _ in link.send("Count slowly from one to two hundred, one number per sentence."):
            pass
    task = asyncio.create_task(consume())
    await asyncio.sleep(6)
    await link.cancel(); task.cancel()
    await say("Thanks. Say only the word: done.")
    await link.reset()


asyncio.run(main())
