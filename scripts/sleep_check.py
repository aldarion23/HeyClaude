"""Does the real Claude answer a (misheard) request to sleep with the sleep marker?"""
import asyncio

from heyclaude.claude_link import ClaudeLink


async def main() -> None:
    async def no(_): return False
    link = ClaudeLink(no)
    for text in ("What is two plus two?", "Klaut, go to slip.", "Okay good night, that's all for now.",
                 "How do I make my baby go to sleep faster?"):
        reply = "".join([c async for c in link.send(text)]).strip()
        print(f"> {text}\n< {reply}\n")
    await link.reset()

asyncio.run(main())
