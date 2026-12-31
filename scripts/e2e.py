"""End-to-end check without a microphone or tray: synthesized speech goes through the real
recogniser, conversation rules, Claude and voice. You will hear Claude's answers."""
import asyncio
import time

import numpy as np
from piper_tts import PiperVoice

from heyclaude import config
from heyclaude.audio_in import Clip
from heyclaude.claude_link import ClaudeLink
from heyclaude.conversation import Conversation
from heyclaude.ports import State
from heyclaude.speaker import PiperSpeaker
from heyclaude.transcriber import Transcriber

LINES = ["Hey Claude, what is two plus two?", "And what is that times ten?",
         "Tell me a long story about a lighthouse keeper.", "Claude, stop.",
         "What was the first thing I asked you?", "Claude, go to sleep.", "Are you still there?"]


class Ui:
    def show(self, state): print(f"   [{state.value}]", flush=True)
    def chime(self, name): print(f"   (chime: {name})", flush=True)
    def working(self, on): print(f"   (working sound {'on' if on else 'off'})", flush=True)
    def heard(self): print("   (heard blip)", flush=True)
    def user_said(self, text): print(f"   on screen, you: {text}", flush=True)
    def claude_said(self, sentence): print(f"   on screen, Claude: {sentence}", flush=True)


async def main() -> None:
    user_voice = PiperVoice.load(config.VOICE_DIR / "en_US-lessac-high.onnx")
    transcriber, speaker = Transcriber(), PiperSpeaker()
    say = speaker.say
    speaker.say = lambda s: (print(f"   CLAUDE: {s}", flush=True), say(s))[1]
    conv = None
    claude = ClaudeLink(lambda d: conv.ask_permission(d))
    conv = Conversation(claude, speaker, Ui())
    for line in LINES:
        chunks = list(user_voice.synthesize(line))
        audio, rate = np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate
        n = int(len(audio) * config.SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        audio = np.concatenate([np.zeros(4800, np.float32), audio, np.zeros(4800, np.float32)])
        now = time.monotonic()
        utt = transcriber.transcribe(Clip(audio, now, now + len(audio) / config.SAMPLE_RATE))
        print(f"USER: {line}  (heard: {utt.text if utt else None})", flush=True)
        if utt:
            await conv.handle(utt)
        if line.startswith("Tell me a long"):
            await asyncio.sleep(9)                 # let it talk, then interrupt with the next line
            continue
        await conv.settle()
        await asyncio.sleep(0.5)                   # past the echo guard
    assert conv.state is State.ASLEEP
    await claude.reset()
    print("END: asleep")


asyncio.run(main())
