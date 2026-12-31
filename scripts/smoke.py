"""Prove each dependency works on this machine: python scripts/smoke.py mic|stt|tts|claude"""
import asyncio
import sys
import time

import numpy as np

from heyclaude import config


def record(seconds: float = 3.0) -> np.ndarray:
    import sounddevice as sd
    audio = sd.rec(int(seconds * config.SAMPLE_RATE), samplerate=config.SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def mic() -> None:
    print("Recording 3 s - say something...")
    audio = record()
    print(f"OK mic peak level {float(np.abs(audio).max()):.3f}")


def stt() -> None:
    from faster_whisper import WhisperModel
    model = WhisperModel(config.WHISPER_MODEL, device="cuda", compute_type="float16")
    print("Recording 3 s - say something...")
    audio = record()
    t = time.monotonic()
    segments, info = model.transcribe(audio, beam_size=1, language=config.LANGUAGE)
    text = " ".join(s.text.strip() for s in segments)
    print(f"OK stt {time.monotonic() - t:.2f}s lang={info.language} text={text!r}")


def tts() -> None:
    import sounddevice as sd
    from piper_tts import PiperVoice
    from piper_tts.download_voices import download_voice
    config.VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for name, line in ((config.VOICE, "Hello, this is Claude."),):
        path = config.VOICE_DIR / f"{name}.onnx"
        if not path.exists():
            download_voice(name, config.VOICE_DIR)
        voice = PiperVoice.load(path)
        chunks = list(voice.synthesize(line))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        sd.play(audio, chunks[0].sample_rate)
        sd.wait()
        print(f"OK tts {name} {len(audio) / chunks[0].sample_rate:.1f}s at {chunks[0].sample_rate} Hz")


def claude() -> None:
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, TextBlock, query

    async def run() -> str:
        out = []
        async for msg in query(prompt="Say the word ready.", options=ClaudeAgentOptions(cwd=config.CWD, setting_sources=[])):
            if isinstance(msg, AssistantMessage):
                out += [b.text for b in msg.content if isinstance(b, TextBlock)]
        return "".join(out)

    print(f"OK claude {asyncio.run(run())!r}")


if __name__ == "__main__":
    {"mic": mic, "stt": stt, "tts": tts, "claude": claude}[sys.argv[1]]()
