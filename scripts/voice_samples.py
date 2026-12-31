"""Write one sample WAV per candidate English voice so a voice can be chosen by ear."""
import sys
import wave

import numpy as np

from heyclaude import config

CANDIDATES = [
    "en_US-lessac-high", "en_US-ryan-high", "en_US-amy-medium", "en_US-hfc_female-medium",
    "en_US-hfc_male-medium", "en_US-joe-medium", "en_US-kristin-medium", "en_US-norman-medium",
    "en_GB-alan-medium", "en_GB-cori-high", "en_GB-jenny_dioco-medium", "en_GB-northern_english_male-medium",
]
LINE = ("Hi, I'm Claude. Your tests passed, and I found two files that mention the invoice. "
        "Do you want me to open the first one?")


def main() -> None:
    from piper_tts import PiperVoice
    from piper_tts.download_voices import download_voice
    out = config.DATA_DIR / "voice-samples"
    out.mkdir(parents=True, exist_ok=True)
    config.VOICE_DIR.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(CANDIDATES, 1):
        try:
            path = config.VOICE_DIR / f"{name}.onnx"
            if not path.exists():
                download_voice(name, config.VOICE_DIR)
            chunks = list(PiperVoice.load(path).synthesize(LINE))
            pcm = np.concatenate([c.audio_int16_array for c in chunks])
            with wave.open(str(out / f"{i:02d} {name}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(chunks[0].sample_rate)
                w.writeframes(pcm.tobytes())
            print(f"OK {i:02d} {name}")
        except Exception as exc:  # a missing voice must not stop the rest
            print(f"SKIP {name}: {exc}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
