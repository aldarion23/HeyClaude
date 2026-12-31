"""Write sample WAVs of character voices (effects on stock voices) to choose from by ear."""
import sys
import wave

import numpy as np

from heyclaude import config

LINE = ("Hello there. Your tests passed, and I found two files that mention the invoice. "
        "Shall I open the first one?")


def repitch(audio: np.ndarray, factor: float) -> np.ndarray:
    """Play faster/slower: factor > 1 is higher and quicker."""
    n = int(len(audio) / factor)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def robot(audio: np.ndarray, rate: int, hz: float = 55.0) -> np.ndarray:
    t = np.arange(len(audio)) / rate
    return (audio * np.sign(np.sin(2 * np.pi * hz * t)) * 0.8).astype(np.float32)


def echo(audio: np.ndarray, rate: int, delay: float = 0.09, gain: float = 0.5) -> np.ndarray:
    d = int(delay * rate)
    out = np.concatenate([audio, np.zeros(d * 3, np.float32)])
    for k in (1, 2, 3):
        out[d * k:d * k + len(audio)] += audio * gain ** k
    return (out / max(1.0, np.abs(out).max())).astype(np.float32)


# name: (stock voice, speaking-slowness, effect)
CHARACTERS = {
    "01 movie trailer (deep and slow)":   ("en_US-ryan-high", 1.0, lambda a, r: repitch(a, 0.78)),
    "02 giant (very deep)":               ("en_GB-alan-medium", 0.9, lambda a, r: repitch(a, 0.68)),
    "03 chipmunk":                        ("en_US-lessac-high", 1.25, lambda a, r: repitch(a, 1.45)),
    "04 robot":                           ("en_US-ryan-high", 1.0, lambda a, r: robot(a, r)),
    "05 spaceship computer (echo)":       ("en_GB-cori-high", 1.05, lambda a, r: echo(a, r)),
    "06 posh butler":                     ("en_GB-alan-medium", 1.1, lambda a, r: a),
    "07 Scottish":                        ("en_GB-alba-medium", 1.0, lambda a, r: a),
    "08 grumpy old man":                  ("en_GB-northern_english_male-medium", 1.2, lambda a, r: repitch(a, 0.85)),
    "09 over-excited":                    ("en_US-hfc_female-medium", 0.8, lambda a, r: repitch(a, 1.12)),
    "10 deep robot overlord":             ("en_US-ryan-high", 1.1, lambda a, r: echo(robot(repitch(a, 0.75), r, 40.0), r, 0.06, 0.4)),
}


def main() -> None:
    from piper_tts import PiperVoice
    from piper_tts.config import SynthesisConfig
    from piper_tts.download_voices import download_voice
    out = config.DATA_DIR / "funny-voice-samples"
    out.mkdir(parents=True, exist_ok=True)
    for name, (voice_name, slowness, effect) in CHARACTERS.items():
        try:
            path = config.VOICE_DIR / f"{voice_name}.onnx"
            if not path.exists():
                download_voice(voice_name, config.VOICE_DIR)
            chunks = list(PiperVoice.load(path).synthesize(LINE, SynthesisConfig(length_scale=slowness)))
            rate = chunks[0].sample_rate
            audio = effect(np.concatenate([c.audio_float_array for c in chunks]), rate)
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
            with wave.open(str(out / f"{name}.wav"), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
                w.writeframes(pcm.tobytes())
            print("OK", name)
        except Exception as exc:
            print(f"SKIP {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
