"""Live check of a voice pack: speak a sentence through it, time it, and let the speech
recogniser confirm the words survived.   python scripts/voice_pack_check.py "Test voice" [out.wav]"""
import sys
import time
import wave

import numpy as np

from heyclaude import rvc
from heyclaude.audio_in import Clip
from heyclaude.speaker import _piper_synth
from heyclaude.transcriber import Transcriber

TEXTS = ["Hello there.", "The quick brown fox jumps over the lazy dog near the river bank.",
         "This is a much longer sentence, written to run past the six second window of the model, so that "
         "the converter has to split the speech into pieces and join them again without any audible seam."]


def main() -> None:
    pack = next(p for p in rvc.discover() if p.name == sys.argv[1])
    t = time.perf_counter()
    convert = rvc.load(pack)
    print(f"loaded in {time.perf_counter() - t:.1f}s on {rvc.providers()[0]}")
    synth, transcriber, parts = _piper_synth(), Transcriber(), []
    for text in TEXTS:
        samples, rate = synth(text)
        t = time.perf_counter()
        out, out_rate = convert(samples, rate)
        took = time.perf_counter() - t
        heard = transcriber.transcribe(Clip(rvc.resample(out, out_rate, 16000), 0.0, 1.0))
        print(f"{len(samples) / rate:5.1f}s of speech converted in {took:5.2f}s -> heard: {heard.text if heard else None!r}")
        parts.append(out)
    if len(sys.argv) > 2:
        with wave.open(sys.argv[2], "wb") as f:
            f.setnchannels(1), f.setsampwidth(2), f.setframerate(out_rate)
            f.writeframes((np.concatenate(parts) * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    main()
