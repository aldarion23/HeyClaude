"""Check voice detection + transcription + phrase recognition without a microphone:
synthesize sentences, run them through the same pipeline the microphone feeds."""
import time

import numpy as np
from piper_tts import PiperVoice

from heyclaude import config
from heyclaude.vad import Vad
from heyclaude.audio_in import FRAME, SPEECH_THRESHOLD, Segmenter
from heyclaude.phrases import classify
from heyclaude.transcriber import Transcriber

LINES = ["Hey Claude.", "Hey Claude, what's the weather like today?", "Claude, go to sleep.",
         "Claude, stop.", "Yes.", "No.", "Can you list the files on my desktop?"]


def main() -> None:
    voice = PiperVoice.load(config.VOICE_DIR / "en_US-lessac-high.onnx")
    vad, transcriber = Vad(), Transcriber()
    for line in LINES:
        chunks = list(voice.synthesize(line))
        audio, rate = np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate
        n = int(len(audio) * config.SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        audio = np.concatenate([np.zeros(8000, np.float32), audio, np.zeros(24000, np.float32)])
        seg, clips = Segmenter(), []
        vad.reset_states()
        for i in range(0, len(audio) - FRAME, FRAME):
            frame = audio[i:i + FRAME]
            speech = vad(frame) >= SPEECH_THRESHOLD
            clip = seg.push(frame, speech, i / config.SAMPLE_RATE)
            if clip:
                clips.append(clip)
        for clip in clips:
            t = time.monotonic()
            utt = transcriber.transcribe(clip)
            took = time.monotonic() - t
            text = utt.text if utt else "(dropped)"
            print(f"{line!r:48} -> {text!r:48} {classify(text)[0].name:6} {took:.2f}s")
        if not clips:
            print(f"{line!r:48} -> NO CLIP")


if __name__ == "__main__":
    main()
