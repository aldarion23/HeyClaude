"""Speech to text, locally on the GPU."""
import logging
import re

from .audio_in import Clip
from .config import LANGUAGE, SAMPLE_RATE
from .ports import Utterance

log = logging.getLogger(__name__)

# Phrases speech recognition tends to invent from noise or silence.
_INVENTED = {"thank you", "thanks", "thanks for watching", "thank you for watching", "you", "bye",
             "bye bye", "thank you very much", "so", "the"}
_DOUBTFUL_NO_SPEECH = 0.5      # invented phrases are dropped above this
_CERTAIN_NO_SPEECH = 0.8       # everything is dropped above this
_MIN_LOGPROB = -1.2            # everything is dropped below this
_WORD = re.compile(r"[a-z0-9']+")


def clean(text: str, no_speech_prob: float, avg_logprob: float) -> str:
    """Return the text to act on, or "" to discard it."""
    text = text.strip()
    words = " ".join(_WORD.findall(text.lower()))
    if not words:
        return ""
    if no_speech_prob > _CERTAIN_NO_SPEECH or avg_logprob < _MIN_LOGPROB:
        return ""
    if words in _INVENTED and no_speech_prob > _DOUBTFUL_NO_SPEECH:
        return ""
    return text


class Transcriber:
    def __init__(self) -> None:
        import numpy as np
        from faster_whisper import WhisperModel
        from . import hardware
        choices = hardware.whisper_choices()
        for model, device, compute_type in choices:
            try:
                self._model = WhisperModel(model, device=device, compute_type=compute_type)
                # A graphics card problem often shows only on first use, so use it once now.
                list(self._model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language=LANGUAGE, beam_size=1)[0])
            except Exception as exc:
                if (model, device, compute_type) == choices[-1]:
                    raise
                log.error("speech recognition could not start on %s: %s: %s", device, type(exc).__name__, exc)
                continue
            self.device, self.model_name = device, model
            log.info("speech recognition: %s on %s", model, "the NVIDIA card" if device == "cuda" else "the processor")
            break

    def transcribe(self, clip: Clip) -> Utterance | None:
        segments, _info = self._model.transcribe(
            clip.samples, language=LANGUAGE, beam_size=1, condition_on_previous_text=False,
            hotwords="Hey Claude", without_timestamps=True)
        segments = list(segments)
        if not segments:
            return None
        text = " ".join(s.text.strip() for s in segments)
        no_speech = sum(s.no_speech_prob for s in segments) / len(segments)
        logprob = sum(s.avg_logprob for s in segments) / len(segments)
        text = clean(text, no_speech, logprob)
        return Utterance(text, clip.started, clip.ended) if text else None
