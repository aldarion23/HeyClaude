"""Voice packs: turns the normal voice's speech into the voice of an exported RVC pack.

A pack is two files in the voices folder, made by scripts\\export_voice.cmd:
<name>.rvc.onnx (the model) and <name>.rvc.json (its settings). All packs share
rvc-content.onnx, which turns speech into "what is being said" features.
"""
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import VOICE_DIR

log = logging.getLogger(__name__)

RATE = 16000                 # what the content model and the pitch tracker listen at
HOP = 160                    # one frame = 10 ms
OVERLAP = 20                 # frames shared by neighbouring pieces of a long sentence
CONTENT_MODEL = "rvc-content.onnx"
_MEL_MIN = 1127 * math.log(1 + 50 / 700)
_MEL_MAX = 1127 * math.log(1 + 1100 / 700)


@dataclass(frozen=True)
class Pack:
    name: str
    path: Path
    version: str
    pitch: bool
    sample_rate: int
    frames: int              # the fixed window the model was exported with
    semitones: float


def _read_pack(settings: Path) -> Pack:
    data = json.loads(settings.read_text(encoding="utf-8"))
    pack = Pack(name=str(data["name"]), path=settings.with_suffix(".onnx"), version=data["version"],
                pitch=bool(data["pitch"]), sample_rate=int(data["sample_rate"]), frames=int(data["frames"]),
                semitones=float(data.get("semitones", 0)))
    if pack.version not in ("v1", "v2") or not 8000 <= pack.sample_rate <= 96000 or pack.frames <= 2 * OVERLAP \
            or not pack.name.strip() or abs(pack.semitones) > 36:
        raise ValueError("values out of range")
    return pack


def discover(folder: Path = VOICE_DIR) -> list[Pack]:
    """The exported packs in the folder, by name. Damaged or half-copied packs are left out."""
    packs = []
    for settings in sorted(folder.glob("*.rvc.json")) if folder.is_dir() else []:
        try:
            pack = _read_pack(settings)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            log.error("ignoring voice pack %s: %s: %s", settings.name, type(exc).__name__, exc)
            continue
        if pack.path.is_file():
            packs.append(pack)
    return sorted(packs, key=lambda p: p.name.lower())


def resample(samples: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target:
        return samples
    count = round(len(samples) * target / source)
    spectrum = np.fft.rfft(samples)
    bins = count // 2 + 1
    spectrum = spectrum[:bins] if bins <= len(spectrum) else np.pad(spectrum, (0, bins - len(spectrum)))
    return (np.fft.irfft(spectrum, count) * (count / len(samples))).astype(np.float32)


def track_pitch(audio: np.ndarray, frames: int) -> np.ndarray:
    """The speaking pitch in Hz for each 10 ms frame of 16 kHz audio; 0 where there is no voice."""
    window, low, high = 1024, RATE // 500, RATE // 60          # look for 60 to 500 Hz
    padded = np.pad(audio.astype(np.float64), (window // 2, window // 2 + frames * HOP))
    starts = np.arange(frames) * HOP
    chunks = padded[starts[:, None] + np.arange(window)]
    chunks = chunks - chunks.mean(axis=1, keepdims=True)
    energy = (chunks ** 2).sum(axis=1)
    power = np.abs(np.fft.rfft(chunks, 2 * window, axis=1)) ** 2
    lags = np.arange(low - 1, high + 2)
    similarity = np.fft.irfft(power, axis=1)[:, lags] / np.maximum(energy, 1e-9)[:, None]
    similarity = similarity * (window / (window - lags))        # undo the fade of a finite window
    inner = similarity[:, 1:-1]
    peak = (inner >= similarity[:, :-2]) & (inner >= similarity[:, 2:])
    best = np.where(peak, inner, 0).max(axis=1)
    # The first strong peak, not the strongest: later peaks are the same pitch an octave down.
    first = np.argmax(peak & (inner >= 0.9 * best[:, None]), axis=1)
    rows = np.arange(frames)
    left, mid, right = similarity[rows, first], similarity[rows, first + 1], similarity[rows, first + 2]
    bend = left - 2 * mid + right
    offset = np.where(np.abs(bend) > 1e-12, 0.5 * (left - right) / np.where(bend == 0, 1, bend), 0)
    f0 = RATE / (lags[first + 1] + np.clip(offset, -1, 1))
    voiced = (best > 0.5) & (energy / window > 1e-5)
    f0 = np.where(voiced, f0, 0)
    spread = np.pad(f0, 2, mode="edge")
    smooth = np.median(spread[np.arange(frames)[:, None] + np.arange(5)], axis=1)
    return np.where(voiced, np.where(smooth > 0, smooth, f0), 0).astype(np.float32)


def coarse_pitch(f0: np.ndarray) -> np.ndarray:
    """Pitch as the 1..255 steps the voice model was trained with (1 = no voice)."""
    mel = 1127 * np.log1p(np.asarray(f0, np.float64) / 700)
    steps = np.where(mel > 0, (mel - _MEL_MIN) * 254 / (_MEL_MAX - _MEL_MIN) + 1, 1)
    return np.rint(np.clip(steps, 1, 255)).astype(np.int64)


class Converter:
    """Callable (samples, rate) -> (samples, rate) in the pack's voice.

    content(audio16k) -> features, 50 per second;  voice(feed) -> audio for one fixed window.
    """

    def __init__(self, pack: Pack, content: Callable[[np.ndarray], np.ndarray],
                 voice: Callable[[dict], np.ndarray]) -> None:
        self.pack, self._content, self._voice = pack, content, voice

    def __call__(self, samples: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
        pack = self.pack
        audio = resample(np.asarray(samples, np.float32).reshape(-1), rate, RATE)
        if len(audio) < RATE // 10:
            return samples, rate
        features = np.repeat(self._content(audio), 2, axis=0)            # 100 per second
        count = len(features)
        f0 = track_pitch(audio, count) * 2 ** (pack.semitones / 12) if pack.pitch else None
        per_frame = pack.sample_rate // 100
        fade = OVERLAP * per_frame
        out = np.zeros(count * per_frame, np.float32)
        start = 0
        while True:
            n = min(pack.frames, count - start)
            phone = np.zeros((1, pack.frames, features.shape[1]), np.float32)
            phone[0, :n] = features[start:start + n]
            feed = {"phone": phone, "phone_lengths": np.array([n], np.int64), "sid": np.array([0], np.int64)}
            if f0 is not None:
                pitchf = np.zeros((1, pack.frames), np.float32)
                pitchf[0, :n] = f0[start:start + n]
                feed["pitch"], feed["pitchf"] = coarse_pitch(pitchf), pitchf
            piece = np.asarray(self._voice(feed), np.float32).reshape(-1)[:n * per_frame]
            at = start * per_frame
            if start:
                ramp = np.linspace(0, 1, fade, dtype=np.float32)
                piece[:fade] = piece[:fade] * ramp + out[at:at + fade] * (1 - ramp)
            out[at:at + len(piece)] = piece
            if start + n >= count:
                break
            start += pack.frames - OVERLAP
        loudest = float(np.max(np.abs(out))) if len(out) else 0.0
        return (out / loudest * 0.99 if loudest > 0.99 else out), pack.sample_rate


def providers() -> list[str]:
    """What a voice pack is tried on first: an NVIDIA card, any DirectX 12 card, or the processor."""
    from . import hardware
    return hardware.onnx_choices()[0]


def load(pack: Pack, folder: Path = VOICE_DIR) -> Converter:
    """Open the pack's models (takes a few seconds) and run them once so the first sentence is not slow.
    If the graphics card cannot run the pack, the processor does."""
    from . import hardware
    content_path = folder / CONTENT_MODEL
    if not content_path.is_file():
        raise FileNotFoundError(f"{CONTENT_MODEL} is missing; run scripts\\export_voice.cmd again")
    choices = hardware.onnx_choices()
    for use in choices:
        try:
            return _open(pack, content_path, use)
        except Exception as exc:
            if use == choices[-1]:
                raise
            log.error("voice pack %r could not run on %s: %s: %s", pack.name, use[0], type(exc).__name__, exc)
    raise RuntimeError("no way to run the voice pack")     # not reached: the last choice returns or raises


def _open(pack: Pack, content_path: Path, use: list[str]) -> Converter:
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 3                    # errors only
    if use[0] == "DmlExecutionProvider":              # DirectX needs these two
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    content_session = ort.InferenceSession(str(content_path), options, providers=use)
    voice_session = ort.InferenceSession(str(pack.path), options, providers=use)
    wanted = {i.name for i in voice_session.get_inputs()}

    def content(audio: np.ndarray) -> np.ndarray:
        v1, v2 = content_session.run(["v1", "v2"], {"audio": audio[None, :]})
        return (v2 if pack.version == "v2" else v1)[0]

    def voice(feed: dict) -> np.ndarray:
        return voice_session.run(None, {k: v for k, v in feed.items() if k in wanted})[0]

    converter = Converter(pack, content, voice)
    converter(np.zeros(RATE // 2, np.float32), RATE)
    log.info("voice pack %r ready on %s", pack.name, voice_session.get_providers()[0])
    return converter
