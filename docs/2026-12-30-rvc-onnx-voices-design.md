# RVC voice packs via ONNX — short design

Date: 2026-12-30
Status: awaiting approval

## Intent

The user wants Hey Claude to speak with RVC voice packs (`.pth`). He chose to export each
pack to `.onnx` once, so Hey Claude stays one program with no permanent second environment.

## Approaches considered

1. **Export to `.onnx`, convert inside Hey Claude (chosen by the user).** One program; safe file
   format; an export step per pack; the pack's `.index` file is not used, so similarity is a
   little lower.
2. **Run `.pth` directly in a permanent second Python environment.** Best similarity and
   drop-in packs, but ~5 GB kept installed and a second background process.
3. **Load `.pth` as a normal voice.** Not possible: RVC packs convert audio, they do not read text.

## What gets built

### 1. Export tool (run by the user, once per pack)

    scripts\export_voice.cmd "C:\path\to\pack.pth" "Name to show"

- First run sets up a temporary Python 3.10 environment with PyTorch and the RVC code in
  `C:\Users\you\HeyClaude\.export-env` (~3 GB). It can be deleted afterwards and is rebuilt
  when needed.
- Opens the `.pth` in weights-only mode, so the file cannot run code; a pack that needs more is refused.
- Writes `<name>.rvc.onnx` plus a small `<name>.rvc.json` (sample rate, version, pitch on/off)
  into `%LOCALAPPDATA%\HeyClaude\voices`.
- Supports RVC v1 and v2 packs with pitch; reports clearly when a pack cannot be exported.

### 2. Converter inside Hey Claude

- Each sentence: the normal voice speaks it → resampled to 16 kHz → content features
  (ContentVec, ONNX) + pitch (RMVPE, ONNX) → the pack's model → audio in the pack's voice → played.
- Runs in ONNX Runtime on the GPU (`onnxruntime-gpu` replaces `onnxruntime` in the existing
  environment). The two shared base models (~450 MB) are downloaded once from Hugging Face.
- Sits between synthesis and playback in the speaker, so stop, interruption and the echo
  rules are unchanged. If conversion fails for a sentence, the sentence is spoken in the
  normal voice rather than dropped.
- Settings per pack in the `.rvc.json`: pitch shift in semitones (default 0).

### 3. Choosing the voice

- Tray menu gains a **Voice** submenu: "Normal" plus every exported pack found in the voices
  folder. The choice is remembered across restarts.

## Rules

- General support only: the tool exports and loads whatever pack the user gives it. Claude does
  not download or select packs.
- No audio leaves the PC; nothing is written to disk except the exported model files.

## Unknowns to settle while building

- Whether the RVC export handles every pack version (known gaps are reported, not hidden).
- Added delay per sentence (estimate 0.2–0.5 s on the RTX 4090) — measured and reported.
- A neutral test pack is needed to verify the whole chain end to end.

## Testing

- Unit tests: voice discovery and menu list, remembered choice, fallback to the normal voice
  when conversion fails, resampling, settings file parsing.
- Live check: export a test pack, convert a sentence, measure the delay, listen.

## Changes during the build

- The voice model is exported for a fixed window of 6 seconds (600 frames). RVC's attention layers
  bake the length in when exported, so a variable length is not possible without rewriting them.
  The app pads shorter sentences and splits longer ones with a 0.2 s cross-fade.
- Pitch comes from a small autocorrelation tracker in numpy instead of RVC's own (not exportable here).
- `onnxruntime` was replaced by `onnxruntime-gpu` 1.32 with its CUDA 13 libraries; the speech
  recogniser keeps its CUDA 12 libraries. Measured: about 0.3 s per sentence on the GPU, about 1 s on the CPU.
- Checked with a neutral pack built from RVC's base model: converted speech is transcribed back
  word for word by the recogniser (`scripts/voice_pack_check.py`).
- Left out: `.index` retrieval, "protect", loudness matching.
