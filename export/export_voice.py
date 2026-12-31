"""Export one RVC voice pack (.pth) to ONNX for Hey Claude.

    export_voice.py "C:\\path\\to\\pack.pth" "Name to show"
"""
import json
import re
import sys
from pathlib import Path

import torch

from common import VOICES

# RVC's attention layers cannot be exported with a variable length, so the model is exported
# for a fixed window (FRAMES x 10 ms). Hey Claude pads shorter sentences and splits longer ones.
FRAMES = 600


def load_pack(path: Path) -> dict:
    try:
        # weights_only: the file may contain numbers, text and tensors, never code.
        pack = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise SystemExit(f"Refused: {path.name} cannot be opened in safe (weights-only) mode.\n  {exc}")
    if not isinstance(pack, dict) or "weight" not in pack or "config" not in pack:
        raise SystemExit(f"{path.name} is not an RVC voice pack (no 'weight'/'config'). "
                         f"It contains: {list(pack)[:8] if isinstance(pack, dict) else type(pack).__name__}")
    return pack


def build(pack: dict):
    from infer.module.models import (SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono,
                                     SynthesizerTrnMs768NSFsid, SynthesizerTrnMs768NSFsid_nono)
    weight, config = pack["weight"], list(pack["config"])
    config[-3] = weight["emb_g.weight"].shape[0]                   # number of speakers in the pack
    has_pitch = "enc_p.emb_pitch.weight" in weight
    version = pack.get("version", "v1")
    classes = {("v1", True): SynthesizerTrnMs256NSFsid, ("v1", False): SynthesizerTrnMs256NSFsid_nono,
               ("v2", True): SynthesizerTrnMs768NSFsid, ("v2", False): SynthesizerTrnMs768NSFsid_nono}
    if (version, has_pitch) not in classes:
        raise SystemExit(f"Unsupported pack version: {version!r}")
    net = classes[(version, has_pitch)](*config, is_half=False)
    del net.enc_q
    missing, unexpected = net.load_state_dict(weight, strict=False)
    if missing:
        raise SystemExit(f"The pack does not match the RVC {version} layout; missing {len(missing)} weights, "
                         f"e.g. {missing[:3]}")
    net.eval()
    net.remove_weight_norm() if False else None                    # weights are stored fused already
    sample_rate = config[-1] if isinstance(config[-1], int) else {"32k": 32000, "40k": 40000, "48k": 48000}[config[-1]]
    return net, version, has_pitch, sample_rate


class WithPitch(torch.nn.Module):
    def __init__(self, net) -> None:
        super().__init__()
        self.net = net

    def forward(self, phone, phone_lengths, pitch, pitchf, sid):
        return self.net.infer(phone, phone_lengths, pitch, pitchf, sid)[0]


class WithoutPitch(torch.nn.Module):
    def __init__(self, net) -> None:
        super().__init__()
        self.net = net

    def forward(self, phone, phone_lengths, sid):
        return self.net.infer(phone, phone_lengths, sid)[0]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    source = Path(sys.argv[1])
    if source.is_dir():
        packs = sorted(source.rglob("*.pth"))
        if len(packs) != 1:
            raise SystemExit(f"{source} contains {len(packs)} .pth files; give the path of the one to export.")
        source = packs[0]
    name = sys.argv[2] if len(sys.argv) > 2 else source.stem
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "voice"

    net, version, has_pitch, sample_rate = build(load_pack(source))
    dim, frames = (768 if version == "v2" else 256), FRAMES
    phone, lengths, sid = torch.randn(1, frames, dim), torch.tensor([frames]), torch.tensor([0])
    if has_pitch:
        module = WithPitch(net)
        args = (phone, lengths, torch.randint(1, 255, (1, frames)), torch.rand(1, frames) * 200 + 80, sid)
        names = ["phone", "phone_lengths", "pitch", "pitchf", "sid"]
    else:
        module, args, names = WithoutPitch(net), (phone, lengths, sid), ["phone", "phone_lengths", "sid"]

    VOICES.mkdir(parents=True, exist_ok=True)
    out = VOICES / f"{slug}.rvc.onnx"
    with torch.no_grad():
        torch.onnx.export(module, args, str(out), dynamo=False, opset_version=17,
                          input_names=names, output_names=["audio"])

    # Prove the exported file runs for a sentence shorter than the window (padded with silence).
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    n = 137
    phone_np = np.zeros((1, FRAMES, dim), np.float32)
    phone_np[:, :n] = np.random.randn(1, n, dim)
    feed = {"phone": phone_np, "phone_lengths": np.array([n], np.int64), "sid": np.array([0], np.int64)}
    if has_pitch:
        feed["pitch"] = np.ones((1, FRAMES), np.int64)
        feed["pitch"][:, :n] = np.random.randint(1, 255, (1, n))
        feed["pitchf"] = np.zeros((1, FRAMES), np.float32)
        feed["pitchf"][:, :n] = np.random.rand(1, n) * 200 + 80
    feed = {k: v for k, v in feed.items() if k in {i.name for i in session.get_inputs()}}
    audio = session.run(None, feed)[0]
    expected = FRAMES * sample_rate // 100
    if audio.shape[-1] != expected or not np.isfinite(audio).all():
        out.unlink()
        raise SystemExit(f"The exported model misbehaves (got {audio.shape}, expected {expected} samples).")

    (VOICES / f"{slug}.rvc.json").write_text(json.dumps(
        {"name": name, "version": version, "pitch": has_pitch, "sample_rate": sample_rate,
         "frames": FRAMES, "semitones": 0, "source_file": source.name}, indent=2))
    print(f"OK: {name!r} exported to {out} ({out.stat().st_size / 1e6:.0f} MB, RVC {version}, "
          f"{sample_rate} Hz, {'with' if has_pitch else 'no'} pitch)")


if __name__ == "__main__":
    main()
