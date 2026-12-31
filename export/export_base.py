"""Export the shared content-feature model (ContentVec/HuBERT) to ONNX. Needed once."""
import json

import torch
from huggingface_hub import snapshot_download

from common import BASE_REPO, RVC, VOICES


def main() -> None:
    out = VOICES / "rvc-content.onnx"
    if out.exists():
        print(f"already there: {out}")
        return
    assets = RVC / "assets"
    snapshot_download(BASE_REPO, allow_patterns=["hubert_base/*"], local_dir=str(assets))
    from infer.hubert import HubertModelWithFinalProj
    model = HubertModelWithFinalProj.from_pretrained(
        str(assets / "hubert_base"), local_files_only=True, attn_implementation="eager", torch_dtype=torch.float32).float().eval()
    normalize = json.loads((assets / "hubert_base" / "preprocessor_config.json").read_text()).get("do_normalize", False)

    class Features(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, audio):                      # (1, samples) at 16 kHz
            result = self.model(input_values=audio, output_hidden_states=True, return_dict=True)
            return self.model.final_proj(result.hidden_states[9]), result.last_hidden_state

    VOICES.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            Features(), (torch.zeros(1, 16000),), str(out), dynamo=False, opset_version=17,
            input_names=["audio"], output_names=["v1", "v2"],
            dynamic_axes={"audio": {1: "samples"}, "v1": {1: "frames"}, "v2": {1: "frames"}})
    (VOICES / "rvc-content.json").write_text(json.dumps({"normalize_audio": bool(normalize)}))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB), normalize_audio={normalize}")


if __name__ == "__main__":
    main()
