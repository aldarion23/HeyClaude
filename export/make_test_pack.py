"""Build a neutral test pack from RVC's own multi-speaker base model (not a real person's voice pack)."""
import sys

import torch
from huggingface_hub import hf_hub_download

from common import BASE_REPO


def main() -> None:
    path = hf_hub_download(BASE_REPO, "pretrained_v2/f0G40k.pth")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    weights = {k: v for k, v in weights.items() if not k.startswith("enc_q")}
    config = [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
              [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000]
    torch.save({"weight": weights, "config": config, "f0": 1, "version": "v2", "sr": "40k", "info": "test"},
               sys.argv[1])
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
