"""Experiment 3 — Reusable fraction α (BigGAN).

Profiles FLOP count of the BigGAN embedding layer vs. the full generator
using fvcore and ptflops.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis  # type: ignore
from pytorch_pretrained_biggan import BigGAN, one_hot_from_int, truncated_noise_sample

from poml.utils import get_device, seed_everything

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRUNCATION = 0.4
CLASS_IDX = 156
SEED = 0
OUT_DIR = Path(__file__).parent / "results"


def count_embedding_flops(model: torch.nn.Module, class_vector: torch.Tensor) -> int:
    """Count FLOPs of the shared embedding / linear projection.

    In BigGAN the 'embeddings' and 'linear' layers before the residual blocks
    constitute the reusable part (they depend only on the class label).
    """
    # Identify embedding sub-modules
    embd_modules = []
    for name, mod in model.named_modules():
        # Shared embedding and first linear layer
        if "embeddings" in name or name == "linear":
            embd_modules.append((name, mod))

    # We approximate the embedding FLOPs as the FLOPs of those sub-modules.
    # fvcore gives per-module breakdown, so we use the full-model analysis and
    # sum the relevant operators.
    return embd_modules  # placeholder — actual counting below


def run() -> None:
    seed_everything(SEED)
    device = torch.device("cpu")  # fvcore works best on CPU
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = BigGAN.from_pretrained("biggan-deep-128").to(device).eval()

    noise = torch.from_numpy(truncated_noise_sample(truncation=TRUNCATION, batch_size=1)).to(device)
    class_vec = torch.from_numpy(one_hot_from_int(CLASS_IDX, batch_size=1)).to(device)

    # --- Full model FLOPs ---------------------------------------------------
    flops_full = FlopCountAnalysis(model, (noise, class_vec, TRUNCATION))
    total_flops = flops_full.total()
    by_module = flops_full.by_module()

    # --- Embedding FLOPs (class embedding + shared linear) ------------------
    embedding_keys = [k for k in by_module if "embeddings" in k or k == "linear"]
    embedding_flops = sum(by_module[k] for k in embedding_keys)

    alpha = embedding_flops / total_flops if total_flops > 0 else 0.0

    results = {
        "total_flops": int(total_flops),
        "embedding_flops": int(embedding_flops),
        "embedding_keys": embedding_keys,
        "alpha": float(alpha),
        "alpha_pct": f"{alpha * 100:.4f}%",
        "by_module_top20": {k: int(v) for k, v in sorted(by_module.items(), key=lambda x: -x[1])[:20]},
    }

    out_path = OUT_DIR / "biggan_reusable_fraction.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Total FLOPs:     {total_flops:>15,}")
    print(f"Embedding FLOPs: {embedding_flops:>15,}")
    print(f"α = {alpha:.6f}  ({alpha * 100:.4f}%)")
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
