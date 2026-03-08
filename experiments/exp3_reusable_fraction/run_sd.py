"""Experiment 3 — Reusable fraction α (Stable Diffusion).

Profiles FLOP count of the text encoder (reusable across different latents for
the same prompt) vs. the full UNet denoising step.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from fvcore.nn import FlopCountAnalysis  # type: ignore

from poml.utils import seed_everything

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEED = 0
OUT_DIR = Path(__file__).parent / "results"


def run() -> None:
    seed_everything(SEED)
    device = torch.device("cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float32,  # fvcore needs float32
    )

    # --- Text encoder FLOPs (reusable part) ---------------------------------
    text_encoder = pipe.text_encoder.eval()
    tokenizer = pipe.tokenizer

    tokens = tokenizer(
        "a photo",
        padding="max_length",
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)

    flops_text = FlopCountAnalysis(text_encoder, (input_ids,))
    text_flops = flops_text.total()

    # --- UNet FLOPs (per denoising step) ------------------------------------
    unet = pipe.unet.eval().to(device)
    latent = torch.randn(1, 4, 64, 64, device=device)
    timestep = torch.tensor([999], device=device)
    encoder_hidden_states = torch.randn(1, 77, 768, device=device)

    flops_unet = FlopCountAnalysis(unet, (latent, timestep, encoder_hidden_states))
    unet_flops = flops_unet.total()

    # For a typical 50-step diffusion, total cost ≈ 50 × unet_flops + text_flops
    num_steps = 50
    total_flops = num_steps * unet_flops + text_flops

    alpha = text_flops / total_flops if total_flops > 0 else 0.0

    # Image-count perspective: how many images share this text encoding
    # For batch of B images with same prompt:
    #   total = text_flops + B * num_steps * unet_flops
    #   α(B) = text_flops / total
    alpha_by_batch = {}
    for B in [1, 2, 4, 8, 16, 32]:
        total_b = text_flops + B * num_steps * unet_flops
        alpha_by_batch[str(B)] = float(text_flops / total_b)

    results = {
        "text_encoder_flops": int(text_flops),
        "unet_flops_per_step": int(unet_flops),
        "num_steps": num_steps,
        "total_flops_single_image": int(total_flops),
        "alpha": float(alpha),
        "alpha_pct": f"{alpha * 100:.4f}%",
        "alpha_by_batch_size": alpha_by_batch,
    }

    out_path = OUT_DIR / "sd_reusable_fraction.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Text encoder FLOPs:  {text_flops:>15,}")
    print(f"UNet FLOPs/step:     {unet_flops:>15,}")
    print(f"Total (50 steps):    {total_flops:>15,}")
    print(f"α = {alpha:.6f}  ({alpha * 100:.4f}%)")
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
