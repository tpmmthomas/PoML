"""Experiment 2 — Warm-start forward pass error (Stable Diffusion).

For each starting block k in the UNet, substitute cached activations from a
base latent z into the forward pass for z' and measure output error.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from tqdm import trange

from poml.hooks import ActivationRecorder
from poml.utils import get_device, relative_error, seed_everything

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N = 1_000
EPSILON = 1e-3
SEED = 0
OUT_DIR = Path(__file__).parent / "results"


def get_unet_block_names(unet: torch.nn.Module) -> list[str]:
    names: list[str] = []
    for name, _ in unet.named_modules():
        if name.startswith(("down_blocks.", "mid_block", "up_blocks.")) and name.count(".") == 1:
            names.append(name)
    return sorted(names)


def warmstart_unet(
    unet: torch.nn.Module,
    target_layer: str,
    cached_act: torch.Tensor,
    z: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Run UNet but inject cached_act at target_layer."""

    def inject_hook(_module, _input, output):
        if isinstance(output, tuple):
            return (cached_act.to(output[0].device),) + output[1:]
        return cached_act.to(output.device)

    named_modules = dict(unet.named_modules())
    handle = named_modules[target_layer].register_forward_hook(inject_hook)
    try:
        with torch.no_grad():
            out = unet(z, timestep, encoder_hidden_states=encoder_hidden_states)
    finally:
        handle.remove()
    return out.sample


def run() -> None:
    seed_everything(SEED)
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to(device)
    unet = pipe.unet.eval()

    layer_names = get_unet_block_names(unet)
    print(f"Blocks ({len(layer_names)}): {layer_names}")

    latent_shape = (1, 4, 64, 64)
    timestep = torch.tensor([999], device=device)

    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt("a photo", device, 1, do_classifier_free_guidance=False)[0]

    errors: dict[str, list[float]] = {n: [] for n in layer_names}
    errors_random: dict[str, list[float]] = {n: [] for n in layer_names}

    for _ in trange(N, desc="samples"):
        z = torch.randn(latent_shape, device=device, dtype=torch.float16)
        z_prime = z.clone()
        flat_idx = torch.randint(0, z.numel(), (1,)).item()
        z_prime.view(-1)[flat_idx] += EPSILON

        with torch.no_grad():
            rec_base = ActivationRecorder(unet, layer_names)
            with rec_base:
                unet(z, timestep, encoder_hidden_states=prompt_embeds)
            acts_base = {k: v for k, v in rec_base.activations.items()}

            out_true = unet(z_prime, timestep, encoder_hidden_states=prompt_embeds).sample

        for name in layer_names:
            out_warm = warmstart_unet(unet, name, acts_base[name], z_prime, timestep, prompt_embeds)
            errors[name].append(relative_error(out_warm, out_true))

            rand_act = torch.randn_like(acts_base[name])
            out_rand = warmstart_unet(unet, name, rand_act, z_prime, timestep, prompt_embeds)
            errors_random[name].append(relative_error(out_rand, out_true))

    results = {
        "layer_names": layer_names,
        "epsilon": EPSILON,
        "N": N,
        "mean_error_warmstart": {n: float(np.mean(errors[n])) for n in layer_names},
        "std_error_warmstart": {n: float(np.std(errors[n])) for n in layer_names},
        "mean_error_random": {n: float(np.mean(errors_random[n])) for n in layer_names},
        "std_error_random": {n: float(np.std(errors_random[n])) for n in layer_names},
    }

    out_path = OUT_DIR / "sd_warmstart_error.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
