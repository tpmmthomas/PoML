"""Experiment 1 — Activation divergence under minimal input perturbation (Stable Diffusion).

Measures layer-wise cosine similarity between UNet activations during a single
denoising step for latent z vs z' differing in one coordinate by epsilon.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from tqdm import trange

from poml.hooks import ActivationRecorder
from poml.utils import cosine_similarity_flat, get_device, seed_everything

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N = 1_000
EPSILON = 1e-3
SEED = 0
NUM_INFERENCE_STEPS = 1  # single denoising step for activation capture
OUT_DIR = Path(__file__).parent / "results"


def get_unet_block_names(unet: torch.nn.Module) -> list[str]:
    """Return names of down/mid/up blocks in the UNet."""
    names: list[str] = []
    for name, mod in unet.named_modules():
        if name.startswith(("down_blocks.", "mid_block", "up_blocks.")) and name.count(".") == 1:
            names.append(name)
    return sorted(names)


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
    print(f"Hooking {len(layer_names)} blocks: {layer_names}")

    # We operate on raw latent tensors fed into the UNet
    latent_shape = (1, 4, 64, 64)  # SD v1.4 latent shape at 512x512
    timestep = torch.tensor([999], device=device)  # arbitrary fixed timestep

    # Encode a dummy prompt once for the encoder hidden states
    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt("a photo", device, 1, do_classifier_free_guidance=False)[0]

    sim_perturbed: dict[str, list[float]] = {n: [] for n in layer_names}
    sim_independent: dict[str, list[float]] = {n: [] for n in layer_names}

    for i in trange(N, desc="samples"):
        z = torch.randn(latent_shape, device=device, dtype=torch.float16)

        # Perturbed latent
        z_prime = z.clone()
        flat_idx = torch.randint(0, z.numel(), (1,)).item()
        z_prime.view(-1)[flat_idx] += EPSILON

        # Independent latent
        z_ind = torch.randn(latent_shape, device=device, dtype=torch.float16)

        with torch.no_grad():
            rec_base = ActivationRecorder(unet, layer_names)
            with rec_base:
                unet(z, timestep, encoder_hidden_states=prompt_embeds)
            acts_base = {k: v.cpu() for k, v in rec_base.activations.items()}

            rec_pert = ActivationRecorder(unet, layer_names)
            with rec_pert:
                unet(z_prime, timestep, encoder_hidden_states=prompt_embeds)
            acts_pert = {k: v.cpu() for k, v in rec_pert.activations.items()}

            rec_ind = ActivationRecorder(unet, layer_names)
            with rec_ind:
                unet(z_ind, timestep, encoder_hidden_states=prompt_embeds)
            acts_ind = {k: v.cpu() for k, v in rec_ind.activations.items()}

        for name in layer_names:
            sim_perturbed[name].append(cosine_similarity_flat(acts_base[name], acts_pert[name]))
            sim_independent[name].append(cosine_similarity_flat(acts_base[name], acts_ind[name]))

    results = {
        "layer_names": layer_names,
        "epsilon": EPSILON,
        "N": N,
        "mean_sim_perturbed": {n: float(np.mean(sim_perturbed[n])) for n in layer_names},
        "std_sim_perturbed": {n: float(np.std(sim_perturbed[n])) for n in layer_names},
        "mean_sim_independent": {n: float(np.mean(sim_independent[n])) for n in layer_names},
        "std_sim_independent": {n: float(np.std(sim_independent[n])) for n in layer_names},
    }

    out_path = OUT_DIR / "sd_activation_divergence.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
