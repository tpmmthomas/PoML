"""Experiment 1 — Activation divergence under minimal input perturbation (BigGAN).

Measures layer-wise cosine similarity between activations of M(x,r) and M(x,r')
where r' differs from r in exactly one coordinate by epsilon.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from pytorch_pretrained_biggan import BigGAN, one_hot_from_int, truncated_noise_sample
from tqdm import trange

from poml.hooks import ActivationRecorder
from poml.utils import cosine_similarity_flat, get_device, seed_everything

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N = 1_000
EPSILON = 1e-3
TRUNCATION = 0.4
CLASS_IDX = 156
SEED = 0
OUT_DIR = Path(__file__).parent / "results"


def get_biggan_layer_names(model: torch.nn.Module) -> list[str]:
    """Return names of the residual blocks (GenBlock) inside BigGAN."""
    return [name for name, _ in model.named_modules() if "GenBlock" in type(_).__name__]


def run() -> None:
    seed_everything(SEED)
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = BigGAN.from_pretrained("biggan-deep-128").to(device).eval()
    layer_names = get_biggan_layer_names(model)
    print(f"Hooking {len(layer_names)} layers: {layer_names[:5]} …")

    class_vector = torch.from_numpy(one_hot_from_int(CLASS_IDX, batch_size=1)).to(device)

    sim_perturbed: dict[str, list[float]] = {n: [] for n in layer_names}
    sim_independent: dict[str, list[float]] = {n: [] for n in layer_names}

    for i in trange(N, desc="samples"):
        # Base noise
        r = torch.from_numpy(truncated_noise_sample(truncation=TRUNCATION, batch_size=1)).to(device)

        # Perturbed noise: flip one random coordinate by epsilon
        r_prime = r.clone()
        j = torch.randint(0, r.shape[1], (1,)).item()
        r_prime[0, j] += EPSILON

        # Independent noise
        r_ind = torch.from_numpy(truncated_noise_sample(truncation=TRUNCATION, batch_size=1)).to(device)

        with torch.no_grad():
            recorder_base = ActivationRecorder(model, layer_names)
            with recorder_base:
                model(r, class_vector, TRUNCATION)
            acts_base = {k: v.cpu() for k, v in recorder_base.activations.items()}

            recorder_pert = ActivationRecorder(model, layer_names)
            with recorder_pert:
                model(r_prime, class_vector, TRUNCATION)
            acts_pert = {k: v.cpu() for k, v in recorder_pert.activations.items()}

            recorder_ind = ActivationRecorder(model, layer_names)
            with recorder_ind:
                model(r_ind, class_vector, TRUNCATION)
            acts_ind = {k: v.cpu() for k, v in recorder_ind.activations.items()}

        for name in layer_names:
            sim_perturbed[name].append(cosine_similarity_flat(acts_base[name], acts_pert[name]))
            sim_independent[name].append(cosine_similarity_flat(acts_base[name], acts_ind[name]))

    # Aggregate
    results = {
        "layer_names": layer_names,
        "epsilon": EPSILON,
        "N": N,
        "mean_sim_perturbed": {n: float(np.mean(sim_perturbed[n])) for n in layer_names},
        "std_sim_perturbed": {n: float(np.std(sim_perturbed[n])) for n in layer_names},
        "mean_sim_independent": {n: float(np.mean(sim_independent[n])) for n in layer_names},
        "std_sim_independent": {n: float(np.std(sim_independent[n])) for n in layer_names},
    }

    out_path = OUT_DIR / "biggan_activation_divergence.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
