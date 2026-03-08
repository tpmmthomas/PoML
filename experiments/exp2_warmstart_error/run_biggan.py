"""Experiment 2 — Warm-start forward pass error (BigGAN).

For each starting layer k, substitute cached activations from M(x,r) into the
forward pass of M(x,r') and measure the output error.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from pytorch_pretrained_biggan import BigGAN, one_hot_from_int, truncated_noise_sample
from tqdm import trange

from poml.hooks import ActivationRecorder
from poml.utils import get_device, relative_error, seed_everything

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
    return [name for name, m in model.named_modules() if "GenBlock" in type(m).__name__]


def warmstart_forward(
    model: torch.nn.Module,
    layer_names: list[str],
    skip_until: str,
    cached_act: torch.Tensor,
    noise: torch.Tensor,
    class_vec: torch.Tensor,
    trunc: float,
) -> torch.Tensor:
    """Run model but inject cached_act at `skip_until`, then continue normally.

    This is an approximation: we use a hook to overwrite the output of the
    target layer with the cached activation from the base run.
    """
    injected = False

    def inject_hook(_module, _input, output):
        nonlocal injected
        injected = True
        return cached_act.to(output.device)

    named_modules = dict(model.named_modules())
    target_module = named_modules[skip_until]
    handle = target_module.register_forward_hook(inject_hook)
    try:
        with torch.no_grad():
            out = model(noise, class_vec, trunc)
    finally:
        handle.remove()
    return out


def run() -> None:
    seed_everything(SEED)
    device = get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = BigGAN.from_pretrained("biggan-deep-128").to(device).eval()
    layer_names = get_biggan_layer_names(model)
    print(f"Layers ({len(layer_names)}): {layer_names}")

    class_vector = torch.from_numpy(one_hot_from_int(CLASS_IDX, batch_size=1)).to(device)

    errors: dict[str, list[float]] = {n: [] for n in layer_names}
    errors_random: dict[str, list[float]] = {n: [] for n in layer_names}

    for _ in trange(N, desc="samples"):
        r = torch.from_numpy(truncated_noise_sample(truncation=TRUNCATION, batch_size=1)).to(device)
        r_prime = r.clone()
        j = torch.randint(0, r.shape[1], (1,)).item()
        r_prime[0, j] += EPSILON

        # Ground-truth outputs
        with torch.no_grad():
            out_base_rec = ActivationRecorder(model, layer_names)
            with out_base_rec:
                out_base = model(r, class_vector, TRUNCATION)
            acts_base = {k: v for k, v in out_base_rec.activations.items()}

            out_true = model(r_prime, class_vector, TRUNCATION)

        for name in layer_names:
            # Warm-start with cached activation from base run
            out_warm = warmstart_forward(model, layer_names, name, acts_base[name], r_prime, class_vector, TRUNCATION)
            errors[name].append(relative_error(out_warm, out_true))

            # Warm-start with random activation (baseline)
            rand_act = torch.randn_like(acts_base[name])
            out_rand = warmstart_forward(model, layer_names, name, rand_act, r_prime, class_vector, TRUNCATION)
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

    out_path = OUT_DIR / "biggan_warmstart_error.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    run()
