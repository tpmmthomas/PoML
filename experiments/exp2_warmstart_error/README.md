# Experiment 2 — Warm-Start Forward Pass Error

**Goal.** Quantify how useless cached activations are for computing a different
input by measuring the output error of a "warm-start" forward pass that reuses
cached activations from layer k.

## Protocol

1. Sample N = 1 000 input pairs (x, r) and (x, r') with r' = r + ε·e_j.
2. For each starting layer k ∈ {0, 1, …, L}:
   - Run full forward pass to get ground truth M(x, r').
   - Run warm-start pass: use cached h_k(x, r) then run layers k+1 … L.
   - Compute relative error E_k.
3. Baseline: same procedure with random activation vector at layer k.

## Files

| File | Description |
|---|---|
| `run_biggan.py` | Warm-start experiment for BigGAN-deep-128 |
| `run_sd.py` | Warm-start experiment for Stable Diffusion v1.4 |
| `results/` | Raw outputs (git-ignored) |
| `figures/` | Plots (git-ignored) |
