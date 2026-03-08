# Experiment 1 — Activation Divergence Under Minimal Input Perturbation

**Goal.** Show that cosine similarity of intermediate activations drops to the
independent-input baseline within a few layers when a single latent coordinate
is perturbed by ε.

## Protocol

1. Sample N = 1 000 base inputs (x, r).
2. Perturb r → r' by adding ε = 1e-3 to one random coordinate.
3. Run M(x, r) and M(x, r'), recording activations h_ℓ at every layer.
4. Compute per-layer cosine similarity s_ℓ (averaged over N).
5. Baseline: also compute similarity for independently sampled (x'', r'').

## Files

| File | Description |
|---|---|
| `run_biggan.py` | Experiment driver for BigGAN-deep-128 |
| `run_sd.py` | Experiment driver for Stable Diffusion v1.4 |
| `results/` | Raw outputs (git-ignored) |
| `figures/` | Plots (git-ignored) |
