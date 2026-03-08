# Experiment 3 — Reusable Fraction α

**Goal.** Quantify the reusable-computation fraction α = Cost(Embd) / Cost(M_θ)
to confirm it is negligible (< 1 %).

## Protocol

1. Profile FLOP count of the embedding layer (class-conditional embedding +
   shared linear projection in BigGAN; text encoder in SD).
2. Profile FLOP count of the full generator.
3. Compute α = FLOPs(embedding) / FLOPs(full).
4. Also report image-count variant: how many images can share the embedding
   computation vs. total cost.

## Files

| File | Description |
|---|---|
| `run_biggan.py` | FLOP profiling for BigGAN-deep-128 |
| `run_sd.py` | FLOP profiling for Stable Diffusion v1.4 |
| `results/` | Raw outputs (git-ignored) |
| `figures/` | Plots (git-ignored) |
