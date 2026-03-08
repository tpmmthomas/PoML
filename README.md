# POML — Computational Independence of Inference-Proof Pairs

Empirical experiments supporting the Computational Independence of Activations (CIA) property in generative models.

## Models

| Model | Source | Purpose |
|---|---|---|
| BigGAN-deep-128 | `pytorch-pretrained-biggan` | Class-conditional GAN with explicit latent vector |
| Stable Diffusion v1.4 (fp16) | `diffusers` (CompVis) | Diffusion model with stochastic sampling |

## Repository Structure

```
poml/
├── models/                     # Downloaded model weights (git-ignored)
├── scripts/
│   └── download_models.py      # One-off model download script
├── notebooks/
│   └── test_models.ipynb       # Smoke-test notebook: one inference per model
├── src/
│   └── poml/
│       ├── hooks.py            # Activation-hooking utilities
│       └── utils.py            # Shared helpers (metrics, seeding, etc.)
├── experiments/
│   ├── exp1_activation_divergence/
│   ├── exp2_warmstart_error/
│   └── exp3_reusable_fraction/
├── pyproject.toml
└── README.md
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/download_models.py
```

## Experiments

### Experiment 1 — Activation Divergence Under Minimal Input Perturbation
Measures cosine similarity of intermediate activations between `M(x,r)` and `M(x,r')` where `r'` differs in one coordinate by ε.

### Experiment 2 — Warm-Start Forward Pass Error
Quantifies output error when reusing cached activations from layer k onward for a different input.

### Experiment 3 — Reusable Fraction α
Profiles FLOP counts of the embedding layer vs. full generator to measure `α = Cost(Embd) / Cost(M_θ)`.
