"""One-off script to download BigGAN-deep-128 and Stable Diffusion v1.4 (fp16).

Usage:
    python scripts/download_models.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def download_biggan(dest: Path) -> None:
    """Download BigGAN-deep-128 via pytorch-pretrained-biggan (caches to dest)."""
    from pytorch_pretrained_biggan import BigGAN  # type: ignore

    print("[1/2] Downloading BigGAN-deep-128 …")
    dest.mkdir(parents=True, exist_ok=True)
    model = BigGAN.from_pretrained("biggan-deep-128", cache_dir=str(dest))
    print(f"      BigGAN-deep-128 saved to {dest}")
    del model


def download_stable_diffusion(dest: Path) -> None:
    """Download Stable Diffusion v1.4 (fp16 variant — smallest practical SD checkpoint)."""
    import torch
    from diffusers import StableDiffusionPipeline  # type: ignore

    print("[2/2] Downloading Stable Diffusion v1.4 …")
    dest.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        cache_dir=str(dest),
    )
    pipe.save_pretrained(dest / "stable-diffusion-v1-4-fp16")
    print(f"      Stable Diffusion v1.4 saved to {dest / 'stable-diffusion-v1-4-fp16'}")
    del pipe


def main() -> None:
    print(f"Model root: {MODELS_DIR}\n")
    download_biggan(MODELS_DIR / "biggan")
    download_stable_diffusion(MODELS_DIR / "stable-diffusion")
    print("\nAll models downloaded successfully.")


if __name__ == "__main__":
    main()
