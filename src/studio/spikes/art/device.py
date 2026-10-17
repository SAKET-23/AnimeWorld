"""Device choice for the art spike. Env vars are set before torch is ever imported."""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"
