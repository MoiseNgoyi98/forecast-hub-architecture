"""Compute-device selection."""

from __future__ import annotations

import os

# Operations without an MPS kernel fall back to the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch


def get_device() -> str:
    """Return the best available PyTorch device name.

    The project runs on an Apple Silicon Mac, so the GPU is reached through the
    MPS backend; we fall back to CPU so the code still runs elsewhere (e.g. CI).

    Returns:
        ``"mps"`` if the Metal backend is available, otherwise ``"cpu"``.
    """
    return "mps" if torch.backends.mps.is_available() else "cpu"
