"""Global seeding utilities for reproducible experiments."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every random number generator used in the project.

    We seed Python's ``random``, NumPy and PyTorch together because data
    sampling, weight initialisation and dropout can each draw from a different
    generator; leaving one unseeded is enough to make runs non-reproducible.

    Args:
        seed: Integer seed (taken from the YAML config, never hard-coded).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # The MPS backend keeps its own generator on Apple Silicon; seed it too so
    # that results match between runs on the M-series GPU.
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
