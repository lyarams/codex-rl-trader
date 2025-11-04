"""Shared utilities for RL trader tooling."""

from __future__ import annotations

import random
import pathlib
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch optional during tests
    torch = None


def ensure_dir(path: str) -> pathlib.Path:
    target = pathlib.Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def set_global_seed(seed: Optional[int]) -> None:
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
