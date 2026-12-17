"""Device handling and small numerical helpers."""
from __future__ import annotations

import numpy as np
import torch


def get_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def as_float_tensor(X, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(X, torch.Tensor):
        return X.to(device=device, dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(X), dtype=dtype, device=device)


def preprocess(X: torch.Tensor, metric: str) -> torch.Tensor:
    """Map the input so that Euclidean distance realises the requested metric.

    euclidean: unchanged; cosine: rows scaled to unit norm (Euclidean distance is a monotone
    function of cosine distance); correlation: rows centred, then scaled to unit norm.
    """
    if metric == "euclidean":
        return X
    if metric == "cosine":
        return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if metric == "correlation":
        Xc = X - X.mean(dim=1, keepdim=True)
        return Xc / Xc.norm(dim=1, keepdim=True).clamp_min(1e-12)
    raise ValueError(f"unknown metric {metric!r}; use 'euclidean', 'cosine' or 'correlation'")


def log2_floor(x: float) -> int:
    return int(np.floor(np.log2(max(x, 1.0))))
