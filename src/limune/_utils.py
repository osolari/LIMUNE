"""Device handling, input validation, affine standardisation, and small numerical helpers."""
from __future__ import annotations

import math

import numpy as np
import torch


def get_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "mps":
        raise ValueError("MPS devices do not support float64 reductions needed by LIMUNE; use 'cpu' or 'cuda'")
    return dev


def as_float_tensor(X, device: torch.device, dtype=torch.float32) -> torch.Tensor:
    if isinstance(X, torch.Tensor):
        t = X.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(np.ascontiguousarray(X), dtype=dtype, device=device)
    if t.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {tuple(t.shape)}")
    if t.shape[0] < 1 or t.shape[1] < 1:
        raise ValueError(f"input array must be non-empty, got shape {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError("input contains NaN or infinite values")
    return t


def preprocess(X: torch.Tensor, metric: str) -> torch.Tensor:
    """Map the input so that Euclidean distance realises the requested metric.

    euclidean: unchanged; cosine: rows scaled to unit norm (Euclidean distance is a monotone
    function of cosine distance); correlation: rows centred, then scaled to unit norm.
    """
    if metric == "euclidean":
        return X
    orig_dtype = X.dtype
    X64 = X.double()
    if metric == "cosine":
        out = X64 / X64.norm(dim=1, keepdim=True).clamp_min(1e-30)
        return out.to(orig_dtype)
    if metric == "correlation":
        Xc = X64 - X64.mean(dim=1, keepdim=True)
        out = Xc / Xc.norm(dim=1, keepdim=True).clamp_min(1e-30)
        return out.to(orig_dtype)
    raise ValueError(f"unknown metric {metric!r}; use 'euclidean', 'cosine' or 'correlation'")


class InputScaler:
    """Exact double-precision affine input standardisation for Euclidean metrics, and row
    normalisation for cosine/correlation metrics.

    For ``metric='euclidean'``, centres by the global feature mean ``mu`` and divides by the
    isotropic root-mean-square coordinate deviation ``s`` in float64 before converting to float32.
    Storing ``(mu, s)`` ensures ``transform()`` and ``novelty_pvalues()`` apply the identical
    affine map and makes float32 kNN distances strictly invariant to translation and uniform scaling.
    """

    def __init__(self, metric: str = "euclidean"):
        if metric not in ("euclidean", "cosine", "correlation"):
            raise ValueError(f"unknown metric {metric!r}; use 'euclidean', 'cosine' or 'correlation'")
        self.metric = metric
        self.mean_: torch.Tensor | None = None
        self.scale_: float = 1.0
        self.n_features_in_: int | None = None

    @torch.no_grad()
    def fit_transform(self, X, device: torch.device, min_samples: int = 1) -> torch.Tensor:
        X64 = as_float_tensor(X, device, dtype=torch.float64)
        if X64.shape[0] < min_samples:
            raise ValueError(f"LIMUNE needs at least {min_samples} points, got {X64.shape[0]}")
        self.n_features_in_ = int(X64.shape[1])
        if self.metric == "euclidean":
            mu = X64.mean(dim=0)
            Xc = X64 - mu
            s = float(torch.sqrt((Xc * Xc).mean()).item())
            if not math.isfinite(s) or s <= 0.0:
                s = 1.0
            self.mean_ = mu
            self.scale_ = s
            return (Xc / s).to(dtype=torch.float32).contiguous()
        self.mean_ = None
        self.scale_ = 1.0
        return preprocess(X64, self.metric).to(dtype=torch.float32).contiguous()

    @torch.no_grad()
    def transform(self, X, device: torch.device) -> torch.Tensor:
        if self.n_features_in_ is None:
            raise RuntimeError("InputScaler must be fitted before calling transform")
        X64 = as_float_tensor(X, device, dtype=torch.float64)
        if int(X64.shape[1]) != self.n_features_in_:
            raise ValueError(
                f"X has {X64.shape[1]} features, but LIMUNE was fitted with {self.n_features_in_} features"
            )
        if self.metric == "euclidean":
            assert self.mean_ is not None
            mu = self.mean_.to(device=device, dtype=torch.float64)
            return ((X64 - mu) / self.scale_).to(dtype=torch.float32).contiguous()
        return preprocess(X64, self.metric).to(dtype=torch.float32).contiguous()


def log2_floor(x: float) -> int:
    return int(np.floor(np.log2(max(x, 1.0))))
