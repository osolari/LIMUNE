"""AnnData / Scanpy helper with no hard anndata or scanpy dependency.

Adapted from MERIDIAN's ``anndata.py`` (MIT, (c) 2026 Alexander Tarashansky, OpenEvidence). Changes:
LIMUNE model; no precomputed-graph path yet; novelty p-values instead of MERIDIAN's diagnostics.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .model import LIMUNE


def _resolve_input(adata: Any, use_rep: str | None):
    if use_rep is not None:
        if use_rep == "X":
            return adata.X, "X"
        if not hasattr(adata, "obsm") or use_rep not in adata.obsm:
            avail = list(adata.obsm.keys()) if hasattr(adata, "obsm") else []
            raise KeyError(f"Representation {use_rep!r} not found in adata.obsm (available: {avail}).")
        return adata.obsm[use_rep], f"obsm:{use_rep}"
    if hasattr(adata, "obsm") and "X_pca" in adata.obsm:
        return adata.obsm["X_pca"], "obsm:X_pca"
    if hasattr(adata, "X"):
        return adata.X, "X"
    raise TypeError("Expected an AnnData-like object with .obsm or .X.")


def _dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


def embed_anndata(adata: Any, *, use_rep: str | None = None, key_added: str = "X_limune",
                  model: LIMUNE | None = None, pvalue_key: str | None = None, copy: bool = False,
                  return_model: bool = False, **limune_kwargs):
    """Fit LIMUNE on ``adata.obsm[use_rep]`` (default X_pca, else X), or place ``adata`` with a fitted
    ``model``. With ``model`` and ``pvalue_key``, conformal novelty p-values go to ``adata.obs``."""
    target = adata.copy() if copy else adata
    X_in, source = _resolve_input(target, use_rep)
    X_in = _dense(X_in)
    if model is not None:
        if limune_kwargs:
            raise ValueError("Do not pass constructor arguments when placing with an existing model.")
        coords = model.transform(X_in)
        if pvalue_key is not None and hasattr(target, "obs"):
            target.obs[pvalue_key] = model.novelty_pvalues(X_in).astype(np.float32)
        fitted = model
    else:
        fitted = LIMUNE(**limune_kwargs)
        coords = fitted.fit_transform(X_in)
    target.obsm[key_added] = np.asarray(coords, dtype=np.float32)
    if hasattr(target, "uns"):
        target.uns[f"{key_added}_params"] = {
            "source": source, "mode": "transform" if model is not None else "fit",
            "nu": fitted.nu, "lam": fitted.lam, "global_model": fitted.global_model,
            "target": getattr(fitted, "target_", fitted.target), "seed": fitted.seed,
        }
    if return_model:
        return target, fitted
    return target if copy else None
