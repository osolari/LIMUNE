"""Datasets of MERIDIAN's core suite that AnchorMap's ``data.py`` does not provide, registered into its
``LOADERS`` so that ``run.py`` and ``score_final.py`` handle them like the 71.

Names avoid underscores: the scorer splits ``<data>_<method>.npy`` at the first underscore.

    merroll     MERIDIAN's Swiss roll: 15k, noise 0.05 (``bench/meridian/unroll_battery.roll``)
    merscurve   S-curve, 10k, noise 0.05
    mertree     three-level cluster tree, 30k x 50: 3 branches, 12 groups, 60 clusters. MERIDIAN's
                generator is not shipped; this is our reconstruction from the paper's description
                (Section 3.1), not the same draw.
    mnistpca, fmnistpca, kmnistpca   50-component PCA of the raw pixel sets (MERIDIAN's inputs)
    pancreas, hydra, immune, heart   single-cell atlases as 50-component PCA. Expect
                ``data/<name>.h5ad`` with ``obsm['X_pca']`` and a cell-type column in ``obs``; see
                docs/dev/PLANS_01.md for sources (to confirm before use).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "meridian"))


def _bands(t, k=8):
    return np.minimum((np.argsort(np.argsort(t)) * k) // len(t), k - 1).astype(np.int64)


def merroll():
    from unroll_battery import roll
    X, t, _ = roll(15000, 0.05, 0)
    return X.astype(np.float32), _bands(t)


def merscurve():
    from sklearn.datasets import make_s_curve
    X, t = make_s_curve(10000, noise=0.05, random_state=0)
    return X.astype(np.float32), _bands(t)


def mertree(n=30000, d=50, seed=0):
    rng = np.random.default_rng(seed)
    labels, X = [], []
    per = n // 60
    for b in range(3):
        cb = rng.normal(0, 12, d)
        for g in range(4):
            cg = cb + rng.normal(0, 4, d)
            for c in range(5):
                cc = cg + rng.normal(0, 1.5, d)
                X.append(cc + 0.5 * rng.normal(size=(per, d)))
                labels.append(np.full(per, b * 20 + g * 5 + c))
    X = np.concatenate(X).astype(np.float32)
    y = np.concatenate(labels).astype(np.int64)
    p = rng.permutation(len(X))
    return X[p], y[p]


def _pca50(loader):
    from sklearn.decomposition import PCA
    X, y = loader()
    return PCA(50, random_state=0, svd_solver="randomized").fit_transform(X).astype(np.float32), y


def _h5ad(name, label_keys=("cell_type", "celltype", "final_annotation", "cell_ontology_class", "louvain")):
    import h5py
    from data import ROOT
    path = os.path.join(ROOT, f"{name}.h5ad")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: download it first (docs/dev/PLANS_01.md, data sources)")
    with h5py.File(path, "r") as f:
        X = np.asarray(f["obsm"]["X_pca"][:, :50], dtype=np.float32)
        obs = f["obs"]
        for key in label_keys:
            if key in obs:
                node = obs[key]
                codes = np.asarray(node["codes"] if hasattr(node, "keys") else node)
                _, y = np.unique(codes, return_inverse=True)
                return X, y.astype(np.int64)
    return X, None


def register(LOADERS: dict, module) -> None:
    LOADERS.update(
        merroll=merroll, merscurve=merscurve, mertree=mertree,
        mnistpca=lambda: _pca50(module.mnist), fmnistpca=lambda: _pca50(module.fashion_mnist),
        kmnistpca=lambda: _pca50(module.kmnist),
        pancreas=lambda: _h5ad("pancreas"), hydra=lambda: _h5ad("hydra"),
        immune=lambda: _h5ad("immune"), heart=lambda: _h5ad("heart"),
    )


# Phase 2 pilot uses ONLY dev-overlapping or synthetic sets so pancreas/hydra/immune/heart/merroll remain untouched held-out sets
PILOT = ["merscurve", "mammoth", "mertree", "digits", "mnistpca", "fmnistpca", "kmnistpca", "pbmc3k"]
MERIDIAN_CORE13 = ["merroll", "merscurve", "mammoth", "mertree", "digits", "usps", "mnistpca", "fmnistpca",
                   "kmnistpca", "pbmc3k", "pancreas", "hydra", "immune", "heart"]
