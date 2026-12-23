"""Export Procrustes-aligned 2-D gallery embeddings (seed 0) and 3-D reference point clouds
for the 6 showcase datasets into a single compact archive ``results/phase3_dev/gallery_maps.npz``
so ``scripts/paper_figures.py`` renders ``fig_gallery.pdf`` without needing raw ``runs/*.npy``.

    python scripts/export_gallery_maps.py --runs runs --out results/phase3_dev/gallery_maps.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("bench", os.path.join("bench", "anchormap"), os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from data import load  # noqa: E402
from unroll_battery import roll  # noqa: E402

GALLERY_SETS = ["merroll", "mammoth", "mertree", "hydra", "immune", "mnist"]
GALLERY_METHODS = ["umap", "tsne", "anchormap", "meridian07", "limune", "limune-auto"]


def _align_to(Y: np.ndarray, Y_ref: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes rotation/reflection onto Y_ref's orientation (preserving Y's own shape & aspect)."""
    A = (Y_ref - Y_ref.mean(0)).astype(np.float64)
    B = (Y - Y.mean(0)).astype(np.float64)
    n_sub = min(len(A), 20000)
    idx = np.linspace(0, len(A) - 1, n_sub, dtype=int)
    U, _, Vt = np.linalg.svd(B[idx].T @ A[idx], full_matrices=False)
    R = U @ Vt
    out = B @ R
    s = max(float(np.sqrt((out * out).sum(1).mean())), 1e-12)
    return (out / s).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase3_dev", "gallery_maps.npz"))
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    arrays: dict[str, np.ndarray] = {}

    for d in GALLERY_SETS:
        try:
            X, y = load(d)
        except Exception as e:
            print(f"skip gallery {d}: {e}", flush=True)
            continue
        if d == "merroll":
            _, t, _ = roll(15000, 0.05, 0)
            arrays[f"{d}_c"] = t.astype(np.float32)
            arrays[f"{d}_X3d"] = X[:, :3].astype(np.float32)
        else:
            if y is not None:
                arrays[f"{d}_c"] = y.astype(np.int32)
            if d == "mammoth":
                arrays[f"{d}_X3d"] = X[:, :3].astype(np.float32)

        # Prefer limune-auto on merroll (where automatic target selection picks geodesic), limune elsewhere
        ref_Y = None
        loaded: dict[str, np.ndarray] = {}
        for m in GALLERY_METHODS:
            p0 = os.path.join(a.runs, f"{d}_{m}.npy")
            ps0 = os.path.join(a.runs, f"{d}_{m}_s0.npy")
            f = p0 if os.path.exists(p0) else (ps0 if os.path.exists(ps0) else None)
            if f is None:
                continue
            Y = np.load(f).astype(np.float32)
            if len(Y) != len(X):
                continue
            loaded[m] = Y
        anchor_key = "limune-auto" if (d == "merroll" and "limune-auto" in loaded) else ("limune" if "limune" in loaded else next(iter(loaded), None))
        if anchor_key is None:
            continue
        Yc = loaded[anchor_key] - loaded[anchor_key].mean(0)
        # Canonicalise reference orientation by principal axes of Yc
        _, _, Vt0 = np.linalg.svd(Yc.astype(np.float64), full_matrices=False)
        ref_Y = (Yc.astype(np.float64) @ Vt0.T).astype(np.float32)
        if ref_Y[:, 0].skew() if hasattr(ref_Y[:, 0], "skew") else (np.median(ref_Y[:, 0]) > 0):
            pass

        for m, Y in loaded.items():
            key_m = "limune" if (d == "merroll" and m == "limune-auto") else m
            if d == "merroll" and m == "limune" and "limune-auto" in loaded:
                arrays[f"{d}_limune_ambient"] = _align_to(Y, ref_Y)
            else:
                arrays[f"{d}_{key_m}"] = _align_to(Y, ref_Y)
        print(f"exported gallery {d:12s} methods={list(loaded)}", flush=True)

    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out} ({len(arrays)} arrays)", flush=True)


if __name__ == "__main__":
    main()
