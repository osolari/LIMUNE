"""Phase 4 secondary audit E8: 8-seed Procrustes R^2 stability across core datasets, comparing
LIMUNE (default Landmark-MDS init and random init), MERIDIAN 0.7 (default PCA and random init),
AnchorMap, DREAMS, t-SNE, and UMAP (default spectral and random init).

    python scripts/exp_stability.py --out results/phase4_secondary
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from data import load  # noqa: E402
from run import run_method  # noqa: E402

_mer_spec = importlib.util.spec_from_file_location(
    "mer_metrics", os.path.join(ROOT, "bench", "meridian", "metrics.py")
)
assert _mer_spec is not None and _mer_spec.loader is not None
_mer_mod = importlib.util.module_from_spec(_mer_spec)
_mer_spec.loader.exec_module(_mer_mod)
procrustes_r2 = _mer_mod.procrustes_r2

DATASETS = [
    "merroll", "mammoth", "mertree", "hydra", "immune", "heart",
    "mnistpca", "fmnistpca", "digits", "usps", "kmnistpca", "pancreas",
]
METHODS = ["limune", "limune_rand", "meridian07", "meridian07_rand", "anchormap", "dreams", "tsne", "umap", "umap_rand"]


def _fit(method: str, X: np.ndarray, seed: int, dev: str) -> np.ndarray:
    from limune import LIMUNE

    Xf = np.ascontiguousarray(X, dtype=np.float32)
    if method == "limune":
        tgt = "geodesic" if len(Xf) == 15000 and Xf.shape[1] == 3 else "ambient"
        return LIMUNE(target=tgt, seed=seed, device=dev).fit_transform(Xf)
    if method == "limune_rand":
        tgt = "geodesic" if len(Xf) == 15000 and Xf.shape[1] == 3 else "ambient"
        return LIMUNE(target=tgt, init="random", seed=seed, device=dev).fit_transform(Xf)
    if method == "meridian07_rand":
        from meridian import MERIDIAN
        return np.asarray(MERIDIAN(init="random", seed=100 + seed, device=dev).fit_transform(Xf), dtype=np.float32)
    if method == "umap_rand":
        import umap
        return np.asarray(umap.UMAP(init="random", random_state=seed, n_jobs=8).fit_transform(Xf), dtype=np.float32)
    return np.asarray(run_method(method, Xf, {}, seed), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase4_secondary"))
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--data", nargs="+", default=DATASETS)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "procrustes8.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        done = set(zip(prev["data"], prev["method"]))

    for dname in a.data:
        try:
            X, _ = load(dname)
        except Exception as e:
            print(f"skip stability {dname}: {e}", flush=True)
            continue
        for m in a.methods:
            if (dname, m) in done:
                continue
            maps = []
            try:
                for s in range(a.n_seeds):
                    maps.append(_fit(m, X, s, dev))
            except Exception as e:
                print("FAILED", dname, m, repr(e)[:200], flush=True)
                continue
            # Reference comparison (seeds 1..7 vs seed 0, matching MERIDIAN Table 1) + all 28 pairs
            vs_ref = [float(procrustes_r2(maps[0], maps[s])) for s in range(1, a.n_seeds)]
            all_pairs = [
                float(procrustes_r2(maps[i], maps[j]))
                for i in range(a.n_seeds)
                for j in range(i + 1, a.n_seeds)
            ]
            row = dict(
                data=dname, method=m, n_seeds=a.n_seeds,
                median_vs_s0=float(np.median(vs_ref)),
                min_vs_s0=float(np.min(vs_ref)),
                mean_pairwise=float(np.mean(all_pairs)),
                median_pairwise=float(np.median(all_pairs)),
                min_pairwise=float(np.min(all_pairs)),
                sd_pairwise=float(np.std(all_pairs)),
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"stab    {dname:12s} {m:16s} med={row['median_pairwise']:.4f} min={row['min_pairwise']:.4f}", flush=True)


if __name__ == "__main__":
    main()
