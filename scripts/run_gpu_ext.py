"""Run isolated-environment GPU baselines (cuml_umap, cuml_tsne, torchdr_umap) and save embeddings
in the exact runs/<data>_<method>[_s<seed>].npy layout expected by bench/anchormap/score_final.py.

    python scripts/run_gpu_ext.py --data mnist fmnist --methods cuml_umap cuml_tsne torchdr_umap --seeds 0 1 2 3 4 --skip-done
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

if not hasattr(torch, "compiler"):
    class _DummyCompiler:
        @staticmethod
        def disable(fn=None, **_kw):
            return (lambda f: f) if fn is None else fn

    torch.compiler = _DummyCompiler()  # type: ignore[attr-defined]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench", "anchormap"))
sys.path.insert(0, os.path.join(ROOT, "bench"))

from data import load  # noqa: E402

RUNS = os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs")


def _to_numpy(Y) -> np.ndarray:
    if isinstance(Y, torch.Tensor):
        return Y.detach().cpu().numpy().astype(np.float32)
    if hasattr(Y, "get"):
        return np.asarray(Y.get(), dtype=np.float32)
    return np.asarray(Y, dtype=np.float32)


def run_ext_method(method: str, X: np.ndarray, seed: int) -> np.ndarray:
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    if method == "cuml_umap":
        from cuml.manifold import UMAP
        return _to_numpy(UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(Xf))
    if method == "cuml_tsne":
        from cuml.manifold import TSNE
        return _to_numpy(TSNE(n_components=2, perplexity=30.0, random_state=seed).fit_transform(Xf))
    if method == "torchdr_umap":
        from torchdr import UMAP as TorchUMAP
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = TorchUMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seed, device=dev)
        return _to_numpy(m.fit_transform(Xf))
    raise ValueError(f"unknown gpu_ext method {method!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["cuml_umap", "cuml_tsne", "torchdr_umap"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    log_path = os.path.join(RUNS, "gpu_ext_times.jsonl")
    n_failed = 0

    for d in a.data:
        X = None
        for m in a.methods:
            for seed in a.seeds:
                out = os.path.join(RUNS, f"{d}_{m}" + (f"_s{seed}" if seed else "") + ".npy")
                if a.skip_done and os.path.exists(out):
                    continue
                if X is None:
                    X, _ = load(d)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                t0 = time.perf_counter()
                try:
                    Y = run_ext_method(m, X, seed)
                except Exception as e:
                    n_failed += 1
                    print("FAILED", d, m, seed, repr(e)[:300], file=sys.stderr, flush=True)
                    continue
                dt = round(time.perf_counter() - t0, 3)
                np.save(out, np.asarray(Y, dtype=np.float32))
                rec = dict(data=d, method=m, seed=seed, seconds=dt, shape=list(Y.shape))
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
