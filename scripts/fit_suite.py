"""Fast embedding runner for benchmark suites and LIMUNE ablation arms.

Saves ``runs/<data>_<method>[_s<seed>].npy`` atomically and appends timing + peak GPU memory
to ``runs/fit_times.jsonl``, deferring metric evaluation to the unified batch scorer
``scripts/score_suite.py`` (avoiding per-seed ZADU / PNG overhead).

Supports all 13 main-container methods in ``bench/anchormap/run.py`` (``limune``, ``meridian07``,
``anchormap``, ``ncvisplus``, ``dreams``, ``tsne``, ``umap``, ``pacmap``, ``localmap``, ``trimap``,
``phate``, ``umato``, ``pca``) as well as any ``limune-<arm>`` defined in ``scripts/pilot.py::ARMS``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap"), "scripts"):
    sys.path.insert(0, os.path.join(ROOT, sub))

from data import load  # noqa: E402
from run import run_method  # noqa: E402

from pilot import ARMS  # noqa: E402

RUNS = os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs")


def _fit_one(method: str, X: np.ndarray, seed: int) -> np.ndarray:
    if method.startswith("limune-"):
        arm = method[len("limune-"):]
        if arm not in ARMS:
            raise ValueError(f"unknown LIMUNE arm {arm!r}; valid: {sorted(ARMS)}")
        from limune import LIMUNE
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return LIMUNE(device=dev, seed=seed, **ARMS[arm]).fit_transform(np.ascontiguousarray(X, dtype=np.float32))
    return np.asarray(run_method(method, X, {}, seed), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--skip-done", action="store_true")
    a = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    log_path = os.path.join(RUNS, "fit_times.jsonl")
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
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                try:
                    Y = _fit_one(m, X, seed)
                except Exception as e:
                    n_failed += 1
                    print("FAILED", d, m, seed, repr(e)[:300], file=sys.stderr, flush=True)
                    continue
                dt = round(time.perf_counter() - t0, 3)
                vram_mb = (
                    round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                    if torch.cuda.is_available()
                    else 0.0
                )
                tmp = os.path.join(RUNS, f".{d}_{m}_s{seed}.{os.getpid()}.tmp.npy")
                np.save(tmp, np.asarray(Y, dtype=np.float32))
                os.replace(tmp, out)
                rec = dict(data=d, method=m, seed=seed, seconds=dt, peak_vram_mb=vram_mb, n=int(len(Y)))
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
