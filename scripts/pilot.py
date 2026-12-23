"""Phase 2 pilot: LIMUNE arms on MERIDIAN's core datasets, scored by MERIDIAN's own Table 1 protocol
(3,000 probes against all N, 50,000 pairs; ``bench/meridian/metrics.py``) plus R_NX AUC (log-K weights,
5,000-point subsample; AnchorMap's ``_rnx_auc``) and, for the roll and S-curve, MERIDIAN's sheet metrics.

    python scripts/pilot.py fit --data mnistpca --arm default --seed 0     # fit, save, score
    python scripts/pilot.py score --data mnistpca                          # score every saved map not yet scored

Maps go to runs/<data>_<method>[_s<seed>].npy (the convention of bench/anchormap/run.py, so
bench/anchormap/score_final.py scores them too); rows go to runs/pilot.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap"), os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))

RUNS = os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs")

ARMS = {
    "default": {},
    "lam1.5": dict(lam=1.5),
    "bipartite": dict(pair_graph="bipartite"),
    "lam0": dict(lam=0.0),
    "lam0.5": dict(lam=0.5),
    "lam1": dict(lam=1.0),
    "lam4": dict(lam=4.0),
    "lam8": dict(lam=8.0),
    "gauss": dict(global_model="gauss", lam=0.5),
    "lognormal": dict(global_model="lognormal", lam=1.0),
    "n4scale": dict(max_scale="n/4", k_dense=32, k_coarse=8),
    "single30": dict(max_scale=[30]),
    "geodesic": dict(target="geodesic"),
    "diffusion": dict(target="diffusion"),
    "auto": dict(target="auto"),
    "sea": dict(affinity="sea"),
    "ee1": dict(exaggeration=1.0),
    "pcainit": dict(init="pca"),
    "nu0.5": dict(nu=0.5),
    "noprecond": dict(precondition=False),
}


def _sheet_t(name):
    if name == "merroll":
        from unroll_battery import roll
        X, t, h = roll(15000, 0.05, 0)
        return t, h
    if name == "merscurve":
        from sklearn.datasets import make_s_curve
        _, t = make_s_curve(10000, noise=0.05, random_state=0)
        return t, None
    return None, None


def score(name, X, Y, y, device):
    import importlib.util

    from metrics import evaluate_embedding  # bench/meridian/metrics.py
    spec = importlib.util.spec_from_file_location("am_metrics", os.path.join(ROOT, "bench", "anchormap", "metrics.py"))
    am = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(am)
    out = evaluate_embedding(X, Y, y if y is not None and name not in ("merroll", "merscurve", "mammoth") else None,
                             device=device)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(X), min(5000, len(X)), replace=False)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    out["rnx_auc"] = am._rnx_auc(torch.as_tensor(X[sub], device=dev), torch.as_tensor(Y[sub], device=dev))
    t, h = _sheet_t(name)
    if t is not None:
        from unroll_battery import sheet_r2, t_spearman
        out["t_spearman"] = t_spearman(Y, t)
        if h is not None:
            out["sheet_r2"] = sheet_r2(Y, t, h)
    return out


def _append(row):
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, "pilot.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def cmd_fit(a):
    from data import load

    from limune import LIMUNE
    X, y = load(a.data)
    X = np.ascontiguousarray(X, dtype=np.float32)
    kw = dict(ARMS[a.arm], **json.loads(a.opts or "{}"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    m = LIMUNE(seed=a.seed, device=device, **kw).fit(X)
    seconds = time.perf_counter() - t0
    Y = m.embedding_.cpu().numpy()
    name = f"limune-{a.arm}"
    os.makedirs(RUNS, exist_ok=True)
    np.save(os.path.join(RUNS, f"{a.data}_{name}" + (f"_s{a.seed}" if a.seed else "") + ".npy"), Y)
    row = dict(data=a.data, method=name, seed=a.seed, seconds=round(seconds, 2), n_iter=m.n_iter_,
               converged=bool(m.converged_), kl=m.kl_, r=(m.global_params_ or {}).get("r"), target=m.target_,
               timings=m.timings_, opts=kw)
    row.update(score(a.data, X, Y, y, device))
    _append(row)
    print(json.dumps(row))


def cmd_score(a):
    """Score saved maps of other methods (e.g. bench/anchormap/run.py outputs) with the same protocol."""
    from data import load
    path = os.path.join(RUNS, "pilot.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["data"], r["method"], int(r["seed"])))
    X, y = load(a.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for f in sorted(glob.glob(os.path.join(RUNS, f"{a.data}_*.npy"))):
        stem = os.path.basename(f)[len(a.data) + 1:-4]
        m, seed = (stem.rsplit("_s", 1) if "_s" in stem and stem.rsplit("_s", 1)[1].isdigit() else (stem, "0"))
        if (a.data, m, int(seed)) in done:
            continue
        Y = np.load(f)
        row = dict(data=a.data, method=m, seed=int(seed))
        row.update(score(a.data, np.asarray(X, np.float32), Y, y, device))
        _append(row)
        print(json.dumps(row))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--arm", default="default", choices=sorted(ARMS))
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--opts", default=None, help="JSON of extra LIMUNE keyword arguments")
    s = sp.add_parser("score")
    s.add_argument("--data", required=True)
    a = ap.parse_args()
    (cmd_fit if a.cmd == "fit" else cmd_score)(a)


if __name__ == "__main__":
    main()
