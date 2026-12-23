"""Unified 8-metric GPU/CPU scorer for development and held-out benchmark suites.

Computes the exact 7 ranked metrics of AnchorMap's published scorer (``score_final.py`` + ``score_tc.py``:
``lcmc_raw``, ``trust``, ``cont``, ``knn10``, ``spearman``, ``demap``, ``centroid_spearman``, plus ``ari``)
together with ``rnx_auc`` (log-K weights over all K, ``metrics._rnx_auc``) and ``q_local`` / ``q_global``
in a single pass per dataset, precomputing all data-side distance, geodesic, and rank structures once.

Writes:
  - ``<out_dir>/scores_per_seed.csv`` (one row per dataset, method, seed)
  - ``<out_dir>/scores_mean.csv``     (seed-averaged per dataset and method, plus ``n_seeds`` and ``rnx_auc_sd``)

Example:
    python scripts/score_suite.py --suite 71 --runs runs --out results/phase3_dev
    python scripts/score_suite.py --suite heldout --runs runs --out results/phase4_heldout
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench", "anchormap"))
sys.path.insert(0, os.path.join(ROOT, "bench"))

from data import load  # noqa: E402
from score_final import spearman, trust  # noqa: E402

_am_spec = importlib.util.spec_from_file_location(
    "am_metrics", os.path.join(ROOT, "bench", "anchormap", "metrics.py")
)
assert _am_spec is not None and _am_spec.loader is not None
_am_mod = importlib.util.module_from_spec(_am_spec)
_am_spec.loader.exec_module(_am_mod)
_rank_rows = _am_mod._rank_rows

COLS = [
    "data", "method", "seed", "mtime",
    "lcmc_raw", "trust", "cont", "knn10",
    "spearman", "demap", "centroid_spearman",
    "rnx_auc", "q_local", "q_global", "ari",
]
METRIC_COLS = [
    "lcmc_raw", "trust", "cont", "knn10",
    "spearman", "demap", "centroid_spearman",
    "rnx_auc", "q_local", "q_global", "ari",
]
# Datasets whose integer y array encodes continuous manifold bands rather than discrete clusters
BANDS = {
    "scurve", "swissroll", "mammoth", "torus",
    "merroll", "merscurve", "swissrollhole", "twinpeaks", "severedsphere", "helicoid12k",
}


class UnifiedSide:
    """Data side of one fixed 10k evaluation subsample, shared across all methods and seeds."""

    def __init__(self, X: torch.Tensor, idx: np.ndarray, seed: int, dev: torch.device):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        self.dev = dev
        self.idx = torch.as_tensor(idx, device=dev)
        x = X[self.idx]
        n = len(idx)
        self.n = n
        dh = torch.cdist(x, x)
        dh_rank = dh.clone()
        dh_rank.fill_diagonal_(-1.0)
        self.rk_h = _rank_rows(dh_rank)
        del dh_rank

        dh.fill_diagonal_(float("inf"))
        v, i = dh.topk(10, largest=False)
        self.nn_h = i
        self.dh = dh

        g = csr_matrix(
            (v.cpu().numpy().ravel(), (np.repeat(np.arange(n), 10), i.cpu().numpy().ravel())),
            shape=(n, n),
        )
        rng = np.random.default_rng(seed)
        self.src = np.sort(rng.choice(n, min(2000, n), replace=False))
        geo = dijkstra(g, directed=False, indices=self.src).astype(np.float32)
        geo_ok = np.isfinite(geo) & (geo > 0)
        self.geo = torch.as_tensor(geo[geo_ok], device=dev)
        self.geo_okt = torch.as_tensor(geo_ok, device=dev)

        m = n * (n - 1) // 2
        gen = torch.Generator(device=dev).manual_seed(seed)
        pk = torch.randint(0, n, (2, min(2_000_000, m) * 2), device=dev, generator=gen)
        pk = pk[:, pk[0] != pk[1]][:, :min(2_000_000, m)]
        self.pairs = pk
        dh0 = dh.clone()
        dh0.fill_diagonal_(0.0)
        self.a = dh0[pk[0], pk[1]]
        del dh0
        self.not_diag = ~torch.eye(n, dtype=torch.bool, device=dev)

    def score(self, Y: torch.Tensor) -> dict[str, float]:
        n = self.n
        y = Y[self.idx]
        dl = torch.cdist(y, y)

        dl_rank = dl.clone()
        dl_rank.fill_diagonal_(-1.0)
        rk_l = _rank_rows(dl_rank)
        del dl_rank
        m_rk = torch.maximum(self.rk_h, rk_l)[self.not_diag]
        del rk_l
        q = torch.bincount(m_rk, minlength=n).double().cumsum(0)[1:n - 1]
        del m_rk
        K = torch.arange(1, n - 1, device=self.dev).double()
        qnx = q / (K * n)
        rnx = ((n - 1) * qnx - K) / (n - 1 - K)
        rnx_auc = float((rnx / K).sum() / (1.0 / K).sum())
        lcmc_curve = qnx - K / (n - 1)
        km = int(lcmc_curve.argmax()) + 1
        q_loc = float(qnx[:km].mean())
        q_glob = float(qnx[km:].mean()) if km < len(qnx) else float("nan")

        dl.fill_diagonal_(float("inf"))
        nn_l = dl.topk(10, largest=False).indices
        tr = trust(self.dh, nn_l, 10)
        ct = trust(dl, self.nn_h, 10)
        k10 = float((nn_l[:, :, None] == self.nn_h[:, None, :]).any(2).float().mean())

        dl.fill_diagonal_(0.0)
        sp = spearman(self.a, dl[self.pairs[0], self.pairs[1]])
        lo = dl[torch.as_tensor(self.src, device=self.dev)][self.geo_okt]
        dm = spearman(self.geo, lo)
        return dict(
            trust=tr, cont=ct, knn10=k10, spearman=sp, demap=dm,
            rnx_auc=rnx_auc, q_local=q_loc, q_global=q_glob,
        )


def _resolve_datasets(suite: str | None, names: list[str]) -> list[str]:
    out = list(names)
    if suite == "71":
        out += open(os.path.join(ROOT, "bench", "anchormap", "datasets71.txt")).read().split()
    elif suite == "heldout":
        out += open(os.path.join(ROOT, "bench", "datasets_heldout.txt")).read().split()
    elif suite == "pilot":
        import extra_data
        out += list(extra_data.PILOT)
    elif suite == "core13":
        import extra_data
        out += list(extra_data.MERIDIAN_CORE13)
    return list(dict.fromkeys(out))


def aggregate_means(per_seed_csv: str, out_mean_csv: str) -> pd.DataFrame:
    df = pd.read_csv(per_seed_csv)
    if df.empty:
        df.to_csv(out_mean_csv, index=False)
        return df
    df = df.sort_values("mtime").drop_duplicates(["data", "method", "seed"], keep="last")
    present = [c for c in METRIC_COLS if c in df.columns]
    agg = df.groupby(["data", "method"], as_index=False)[present].mean()
    counts = df.groupby(["data", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        rnx_auc_sd=("rnx_auc", "std"),
        lcmc_sd=("lcmc_raw", "std"),
        spearman_sd=("spearman", "std"),
    )
    merged = agg.merge(counts, on=["data", "method"], how="left")
    merged.to_csv(out_mean_csv, index=False)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["71", "heldout", "pilot", "core13"], default=None)
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--methods", nargs="+", default=["*"])
    ap.add_argument("--runs", default=os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs"))
    ap.add_argument("--out", required=True, help="output directory for scores_per_seed.csv and scores_mean.csv")
    ap.add_argument("--skip-ari", action="store_true", help="skip k-means ARI to speed up large ablation sweeps")
    a = ap.parse_args()

    datasets = _resolve_datasets(a.suite, a.data)
    if not datasets:
        raise SystemExit("specify --suite or --data")
    os.makedirs(a.out, exist_ok=True)
    per_seed_path = os.path.join(a.out, "scores_per_seed.csv")
    mean_path = os.path.join(a.out, "scores_mean.csv")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    done: set[tuple[str, str, str, str]] = set()
    if os.path.exists(per_seed_path):
        prev = pd.read_csv(per_seed_path)
        if not prev.empty:
            done = set(map(tuple, prev[["data", "method", "seed", "mtime"]].astype(str).values))
    else:
        with open(per_seed_path, "w") as fh:
            fh.write(",".join(COLS) + "\n")

    for d in datasets:
        todo = []
        for f in sorted(glob.glob(os.path.join(a.runs, f"{d}_*.npy"))):
            stem = os.path.basename(f)[len(d) + 1:-4]
            m, seed = (stem.rsplit("_s", 1) if "_s" in stem and stem.rsplit("_s", 1)[1].isdigit() else (stem, "0"))
            mt = str(int(os.path.getmtime(f)))
            if any(fnmatch.fnmatch(m, p) for p in a.methods) and (d, m, str(seed), mt) not in done:
                todo.append((m, str(seed), mt, f))
        if not todo:
            continue
        try:
            Xn, lab = load(d)
        except Exception as e:
            print("skip", d, repr(e)[:120], flush=True)
            continue
        X = torch.as_tensor(np.asarray(Xn, np.float32), device=dev)
        n = len(X)
        real = lab is not None and d not in BANDS and len(np.unique(lab)) > 1

        with torch.no_grad():
            q = torch.as_tensor(np.random.default_rng(0).choice(n, min(5000, n), replace=False), device=dev)
            # qknn uses score_final.DEV; align device explicitly
            ref = _qknn_dev(X, q, dev)
            sub_seeds = (0, 1) if n > 10000 else (0,)
            sides = [UnifiedSide(X, np.random.default_rng(s).choice(n, min(10000, n), replace=False), s, dev) for s in sub_seeds]
            if real:
                classes = np.unique(lab)
                ch = torch.as_tensor(np.stack([Xn[lab == c].mean(0) for c in classes]), dtype=torch.float32)
                iu2 = torch.triu_indices(len(classes), len(classes), 1)
                dch = torch.cdist(ch, ch)[iu2[0], iu2[1]]
            rows_txt = []
            for m, seed, mt, f in todo:
                Yn = np.load(f).astype(np.float32)
                if Yn.shape[0] != n or Yn.ndim != 2 or not np.isfinite(Yn).all():
                    print("bad embedding", d, m, seed, Yn.shape, flush=True)
                    continue
                Y = torch.as_tensor(Yn, device=dev)
                r: dict[str, object] = dict(data=d, method=m, seed=seed, mtime=mt)
                r["lcmc_raw"] = float((ref[:, :, None] == _qknn_dev(Y, q, dev)[:, None, :]).any(2).float().mean()) - 10.0 / (n - 1)
                sc = [s_.score(Y) for s_ in sides]
                for k_ in sc[0]:
                    r[k_] = float(np.mean([s_[k_] for s_ in sc]))
                if real:
                    cl = torch.as_tensor(np.stack([Yn[lab == c].mean(0) for c in classes]), dtype=torch.float32)
                    r["centroid_spearman"] = spearman(dch, torch.cdist(cl, cl)[iu2[0], iu2[1]])
                    if not a.skip_ari:
                        from sklearn.cluster import KMeans
                        from sklearn.metrics import adjusted_rand_score
                        i0 = sides[0].idx.cpu().numpy()
                        r["ari"] = float(adjusted_rand_score(lab[i0], KMeans(len(classes), n_init=10, random_state=0).fit_predict(Yn[i0])))
                line = ",".join(
                    "" if r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c)))
                    else (f"{r[c]:.5f}" if isinstance(r.get(c), float) else str(r[c]))
                    for c in COLS
                )
                rows_txt.append(line)
            del sides
        if rows_txt:
            with open(per_seed_path, "a") as fh:
                fh.write("\n".join(rows_txt) + "\n")
        print(f"scored {d:16s} {len(rows_txt):4d} maps", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate_means(per_seed_path, mean_path)
    print(f"wrote {mean_path}", flush=True)


def _qknn_dev(Z: torch.Tensor, q: torch.Tensor, dev: torch.device, k: int = 10) -> torch.Tensor:
    out = []
    for s in range(0, len(q), 512):
        qb = q[s:s + 512]
        d = torch.cdist(Z[qb], Z)
        d[torch.arange(len(qb), device=dev), qb] = float("inf")
        out.append(d.topk(k, largest=False).indices)
    return torch.cat(out)


if __name__ == "__main__":
    main()
