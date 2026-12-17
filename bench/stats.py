"""Mean ranks over the 71-dataset suite with uncertainty and multi-dataset tests.

Reproduces AnchorMap's ``bench/anchormap/ranks71.py`` exactly (same filtering, same per-dataset ranks,
local = mean of 4 local metric ranks, global = mean of 3, overall = mean of all 7), then adds:

  * bootstrap CIs over datasets for each method's mean ranks and for pairwise differences;
  * Friedman tests per metric and on the per-dataset overall rank, with the Nemenyi critical
    difference (Demsar 2006, JMLR);
  * Bayesian signed-rank tests with a region of practical equivalence (Benavoli, Corani, Demsar and
    Zaffalon 2017, JMLR) for chosen method pairs and metrics.

    python bench/stats.py                                   # published CSV, all 15 methods
    python bench/stats.py runs/final_scores.csv --pairs anchormap:meridian --rope 0.01
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
METS = {"LCMC": "lcmc_raw", "trust": "trust", "cont": "cont", "kNN10": "knn10", "Spear": "spearman",
        "DEMaP": "demap", "centr": "centroid_spearman"}
LOCAL = ["LCMC", "trust", "cont", "kNN10"]
GLOBAL = ["Spear", "DEMaP", "centr"]


def load(path: str, methods: list[str] | None, datasets_file: str) -> pd.DataFrame:
    d = pd.read_csv(path).drop_duplicates(["data", "method"], keep="last")
    ds = open(datasets_file).read().split()
    ms = methods or sorted(d.method.unique())
    dd = d[d.method.isin(ms) & d.data.isin(ds)]
    common = set.intersection(*[set(dd[dd.method == m].dropna(subset=["cont"]).data) for m in ms])
    return dd[dd.data.isin(common)].copy()


def rank_table(dd: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, method) ranks for each metric, 1 = best, ties averaged (as ranks71.py)."""
    R = pd.DataFrame({k: dd.groupby("data")[c].rank(ascending=False) for k, c in METS.items()})
    R["method"], R["data"] = dd.method.values, dd.data.values
    return R


def summarise(R: pd.DataFrame) -> pd.DataFrame:
    A = R.groupby("method")[list(METS)].mean()
    A["local"] = A[LOCAL].mean(1)
    A["global"] = A[GLOBAL].mean(1)
    A["all"] = A[list(METS)].mean(1)
    return A.sort_values("all")


def bootstrap(R: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Percentile CIs over datasets for mean local, global and overall rank, for the same estimand as
    ranks71.py: per-metric mean ranks over the resampled datasets (a metric missing on a dataset, such as
    centroid order on unlabelled sets, is skipped for that metric only), then the mean over metrics."""
    rng = np.random.default_rng(seed)
    datas = np.array(sorted(R.data.unique()))
    methods = sorted(R.method.unique())
    M = {k: R.pivot(index="data", columns="method", values=k).loc[datas, methods].values for k in METS}
    groups = {"local": LOCAL, "global": GLOBAL, "all": list(METS)}

    def agg(idx):
        per = {k: np.nanmean(M[k][idx], axis=0) for k in METS}
        return {g: np.mean([per[k] for k in ks], axis=0) for g, ks in groups.items()}

    point = agg(np.arange(len(datas)))
    draws = {g: [] for g in groups}
    for _ in range(n_boot):
        a = agg(rng.integers(0, len(datas), len(datas)))
        for g in groups:
            draws[g].append(a[g])
    out = []
    for g in groups:
        D = np.array(draws[g])
        for j, m in enumerate(methods):
            out.append(dict(method=m, score=g, mean=float(point[g][j]),
                            lo=float(np.percentile(D[:, j], 2.5)), hi=float(np.percentile(D[:, j], 97.5))))
    return pd.DataFrame(out)


def friedman_nemenyi(R: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Friedman test per metric and on per-dataset overall rank; Nemenyi CD for mean ranks."""
    rows = []
    for name, cols in [(k, [k]) for k in METS] + [("overall", list(METS))]:
        M = R.assign(v=R[cols].mean(1)).pivot(index="data", columns="method", values="v").dropna()
        k, n = M.shape[1], M.shape[0]
        chi2, p = stats.friedmanchisquare(*[M[c].values for c in M.columns])
        q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
        cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
        rows.append(dict(score=name, n_datasets=n, n_methods=k, chi2=chi2, p=p, nemenyi_cd=cd))
    return pd.DataFrame(rows)


def bayes_signed_rank(z: np.ndarray, rope: float, n_samples: int = 20000, seed: int = 0) -> tuple[float, float, float]:
    """P(left), P(rope), P(right) for paired differences z (Benavoli et al. 2017; prior strength 1 at 0)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.asarray(z, float)])
    S = z[:, None] + z[None, :]
    Il, Ie, Ir = (S < -2 * rope).astype(float), (np.abs(S) <= 2 * rope).astype(float), (S > 2 * rope).astype(float)
    alpha = np.ones(len(z))
    alpha[0] = 1.0
    W = rng.dirichlet(alpha, size=n_samples)
    th = np.stack([np.einsum("si,ij,sj->s", W, I, W) for I in (Il, Ie, Ir)], 1)
    win = th.argmax(1)
    return tuple(float(np.mean(win == j)) for j in range(3))


def pairwise(dd: pd.DataFrame, pairs: list[tuple[str, str]], rope: float) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        for k, c in METS.items():
            P = dd.pivot(index="data", columns="method", values=c)[[a, b]].dropna()
            z = (P[a] - P[b]).values
            pl, pe, pr = bayes_signed_rank(z, rope)
            w = stats.wilcoxon(z) if np.any(z != 0) else None
            rows.append(dict(a=a, b=b, metric=k, n=len(z), mean_diff=float(z.mean()), wins=int((z > 0).sum()),
                             losses=int((z < 0).sum()), p_wilcoxon=float(w.pvalue) if w else 1.0,
                             P_b_better=pl, P_rope=pe, P_a_better=pr))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="?", default=os.path.join(HERE, "anchormap", "results", "scores.csv"))
    ap.add_argument("--datasets", default=os.path.join(HERE, "anchormap", "datasets71.txt"))
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--pairs", nargs="*", default=["anchormap:meridian", "anchormap:ncvisplus", "anchormap:dreams"])
    ap.add_argument("--rope", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="folder for CSV outputs (default: print only)")
    a = ap.parse_args(argv)
    dd = load(a.scores, a.methods, a.datasets)
    R = rank_table(dd)
    A = summarise(R)
    print(f"{dd.data.nunique()} datasets, {dd.method.nunique()} methods; average rank (1 = best)")
    print(A.round(3).to_string())
    B = bootstrap(R, a.n_boot)
    print("\nBootstrap 95% CIs over datasets (mean rank)")
    print(B.pivot(index="method", columns="score", values=["mean", "lo", "hi"]).round(3).to_string())
    F = friedman_nemenyi(R)
    print("\nFriedman tests and Nemenyi critical differences")
    print(F.to_string(index=False))
    pairs = [tuple(p.split(":")) for p in a.pairs if all(x in set(dd.method) for x in p.split(":"))]
    if pairs:
        Pw = pairwise(dd, pairs, a.rope)
        print(f"\nPaired comparisons (Wilcoxon; Bayesian signed-rank, ROPE {a.rope})")
        print(Pw.round(4).to_string(index=False))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        A.to_csv(os.path.join(a.out, "mean_ranks.csv"))
        B.to_csv(os.path.join(a.out, "bootstrap_ranks.csv"), index=False)
        F.to_csv(os.path.join(a.out, "friedman_nemenyi.csv"), index=False)
        if pairs:
            Pw.to_csv(os.path.join(a.out, "pairwise.csv"), index=False)
    return A


if __name__ == "__main__":
    sys.exit(main() is None)
