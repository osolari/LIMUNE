"""Mean ranks over the 71-dataset dev suite and 32-dataset held-out suite, with uncertainty,
Friedman/Nemenyi tests, Bayesian signed-rank ROPE posteriors, primary criteria (P1)-(P4),
and the development-versus-held-out overfitting gap audit.

Reproduces AnchorMap's ``bench/anchormap/ranks71.py`` exactly on the 7 core scores (local = mean of
4 local metric ranks, global = mean of 3, all = mean of all 7), and adds ``RNX`` (``rnx_auc``) ranks
when present in the score table.

    python bench/stats.py                                   # published CSV, all 15 methods
    python bench/stats.py results/phase3_dev/scores_mean.csv --out results/phase3_dev
    python bench/stats.py results/phase4_heldout/scores_mean.csv --datasets bench/datasets_heldout.txt \
        --dev-ranks results/phase3_dev/mean_ranks.csv --primary limune meridian07 anchormap \
        --out results/phase4_heldout
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
METS = {
    "LCMC": "lcmc_raw", "trust": "trust", "cont": "cont", "kNN10": "knn10",
    "Spear": "spearman", "DEMaP": "demap", "centr": "centroid_spearman",
}
LOCAL = ["LCMC", "trust", "cont", "kNN10"]
GLOBAL = ["Spear", "DEMaP", "centr"]


def load(path: str, methods: list[str] | None, datasets_file: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    if "seed" in d.columns and d.duplicated(["data", "method"]).any():
        num_cols = [c for c in list(METS.values()) + ["rnx_auc", "ari", "q_local", "q_global"] if c in d.columns]
        d = d.groupby(["data", "method"], as_index=False)[num_cols].mean()
    else:
        d = d.drop_duplicates(["data", "method"], keep="last")
    ds = open(datasets_file).read().split()
    ms = methods or sorted(d.method.unique())
    dd = d[d.method.isin(ms) & d.data.isin(ds)]
    common = set.intersection(*[set(dd[dd.method == m].dropna(subset=["cont"]).data) for m in ms])
    return dd[dd.data.isin(common)].copy()


def rank_table(dd: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, method) ranks for each metric, 1 = best, ties averaged (as ranks71.py)."""
    cols = dict(METS)
    if "rnx_auc" in dd.columns and dd["rnx_auc"].notna().any():
        cols["RNX"] = "rnx_auc"
    R = pd.DataFrame({k: dd.groupby("data")[c].rank(ascending=False) for k, c in cols.items()})
    R["method"], R["data"] = dd.method.values, dd.data.values
    return R


def summarise(R: pd.DataFrame) -> pd.DataFrame:
    base_cols = list(METS)
    extra = ["RNX"] if "RNX" in R.columns else []
    A = R.groupby("method")[base_cols + extra].mean()
    A["local"] = A[LOCAL].mean(axis=1)
    A["global"] = A[GLOBAL].mean(axis=1)
    A["all"] = A[base_cols].mean(axis=1)
    return A.sort_values("all")


def bootstrap(R: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Percentile CIs over datasets for mean local, global, overall (and RNX) rank."""
    rng = np.random.default_rng(seed)
    datas = np.array(sorted(R.data.unique()))
    methods = sorted(R.method.unique())
    metric_keys = list(METS) + (["RNX"] if "RNX" in R.columns else [])
    M = {k: R.pivot(index="data", columns="method", values=k).loc[datas, methods].values for k in metric_keys}
    groups: dict[str, list[str]] = {"local": LOCAL, "global": GLOBAL, "all": list(METS)}
    if "RNX" in R.columns:
        groups["rnx"] = ["RNX"]

    def agg(idx):
        per = {k: np.nanmean(M[k][idx], axis=0) for k in metric_keys}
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
            out.append(dict(
                method=m, score=g, mean=float(point[g][j]),
                lo=float(np.percentile(D[:, j], 2.5)),
                hi=float(np.percentile(D[:, j], 97.5)),
            ))
    return pd.DataFrame(out)


def friedman_nemenyi(R: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Friedman test per metric and on per-dataset overall rank; Nemenyi CD for mean ranks."""
    rows = []
    items = [(k, [k]) for k in METS] + [("overall", list(METS))]
    if "RNX" in R.columns:
        items.append(("rnx", ["RNX"]))
    for name, cols in items:
        M = R.assign(v=R[cols].mean(axis=1)).pivot(index="data", columns="method", values="v").dropna()
        k, n = M.shape[1], M.shape[0]
        if k < 3 or n < 2:
            continue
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
    cols = dict(METS)
    if "rnx_auc" in dd.columns and dd["rnx_auc"].notna().any():
        cols["RNX"] = "rnx_auc"
    for a, b in pairs:
        for k, c in cols.items():
            P = dd.pivot(index="data", columns="method", values=c)[[a, b]].dropna()
            if len(P) == 0:
                continue
            z = (P[a] - P[b]).values
            pl, pe, pr = bayes_signed_rank(z, rope)
            w = stats.wilcoxon(z) if np.any(z != 0) else None
            rows.append(dict(
                a=a, b=b, metric=k, n=len(z), mean_diff=float(z.mean()),
                wins=int((z > 0).sum()), losses=int((z < 0).sum()),
                p_wilcoxon=float(w.pvalue) if w else 1.0,
                P_b_better=pl, P_rope=pe, P_a_better=pr,
            ))
    return pd.DataFrame(rows)


def evaluate_primary_criteria(
    dd: pd.DataFrame, R: pd.DataFrame, ours: str, meridian_m: str, anchor_m: str, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Evaluate pre-registered held-out primary criteria (P1)-(P4) of Section 8.4."""
    rng = np.random.default_rng(seed)
    rows = []

    def _boot_diff_ci(z: np.ndarray) -> tuple[float, float, float]:
        draws = np.array([z[rng.integers(0, len(z), len(z))].mean() for _ in range(n_boot)])
        return float(z.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    # (P1) R_NX AUC Bayesian signed-rank with ROPE = +-0.005
    if "rnx_auc" in dd.columns:
        for comp in (meridian_m, anchor_m):
            if comp not in set(dd.method):
                continue
            P = dd.pivot(index="data", columns="method", values="rnx_auc")[[ours, comp]].dropna()
            z = (P[ours] - P[comp]).values
            p_comp, p_rope, p_ours = bayes_signed_rank(z, rope=0.005, seed=seed)
            mn, lo, hi = _boot_diff_ci(z)
            rows.append(dict(
                criterion="P1_rnx_auc", comparator=comp, n_datasets=len(z),
                mean_diff=mn, ci_lo=lo, ci_hi=hi,
                P_ours_better=p_ours, P_rope=p_rope, P_comp_better=p_comp,
                margin=0.005, pass_criterion=bool(p_ours > max(p_rope, p_comp)),
            ))

    # (P2) Local non-inferiority: LCMC@10 difference vs MERIDIAN >= -0.005
    if meridian_m in set(dd.method):
        P = dd.pivot(index="data", columns="method", values="lcmc_raw")[[ours, meridian_m]].dropna()
        z = (P[ours] - P[meridian_m]).values
        mn, lo, hi = _boot_diff_ci(z)
        rows.append(dict(
            criterion="P2_lcmc_noninf", comparator=meridian_m, n_datasets=len(z),
            mean_diff=mn, ci_lo=lo, ci_hi=hi,
            P_ours_better=float("nan"), P_rope=float("nan"), P_comp_better=float("nan"),
            margin=-0.005, pass_criterion=bool(lo >= -0.005),
        ))

    # (P3) Global non-inferiority: mean of {spearman, demap, centroid_spearman} vs AnchorMap >= -0.01
    if anchor_m in set(dd.method):
        g_cols = ["spearman", "demap", "centroid_spearman"]
        dd_g = dd.assign(glob_mean=dd[g_cols].mean(axis=1, skipna=True))
        P = dd_g.pivot(index="data", columns="method", values="glob_mean")[[ours, anchor_m]].dropna()
        z = (P[ours] - P[anchor_m]).values
        mn, lo, hi = _boot_diff_ci(z)
        rows.append(dict(
            criterion="P3_global_noninf", comparator=anchor_m, n_datasets=len(z),
            mean_diff=mn, ci_lo=lo, ci_hi=hi,
            P_ours_better=float("nan"), P_rope=float("nan"), P_comp_better=float("nan"),
            margin=-0.01, pass_criterion=bool(lo >= -0.01),
        ))

    # (P4) Overall mean rank paired difference (negative = ours has lower/better rank)
    datas = np.array(sorted(R.data.unique()))
    methods = sorted(R.method.unique())
    M = {k: R.pivot(index="data", columns="method", values=k).loc[datas, methods].values for k in METS}
    m_idx = {m: i for i, m in enumerate(methods)}
    if ours in m_idx:
        for comp in (meridian_m, anchor_m):
            if comp not in m_idx:
                continue
            io, ic = m_idx[ours], m_idx[comp]
            pt = float(np.mean([np.nanmean(M[k][:, io]) - np.nanmean(M[k][:, ic]) for k in METS]))
            draws = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(datas), len(datas))
                draws.append(np.mean([np.nanmean(M[k][idx, io]) - np.nanmean(M[k][idx, ic]) for k in METS]))
            rows.append(dict(
                criterion="P4_rank_diff", comparator=comp, n_datasets=len(datas),
                mean_diff=pt, ci_lo=float(np.percentile(draws, 2.5)), ci_hi=float(np.percentile(draws, 97.5)),
                P_ours_better=float("nan"), P_rope=float("nan"), P_comp_better=float("nan"),
                margin=0.0, pass_criterion=bool(pt < 0.0),
            ))
    return pd.DataFrame(rows)


def overfitting_audit(dev_ranks_csv: str, heldout_summary: pd.DataFrame) -> pd.DataFrame:
    """Development mean rank, held-out mean rank, and rank generalisation gap per method."""
    dev = pd.read_csv(dev_ranks_csv).set_index("method")
    common = [m for m in heldout_summary.index if m in dev.index]
    rows = []
    for m in common:
        r_dev = float(dev.loc[m, "all"])
        r_ho = float(heldout_summary.loc[m, "all"])
        rows.append(dict(
            method=m,
            rank_dev=r_dev,
            rank_heldout=r_ho,
            heldout_minus_dev=r_ho - r_dev,
            dev_minus_heldout=r_dev - r_ho,
            local_dev=float(dev.loc[m, "local"]),
            local_heldout=float(heldout_summary.loc[m, "local"]),
            global_dev=float(dev.loc[m, "global"]),
            global_heldout=float(heldout_summary.loc[m, "global"]),
        ))
    return pd.DataFrame(rows).sort_values("rank_heldout")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="?", default=os.path.join(HERE, "anchormap", "results", "scores.csv"))
    ap.add_argument("--datasets", default=os.path.join(HERE, "anchormap", "datasets71.txt"))
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--pairs", nargs="*", default=[
        "limune:meridian07", "limune:anchormap", "limune:ncvisplus", "limune:dreams",
        "anchormap:meridian", "anchormap:meridian07", "anchormap:ncvisplus", "anchormap:dreams",
    ])
    ap.add_argument("--rope", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--primary", nargs=3, metavar=("OURS", "MERIDIAN", "ANCHORMAP"), default=None)
    ap.add_argument("--dev-ranks", default=None, help="path to dev mean_ranks.csv for overfitting gap audit")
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
    Pw = pairwise(dd, pairs, a.rope) if pairs else pd.DataFrame()
    if not Pw.empty:
        print(f"\nPaired comparisons (Wilcoxon; Bayesian signed-rank, ROPE {a.rope})")
        print(Pw.round(4).to_string(index=False))

    Prim = pd.DataFrame()
    if a.primary and a.primary[0] in set(dd.method):
        Prim = evaluate_primary_criteria(dd, R, a.primary[0], a.primary[1], a.primary[2], n_boot=a.n_boot)
        print("\nPrimary criteria evaluation")
        print(Prim.round(4).to_string(index=False))

    Gap = pd.DataFrame()
    if a.dev_ranks and os.path.exists(a.dev_ranks):
        Gap = overfitting_audit(a.dev_ranks, A)
        print("\nDevelopment vs held-out overfitting audit")
        print(Gap.round(3).to_string(index=False))

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        A.to_csv(os.path.join(a.out, "mean_ranks.csv"))
        B.to_csv(os.path.join(a.out, "bootstrap_ranks.csv"), index=False)
        F.to_csv(os.path.join(a.out, "friedman_nemenyi.csv"), index=False)
        if not Pw.empty:
            Pw.to_csv(os.path.join(a.out, "pairwise.csv"), index=False)
        if not Prim.empty:
            Prim.to_csv(os.path.join(a.out, "primary_criteria.csv"), index=False)
        if not Gap.empty:
            Gap.to_csv(os.path.join(a.out, "overfitting_gap.csv"), index=False)
    return A


if __name__ == "__main__":
    sys.exit(main() is None)
