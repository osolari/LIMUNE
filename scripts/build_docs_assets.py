"""Generate static assets and real benchmark JSON payloads for the LIMUNE MkDocs site.

    MPLCONFIGDIR=/tmp/limune_mpl python scripts/build_docs_assets.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import paper_figures as pf  # noqa: E402

SITE_ASSETS = os.path.join(ROOT, "docs", "site", "assets")
FIG_OUT = os.path.join(SITE_ASSETS, "figures")


def export_bench_json() -> None:
    os.makedirs(SITE_ASSETS, exist_ok=True)
    payload: dict[str, object] = {}

    for key, sub in (("dev71", "phase3_dev"), ("heldout32", "phase4_heldout")):
        d = os.path.join(ROOT, "results", sub)
        sc = pd.read_csv(os.path.join(d, "scores_mean.csv"))
        rk = pd.read_csv(os.path.join(d, "mean_ranks.csv")).set_index("method")
        bt = pd.read_csv(os.path.join(d, "bootstrap_ranks.csv"))
        bt_all = bt[bt.score == "all"].set_index("method")
        bt_rnx = bt[bt.score == "rnx"].set_index("method")
        sc["glob_mean"] = sc[["spearman", "demap", "centroid_spearman"]].mean(axis=1, skipna=True)
        rk_ql = sc.pivot(index="data", columns="method", values="q_local").rank(axis=1, ascending=False).mean(axis=0)
        means = sc.groupby("method")[
            ["lcmc_raw", "trust", "cont", "knn10", "spearman", "demap", "centroid_spearman", "rnx_auc", "q_local", "q_global", "glob_mean"]
        ].mean()
        rows = []
        for m in rk.index:
            if m not in means.index:
                continue
            r = means.loc[m]
            rows.append({
                "method": m,
                "label": pf.NAMES.get(m, m),
                "lcmc": round(float(r.lcmc_raw), 4),
                "trust": round(float(r.trust), 4),
                "cont": round(float(r.cont), 4),
                "knn10": round(float(r.knn10), 4),
                "spearman": round(float(r.spearman), 4),
                "demap": round(float(r.demap), 4),
                "centroid": round(float(r.centroid_spearman), 4),
                "rnx": round(float(r.rnx_auc), 4),
                "q_local": round(float(r.q_local), 4),
                "q_global": round(float(r.q_global), 4),
                "glob_mean": round(float(r.glob_mean), 4),
                "rank_all": round(float(rk.loc[m, "all"]), 3),
                "rank_rnx": round(float(rk.loc[m, "RNX"]), 3),
                "rank_qlocal": round(float(rk_ql.loc[m]), 3) if m in rk_ql.index else None,
                "ci_lo": round(float(bt_all.loc[m, "lo"]), 2) if m in bt_all.index else None,
                "ci_hi": round(float(bt_all.loc[m, "hi"]), 2) if m in bt_all.index else None,
                "rnx_lo": round(float(bt_rnx.loc[m, "lo"]), 2) if m in bt_rnx.index else None,
                "rnx_hi": round(float(bt_rnx.loc[m, "hi"]), 2) if m in bt_rnx.index else None,
            })
        payload[key] = rows

    # Pooled 103-dataset summary
    sc_103 = pd.concat([
        pd.read_csv(os.path.join(ROOT, "results", "phase3_dev", "scores_mean.csv")),
        pd.read_csv(os.path.join(ROOT, "results", "phase4_heldout", "scores_mean.csv")),
    ], ignore_index=True)
    sc_103 = sc_103[~sc_103.method.str.startswith("limune-")].copy()
    sc_103["glob_mean"] = sc_103[["spearman", "demap", "centroid_spearman"]].mean(axis=1, skipna=True)
    rk_rnx_103 = sc_103.pivot(index="data", columns="method", values="rnx_auc").rank(axis=1, ascending=False).mean(axis=0)
    rk_ql_103 = sc_103.pivot(index="data", columns="method", values="q_local").rank(axis=1, ascending=False).mean(axis=0)
    means_103 = sc_103.groupby("method")[
        ["lcmc_raw", "knn10", "spearman", "demap", "rnx_auc", "q_local", "q_global", "glob_mean"]
    ].mean()
    rows_103 = []
    for m in rk_rnx_103.sort_values().index:
        r = means_103.loc[m]
        rows_103.append({
            "method": m,
            "label": pf.NAMES.get(m, m),
            "lcmc": round(float(r.lcmc_raw), 4),
            "knn10": round(float(r.knn10), 4),
            "spearman": round(float(r.spearman), 4),
            "demap": round(float(r.demap), 4),
            "rnx": round(float(r.rnx_auc), 4),
            "q_local": round(float(r.q_local), 4),
            "q_global": round(float(r.q_global), 4),
            "glob_mean": round(float(r.glob_mean), 4),
            "rank_rnx": round(float(rk_rnx_103.loc[m]), 2),
            "rank_qlocal": round(float(rk_ql_103.loc[m]), 2),
        })
    payload["all103"] = rows_103

    # Lambda Pareto trajectory on dev71
    dev_sc = pd.read_csv(os.path.join(ROOT, "results", "phase3_dev", "scores_mean.csv"))
    abl_sc = pd.read_csv(os.path.join(ROOT, "results", "phase3_dev", "ablations_mean.csv"))
    both = pd.concat([dev_sc, abl_sc], ignore_index=True).drop_duplicates(["data", "method"], keep="last")
    both["glob_mean"] = both[["spearman", "demap", "centroid_spearman"]].mean(axis=1, skipna=True)
    lam_path = []
    for mk, lv in [
        ("limune-lam0", 0.0), ("limune-lam0.5", 0.5), ("limune-lam1", 1.0), ("limune-lam1.5", 1.5),
        ("limune", 2.0), ("limune-lam4", 4.0), ("limune-lam8", 8.0),
    ]:
        s = both[both.method == mk]
        if len(s):
            lam_path.append({
                "lam": lv,
                "lcmc": round(float(s.lcmc_raw.mean()), 4),
                "knn10": round(float(s.knn10.mean()), 4),
                "spearman": round(float(s.spearman.mean()), 4),
                "demap": round(float(s.demap.mean()), 4),
                "rnx": round(float(s.rnx_auc.mean()), 4),
                "q_local": round(float(s.q_local.mean()), 4),
                "q_global": round(float(s.q_global.mean()), 4),
                "glob_mean": round(float(s.glob_mean.mean()), 4),
            })
    payload["lambda_path"] = lam_path

    # Overfitting audit
    gap = pd.read_csv(os.path.join(ROOT, "results", "phase4_heldout", "overfitting_gap.csv"))
    payload["overfitting"] = [
        {
            "method": r.method,
            "label": pf.NAMES.get(r.method, r.method),
            "rank_dev": round(float(r.rank_dev), 3),
            "rank_heldout": round(float(r.rank_heldout), 3),
            "shift": round(float(r.heldout_minus_dev), 3),
        }
        for _, r in gap.iterrows()
    ]

    # Atlas FDR calibration curve
    fdr = pd.read_csv(os.path.join(ROOT, "results", "phase4_secondary", "atlas_fdr_curve.csv"))
    fdr_out = {}
    for mk in ("limune_pooled_bh", "limune_mondrian_by", "meridian07_support_lt_q"):
        sub = fdr[fdr.method == mk].groupby("q")["fdp"]
        fdr_out[mk] = [{"q": round(float(q), 3), "mean": round(float(v), 4)} for q, v in sub.mean().items()]
    payload["fdr_curve"] = fdr_out

    # Ablations heatmap summary
    base = dev_sc[dev_sc.method == "limune"].set_index("data")
    abl_rows = []
    arm_order = [
        ("stepee", "Discontinuous step exaggeration"),
        ("bipartite", "Bipartite landmarks (V x L)"),
        ("lam0", "No global term (lam=0)"),
        ("lam1", "Global weight lam=1"),
        ("lam4", "Global weight lam=4"),
        ("gauss", "Profile Gaussian (lam=0.5)"),
        ("lognormal", "Log-normal (lam=1)"),
        ("n4scale", "Uniform N/4 scales"),
        ("single30", "Single scale (K=30)"),
        ("auto", "Gauss-developability target (auto)"),
        ("holdout", "Held-out target (holdout)"),
        ("geodesic", "Always geodesic"),
        ("sea", "Symmetric EA (SEA)"),
        ("nu0.5", "Heavy tail (nu=0.5)"),
        ("noprecond", "No Jacobi preconditioner"),
    ]
    for arm, lab in arm_order:
        sub = abl_sc[abl_sc.method == f"limune-{arm}"].set_index("data")
        common = base.index.intersection(sub.index)
        if not len(common):
            continue
        entry = {"arm": arm, "label": lab}
        for col, short in [("lcmc_raw", "lcmc"), ("knn10", "knn10"), ("spearman", "spearman"), ("demap", "demap"), ("centroid_spearman", "centroid"), ("rnx_auc", "rnx")]:
            diff = (sub.loc[common, col] - base.loc[common, col]).dropna()
            mn = float(diff.mean()) if len(diff) else 0.0
            se = float(diff.std(ddof=1) / max(np.sqrt(len(diff)), 1.0)) if len(diff) > 1 else 0.0
            entry[short] = round(mn, 4)
            entry[short + "_sig"] = bool(abs(mn) > 2.0 * se)
        abl_rows.append(entry)
    payload["ablations"] = abl_rows

    out_p = os.path.join(SITE_ASSETS, "bench_data.json")
    with open(out_p, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {out_p}")


def render_png_figures() -> None:
    os.makedirs(FIG_OUT, exist_ok=True)
    pf.style()
    names = [
        "overview", "geometric_intuition", "bench_cd", "multiscale_dominance", "heldout_audit",
        "gallery", "ablations", "secondary_audits", "novelty_calibration",
        "unroll_megascale", "scaling", "megascale_scorecard",
    ]
    for name in names:
        src, fn = pf.FIGS[name]
        arg = os.path.join(ROOT, "results") if src == "root" else os.path.join(ROOT, "results", "paper")
        try:
            fig = fn(arg)
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        out_png = os.path.join(FIG_OUT, f"fig_{name}.png")
        fig.savefig(out_png, dpi=220, facecolor="white")
        plt.close(fig)
        print(f"wrote {out_png}")

    # Copy wordmark and compiled PDF into docs/site/assets/
    wordmark_src = os.path.join(ROOT, "docs", "assets", "limune-wordmark.png")
    if os.path.exists(wordmark_src):
        shutil.copy2(wordmark_src, os.path.join(SITE_ASSETS, "limune-wordmark.png"))
    pdf_src = os.path.join(ROOT, "docs", "manuscripts", "build", "limune-paper.pdf")
    if os.path.exists(pdf_src):
        shutil.copy2(pdf_src, os.path.join(SITE_ASSETS, "limune-paper.pdf"))
        print("copied limune-paper.pdf into docs/site/assets/")


if __name__ == "__main__":
    export_bench_json()
    render_png_figures()
