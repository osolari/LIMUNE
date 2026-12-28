"""Generate all Section 11 and Appendix LaTeX tables directly from archived CSVs in ``results/``.

    python scripts/paper_tables.py --results results --out docs/manuscripts/limune-paper/tables

Never hand-edit generated ``.tex`` tables; re-run this script after updating ``results/``.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DISPLAY = {
    "limune": "LIMUNE",
    "limune-auto": "LIMUNE (auto target)",
    "meridian07": "MERIDIAN 0.7",
    "meridian": "MERIDIAN 0.4",
    "anchormap": "AnchorMap",
    "ncvisplus": "NCVis+",
    "dreams": "DREAMS",
    "tsne": "t-SNE (openTSNE)",
    "torchdr_umap": "UMAP (TorchDR)",
    "trimap": "TriMap",
    "cuml_umap": "UMAP (cuML)",
    "cuml_tsne": "t-SNE (cuML)",
    "umap": "UMAP",
    "localmap": "LocalMAP",
    "umato": "UMATO",
    "pacmap": "PaCMAP",
    "pca": "PCA",
    "phate": "PHATE",
}

ARM_LABELS = {
    "default": "Default ($\\lambda=2$, copula, regular pairs, $C^1$ homotopy)",
    "stepee": "Discontinuous step exaggeration ($\\rho=4\\to1$ step)",
    "bipartite": "Bipartite landmarks ($V \\times \\mathcal{L}$, hub degree $N$)",
    "lam0": "No global term ($\\lambda=0$)",
    "lam0.5": "Global weight $\\lambda=0.5$",
    "lam1": "Global weight $\\lambda=1$",
    "lam1.5": "Global weight $\\lambda=1.5$",
    "lam4": "Global weight $\\lambda=4$",
    "lam8": "Global weight $\\lambda=8$",
    "gauss": "Profile Gaussian ($\\frac{1}{2}\\log(1-r_+^2)$, $\\lambda=0.5$)",
    "lognormal": "Log-normal distance model ($\\lambda=1$)",
    "n4scale": "Uniform dyadic scales up to $N/4$",
    "single30": "Single scale (perplexity 30)",
    "geodesic": "Graph-geodesic target (always)",
    "diffusion": "Commute-time diffusion target (always)",
    "auto": "Gauss-developability target selection (auto)",
    "holdout": "Held-out predictive target selection (holdout)",
    "sea": "Symmetric entropic affinities (SEA)",
    "ee1": "No early exaggeration ($\\rho=1$)",
    "pcainit": "PCA initialisation (vs LMDS)",
    "nu0.5": "Heavier Student-$t$ tail ($\\nu=0.5$)",
    "noprecond": "No Jacobi preconditioner",
}


def _fmt_best(vals: pd.Series, higher_better: bool = True, digits: int = 3) -> dict[str, str]:
    clean = vals.dropna()
    if clean.empty:
        return {k: "--" for k in vals.index}
    rounded = clean.round(digits)
    target = rounded.max() if higher_better else rounded.min()
    out = {}
    for k, v in vals.items():
        if pd.isna(v):
            out[k] = "--"
        else:
            s = f"{v:.{digits}f}"
            out[k] = f"\\SAIMBest{{{s}}}" if round(float(v), digits) == target else s
    return out


def write_suite_table(scores_csv: str, ranks_csv: str, boot_csv: str, out_tex: str, caption: str, label: str) -> None:
    sc = pd.read_csv(scores_csv)
    rk = pd.read_csv(ranks_csv).set_index("method")
    bt = pd.read_csv(boot_csv)
    bt_all = bt[bt.score == "all"].set_index("method")

    cols = ["lcmc_raw", "knn10", "spearman", "demap", "centroid_spearman", "rnx_auc"]
    means = sc.groupby("method")[cols].mean()
    order = [m for m in rk.index if m in means.index]
    means = means.loc[order]

    fmts = {c: _fmt_best(means[c], True, 3) for c in cols}
    f_rk = _fmt_best(rk.loc[order, "all"], False, 2)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lcccccccc@{}}",
        "\\toprule",
        "\\SAIMTableHead{Method} & \\SAIMTableHead{LCMC} & \\SAIMTableHead{10-NN} & \\SAIMTableHead{Spear.} "
        "& \\SAIMTableHead{DEMaP} & \\SAIMTableHead{Centr.} & \\SAIMTableHead{$\\RNX$ AUC} "
        "& \\SAIMTableHead{Mean rank} & \\SAIMTableHead{95\\% CI} \\\\",
        "\\midrule",
    ]
    for m in order:
        ci_s = "--"
        if m in bt_all.index:
            ci_s = f"{bt_all.loc[m, 'lo']:.2f} to {bt_all.loc[m, 'hi']:.2f}"
        name = DISPLAY.get(m, m.replace("_", "\\_"))
        row = " & ".join([
            name,
            fmts["lcmc_raw"][m],
            fmts["knn10"][m],
            fmts["spearman"][m],
            fmts["demap"][m],
            fmts["centroid_spearman"][m],
            fmts["rnx_auc"][m],
            f_rk[m],
            ci_s,
        ])
        lines.append(row + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(out_tex, "w") as f:
        f.write("\n".join(lines))


def write_primary_table(prim_csv: str, gap_csv: str, out_tex: str) -> None:
    pr = pd.read_csv(prim_csv)
    gap = pd.read_csv(gap_csv).set_index("method") if os.path.exists(gap_csv) else pd.DataFrame()

    def _cell(crit: str, comp: str) -> str:
        sub = pr[(pr.criterion == crit) & (pr.comparator == comp)]
        if sub.empty:
            return "--"
        r = sub.iloc[0]
        if crit == "P1_rnx_auc":
            return f"${r.mean_diff:+.3f}$, $P={r.P_ours_better:.2f}$ (ROPE ${r.P_rope:.2f}$)"
        if crit in ("P2_lcmc_noninf", "P3_global_noninf"):
            return f"${r.mean_diff:+.3f}$ (${r.ci_lo:+.3f}$ to ${r.ci_hi:+.3f}$)"
        if crit == "P4_rank_diff":
            return f"${r.mean_diff:+.2f}$ (${r.ci_lo:+.2f}$ to ${r.ci_hi:+.2f}$)"
        return "--"

    def _gap(m: str) -> str:
        if gap.empty or m not in gap.index:
            return "--"
        r = gap.loc[m]
        return f"${r.heldout_minus_dev:+.2f}$ ({r.rank_dev:.2f} $\\to$ {r.rank_heldout:.2f})"

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Pre-registered primary criteria and overfitting audit on the 32-dataset held-out suite "
        "(five seeds per method and dataset). Negative rank differences favour LIMUNE.}",
        "\\label{tab:bench-primary}",
        "\\small",
        "\\begin{tabularx}{\\textwidth}{@{}L{4.9cm}YY@{}}",
        "\\toprule",
        "\\SAIMTableHead{Criterion} & \\SAIMTableHead{Against MERIDIAN 0.7} & \\SAIMTableHead{Against AnchorMap} \\\\",
        "\\midrule",
        f"(P1) $\\RNX$ AUC diff., $P(\\text{{LIMUNE}})$, $P(\\text{{ROPE}})$ & {_cell('P1_rnx_auc', 'meridian07')} & {_cell('P1_rnx_auc', 'anchormap')} \\\\",
        f"(P2) LCMC diff., 95\\% CI (margin $-0.005$) & {_cell('P2_lcmc_noninf', 'meridian07')} & n/a \\\\",
        f"(P3) Mean global diff., 95\\% CI (margin $-0.010$) & n/a & {_cell('P3_global_noninf', 'anchormap')} \\\\",
        f"(P4) Overall rank diff., 95\\% CI & {_cell('P4_rank_diff', 'meridian07')} & {_cell('P4_rank_diff', 'anchormap')} \\\\",
        f"Comparator rank shift (held-out $-$ dev) & {_gap('meridian07')} & {_gap('anchormap')} \\\\",
        f"LIMUNE rank shift (held-out $-$ dev) & \\multicolumn{{2}}{{c}}{{{_gap('limune')}}} \\\\",
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    with open(out_tex, "w") as f:
        f.write("\n".join(lines))


def write_ablations_table(scores_csv: str, out_tex: str) -> None:
    df = pd.read_csv(scores_csv)
    lim = df[df.method.eq("limune") | df.method.str.startswith("limune-")].copy()
    if lim.empty:
        return
    lim["arm"] = lim["method"].apply(lambda s: "default" if s == "limune" else s[len("limune-"):])
    base = lim[lim.arm == "default"].set_index("data")
    metrics = [("lcmc_raw", "LCMC"), ("knn10", "10-NN"), ("spearman", "Spear."), ("demap", "DEMaP"), ("rnx_auc", "$\\RNX$ AUC")]

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Leave-one-out ablations across the 71-dataset development suite (top row: default mean; "
        "subsequent rows: paired mean difference from default across shared datasets).}",
        "\\label{tab:ablations}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "\\SAIMTableHead{Configuration} & " + " & ".join(f"\\SAIMTableHead{{{lab}}}" for _, lab in metrics) + " \\\\",
        "\\midrule",
    ]
    b_vals = [f"{base[c].mean():.3f}" for c, _ in metrics]
    lines.append(f"{ARM_LABELS['default']} & " + " & ".join(b_vals) + " \\\\")
    lines.append("\\midrule")

    for arm, label in ARM_LABELS.items():
        if arm == "default":
            continue
        sub = lim[lim.arm == arm].set_index("data")
        common = base.index.intersection(sub.index)
        if len(common) == 0:
            continue
        cells = []
        for col, _ in metrics:
            diff = (sub.loc[common, col] - base.loc[common, col]).dropna()
            if diff.empty:
                cells.append("--")
            else:
                mn = float(diff.mean())
                se = float(diff.std(ddof=1) / max(np.sqrt(len(diff)), 1.0))
                s = f"${mn:+.3f}$"
                if abs(mn) > 2.0 * se and abs(mn) >= 0.003:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    with open(out_tex, "w") as f:
        f.write("\n".join(lines))


def write_secondary_tables(sec_dir: str, out_dir: str) -> None:
    # 1. Unrolling 50-case battery summary (prefer v02_auto developability detector when available)
    auto_unroll_p = os.path.join(os.path.dirname(sec_dir), "v02_auto", "unroll50.csv")
    unroll_p = auto_unroll_p if os.path.exists(auto_unroll_p) else os.path.join(sec_dir, "unroll50.csv")
    if os.path.exists(unroll_p):
        u = pd.read_csv(unroll_p)
        sheets = u[u.kind == "sheet"].groupby(["case", "method"], as_index=False).agg(
            t_sp=("t_sp", "mean"), sheet_r2=("sheet_r2", "mean"), pass_rate=("pass_case", "mean")
        )
        ctls = u[u.kind == "control"].groupby(["case", "method"], as_index=False).agg(
            global_sp=("global_sp", "mean"), pass_rate=("pass_case", "mean")
        )
        methods = [m for m in ("limune_auto", "limune_geodesic", "meridian07", "anchormap", "limune_ambient") if m in set(u.method)]
        m_names = {
            "limune_auto": "LIMUNE (auto)",
            "limune_geodesic": "LIMUNE (geodesic)",
            "limune_ambient": "LIMUNE (ambient)",
            "meridian07": "MERIDIAN 0.7",
            "anchormap": "AnchorMap",
        }
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Summary of the 50-case developable unrolling battery (26 coiled-sheet stress cases and "
            "24 non-sheet controls). Sheet pass criterion follows MERIDIAN's per-case $t$-Spearman threshold; "
            "control pass means geodesic unrolling is not triggered.}",
            "\\label{tab:unroll50}",
            "\\footnotesize",
            "\\begin{tabular}{@{}lcccc@{}}",
            "\\toprule",
            "\\SAIMTableHead{Method} & \\SAIMTableHead{Sheets (/26)} & \\SAIMTableHead{Mean $t$-Spear.} "
            "& \\SAIMTableHead{Controls (/24)} & \\SAIMTableHead{Ctrl. Spear.} \\\\",
            "\\midrule",
        ]
        for m in methods:
            sh = sheets[sheets.method == m]
            ct = ctls[ctls.method == m]
            sh_pass = f"{int((sh.pass_rate >= 0.5).sum())} / {len(sh)}" if not sh.empty else "--"
            sh_sp = f"{sh.t_sp.mean():.3f}" if not sh.empty else "--"
            ct_pass = f"{int((ct.pass_rate >= 0.5).sum())} / {len(ct)}" if not ct.empty else "n/a"
            ct_sp = f"{ct.global_sp.mean():.3f}" if not ct.empty else "n/a"
            lines.append(f"{m_names.get(m, m)} & {sh_pass} & {sh_sp} & {ct_pass} & {ct_sp} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        with open(os.path.join(out_dir, "tab_unroll50.tex"), "w") as f:
            f.write("\n".join(lines))

    # 2. Multi-atlas novelty & realised FDR at q = 0.10
    nov_p = os.path.join(sec_dir, "atlas_novelty.csv")
    fdr_p = os.path.join(sec_dir, "atlas_fdr_curve.csv")
    if os.path.exists(nov_p) and os.path.exists(fdr_p):
        nov = pd.read_csv(nov_p)
        fdr = pd.read_csv(fdr_p)
        f10 = fdr[np.isclose(fdr.q, 0.10)]
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Multi-split class-holdout novelty detection across heterogeneous atlases. AUROC compares "
            "LIMUNE split-conformal $p$-values, MERIDIAN 0.7's two-reading score, and plain 15-NN distance; "
            "FDP@0.10 reports realised false discovery proportion at nominal level $q=0.10$.}",
            "\\label{tab:novelty-atlas}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.5pt}",
            "\\begin{tabular}{@{}lcccccc@{}}",
            "\\toprule",
            "\\SAIMTableHead{Atlas} & \\SAIMTableHead{AUROC (Pool)} & \\SAIMTableHead{AUROC (MER)} "
            "& \\SAIMTableHead{AUROC (15-NN)} & \\SAIMTableHead{FDP (Pool BH)} "
            "& \\SAIMTableHead{FDP (Mond BY)} & \\SAIMTableHead{FDP (MER)} \\\\",
            "\\midrule",
        ]
        for d, g in nov.groupby("data", sort=False):
            fg = f10[f10.data == d]
            fdp_pool = fg[fg.method == "limune_pooled_bh"]["fdp"].mean()
            fdp_by = fg[fg.method == "limune_mondrian_by"]["fdp"].mean()
            fdp_mer = fg[fg.method == "meridian07_support_lt_q"]["fdp"].mean()
            mer_auc = f"{g['auroc_meridian07'].mean():.3f}" if "auroc_meridian07" in g else "--"
            mer_fdp_s = f"{fdp_mer:.3f}" if pd.notna(fdp_mer) else "--"
            d_esc = str(d).replace("_", "\\_")
            lines.append(
                f"{d_esc} & {g['auroc_limune_pooled'].mean():.3f} & {mer_auc} & {g['auroc_knn15'].mean():.3f} "
                f"& {fdp_pool:.3f} & {fdp_by:.3f} & {mer_fdp_s} \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        with open(os.path.join(out_dir, "tab_novelty_atlas.tex"), "w") as f:
            f.write("\n".join(lines))

    # 3. Single-A10 GPU scaling table (prefer v02_atlas with both full-N & 200k-atlas Triton rows)
    atlas_sc_p = os.path.join(os.path.dirname(sec_dir), "v02_atlas", "scaling_a10.csv")
    triton_sc_p = os.path.join(os.path.dirname(sec_dir), "v02_triton", "scaling_a10.csv")
    sc_p = atlas_sc_p if os.path.exists(atlas_sc_p) else (triton_sc_p if os.path.exists(triton_sc_p) else os.path.join(sec_dir, "scaling_a10.csv"))
    if os.path.exists(sc_p):
        sc = pd.read_csv(sc_p)
        sc = sc[sc.status == "ok"]
        if not sc.empty:
            has_atlas = "limune_atlas" in set(sc.method)
            m_order = {"limune": 0, "limune_atlas": 1, "meridian07": 2, "anchormap": 3}
            sc = sc.assign(_mo=sc["method"].map(lambda m: m_order.get(m, 9)))
            lines = [
                "\\begin{table}[t]",
                "\\centering",
                "\\caption{Single-GPU (1$\\times$ NVIDIA A10G, 24\\,GB) scaling from $10^5$ to $10^7$ points "
                "and Forest Covertype ($581{,}012 \\times 10$). LIMUNE (full-$N$) jointly optimises all $N$ "
                "points with fused Triton kernels; LIMUNE (200k sub.) fits a density-tempered 200k-point "
                "subsample and streams the remaining rows through the conditional MAP \\cref{eq:transform}, "
                "matching MERIDIAN 0.7's 200k-subsample streaming regime above $N=250{,}000$. "
                "Exact 15-NN recall searches all $N$ rows in float64 on 3{,}000 fixed probes.}",
                "\\label{tab:scaling}",
                "\\scriptsize",
                "\\setlength{\\tabcolsep}{4.5pt}",
                "\\renewcommand{\\arraystretch}{0.92}",
                "\\begin{tabular}{@{}lrccccc@{}}",
                "\\toprule",
                "\\SAIMTableHead{Dataset} & \\SAIMTableHead{$N$} & \\SAIMTableHead{Method} "
                "& \\SAIMTableHead{Fit (s)} & \\SAIMTableHead{VRAM (GB)} "
                "& \\SAIMTableHead{Exact 15-NN} & \\SAIMTableHead{Global Spear.} \\\\",
                "\\midrule",
            ]
            for _, r in sc.sort_values(["dataset", "n", "_mo"]).iterrows():
                if r.method == "limune_atlas":
                    if int(r.n) <= 200_000:
                        continue  # identical to full-N when N <= atlas_size
                    m_disp = "LIMUNE (200k sub.)"
                elif r.method == "limune" and has_atlas:
                    m_disp = "LIMUNE (full-$N$)"
                else:
                    m_disp = DISPLAY.get(r.method, r.method)
                ds_esc = str(r.dataset).replace("_", "\\_")
                lines.append(
                    f"{ds_esc} & {int(r.n):,} & {m_disp} & {r.fit_s:.2f} & {r.peak_alloc_gb:.2f} "
                    f"& {r.knn15_recall:.3f} & {r.global_spearman:.3f} \\\\"
                )
            lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
            with open(os.path.join(out_dir, "tab_scaling.tex"), "w") as f:
                f.write("\n".join(lines))

    # 4. Appendix like-for-like MERIDIAN Table 1 core datasets
    c13_p = os.path.join(sec_dir, "core13_meridian_protocol.csv")
    if os.path.exists(c13_p):
        c13 = pd.read_csv(c13_p)
        if not c13.empty:
            agg = c13.groupby(["data", "method"], as_index=False).agg(
                r15=("knn15_recall", "mean"), r15_sd=("knn15_recall", "std"),
                sp=("global_spearman", "mean"), sp_sd=("global_spearman", "std"),
                pur=("knn15_purity", "mean"),
            )
            keep_m = [m for m in ("limune", "meridian07", "anchormap", "tsne", "umap") if m in set(agg.method)]
            lines = [
                "\\begin{table}[htb]",
                "\\centering",
                "\\caption{Comparison under MERIDIAN's Table~1 protocol (exact 15-NN recall on 3{,}000 full-$N$ "
                "probes and 50{,}000-pair global Spearman, five-seed mean).}",
                "\\label{tab:core13}",
                "\\scriptsize",
                "\\begin{tabular}{@{}l" + "cc" * len(keep_m) + "@{}}",
                "\\toprule",
                "\\SAIMTableHead{Dataset} & " + " & ".join(
                    f"\\multicolumn{{2}}{{c}}{{\\SAIMTableHead{{{DISPLAY.get(m, m)}}}}}" for m in keep_m
                ) + " \\\\",
                " & " + " & ".join("$R_{15}$ & $\\rho_G$" for _ in keep_m) + " \\\\",
                "\\midrule",
            ]
            for d in agg["data"].unique():
                sub = agg[agg.data == d].set_index("method")
                cells = [str(d).replace("_", "\\_")]
                for m in keep_m:
                    if m in sub.index:
                        cells += [f"{sub.loc[m, 'r15']:.3f}", f"{sub.loc[m, 'sp']:.3f}"]
                    else:
                        cells += ["--", "--"]
                lines.append(" & ".join(cells) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
            with open(os.path.join(out_dir, "tab_app_core13.tex"), "w") as f:
                f.write("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/manuscripts/limune-paper/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dev_dir = os.path.join(a.results, "phase3_dev")
    if os.path.exists(os.path.join(dev_dir, "scores_mean.csv")) and os.path.exists(os.path.join(dev_dir, "mean_ranks.csv")):
        write_suite_table(
            os.path.join(dev_dir, "scores_mean.csv"),
            os.path.join(dev_dir, "mean_ranks.csv"),
            os.path.join(dev_dir, "bootstrap_ranks.csv"),
            os.path.join(a.out, "tab_bench_dev.tex"),
            "Development suite, 71 datasets, five seeds per method and dataset. Means over datasets (centroid "
            "Spearman over labelled sets); overall mean rank over AnchorMap's seven metrics with 95\\% dataset "
            "bootstrap interval.",
            "tab:bench-dev",
        )
        write_ablations_table(os.path.join(dev_dir, "ablations_mean.csv") if os.path.exists(os.path.join(dev_dir, "ablations_mean.csv")) else os.path.join(dev_dir, "scores_mean.csv"), os.path.join(a.out, "tab_ablations.tex"))

    ho_dir = os.path.join(a.results, "phase4_heldout")
    if os.path.exists(os.path.join(ho_dir, "scores_mean.csv")) and os.path.exists(os.path.join(ho_dir, "mean_ranks.csv")):
        write_suite_table(
            os.path.join(ho_dir, "scores_mean.csv"),
            os.path.join(ho_dir, "mean_ranks.csv"),
            os.path.join(ho_dir, "bootstrap_ranks.csv"),
            os.path.join(a.out, "tab_bench_heldout.tex"),
            "Held-out suite, 32 pre-registered datasets disjoint from the development suite, five seeds per method "
            "and dataset, zero post-freeze tuning.",
            "tab:bench-heldout",
        )
    if os.path.exists(os.path.join(ho_dir, "primary_criteria.csv")):
        write_primary_table(
            os.path.join(ho_dir, "primary_criteria.csv"),
            os.path.join(ho_dir, "overfitting_gap.csv"),
            os.path.join(a.out, "tab_bench_primary.tex"),
        )

    sec_dir = os.path.join(a.results, "phase4_secondary")
    if os.path.exists(sec_dir):
        write_secondary_tables(sec_dir, a.out)
    print(f"generated available LaTeX tables in {a.out}")


if __name__ == "__main__":
    main()
