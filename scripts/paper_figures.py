"""Figures of the LIMUNE manuscript, drawn from the CSV and NPZ files that the experiments write.

    python scripts/paper_figures.py --results results/paper --ranks results/phase1/ranks71_published \
        --out docs/manuscripts/limune-paper/figures

Plain matplotlib; one PDF per figure, 6.0 in wide (the single-column text width).
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WIDTH = 6.0
C = dict(limune="steelblue", meridian="crimson", anchormap="goldenrod", tsne="forestgreen", umap="black",
         other="#8C8C8C", pca="#8C8C8C")
NAMES = {"anchormap": "AnchorMap", "meridian": "MERIDIAN 0.4", "ncvisplus": "NCVis+", "dreams": "DREAMS",
         "tsne": "t-SNE (openTSNE)", "torchdr_umap": "UMAP (TorchDR)", "trimap": "TriMap", "cuml_umap": "UMAP (cuML)",
         "cuml_tsne": "t-SNE (cuML)", "umap": "UMAP", "localmap": "LocalMAP", "umato": "UMATO", "pacmap": "PaCMAP",
         "pca": "PCA", "phate": "PHATE"}


def style():
    """Full box, black axes, three text sizes (9, 8, 7 pt)."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "axes.spines.top": True, "axes.spines.right": True, "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _colour(m):
    if m in ("tsne", "cuml_tsne"):
        return C["tsne"]
    if m in ("umap", "cuml_umap", "torchdr_umap"):
        return C["umap"]
    return C.get(m, C["other"])


def _letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# ----------------------------------------------------------------------------------------------
def fig_ranks(ranks_dir):
    b = pd.read_csv(os.path.join(ranks_dir, "bootstrap_ranks.csv"))
    b = b[b.score == "all"].sort_values("mean", ascending=False)
    fn = pd.read_csv(os.path.join(ranks_dir, "friedman_nemenyi.csv")).set_index("score")
    cd = float(fn.loc["overall", "nemenyi_cd"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout="constrained")
    y = np.arange(len(b))
    for yi, (_, r) in zip(y, b.iterrows()):
        col = _colour(r.method)
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.6, solid_capstyle="butt")
        ax.plot(r["mean"], yi, "o", color=col, ms=4.5, mec="black", mew=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(m, m) for m in b.method])
    ax.set_xlabel("Overall mean rank over 71 datasets (1 = best)")
    ax.set_xlim(2.0, 12.0)
    ax.set_ylim(-0.8, len(b) + 0.9)
    top = len(b) + 0.15
    x0 = 9.0
    ax.plot([x0, x0 + cd], [top, top], color="black", lw=1.2)
    ax.plot([x0, x0], [top - 0.18, top + 0.18], color="black", lw=1.0)
    ax.plot([x0 + cd, x0 + cd], [top - 0.18, top + 0.18], color="black", lw=1.0)
    ax.text(x0 - 0.15, top, f"Nemenyi critical difference ({cd:.2f})", va="center", ha="right", fontsize=8)
    ax.set_title("AnchorMap leads on published scores; MERIDIAN 0.4 and NCVis+ overlap", loc="left")
    return fig


def fig_fft(res_dir):
    a = pd.read_csv(os.path.join(res_dir, "fft_accuracy.csv"))
    t = pd.read_csv(os.path.join(res_dir, "fft_timing.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH - 0.35, 2.3), layout="constrained")
    marks = {0.5: ("steelblue", "o"), 1.0: ("black", "s"), 2.0: ("goldenrod", "^")}
    for nu, (col, mk) in marks.items():
        s = a[a.nu == nu].sort_values("G")
        axs[0].plot(s.G, s.rel_err_F, marker=mk, color=col, ms=3.5, lw=1.1, label=f"ν = {nu:g}")
        axs[1].plot(s.G, s.rel_err_Z, marker=mk, color=col, ms=3.5, lw=1.1, label=f"ν = {nu:g}")
    for ax, lab in zip(axs[:2], ("Relative error of field $F$", "Relative error of $Z$")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([64, 128, 256, 512, 1024])
        ax.set_xticklabels(["64", "128", "256", "512", "1k"])
        ax.set_xlabel("Grid nodes per axis $G$")
        ax.set_ylabel(lab)
        ax.minorticks_off()
    axs[0].legend(loc="lower left", handlelength=1.6)
    axs[0].set_title("$F$ error falls with $G$", loc="left")
    axs[1].set_title("$Z$ error falls with $G$", loc="left")
    for m, col, mk in (("exact", "black", "s"), ("fft", "steelblue", "o")):
        s = t[t.method == m].sort_values("N")
        axs[2].plot(s.N, s.seconds, marker=mk, color=col, ms=3.5, lw=1.1, label="exact sums" if m == "exact" else "particle mesh")
    axs[2].set_xscale("log")
    axs[2].set_yscale("log")
    axs[2].set_xlabel("Points $N$")
    axs[2].set_ylabel("Seconds per evaluation")
    axs[2].set_ylim(0.006, 400)
    axs[2].legend(loc="upper left", handlelength=1.6)
    axs[2].set_title("Mesh under 0.1 s to 32k", loc="left")
    axs[2].minorticks_off()
    for ax, l in zip(axs, "abc"):
        _letter(ax, l, dx=-0.42)
    return fig


def fig_digits(res_dir):
    d = pd.read_csv(os.path.join(res_dir, "digits_path.csv"))
    maps = np.load(os.path.join(res_dir, "digits_maps.npz"))
    y = maps["y"]
    fig = plt.figure(figsize=(WIDTH, 4.7), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0])
    ax = fig.add_subplot(gs[0, :2])
    path = d[d.family == "LIMUNE gauss"].sort_values("lam")
    ax.plot(path.recall10, path.spearman, "-o", color=C["limune"], ms=4, lw=1.2, mec="black", mew=0.4,
            label="LIMUNE, $\\lambda$ path")
    for _, r in path.iterrows():
        dx, dy, ha = (0.004, -0.004, "left") if r.lam < 3 else (-0.004, 0.0, "right")
        if r.lam == 0.3:
            dx, dy, ha = -0.004, 0.006, "right"
        if r.lam == 0.1:
            dx, dy, ha = -0.004, 0.004, "right"
        ax.text(r.recall10 + dx, r.spearman + dy, f"{r.lam:g}", fontsize=7, ha=ha, va="top")
    ln = d[d.family == "LIMUNE lognormal"].iloc[0]
    ax.plot(ln.recall10, ln.spearman, "D", color="white", mec=C["limune"], mew=1.2, ms=4.5, label="log-normal, $\\lambda$ = 1")
    if (d.family == "LIMUNE sea").any():
        sea = d[d.family == "LIMUNE sea"].iloc[0]
        ax.plot(sea.recall10, sea.spearman, "P", color=C["limune"], mec="black", mew=0.4, ms=5.0, label="SEA, $\\lambda$ = 1")
    ss = d[d.family == "single scale"].iloc[0]
    ax.plot(ss.recall10, ss.spearman, "s", color="white", mec=C["limune"], mew=1.2, ms=4.5, label="single scale, $\\lambda$ = 0")
    ts = d[d.family == "t-SNE"].iloc[0]
    ax.plot(ts.recall10, ts.spearman, "^", color=C["tsne"], mec="black", mew=0.4, ms=5.5, label="t-SNE (scikit-learn)")
    ax.set_xlabel("10-NN recall")
    ax.set_ylabel("Distance Spearman")
    ax.set_xlim(0.45, 0.61)
    ax.set_ylim(0.48, 0.79)
    pca = d[d.family == "PCA"].iloc[0]
    ax.axhline(pca.spearman, color=C["pca"], lw=0.9, ls="--")
    ax.text(0.452, pca.spearman + 0.004, f"PCA (recall {pca.recall10:.2f})", fontsize=7, color="#555555", va="bottom")
    ax.legend(loc="upper center", fontsize=7, handlelength=1.2, borderaxespad=0.3, ncol=2, columnspacing=1.0)
    ax.set_title("$\\lambda$ trades neighbour recall for distance fit", loc="left")
    _letter(ax, "a", dx=-0.12)
    ax2 = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(path))
    ax2.plot(xs, path.rnx_auc, "-o", color=C["limune"], ms=4, lw=1.2, mec="black", mew=0.4)
    ax2.axhline(ts.rnx_auc, color=C["tsne"], lw=0.9, ls="--")
    ax2.text(0, ts.rnx_auc - 0.0015, "t-SNE", color=C["tsne"], fontsize=7, ha="left", va="top")
    ax2.axhline(ss.rnx_auc, color=C["limune"], lw=0.9, ls=":")
    ax2.text(0, ss.rnx_auc + 0.0015, "single scale", color=C["limune"], fontsize=7, ha="left", va="bottom")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{v:g}" for v in path.lam])
    ax2.set_xlabel("$\\lambda$")
    ax2.set_ylabel("$R_{NX}$ AUC (all $K$)")
    ax2.set_ylim(0.525, 0.578)
    ax2.set_title("Flat to $\\lambda$ = 1", loc="left")
    _letter(ax2, "b", dx=-0.42)
    cmap = plt.get_cmap("tab10")
    for k, (key, lab) in enumerate((("lam0p0", "$\\lambda$ = 0"), ("lam1p0", "$\\lambda$ = 1"), ("lam10p0", "$\\lambda$ = 10"))):
        axm = fig.add_subplot(gs[1, k])
        Y = maps[key]
        axm.scatter(Y[:, 0], Y[:, 1], c=cmap(y % 10), s=1.5, lw=0, rasterized=True)
        axm.set_xticks([])
        axm.set_yticks([])
        axm.set_aspect("equal", adjustable="datalim")
        axm.set_title(lab, loc="left")
        _letter(axm, "cde"[k], dx=-0.08)
        if k == 0:
            for c in range(10):
                m = Y[y == c].mean(0)
                axm.text(m[0], m[1], str(c), fontsize=7, ha="center", va="center", fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    return fig


def fig_novelty(res_dir):
    d = pd.read_csv(os.path.join(res_dir, "novelty_digits.csv"))
    a = d[d.alpha.notna()]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained")
    for mode, col, mk, lab in (("pooled", "steelblue", "o", "pooled"), ("class-conditional", "goldenrod", "s", "class-conditional")):
        g = a[a["mode"] == mode].groupby("alpha")
        for ax, var in zip(axs, ("fpr", "power")):
            m, s = g[var].mean(), g[var].std()
            off = -0.003 if mode == "pooled" else 0.003
            ax.errorbar(m.index + off, m.values, yerr=s.values, color=col, marker=mk, ms=4, lw=1.1, capsize=2,
                        mec="black", mew=0.4, label=lab)
    axs[0].plot([0, 0.21], [0, 0.21], color="black", lw=0.8, ls="--", label="nominal level")
    axs[0].set_xlabel("Level $\\alpha$")
    axs[0].set_ylabel("False positive rate")
    axs[0].set_title("Known digits: at or below $\\alpha$", loc="left")
    axs[0].legend(loc="upper left")
    axs[1].set_xlabel("Level $\\alpha$")
    axs[1].set_ylabel("Power")
    axs[1].set_title("Unseen 8 and 9: pooled finds more", loc="left")
    for ax in axs:
        ax.set_xlim(-0.005, 0.215)
        ax.set_xticks([0.01, 0.05, 0.1, 0.2])
        ax.set_xticklabels(["0.01", "0.05", "0.1", "0.2"])
    axs[0].set_ylim(-0.01, 0.24)
    axs[1].set_ylim(-0.03, 1.03)
    for ax, l in zip(axs, "ab"):
        _letter(ax, l, dx=-0.2)
    return fig


def fig_roll(res_dir):
    tab = pd.read_csv(os.path.join(res_dir, "roll_targets.csv")).set_index("arm")
    maps = np.load(os.path.join(res_dir, "roll_maps.npz"))
    t, X = maps["t"], maps["X"]
    fig = plt.figure(figsize=(WIDTH - 0.5, 4.7), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[1.35, 1.0, 1.0])
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    ax.scatter(X[:, 0], X[:, 2], X[:, 1], c=t, cmap="viridis", s=0.8, lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.view_init(elev=14, azim=-62)
    ax.set_title("$\\bf{a}$  data (3-D)", loc="left")
    panels = [(gs[0, 1], "ambient", "ambient", "b", "ambient target: folded\n"),
              (gs[0, 2], "diffusion", "diffusion", "c", "diffusion target: curved\n"),
              (gs[1, :], "geodesic_no_preconditioner", "geodesic, no preconditioner", "d",
               "geodesic target, no preconditioner: unrolled, fewer neighbours kept, "),
              (gs[2, :], "geodesic", "geodesic", "e", "geodesic target, preconditioned: unrolled, more neighbours kept, ")]
    for spec, key, arm, letter, title in panels:
        ax = fig.add_subplot(spec)
        Y = maps[key]
        ax.scatter(Y[:, 0], Y[:, 1], c=t, cmap="viridis", s=0.8, lw=0, rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        r = tab.loc[arm]
        stats = f"recall {r.recall10:.2f}, sheet $R^2$ {r.sheet_r2:.3f}"
        ax.set_title(f"$\\bf{{{letter}}}$  {title}{stats}", loc="left", fontsize=8)
    return fig


FIGS = {"published_ranks": ("ranks", fig_ranks), "fft": ("res", fig_fft), "digits": ("res", fig_digits),
        "novelty": ("res", fig_novelty), "roll": ("res", fig_roll)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/paper")
    ap.add_argument("--ranks", default="results/phase1/ranks71_published")
    ap.add_argument("--out", default="docs/manuscripts/limune-paper/figures")
    ap.add_argument("figures", nargs="*", default=list(FIGS))
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    for name in a.figures:
        src, fn = FIGS[name]
        fig = fn(a.ranks if src == "ranks" else a.results)
        fig.savefig(os.path.join(a.out, f"fig_{name}.pdf"))
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
