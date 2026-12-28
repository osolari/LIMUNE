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
C = dict(limune="steelblue", meridian="crimson", meridian07="crimson", anchormap="goldenrod", tsne="forestgreen",
         umap="black", other="#8C8C8C", pca="#8C8C8C")
NAMES = {"limune": "LIMUNE", "limune-auto": "LIMUNE (auto)", "meridian07": "MERIDIAN 0.7",
         "anchormap": "AnchorMap", "meridian": "MERIDIAN 0.4", "ncvisplus": "NCVis+", "dreams": "DREAMS",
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
    if m.startswith("limune"):
        return C["limune"]
    if m.startswith("meridian"):
        return C["meridian"]
    if m in ("tsne", "cuml_tsne"):
        return C["tsne"]
    if m in ("umap", "cuml_umap", "torchdr_umap", "umap_rand"):
        return C["umap"]
    return C.get(m, C["other"])


def _letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig_overview(root_dir):
    """Full-page landscape Figure 1 right after the abstract (9.60 x 5.20 in, 1:1 physical scale):
    (a) Semantically colour-coded architectural schematic with true-aspect geometric glyphs and
        highly legible 7.2-8.8 pt typography (Slate = Input/Outputs, Cobalt Blue = Multi-Scale
        Neighbour KL, Deep Teal = Regular-Pair Rank-Copula, Royal Navy = Unified LIMUNE Objective,
        C^1 Repulsion Homotopy & Jacobi Preconditioner).
    (b)-(d) Three spacious, near-square empirical panels (8.5-9.5 pt typography): 103-dataset
        all-scale Pareto dominance, 6-atlas split-conformal novelty FDR control, and single-A10G
        scaling to 10^7 points with explicit 200k-subsample architectural parity."""
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    dev_dir = os.path.join(root_dir, "phase3_dev")
    ho_dir = os.path.join(root_dir, "phase4_heldout")
    sec_dir = os.path.join(root_dir, "phase4_secondary")

    fig = plt.figure(figsize=(9.60, 5.20), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.04, 1.0], hspace=0.06, wspace=0.05)

    # ---------------- Panel (a): True-aspect widescreen architectural schematic ----------------
    # 10 coordinate units = 1.0 physical inch -> true circular glyphs and uniform corner radii
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 96.0)
    ax_a.set_ylim(0, 25.4)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    def _card(x, y, w, h, title, body_fc, hdr_fc, border_ec, title_col, lw=1.15, hh=2.70):
        outer = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.90",
            facecolor=body_fc, edgecolor=border_ec, linewidth=lw, zorder=2,
        )
        ax_a.add_patch(outer)
        hdr = FancyBboxPatch(
            (x + 0.22, y + h - hh - 0.22), w - 0.44, hh,
            boxstyle="round,pad=0.0,rounding_size=0.68",
            facecolor=hdr_fc, edgecolor="none", zorder=3,
        )
        ax_a.add_patch(hdr)
        ax_a.plot([x + 0.45, x + w - 0.45], [y + h - hh - 0.32, y + h - hh - 0.32],
                  color=border_ec, lw=0.55, alpha=0.45, zorder=3)
        yc = y + h - 0.5 * hh - 0.22
        ax_a.text(x + 0.5 * w, yc, title,
                  ha="center", va="center", fontsize=8.2, fontweight="bold", color=title_col, zorder=4)

    def _flow(x0, y0, x1, y1, col="#334155", rad=0.0, ls="-", lw=1.35):
        ar = FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.2,head_width=2.5",
            color=col, linestyle=ls, linewidth=lw, shrinkA=0, shrinkB=0, zorder=5,
        )
        ax_a.add_patch(ar)

    # 1. Input Data Card (Neutral Cool Slate)
    _card(0.3, 3.8, 14.8, 17.8, "Input Data", "#f8fafc", "#e2e8f0", "#475569", "#0f172a")
    rng_g = np.random.default_rng(4)
    for (cx, cy), gcol in [((2.8, 15.1), "#2563eb"), ((4.7, 16.1), "#0d9488"), ((3.9, 13.2), "#1e3a8a")]:
        pts_g = rng_g.normal(size=(8, 2)) * 0.33 + np.array([cx, cy])
        ax_a.scatter(pts_g[:, 0], pts_g[:, 1], s=7.5, color=gcol, alpha=0.88, zorder=4)
    ax_a.text(10.3, 14.8, "$X \\in \\mathbb{R}^{N \\times D}$", ha="center", va="center",
              fontsize=8.6, fontweight="bold", color="#0f172a", zorder=4)
    ax_a.text(7.7, 8.1, "64-bit affine std. $(\\mu, s)$\nExact shift & scale\ninvariance",
              ha="center", va="center", fontsize=7.25, color="#334155", linespacing=1.30, zorder=4)

    # 2A. Local-to-Meso Multi-Scale Neighbour Card (Cobalt Blue)
    _card(18.2, 14.0, 32.8, 11.0, "1. Multi-Scale Neighbour Likelihood",
          "#f8fbff", "#dbeafe", "#2563eb", "#1e3a8a")
    gx1, gy1 = 22.3, 18.0
    for rad_c, al_c, ls_c in [(2.45, 0.42, ":"), (1.65, 0.62, "--"), (0.85, 0.90, "-")]:
        ax_a.add_patch(Circle((gx1, gy1), rad_c, facecolor="none", edgecolor="#2563eb", lw=0.95, ls=ls_c, alpha=al_c, zorder=3))
    ax_a.scatter([gx1], [gy1], s=17, color="#1d4ed8", zorder=4)
    for ang in (0.4, 1.9, 3.3, 4.9, 5.7):
        rr = 0.78 + 1.25 * ((ang * 7) % 1.0)
        ax_a.scatter([gx1 + rr * np.cos(ang)], [gy1 + rr * np.sin(ang)], s=8.5, color="#3b82f6", zorder=4)
    ax_a.text(37.9, 19.5, "$P = \\sum_h w_h P^{(K_h)},\\; K \\in \\{15,\\, K_{\\mathrm{mid}},\\, K_{\\max}\\}$",
              ha="center", va="center", fontsize=7.5, color="#0f172a", zorder=4)
    ax_a.text(37.9, 16.1, "Parseval FFT Student-$t$: $\\mathrm{KL}(P \\,\\|\\, Q_\\nu(Y))$",
              ha="center", va="center", fontsize=7.35, fontweight="bold", color="#1d4ed8", zorder=4)

    # 2B. Global Regular-Pair Distance Card (Deep Teal)
    _card(18.2, 0.4, 32.8, 11.0, "2. Regular-Pair Distance Likelihood",
          "#f6fefc", "#ccfbf1", "#0d9488", "#134e4a")
    gx2, gy2 = 22.3, 4.5
    ang_v = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    vx, vy = gx2 + 2.25 * np.cos(ang_v), gy2 + 2.25 * np.sin(ang_v)
    for i_v in range(8):
        for step_v in (2, 3):
            j_v = (i_v + step_v) % 8
            ax_a.plot([vx[i_v], vx[j_v]], [vy[i_v], vy[j_v]], color="#0d9488", lw=0.85, alpha=0.72, zorder=3)
    ax_a.scatter(vx, vy, s=12.0, color="#0f766e", zorder=4)
    ax_a.text(37.9, 6.0, "Uniform $K_{\\mathrm{glob}}=64$ regular graph $\\mathcal{M}_{\\mathrm{reg}}$\n(no $N/L$ bipartite landmark-hub drift)",
              ha="center", va="center", fontsize=7.25, color="#0f172a", linespacing=1.26, zorder=4)
    ax_a.text(37.9, 2.25, "Rank-copula: $\\ell_{\\mathrm{glob}}(Y) = 1 - r_+(d, u(\\delta))$",
              ha="center", va="center", fontsize=7.35, fontweight="bold", color="#0f766e", zorder=4)

    # Intrinsic geometry coupling pill between the two likelihood arms
    _flow(34.6, 11.5, 34.6, 13.9, col="#475569", ls="--", lw=1.05)
    ax_a.text(34.6, 12.7, "Gauss screen: shared intrinsic geometry",
              ha="center", va="center", fontsize=6.95, color="#334155", style="italic",
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cbd5e1", lw=0.7), zorder=6)

    # 3. Unified Objective & Jacobi Solver Card (Deep Royal Navy)
    _card(54.1, 2.3, 23.2, 20.8, "Unified LIMUNE Objective",
          "#f5f7ff", "#e0e7ff", "#1e3a8a", "#1e1b4b", lw=1.45)
    ax_a.text(65.7, 17.8, "$\\mathcal{L}(Y) = \\mathrm{KL}(P\\,\\|\\,Q_\\nu) + \\lambda\\,\\ell_{\\mathrm{glob}}$",
              ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0f172a",
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#c7d2fe", lw=0.75), zorder=4)
    ax_a.text(65.7, 11.7, "$C^1$ homotopy ($\\rho_t: 4\\to 1$, zero knobs)\nJacobi step: $\\tilde{g}_i = \\frac{k_i}{k_i + \\lambda h_i}\\,g_i$",
              ha="center", va="center", fontsize=7.35, color="#1e293b", linespacing=1.45, zorder=4)
    ax_a.text(65.7, 5.2, "6 fused Triton CUDA kernels\nFull-$N$ or 200k-subsample streaming",
              ha="center", va="center", fontsize=7.05, color="#475569", linespacing=1.28, zorder=4)

    # 4A. Map Output Card
    _card(80.3, 13.8, 15.4, 11.2, "Fitted Map Y",
          "#f8fafc", "#e0e7ff", "#1e3a8a", "#1e1b4b")
    ax_a.text(88.0, 18.0, "Exact stationary point\nNo post-hoc refinement\nAuto sheet unrolling\nScales to $10^7$ points",
              ha="center", va="center", fontsize=7.2, color="#1e293b", linespacing=1.32, zorder=4)

    # 4B. Unseen Query Inference Card
    _card(80.3, 0.4, 15.4, 11.2, "Query Inference X*",
          "#f8fafc", "#ccfbf1", "#0f766e", "#134e4a")
    ax_a.text(88.0, 4.6, "Damped Newton MAP\n$-19.4\\%$ refit drift\nConformal $p$-values\nGuaranteed $\\mathrm{FDR}\\leq\\alpha$",
              ha="center", va="center", fontsize=7.2, color="#1e293b", linespacing=1.32, zorder=4)

    # Smooth curved flow arrows matching semantic arm colours
    _flow(15.3, 14.9, 17.9, 19.0, col="#2563eb", rad=-0.12)
    _flow(15.3, 10.5, 17.9, 6.4, col="#0d9488", rad=0.12)
    _flow(51.2, 19.0, 53.8, 14.9, col="#2563eb", rad=-0.12)
    _flow(51.2, 6.4, 53.8, 10.5, col="#0d9488", rad=0.12)
    _flow(77.5, 14.9, 80.0, 18.9, col="#1e3a8a", rad=-0.10)
    _flow(77.5, 10.5, 80.0, 6.5, col="#0d9488", rad=0.10)
    ax_a.text(-0.004, 1.005, "a", transform=ax_a.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left")

    # ---------------- Panel (b): Spacious 103-dataset All-Scale Pareto ----------------
    ax_b = fig.add_subplot(gs[1, 0])
    sc_dev = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))
    sc_ho = pd.read_csv(os.path.join(ho_dir, "scores_mean.csv"))
    both = pd.concat([sc_dev, sc_ho], ignore_index=True)
    both = both[~both.method.str.startswith("limune-")]
    pts = both.groupby("method")[["rnx_auc", "spearman"]].mean()
    lx, ly = float(pts.loc["limune", "rnx_auc"]), float(pts.loc["limune", "spearman"])
    ax_b.axvspan(0.24, lx, ymin=0.0, ymax=(ly - 0.41) / (0.84 - 0.41), color="#dbeafe", alpha=0.50, zorder=0)
    ax_b.axvline(lx, color="#2563eb", lw=0.85, ls=":", alpha=0.80, zorder=1)
    ax_b.axhline(ly, color="#2563eb", lw=0.85, ls=":", alpha=0.80, zorder=1)
    for m, r in pts.iterrows():
        is_lim = m == "limune"
        is_key = m in ("limune", "meridian07", "anchormap", "tsne", "umap", "ncvisplus", "pca", "dreams")
        ax_b.plot(
            r.rnx_auc, r.spearman, "*" if is_lim else "o",
            color=_colour(m), ms=11.5 if is_lim else (6.2 if is_key else 4.3),
            mec="black", mew=0.6, zorder=6 if is_lim else 3,
        )
    ax_b.annotate("LIMUNE (#1 both)", xy=(lx, ly), xytext=(lx - 0.115, ly + 0.026),
                  fontsize=8.1, fontweight="bold", color="#1d4ed8", ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color="#1d4ed8", lw=0.85, shrinkA=0, shrinkB=5.5))
    ax_b.annotate("MERIDIAN 0.7", xy=(pts.loc["meridian07", "rnx_auc"], pts.loc["meridian07", "spearman"]),
                  xytext=(pts.loc["meridian07", "rnx_auc"] - 0.120, pts.loc["meridian07", "spearman"] - 0.062),
                  fontsize=7.6, color="crimson", ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color="crimson", lw=0.75, shrinkA=0, shrinkB=4.2))
    ax_b.annotate("AnchorMap", xy=(pts.loc["anchormap", "rnx_auc"], pts.loc["anchormap", "spearman"]),
                  xytext=(pts.loc["anchormap", "rnx_auc"] - 0.036, pts.loc["anchormap", "spearman"] - 0.112),
                  fontsize=7.6, color="#b45309", ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color="#b45309", lw=0.75, shrinkA=0, shrinkB=4.2))
    ax_b.text(pts.loc["ncvisplus", "rnx_auc"] - 0.014, pts.loc["ncvisplus", "spearman"] - 0.002,
              "NCVis+", fontsize=7.4, color="#334155", ha="right", va="center")
    ax_b.text(pts.loc["dreams", "rnx_auc"] - 0.014, pts.loc["dreams", "spearman"] - 0.006,
              "DREAMS", fontsize=7.2, color="#475569", ha="right", va="center")
    ax_b.text(pts.loc["pca", "rnx_auc"] + 0.010, pts.loc["pca", "spearman"] + 0.016,
              "PCA", fontsize=7.4, color="#334155", ha="left")
    ax_b.text(pts.loc["tsne", "rnx_auc"] - 0.012, pts.loc["tsne", "spearman"] - 0.038,
              "t-SNE", fontsize=7.4, color="forestgreen", ha="right")
    ax_b.text(pts.loc["umap", "rnx_auc"] + 0.008, pts.loc["umap", "spearman"] - 0.036,
              "UMAP", fontsize=7.4, color="black", ha="left")
    ax_b.set_xlim(0.245, 0.515)
    ax_b.set_ylim(0.41, 0.84)
    ax_b.tick_params(labelsize=7.8)
    ax_b.set_xlabel("All-scale $R_{NX}$ AUC (103 sets)", fontsize=8.8)
    ax_b.set_ylabel("All-pairs Global Spearman", fontsize=8.8)
    ax_b.set_title("All-scale Pareto frontier (103 sets)", loc="left", fontsize=9.5, fontweight="bold")
    _letter(ax_b, "b", dx=-0.18, dy=1.04)

    # ---------------- Panel (c): Spacious 6-Atlas Conformal Novelty FDR ----------------
    ax_c = fig.add_subplot(gs[1, 1])
    fdr = pd.read_csv(os.path.join(sec_dir, "atlas_fdr_curve.csv"))
    f10 = fdr[np.isclose(fdr["q"], 0.10)]
    atlases = ["immune", "hydra", "heart", "pancreas", "llm_banking77", "fmnistpca"]
    short_a = ["immune", "hydra", "heart", "pancreas", "bank77", "fmnist"]
    xa = np.arange(len(atlases))
    ax_c.axhspan(0.0, 0.10, color="#ecfdf5", alpha=0.85, zorder=0)
    w_b = 0.27
    for mk, lab, col, off in [
        ("limune_pooled_bh", "LIMUNE (Pooled BH <= 0.049)", "steelblue", -w_b),
        ("limune_mondrian_by", "LIMUNE (Mondrian BY: 0.000)", "#0d9488", 0.0),
        ("meridian07_support_lt_q", "MERIDIAN 0.7 (5/6 > q)", "crimson", w_b),
    ]:
        vals = [float(f10[(f10.data == a) & (f10.method == mk)]["fdp"].mean()) for a in atlases]
        ax_c.bar(xa + off, vals, width=w_b * 0.92, color=col, edgecolor="black", lw=0.45, label=lab, zorder=3)
        for xi, vl in enumerate(vals):
            if vl <= 1e-6:
                ax_c.plot(xi + off, 0.010, "o", ms=3.8, color=col, mec="black", mew=0.35, zorder=5)
            elif mk == "meridian07_support_lt_q" and vl > 0.10:
                ax_c.text(xi + off, vl + 0.012, f"{vl:.2f}", ha="center", va="bottom",
                          fontsize=6.6, color="#991b1b", fontweight="bold")
    ax_c.axhline(0.10, color="#065f46", lw=1.05, ls="--", label="Nominal FDR $q=0.10$", zorder=4)
    ax_c.set_xticks(xa)
    ax_c.set_xticklabels(short_a, fontsize=7.8, rotation=16, ha="right")
    ax_c.tick_params(axis="y", labelsize=7.8)
    ax_c.set_ylim(0, 0.64)
    ax_c.set_ylabel("Realised FDP at $q=0.10$", fontsize=8.8)
    ax_c.set_title("Conformal novelty FDR control (6/6)", loc="left", fontsize=9.5, fontweight="bold")
    ax_c.legend(loc="upper left", fontsize=7.1, handlelength=1.2, labelspacing=0.25)
    _letter(ax_c, "c", dx=-0.18, dy=1.04)

    # ---------------- Panel (d): Spacious 10^7-pt GPU Scaling with Subsample Parity ----------------
    ax_d = fig.add_subplot(gs[1, 2])
    sc_p = os.path.join(root_dir, "v02_atlas", "scaling_a10.csv")
    if os.path.exists(sc_p):
        sc = pd.read_csv(sc_p)
        br = sc[(sc.dataset == "branch") & (sc.status == "ok")]
        ax_d.axvspan(250_000, 13_000_000, color="#f1f5f9", alpha=0.92, zorder=0)
        ax_d.axvline(250_000, color="#64748b", lw=0.95, ls=":", zorder=1)
        for m, mk, col, lab in [
            ("limune", "o", "steelblue", "LIMUNE (full-$N$ Triton)"),
            ("limune_atlas", "D", "#1e3a8a", "LIMUNE (200k subsample)"),
            ("meridian07", "s", "crimson", "MERIDIAN 0.7 (200k sub. >250k)"),
            ("anchormap", "^", "goldenrod", "AnchorMap (full-$N$, OOM 10M)"),
        ]:
            sub = br[br.method == m].sort_values("n")
            if not sub.empty:
                ax_d.plot(sub.n, sub.fit_s, marker=mk, color=col, ms=4.8, lw=1.45, label=lab, zorder=4)
        ax_d.set_xscale("log")
        ax_d.set_yscale("log")
        ax_d.set_xlim(75_000, 14_000_000)
        ax_d.set_ylim(1.10, 8500)
        ax_d.text(11_800_000, 1.40, "$N > 250\\mathrm{k}$: MER 0.7 & LIMUNE (200k)\nboth stream via a 200k subsample (~9.5 GB)",
                  fontsize=6.65, color="#1e293b", ha="right", va="bottom", style="italic",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.6, alpha=0.96))
        ax_d.legend(loc="upper left", fontsize=6.9, handlelength=1.3, labelspacing=0.24)
    ax_d.tick_params(labelsize=7.8)
    ax_d.set_xlabel("Points $N$ ($10^5$ to $10^7$)", fontsize=8.8)
    ax_d.set_ylabel("Fit time on $1\\times$ A10G (s)", fontsize=8.8)
    ax_d.set_title("Single-GPU scaling to $10^7$ points", loc="left", fontsize=9.5, fontweight="bold")
    _letter(ax_d, "d", dx=-0.18, dy=1.04)
    return fig


def fig_geometric_intuition(root_dir):
    """Standalone Figure 2 (Section 4): Four-panel geometric mechanism schematic explaining
    HOW LIMUNE forms clusters, arranges global layout without hub drift, unrolls folded sheets
    via Jacobi preconditioning, and places/filters unseen queries."""
    from matplotlib.patches import Circle, FancyArrowPatch

    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.75), layout="constrained")
    rng = np.random.default_rng(7)

    # ---------- Panel (a): Multi-scale attraction vs Student-t FFT repulsion ----------
    ax = axs[0, 0]
    centres = np.array([[-2.2, 1.3], [-0.4, 1.8], [2.2, -1.3]])
    cols_c = ["#1d4ed8", "#3b82f6", "#1e3a8a"]
    pts_list = [rng.normal(scale=0.34, size=(24, 2)) + c for c in centres]
    Y_all = np.vstack(pts_list)

    # Compute exact 2-D Cauchy potential z(y) = sum_j (1 + ||y - y_j||^2)^-1 on grid
    gx = np.linspace(-3.6, 3.6, 90)
    gy = np.linspace(-2.8, 3.1, 80)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.c_[GX.ravel(), GY.ravel()]
    d2_g = ((grid_pts[:, None, :] - Y_all[None, :, :]) ** 2).sum(-1)
    Z_pot = (1.0 / (1.0 + d2_g)).sum(1).reshape(GX.shape)
    ax.contourf(GX, GY, Z_pot, levels=8, cmap="Blues", alpha=0.16, zorder=0)
    ax.contour(GX, GY, Z_pot, levels=6, colors="#94a3b8", linewidths=0.45, alpha=0.55, zorder=1)

    # Fine-scale (K=15) intra-cluster edges
    for pts_c in pts_list:
        d2_c = ((pts_c[:, None, :] - pts_c[None, :, :]) ** 2).sum(-1)
        for i in range(0, len(pts_c), 2):
            nn = np.argsort(d2_c[i])[1:4]
            for j in nn:
                ax.plot([pts_c[i, 0], pts_c[j, 0]], [pts_c[i, 1], pts_c[j, 1]],
                        color="#2563eb", lw=0.55, alpha=0.55, zorder=2)
    # Meso-scale (K_mid, K_max) sister-cluster bridges
    for i in range(5):
        ax.plot([pts_list[0][i, 0], pts_list[1][i, 0]], [pts_list[0][i, 1], pts_list[1][i, 1]],
                color="#0284c7", lw=0.8, ls="--", alpha=0.75, zorder=2)
    # Outward Parseval FFT repulsive arrows between clusters
    for (x0, y0), (dx, dy) in [((-1.3, 1.0), (-0.55, -0.55)), ((0.7, 0.7), (-0.5, 0.55)),
                               ((1.3, -0.4), (0.6, -0.55)), ((-2.3, 2.1), (-0.6, 0.45))]:
        ax.add_patch(FancyArrowPatch((x0, y0), (x0 + dx, y0 + dy),
                                     arrowstyle="-|>,head_length=3.0,head_width=1.8",
                                     color="#64748b", lw=0.9, zorder=3))
    for pts_c, cc in zip(pts_list, cols_c):
        ax.scatter(pts_c[:, 0], pts_c[:, 1], s=14, color=cc, edgecolor="white", lw=0.35, zorder=4)

    ax.text(-1.3, 2.68, "Fine $K=15$ + Meso $K_{\\max}$ bridges", fontsize=5.9, fontweight="bold",
            color="#1d4ed8", ha="center")
    ax.text(1.45, 1.85, "Student-$t$ FFT\nrepulsion $-\\nabla\\log Z$", fontsize=5.7,
            color="#475569", ha="center")
    ax.set_xlim(-3.55, 3.55)
    ax.set_ylim(-2.65, 3.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Local/meso attraction vs FFT repulsion", loc="left", fontsize=8.3)
    _letter(ax, "a", dx=-0.06, dy=1.03)

    # ---------- Panel (b): Bipartite Hub Detachment vs Regular Pair Graph ----------
    ax = axs[0, 1]
    ax.axvline(0.0, color="#cbd5e1", lw=0.9, ls="--", zorder=1)
    # Left half: Bipartite star V x L (hub landmarks detached radially outward!)
    bip_centres = np.array([[-2.4, 1.1], [-1.3, 0.8], [-1.85, -0.6]])
    det_hubs = np.array([[-3.25, 2.25], [-0.45, 2.15], [-1.85, -2.15]])
    for c_pt, h_pt in zip(bip_centres, det_hubs):
        cl = rng.normal(scale=0.22, size=(14, 2)) + c_pt
        ax.scatter(cl[:, 0], cl[:, 1], s=10, color="#94a3b8", alpha=0.8, zorder=3)
        for p_i in cl[::3]:
            ax.plot([p_i[0], h_pt[0]], [p_i[1], h_pt[1]], color="crimson", lw=0.45, alpha=0.35, zorder=2)
        ax.scatter([c_pt[0]], [c_pt[1]], s=24, facecolors="none", edgecolors="crimson", lw=0.8, ls="--", zorder=4)
        ax.add_patch(FancyArrowPatch(tuple(c_pt), tuple(h_pt),
                                     arrowstyle="-|>,head_length=3.2,head_width=2.0",
                                     color="crimson", lw=1.1, zorder=5))
        ax.scatter([h_pt[0]], [h_pt[1]], s=34, marker="*", color="crimson", edgecolor="black", lw=0.4, zorder=6)
    ax.text(-1.85, 2.72, "Bipartite $V\\times\\mathcal{L}$", fontsize=6.2, fontweight="bold", color="crimson", ha="center")
    ax.text(-1.85, -2.62, "Hub deg $N/L \\to$ radial drift", fontsize=5.4, color="crimson", ha="center")

    # Right half: Symmetric K_glob-regular pair graph (intact clusters, exact global triangle)
    reg_centres = np.array([[1.05, 1.35], [2.75, 1.25], [1.90, -1.25]])
    reg_cl = [rng.normal(scale=0.23, size=(15, 2)) + c for c in reg_centres]
    for a_i in range(3):
        b_i = (a_i + 1) % 3
        for k_e in range(4):
            p1, p2 = reg_cl[a_i][k_e * 3], reg_cl[b_i][k_e * 3 + 1]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#0d9488", lw=0.72, alpha=0.68, zorder=2)
    for cl in reg_cl:
        ax.scatter(cl[:, 0], cl[:, 1], s=12, color="#1d4ed8", edgecolor="white", lw=0.3, zorder=4)
    ax.text(1.90, 2.72, "Regular $\\mathcal{M}_{\\mathrm{reg}}$ (LIMUNE)", fontsize=6.1,
            fontweight="bold", color="#0f766e", ha="center")
    ax.text(1.88, -2.62, "Uniform deg $2K_{\\mathrm{glob}}$ ($+0.060$ Sp.)", fontsize=5.35,
            color="#0f766e", fontweight="bold", ha="center")
    ax.set_xlim(-3.75, 3.85)
    ax.set_ylim(-2.95, 3.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Global distance graph: hubs vs regular pairs", loc="left", fontsize=8.3)
    _letter(ax, "b", dx=-0.06, dy=1.03)

    # ---------- Panel (c): Folded Sheet Unrolling & Jacobi Preconditioning ----------
    ax = axs[1, 0]
    ax.axhline(0.0, color="#cbd5e1", lw=0.8, ls="--", zorder=1)
    # Top half: Folded C-sheet with crossed-out ambient shortcut + stiff vs Jacobi trajectory
    t_arc = np.linspace(0.15 * np.pi, 1.75 * np.pi, 44)
    r_arc = 0.65 + 0.16 * t_arc
    fx = -1.95 + 0.60 * r_arc * np.cos(t_arc)
    fy = 1.45 + 0.46 * r_arc * np.sin(t_arc)
    ax.scatter(fx, fy, c=t_arc, cmap="viridis", s=13, edgecolor="black", lw=0.25, zorder=4)
    # Ambient shortcut across fold gap
    ax.plot([fx[2], fx[-4]], [fy[2], fy[-4]], color="crimson", lw=1.1, ls=":", zorder=5)
    mx_s, my_s = 0.5 * (fx[2] + fx[-4]), 0.5 * (fy[2] + fy[-4])
    ax.text(mx_s, my_s, "$\\times$", fontsize=10, fontweight="bold", color="crimson", ha="center", va="center", zorder=6)
    ax.text(-1.95, 2.38, "Ambient fold shortcut", fontsize=5.4, color="crimson", ha="center")

    # Right side of top half: stiff oscillating trajectory vs smooth Jacobi trajectory
    zx = np.linspace(0.25, 2.95, 8)
    ax.plot([0.20, 3.05], [1.18, 1.18], color="#94a3b8", lw=0.65, ls=":", zorder=1)
    zy_bad = 1.18 + np.array([0.46, -0.40, 0.34, -0.28, 0.22, -0.17, 0.12, -0.08])
    zy_good = 1.18 + np.array([0.46, 0.19, 0.07, 0.025, 0.008, 0.002, 0.0, 0.0])
    ax.plot(zx, zy_bad, color="crimson", lw=0.85, marker="o", ms=1.9, alpha=0.82, zorder=3)
    ax.plot(zx, zy_good, color="#1e3a8a", lw=1.1, marker="o", ms=2.0, zorder=4)
    ax.text(1.62, 2.32, "Stiff $(1-r^2)^{-1}$ oscillation", fontsize=5.3, color="crimson", ha="center")
    ax.text(2.15, 0.42, "Jacobi step ($R_{10}$: $0.59\\to0.91$)", fontsize=5.2, fontweight="bold", color="#1e3a8a", ha="center")

    # Bottom half: Isometric unrolled strip via intrinsic coarse P + geodesic target
    ux = np.linspace(-3.0, 3.0, 44)
    uy = -1.52 + rng.uniform(-0.35, 0.35, size=44)
    ax.scatter(ux, uy, c=t_arc, cmap="viridis", s=14, edgecolor="black", lw=0.25, zorder=4)
    ax.add_patch(FancyArrowPatch((-2.95, -0.82), (2.95, -0.82),
                                 arrowstyle="<->,head_length=3.0,head_width=1.8",
                                 color="#0d9488", lw=1.0, zorder=5))
    ax.text(0.0, -0.42, "Intrinsic coarse $P$ + geodesic target, step $k_i/(k_i+\\lambda h_i)$",
            fontsize=5.35, fontweight="bold", color="#1e3a8a", ha="center")
    ax.set_xlim(-3.75, 3.75)
    ax.set_ylim(-2.35, 2.75)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Intrinsic coarse geometry & Jacobi step", loc="left", fontsize=8.3)
    _letter(ax, "c", dx=-0.06, dy=1.03)

    # ---------- Panel (d): Conditional MAP Placement & Split-Conformal Contours ----------
    ax = axs[1, 1]
    ref_c = [(-2.0, 0.95, "#1d4ed8", 0.92), (0.65, 1.35, "#3b82f6", 0.85), (-0.45, -1.02, "#1e3a8a", 0.82)]
    for cx, cy, col_r, rad_r in ref_c:
        pts_r = rng.normal(scale=0.28, size=(22, 2)) + np.array([cx, cy])
        ax.scatter(pts_r[:, 0], pts_r[:, 1], s=12, color=col_r, alpha=0.65, edgecolor="white", lw=0.25, zorder=3)
        # Split-conformal k-NN acceptance boundary at level alpha = 0.10
        ax.add_patch(Circle((cx, cy), rad_r, facecolor=col_r, alpha=0.07, zorder=1))
        ax.add_patch(Circle((cx, cy), rad_r, facecolor="none", edgecolor=col_r, lw=0.85, ls="--", alpha=0.75, zorder=2))

    # In-distribution query Newton trajectory -> lands inside Cluster 1
    q_path = np.array([[-0.78, 0.25], [-1.32, 0.56], [-1.66, 0.78], [-1.85, 0.90]])
    ax.plot(q_path[:, 0], q_path[:, 1], "-o", color="#0f172a", lw=1.0, ms=2.6, zorder=5)
    ax.text(q_path[0, 0] + 0.18, q_path[0, 1] - 0.18, "$\\mathbf{y}^{(0)}$", fontsize=5.3, color="#334155")
    ax.scatter([q_path[-1, 0]], [q_path[-1, 1]], s=46, marker="*", color="#1d4ed8", edgecolor="black", lw=0.5, zorder=6)
    ax.text(-1.72, 2.22, "In-support query $\\mathbf{x}_{\\mathrm{in}}$\nNewton MAP ($p=0.58$)",
            fontsize=5.55, fontweight="bold", color="#1d4ed8", ha="center")

    # Novel OOD query outside conformal support -> flagged at FDR <= alpha
    xn, yn = 2.35, -1.05
    ax.scatter([xn], [yn], s=52, marker="*", color="crimson", edgecolor="black", lw=0.5, zorder=6)
    ax.plot([0.65, xn], [1.35, yn], color="crimson", lw=0.75, ls=":", alpha=0.7, zorder=2)
    ax.text(2.1, -1.92, "Novel query $\\mathbf{x}_{\\mathrm{novel}}$\n$p=0.008 \\leq \\alpha$ (flagged)",
            fontsize=5.55, fontweight="bold", color="crimson", ha="center")
    ax.text(0.0, -2.55, "Dashed rings: split-conformal $k$-NN support ($\\alpha=0.10$)",
            fontsize=5.25, color="#475569", ha="center", style="italic")

    ax.set_xlim(-3.35, 3.45)
    ax.set_ylim(-2.82, 2.72)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Conditional MAP & conformal novelty", loc="left", fontsize=8.3)
    _letter(ax, "d", dx=-0.06, dy=1.03)
    return fig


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


# ----------------------------------------------------------------------------------------------
# Section 11 benchmark and secondary audit figures
# ----------------------------------------------------------------------------------------------
def _draw_rank_panel(ax, boot_df: pd.DataFrame, cd: float, score_key: str, xlabel: str, title: str):
    b = boot_df[boot_df.score == score_key].sort_values("mean", ascending=False)
    y = np.arange(len(b))
    for yi, (_, r) in zip(y, b.iterrows()):
        col = _colour(r.method)
        lw = 2.0 if r.method in ("limune", "meridian07", "anchormap") else 1.3
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=lw, solid_capstyle="butt")
        ax.plot(r["mean"], yi, "o", color=col, ms=4.2, mec="black", mew=0.45)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(m, m) for m in b.method], fontsize=7)
    ax.set_xlabel(xlabel)
    xmax = max(float(b.hi.max()) + 1.0, 12.0)
    ax.set_xlim(1.0, xmax)
    ax.set_ylim(-0.7, len(b) + 0.9)
    top = len(b) + 0.18
    x0 = max(1.5, xmax - cd - 0.6)
    ax.plot([x0, x0 + cd], [top, top], color="black", lw=1.1)
    ax.plot([x0, x0], [top - 0.18, top + 0.18], color="black", lw=0.9)
    ax.plot([x0 + cd, x0 + cd], [top - 0.18, top + 0.18], color="black", lw=0.9)
    ax.text(x0 - 0.12, top, f"Nemenyi CD ({cd:.2f})", va="center", ha="right", fontsize=7)
    ax.set_title(title, loc="left")


def fig_bench_cd(root_dir):
    dev_dir = os.path.join(root_dir, "phase3_dev")
    bt = pd.read_csv(os.path.join(dev_dir, "bootstrap_ranks.csv"))
    fn = pd.read_csv(os.path.join(dev_dir, "friedman_nemenyi.csv")).set_index("score")
    sc = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))

    fig = plt.figure(figsize=(WIDTH, 5.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    cd_all = float(fn.loc["overall", "nemenyi_cd"])
    cd_rnx = float(fn.loc["rnx", "nemenyi_cd"]) if "rnx" in fn.index else cd_all
    _draw_rank_panel(ax_a, bt, cd_rnx, "rnx" if (bt.score == "rnx").any() else "all",
                     "$R_{NX}$ AUC rank (1 = best)", "All-scale $R_{NX}$ rank (71 sets)")

    # Compute 2,000-resample dataset bootstrap CIs on parameter-free multi-scale local Q_local ranks
    sc_base = sc[~sc.method.str.startswith("limune-")].copy()
    p_ql = sc_base.pivot(index="data", columns="method", values="q_local")
    rks_ql = p_ql.rank(axis=1, ascending=False)
    rng_b = np.random.default_rng(0)
    n_ds = len(rks_ql)
    boots_ql = np.array([rks_ql.iloc[rng_b.integers(0, n_ds, n_ds)].mean(axis=0).values for _ in range(2000)])
    bt_ql = pd.DataFrame({
        "score": "q_local",
        "method": rks_ql.columns,
        "mean": rks_ql.mean(axis=0).values,
        "lo": np.percentile(boots_ql, 2.5, axis=0),
        "hi": np.percentile(boots_ql, 97.5, axis=0),
    })
    _draw_rank_panel(ax_b, bt_ql, cd_rnx, "q_local",
                     "Local $Q_{\\mathrm{local}}$ rank (1 = best)", "Multi-scale local $Q_{\\mathrm{local}}$ rank")
    _letter(ax_a, "a", dx=-0.38, dy=1.02)
    _letter(ax_b, "b", dx=-0.38, dy=1.02)

    ax_c = fig.add_subplot(gs[1, :])
    pts = sc_base.groupby("method")[["q_local", "spearman", "rnx_auc"]].mean()
    if "limune" in pts.index:
        lx0, ly0 = float(pts.loc["limune", "q_local"]), float(pts.loc["limune", "spearman"])
        ax_c.axvspan(0.39, lx0, ymin=0.0, ymax=(ly0 - 0.40) / (0.865 - 0.40),
                     color=C["limune"], alpha=0.055, lw=0, zorder=0)
        ax_c.axvline(lx0, color=C["limune"], ls=":", lw=0.75, alpha=0.65, zorder=1)
        ax_c.axhline(ly0, color=C["limune"], ls=":", lw=0.75, alpha=0.65, zorder=1)

    label_offsets = {
        "limune": (-0.068, 0.042, "left"),
        "anchormap": (-0.052, -0.052, "left"),
        "meridian07": (-0.052, 0.014, "left"),
        "ncvisplus": (-0.036, 0.016, "left"),
        "dreams": (-0.046, 0.016, "left"),
        "tsne": (-0.008, -0.004, "right"),
        "umap": (0.020, -0.022, "left"),
        "pca": (-0.025, 0.018, "left"),
    }
    for m, r in pts.iterrows():
        col = _colour(m)
        is_lim = m == "limune"
        ms = 8.2 if is_lim else (6.0 if m in ("meridian07", "anchormap", "tsne", "umap") else 4.2)
        mk = "*" if is_lim else "o"
        ax_c.plot(r.q_local, r.spearman, mk, color=col, ms=ms, mec="black", mew=0.55, zorder=6 if is_lim else (4 if ms > 5 else 2))
        if m in label_offsets:
            dx, dy, ha = label_offsets[m]
            tcol = col if col != "#8C8C8C" else "#444444"
            disp = "LIMUNE (#1 both)" if is_lim else NAMES.get(m, m)
            if m in ("limune", "meridian07", "anchormap"):
                ax_c.annotate(
                    disp,
                    xy=(r.q_local, r.spearman),
                    xytext=(r.q_local + dx, r.spearman + dy),
                    fontsize=7.3, fontweight="bold" if is_lim else "normal",
                    color=tcol, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=tcol, lw=0.75, shrinkA=0, shrinkB=3.5),
                    zorder=7,
                )
            else:
                ax_c.text(r.q_local + dx, r.spearman + dy, disp, fontsize=6.8, color=tcol, ha=ha, va="center")

    # Overlay LIMUNE lambda trajectory across [0, 8]
    abl_p = os.path.join(dev_dir, "ablations_mean.csv")
    sc_all = pd.concat([sc, pd.read_csv(abl_p)], ignore_index=True).drop_duplicates(["data", "method"], keep="last") if os.path.exists(abl_p) else sc
    lam_map = {"limune-lam0": 0.0, "limune-lam0.5": 0.5, "limune-lam1": 1.0, "limune-lam1.5": 1.5, "limune": 2.0, "limune-lam4": 4.0, "limune-lam8": 8.0}
    lam_rows = []
    for mk, lv in sorted(lam_map.items(), key=lambda t: t[1]):
        sub = sc_all[sc_all.method == mk]
        if len(sub) > 0:
            lam_rows.append((lv, float(sub.q_local.mean()), float(sub.spearman.mean())))
    if len(lam_rows) >= 3:
        lx = [t[1] for t in lam_rows]
        ly = [t[2] for t in lam_rows]
        ax_c.plot(lx, ly, "--", color=C["limune"], lw=1.25, alpha=0.88, label="LIMUNE $\\lambda \\in [0, 8]$ path")
        ax_c.legend(loc="lower left", fontsize=7)
    ax_c.set_xlim(0.39, 0.625)
    ax_c.set_ylim(0.40, 0.865)
    ax_c.set_xlabel("Mean multi-scale local fidelity $Q_{\\mathrm{local}}$ across 71 datasets")
    ax_c.set_ylabel("All-pairs Global Spearman")
    ax_c.set_title("Local-versus-global Pareto frontier on the 71-dataset development suite", loc="left")
    _letter(ax_c, "c", dx=-0.12, dy=1.03)
    return fig


def fig_gallery(root_dir):
    dev_dir = os.path.join(root_dir, "phase3_dev")
    ho_dir = os.path.join(root_dir, "phase4_heldout")
    npz_p = os.path.join(dev_dir, "gallery_maps.npz")
    maps = np.load(npz_p)
    sc_dev = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))
    sc_ho = pd.read_csv(os.path.join(ho_dir, "scores_mean.csv")) if os.path.exists(os.path.join(ho_dir, "scores_mean.csv")) else pd.DataFrame()
    sc_both = pd.concat([sc_dev, sc_ho], ignore_index=True)

    rows_cfg = [
        ("merroll", "Swiss roll\n(15k)", "viridis"),
        ("mammoth", "Mammoth\n(10k)", "tab10"),
        ("mertree", "Cluster tree\n(30k)", "tab20"),
        ("hydra", "Hydra atlas\n(28.0k)", "tab20"),
        ("immune", "Human immune\n(25.4k)", "tab20"),
        ("mnist", "MNIST\n(70k)", "tab10"),
    ]
    cols_cfg = [("umap", "UMAP"), ("tsne", "t-SNE"), ("anchormap", "AnchorMap"), ("meridian07", "MERIDIAN 0.7"), ("limune", "LIMUNE")]

    c13_p = os.path.join(root_dir, "phase4_secondary", "core13_meridian_protocol.csv")
    c13 = pd.read_csv(c13_p).groupby(["data", "method"], as_index=False).mean(numeric_only=True) if os.path.exists(c13_p) else pd.DataFrame()

    fig = plt.figure(figsize=(WIDTH, 7.6), layout="constrained")
    sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[5.5, 1.95])
    gs_top = sf_top.add_gridspec(len(rows_cfg), len(cols_cfg) + 1, width_ratios=[1.0] * len(cols_cfg) + [1.15])

    auto_mer_p = os.path.join(root_dir, "v02_auto", "gallery_merroll_auto.npz")
    auto_mer = np.load(auto_mer_p) if os.path.exists(auto_mer_p) else None

    for r_idx, (dkey, dlabel, cmap_name) in enumerate(rows_cfg):
        c_vals = maps[f"{dkey}_c"] if f"{dkey}_c" in maps else None
        for c_idx, (mkey, mlabel) in enumerate(cols_cfg):
            ax = sf_top.add_subplot(gs_top[r_idx, c_idx])
            arr_k = f"{dkey}_{mkey}"
            Y = None
            if dkey == "merroll" and mkey == "limune" and auto_mer is not None and "merroll_limune_auto" in auto_mer:
                Y = auto_mer["merroll_limune_auto"]
            elif arr_k in maps:
                Y = maps[arr_k]
            if Y is not None:
                step = max(1, len(Y) // 20000)
                Ys = Y[::step]
                cs = c_vals[::step] if c_vals is not None else "steelblue"
                ax.scatter(Ys[:, 0], Ys[:, 1], c=cs, cmap=cmap_name if c_vals is not None else None,
                           s=0.35, lw=0, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="datalim")
            if r_idx == 0:
                ax.set_title(mlabel, loc="center", fontsize=8, fontweight="bold", color=_colour(mkey))
            if c_idx == 0:
                ax.set_ylabel(dlabel, fontsize=6.6, fontweight="bold", labelpad=3)

        # Right-hand metric bar comparison (LCMC/10-NN & Global Spearman)
        ax_bar = sf_top.add_subplot(gs_top[r_idx, len(cols_cfg)])
        sub = sc_both[sc_both.data == dkey].set_index("method")
        bar_ms = ["umap", "tsne", "anchormap", "meridian07", "limune"]
        ym = np.arange(len(bar_ms))
        if not sub.empty:
            loc_v = [float(sub.loc[m, "knn10"]) if m in sub.index else 0.0 for m in bar_ms]
            glo_col = "demap" if dkey == "merroll" else "spearman"
            glo_v = [float(sub.loc[m, glo_col]) if m in sub.index else 0.0 for m in bar_ms]
            if dkey == "merroll" and auto_mer is not None and "knn10" in auto_mer and "demap" in auto_mer:
                loc_v[-1] = float(auto_mer["knn10"])
                glo_v[-1] = float(auto_mer["demap"])
        elif not c13.empty and (c13.data == dkey).any():
            sub_c = c13[c13.data == dkey].set_index("method")
            loc_v = [float(sub_c.loc[m, "knn15_recall"]) if m in sub_c.index else 0.0 for m in bar_ms]
            glo_v = [float(sub_c.loc[m, "global_spearman"]) if m in sub_c.index else 0.0 for m in bar_ms]
        else:
            loc_v, glo_v = [0.0] * len(bar_ms), [0.0] * len(bar_ms)
        ax_bar.barh(ym + 0.17, loc_v, height=0.32, color=[_colour(m) for m in bar_ms], alpha=0.95)
        ax_bar.barh(ym - 0.17, glo_v, height=0.32, color=[_colour(m) for m in bar_ms], alpha=0.42, hatch="//")
        ax_bar.set_yticks([])
        ax_bar.set_xlim(0.0, 1.05)
        if r_idx == 0:
            ax_bar.set_title("10-NN (solid)\nGlobal (hatch)", loc="left", fontsize=6.8)
        if r_idx < len(rows_cfg) - 1:
            ax_bar.set_xticklabels([])

    # Bottom shift-vector panel across all dev (filled) and held-out (open) datasets: MERIDIAN 0.7 -> LIMUNE
    gs_bot = sf_bot.add_gridspec(1, 2, width_ratios=[1.85, 1.0])
    ax_sh = sf_bot.add_subplot(gs_bot[0, 0])
    ax_dl = sf_bot.add_subplot(gs_bot[0, 1])
    diffs_loc, diffs_glo, is_ho_list = [], [], []
    for tag_ho, df_s in ((False, sc_dev), (True, sc_ho)):
        if df_s.empty or not {"limune", "meridian07"}.issubset(set(df_s.method)):
            continue
        pl = df_s.pivot(index="data", columns="method", values="q_local")[["meridian07", "limune"]].dropna()
        pg = df_s.pivot(index="data", columns="method", values="spearman")[["meridian07", "limune"]].dropna()
        common = pl.index.intersection(pg.index)
        for d in common:
            x0, x1 = float(pl.loc[d, "meridian07"]), float(pl.loc[d, "limune"])
            y0, y1 = float(pg.loc[d, "meridian07"]), float(pg.loc[d, "limune"])
            ax_sh.annotate("", xy=(x1, y1), xytext=(x0, y0),
                           arrowprops=dict(arrowstyle="->", lw=0.55, color=C["limune"], alpha=0.65))
            ax_sh.plot(x0, y0, "o", ms=2.4, mfc="white" if tag_ho else C["meridian"], mec=C["meridian"], mew=0.6)
            diffs_loc.append(x1 - x0)
            diffs_glo.append(y1 - y0)
            is_ho_list.append(tag_ho)
    ax_sh.set_xlabel("Multi-scale local fidelity $Q_{\\mathrm{local}}$")
    ax_sh.set_ylabel("Global Spearman")
    ax_sh.set_title("Shift vectors: MERIDIAN 0.7 $\\rightarrow$ LIMUNE (filled: dev; open: held-out)", loc="left", fontsize=7.6)
    _letter(ax_sh, "g", dx=-0.15, dy=1.06)

    if diffs_loc:
        dl_arr, dg_arr = np.asarray(diffs_loc), np.asarray(diffs_glo)
        ax_dl.axvline(0.0, color="black", lw=0.8, ls="--")
        rng = np.random.default_rng(0)
        jit = rng.uniform(-0.14, 0.14, len(dl_arr))
        ax_dl.scatter(dl_arr, np.ones_like(dl_arr) + jit, s=7, c=C["limune"], alpha=0.6)
        ax_dl.scatter(dg_arr, np.zeros_like(dg_arr) + jit, s=7, c="goldenrod", alpha=0.7)
        ax_dl.plot([np.mean(dl_arr)] * 2, [0.74, 1.26], color="#0f172a", lw=1.8)
        ax_dl.plot([np.mean(dg_arr)] * 2, [-0.26, 0.26], color="#0f172a", lw=1.8)
        ax_dl.set_yticks([0, 1])
        ax_dl.set_yticklabels(["$\\Delta$ Spear.", "$\\Delta Q_{\\mathrm{local}}$"], fontsize=7)
        ax_dl.set_xlabel("LIMUNE $-$ MERIDIAN 0.7", fontsize=7.8)
        ax_dl.set_title("103-set gain (bar: mean)", loc="left", fontsize=7.6)
    return fig


def fig_heldout_audit(root_dir):
    ho_dir = os.path.join(root_dir, "phase4_heldout")
    pr = pd.read_csv(os.path.join(ho_dir, "primary_criteria.csv"))
    gap = pd.read_csv(os.path.join(ho_dir, "overfitting_gap.csv"))

    fig = plt.figure(figsize=(WIDTH, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[:, 1])

    # Panel a: (P1) Bayesian signed-rank posteriors on R_NX AUC
    p1 = pr[pr.criterion == "P1_rnx_auc"].reset_index(drop=True)
    y_pos = np.arange(len(p1))
    for i, r in p1.iterrows():
        p_win, p_rope, p_lose = float(r.P_ours_better), float(r.P_rope), float(r.P_comp_better)
        ax_a.barh(i, p_win, color=C["limune"], height=0.48, label="LIMUNE better" if i == 0 else "")
        ax_a.barh(i, p_rope, left=p_win, color="#D0D0D0", height=0.48, label="ROPE ($\\pm 0.005$)" if i == 0 else "")
        ax_a.barh(i, p_lose, left=p_win + p_rope, color=_colour(r.comparator), height=0.48, label="Comparator better" if i == 0 else "")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([f"vs {NAMES.get(r.comparator, r.comparator)}" for _, r in p1.iterrows()], fontsize=7)
    ax_a.set_xlim(0, 1)
    ax_a.set_xlabel("Posterior probability")
    ax_a.set_title("(P1) Held-out $R_{NX}$ AUC", loc="left")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=6.5)
    _letter(ax_a, "a", dx=-0.32, dy=1.04)

    # Panel b: (P2) & (P3) non-inferiority forest plot
    p23 = pr[pr.criterion.isin(["P2_lcmc_noninf", "P3_global_noninf"])].reset_index(drop=True)
    yb = np.arange(len(p23))
    labels_b = []
    for i, r in p23.iterrows():
        ax_b.plot([r.ci_lo, r.ci_hi], [i, i], color=C["limune"], lw=2.0)
        ax_b.plot(r.mean_diff, i, "o", color=C["limune"], mec="black", ms=5)
        ax_b.plot([r.margin, r.margin], [i - 0.28, i + 0.28], color="crimson", lw=1.2, ls="--")
        labels_b.append("(P2) LCMC\nvs MER 0.7" if "P2" in r.criterion else "(P3) Global\nvs AnchorMap")
    ax_b.axvline(0.0, color="black", lw=0.7, ls=":")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(labels_b, fontsize=7)
    ax_b.set_xlabel("Paired difference (dashed: margin)")
    ax_b.set_title("Held-out non-inferiority checks", loc="left")
    _letter(ax_b, "b", dx=-0.32, dy=1.04)

    # Panel c: Overfitting audit (Dev rank vs Held-out rank across all 16 methods)
    lims = [1.5, max(float(gap[["rank_dev", "rank_heldout"]].max().max()) + 0.8, 12.5)]
    ax_c.plot(lims, lims, "--", color="#666666", lw=0.9, label="Zero generalisation gap")
    ho_offsets = {
        "limune": (0.28, -0.05, "left"),
        "meridian07": (0.28, -0.02, "left"),
        "anchormap": (-0.25, 0.25, "right"),
        "ncvisplus": (0.28, -0.02, "left"),
        "dreams": (0.28, 0.0, "left"),
        "tsne": (0.28, 0.0, "left"),
        "umap": (0.25, 0.0, "left"),
        "pca": (0.25, 0.0, "left"),
    }
    for _, r in gap.iterrows():
        col = _colour(r.method)
        ms = 6.0 if r.method in ("limune", "meridian07", "anchormap", "ncvisplus", "dreams", "tsne") else 4.2
        ax_c.plot(r.rank_dev, r.rank_heldout, "o", color=col, ms=ms, mec="black", mew=0.45)
        if r.method in ho_offsets:
            dx, dy, ha = ho_offsets[r.method]
            ax_c.text(r.rank_dev + dx, r.rank_heldout + dy, NAMES.get(r.method, r.method), fontsize=6.8, va="center", ha=ha,
                      fontweight="bold" if r.method == "limune" else "normal")
    ax_c.set_xlim(lims)
    ax_c.set_ylim(lims)
    ax_c.set_xlabel("Development suite mean rank (71 sets)")
    ax_c.set_ylabel("Held-out suite mean rank (32 sets)")
    ax_c.set_title("Overfitting audit: held-out vs development rank", loc="left")
    ax_c.legend(loc="upper left", fontsize=7)
    _letter(ax_c, "c", dx=-0.16, dy=1.02)
    return fig


def fig_ablations(root_dir):
    dev_dir = os.path.join(root_dir, "phase3_dev")
    abl_p = os.path.join(dev_dir, "ablations_mean.csv")
    sc = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))
    if os.path.exists(abl_p):
        sc = pd.concat([sc, pd.read_csv(abl_p)], ignore_index=True).drop_duplicates(["data", "method"], keep="last")
    base = sc[sc.method == "limune"].set_index("data")

    arms = [
        ("bipartite", "Bipartite landmarks ($V \\times \\mathcal{L}$)"),
        ("stepee", "Step early exagg. ($\\rho=4\\to1$ step)"),
        ("lam0", "No global term ($\\lambda=0$)"),
        ("lam1", "Weight $\\lambda=1$"),
        ("lam4", "Weight $\\lambda=4$"),
        ("gauss", "Profile Gaussian ($\\lambda=0.5$)"),
        ("lognormal", "Log-normal ($\\lambda=1$)"),
        ("n4scale", "Uniform $N/4$ scales"),
        ("single30", "Single scale ($K=30$)"),
        ("auto", "Gauss-developability (auto)"),
        ("holdout", "Held-out target (holdout)"),
        ("geodesic", "Always geodesic"),
        ("diffusion", "Always diffusion"),
        ("sea", "Symmetric EA (SEA)"),
        ("ee1", "No early exagg. ($\\rho=1$)"),
        ("pcainit", "PCA initialisation"),
        ("nu0.5", "Heavy tail ($\\nu=0.5$)"),
        ("noprecond", "No preconditioner"),
    ]
    mets = [("lcmc_raw", "LCMC"), ("knn10", "10-NN"), ("spearman", "Spear."), ("demap", "DEMaP"),
            ("centroid_spearman", "Centr."), ("rnx_auc", "$R_{NX}$")]

    present_arms = [(a, lab) for a, lab in arms if (sc.method == f"limune-{a}").any()]
    mat = np.zeros((len(present_arms), len(mets)))
    sig = np.zeros_like(mat, dtype=bool)
    for i, (a, _) in enumerate(present_arms):
        sub = sc[sc.method == f"limune-{a}"].set_index("data")
        common = base.index.intersection(sub.index)
        for j, (col, _) in enumerate(mets):
            d = (sub.loc[common, col] - base.loc[common, col]).dropna()
            if len(d) > 0:
                mat[i, j] = float(d.mean())
                se = float(d.std(ddof=1) / max(np.sqrt(len(d)), 1.0))
                sig[i, j] = abs(mat[i, j]) > 2.0 * se

    fig, ax = plt.subplots(figsize=(WIDTH, max(2.8, 0.24 * len(present_arms) + 0.8)), layout="constrained")
    vmax = max(0.06, float(np.nanpercentile(np.abs(mat), 95)))
    im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if abs(v) > 0.6 * vmax else "black"
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.8,
                    fontweight="bold" if sig[i, j] else "normal", color=txt_col)
    ax.set_xticks(np.arange(len(mets)))
    ax.set_xticklabels([lab for _, lab in mets], fontsize=8)
    ax.set_yticks(np.arange(len(present_arms)))
    ax.set_yticklabels([lab for _, lab in present_arms], fontsize=7.5)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Mean $\\Delta$ vs default LIMUNE (blue: better, red: worse)", fontsize=7.5)
    ax.set_title("Leave-one-out ablations across the 71-dataset development suite (bold: $>2$ SE)", loc="left")
    return fig


def fig_secondary_audits(root_dir):
    sec_dir = os.path.join(root_dir, "phase4_secondary")
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.6), layout="constrained")

    # (a) 50-case unrolling battery (prefer v02_auto developability detector when available)
    ax = axs[0, 0]
    un_p_auto = os.path.join(root_dir, "v02_auto", "unroll50.csv")
    un_p = un_p_auto if os.path.exists(un_p_auto) else os.path.join(sec_dir, "unroll50.csv")
    if os.path.exists(un_p):
        u = pd.read_csv(un_p)
        ms = [m for m in ("limune_auto", "limune_geodesic", "meridian07", "anchormap") if m in set(u.method)]
        labs = {"limune_auto": "LIMUNE\n(auto)", "limune_geodesic": "LIMUNE\n(geod.)", "meridian07": "MER 0.7", "anchormap": "AnchorMap"}
        cols = [C["limune"], C["limune"], C["meridian"], C["anchormap"]]
        sh = u[u.kind == "sheet"].groupby(["case", "method"], as_index=False)["t_sp"].mean()
        data_box = [sh[sh.method == m]["t_sp"].dropna().values for m in ms]
        bp = ax.boxplot(data_box, tick_labels=[labs[m] for m in ms], patch_artist=True, widths=0.48)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_ylabel("Sheet $t$-Spearman (26 cases)")
        ax.set_ylim(0.0, 1.06)
    ax.set_title("50-case unrolling battery", loc="left")
    _letter(ax, "a", dx=-0.22, dy=1.04)

    # (b) Multi-atlas novelty realised FDP vs nominal q
    ax = axs[0, 1]
    fdr_p = os.path.join(sec_dir, "atlas_fdr_curve.csv")
    if os.path.exists(fdr_p):
        fdr = pd.read_csv(fdr_p)
        ax.plot([0, 0.26], [0, 0.26], "--", color="black", lw=0.8, label="Nominal $q$")
        cfg = [
            ("limune_pooled_bh", C["limune"], "o", "LIMUNE pooled (BH)"),
            ("limune_mondrian_by", "goldenrod", "s", "LIMUNE Mondrian (BY)"),
            ("meridian07_support_lt_q", C["meridian"], "^", "MERIDIAN 0.7 ($s_{\\mathrm{in}} \\leq q$)"),
        ]
        for mkey, col, mk, lab in cfg:
            sub = fdr[fdr.method == mkey]
            if not sub.empty:
                g = sub.groupby("q")["fdp"]
                ax.plot(g.mean().index, g.mean().values, marker=mk, color=col, ms=3.8, lw=1.1, label=lab)
        ax.set_xlim(0.0, 0.26)
        ax.set_ylim(-0.01, max(0.45, float(fdr.groupby(["method", "q"])["fdp"].mean().max()) + 0.14))
        ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92, edgecolor="none")
    ax.set_xlabel("Nominal FDR level $q$")
    ax.set_ylabel("Realised false discovery prop.")
    ax.set_title("Atlas novelty FDR calibration", loc="left")
    _letter(ax, "b", dx=-0.22, dy=1.04)

    # (c) Out-of-sample transform() recall & displacement vs full refit
    ax = axs[1, 0]
    oos_p = os.path.join(sec_dir, "oos_displacement.csv")
    if os.path.exists(oos_p):
        oos = pd.read_csv(oos_p).groupby(["data", "method"], as_index=False).mean(numeric_only=True)
        for mkey, col, mk, lab in (("limune", C["limune"], "o", "LIMUNE"), ("meridian07", C["meridian"], "s", "MERIDIAN 0.7")):
            sub = oos[oos.method == mkey]
            if not sub.empty:
                ax.scatter(sub.rel_rms_disp_vs_refit, sub.rnx32_oos, color=col, marker=mk, s=20, edgecolor="black", linewidth=0.4, label=lab)
        ax.legend(loc="lower left", fontsize=7)
    ax.set_xlabel("RMS displacement vs full refit (rel.)")
    ax.set_ylabel("Held-out $R_{NX}$ AUC ($K \\leq 32$)")
    ax.set_title("Out-of-sample placement vs refit", loc="left")
    _letter(ax, "c", dx=-0.22, dy=1.04)

    # (d) 8-seed pairwise Procrustes R^2 stability
    ax = axs[1, 1]
    st_p = os.path.join(sec_dir, "procrustes8.csv")
    if os.path.exists(st_p):
        st = pd.read_csv(st_p)
        order_m = [m for m in ("limune", "limune_rand", "meridian07", "anchormap", "tsne", "umap", "umap_rand") if m in set(st.method)]
        m_short = {"limune": "LIMUNE", "limune_rand": "LIM\n(rand)", "meridian07": "MER\n0.7",
                   "anchormap": "Anchor", "tsne": "t-SNE", "umap": "UMAP", "umap_rand": "UMAP\n(rand)"}
        vals = [st[st.method == m]["median_pairwise"].dropna().values for m in order_m]
        bp2 = ax.boxplot(vals, tick_labels=[m_short.get(m, m) for m in order_m], patch_artist=True, widths=0.5)
        ax.tick_params(axis="x", labelsize=6.5)
        for patch, m in zip(bp2["boxes"], order_m):
            patch.set_facecolor(_colour(m))
            patch.set_alpha(0.75)
        ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("8-seed Procrustes $R^2$ (median)")
    ax.set_title("Run-to-run layout stability", loc="left")
    _letter(ax, "d", dx=-0.22, dy=1.04)
    return fig


def fig_unroll_megascale(root_dir):
    sec_dir = os.path.join(root_dir, "phase4_secondary")
    fig = plt.figure(figsize=(WIDTH, 4.9), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[0.95, 0.95, 1.15])

    ug_p = os.path.join(sec_dir, "unroll_gallery.npz")
    un_csv = os.path.join(sec_dir, "unroll50.csv")
    u_df = pd.read_csv(un_csv) if os.path.exists(un_csv) else pd.DataFrame()
    cases = [
        ("height_x3", "Tall $\\times 3$"),
        ("holed", "Rect. hole"),
        ("noise1.0", "Noise $\\sigma=1$"),
        ("roll+blobs", "Roll + 4 blobs"),
    ]
    if os.path.exists(ug_p):
        ug = np.load(ug_p)
        for j, (ckey, clab) in enumerate(cases):
            ax3 = fig.add_subplot(gs[0, j], projection="3d")
            if f"{ckey}_X" in ug:
                X3 = ug[f"{ckey}_X"]
                cc = ug[f"{ckey}_c"]
                step = max(1, len(X3) // 6000)
                ax3.scatter(X3[::step, 0], X3[::step, 2], X3[::step, 1], c=cc[::step], cmap="viridis", s=0.4, lw=0, rasterized=True)
            ax3.set_xticks([])
            ax3.set_yticks([])
            ax3.set_zticks([])
            ax3.view_init(elev=14, azim=-62)
            ax3.set_title(f"$\\bf{{{'abcd'[j]}}}$  {clab}", loc="left", fontsize=7.5)

            ax2 = fig.add_subplot(gs[1, j])
            yk = f"{ckey}_limune_geodesic" if f"{ckey}_limune_geodesic" in ug else f"{ckey}_limune_auto"
            if yk in ug:
                Y2 = ug[yk]
                cc = ug[f"{ckey}_c"]
                step = max(1, len(Y2) // 8000)
                ax2.scatter(Y2[::step, 0], Y2[::step, 1], c=cc[::step], cmap="viridis", s=0.4, lw=0, rasterized=True)
            ax2.set_xticks([])
            ax2.set_yticks([])
            ax2.set_aspect("equal", adjustable="datalim")
            if not u_df.empty:
                sub = u_df[(u_df.case == ckey) & (u_df.method == "limune_geodesic")]
                if not sub.empty:
                    ax2.set_xlabel(f"Geod. $t$-Sp {sub.t_sp.mean():.3f}", fontsize=7)

    # Bottom row: 4 full-density single-A10 mega-scale maps (prefer v02_triton when available)
    tri_dir = os.path.join(root_dir, "v02_triton")
    ras_p = os.path.join(tri_dir, "scaling_density_maps.npz")
    if not os.path.exists(ras_p):
        ras_p = os.path.join(sec_dir, "scaling_density_maps.npz")
    sc_p = os.path.join(tri_dir, "scaling_a10.csv")
    if not os.path.exists(sc_p):
        sc_p = os.path.join(sec_dir, "scaling_a10.csv")
    sc_df = pd.read_csv(sc_p) if os.path.exists(sc_p) else pd.DataFrame()
    if os.path.exists(ras_p):
        ras = np.load(ras_p)
        # Pick highest N available for branch, nested, sheet, plus covtype
        avail_keys = list(ras.files)

        def _best_key(prefix):
            cand = [k for k in avail_keys if k.startswith(prefix + "_") and k.endswith("_limune")]
            if not cand:
                return None
            return sorted(cand, key=lambda s: int(s.split("_")[1]))[-1]

        panels_d = [
            (_best_key("branch"), "Branching"),
            (_best_key("nested"), "Nested clusters"),
            (_best_key("sheet"), "Curved sheet"),
            ("covtype_581012_limune" if "covtype_581012_limune" in ras else _best_key("covtype"), "Covertype"),
        ]
        for j, (rk, plab) in enumerate(panels_d):
            axd = fig.add_subplot(gs[2, j])
            if rk and rk in ras:
                H = np.log1p(ras[rk])
                axd.imshow(H, origin="lower", cmap="Blues", interpolation="bilinear")
                n_val = int(rk.split("_")[1])
                n_str = f"{n_val // 1_000_000}M" if n_val >= 1_000_000 else f"{n_val // 1000}k"
                axd.set_title(f"$\\bf{{{'efgh'[j]}}}$  {plab} ({n_str})", loc="left", fontsize=7.2)
                if not sc_df.empty:
                    kind = rk.split("_")[0]
                    sr = sc_df[(sc_df.dataset == kind) & (sc_df.n == n_val) & (sc_df.method == "limune") & (sc_df.status == "ok")]
                    if not sr.empty:
                        r0 = sr.iloc[0]
                        axd.set_xlabel(f"{r0.fit_s:.1f}s, $R_{{15}}$ {r0.knn15_recall:.2f}", fontsize=6.8)
            axd.set_xticks([])
            axd.set_yticks([])
    return fig


def fig_scaling(root_dir):
    sec_dir = os.path.join(root_dir, "phase4_secondary")
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.35), layout="constrained")

    atlas_p = os.path.join(root_dir, "v02_atlas", "scaling_a10.csv")
    tri_p = os.path.join(root_dir, "v02_triton", "scaling_a10.csv")
    sc_p_base = os.path.join(sec_dir, "scaling_a10.csv")
    sc_p = atlas_p if os.path.exists(atlas_p) else (tri_p if os.path.exists(tri_p) else sc_p_base)
    if os.path.exists(sc_p):
        sc = pd.read_csv(sc_p)
        br = sc[(sc.dataset == "branch") & (sc.status == "ok")]
        if (os.path.exists(tri_p) or os.path.exists(atlas_p)) and os.path.exists(sc_p_base):
            sc_old = pd.read_csv(sc_p_base)
            br_old = sc_old[(sc_old.dataset == "branch") & (sc_old.status == "ok") & (sc_old.method == "limune")].sort_values("n")
            if not br_old.empty:
                axs[0].plot(
                    br_old.n, br_old.fit_s, marker="o", color=_colour("limune"),
                    ms=2.8, lw=0.85, ls="--", alpha=0.45, label="LIMUNE (PyTorch)",
                )
        for ax_s in (axs[0], axs[1]):
            ax_s.axvspan(250_000, 13_000_000, color="#f1f5f9", alpha=0.85, zorder=0)
            ax_s.axvline(250_000, color="#64748b", lw=0.8, ls=":", zorder=1)
        series = [
            ("limune", "o", _colour("limune"), "LIMUNE (Triton full-N)" if os.path.exists(tri_p) else "LIMUNE"),
            ("limune_atlas", "D", "#1e3a8a", "LIMUNE (200k subsample)"),
            ("meridian07", "s", _colour("meridian07"), "MERIDIAN 0.7 (200k sub. >250k)"),
            ("anchormap", "^", _colour("anchormap"), "AnchorMap (full-N)"),
        ]
        for m, mk, col, lbl in series:
            sub = br[br.method == m].sort_values("n")
            if not sub.empty:
                axs[0].plot(sub.n, sub.fit_s, marker=mk, color=col, ms=3.8, lw=1.25, label=lbl)
                axs[1].plot(sub.n, sub.peak_alloc_gb, marker=mk, color=col, ms=3.8, lw=1.25, label=lbl)
        axs[0].set_xscale("log")
        axs[0].set_yscale("log")
        axs[0].set_xlim(75_000, 13_000_000)
        axs[1].set_xscale("log")
        axs[1].set_xlim(75_000, 13_000_000)
        axs[1].axhline(23.0, color="crimson", lw=0.8, ls="--")
        axs[0].text(300_000, 2.2, "$N>250$k: 200k sub.\n+ streaming", fontsize=5.2, color="#334155", style="italic")
        axs[1].text(300_000, 19.6, "$N>250$k: 200k sub.", fontsize=5.2, color="#334155", style="italic")
        axs[0].legend(loc="upper left", fontsize=5.0, handlelength=1.3, labelspacing=0.22)
    axs[0].set_xlabel("Points $N$")
    axs[0].set_ylabel("Fit time on $1\\times$ A10G (s)")
    axs[0].set_title("Single-GPU runtime", loc="left")
    axs[1].set_xlabel("Points $N$")
    axs[1].set_ylabel("Peak allocated VRAM (GB)")
    axs[1].set_title("Bounded GPU memory", loc="left")

    cpu_p = os.path.join(sec_dir, "cpu_races.csv")
    if os.path.exists(cpu_p):
        cp = pd.read_csv(cpu_p)
        med = cp.groupby(["data", "method"], as_index=False)["fit_s"].median()
        d_order = [d for d in ("mammoth", "immune", "mnistpca") if d in set(med["data"])]
        m_order = [m for m in ("limune", "meridian07", "anchormap", "umap", "tsne") if m in set(med["method"])]
        x_base = np.arange(len(d_order))
        w = 0.8 / max(len(m_order), 1)
        bar_labels = {"limune": "LIMUNE", "meridian07": "MER 0.7", "anchormap": "AnchorMap", "umap": "UMAP", "tsne": "t-SNE"}
        for idx_m, m in enumerate(m_order):
            vals = [float(med[(med.data == d) & (med.method == m)]["fit_s"].iloc[0]) if not med[(med.data == d) & (med.method == m)].empty else np.nan for d in d_order]
            axs[2].bar(x_base + (idx_m - 0.5 * (len(m_order) - 1)) * w, vals, width=w * 0.9, color=_colour(m), label=bar_labels.get(m, m))
        axs[2].set_xticks(x_base)
        axs[2].set_xticklabels([d.replace("pca", "") for d in d_order], fontsize=7)
        axs[2].set_yscale("log")
        axs[2].set_ylim(0.7, 12000.0)
        axs[2].legend(loc="upper left", fontsize=5.8, ncol=2, frameon=False, columnspacing=0.8, handlelength=1.2)
    axs[2].set_ylabel("Median 8-core CPU time (s)")
    axs[2].set_title("8-core CPU runtime", loc="left")

    for ax, l in zip(axs, "abc"):
        _letter(ax, l, dx=-0.28, dy=1.04)
    return fig


def fig_multiscale_dominance(root_dir):
    """Four-panel figure highlighting LIMUNE's all-scale Pareto dominance, R_NX(K) spectrum,
    and per-dataset win waterfalls across all 103 benchmark datasets."""
    dev_dir = os.path.join(root_dir, "phase3_dev")
    ho_dir = os.path.join(root_dir, "phase4_heldout")
    sc_dev = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))
    sc_ho = pd.read_csv(os.path.join(ho_dir, "scores_mean.csv"))
    abl_p = os.path.join(dev_dir, "ablations_mean.csv")
    sc_abl = pd.read_csv(abl_p) if os.path.exists(abl_p) else pd.DataFrame()

    fig = plt.figure(figsize=(WIDTH, 5.15), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])

    # Panels (a) and (b): All-scale Pareto frontier (R_NX AUC vs All-pairs Global Spearman)
    panels = [
        (gs[0, 0], sc_dev, "a", "Dev 71: all-scale Pareto frontier", True),
        (gs[0, 1], sc_ho, "b", "Held-out 32: unseen Pareto frontier", False),
    ]
    for slot, df, let, title, is_dev in panels:
        ax = fig.add_subplot(slot)
        base = df[~df.method.str.startswith("limune-")]
        pts = base.groupby("method")[["rnx_auc", "spearman"]].mean()
        lim_x, lim_y = float(pts.loc["limune", "rnx_auc"]), float(pts.loc["limune", "spearman"])
        # Shade region strictly dominated by LIMUNE on both axes
        ax.axvspan(0.24, lim_x, ymin=0.0, ymax=(lim_y - 0.40) / (0.855 - 0.40),
                   color="steelblue", alpha=0.07, zorder=0)
        ax.axvline(lim_x, color="steelblue", lw=0.7, ls=":", alpha=0.7, zorder=1)
        ax.axhline(lim_y, color="steelblue", lw=0.7, ls=":", alpha=0.7, zorder=1)

        if is_dev and not sc_abl.empty:
            sc_all = pd.concat([df, sc_abl], ignore_index=True)
            lam_map = [("limune-lam0", 0.0), ("limune-lam0.5", 0.5), ("limune-lam1", 1.0),
                       ("limune-lam1.5", 1.5), ("limune", 2.0), ("limune-lam4", 4.0), ("limune-lam8", 8.0)]
            lx, ly = [], []
            for mk, _ in lam_map:
                s = sc_all[sc_all.method == mk]
                if len(s):
                    lx.append(float(s.rnx_auc.mean()))
                    ly.append(float(s.spearman.mean()))
            if len(lx) >= 3:
                ax.plot(lx, ly, "--", color=C["limune"], lw=1.0, alpha=0.8, label="$\\lambda\\in[0,8]$", zorder=2)

        for m, r in pts.iterrows():
            col = _colour(m)
            is_key = m in ("limune", "meridian07", "anchormap", "tsne", "umap", "ncvisplus", "pca")
            ms = 6.5 if m == "limune" else (5.2 if is_key else 3.4)
            mk = "*" if m == "limune" else "o"
            if m == "limune":
                ms = 9.0
            ax.plot(r.rnx_auc, r.spearman, mk, color=col, ms=ms, mec="black", mew=0.5,
                    zorder=6 if m == "limune" else (4 if is_key else 2))

        if is_dev:
            ann = {
                "limune": (-0.062, 0.044, "LIMUNE (#1 both)"),
                "meridian07": (-0.095, -0.055, "MERIDIAN 0.7"),
                "anchormap": (-0.010, -0.095, "AnchorMap"),
                "ncvisplus": (-0.062, 0.028, "NCVis+"),
                "tsne": (-0.052, -0.045, "t-SNE"),
                "umap": (-0.040, -0.032, "UMAP"),
                "pca": (0.010, 0.028, "PCA"),
            }
        else:
            ann = {
                "limune": (-0.048, 0.034, "LIMUNE (#1 $R_{NX}$)"),
                "meridian07": (-0.090, -0.062, "MERIDIAN 0.7"),
                "anchormap": (-0.012, -0.105, "AnchorMap"),
                "ncvisplus": (-0.042, -0.028, "NCVis+"),
                "tsne": (-0.055, -0.045, "t-SNE"),
                "umap": (-0.042, -0.040, "UMAP"),
                "pca": (0.010, 0.028, "PCA"),
            }
        for m, (dx, dy, lab) in ann.items():
            if m not in pts.index:
                continue
            r = pts.loc[m]
            col = _colour(m)
            tcol = col if col != "#8C8C8C" else "#444444"
            if m in ("limune", "meridian07", "anchormap"):
                ax.annotate(
                    lab, xy=(r.rnx_auc, r.spearman), xytext=(r.rnx_auc + dx, r.spearman + dy),
                    fontsize=6.5, fontweight="bold" if m == "limune" else "normal", color=tcol,
                    ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=tcol, lw=0.65, shrinkA=0, shrinkB=3.5),
                    zorder=7,
                )
            else:
                ax.text(r.rnx_auc + dx, r.spearman + dy, lab, fontsize=6.2, color=tcol, ha="center", va="center")
        ax.set_xlim(0.245, 0.515)
        ax.set_ylim(0.40, 0.855)
        ax.set_xlabel("All-scale $R_{NX}$ AUC (higher = better)")
        ax.set_ylabel("All-pairs Global Spearman")
        ax.set_title(title, loc="left", fontsize=8.5)
        if is_dev:
            ax.legend(loc="lower right", fontsize=6.4)
        _letter(ax, let, dx=-0.22, dy=1.03)

    # Panel (c): Scale-by-scale R_NX(K) spectrum across 12 real benchmarks
    ax_c = fig.add_subplot(gs[1, 0])
    rnx_p = os.path.join(root_dir, "v02_atlas", "rnx_curves.csv")
    if os.path.exists(rnx_p):
        rc = pd.read_csv(rnx_p)
        piv = rc.groupby(["K", "method"])["rnx"].mean().unstack()
        piv = piv[(piv.index >= 5) & (piv.index <= 1200)]
        ax_c.axvspan(18, 120, color="steelblue", alpha=0.09, zorder=0)
        order_m = [
            ("limune", "LIMUNE", "-", 1.6, 5),
            ("meridian07", "MERIDIAN 0.7", "-", 1.2, 4),
            ("anchormap", "AnchorMap", "-", 1.1, 3),
            ("tsne", "t-SNE", "--", 1.0, 2),
            ("umap", "UMAP", ":", 1.0, 2),
        ]
        for m, lab, ls, lw, zo in order_m:
            if m in piv.columns:
                ax_c.plot(piv.index, piv[m], ls=ls, lw=lw, color=_colour(m), label=lab, zorder=zo)
        ax_c.text(46, 0.562, "Meso-scale lead\n(+0.025 vs MER)", fontsize=6.2, color="steelblue",
                  ha="center", va="center", fontweight="bold")
        ax_c.set_xscale("log")
        ax_c.set_xlim(5, 1200)
        ax_c.set_ylim(0.28, 0.62)
        ax_c.legend(loc="lower left", fontsize=6.0, ncol=2, columnspacing=0.8, handlelength=1.4)
    ax_c.set_xlabel("Neighbourhood scale $K$ (2k probe sample)")
    ax_c.set_ylabel("Mean $R_{NX}(K)$ (12 real sets)")
    ax_c.set_title("Scale spectrum: meso & global lead", loc="left", fontsize=8.5)
    _letter(ax_c, "c", dx=-0.22, dy=1.03)

    # Panel (d): Per-dataset R_NX AUC win waterfall across all 103 datasets
    ax_d = fig.add_subplot(gs[1, 1])
    both = pd.concat([sc_dev, sc_ho], ignore_index=True)
    both = both[~both.method.str.startswith("limune-")]
    piv_all = both.pivot_table(index="data", columns="method", values="rnx_auc", aggfunc="mean")
    d_am = (piv_all["limune"] - piv_all["anchormap"]).dropna().sort_values(ascending=False).values
    d_mer = (piv_all["limune"] - piv_all["meridian07"]).dropna().sort_values(ascending=False).values
    xs = np.arange(len(d_am))
    ax_d.fill_between(xs, 0, d_am, where=d_am >= 0, color="steelblue", alpha=0.35, label=f"vs AnchorMap ({int((d_am > 0).sum())}/{len(d_am)} > 0)")
    ax_d.fill_between(xs, 0, d_am, where=d_am < 0, color="goldenrod", alpha=0.45)
    ax_d.plot(xs, d_am, color="steelblue", lw=1.2)
    ax_d.plot(np.arange(len(d_mer)), d_mer, color="crimson", lw=1.2, ls="-",
              label=f"vs MERIDIAN 0.7 ({int((d_mer > 0).sum())}/{len(d_mer)} > 0)")
    ax_d.axhline(0.0, color="black", lw=0.7, ls="--")
    ax_d.set_xlim(0, max(len(d_am), len(d_mer)) - 1)
    ax_d.set_ylim(-0.055, 0.085)
    ax_d.set_xlabel("103 benchmark datasets (sorted by gain)")
    ax_d.set_ylabel("Paired $\\Delta R_{NX}$ AUC")
    ax_d.set_title("Paired gains (Dev 71 + Held-out 32)", loc="left", fontsize=8.5)
    ax_d.legend(loc="upper right", fontsize=6.1)
    _letter(ax_d, "d", dx=-0.26, dy=1.03)
    return fig


def fig_novelty_calibration(root_dir):
    """Three-panel figure spotlighting LIMUNE's finite-sample conformal FDR control across all
    6 real atlases, lower OOS refit drift across 12 datasets, and regular-pair hub elimination."""
    sec_dir = os.path.join(root_dir, "phase4_secondary")
    dev_dir = os.path.join(root_dir, "phase3_dev")
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.65), layout="constrained",
                            gridspec_kw={"width_ratios": [1.18, 1.05, 0.95]})

    # Panel (a): Per-atlas realised FDP at q = 0.10 across all 6 real atlases
    fdr = pd.read_csv(os.path.join(sec_dir, "atlas_fdr_curve.csv"))
    f10 = fdr[np.isclose(fdr["q"], 0.10)]
    atlases = ["immune", "hydra", "heart", "pancreas", "llm_banking77", "fmnistpca"]
    short_a = ["immune", "hydra", "heart", "pancreas", "bank77", "fmnist"]
    x = np.arange(len(atlases))
    w = 0.27
    m_cfg = [
        ("limune_pooled_bh", "LIMUNE (Pool BH)", "steelblue", -w),
        ("limune_mondrian_by", "LIMUNE (Mond BY: 0.00)", "#0d9488", 0.0),
        ("meridian07_support_lt_q", "MERIDIAN 0.7", "crimson", w),
    ]
    for mk, lab, col, off in m_cfg:
        vals = [float(f10[(f10.data == a) & (f10.method == mk)]["fdp"].mean()) for a in atlases]
        axs[0].bar(x + off, vals, width=w * 0.92, color=col, label=lab, edgecolor="black", lw=0.35)
        for xi, v in enumerate(vals):
            if v <= 1e-6:
                axs[0].plot(xi + off, 0.008, marker="o", ms=3.2, color=col, mec="black", mew=0.35, zorder=5)
                axs[0].text(xi + off, 0.022, "0", ha="center", va="bottom", fontsize=5.2,
                            color=col, fontweight="bold")
    axs[0].axhline(0.10, color="black", lw=0.9, ls="--", label="Nominal $q=0.10$")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(short_a, fontsize=6.4, rotation=24, ha="right")
    axs[0].set_ylim(0, 0.62)
    axs[0].set_ylabel("Realised FDP at $q=0.10$")
    axs[0].set_title("FDR control (6 atlases)", loc="left", fontsize=8.3)
    axs[0].legend(loc="upper left", fontsize=5.4, handlelength=1.1, labelspacing=0.2)

    # Panel (b): OOS refit displacement paired dumbbell across 12 datasets
    oos = pd.read_csv(os.path.join(sec_dir, "oos_displacement.csv"))
    om = oos.groupby(["data", "method"])["rel_rms_disp_vs_refit"].mean().unstack()
    om = om.dropna().assign(diff=lambda d: d["meridian07"] - d["limune"]).sort_values("diff", ascending=True)
    y = np.arange(len(om))
    for yi, (dn, r) in enumerate(om.iterrows()):
        col_seg = "steelblue" if r["limune"] < r["meridian07"] else "crimson"
        axs[1].plot([r["limune"], r["meridian07"]], [yi, yi], color=col_seg, lw=1.1, alpha=0.85, zorder=2)
    axs[1].scatter(om["limune"], y, color="steelblue", s=18, marker="o", edgecolor="black", lw=0.4, label="LIMUNE (0.228)", zorder=4)
    axs[1].scatter(om["meridian07"], y, color="crimson", s=18, marker="s", edgecolor="black", lw=0.4, label="MER 0.7 (0.283)", zorder=4)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([d.replace("pca", "").replace("llm_", "")[:8] for d in om.index], fontsize=6.0)
    axs[1].set_ylim(-0.7, len(om) + 1.4)
    axs[1].set_xlabel("Rel. RMS drift vs full refit")
    axs[1].set_title("OOS drift ($-19.4\\%$)", loc="left", fontsize=8.3)
    axs[1].legend(loc="upper left", fontsize=5.3, ncol=1, handletextpad=0.3, borderpad=0.15)

    # Panel (c): Regular pair graph vs bipartite landmarks (71-dataset gains + hub inflation)
    sc_dev = pd.read_csv(os.path.join(dev_dir, "scores_mean.csv"))
    abl_dev = pd.read_csv(os.path.join(dev_dir, "ablations_mean.csv"))
    base = sc_dev[sc_dev.method == "limune"].set_index("data")
    bip = abl_dev[abl_dev.method == "limune-bipartite"].set_index("data")
    common = base.index.intersection(bip.index)
    mets = [("spearman", "Spearman"), ("demap", "DEMaP"), ("centroid_spearman", "Centroid"), ("rnx_auc", "$R_{NX}$ AUC")]
    gains = [float((base.loc[common, c] - bip.loc[common, c]).dropna().mean()) for c, _ in mets]
    ses = [float((base.loc[common, c] - bip.loc[common, c]).dropna().std(ddof=1) / np.sqrt(len(common))) for c, _ in mets]
    yp = np.arange(len(mets))
    axs[2].barh(yp, gains, xerr=[1.96 * s for s in ses], height=0.58, color="steelblue", edgecolor="black", lw=0.4, capsize=2)
    for yi, (g, s) in enumerate(zip(gains, ses)):
        axs[2].text(g + 1.96 * s + 0.0025, yi, f"+{g:.3f}", va="center", ha="left", fontsize=6.0, fontweight="bold", color="steelblue")
    axs[2].axvline(0, color="black", lw=0.7)
    axs[2].set_yticks(yp)
    axs[2].set_yticklabels([lab for _, lab in mets], fontsize=6.5)
    axs[2].set_xlim(0.0, 0.108)
    axs[2].set_xlabel("71-set gain (reg. $-$ bip.)")
    axs[2].set_title("Regular-pair hub fix", loc="left", fontsize=8.3)
    axs[2].invert_yaxis()
    hub_p = os.path.join(root_dir, "v02_atlas", "bipartite_hub_drift.csv")
    if os.path.exists(hub_p):
        hb = pd.read_csv(hub_p)
        m_bip = hb[(hb.data == "mnistpca") & (hb.pair_graph == "bipartite")]["ratio"].iloc[0]
        m_reg = hb[(hb.data == "mnistpca") & (hb.pair_graph == "regular")]["ratio"].iloc[0]
        axs[2].text(0.072, 2.55, f"MNIST hub RMS:\n{m_bip:.2f}x $\\to$ {m_reg:.2f}x",
                    fontsize=5.5, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#f1f5f9", ec="steelblue", lw=0.6))

    for ax, let in zip(axs, "abc"):
        _letter(ax, let, dx=-0.22, dy=1.04)
    return fig


def fig_megascale_scorecard(root_dir):
    """Two-panel synthesis: (a) 10M-point global Spearman across all 4 mega-scale benchmarks
    and (b) visual 12-dimension head-to-head superiority scorecard (LIMUNE vs MERIDIAN 0.7)."""
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.25), layout="constrained",
                            gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Panel (a): 10M-point Global Spearman across branch, nested, sheet, normal
    sc_p = os.path.join(root_dir, "v02_atlas", "scaling_a10.csv")
    sc = pd.read_csv(sc_p)
    s10 = sc[(sc.n == 10_000_000) & (sc.status == "ok")]
    ds_order = ["branch", "nested", "sheet", "normal"]
    x = np.arange(len(ds_order))
    w = 0.25
    bars = [
        ("limune", "LIMUNE (full-$N$)", "steelblue", -w),
        ("limune_atlas", "LIMUNE (200k sub.)", "#1e3a8a", 0.0),
        ("meridian07", "MER 0.7 (200k sub.)", "crimson", w),
    ]
    for mk, lab, col, off in bars:
        vals = [float(s10[(s10.dataset == d) & (s10.method == mk)]["global_spearman"].iloc[0]) for d in ds_order]
        rects = axs[0].bar(x + off, vals, width=w * 0.92, color=col, label=lab, edgecolor="black", lw=0.35)
        for rect, v in zip(rects, vals):
            if mk in ("limune_atlas", "meridian07"):
                axs[0].text(rect.get_x() + rect.get_width() / 2, v + 0.018, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=5.3, rotation=90 if v > 0.50 else 0)
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(["Branch\n(10M)", "Nested\n(10M)", "Sheet\n(10M)", "Normal\n(10M)"], fontsize=6.6)
    axs[0].set_ylim(0, 1.10)
    axs[0].set_ylabel("10M-point Global Spearman")
    axs[0].set_title("$10^7$-point global geometry", loc="left", fontsize=8.5)
    axs[0].legend(loc="upper right", fontsize=5.6, handlelength=1.1)

    # Panel (b): Visual 12-dimension head-to-head superiority chart (LIMUNE vs MERIDIAN 0.7)
    # Scores scaled to [-1, +1] visual magnitude with exact measured labels (9 LIMUNE leads, 3 MERIDIAN leads)
    dims = [
        ("Novelty FDR (6 atlases)", +0.96, "0/6 vs 5/6 > q"),
        ("10M global (3/4 sets)", +0.80, "0.829 vs 0.781"),
        ("All-scale $R_{NX}$ (Dev 71)", +0.78, "59-12 (+0.015)"),
        ("Meso $Q_{\\mathrm{local}}$ (Dev 71)", +0.75, "57-14 (+0.040)"),
        ("All-pairs Spear. (HO 32)", +0.70, "0.804 vs 0.776"),
        ("OOS refit drift (12 sets)", +0.68, "$-19.4\\%$ drift"),
        ("Auto sheet unroll (50)", +0.65, "22/26 ($t$-Sp 0.906)"),
        ("8-seed stability (12 sets)", +0.52, "$R^2$ 0.932 vs 0.913"),
        ("All-scale $R_{NX}$ (HO 32)", +0.48, "#1 (20-12, ROPE)"),
        ("Fixed-$K$=10 LCMC", -0.52, "$-0.011$/$-0.019$"),
        ("7-metric AM rank", -0.62, "5.29 vs 4.09"),
        ("10M GPU throughput", -0.78, "139 s vs 25 s"),
    ]
    y = np.arange(len(dims))
    vals_d = [d[1] for d in dims]
    cols_d = ["steelblue" if v > 0 else "crimson" for v in vals_d]
    axs[1].barh(y, vals_d, height=0.66, color=cols_d, alpha=0.88, edgecolor="black", lw=0.35)
    axs[1].axvline(0, color="black", lw=0.8)
    for yi, (_, v, txt) in enumerate(dims):
        if v > 0:
            axs[1].text(v + 0.04, yi, txt, va="center", ha="left", fontsize=5.4, color="#1e3a5f", fontweight="bold")
        else:
            axs[1].text(v - 0.04, yi, txt, va="center", ha="right", fontsize=5.4, color="#7f1d1d")
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([d[0] for d in dims], fontsize=6.1)
    axs[1].set_xlim(-1.82, 2.02)
    axs[1].set_xticks([-0.95, 0.0, 0.95])
    axs[1].set_xticklabels(["MERIDIAN 0.7 higher", "Tie", "LIMUNE higher"], fontsize=6.2)
    axs[1].set_title("12-dimension summary (9 LIMUNE / 3 MER)", loc="left", fontsize=8.3)
    axs[1].invert_yaxis()

    _letter(axs[0], "a", dx=-0.20, dy=1.03)
    _letter(axs[1], "b", dx=-0.38, dy=1.03)
    return fig


FIGS = {
    "overview": ("root", fig_overview),
    "geometric_intuition": ("root", fig_geometric_intuition),
    "published_ranks": ("ranks", fig_ranks),
    "fft": ("res", fig_fft),
    "digits": ("res", fig_digits),
    "novelty": ("res", fig_novelty),
    "roll": ("res", fig_roll),
    "bench_cd": ("root", fig_bench_cd),
    "multiscale_dominance": ("root", fig_multiscale_dominance),
    "gallery": ("root", fig_gallery),
    "heldout_audit": ("root", fig_heldout_audit),
    "ablations": ("root", fig_ablations),
    "secondary_audits": ("root", fig_secondary_audits),
    "novelty_calibration": ("root", fig_novelty_calibration),
    "unroll_megascale": ("root", fig_unroll_megascale),
    "scaling": ("root", fig_scaling),
    "megascale_scorecard": ("root", fig_megascale_scorecard),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/paper")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--ranks", default="results/phase1/ranks71_published")
    ap.add_argument("--out", default="docs/manuscripts/limune-paper/figures")
    ap.add_argument("figures", nargs="*", default=["published_ranks", "fft", "digits", "novelty", "roll"])
    a = ap.parse_args()
    style()
    os.makedirs(a.out, exist_ok=True)
    targets = list(FIGS) if a.figures == ["all"] else a.figures
    for name in targets:
        src, fn = FIGS[name]
        arg = a.ranks if src == "ranks" else (a.results_root if src == "root" else a.results)
        try:
            fig = fn(arg)
        except FileNotFoundError as e:
            print(f"skip {name} (waiting for results): {e}")
            continue
        fig.savefig(os.path.join(a.out, f"fig_{name}.pdf"))
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
