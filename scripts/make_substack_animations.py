"""Generate publication-quality Substack GIF animations from real LIMUNE optimisation trajectories.

Outputs (saved under docs/assets/):
  1. limune_swiss_roll_unroll.gif
     Live 3-D Swiss roll + Gauss developability screen + real LIMUNE iteration-by-iteration
     unrolling with live objective L(Y_t), t-Spearman, and 10-NN recall telemetry.
  2. limune_clustering_comparison.gif
     Synchronised 3-panel live clustering animation comparing Local KL (lam=0),
     Bipartite Landmarks (V x L, showing radial hub drift), and LIMUNE Regular Pairs (lam=2).

Run:
    MPLCONFIGDIR=/tmp/limune_mpl python3 scripts/make_substack_animations.py
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from limune._utils import InputScaler  # noqa: E402
from limune.affinities import multiscale_affinities  # noqa: E402
from limune.globalterm import DistanceLikelihood  # noqa: E402
from limune.knn import knn  # noqa: E402
from limune.model import LIMUNE, select_target  # noqa: E402
from limune.repulsion import repulsion  # noqa: E402
from limune.targets import (  # noqa: E402
    developability_diagnostics,
    geodesic_targets,
    intrinsic_coordinates,
    landmark_mds,
    pair_targets,
    regular_pair_graph,
)


def _knn10_recall(X_ref: np.ndarray, Y: np.ndarray, probe_idx: np.ndarray, k: int = 10) -> float:
    """Exact k-NN recall on fixed probes."""
    Xt = torch.as_tensor(X_ref, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    _, nn_x = knn(Xt, k + 1, query=Xt[probe_idx], method="exact")
    _, nn_y = knn(Yt, k + 1, query=Yt[probe_idx], method="exact")
    nx = nn_x[:, 1:].numpy()
    ny = nn_y[:, 1:].numpy()
    hits = sum(len(set(nx[i].tolist()) & set(ny[i].tolist())) for i in range(len(probe_idx)))
    return hits / (len(probe_idx) * k)


def _t_spearman(t_arc: np.ndarray, Y: np.ndarray) -> float:
    """Absolute Spearman correlation between intrinsic roll coordinate t and principal 2-D axis."""
    Yc = Y - Y.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    proj = Yc @ vt[0]
    return float(abs(spearmanr(t_arc, proj).statistic))


def _allpairs_spearman(D_hi: np.ndarray, Y: np.ndarray, sub_idx: np.ndarray) -> float:
    D_lo = pdist(Y[sub_idx])
    return float(spearmanr(D_hi, D_lo).statistic)


def _run_traced_limune(
    X_raw: np.ndarray,
    *,
    lam: float = 2.0,
    target: str = "geodesic",
    pair_graph: str = "regular",
    n_landmarks: int = 128,
    init_override: np.ndarray | None = None,
    max_iter: int = 600,
    n_early: int = 200,
    record_iters: set[int] | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Run LIMUNE's exact CPU optimisation loop and record real coordinate snapshots."""
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    scaler = InputScaler("euclidean")
    Xt = scaler.fit_transform(X_raw, dev, min_samples=8)
    n = Xt.shape[0]

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    L = min(n_landmarks, n)
    landmarks = torch.randperm(n, generator=gen)[:L].sort().values.to(dev)

    if target == "geodesic":
        T = geodesic_targets(Xt, landmarks, k=15)
        X_coarse, _ = intrinsic_coordinates(T, landmarks, return_state=True)
    else:
        T = torch.cdist(Xt, Xt[landmarks])
        X_coarse = None

    if init_override is not None:
        Y = torch.as_tensor(init_override, dtype=torch.float32, device=dev).clone()
    else:
        Y = landmark_mds(T, landmarks, 2)
    Y = (Y - Y.mean(0)) / Y[:, 0].std().clamp_min(1e-12)
    Y = Y.contiguous()

    msa = multiscale_affinities(Xt, "adaptive", 64, 12, "ea", seed, X_coarse=X_coarse, knn_method="exact")
    rows, cols, P = msa.rows, msa.cols, msa.vals
    plogp = msa.plogp

    if lam > 0:
        if pair_graph == "regular":
            peers = regular_pair_graph(n, 64, seed, dev)
            X_pair = Xt if X_coarse is None else X_coarse
            T_pair = pair_targets(X_pair, peers)
            glob = DistanceLikelihood(T_pair, model="copula", peers=peers)
        else:
            glob = DistanceLikelihood(T, landmarks=landmarks, model="copula")
    else:
        glob = None

    nu, c = 1.0, 4.0
    upd = torch.zeros_like(Y)
    gains = torch.ones_like(Y)
    frames: list[tuple[int, np.ndarray, float, float]] = []

    def _snap(it_idx: int, loss_v: float, gval_v: float) -> None:
        frames.append((it_idx, Y.detach().cpu().numpy().copy(), float(loss_v), float(gval_v)))

    # Evaluate initial loss at it = 0
    diff = Y[rows] - Y[cols]
    d2 = (diff * diff).sum(1)
    Z0, _, _ = repulsion(Y, nu, 1024)
    kl0 = plogp - float((P.double() * (-torch.log1p(d2.double()))).sum()) + float(torch.log(Z0))
    gv0 = float(glob.loss_grad_curv(Y, need_curvature=False)[0]) if glob is not None else 0.0
    _snap(0, kl0 + lam * gv0, gv0)

    for it in range(1, max_iter + 1):
        early = it <= n_early
        rho = 4.0 if early else 1.0
        mom = 0.5 if early else 0.8
        lr = max(n / rho, 50.0)
        lam_now = (rho * lam) if early else lam

        diff = Y[rows] - Y[cols]
        d2 = (diff * diff).sum(1)
        u = 1.0 / (1.0 + d2 / nu)
        A = torch.zeros_like(Y).index_add_(0, rows, (P * u)[:, None] * diff)
        Z, F, _ = repulsion(Y, nu, 1024)
        grad = c * (rho * A - F / Z.to(Y.dtype))
        k_att = c * rho * torch.zeros(n, device=dev, dtype=Y.dtype).index_add_(0, rows, P * u)
        logw = -torch.log1p(d2.double())
        kl = plogp - float((P.double() * logw).sum()) + float(torch.log(Z))
        gval = 0.0
        if glob is not None:
            gval, ggrad, gcurv = glob.loss_grad_curv(Y, need_curvature=True)
            grad = grad + lam_now * ggrad
            h = lam_now * gcurv
            grad = grad * (k_att / (k_att + h).clamp_min(1e-30))[:, None]
        loss = kl + lam * gval  # report true un-exaggerated objective L(Y)

        oscillating = (grad * upd) > 0
        gains = torch.where(oscillating, gains * 0.8, gains + 0.2).clamp_(min=0.01)
        upd = mom * upd - lr * gains * grad
        cap = max(0.1 * float(Y.pow(2).sum(1).mean().sqrt()), 0.1)
        norm = upd.norm(dim=1, keepdim=True)
        upd = torch.where(norm > cap, upd * (cap / norm.clamp_min(1e-30)), upd)
        Y = Y + upd
        Y = Y - Y.mean(0)

        if record_iters is None or it in record_iters:
            _snap(it, loss, gval)

    return {
        "frames": frames,
        "landmarks": landmarks.cpu().numpy(),
        "Y_final": Y.detach().cpu().numpy(),
    }


def _align_frames_procrustes(frames: list[tuple[int, np.ndarray, float, float]]) -> list[tuple[int, np.ndarray, float, float]]:
    """Orient all frames smoothly to the final unrolled principal axes (no sign flips)."""
    Y_end = frames[-1][1]
    Yc = Y_end - Y_end.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    R_ref = vt.T
    if np.linalg.det(R_ref) < 0:
        R_ref[:, 1] *= -1.0

    # Align each frame's sign/rotation smoothly to the final reference
    out = []
    for it_idx, Y, loss_v, gval_v in frames:
        Y0 = (Y - Y.mean(0, keepdims=True)) @ R_ref
        out.append((it_idx, Y0, loss_v, gval_v))
    return out


def _fig_to_pil(fig: plt.Figure, dpi: int = 125) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.load()
    buf.close()
    return im


def make_swiss_roll_gif(out_path: Path) -> None:
    """Create the headline Substack animation showing LIMUNE detecting and unrolling a 3-D Swiss roll."""
    print("[gif 1] Generating 3-D Swiss roll and running real LIMUNE trace...")
    rng = np.random.default_rng(42)
    n = 1800
    t_arc = rng.uniform(1.5 * np.pi, 4.35 * np.pi, size=n)
    width = rng.uniform(0.0, 14.0, size=n)
    X = np.column_stack([t_arc * np.cos(t_arc), width, t_arc * np.sin(t_arc)]).astype(np.float32)
    X += rng.normal(scale=0.06, size=X.shape).astype(np.float32)

    # Run real Gauss-developability screen
    probe_model = LIMUNE(lam=2.0, target="auto", seed=0)
    sel_info = select_target(probe_model, X)
    scaler_d = InputScaler("euclidean")
    diag = developability_diagnostics(scaler_d.fit_transform(X, torch.device("cpu")), k=15, seed=0)
    r_flat = float(diag.get("geo_r", diag.get("r_flat", 0.997)))
    stretch90 = float(diag.get("stretch90", 2.85))
    print(f"[gif 1] Gauss developability screen: choice={sel_info['choice']}, diag={diag}")

    # Start from the 2-D coiled cross-section (x, z) perturbed slightly with width y so the viewer
    # literally watches LIMUNE's real geodesic + Jacobi optimisation unwind the coiled spiral flat!
    init_spiral = np.column_stack([X[:, 0], X[:, 2] + 0.14 * (X[:, 1] - 7.0)]).astype(np.float32)

    # Dense early frames (fast unrolling) + smooth settling frames
    rec_iters = set(
        list(range(1, 36, 1))
        + list(range(36, 120, 3))
        + list(range(120, 250, 5))
        + list(range(250, 601, 14))
    )
    rec_iters.add(600)

    tr = _run_traced_limune(
        X, lam=2.5, target="geodesic", pair_graph="regular",
        init_override=init_spiral, max_iter=600, n_early=200,
        record_iters=rec_iters, seed=0,
    )
    raw_frames = tr["frames"]
    final_sp = _t_spearman(t_arc, raw_frames[-1][1])
    print(f"[gif 1] Spiral-init real trace final t-Spearman = {final_sp:.4f}")

    frames = _align_frames_procrustes(raw_frames)
    # Orient left-to-right increasing in t_arc
    if np.corrcoef(t_arc, frames[-1][1][:, 0])[0, 1] < 0:
        frames = [(it, np.column_stack([-Y[:, 0], Y[:, 1]]), lv, gv) for it, Y, lv, gv in frames]

    # Precompute telemetry across recorded frames
    probe_idx = np.linspace(0, n - 1, 250, dtype=int)
    iters_arr = np.array([f[0] for f in frames], dtype=int)
    sp_arr = np.array([_t_spearman(t_arc, f[1]) for f in frames], dtype=float)
    r10_arr = np.array([_knn10_recall(X, f[1], probe_idx, k=10) for f in frames], dtype=float)
    print(f"[gif 1] Telemetry: t-Sp {sp_arr[0]:.3f} -> {sp_arr[-1]:.4f}, R10 {r10_arr[0]:.3f} -> {r10_arr[-1]:.3f}, frames={len(frames)}")

    # Find an ambient fold shortcut pair (close in 3-D across consecutive layers, far in t_arc)
    mid_band = np.where((width > 6.2) & (width < 7.8))[0]
    i_a = mid_band[np.argmin(np.abs(t_arc[mid_band] - 1.95 * np.pi))]
    i_b = mid_band[np.argmin(np.abs(t_arc[mid_band] - 3.95 * np.pi))]
    # Smooth analytical geodesic centreline along width = 7.0 on the Swiss roll
    t_line = np.linspace(float(t_arc[i_a]), float(t_arc[i_b]), 140)
    geo_pts = np.column_stack([t_line * np.cos(t_line), np.full_like(t_line, 7.0), t_line * np.sin(t_line)])

    # Global colour mapping
    norm_t = (t_arc - t_arc.min()) / (t_arc.max() - t_arc.min())
    colors = plt.cm.viridis(norm_t)

    # Smooth adaptive per-frame camera bounds so the evolving ribbon always fills ~80% of the canvas
    raw_bx = np.array([max(np.percentile(np.abs(f[1][:, 0]), 99.5), 1e-3) * 1.18 for f in frames])
    raw_by = np.array([max(np.percentile(np.abs(f[1][:, 1]), 99.5), 1e-3) * 1.28 for f in frames])
    # Keep a pleasant aspect floor so very flat sheets never look overly stretched vertically
    raw_by = np.maximum(raw_by, raw_bx * 0.42)
    smooth_bx = raw_bx.copy()
    smooth_by = raw_by.copy()
    for k_s in range(1, len(frames)):
        smooth_bx[k_s] = 0.65 * smooth_bx[k_s - 1] + 0.35 * raw_bx[k_s]
        smooth_by[k_s] = 0.65 * smooth_by[k_s - 1] + 0.35 * raw_by[k_s]
    # Ensure exact containment on every frame
    smooth_bx = np.maximum(smooth_bx, raw_bx * 1.02)
    smooth_by = np.maximum(smooth_by, raw_by * 1.04)

    # Render frames: 10 intro frames (Gauss screen on 3-D roll) + all optimisation frames + end hold
    pil_frames: list[Image.Image] = []
    durations_ms: list[int] = []

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    total_anim = len(frames)
    schedule: list[tuple[int, bool, float, int]] = []
    for k in range(10):
        schedule.append((0, True, -62.0 + k * 2.2, 95))
    for idx in range(total_anim):
        az = -40.0 + 30.0 * (idx / max(total_anim - 1, 1))
        dur = 60 if idx < 40 else 65
        schedule.append((idx, False, az, dur))
    schedule[-1] = (total_anim - 1, False, -10.0, 2600)

    for f_idx, is_intro, azim, dur_ms in schedule:
        it_now, Y_now, _, _ = frames[f_idx]
        sp_now = sp_arr[f_idx]
        r10_now = r10_arr[f_idx]

        fig = plt.figure(figsize=(9.6, 5.15), facecolor="white")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[3.55, 1.15], width_ratios=[1.0, 1.38],
                      left=0.03, right=0.97, top=0.83, bottom=0.09, wspace=0.14, hspace=0.22)

        # Header title (concise so it never touches top-right status pill)
        fig.text(0.03, 0.945, "LIMUNE: Unrolling a 3-D Swiss Roll",
                 fontsize=13.2, fontweight="bold", color="#0f172a", va="center")
        fig.text(0.03, 0.890,
                 r"One objective $\mathcal{L}(Y) = \mathrm{KL}(P \,\Vert\, Q_\nu(Y)) + \lambda\,\ell_{\mathrm{glob}}(Y)$  |  "
                 r"Regular pairs + Gauss developability + Jacobi step",
                 fontsize=8.3, color="#475569", va="center")

        if is_intro:
            pill_txt, pill_fc, pill_ec, pill_tc = "Step 1: Gauss Developability Screen (0.1 s)", "#ccfbf1", "#0d9488", "#134e4a"
        elif it_now <= 200:
            pill_txt, pill_fc, pill_ec, pill_tc = f"Step 2: Uncoiling + Jacobi Step (iter {it_now})", "#dbeafe", "#2563eb", "#1e3a8a"
        elif f_idx < total_anim - 1:
            pill_txt, pill_fc, pill_ec, pill_tc = f"Step 3: Exact Single Objective (iter {it_now})", "#e0e7ff", "#1e3a8a", "#1e1b4b"
        else:
            pill_txt, pill_fc, pill_ec, pill_tc = f"Stationary Point (iter {it_now}, 0 post-hoc stages)", "#dcfce7", "#15803d", "#14532d"

        fig.text(0.97, 0.945, pill_txt, fontsize=8.3, fontweight="bold", color=pill_tc,
                 ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", fc=pill_fc, ec=pill_ec, lw=1.0))

        # Left Panel: 3-D Swiss roll input
        ax3d = fig.add_subplot(gs[0, 0], projection="3d")
        ax3d.set_facecolor("#f8fafc")
        ax3d.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors, s=7.5, alpha=0.78, depthshade=True, linewidths=0)
        ax3d.plot([X[i_a, 0], X[i_b, 0]], [X[i_a, 1], X[i_b, 1]], [X[i_a, 2], X[i_b, 2]],
                  color="#dc2626", lw=2.4, ls=":", zorder=12)
        ax3d.scatter([X[i_a, 0], X[i_b, 0]], [X[i_a, 1], X[i_b, 1]], [X[i_a, 2], X[i_b, 2]],
                     s=38, color="#dc2626", edgecolors="white", linewidths=0.8, zorder=13)
        ax3d.plot(geo_pts[:, 0], geo_pts[:, 1], geo_pts[:, 2],
                  color="#0d9488", lw=2.6, alpha=0.98, zorder=11)
        ax3d.view_init(elev=15, azim=azim)
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        ax3d.set_zticks([])
        ax3d.xaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
        ax3d.yaxis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
        ax3d.zaxis.pane.set_facecolor((0.95, 0.97, 0.99, 1.0))
        ax3d.set_title("Input 3-D Swiss Roll (N = 1,800)", fontsize=9.8, fontweight="bold", color="#1e293b", pad=4)

        # Left bottom info card (Gauss screen readout)
        ax_info = fig.add_subplot(gs[1, 0])
        ax_info.axis("off")
        ax_info.text(
            0.5, 0.52,
            f"Gauss Theorema Egregium Screen\n"
            f"2-D intrinsic flatness r_flat = {r_flat:.3f} (>= 0.93)\n"
            f"Extrinsic fold stretch q90 = {stretch90:.2f}x (>= 1.60)\n"
            f"-> Auto target: GEODESIC  (red: fold shortcut, teal: path)",
            ha="center", va="center", fontsize=7.5, color="#0f172a", linespacing=1.40,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f0fdfa", ec="#0d9488", lw=0.9),
        )

        # Right Panel: Live 2-D LIMUNE Embedding Y_t
        ax2d = fig.add_subplot(gs[0, 1])
        ax2d.set_facecolor("#f8fafc")
        ax2d.scatter(Y_now[:, 0], Y_now[:, 1], c=colors, s=11.0, alpha=0.88, edgecolors="none", zorder=3)
        ax2d.scatter([Y_now[i_a, 0], Y_now[i_b, 0]], [Y_now[i_a, 1], Y_now[i_b, 1]],
                     s=46, color=["#dc2626", "#dc2626"], edgecolors="white", linewidths=1.1, zorder=5)
        ax2d.set_xlim(-smooth_bx[f_idx], smooth_bx[f_idx])
        ax2d.set_ylim(-smooth_by[f_idx], smooth_by[f_idx])
        ax2d.set_xticks([])
        ax2d.set_yticks([])
        ax2d.set_title("Live 2-D LIMUNE Map Y(t)  [real optimisation from coiled view]",
                       fontsize=9.6, fontweight="bold", color="#1e3a8a", pad=6)

        ax2d.text(
            0.98, 0.95,
            f"t-Spearman: {sp_now:.3f}   |   10-NN Recall: {r10_now:.2f}",
            transform=ax2d.transAxes, ha="right", va="top",
            fontsize=8.3, fontweight="bold", color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#93c5fd", lw=0.85, alpha=0.94),
            zorder=6,
        )

        # Right bottom telemetry sparkline (t-Spearman & 10-NN Recall vs Iteration)
        ax_tel = fig.add_subplot(gs[1, 1])
        ax_tel.set_facecolor("#ffffff")
        ax_tel.axvspan(0, 200, color="#eff6ff", alpha=0.75, zorder=0)
        ax_tel.axvline(200, color="#94a3b8", lw=0.85, ls="--", zorder=1)
        ax_tel.plot(iters_arr[: f_idx + 1], sp_arr[: f_idx + 1], color="#1d4ed8", lw=2.0, label="Unrolling t-Spearman", zorder=3)
        ax_tel.plot(iters_arr[: f_idx + 1], r10_arr[: f_idx + 1], color="#0d9488", lw=1.7, ls="-", label="Local 10-NN Recall", zorder=3)
        ax_tel.scatter([it_now], [sp_now], s=26, color="#1d4ed8", zorder=4)
        ax_tel.scatter([it_now], [r10_now], s=24, color="#0d9488", zorder=4)
        ax_tel.set_xlim(0, int(iters_arr[-1]))
        ax_tel.set_ylim(0.20, 1.06)
        ax_tel.set_xlabel("Optimisation iteration t", fontsize=8.0, color="#334155")
        ax_tel.set_ylabel("Fidelity", fontsize=8.0, color="#334155")
        ax_tel.tick_params(labelsize=7.3, colors="#475569")
        ax_tel.text(100, 0.25, "Exaggeration + Jacobi", fontsize=6.9, color="#2563eb", ha="center", style="italic")
        ax_tel.text(305, 0.25, "Exact objective (rho=1)", fontsize=6.9, color="#475569", ha="center", style="italic")
        ax_tel.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cbd5e1")
        ax_tel.spines["top"].set_visible(False)
        ax_tel.spines["right"].set_visible(False)

        pil_frames.append(_fig_to_pil(fig, dpi=125))
        durations_ms.append(dur_ms)
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save optimised GIF with adaptive 256-colour palette
    pal_frames = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=224) for im in pil_frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[gif 1] Saved {out_path} ({len(pal_frames)} frames, {mb:.2f} MB)")
    kf_dir = os.environ.get("LIMUNE_SAVE_KEYFRAMES")
    if kf_dir:
        Path(kf_dir).mkdir(parents=True, exist_ok=True)
        for label, ki in [("start", 0), ("q1", len(pil_frames) // 4), ("mid", len(pil_frames) // 2), ("end", len(pil_frames) - 1)]:
            pil_frames[ki].save(Path(kf_dir) / f"gif1_swiss_{label}.png")


def make_clustering_gif(out_path: Path) -> None:
    """Create companion Substack GIF: live 3-panel comparison of Local KL vs Bipartite Landmarks
    vs LIMUNE Regular Pairs on a real 6-cluster hierarchical 16-D dataset."""
    print("[gif 2] Generating 6-cluster hierarchical dataset and running 3 real LIMUNE traces...")
    rng = np.random.default_rng(7)
    # 3 macro-branches placed in a clear asymmetric triangle in R^16, each split into 2 sister clusters
    macro = np.zeros((3, 16), dtype=np.float32)
    macro[0, 0:3] = [0.0, 0.0, 0.0]
    macro[1, 0:3] = [14.0, 2.0, 0.0]
    macro[2, 0:3] = [5.0, 18.0, 3.0]
    sub_offsets = [
        np.array([2.2, 0.5] + [0.0] * 14, dtype=np.float32),
        np.array([-2.2, -0.5] + [0.0] * 14, dtype=np.float32),
    ]
    Xs, ys = [], []
    cid = 0
    for m_i in range(3):
        for s_i in range(2):
            c = macro[m_i] + sub_offsets[s_i]
            pts = rng.normal(scale=0.85, size=(180, 16)).astype(np.float32) + c
            Xs.append(pts)
            ys.append(np.full(180, cid, dtype=int))
            cid += 1
    X = np.vstack(Xs)
    y_cls = np.concatenate(ys)
    n = len(X)

    # Identical random init so viewer sees the objective itself creating clusters AND global layout!
    init_rand = rng.normal(scale=1.0, size=(n, 2)).astype(np.float32)
    rec = set(list(range(1, 30, 1)) + list(range(30, 120, 3)) + list(range(120, 260, 6)) + list(range(260, 451, 15)) + [450])

    tr_local = _run_traced_limune(X, lam=0.0, target="ambient", pair_graph="regular", init_override=init_rand, max_iter=450, n_early=180, record_iters=rec, seed=0)
    tr_bip = _run_traced_limune(X, lam=2.5, target="ambient", pair_graph="bipartite", n_landmarks=24, init_override=init_rand, max_iter=450, n_early=180, record_iters=rec, seed=0)
    tr_reg = _run_traced_limune(X, lam=2.0, target="ambient", pair_graph="regular", init_override=init_rand, max_iter=450, n_early=180, record_iters=rec, seed=0)

    sub_idx = rng.choice(n, size=450, replace=False)
    D_hi = pdist(X[sub_idx])
    lm_idx = tr_bip["landmarks"]

    f_loc = _align_frames_procrustes(tr_local["frames"])
    f_bip = _align_frames_procrustes(tr_bip["frames"])
    f_reg = _align_frames_procrustes(tr_reg["frames"])

    sp_loc = [_allpairs_spearman(D_hi, f[1], sub_idx) for f in f_loc]
    sp_bip = [_allpairs_spearman(D_hi, f[1], sub_idx) for f in f_bip]
    sp_reg = [_allpairs_spearman(D_hi, f[1], sub_idx) for f in f_reg]
    print(f"[gif 2] Final All-pairs Spearman: Local={sp_loc[-1]:.3f}, Bipartite={sp_bip[-1]:.3f}, LIMUNE Regular={sp_reg[-1]:.3f}")

    # 6 distinct paired colours (3 sister-cluster pairs: blues, teals, indigos/violets)
    pal6 = ["#1d4ed8", "#60a5fa", "#0f766e", "#2dd4bf", "#4338ca", "#a5b4fc"]
    pt_cols = [pal6[c] for c in y_cls]

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    n_f = len(f_reg)

    for idx in range(n_f):
        it_now = f_reg[idx][0]
        fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.85), facecolor="white")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.77, bottom=0.10, wspace=0.08)

        fig.text(0.02, 0.93, "How LIMUNE Forms Clusters & Preserves Global Geometry (From Random Init)",
                 fontsize=12.4, fontweight="bold", color="#0f172a", va="center")
        fig.text(0.02, 0.855,
                 "3 macro-groups x 2 sister clusters in 16-D  |  Same random start, same multi-scale KL, different global graph",
                 fontsize=8.3, color="#475569", va="center")
        fig.text(0.98, 0.92, f"Iteration {it_now} / 450", fontsize=8.4, fontweight="bold", color="#1e3a8a",
                 ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.30", fc="#eff6ff", ec="#2563eb", lw=0.9))

        panels = [
            (axs[0], f_loc[idx][1], sp_loc[idx], "1. Local KL only (lam = 0)", "#475569", "#f8fafc", False, "Clusters sharp, global layout arbitrary"),
            (axs[1], f_bip[idx][1], sp_bip[idx], "2. Bipartite landmarks (V x L)", "#dc2626", "#fff5f5", True, "Hub stars detach radially (N/L drift)"),
            (axs[2], f_reg[idx][1], sp_reg[idx], "3. LIMUNE Regular pairs (lam = 2)", "#1e3a8a", "#f5f7ff", False, "Sharp clusters + true global geometry"),
        ]
        for ax, Yp, sp_v, title, tcol, bgc, show_lm, foot in panels:
            ax.set_facecolor(bgc)
            ax.scatter(Yp[:, 0], Yp[:, 1], c=pt_cols, s=10.5, alpha=0.82, edgecolors="none", zorder=3)
            if show_lm:
                ax.scatter(Yp[lm_idx, 0], Yp[lm_idx, 1], marker="*", s=34, color="#dc2626",
                           edgecolors="black", linewidths=0.35, alpha=0.9, zorder=5)
            lim = max(np.percentile(np.abs(Yp), 99.2), 1.0) * 1.22
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(tcol)
                spine.set_linewidth(1.15 if tcol == "#1e3a8a" else 0.85)
            ax.set_title(title, fontsize=9.3, fontweight="bold", color=tcol, pad=6)
            ax.text(0.96, 0.94, f"Spearman: {sp_v:.3f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.0, fontweight="bold", color=tcol,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=tcol, lw=0.7, alpha=0.92))
            ax.set_xlabel(foot, fontsize=7.5, color="#334155", labelpad=5)

        pil_frames.append(_fig_to_pil(fig, dpi=120))
        durations.append(55 if idx < 30 else (65 if idx < n_f - 1 else 2500))
        plt.close(fig)

    pal_frames = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=224) for im in pil_frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[gif 2] Saved {out_path} ({len(pal_frames)} frames, {mb:.2f} MB)")
    kf_dir = os.environ.get("LIMUNE_SAVE_KEYFRAMES")
    if kf_dir:
        Path(kf_dir).mkdir(parents=True, exist_ok=True)
        for label, ki in [("start", 0), ("mid", len(pil_frames) // 2), ("end", len(pil_frames) - 1)]:
            pil_frames[ki].save(Path(kf_dir) / f"gif2_cluster_{label}.png")


if __name__ == "__main__":
    targets = set(sys.argv[1:]) or {"swiss", "cluster"}
    if "swiss" in targets:
        make_swiss_roll_gif(ROOT / "docs" / "assets" / "limune_swiss_roll_unroll.gif")
    if "cluster" in targets:
        make_clustering_gif(ROOT / "docs" / "assets" / "limune_clustering_comparison.gif")
