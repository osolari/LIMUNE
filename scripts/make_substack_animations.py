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
    global_model: str = "copula",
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
            glob = DistanceLikelihood(T_pair, model=global_model, peers=peers)
        else:
            glob = DistanceLikelihood(T, landmarks=landmarks, model=global_model)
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
        lam_now = (rho * lam) if (early and global_model == "copula") else lam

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
    """Create a clean, minimalist single-panel Substack animation:
    starts with a sculptural 3-D Swiss roll smoothly rotating into the coiled 2-D spiral,
    then runs LIMUNE's real iteration-by-iteration geodesic + Jacobi optimisation to unroll it flat."""
    print("[gif 1] Generating 3-D Swiss roll and running real LIMUNE trace...")
    rng = np.random.default_rng(42)
    n = 1800
    t_arc = rng.uniform(1.5 * np.pi, 4.25 * np.pi, size=n)
    width = rng.uniform(0.0, 12.0, size=n)
    # 3-D Swiss roll centred at origin: spiral lies in (x, z), ribbon width along y
    X = np.column_stack([
        t_arc * np.cos(t_arc),
        width - 6.0,
        t_arc * np.sin(t_arc),
    ]).astype(np.float32)
    X += rng.normal(scale=0.05, size=X.shape).astype(np.float32)
    X -= X.mean(axis=0, keepdims=True)

    # Real Gauss-developability screen
    probe_model = LIMUNE(lam=2.0, target="auto", seed=0)
    sel_info = select_target(probe_model, X)
    scaler_d = InputScaler("euclidean")
    diag = developability_diagnostics(scaler_d.fit_transform(X, torch.device("cpu")), k=15, seed=0)
    r_flat = float(diag.get("geo_r", 0.999))
    stretch90 = float(diag.get("stretch90", 5.0))
    print(f"[gif 1] Gauss screen: choice={sel_info['choice']}, r_flat={r_flat:.4f}, stretch90={stretch90:.2f}")

    # Orthographic 3-D camera projection that lands EXACTLY on init_spiral at (azim=0, elev=8 deg)
    def _project_3d(pts3d: np.ndarray, azim_deg: float, elev_deg: float) -> tuple[np.ndarray, np.ndarray]:
        az = np.deg2rad(azim_deg)
        el = np.deg2rad(elev_deg)
        # Rotate around vertical z-axis (here spiral is in x,z and width is y -> rotate around z then x)
        # At az=0, el=0: screen_x = x, screen_y = z, depth = y
        # Yaw around z-axis mixes (x, y); pitch around x-axis mixes (z, y')
        c_a, s_a = np.cos(az), np.sin(az)
        x1 = c_a * pts3d[:, 0] + s_a * pts3d[:, 1]
        y1 = -s_a * pts3d[:, 0] + c_a * pts3d[:, 1]
        z1 = pts3d[:, 2]
        c_e, s_e = np.cos(el), np.sin(el)
        sy = c_e * z1 + s_e * y1
        depth = -s_e * z1 + c_e * y1
        return np.column_stack([x1, sy]).astype(np.float32), depth.astype(np.float32)

    init_spiral_raw, _ = _project_3d(X, azim_deg=0.0, elev_deg=15.0)

    # Dense early frames during dramatic uncoiling + smooth settling frames
    rec_iters = set(
        list(range(1, 36, 1))
        + list(range(36, 120, 3))
        + list(range(120, 240, 5))
        + list(range(240, 651, 16))
    )
    rec_iters.add(650)

    tr = _run_traced_limune(
        X, lam=0.8, target="geodesic", global_model="gauss", pair_graph="regular",
        init_override=init_spiral_raw, max_iter=650, n_early=200,
        record_iters=rec_iters, seed=0,
    )
    raw_frames = tr["frames"]

    # Align final unrolled sheet horizontally (left-to-right increasing in t_arc) using ONE fixed
    # orthogonal rotation applied identically to ALL frames (including the 3-D intro!) so frame 0 matches exact pixels
    Y_end = raw_frames[-1][1]
    Yc_end = Y_end - Y_end.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(Yc_end, full_matrices=False)
    R_ref = vt.T
    if np.linalg.det(R_ref) < 0:
        R_ref[:, 1] *= -1.0
    if np.corrcoef(t_arc, (Yc_end @ R_ref)[:, 0])[0, 1] < 0:
        R_ref = -R_ref

    frames = []
    for it_idx, Y, lv, gv in raw_frames:
        Y_al = (Y - Y.mean(0, keepdims=True)) @ R_ref
        frames.append((it_idx, Y_al, lv, gv))

    # Match exact scale of iter=0 for the 3-D intro projection frames
    s0 = float(init_spiral_raw[:, 0].std())
    m0 = init_spiral_raw.mean(axis=0, keepdims=True)

    probe_idx = np.linspace(0, n - 1, 250, dtype=int)
    iters_arr = np.array([f[0] for f in frames], dtype=int)
    sp_arr = np.array([_t_spearman(t_arc, f[1]) for f in frames], dtype=float)
    r10_arr = np.array([_knn10_recall(X, f[1], probe_idx, k=10) for f in frames], dtype=float)
    print(f"[gif 1] Telemetry: t-Sp {sp_arr[0]:.3f} -> {sp_arr[-1]:.4f}, R10 {r10_arr[0]:.3f} -> {r10_arr[-1]:.3f}, opt_frames={len(frames)}")

    # Smooth visual colour & depth-shaded palette
    norm_t = (t_arc - t_arc.min()) / (t_arc.max() - t_arc.min())
    base_rgba = plt.cm.viridis(norm_t)

    # Precompute smooth adaptive camera bounds across optimisation frames (aspect 16:9 friendly)
    raw_bx = np.array([max(np.percentile(np.abs(f[1][:, 0]), 99.6), 1e-3) * 1.14 for f in frames])
    raw_by = np.array([max(np.percentile(np.abs(f[1][:, 1]), 99.6), 1e-3) * 1.24 for f in frames])
    # Maintain clean 1.72:1 widescreen aspect ratio inside the single hero plot!
    aspect_w_over_h = 1.72
    raw_bx = np.maximum(raw_bx, raw_by * aspect_w_over_h)
    raw_by = raw_bx / aspect_w_over_h

    smooth_bx = raw_bx.copy()
    for k_s in range(1, len(frames)):
        smooth_bx[k_s] = 0.68 * smooth_bx[k_s - 1] + 0.32 * raw_bx[k_s]
    smooth_bx = np.maximum(smooth_bx, raw_bx * 1.01)
    smooth_by = smooth_bx / aspect_w_over_h

    # Build clean 3-D intro frames (sculptural 3/4 Swiss roll -> smooth rotation to exact iter=0 spiral)
    intro_frames_data: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    # Hold 0.8 s on gorgeous 3/4 3-D view, then smoothly rotate into the spiral cross-section over 18 frames
    n_hold_3d = 6
    n_rot_3d = 18
    az_start, el_start = 44.0, 22.0
    az_end, el_end = 0.0, 15.0
    for k in range(n_hold_3d):
        # Gentle subtle breathing orbit on the 3-D roll so it feels immediately alive and 3-D
        az_k = az_start + 3.0 * np.sin(np.pi * k / max(n_hold_3d - 1, 1))
        Y3, dep3 = _project_3d(X, azim_deg=az_k, elev_deg=el_start)
        Y3 = ((Y3 - m0) / s0) @ R_ref
        intro_frames_data.append((Y3, dep3, 1.0, 120))
    for k in range(1, n_rot_3d + 1):
        u = k / n_rot_3d
        ease = u * u * (3.0 - 2.0 * u)
        az_k = (1.0 - ease) * az_start + ease * az_end
        el_k = (1.0 - ease) * el_start + ease * el_end
        Y3, dep3 = _project_3d(X, azim_deg=az_k, elev_deg=el_k)
        Y3 = ((Y3 - m0) / s0) @ R_ref
        # Fade 3-D depth shading cleanly into flat 2-D shading as it lands on iter=0
        intro_frames_data.append((Y3, dep3, 1.0 - ease, 65 if k < n_rot_3d else 360))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
    })

    pil_frames: list[Image.Image] = []
    durations_ms: list[int] = []

    def _render_single_frame(
        Y_pts: np.ndarray,
        bx: float,
        by: float,
        phase_label: str,
        pill_fc: str,
        pill_ec: str,
        pill_tc: str,
        metric_text: str,
        curve_idx: int,
        depth: np.ndarray | None = None,
        depth_strength: float = 0.0,
    ) -> Image.Image:
        fig = plt.figure(figsize=(8.8, 5.85), facecolor="white")
        # Top hero scatter canvas (spacious full width, no left panel)
        ax = fig.add_axes([0.04, 0.275, 0.92, 0.575])
        ax.set_facecolor("#f8fafc")

        # Minimalist top header
        fig.text(0.04, 0.946, "LIMUNE: Unrolling a 3-D Swiss Roll",
                 fontsize=14.0, fontweight="bold", color="#0f172a", va="center")
        fig.text(0.04, 0.892,
                 r"One differentiable objective  $\mathcal{L}(Y) = \mathrm{KL}(P \,\Vert\, Q_\nu(Y)) + \lambda\,\ell_{\mathrm{glob}}(Y)$",
                 fontsize=8.9, color="#64748b", va="center")
        fig.text(0.96, 0.946, phase_label,
                 fontsize=8.5, fontweight="bold", color=pill_tc, ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.36", fc=pill_fc, ec=pill_ec, lw=1.0))
        fig.text(0.96, 0.890, metric_text,
                 fontsize=8.4, color="#334155", ha="right", va="center")

        # Sculptural depth-sorted rendering during 3-D roll intro; crisp uniform dots during 2-D optimisation
        if depth is not None and depth_strength > 0.01:
            order = np.argsort(depth)
            d_norm = (depth[order] - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
            cols = base_rgba[order].copy()
            shade = (1.0 - 0.34 * depth_strength) + 0.34 * depth_strength * d_norm
            cols[:, :3] = np.clip(cols[:, :3] * shade[:, None] + (1.0 - shade[:, None]) * 0.96, 0.0, 1.0)
            cols[:, 3] = (1.0 - 0.42 * depth_strength) + 0.42 * depth_strength * d_norm
            sizes = (16.0 + 13.0 * depth_strength * d_norm)
            ax.scatter(Y_pts[order, 0], Y_pts[order, 1], c=cols, s=sizes,
                       edgecolors="white", linewidths=0.22 * depth_strength, zorder=3)
        else:
            ax.scatter(Y_pts[:, 0], Y_pts[:, 1], c=base_rgba, s=16.5, alpha=0.90,
                       edgecolors="none", zorder=3)

        ax.set_xlim(-bx, bx)
        ax.set_ylim(-by, by)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_side in ax.spines.values():
            sp_side.set_edgecolor("#e2e8f0")
            sp_side.set_linewidth(1.1)

        # Clean full-width live training curves underneath the hero canvas
        ax_tel = fig.add_axes([0.095, 0.085, 0.865, 0.155])
        ax_tel.set_facecolor("#ffffff")
        ax_tel.axvspan(0, 200, color="#eff6ff", alpha=0.72, zorder=0)
        ax_tel.axvline(200, color="#94a3b8", lw=0.9, ls="--", zorder=1)
        ax_tel.plot(iters_arr[: curve_idx + 1], sp_arr[: curve_idx + 1],
                    color="#1d4ed8", lw=2.1, label="Unrolling t-Spearman", zorder=3)
        ax_tel.plot(iters_arr[: curve_idx + 1], r10_arr[: curve_idx + 1],
                    color="#0d9488", lw=1.8, label="Local 10-NN Recall", zorder=3)
        ax_tel.scatter([iters_arr[curve_idx]], [sp_arr[curve_idx]], s=28, color="#1d4ed8", zorder=4)
        ax_tel.scatter([iters_arr[curve_idx]], [r10_arr[curve_idx]], s=26, color="#0d9488", zorder=4)
        ax_tel.set_xlim(0, int(iters_arr[-1]))
        ax_tel.set_ylim(0.18, 1.07)
        ax_tel.set_yticks([0.25, 0.50, 0.75, 1.00])
        ax_tel.set_xlabel("Optimisation iteration t", fontsize=8.2, color="#334155", labelpad=3)
        ax_tel.set_ylabel("Fidelity", fontsize=8.2, color="#334155")
        ax_tel.tick_params(labelsize=7.5, colors="#475569")
        ax_tel.text(100, 0.24, "Warm-up (4x attraction + Jacobi)", fontsize=7.1, color="#2563eb", ha="center", style="italic")
        ax_tel.text(295, 0.24, "Exact single objective", fontsize=7.1, color="#475569", ha="center", style="italic")
        ax_tel.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=True,
                      facecolor="white", framealpha=0.95, edgecolor="#cbd5e1", columnspacing=1.1)
        ax_tel.spines["top"].set_visible(False)
        ax_tel.spines["right"].set_visible(False)
        ax_tel.spines["left"].set_color("#cbd5e1")
        ax_tel.spines["bottom"].set_color("#cbd5e1")

        im = _fig_to_pil(fig, dpi=125)
        plt.close(fig)
        return im

    # 1. Render smooth 3-D Swiss roll intro frames
    bx0 = max(smooth_bx[0], max(np.percentile(np.abs(intro_frames_data[0][0][:, 0]), 99.6) * 1.18, 1.0))
    for idx_i, (Y3, dep3, d_str, dur_i) in enumerate(intro_frames_data):
        u_i = idx_i / max(len(intro_frames_data) - 1, 1)
        bx_i = (1.0 - u_i) * bx0 + u_i * smooth_bx[0]
        by_i = bx_i / aspect_w_over_h
        if idx_i < n_hold_3d:
            p_lbl, p_fc, p_ec, p_tc = "Input: 3-D Swiss Roll (N = 1,800)", "#f1f5f9", "#475569", "#0f172a"
            m_txt = f"Gauss screen: r_flat = {r_flat:.3f}, fold stretch = {stretch90:.1f}x"
        else:
            p_lbl, p_fc, p_ec, p_tc = "Auto Target: Geodesic (Gauss Screen)", "#ccfbf1", "#0d9488", "#134e4a"
            m_txt = f"Coiled start  |  t-Spearman: {sp_arr[0]:.2f}  |  10-NN: {r10_arr[0]:.2f}"
        pil_frames.append(_render_single_frame(Y3, bx_i, by_i, p_lbl, p_fc, p_ec, p_tc, m_txt, 0, dep3, d_str))
        durations_ms.append(dur_i)

    # 2. Render real LIMUNE optimisation frames (iter 1 -> 650)
    total_opt = len(frames)
    for f_idx in range(1, total_opt):
        it_now, Y_now, _, _ = frames[f_idx]
        sp_now = sp_arr[f_idx]
        r10_now = r10_arr[f_idx]
        if it_now <= 200:
            p_lbl, p_fc, p_ec, p_tc = f"Uncoiling + Jacobi Step (iter {it_now})", "#dbeafe", "#2563eb", "#1e3a8a"
        elif f_idx < total_opt - 1:
            p_lbl, p_fc, p_ec, p_tc = f"Exact Single Objective (iter {it_now})", "#e0e7ff", "#1e3a8a", "#1e1b4b"
        else:
            p_lbl, p_fc, p_ec, p_tc = f"Converged Stationary Point (iter {it_now})", "#dcfce7", "#15803d", "#14532d"
        m_txt = f"t-Spearman: {sp_now:.3f}   |   10-NN Recall: {r10_now:.2f}"
        dur_ms = 55 if f_idx < 36 else (62 if f_idx < total_opt - 1 else 2600)
        pil_frames.append(_render_single_frame(Y_now, smooth_bx[f_idx], smooth_by[f_idx], p_lbl, p_fc, p_ec, p_tc, m_txt, f_idx))
        durations_ms.append(dur_ms)

    out_path.parent.mkdir(parents=True, exist_ok=True)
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
        picks = [
            ("3d_hero", 0),
            ("coil_t0", len(intro_frames_data) - 1),
            ("uncoil_early", len(intro_frames_data) + 18),
            ("mid", len(intro_frames_data) + len(frames) // 2),
            ("end", len(pil_frames) - 1),
        ]
        for label, ki in picks:
            pil_frames[ki].save(Path(kf_dir) / f"gif1_clean_{label}.png")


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

    # 6 harmonious paired colours (3 sister-cluster pairs: blues, teals, indigos)
    pal6 = ["#1d4ed8", "#60a5fa", "#0f766e", "#2dd4bf", "#4338ca", "#a5b4fc"]
    pt_cols = [pal6[c] for c in y_cls]

    iters_c = np.array([f[0] for f in f_reg], dtype=int)
    sp_loc_a = np.array(sp_loc, dtype=float)
    sp_bip_a = np.array(sp_bip, dtype=float)
    sp_reg_a = np.array(sp_reg, dtype=float)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
    })

    pil_frames: list[Image.Image] = []
    durations: list[int] = []
    n_f = len(f_reg)

    for idx in range(n_f):
        it_now = int(iters_c[idx])
        fig = plt.figure(figsize=(10.0, 5.45), facecolor="white")

        # Minimalist header matching limune_swiss_roll_unroll.gif
        fig.text(0.03, 0.946, "LIMUNE: Clustering & Global Geometry from Random Start",
                 fontsize=13.5, fontweight="bold", color="#0f172a", va="center")
        fig.text(0.03, 0.892,
                 "3 macro-groups x 2 sister clusters in 16-D  |  Same multi-scale KL, different global graph",
                 fontsize=8.6, color="#64748b", va="center")

        if it_now <= 180:
            p_lbl, p_fc, p_ec, p_tc = f"Warm-up: 4x attraction (iter {it_now} / 450)", "#dbeafe", "#2563eb", "#1e3a8a"
        elif idx < n_f - 1:
            p_lbl, p_fc, p_ec, p_tc = f"Exact Single Objective (iter {it_now} / 450)", "#e0e7ff", "#1e3a8a", "#1e1b4b"
        else:
            p_lbl, p_fc, p_ec, p_tc = "Converged Stationary Point (iter 450)", "#dcfce7", "#15803d", "#14532d"

        fig.text(0.97, 0.946, p_lbl, fontsize=8.4, fontweight="bold", color=p_tc,
                 ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.36", fc=p_fc, ec=p_ec, lw=1.0))

        # 3 unified neutral panels (same crisp #f8fafc background & #e2e8f0 border)
        w_p = 0.296
        gap_p = 0.026
        x0s = [0.03, 0.03 + w_p + gap_p, 0.03 + 2 * (w_p + gap_p)]
        panels = [
            (x0s[0], f_loc[idx][1], sp_loc_a[idx], "1. Local KL only (lam = 0)", "#334155", False, "Clusters sharp, global layout arbitrary"),
            (x0s[1], f_bip[idx][1], sp_bip_a[idx], "2. Bipartite landmarks (V x L)", "#334155", True, "Hub landmarks drift to cluster rims"),
            (x0s[2], f_reg[idx][1], sp_reg_a[idx], "3. LIMUNE regular pairs (lam = 2)", "#1e3a8a", False, "Sharp clusters + true global geometry"),
        ]
        for xp, Yp, sp_v, title, tcol, show_lm, foot in panels:
            ax = fig.add_axes([xp, 0.305, w_p, 0.505])
            ax.set_facecolor("#f8fafc")
            ax.scatter(Yp[:, 0], Yp[:, 1], c=pt_cols, s=11.5, alpha=0.84, edgecolors="none", zorder=3)
            if show_lm:
                ax.scatter(Yp[lm_idx, 0], Yp[lm_idx, 1], marker="D", s=24, color="#d97706",
                           edgecolors="#0f172a", linewidths=0.55, alpha=0.95, zorder=5)
            lim = max(np.percentile(np.abs(Yp), 99.2), 1.0) * 1.24
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1" if tcol == "#334155" else "#93c5fd")
                spine.set_linewidth(1.05 if tcol == "#334155" else 1.25)
            ax.set_title(title, fontsize=9.3, fontweight="bold", color=tcol, pad=6)
            ax.text(0.96, 0.94, f"Spearman: {sp_v:.3f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.9, fontweight="bold", color=tcol,
                    bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1", lw=0.75, alpha=0.94))
            ax.set_xlabel(foot, fontsize=7.5, color="#475569", labelpad=5)

        # Clean full-width live Global Spearman training curve underneath
        ax_tel = fig.add_axes([0.085, 0.082, 0.885, 0.145])
        ax_tel.set_facecolor("#ffffff")
        ax_tel.axvspan(0, 180, color="#eff6ff", alpha=0.72, zorder=0)
        ax_tel.axvline(180, color="#94a3b8", lw=0.9, ls="--", zorder=1)
        ax_tel.plot(iters_c[: idx + 1], sp_reg_a[: idx + 1], color="#1d4ed8", lw=2.1, label="LIMUNE regular pairs", zorder=4)
        ax_tel.plot(iters_c[: idx + 1], sp_bip_a[: idx + 1], color="#d97706", lw=1.6, ls="--", label="Bipartite landmarks", zorder=3)
        ax_tel.plot(iters_c[: idx + 1], sp_loc_a[: idx + 1], color="#64748b", lw=1.6, ls=":", label="Local KL only", zorder=2)
        ax_tel.scatter([it_now], [sp_reg_a[idx]], s=26, color="#1d4ed8", zorder=5)
        ax_tel.scatter([it_now], [sp_bip_a[idx]], s=22, color="#d97706", zorder=4)
        ax_tel.scatter([it_now], [sp_loc_a[idx]], s=22, color="#64748b", zorder=3)
        ax_tel.set_xlim(0, int(iters_c[-1]))
        ax_tel.set_ylim(-0.08, 1.08)
        ax_tel.set_yticks([0.0, 0.5, 1.0])
        ax_tel.set_xlabel("Optimisation iteration t", fontsize=8.1, color="#334155", labelpad=3)
        ax_tel.set_ylabel("Global\nSpearman", fontsize=7.9, color="#334155")
        ax_tel.tick_params(labelsize=7.4, colors="#475569")
        ax_tel.text(90, 0.04, "Warm-up (4x attraction)", fontsize=7.0, color="#2563eb", ha="center", style="italic")
        ax_tel.text(315, 0.69, "Exact single objective", fontsize=7.0, color="#475569", ha="center", style="italic")
        ax_tel.legend(loc="lower right", ncol=3, fontsize=7.1, frameon=True,
                      facecolor="white", framealpha=0.95, edgecolor="#cbd5e1", columnspacing=1.0)
        ax_tel.spines["top"].set_visible(False)
        ax_tel.spines["right"].set_visible(False)
        ax_tel.spines["left"].set_color("#cbd5e1")
        ax_tel.spines["bottom"].set_color("#cbd5e1")

        pil_frames.append(_fig_to_pil(fig, dpi=120))
        durations.append(55 if idx < 30 else (65 if idx < n_f - 1 else 2600))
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
