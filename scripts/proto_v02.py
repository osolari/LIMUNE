"""Non-destructive v0.2 prototype & stability-gate harness (writes ONLY to results/v02_proto/).

Reuses cached v1.0 baseline CSVs (results/phase3_dev/scores_mean.csv and
results/phase4_secondary/procrustes8.csv) so NO competitor is ever re-run and NO existing
runs/*.npy or results/phase* files are ever modified.

Modes:
  --d1   Test zero-new-knob Landmark-Voronoi hierarchical global term on 10 diverse Dev71 sets
         (accuracy across all 8 metrics + 8-seed Procrustes R^2 stability gate).
  --d3   Diagnose target="auto" held-out selection across 6 stress sheets + 6 tough controls.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap"), os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from limune import LIMUNE  # noqa: E402
from limune._utils import InputScaler, get_device  # noqa: E402
from limune.affinities import multiscale_affinities  # noqa: E402
from limune.globalterm import DistanceLikelihood  # noqa: E402
from limune.model import rnx_auc_cross  # noqa: E402
from limune.repulsion import repulsion  # noqa: E402
from limune.targets import ambient_targets, landmark_mds, pair_targets, regular_pair_graph  # noqa: E402

DEV10 = [
    "mnist", "fmnist", "digits", "pbmc10k", "clip_cifar10",
    "llm_banking77", "covtype50k", "satimage", "mammoth", "torus",
]


@torch.no_grad()
def _macro_copula_grad(Y: torch.Tensor, cell: torch.Tensor, counts: torch.Tensor, tz_macro: torch.Tensor, iu0: torch.Tensor, iu1: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Rank-copula correlation loss, rigid-patch coordinate gradient, and diagonal curvature on Voronoi centroids."""
    L = counts.shape[0]
    n, m = Y.shape
    Yc = torch.zeros((L, m), device=Y.device, dtype=torch.float64)
    Yc.index_add_(0, cell, Y.double())
    Yc = Yc / counts[:, None].clamp_min(1.0)

    diff = Yc[iu0] - Yc[iu1]
    d2 = (diff * diff).sum(-1)
    eps2 = (1e-12 * d2.mean()).clamp_min(1e-60)
    d = torch.sqrt(d2 + eps2)
    dm = d.mean()
    dc = d - dm
    ss_d = (dc * dc).sum()
    norm_dc = ss_d.clamp_min(1e-60).sqrt()
    r = float(((dc * tz_macro).sum() / norm_dc).item())
    if r <= 0.0:
        return 1.0, torch.zeros_like(Y), torch.zeros(n, device=Y.device, dtype=Y.dtype)
    e = tz_macro - r * (dc / norm_dc)
    G = (-1.0 / float(norm_dc.item())) * e
    U = (G / d)[:, None] * diff
    gc = torch.zeros_like(Yc)
    gc.index_add_(0, iu0, U)
    gc.index_add_(0, iu1, -U)
    # Chain rule through centroid average: dL/dY_i = (1 / |C_a|) * dL/dYc_a (pure rigid patch translation!)
    inv_cnt = 1.0 / counts.clamp_min(1.0)
    g_pts = (gc[cell] * inv_cnt[cell, None]).to(Y.dtype)
    # Diagonal Gauss-Newton curvature per point: ((L - 1) * r / ss_d) / |C_a|^2
    scale_c = (L - 1) * r / max(float(ss_d.item()), 1e-60)
    curv = (scale_c * (inv_cnt[cell] ** 2)).to(Y.dtype)
    return 1.0 - r, g_pts, curv


@torch.no_grad()
def fit_hier_limune(X: np.ndarray, lam_pt: float, lam_macro: float, seed: int = 0, device: str = "cuda") -> np.ndarray:
    """Single-objective LIMUNE with zero-new-knob Landmark-Voronoi macro + regular-pair micro copula."""
    dev = get_device(device)
    torch.manual_seed(seed)
    scaler = InputScaler("euclidean")
    Xt = scaler.fit_transform(X, dev, min_samples=8)
    n = Xt.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    L = min(128, n)
    landmarks = torch.randperm(n, generator=gen)[:L].sort().values.to(dev)
    T = ambient_targets(Xt, landmarks)

    # Zero-new-knob Voronoi partition induced by the existing LMDS landmarks
    cell = T.argmin(dim=1)
    counts = torch.bincount(cell, minlength=L).double()
    Xc = torch.zeros((L, Xt.shape[1]), device=dev, dtype=torch.float64)
    Xc.index_add_(0, cell, Xt.double())
    Xc = Xc / counts[:, None].clamp_min(1.0)
    # Active non-empty cells
    active = counts > 0
    if not bool(active.all()):
        # Remap to active cells only
        remap = torch.cumsum(active.long(), dim=0) - 1
        cell = remap[cell]
        Xc = Xc[active]
        counts = counts[active]
        L = int(counts.shape[0])
    iu = torch.triu_indices(L, L, offset=1, device=dev)
    iu0, iu1 = iu[0], iu[1]
    dm_hi = torch.cdist(Xc, Xc)[iu0, iu1]
    order = torch.argsort(dm_hi)
    ranks = torch.empty_like(dm_hi)
    ranks[order] = torch.linspace(0.0, 1.0, dm_hi.numel(), device=dev, dtype=torch.float64)
    tc = ranks - ranks.mean()
    tz_macro = tc / tc.norm().clamp_min(1e-30)

    peers = regular_pair_graph(n, 64, seed, dev)
    T_pair = pair_targets(Xt, peers)
    glob = DistanceLikelihood(T_pair, model="copula", peers=peers) if lam_pt > 0 else None

    msa = multiscale_affinities(Xt, "adaptive", 64, 12, "ea", seed)
    rows, cols, P = msa.rows, msa.cols, msa.vals
    from limune._triton import build_directed_csr, triton_attract_csr_2d, triton_available
    use_triton = triton_available(Xt)
    csr_ptr, csr_cols, csr_vals = build_directed_csr(rows, cols, P, n, msa.undirected, dev) if use_triton else (None, None, None)

    Y = landmark_mds(T, landmarks, 2)
    Y = (Y - Y.mean(0)) / Y[:, 0].std().clamp_min(1e-12)
    Y = Y.contiguous()

    nu, c = 1.0, 4.0
    upd = torch.zeros_like(Y)
    gains = torch.ones_like(Y)
    for it in range(1, 751):
        early = it <= 250
        rho = 4.0 if early else 1.0
        mom = 0.5 if early else 0.8
        lr = max(n / rho, 50.0)
        lp_now = (rho * lam_pt) if early else lam_pt
        lm_now = (rho * lam_macro) if early else lam_macro

        if use_triton and csr_ptr is not None:
            A, k_raw, _ = triton_attract_csr_2d(Y, csr_ptr, csr_cols, csr_vals, nu, compute_loss=False)
        else:
            diff = Y[rows] - Y[cols]
            u = 1.0 / (1.0 + (diff * diff).sum(1))
            A = torch.zeros_like(Y).index_add_(0, rows, (P * u)[:, None] * diff)
            k_raw = torch.zeros(n, device=dev, dtype=Y.dtype).index_add_(0, rows, P * u)
        Z, F, _ = repulsion(Y, nu, "auto")
        grad = c * (rho * A - F / Z.to(Y.dtype))
        k_att = c * rho * k_raw
        h_tot = torch.zeros(n, device=dev, dtype=Y.dtype)
        if glob is not None and lp_now > 0:
            _, gg, gc = glob.loss_grad_curv(Y, need_curvature=True)
            grad = grad + lp_now * gg
            if gc is not None:
                h_tot = h_tot + lp_now * gc
        if lm_now > 0:
            _, gm, cm = _macro_copula_grad(Y, cell, counts, tz_macro, iu0, iu1)
            grad = grad + lm_now * gm
            h_tot = h_tot + lm_now * cm
        grad = grad * (k_att / (k_att + h_tot).clamp_min(1e-30))[:, None]

        osc = (grad * upd) > 0
        gains = torch.where(osc, gains * 0.8, gains + 0.2).clamp_(min=0.01)
        upd = mom * upd - lr * gains * grad
        cap = max(0.1 * float(Y.pow(2).sum(1).mean().sqrt().item()), 0.1)
        norm = upd.norm(dim=1, keepdim=True)
        upd = torch.where(norm > cap, upd * (cap / norm.clamp_min(1e-30)), upd)
        Y = Y + upd
        Y = Y - Y.mean(0)
    return Y.cpu().numpy()


def _procrustes_r2(A: np.ndarray, B: np.ndarray) -> float:
    a = A.astype(np.float64) - A.mean(0)
    b = B.astype(np.float64) - B.mean(0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    a /= na
    b /= nb
    U, _, Vt = np.linalg.svd(b.T @ a, full_matrices=False)
    br = b @ (U @ Vt)
    return float(1.0 - 0.5 * np.sum((a - br) ** 2))


def run_d1(out_dir: str) -> None:
    import importlib.util

    from data import load
    from score_final import spearman

    spec = importlib.util.spec_from_file_location("ss", os.path.join(ROOT, "scripts", "score_suite.py"))
    assert spec is not None and spec.loader is not None
    ss = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ss)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = [
        ("hier_p05_m10", 0.5, 1.0),
        ("hier_p08_m12", 0.8, 1.2),
        ("hier_p10_m10", 1.0, 1.0),
    ]
    rows = []
    stab_rows = []
    for d in DEV10:
        Xn, lab = load(d)
        X = torch.as_tensor(np.asarray(Xn, np.float32), device=dev)
        n = len(X)
        real = lab is not None and d not in ss.BANDS and len(np.unique(lab)) > 1
        q = torch.as_tensor(np.random.default_rng(0).choice(n, min(5000, n), replace=False), device=dev)
        ref = ss._qknn_dev(X, q, dev)
        side = ss.UnifiedSide(X, np.random.default_rng(0).choice(n, min(10000, n), replace=False), 0, dev)
        if real:
            classes = np.unique(lab)
            ch = torch.as_tensor(np.stack([Xn[lab == c].mean(0) for c in classes]), dtype=torch.float32)
            iu2 = torch.triu_indices(len(classes), len(classes), 1)
            dch = torch.cdist(ch, ch)[iu2[0], iu2[1]]

        for cname, lp, lm in configs:
            embs = []
            n_seeds = 5 if d in ("digits", "mammoth", "satimage", "pbmc10k", "mnist") else 3
            for s in range(n_seeds):
                t0 = time.perf_counter()
                Yn = fit_hier_limune(Xn, lp, lm, seed=s, device=str(dev))
                dt = time.perf_counter() - t0
                embs.append(Yn)
                Y = torch.as_tensor(Yn, device=dev)
                r = dict(data=d, method=cname, seed=s, fit_s=round(dt, 2))
                r["lcmc_raw"] = float((ref[:, :, None] == ss._qknn_dev(Y, q, dev)[:, None, :]).any(2).float().mean()) - 10.0 / (n - 1)
                r.update(side.score(Y))
                if real:
                    cl = torch.as_tensor(np.stack([Yn[lab == c].mean(0) for c in classes]), dtype=torch.float32)
                    r["centroid_spearman"] = spearman(dch, torch.cdist(cl, cl)[iu2[0], iu2[1]])
                rows.append(r)
            # Pairwise Procrustes stability across seeds
            idx_sub = np.random.default_rng(0).choice(n, min(5000, n), replace=False)
            p_r2 = [_procrustes_r2(embs[i][idx_sub], embs[j][idx_sub]) for i in range(len(embs)) for j in range(i + 1, len(embs))]
            stab_rows.append(dict(data=d, method=cname, median_r2=float(np.median(p_r2)), min_r2=float(np.min(p_r2))))
        print(f"D1 scored {d}", flush=True)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(os.path.join(out_dir, "d1_dev10_scores.csv"), index=False)
    df_st = pd.DataFrame(stab_rows)
    df_st.to_csv(os.path.join(out_dir, "d1_dev10_stability.csv"), index=False)

    # Compare against cached v1.0 baselines from results/phase3_dev/scores_mean.csv (ZERO re-runs!)
    base = pd.read_csv(os.path.join(ROOT, "results", "phase3_dev", "scores_mean.csv"))
    base10 = base[(base.data.isin(DEV10)) & (base.method.isin(["limune", "meridian07", "anchormap"]))]
    cols = ["lcmc_raw", "trust", "cont", "knn10", "spearman", "demap", "centroid_spearman", "rnx_auc"]
    agg_new = df_new.groupby(["data", "method"], as_index=False)[cols].mean()
    comb = pd.concat([base10[["data", "method"] + cols], agg_new], ignore_index=True)
    print("\n=== D1 PROTOTYPE vs CACHED v1.0 BASELINES (10 DIVERSE DEV SETS) ===")
    print(comb.groupby("method")[cols].mean().round(4).to_string())
    print("\n=== D1 STABILITY (Procrustes R^2) ===")
    print(df_st.groupby("method")[["median_r2", "min_r2"]].mean().round(4).to_string())


def run_d3(out_dir: str) -> None:
    """Diagnostic for target='auto': compare k_local in (15, 32, 64) + geodesic-margin across sheets & controls."""
    from unroll_battery import CASES, EXTENDED, controls, roll, roll_plus_blobs

    cases_all = dict(CASES, **EXTENDED)
    dev = get_device("cuda" if torch.cuda.is_available() else "cpu")
    test_cases = [
        ("sheet", "standard", roll(seed=0, **cases_all["standard"])[0]),
        ("sheet", "height_d4", roll(seed=0, **cases_all["height_d4"])[0]),
        ("sheet", "holed", roll(seed=0, **cases_all["holed"])[0]),
        ("sheet", "noise0.5", roll(seed=0, **cases_all["noise0.5"])[0]),
        ("sheet", "roll+blobs50d", roll_plus_blobs(seed=0, dim=50)[0]),
        ("sheet", "n60000", roll(seed=0, **cases_all["n60000"])[0]),
    ]
    ctls = controls(0)
    for k_ctl in list(ctls.keys())[:6]:
        test_cases.append(("control", f"ctl:{k_ctl}", ctls[k_ctl]))

    rows = []
    for kind, name, X in test_cases:
        rng = np.random.default_rng(7)
        idx = rng.permutation(len(X))[: min(6000, len(X))]
        n_ho = max(10, int(0.1 * len(idx)))
        ho, tr = idx[:n_ho], idx[n_ho:]
        m_amb = LIMUNE(target="ambient", seed=0, device=str(dev), novelty=False).fit(X[tr])
        m_geo = LIMUNE(target="geodesic", seed=0, device=str(dev), novelty=False).fit(X[tr])
        Y_amb = torch.as_tensor(m_amb.transform(X[ho]), device=dev)
        Y_geo = torch.as_tensor(m_geo.transform(X[ho]), device=dev)
        Xq_a = m_amb.scaler_.transform(X[ho], dev)
        Xq_g = m_geo.scaler_.transform(X[ho], dev)
        row = dict(kind=kind, case=name, n=len(X))
        for kl in (15, 32, 64, 128):
            ra = rnx_auc_cross(Xq_a, m_amb._X, Y_amb, m_amb.embedding_, k_max=kl, per_query=True)
            rg = rnx_auc_cross(Xq_g, m_geo._X, Y_geo, m_geo.embedding_, k_max=kl, per_query=True)
            d = rg - ra
            se = float(d.std() / np.sqrt(len(d)))
            row[f"diff_k{kl}"] = round(float(d.mean()), 4)
            row[f"z_k{kl}"] = round(float(d.mean()) / max(se, 1e-9), 2)
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "d3_auto_diag.csv"), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v02_proto"))
    ap.add_argument("--d1", action="store_true")
    ap.add_argument("--d3", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.d1:
        run_d1(a.out)
    if a.d3:
        run_d3(a.out)


if __name__ == "__main__":
    main()
