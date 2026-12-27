"""Multi-scale neighbour affinities.

P = (1/H) sum_h P^(h), one joint distribution per dyadic neighbourhood size K_h = 2^h, h = 1..H.
Equal weight per octave is the log-uniform (Jeffreys) prior on the scale parameter K.

Fine scales (K_h <= ``k_dense``) are computed on the exact kNN graph, either as symmetric entropic
affinities (SEA; Van Assel, Vayer, Flamary and Courty, NeurIPS 2023) or as t-SNE's row-wise entropic
affinities symmetrised by averaging (EA). Coarse scales (K_h > ``k_dense``) use a fixed random
subsample S_h of size n_h ~ N * k_coarse / K_h: the k_coarse-perplexity neighbourhood among S_h
stands in for the K_h-neighbourhood among all points (a fixed Monte Carlo estimate of the scale-K_h
affinity, so the objective stays deterministic given the seed). Doubly stochastic normalisation is
not used at coarse scales: on the point-to-subsample bipartite support it is infeasible.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import torch

from ._triton import triton_available, triton_entropic_rows
from .knn import IVFIndex, knn


# ----------------------------------------------------------------------------------------------
# Row-wise entropic affinities (t-SNE's perplexity calibration)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def entropic_rows(d2: torch.Tensor, perplexity: float, n_iter: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-stochastic p_ij proportional to exp(-beta_i d2_ij), Shannon entropy log(perplexity) per row.

    ``d2``: (n, k) squared distances. Returns (p, beta) with beta in the units of ``d2``.
    Bisection on log(beta), vectorised over rows.
    """
    n, k = d2.shape
    if triton_available(d2) and 1 < k <= 256:
        return triton_entropic_rows(d2, perplexity)
    target = math.log(min(perplexity, k - 1e-3)) if k > 1 else 0.0
    d = (d2 - d2[:, :1]).double()
    scale = d[:, -1:].clamp_min(1e-12)            # beta is searched relative to each row's spread
    dn = d / scale
    lo = torch.full((n, 1), -20.0, dtype=torch.float64, device=d2.device)
    hi = torch.full((n, 1), 20.0, dtype=torch.float64, device=d2.device)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        beta = torch.exp(mid)
        logits = -beta * dn
        logz = torch.logsumexp(logits, dim=1, keepdim=True)
        p = torch.exp(logits - logz)
        H = logz + beta * (p * dn).sum(1, keepdim=True)
        too_flat = H > target                       # entropy too high: sharpen
        lo = torch.where(too_flat, mid, lo)
        hi = torch.where(too_flat, hi, mid)
    beta = torch.exp(0.5 * (lo + hi))
    logits = -beta * dn
    p = torch.softmax(logits, dim=1)
    return p.float(), (beta / scale).squeeze(1)


# ----------------------------------------------------------------------------------------------
# Symmetric entropic affinities (SNEkhorn) on a sparse symmetric support
# ----------------------------------------------------------------------------------------------
@dataclass
class SEAResult:
    values: torch.Tensor       # (E,) affinity of each undirected edge; rows of the full matrix sum to 1
    max_row_error: float
    max_entropy_error: float   # KKT residual max(entropy deficit, active complementary-slackness error)
    n_iter: int
    mu: torch.Tensor | None = field(default=None, repr=False)
    g: torch.Tensor | None = field(default=None, repr=False)


def _undirected_edges(idx: torch.Tensor, d2: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unique undirected edges {i, j} (i < j) of a directed kNN list, with their squared distances."""
    rows = torch.arange(n, device=idx.device).repeat_interleave(idx.shape[1])
    cols = idx.reshape(-1)
    w = d2.reshape(-1)
    keep = rows != cols
    rows, cols, w = rows[keep], cols[keep], w[keep]
    a = torch.minimum(rows, cols)
    b = torch.maximum(rows, cols)
    key = a * n + b
    key_u, inv = torch.unique(key, return_inverse=True)
    w_u = torch.zeros(key_u.shape[0], device=idx.device, dtype=w.dtype).scatter_reduce(
        0, inv, w, reduce="amin", include_self=False)
    return key_u // n, key_u % n, w_u


def _solve_mu_newton_pcg(
    mu: torch.Tensor,
    g: torch.Tensor,
    ei: torch.Tensor,
    ej: torch.Tensor,
    c_norm: torch.Tensor,
    n: int,
    sinkhorn_steps: int = 4,
    max_newton: int = 10,
    cg_iters: int = 8,
    tol: float = 1e-6,
) -> torch.Tensor:
    """Maximise the strictly concave fixed-temperature dual phi(mu) = sum_i mu_i - sum_e (g_i + g_j) P_e.

    Starts with overflow-free log-domain Sinkhorn steps, then solves the symmetric positive-definite
    signless-Laplacian Newton system (D_w + W) dmu = 1 - r by Jacobi-preconditioned conjugate gradients
    with Armijo backtracking, eliminating synchronous hub-hub oscillations at small temperatures.
    """
    dev = mu.device
    gs = g[ei] + g[ej]
    s_e = 1.0 / gs
    for _ in range(sinkhorn_steps):
        lp = (mu[ei] + mu[ej] - 2.0 * c_norm) * s_e
        m_i = torch.full((n,), -float("inf"), dtype=torch.float64, device=dev)
        m_i.scatter_reduce_(0, ei, lp, reduce="amax", include_self=True)
        m_i.scatter_reduce_(0, ej, lp, reduce="amax", include_self=True)
        pe_i = torch.exp((lp - m_i[ei]).clamp_min(-740.0))
        pe_j = torch.exp((lp - m_i[ej]).clamp_min(-740.0))
        sum_i = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, pe_i).index_add_(0, ej, pe_j)
        log_r = m_i + torch.log(sum_i.clamp_min(1e-300))
        if float(log_r.abs().max()) < tol:
            return mu
        s_num = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, s_e * pe_i).index_add_(0, ej, s_e * pe_j)
        s_bar = (s_num / sum_i.clamp_min(1e-300)).clamp_min(1e-12)
        mu = mu - 0.5 * (log_r / s_bar)

    for _ in range(max_newton):
        lp = (mu[ei] + mu[ej] - 2.0 * c_norm) * s_e
        p = torch.exp(lp.clamp(-740.0, 80.0))
        rs = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, p).index_add_(0, ej, p)
        rhs = 1.0 - rs
        if float(rhs.abs().max()) < tol:
            break
        w = s_e * p
        diag = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, w).index_add_(0, ej, w) + 1e-10
        inv_d = 1.0 / diag
        x = torch.zeros_like(mu)
        r = rhs.clone()
        z = inv_d * r
        p_cg = z.clone()
        rz = float((r * z).sum())
        for _ in range(cg_iters):
            if rz < 1e-24:
                break
            Ap = diag * p_cg + torch.zeros(n, dtype=torch.float64, device=dev).index_add_(
                0, ei, w * p_cg[ej]
            ).index_add_(0, ej, w * p_cg[ei])
            pAp = float((p_cg * Ap).sum())
            if pAp <= 1e-24:
                break
            alpha_cg = rz / pAp
            x = x + alpha_cg * p_cg
            r = r - alpha_cg * Ap
            z = inv_d * r
            rz_new = float((r * z).sum())
            p_cg = z + (rz_new / rz) * p_cg
            rz = rz_new
        f0 = float(mu.sum() - (gs * p).sum())
        slope = float((rhs * x).sum())
        step = 1.0
        for _ in range(10):
            mu_try = mu + step * x
            lp_try = (mu_try[ei] + mu_try[ej] - 2.0 * c_norm) * s_e
            if not bool((lp_try > 80.0).any()):
                f_try = float(mu_try.sum() - (gs * torch.exp(lp_try.clamp_min(-740.0))).sum())
                if f_try >= f0 + 1e-4 * step * max(slope, 0.0):
                    mu = mu_try
                    break
            step *= 0.5
    return mu


@torch.no_grad()
def symmetric_entropic_affinity(
    ei: torch.Tensor,
    ej: torch.Tensor,
    cost: torch.Tensor,
    n: int,
    perplexity: float,
    beta0: torch.Tensor,
    max_iter: int = 220,
    tol_row: float = 1e-4,
    tol_entropy: float = 1e-3,
    warm_start: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> SEAResult:
    """Dual solver for symmetric entropic affinities: min <P, C> s.t. P1 = 1, P = P^T, H(P_i.) >= log(K) + 1.

    Stationarity gives P_ij = exp((mu_i + mu_j - 2 C_ij) / (g_i + g_j)) with g_i >= g_min > 0 the
    inequality multipliers on row entropy (Van Assel et al. 2023). On hubbed high-dimensional graphs,
    central hubs receiving mass from many anti-hubs naturally have Shannon entropy > log(K), so their
    multipliers hit the active boundary g_i = g_min by complementary slackness while non-hub rows satisfy
    Shannon entropy = log(K). Alternates Schur-complement temperature updates (with first-order mu
    compensation -(B_i / A_i) dg_i) and signless-Laplacian Newton-PCG row balancing.
    """
    dev = cost.device
    c = cost.double()
    scale = c.mean().clamp_min(1e-12)
    c_norm = c / scale
    target_sh = math.log(perplexity)

    g0 = (1.0 / (beta0.double().clamp_min(1e-12) * scale)).clamp(1e-3, 1e2)
    g_min = max(float(2e-3 * g0.median().item()), 1e-6)
    if warm_start is not None:
        mu_init, g_init = warm_start
        g = (0.7 * g_init.to(dev, dtype=torch.float64)).clamp_min(g_min)
        mu = _solve_mu_newton_pcg(mu_init.to(dev, dtype=torch.float64), g, ei, ej, c_norm, n, max_newton=8)
    else:
        g = g0.clamp_min(g_min)
        mu = _solve_mu_newton_pcg(torch.zeros(n, dtype=torch.float64, device=dev), g, ei, ej, c_norm, n,
                                  sinkhorn_steps=8, max_newton=8)

    row_err = kkt_ent = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        gs = g[ei] + g[ej]
        s_e = 1.0 / gs
        lp = (mu[ei] + mu[ej] - 2.0 * c_norm) * s_e
        p = torch.exp(lp.clamp(-740.0, 80.0))
        rs = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, p).index_add_(0, ej, p)
        plp = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, p * lp).index_add_(0, ej, p * lp)
        H_sh = torch.log(rs.clamp_min(1e-300)) - plp / rs.clamp_min(1e-300)

        row_err = float((1.0 - rs).abs().max())
        deficit = float((target_sh - H_sh).clamp_min(0.0).max())
        active_err = float(torch.where(g > g_min * 1.001, (target_sh - H_sh).abs(), torch.zeros_like(H_sh)).max())
        kkt_ent = max(deficit, active_err)
        if row_err < tol_row and kkt_ent < tol_entropy:
            break

        sp = s_e * p
        spl = -sp * lp
        spl2 = sp * (lp * lp)
        A = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, sp).index_add_(0, ej, sp)
        B = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, spl).index_add_(0, ej, spl)
        C = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, spl2).index_add_(0, ej, spl2)
        schur = (C - (B * B) / A.clamp_min(1e-30)).clamp_min(0.0)
        dH_dlogg = (g * schur / rs.clamp_min(1e-30)).clamp_min(1e-3)
        dlogg = ((target_sh - H_sh) / dH_dlogg).clamp(-1.0, 1.0)
        g_new = (g * torch.exp(0.85 * dlogg)).clamp(g_min, 1e4)
        mu = mu - (B / A.clamp_min(1e-30)) * (g_new - g)
        g = g_new
        mu = _solve_mu_newton_pcg(mu, g, ei, ej, c_norm, n, sinkhorn_steps=2, max_newton=3, cg_iters=6, tol=tol_row)

    mu = _solve_mu_newton_pcg(mu, g, ei, ej, c_norm, n, sinkhorn_steps=2, max_newton=15, cg_iters=12,
                              tol=0.25 * tol_row)
    gs = g[ei] + g[ej]
    lp = (mu[ei] + mu[ej] - 2.0 * c_norm) / gs
    p = torch.exp(lp.clamp(-740.0, 80.0))
    rs = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, p).index_add_(0, ej, p)
    plp = torch.zeros(n, dtype=torch.float64, device=dev).index_add_(0, ei, p * lp).index_add_(0, ej, p * lp)
    H_sh = torch.log(rs.clamp_min(1e-300)) - plp / rs.clamp_min(1e-300)
    row_err = float((1.0 - rs).abs().max())
    deficit = float((target_sh - H_sh).clamp_min(0.0).max())
    active_err = float(torch.where(g > g_min * 1.001, (target_sh - H_sh).abs(), torch.zeros_like(H_sh)).max())
    kkt_ent = max(deficit, active_err)
    return SEAResult(values=p.float(), max_row_error=row_err, max_entropy_error=kkt_ent, n_iter=it, mu=mu, g=g)


# ----------------------------------------------------------------------------------------------
# Multi-scale mixture
# ----------------------------------------------------------------------------------------------
@dataclass
class MultiScaleAffinity:
    rows: torch.Tensor            # (nnz,) ordered pairs (or upper-triangular i < j if undirected=True)
    cols: torch.Tensor
    vals: torch.Tensor            # joint probabilities (sum to 1 if directed; 2 * sum == 1 if undirected)
    scales: list[int]
    k_dense: int
    k_coarse: int
    subsamples: dict[int, torch.Tensor] = field(default_factory=dict)   # coarse scale -> indices S_h
    diagnostics: dict = field(default_factory=dict)
    coarse_space: str = "input"     # 'input' or 'intrinsic' (coarse kNN in target-space coordinates)
    undirected: bool = False
    scale_weights: list[float] | None = None

    @property
    def plogp(self) -> float:
        if not self.undirected:
            v = self.vals.double()
            return float((v * torch.log(v.clamp_min(1e-300))).sum())
        tot = 0.0
        step = 16_000_000
        for s in range(0, self.vals.shape[0], step):
            vb = self.vals[s:s + step].double()
            tot += 2.0 * float((vb * torch.log(vb.clamp_min(1e-300))).sum().item())
        return tot


def dyadic_scales(n: int, max_scale: str | int | list = "n/4") -> list[int]:
    """Dyadic sizes 2, 4, ..., K_H <= max_scale, or adaptive local-to-mesoscale schedule.
    A list is taken as the explicit set of scales (e.g. [30] for single-scale ablations)."""
    scales, _ = resolve_scales_weights(n, max_scale)
    return scales


def resolve_scales_weights(n: int, max_scale: str | int | list = "adaptive") -> tuple[list[int], list[float]]:
    """Resolve (scales, normalised mixture weights) for ``max_scale``."""
    if isinstance(max_scale, (list, tuple)):
        sc = sorted(int(k) for k in max_scale)
        sc = [K for K in sc if K < n - 1] or [min(2, max(1, n - 2))]
        return sc, [1.0 / len(sc)] * len(sc)
    if max_scale == "adaptive":
        k_hi = min(240, max(15, int(math.sqrt(n))))
        if k_hi <= 25 or n < 676:
            sc = [min(15, max(2, n - 2))]
            w = [1.0]
        elif k_hi <= 80:
            sc = [15, k_hi]
            w = [0.70, 0.30]
        else:
            k_mid = int(round(math.sqrt(15.0 * k_hi)))
            sc = [15, k_mid, k_hi]
            w = [0.60, 0.25, 0.15]
        pairs = [(K, wt) for K, wt in zip(sc, w) if K < n - 1]
        if not pairs:
            return [min(2, max(1, n - 2))], [1.0]
        tot = sum(wt for _, wt in pairs)
        return [K for K, _ in pairs], [wt / tot for _, wt in pairs]
    if isinstance(max_scale, int):
        kmax = float(max_scale)
    elif max_scale == "n/4":
        kmax = n / 4.0
    elif max_scale == "sqrt":
        kmax = math.sqrt(n)
    else:
        raise ValueError(f"max_scale must be an int, 'adaptive', 'n/4' or 'sqrt', got {max_scale!r}")
    H = max(1, int(math.floor(math.log2(max(kmax, 2.0)))))
    sc = [2 ** h for h in range(1, H + 1)]
    sc = [K for K in sc if K < n - 1] or [min(2, max(1, n - 2))]
    return sc, [1.0 / len(sc)] * len(sc)


def _merge(parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], n: int):
    rows = torch.cat([p[0] for p in parts])
    cols = torch.cat([p[1] for p in parts])
    vals = torch.cat([p[2] for p in parts])
    key = rows * n + cols
    key_u, inv = torch.unique(key, return_inverse=True)
    v = torch.zeros(key_u.shape[0], device=vals.device, dtype=torch.float64).index_add_(0, inv, vals.double())
    return key_u // n, key_u % n, v


def _build_megascale_undirected(
    X: torch.Tensor,
    Xc_src: torch.Tensor,
    scales: list[int],
    scale_w: dict[int, float],
    fine: list[int],
    coarse: list[int],
    k_dense: int,
    k_coarse: int,
    knn_method: str,
    seed: int,
    row_prune_tol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    """Bounded-memory upper-triangular (i < j, int32/float32) affinity builder for N > 250,000."""
    from .knn import IVFIndex

    n = X.shape[0]
    dev = X.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bucket_size = 500_000
    n_buckets = (n + bucket_size - 1) // bucket_size
    b_rows: list[list[torch.Tensor]] = [[] for _ in range(n_buckets)]
    b_cols: list[list[torch.Tensor]] = [[] for _ in range(n_buckets)]
    b_vals: list[list[torch.Tensor]] = [[] for _ in range(n_buckets)]

    def _scatter_undir(r_cpu: torch.Tensor, c_cpu: torch.Tensor, v_cpu: torch.Tensor) -> None:
        keep = r_cpu != c_cpu
        if not bool(keep.all()):
            r_cpu, c_cpu, v_cpu = r_cpu[keep], c_cpu[keep], v_cpu[keep]
        u = torch.minimum(r_cpu, c_cpu)
        w = torch.maximum(r_cpu, c_cpu)
        if n_buckets == 1:
            b_rows[0].append(u)
            b_cols[0].append(w)
            b_vals[0].append(v_cpu)
            return
        bid = torch.div(u, bucket_size, rounding_mode="floor")
        order = torch.argsort(bid)
        u_s, w_s, v_s = u[order], w[order], v_cpu[order]
        counts = torch.bincount(bid.long(), minlength=n_buckets).tolist()
        pos = 0
        for b_idx, cnt in enumerate(counts):
            if cnt > 0:
                b_rows[b_idx].append(u_s[pos:pos + cnt])
                b_cols[b_idx].append(w_s[pos:pos + cnt])
                b_vals[b_idx].append(v_s[pos:pos + cnt])
                pos += cnt

    if fine:
        k_fine = min(n - 1, 3 * max(fine))
        use_ivf = knn_method in ("auto", "ivf")
        ivf = IVFIndex.build(X, n_probe=24, seed=seed) if use_ivf else None
        q_step = 262_144
        w_fine_min = min(scale_w[K] for K in fine)
        for q0 in range(0, n, q_step):
            q1 = min(n, q0 + q_step)
            m = q1 - q0
            if ivf is not None:
                excl = torch.arange(q0, q1, device=dev, dtype=torch.long)
                d2, idx = ivf.query(X[q0:q1], k_fine, exclude_ids=excl)
            else:
                d2, idx = knn(X, k_fine + 1, query=X[q0:q1], method="exact")
                self_m = idx == torch.arange(q0, q1, device=dev)[:, None]
                d2 = torch.where(self_m, torch.full_like(d2, float("inf")), d2)
                ord_f = torch.argsort(d2, dim=1)[:, :k_fine]
                d2 = torch.gather(d2, 1, ord_f)
                idx = torch.gather(idx, 1, ord_f)
            p_acc = torch.zeros((m, k_fine), device=dev, dtype=torch.float32)
            for K in fine:
                kk = min(k_fine, 3 * K)
                p_k, _ = entropic_rows(d2[:, :kk], K)
                p_acc[:, :kk] += p_k * (scale_w[K] / (2.0 * n))
            mask = p_acc >= (row_prune_tol * w_fine_min / (2.0 * n))
            r_loc, c_loc = torch.nonzero(mask, as_tuple=True)
            r_g = (r_loc + q0).to(torch.int32).cpu()
            c_g = idx[r_loc, c_loc].to(torch.int32).cpu()
            v_g = p_acc[r_loc, c_loc].float().cpu()
            _scatter_undir(r_g, c_g, v_g)
            del d2, idx, p_acc
        del ivf

    subsamples: dict[int, torch.Tensor] = {}
    for K in coarse:
        n_h = max(int(math.ceil(n * k_coarse / K)), 3 * k_coarse + 2)
        S = torch.randperm(n, generator=gen)[:n_h].to(dev)
        subsamples[K] = S
        kc = min(3 * k_coarse, n_h - 1)
        ref_S = Xc_src[S]
        use_ivf_c = knn_method in ("auto", "ivf") and n_h > 65_536
        ivf_c = IVFIndex.build(ref_S, n_probe=20, seed=seed + K) if use_ivf_c else None
        q_step = 262_144
        w_k = scale_w[K]
        for q0 in range(0, n, q_step):
            q1 = min(n, q0 + q_step)
            if ivf_c is not None:
                d2c, ic = ivf_c.query(Xc_src[q0:q1], kc + 1)
            else:
                d2c, ic = knn(ref_S, kc + 1, query=Xc_src[q0:q1], method="exact")
            gi = S[ic]
            is_self = gi == torch.arange(q0, q1, device=dev)[:, None]
            d2c = torch.where(is_self, torch.full_like(d2c, float("inf")), d2c)
            order = torch.argsort(d2c, dim=1)[:, :kc]
            d2c = torch.gather(d2c, 1, order)
            gi = torch.gather(gi, 1, order)
            p_rows, _ = entropic_rows(d2c, k_coarse)
            mask = p_rows >= row_prune_tol
            r_loc, c_loc = torch.nonzero(mask, as_tuple=True)
            r_g = (r_loc + q0).to(torch.int32).cpu()
            c_g = gi[r_loc, c_loc].to(torch.int32).cpu()
            v_g = (p_rows[r_loc, c_loc] * (w_k / (2.0 * n))).float().cpu()
            _scatter_undir(r_g, c_g, v_g)
            del d2c, ic, gi, p_rows
        del ivf_c

    out_r, out_c, out_v = [], [], []
    total_mass = 0.0
    merge_dev = dev if dev.type == "cuda" else torch.device("cpu")
    for b_idx in range(n_buckets):
        if not b_rows[b_idx]:
            continue
        rb = torch.cat(b_rows[b_idx]).to(merge_dev, dtype=torch.long)
        cb = torch.cat(b_cols[b_idx]).to(merge_dev, dtype=torch.long)
        vb = torch.cat(b_vals[b_idx]).to(merge_dev, dtype=torch.float32)
        b_rows[b_idx].clear()
        b_cols[b_idx].clear()
        b_vals[b_idx].clear()
        base = b_idx * bucket_size
        key = (rb - base) * n + cb
        key_u, inv = torch.unique(key, return_inverse=True)
        v_u = torch.zeros(key_u.shape[0], device=merge_dev, dtype=torch.float32).index_add_(0, inv, vb)
        r_u = (torch.div(key_u, n, rounding_mode="floor") + base).to(torch.int32)
        c_u = (key_u % n).to(torch.int32)
        total_mass += 2.0 * float(v_u.sum(dtype=torch.float64).item())
        if n <= 1_000_000:
            out_r.append(r_u)
            out_c.append(c_u)
            out_v.append(v_u)
        else:
            out_r.append(r_u.cpu())
            out_c.append(c_u.cpu())
            out_v.append(v_u.cpu())
        del rb, cb, vb, key, key_u, inv, v_u, r_u, c_u

    u_rows = torch.cat(out_r)
    u_cols = torch.cat(out_c)
    u_vals = torch.cat(out_v) / max(total_mass, 1e-30)
    if n > 1_000_000 and dev.type == "cuda":
        u_rows, u_cols, u_vals = u_rows.pin_memory(), u_cols.pin_memory(), u_vals.pin_memory()
    return u_rows, u_cols, u_vals, subsamples


@torch.no_grad()
def multiscale_affinities(
    X: torch.Tensor,
    max_scale: str | int | list = "adaptive",
    k_dense: int = 64,
    k_coarse: int = 12,
    affinity: str = "ea",
    seed: int = 0,
    sea_kwargs: dict | None = None,
    X_coarse: torch.Tensor | None = None,
    knn_method: str = "auto",
    megascale_threshold: int = 250_000,
) -> MultiScaleAffinity:
    """``X_coarse`` (optional): coordinates in which coarse-scale neighbourhoods are measured. With an
    intrinsic global target (geodesic, diffusion) these are intrinsic coordinates, so the coarse scales
    of P and the global term describe the same geometry; fine scales always use X."""
    if affinity not in ("ea", "sea"):
        raise ValueError(f"affinity must be 'sea' or 'ea', got {affinity!r}")
    if knn_method not in ("auto", "exact", "ivf"):
        raise ValueError(f"knn_method must be 'auto', 'exact' or 'ivf', got {knn_method!r}")
    n = X.shape[0]
    Xc_src = X if X_coarse is None else X_coarse
    dev = X.device
    scales, weights = resolve_scales_weights(n, max_scale)
    scale_w = {K: wt for K, wt in zip(scales, weights)}
    fine = [K for K in scales if K <= k_dense]
    coarse = [K for K in scales if K > k_dense]
    diag: dict = {"scales": scales, "scale_weights": weights, "sea": {}}

    if n > megascale_threshold and affinity == "ea":
        u_rows, u_cols, u_vals, subsamples = _build_megascale_undirected(
            X, Xc_src, scales, scale_w, fine, coarse, k_dense, k_coarse, knn_method, seed
        )
        return MultiScaleAffinity(
            rows=u_rows, cols=u_cols, vals=u_vals, scales=scales, k_dense=k_dense,
            k_coarse=k_coarse, subsamples=subsamples, diagnostics=diag,
            coarse_space="input" if X_coarse is None else "intrinsic", undirected=True,
            scale_weights=weights,
        )

    parts = []
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if fine:
        min_sea_k = 48 if affinity == "sea" else 0
        k_fine = min(n - 1, max(3 * max(fine), min_sea_k))
        d2, idx = knn(X, k_fine, exclude_self=True, method=knn_method, seed=seed)
        if affinity == "ea":
            p_acc = torch.zeros((n, k_fine), device=dev, dtype=torch.float64)
            for K in fine:
                kk = min(k_fine, 3 * K)
                p_rows, _ = entropic_rows(d2[:, :kk], K)
                p_acc[:, :kk] += p_rows.double() * (scale_w[K] / (2 * n))
            r = torch.arange(n, device=dev).repeat_interleave(k_fine)
            c = idx.reshape(-1)
            v = p_acc.reshape(-1)
            nz = v > 0.0
            r, c, v = r[nz], c[nz], v[nz]
            parts += [(r, c, v), (c, r, v)]
        else:
            ei, ej, cost = _undirected_edges(idx, d2, n)
            warm: tuple[torch.Tensor, torch.Tensor] | None = None
            # Coarse-to-fine homotopy continuation across fine dyadic scales
            for K in reversed(fine):
                kk = min(k_fine, 3 * K)
                _, beta = entropic_rows(d2[:, :kk], K)
                res = symmetric_entropic_affinity(ei, ej, cost, n, K, beta, warm_start=warm, **(sea_kwargs or {}))
                if res.mu is not None and res.g is not None:
                    warm = (res.mu, res.g)
                diag["sea"][K] = dict(row_err=res.max_row_error, entropy_err=res.max_entropy_error,
                                      n_iter=res.n_iter)
                if res.max_row_error > 1e-2 or res.max_entropy_error > 5e-2:
                    warnings.warn(f"SEA at perplexity {K} did not converge (max row error {res.max_row_error:.2g}, "
                                  f"max entropy error {res.max_entropy_error:.2g}); consider affinity='ea'",
                                  RuntimeWarning, stacklevel=2)
                v = res.values.double() * (scale_w[K] / n)
                parts += [(ei, ej, v), (ej, ei, v)]

    subsamples = {}
    for K in coarse:
        n_h = max(int(math.ceil(n * k_coarse / K)), 3 * k_coarse + 2)
        S = torch.randperm(n, generator=gen)[:n_h].to(dev)
        subsamples[K] = S
        kc = min(3 * k_coarse, n_h - 1)
        d2c, ic = knn(Xc_src[S], kc + 1, query=Xc_src, method=knn_method, seed=seed + K)
        gi = S[ic]                                            # global indices of the candidates
        is_self = gi == torch.arange(n, device=dev)[:, None]
        # drop the point itself (present when i is in S_h): push it to the end, keep kc columns
        d2c = torch.where(is_self, torch.full_like(d2c, float("inf")), d2c)
        order = torch.argsort(d2c, dim=1)[:, :kc]
        d2c = torch.gather(d2c, 1, order)
        gi = torch.gather(gi, 1, order)
        p_rows, _ = entropic_rows(d2c, k_coarse)
        r = torch.arange(n, device=dev).repeat_interleave(kc)
        c = gi.reshape(-1)
        v = p_rows.reshape(-1).double() * (scale_w[K] / (2 * n))
        parts += [(r, c, v), (c, r, v)]

    rows, cols, vals = _merge(parts, n)
    vals = vals / vals.sum()
    return MultiScaleAffinity(rows=rows, cols=cols, vals=vals.float(), scales=scales, k_dense=k_dense,
                              k_coarse=k_coarse, subsamples=subsamples, diagnostics=diag,
                              coarse_space="input" if X_coarse is None else "intrinsic", undirected=False,
                              scale_weights=weights)


def _merge_row_duplicates(all_cols: torch.Tensor, all_vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge duplicate reference indices within each query row by summing their probabilities.

    Trailing padding slots (when rows have slightly different unique counts) carry zero probability.
    """
    m, c_tot = all_cols.shape
    if c_tot <= 1:
        return all_cols, all_vals
    cols_s, perm = all_cols.sort(dim=1)
    vals_s = all_vals.gather(1, perm)
    new_grp = (cols_s[:, 1:] != cols_s[:, :-1]).long()
    grp = torch.cat([torch.zeros((m, 1), dtype=torch.long, device=all_cols.device), new_grp.cumsum(dim=1)], dim=1)
    c_out = int(grp[:, -1].max().item()) + 1
    if c_out == c_tot:
        return cols_s, vals_s
    out_probs = torch.zeros((m, c_out), dtype=vals_s.dtype, device=all_vals.device)
    out_probs.scatter_add_(1, grp, vals_s)
    out_cols = cols_s[:, :1].expand(m, c_out).clone()
    out_cols.scatter_(1, grp, cols_s)
    return out_cols, out_probs


@torch.no_grad()
def conditional_affinities(
    query: torch.Tensor,
    ref: torch.Tensor,
    msa: MultiScaleAffinity,
    query_coarse: torch.Tensor | None = None,
    ref_coarse: torch.Tensor | None = None,
    ivf_fine: IVFIndex | None = None,
    ivf_coarse: dict[int, IVFIndex] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-scale conditional distribution p(. | x_*) over reference points for new queries.

    Same scales and subsamples as the fit; row-wise entropic affinities per scale, averaged with
    weight 1/H. Returns (cols (m, c), probs (m, c)) with rows summing to 1 and duplicates merged by sum.
    """
    fine = [K for K in msa.scales if K <= msa.k_dense]
    coarse = [K for K in msa.scales if K > msa.k_dense]
    wts = msa.scale_weights or ([1.0 / len(msa.scales)] * len(msa.scales))
    scale_w = {K: wt for K, wt in zip(msa.scales, wts)}
    cols, vals = [], []
    if fine:
        k_fine = min(ref.shape[0], 3 * max(fine))
        if ivf_fine is not None:
            d2, idx = ivf_fine.query(query, k_fine)
        else:
            d2, idx = knn(ref, k_fine, query=query)
        p_fine = torch.zeros((query.shape[0], k_fine), dtype=torch.float32, device=query.device)
        for K in fine:
            kk = min(k_fine, 3 * K)
            p, _ = entropic_rows(d2[:, :kk], K)
            p_fine[:, :kk] += p * scale_w[K]
        cols.append(idx)
        vals.append(p_fine)
    for K in coarse:
        S = msa.subsamples[K]
        kc = min(3 * msa.k_coarse, S.shape[0])
        rc, qc = (ref, query) if ref_coarse is None else (ref_coarse, query_coarse)
        if ivf_coarse is not None and K in ivf_coarse:
            d2c, ic = ivf_coarse[K].query(qc, kc)
        else:
            d2c, ic = knn(rc[S], kc, query=qc)
        p, _ = entropic_rows(d2c, msa.k_coarse)
        cols.append(S[ic])
        vals.append(p * scale_w[K])
    if len(cols) == 1:
        return cols[0], vals[0]
    return _merge_row_duplicates(torch.cat(cols, dim=1), torch.cat(vals, dim=1))
