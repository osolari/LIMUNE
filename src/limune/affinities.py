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

from .knn import knn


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
    max_entropy_error: float
    n_iter: int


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


def symmetric_entropic_affinity(
    ei: torch.Tensor,
    ej: torch.Tensor,
    cost: torch.Tensor,
    n: int,
    perplexity: float,
    beta0: torch.Tensor,
    max_iter: int = 1000,
    lr: float = 0.05,
    tol_row: float = 1e-3,
    tol_entropy: float = 1e-2,
) -> SEAResult:
    """Dual ascent for min <P, C> s.t. P1 = 1, P = P^T, H(P_i.) >= log(perplexity) + 1.

    Stationarity gives P_ij = exp((mu_i + mu_j - 2 C_ij) / (g_i + g_j)) with g >= 0 the entropy
    multipliers and mu the marginal multipliers (Van Assel et al. 2023). The dual is concave; its
    gradients are 1 - rowsum_i (mu) and log(perplexity) + 1 - H_i (g), with H(p) = -sum p (log p - 1).
    Adam ascent on (mu, log g), initialised from the row-wise entropic solution (g_i = 1 / beta_i).
    """
    dev = cost.device
    c = cost.double()
    scale = c.mean().clamp_min(1e-12)
    c = c / scale
    target = math.log(perplexity) + 1.0
    g0 = (1.0 / (beta0.double() * scale)).clamp(1e-6, 1e6)
    # mu_i = -g_i log Z_i with Z_i the row normaliser of exp(-C / g_i): a symmetric first guess
    z = torch.zeros(n, dtype=torch.float64, device=dev)
    z.index_add_(0, ei, torch.exp(-c / g0[ei]))
    z.index_add_(0, ej, torch.exp(-c / g0[ej]))
    mu = -g0 * torch.log(z.clamp_min(1e-300))
    gbar = g0.median()                             # mu is optimised in units of a typical temperature,
    logg = torch.log(g0).clone()                   # so one Adam step moves log P by O(lr) everywhere
    params = torch.stack([mu / gbar, logg])        # (2, n)
    m = torch.zeros_like(params)
    v = torch.zeros_like(params)
    b1, b2, eps = 0.9, 0.999, 1e-12
    row_err = ent_err = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        mu, logg = params[0] * gbar, params[1]
        g = torch.exp(logg)
        logp = (mu[ei] + mu[ej] - 2.0 * c) / (g[ei] + g[ej])
        p = torch.exp(logp)
        rs = torch.zeros(n, dtype=torch.float64, device=dev)
        rs.index_add_(0, ei, p).index_add_(0, ej, p)
        h_e = p * (1.0 - logp)
        H = torch.zeros(n, dtype=torch.float64, device=dev)
        H.index_add_(0, ei, h_e).index_add_(0, ej, h_e)
        g_mu = 1.0 - rs
        g_g = (target - H) * g                      # chain rule through log g
        row_err = float(g_mu.abs().max())
        ent_err = float((H - target).abs().max())
        if row_err < tol_row and ent_err < tol_entropy:
            break
        grad = torch.stack([g_mu, g_g])
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad * grad
        mhat = m / (1 - b1 ** it)
        vhat = v / (1 - b2 ** it)
        params = params + lr * mhat / (vhat.sqrt() + eps)   # ascent
    mu, logg = params[0] * gbar, params[1]
    g = torch.exp(logg)
    p = torch.exp((mu[ei] + mu[ej] - 2.0 * c) / (g[ei] + g[ej]))
    return SEAResult(values=p.float(), max_row_error=row_err, max_entropy_error=ent_err, n_iter=it)


# ----------------------------------------------------------------------------------------------
# Multi-scale mixture
# ----------------------------------------------------------------------------------------------
@dataclass
class MultiScaleAffinity:
    rows: torch.Tensor            # (nnz,) ordered pairs (both directions stored)
    cols: torch.Tensor
    vals: torch.Tensor            # joint probabilities, sum to 1
    scales: list[int]
    k_dense: int
    k_coarse: int
    subsamples: dict[int, torch.Tensor] = field(default_factory=dict)   # coarse scale -> indices S_h
    diagnostics: dict = field(default_factory=dict)
    coarse_space: str = "input"     # 'input' or 'intrinsic' (coarse kNN in target-space coordinates)

    @property
    def plogp(self) -> float:
        v = self.vals.double()
        return float((v * torch.log(v.clamp_min(1e-300))).sum())


def dyadic_scales(n: int, max_scale: str | int | list = "n/4") -> list[int]:
    """Dyadic sizes 2, 4, ..., K_H <= max_scale. A list is taken as the explicit set of scales
    (e.g. [30] for single-scale, t-SNE-like affinities in ablations)."""
    if isinstance(max_scale, (list, tuple)):
        return sorted(int(k) for k in max_scale)
    if isinstance(max_scale, int):
        kmax = max_scale
    elif max_scale == "n/4":
        kmax = n / 4
    elif max_scale == "sqrt":
        kmax = math.sqrt(n)
    else:
        raise ValueError(f"max_scale must be an int, 'n/4' or 'sqrt', got {max_scale!r}")
    H = max(1, int(math.floor(math.log2(max(kmax, 2)))))
    return [2 ** h for h in range(1, H + 1)]


def _merge(parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], n: int):
    rows = torch.cat([p[0] for p in parts])
    cols = torch.cat([p[1] for p in parts])
    vals = torch.cat([p[2] for p in parts])
    key = rows * n + cols
    key_u, inv = torch.unique(key, return_inverse=True)
    v = torch.zeros(key_u.shape[0], device=vals.device, dtype=torch.float64).index_add_(0, inv, vals.double())
    return key_u // n, key_u % n, v


@torch.no_grad()
def multiscale_affinities(
    X: torch.Tensor,
    max_scale: str | int | list = "n/4",
    k_dense: int = 32,
    k_coarse: int = 8,
    affinity: str = "ea",
    seed: int = 0,
    sea_kwargs: dict | None = None,
    X_coarse: torch.Tensor | None = None,
) -> MultiScaleAffinity:
    """``X_coarse`` (optional): coordinates in which coarse-scale neighbourhoods are measured. With an
    intrinsic global target (geodesic, diffusion) these are intrinsic coordinates, so the coarse scales
    of P and the global term describe the same geometry; fine scales always use X."""
    n = X.shape[0]
    Xc_src = X if X_coarse is None else X_coarse
    dev = X.device
    scales = dyadic_scales(n, max_scale)
    scales = [K for K in scales if K < n - 1] or [min(2, n - 2)]
    fine = [K for K in scales if K <= k_dense]
    coarse = [K for K in scales if K > k_dense]
    w_scale = 1.0 / len(scales)
    parts = []
    diag: dict = {"scales": scales, "sea": {}}
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if fine:
        k_fine = min(n - 1, 3 * max(fine))
        d2, idx = knn(X, k_fine, exclude_self=True)
        for K in fine:
            kk = min(k_fine, 3 * K)
            dK, iK = d2[:, :kk], idx[:, :kk]
            p_rows, beta = entropic_rows(dK, K)
            if affinity == "ea":
                r = torch.arange(n, device=dev).repeat_interleave(kk)
                c = iK.reshape(-1)
                v = p_rows.reshape(-1).double() * (w_scale / (2 * n))
                parts += [(r, c, v), (c, r, v)]
            elif affinity == "sea":
                ei, ej, cost = _undirected_edges(iK, dK, n)
                res = symmetric_entropic_affinity(ei, ej, cost, n, K, beta, **(sea_kwargs or {}))
                diag["sea"][K] = dict(row_err=res.max_row_error, entropy_err=res.max_entropy_error,
                                      n_iter=res.n_iter)
                if res.max_row_error > 1e-2 or res.max_entropy_error > 5e-2:
                    warnings.warn(f"SEA at perplexity {K} did not converge (max row error {res.max_row_error:.2g}, "
                                  f"max entropy error {res.max_entropy_error:.2g}); consider affinity='ea'",
                                  RuntimeWarning, stacklevel=2)
                v = res.values.double() * (w_scale / n)
                parts += [(ei, ej, v), (ej, ei, v)]
            else:
                raise ValueError(f"affinity must be 'sea' or 'ea', got {affinity!r}")

    subsamples = {}
    for K in coarse:
        n_h = max(int(math.ceil(n * k_coarse / K)), 3 * k_coarse + 2)
        S = torch.randperm(n, generator=gen)[:n_h].to(dev)
        subsamples[K] = S
        kc = min(3 * k_coarse, n_h - 1)
        d2c, ic = knn(Xc_src[S], kc + 1, query=Xc_src)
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
        v = p_rows.reshape(-1).double() * (w_scale / (2 * n))
        parts += [(r, c, v), (c, r, v)]

    rows, cols, vals = _merge(parts, n)
    vals = vals / vals.sum()
    return MultiScaleAffinity(rows=rows, cols=cols, vals=vals.float(), scales=scales, k_dense=k_dense,
                              k_coarse=k_coarse, subsamples=subsamples, diagnostics=diag,
                              coarse_space="input" if X_coarse is None else "intrinsic")


@torch.no_grad()
def conditional_affinities(
    query: torch.Tensor,
    ref: torch.Tensor,
    msa: MultiScaleAffinity,
    query_coarse: torch.Tensor | None = None,
    ref_coarse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-scale conditional distribution p(. | x_*) over reference points for new queries.

    Same scales and subsamples as the fit; row-wise entropic affinities per scale, averaged with
    weight 1/H. Returns (cols (m, c), probs (m, c)) with rows summing to 1 (duplicates merged by sum).
    """
    fine = [K for K in msa.scales if K <= msa.k_dense]
    coarse = [K for K in msa.scales if K > msa.k_dense]
    w_scale = 1.0 / len(msa.scales)
    cols, vals = [], []
    if fine:
        k_fine = min(ref.shape[0], 3 * max(fine))
        d2, idx = knn(ref, k_fine, query=query)
        for K in fine:
            kk = min(k_fine, 3 * K)
            p, _ = entropic_rows(d2[:, :kk], K)
            cols.append(idx[:, :kk])
            vals.append(p * w_scale)
    for K in coarse:
        S = msa.subsamples[K]
        kc = min(3 * msa.k_coarse, S.shape[0])
        rc, qc = (ref, query) if ref_coarse is None else (ref_coarse, query_coarse)
        d2c, ic = knn(rc[S], kc, query=qc)
        p, _ = entropic_rows(d2c, msa.k_coarse)
        cols.append(S[ic])
        vals.append(p * w_scale)
    return torch.cat(cols, dim=1), torch.cat(vals, dim=1)
