"""Point-to-landmark target distances for the global term, classical-scaling initialisation,
and exact out-of-sample Nyström and Landmark-MDS extensions.

ambient   : Euclidean distance in the (preprocessed) input space.
geodesic  : shortest paths on the symmetrised kNN graph with Euclidean edge lengths (Isomap; the
            same construction as DEMaP), disconnected components joined by closest-point bridges
            so multi-component geometry never detours through a star spanning tree.
diffusion : spectral random-walk distance on an adaptive Coifman-Lafon (alpha = 1) density-normalised
            Markov operator, weighted by truncated commute-time scaling sqrt(lambda_l / (1 - lambda_l))
            so coordinate units match geodesic length [length]^1 (or optional 'dpt' scaling
            lambda_l / (1 - lambda_l) of Haghverdi et al. 2016), extended to new queries by the
            exact Coifman-Lafon Nyström eigenfunction formula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.sparse.linalg import eigsh

from .knn import knn


@torch.no_grad()
def ambient_targets(X: torch.Tensor, landmarks: torch.Tensor, block: int = 65536) -> torch.Tensor:
    out = torch.empty(X.shape[0], landmarks.shape[0], device=X.device, dtype=torch.float32)
    XL = X[landmarks]
    for s in range(0, X.shape[0], block):
        out[s:s + block] = torch.cdist(X[s:s + block], XL)
    return out


@torch.no_grad()
def regular_pair_graph(n: int, k_pairs: int, seed: int, device: torch.device) -> torch.Tensor:
    """Sample a fixed deterministic (n, k) peer index array with peers[i, m] != i.

    Symmetrising each edge (i, peers[i, m]) gives a regular-degree global pair graph where every
    point has expected degree 2*k (eliminating the N/L hub-degree asymmetry of bipartite landmarks).
    """
    k = min(int(k_pairs), max(1, n - 1))
    gen = torch.Generator(device="cpu").manual_seed(seed + 13)
    if n <= 1_000_000:
        peers = torch.randint(0, n - 1, (n, k), generator=gen, dtype=torch.int32)
        ar = torch.arange(n, dtype=torch.int32)[:, None]
        peers = torch.where(peers >= ar, peers + 1, peers)
        return peers.to(device)
    peers = torch.empty((n, k), dtype=torch.int32)
    step = 250_000
    for s in range(0, n, step):
        e = min(n, s + step)
        pb = torch.randint(0, n - 1, (e - s, k), generator=gen, dtype=torch.int32)
        ar = torch.arange(s, e, dtype=torch.int32)[:, None]
        peers[s:e] = torch.where(pb >= ar, pb + 1, pb)
    return peers


@torch.no_grad()
def pair_targets(X: torch.Tensor, peers: torch.Tensor, block: int = 4096) -> torch.Tensor:
    """Compute Euclidean distances ||X[i] - X[peers[i, m]]||_2 in bounded-memory blocks."""
    n, k = peers.shape
    dev = X.device
    out_dev = peers.device
    out = torch.empty((n, k), device=out_dev, dtype=torch.float32)
    # Keep temporary (block, k, d) tensor under ~128 MB
    d = X.shape[1]
    blk = max(256, min(block, int(32_000_000 // max(k * d, 1))))
    for s in range(0, n, blk):
        e = min(n, s + blk)
        pb = peers[s:e].to(dev).long()
        xi = X[s:e]
        xj = X[pb]
        dist = (xi[:, None, :] - xj).norm(dim=-1)
        out[s:e] = dist.to(out_dev)
    return out


def _knn_graph(X: torch.Tensor, k: int) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    d2, idx = knn(X, k, exclude_self=True)
    n = X.shape[0]
    d = d2.clamp_min(0).sqrt().cpu().numpy().astype(np.float64)
    idx_np = idx.cpu().numpy()
    rows = np.repeat(np.arange(n), idx_np.shape[1])
    A = sparse.csr_matrix((d.ravel() + 1e-12, (rows, idx_np.ravel())), shape=(n, n))
    A = A.maximum(A.T).tocsr()
    return A, d, idx_np


def _connect(
    X: torch.Tensor,
    A: sparse.csr_matrix,
    seed: int = 0,
    per_comp: int = 512,
    max_all_pairs: int = 64,
    k_comp: int = 4,
) -> sparse.csr_matrix:
    """Connect disconnected kNN components via closest-point bridges.

    When ``n_comp <= max_all_pairs``, adds the closest-point bridge between every pair of components
    so inter-component paths obey ambient triangle geometry rather than detouring through a star MST
    over an unrolled manifold. Above ``max_all_pairs``, unions the component MST with each component's
    ``k_comp`` nearest components.
    """
    n_comp, lab = connected_components(A, directed=False)
    if n_comp == 1:
        return A
    rng = np.random.default_rng(seed)
    reps = []
    for c in range(n_comp):
        m = np.flatnonzero(lab == c)
        reps.append(m if len(m) <= per_comp else rng.choice(m, per_comp, replace=False))
    D = np.full((n_comp, n_comp), np.inf, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    pair: dict[tuple[int, int], tuple[int, int]] = {}
    for a in range(n_comp):
        Xa = X[torch.as_tensor(reps[a], device=X.device)]
        for b in range(a + 1, n_comp):
            Xb = X[torch.as_tensor(reps[b], device=X.device)]
            dm = torch.cdist(Xa, Xb)
            j = int(torch.argmin(dm))
            w = float(dm.view(-1)[j]) + 1e-12
            D[a, b] = D[b, a] = w
            pair[(a, b)] = (int(reps[a][j // dm.shape[1]]), int(reps[b][j % dm.shape[1]]))

    edges_to_add: set[tuple[int, int]] = set()
    if n_comp <= max_all_pairs:
        for a in range(n_comp):
            for b in range(a + 1, n_comp):
                edges_to_add.add((a, b))
    else:
        D_fin = np.where(np.isfinite(D), D, 0.0)
        T = minimum_spanning_tree(sparse.csr_matrix(D_fin)).tocoo()
        for a, b in zip(T.row, T.col):
            edges_to_add.add((int(min(a, b)), int(max(a, b))))
        kk = min(k_comp, n_comp - 1)
        for a in range(n_comp):
            nn = np.argsort(D[a])[1:kk + 1]
            for b in nn:
                edges_to_add.add((int(min(a, b)), int(max(a, b))))

    r, c, v = [], [], []
    for a, b in sorted(edges_to_add):
        i, j = pair[(a, b)]
        w = D[a, b]
        r += [i, j]
        c += [j, i]
        v += [w, w]
    return (A + sparse.csr_matrix((v, (r, c)), shape=A.shape)).tocsr()


def geodesic_targets(X: torch.Tensor, landmarks: torch.Tensor, k: int = 15, seed: int = 0) -> torch.Tensor:
    A, _, _ = _knn_graph(X, k)
    A = _connect(X, A, seed)
    D = dijkstra(A, directed=False, indices=landmarks.cpu().numpy())
    return torch.as_tensor(D.T, dtype=torch.float32, device=X.device)


def developability_diagnostics(
    X: torch.Tensor,
    k: int = 15,
    n_sub: int = 4000,
    n_lm: int = 128,
    seed: int = 0,
    flat_thresh: float = 0.93,
    gain_thresh: float = 0.04,
    stretch_thresh: float = 1.60,
) -> dict:
    """Test whether any major connected component of ``X`` is a folded developable 2-D sheet.

    By Gauss's Theorema Egregium, a simply connected (or punctured) developable surface has zero
    Gaussian curvature so its pairwise geodesic distance matrix ``D_G`` embeds nearly isometrically
    into R^2 (high 2-D classical-MDS correlation ``geo_r``), while extrinsic folding makes ``D_G``
    strongly disagree with ambient chord distances ``D_E`` (large ``r_gain = geo_r - amb_r`` and
    90th-percentile stretch ``q_{0.90}(D_G / D_E)``). Closed or curved manifolds (spheres, tori,
    cylinders, helicoids, saddles) and high-dimensional clouds fail at least one of these two
    scale-invariant criteria.
    """
    n = X.shape[0]
    rng = np.random.default_rng(seed + 7)
    if n > n_sub:
        sub = torch.as_tensor(np.sort(rng.choice(n, n_sub, replace=False)), device=X.device, dtype=torch.long)
        Xs = X[sub]
    else:
        Xs = X
    ns = Xs.shape[0]
    if ns < max(k + 2, 64):
        return dict(is_developable=False, geo_r=0.0, amb_r=1.0, r_gain=0.0, stretch90=1.0, eig2=0.0, comp_frac=0.0)

    A, _, _ = _knn_graph(Xs, min(k, ns - 1))
    _, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    X_np = Xs.detach().cpu().numpy().astype(np.float64)
    best: dict | None = None
    for c in np.argsort(-sizes)[:4]:
        frac = float(sizes[c]) / ns
        if frac < 0.15 or sizes[c] < 100:
            continue
        members = np.flatnonzero(lab == c)
        Ac = A[members][:, members]
        Xc = X_np[members]
        L = min(n_lm, len(members))
        lm = np.sort(rng.choice(len(members), L, replace=False))
        DG = dijkstra(Ac, directed=False, indices=lm)[:, lm]
        DG = 0.5 * (DG + DG.T)
        DE = np.linalg.norm(Xc[lm][:, None, :] - Xc[lm][None, :, :], axis=-1)
        iu = np.triu_indices(L, k=1)
        dg, de = DG[iu], DE[iu]
        D2 = DG ** 2
        J = np.eye(L) - 1.0 / L
        B = -0.5 * J @ D2 @ J
        lam, V = np.linalg.eigh(B)
        order = np.argsort(-lam)
        lam, V = lam[order], V[:, order]
        pos = np.maximum(lam, 0.0)
        eig2 = float((pos[0] + pos[1]) / max(float(pos.sum()), 1e-30))
        Y2 = V[:, :2] * np.sqrt(np.maximum(lam[:2], 0.0))[None, :]
        D_mds2 = np.linalg.norm(Y2[:, None, :] - Y2[None, :, :], axis=-1)[iu]
        geo_r = float(np.corrcoef(dg, D_mds2)[0, 1]) if np.std(D_mds2) > 0 and np.std(dg) > 0 else 0.0
        amb_r = float(np.corrcoef(dg, de)[0, 1]) if np.std(de) > 0 and np.std(dg) > 0 else 1.0
        r_gain = geo_r - amb_r
        stretch90 = float(np.quantile(dg / np.maximum(de, 1e-12), 0.90))
        trig = bool((geo_r >= flat_thresh) and (r_gain >= gain_thresh) and (stretch90 >= stretch_thresh))
        cur = dict(
            is_developable=trig,
            geo_r=geo_r,
            amb_r=amb_r,
            r_gain=r_gain,
            stretch90=stretch90,
            eig2=eig2,
            comp_frac=frac,
        )
        if trig:
            return cur
        if best is None or (cur["r_gain"] > best["r_gain"] and cur["geo_r"] >= 0.90):
            best = cur
    return best or dict(is_developable=False, geo_r=0.0, amb_r=1.0, r_gain=0.0, stretch90=1.0, eig2=0.0, comp_frac=0.0)


@dataclass
class DiffusionState:
    """Reference Coifman-Lafon (alpha = 1) diffusion operator state for exact Nyström extension."""
    k: int
    sigma: torch.Tensor      # (n,) float64 local k-th neighbour distance
    q: torch.Tensor          # (n,) float64 kernel density sum_u W_iu
    lam: torch.Tensor        # (m_eig,) float64 non-trivial Markov eigenvalues
    psi: torch.Tensor        # (n, m_eig) float64 right Markov eigenvectors
    weights: torch.Tensor    # (m_eig,) float64 spectral coordinate weights
    coords: torch.Tensor     # (n, m_eig) float32 reference diffusion coordinates Phi
    max_exp: float = 9.0

    @torch.no_grad()
    def transform(self, Xq: torch.Tensor, X_ref: torch.Tensor) -> torch.Tensor:
        """Out-of-sample Coifman-Lafon (alpha = 1) Nyström extension of diffusion coordinates."""
        dev = Xq.device
        k_eff = min(self.k, X_ref.shape[0])
        d2, idx = knn(X_ref, k_eff, query=Xq)
        d = d2.clamp_min(0.0).sqrt().double()
        # If a query coincides with a reference point, d[:, 0] == 0; use k-th distance as local scale
        sigma_q = d[:, -1:].clamp_min(1e-12)
        sig_ref = self.sigma.to(dev)[idx]
        denom = torch.maximum(sigma_q * sig_ref, (d * d) / self.max_exp)
        W_q = torch.exp(-(d * d) / denom)
        q_ref = self.q.to(dev)[idx]
        # Anisotropic normalisation Wt_qj = W_qj / (q_q * q_j); q_q cancels in row normalisation
        Wt_q = W_q / q_ref.clamp_min(1e-30)
        P_q = Wt_q / Wt_q.sum(dim=1, keepdim=True).clamp_min(1e-30)
        psi_ref = self.psi.to(dev)
        # Nyström right-eigenvector extension: psi_l(x_q) = (1 / lam_l) sum_j P_qj psi_l(x_j)
        # Multiply by spectral coordinate weights -> scale_q = weights / max(lam, 0.1)
        lam_d = self.lam.to(dev)
        w_d = self.weights.to(dev)
        nystrom_scale = w_d / lam_d.clamp_min(0.1)
        # Batch matrix gather-sum: (m, k_eff, m_eig) -> (m, m_eig)
        psi_bar = (P_q[:, :, None] * psi_ref[idx]).sum(dim=1)
        return (psi_bar * nystrom_scale[None, :]).to(dtype=torch.float32)


def diffusion_state(
    X: torch.Tensor,
    k: int = 15,
    n_eig: int = 30,
    seed: int = 0,
    scaling: str = "commute",
    max_exp: float = 9.0,
) -> DiffusionState:
    """Build Coifman-Lafon (alpha = 1) diffusion coordinates and Nyström state.

    ``scaling='commute'`` (default) uses truncated commute-time weights sqrt(lam_l / (1 - lam_l)),
    giving coordinates with [length]^1 units so 2-D sheets preserve their intrinsic aspect ratio.
    ``scaling='dpt'`` uses diffusion-pseudotime weights lam_l / (1 - lam_l).
    ``max_exp`` caps (d_ij^2 / (sigma_i sigma_j)) on long inter-component bridge edges so bridge
    conductance never underflows to zero in float64.
    """
    if scaling not in ("commute", "dpt"):
        raise ValueError(f"scaling must be 'commute' or 'dpt', got {scaling!r}")
    A, d, _ = _knn_graph(X, k)
    A = _connect(X, A, seed)
    n = X.shape[0]
    sigma = d[:, -1] + 1e-12
    Ac = A.tocoo()
    denom = np.maximum(sigma[Ac.row] * sigma[Ac.col], (Ac.data ** 2) / max_exp)
    W_val = np.exp(-(Ac.data ** 2) / denom)
    W = sparse.csr_matrix((W_val, (Ac.row, Ac.col)), shape=(n, n))
    q = np.maximum(np.asarray(W.sum(1)).ravel(), 1e-30)
    Wt = sparse.diags(1.0 / q) @ W @ sparse.diags(1.0 / q)          # alpha = 1
    deg = np.maximum(np.asarray(Wt.sum(1)).ravel(), 1e-30)
    S = sparse.diags(deg ** -0.5) @ Wt @ sparse.diags(deg ** -0.5)
    k_eig = min(n_eig + 1, n - 2)
    v0 = np.random.default_rng(seed).standard_normal(n)
    lam, V = eigsh(S, k=k_eig, which="LA", v0=v0)
    order = np.argsort(-lam)
    lam, V = lam[order][1:], V[:, order][:, 1:]
    # Normalize psi so P psi_l = lam_l psi_l with stationary inner-product norm 1
    psi = V / np.sqrt(deg)[:, None]
    lam_c = np.clip(lam, 0.0, 1.0 - 1e-5)
    if scaling == "commute":
        weights = np.sqrt(lam_c / (1.0 - lam_c))
    else:
        weights = lam_c / (1.0 - lam_c)
    Phi = (psi * weights[None, :]).astype(np.float32)
    dev = X.device
    return DiffusionState(
        k=k,
        sigma=torch.as_tensor(sigma, dtype=torch.float64, device=dev),
        q=torch.as_tensor(q, dtype=torch.float64, device=dev),
        lam=torch.as_tensor(lam_c, dtype=torch.float64, device=dev),
        psi=torch.as_tensor(psi, dtype=torch.float64, device=dev),
        weights=torch.as_tensor(weights, dtype=torch.float64, device=dev),
        coords=torch.as_tensor(Phi, dtype=torch.float32, device=dev),
        max_exp=max_exp,
    )


def diffusion_coordinates(
    X: torch.Tensor, k: int = 15, n_eig: int = 30, seed: int = 0, scaling: str = "commute"
) -> np.ndarray:
    return diffusion_state(X, k=k, n_eig=n_eig, seed=seed, scaling=scaling).coords.cpu().numpy()


def diffusion_targets(
    X: torch.Tensor,
    landmarks: torch.Tensor,
    k: int = 15,
    n_eig: int = 30,
    seed: int = 0,
    scaling: str = "commute",
    return_state: bool = False,
):
    st = diffusion_state(X, k=k, n_eig=n_eig, seed=seed, scaling=scaling)
    Phi = st.coords
    T = torch.cdist(Phi, Phi[landmarks])
    if return_state:
        return T, Phi, st
    return T, Phi


@dataclass
class LMDSState:
    """Out-of-sample triangulation state of Landmark MDS (de Silva and Tenenbaum 2004)."""
    mu: torch.Tensor        # (L,) float64 column means of squared landmark-to-landmark distances
    Lsharp: torch.Tensor    # (L, m) float64 pseudo-inverse projection V / sqrt(lam)
    center: torch.Tensor    # (m,) float64 training centroid shift

    @torch.no_grad()
    def transform(self, targets_q: torch.Tensor) -> torch.Tensor:
        Y_raw = -0.5 * (targets_q.double() ** 2 - self.mu[None, :]) @ self.Lsharp
        return (Y_raw - self.center[None, :]).to(dtype=targets_q.dtype)


def intrinsic_coordinates(
    targets: torch.Tensor, landmarks: torch.Tensor, n_components: int = 20, return_state: bool = False
):
    """Euclidean coordinates whose distances approximate the target distances (landmark MDS with up to
    ``n_components`` positive eigenvalues). Used to measure coarse-scale neighbourhoods for the
    geodesic target (an Isomap embedding at landmark resolution)."""
    return landmark_mds(
        targets, landmarks, min(n_components, max(1, landmarks.shape[0] - 1)),
        positive_only=True, return_state=return_state,
    )


def landmark_mds(
    targets: torch.Tensor,
    landmarks: torch.Tensor,
    n_components: int = 2,
    positive_only: bool = False,
    return_state: bool = False,
):
    """Landmark MDS (de Silva and Tenenbaum 2004): classical scaling on the landmark block,
    triangulation of every point from its squared distances to the landmarks."""
    Dl = targets[landmarks].double()
    Dl = 0.5 * (Dl + Dl.T)
    D2 = Dl ** 2
    L = D2.shape[0]
    J = torch.eye(L, dtype=torch.float64, device=targets.device) - 1.0 / L
    B = -0.5 * J @ D2 @ J
    lam, V = torch.linalg.eigh(B)
    k = min(n_components, L)
    lam, V = lam.flip(0)[:k], V.flip(1)[:, :k]
    if positive_only and lam.numel() > 0:
        thresh = 1e-9 * max(float(lam[0].item()), 0.0)
        keep = lam > thresh
        if bool(keep.any()):
            lam, V = lam[keep], V[:, keep]
        else:
            lam, V = lam[:1], V[:, :1]
    lam = lam.clamp_min(1e-12)
    Lsharp = V / lam.sqrt()[None, :]
    mu = D2.mean(0)
    n = targets.shape[0]
    if n <= 250_000:
        Y_raw = -0.5 * (targets.double() ** 2 - mu[None, :]) @ Lsharp
        center = Y_raw.mean(0)
        Y = (Y_raw - center).float()
    else:
        k_out = Lsharp.shape[1]
        Y = torch.empty((n, k_out), device=targets.device, dtype=torch.float32)
        c_acc = torch.zeros(k_out, device=targets.device, dtype=torch.float64)
        step = 250_000
        for s in range(0, n, step):
            e = min(n, s + step)
            yb = -0.5 * (targets[s:e].double() ** 2 - mu[None, :]) @ Lsharp
            c_acc += yb.sum(0)
            Y[s:e] = yb.float()
        center = c_acc / n
        Y -= center.float()[None, :]
    if return_state:
        return Y, LMDSState(mu=mu, Lsharp=Lsharp, center=center)
    return Y
