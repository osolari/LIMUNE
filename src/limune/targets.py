"""Point-to-landmark target distances for the global term, and the classical-scaling initialisation.

ambient   : Euclidean distance in the (preprocessed) input space.
geodesic  : shortest paths on the symmetrised kNN graph with Euclidean edge lengths (Isomap; the
            same construction as DEMaP), components joined by their closest pairs (a minimum
            spanning tree over components) so every distance is finite.
diffusion : multiscale diffusion distance summing all diffusion times, Phi_l = lambda_l / (1 - lambda_l)
            psi_l (diffusion pseudotime; Haghverdi et al. 2016, Nature Methods), on a self-tuning
            Gaussian kernel with alpha = 1 density normalisation (Coifman and Lafon 2006).
            Suggested by the CPR-UOT note; included as a candidate target, not a default.
"""
from __future__ import annotations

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


def _knn_graph(X: torch.Tensor, k: int) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    d2, idx = knn(X, k, exclude_self=True)
    n = X.shape[0]
    d = d2.clamp_min(0).sqrt().cpu().numpy().astype(np.float64)
    idx = idx.cpu().numpy()
    rows = np.repeat(np.arange(n), idx.shape[1])
    A = sparse.csr_matrix((d.ravel() + 1e-12, (rows, idx.ravel())), shape=(n, n))
    A = A.maximum(A.T).tocsr()
    return A, d, idx


def _connect(X: torch.Tensor, A: sparse.csr_matrix, seed: int = 0, per_comp: int = 512) -> sparse.csr_matrix:
    n_comp, lab = connected_components(A, directed=False)
    if n_comp == 1:
        return A
    rng = np.random.default_rng(seed)
    reps = []
    for c in range(n_comp):
        m = np.flatnonzero(lab == c)
        reps.append(m if len(m) <= per_comp else rng.choice(m, per_comp, replace=False))
    D = np.zeros((n_comp, n_comp))
    pair = {}
    for a in range(n_comp):
        Xa = X[torch.as_tensor(reps[a], device=X.device)]
        for b in range(a + 1, n_comp):
            Xb = X[torch.as_tensor(reps[b], device=X.device)]
            dm = torch.cdist(Xa, Xb)
            j = int(torch.argmin(dm))
            D[a, b] = D[b, a] = float(dm.view(-1)[j]) + 1e-12
            pair[(a, b)] = (reps[a][j // dm.shape[1]], reps[b][j % dm.shape[1]])
    T = minimum_spanning_tree(sparse.csr_matrix(D)).tocoo()
    r, c, v = [], [], []
    for a, b, w in zip(T.row, T.col, T.data):
        i, j = pair[(min(a, b), max(a, b))]
        r += [i, j]
        c += [j, i]
        v += [w, w]
    return (A + sparse.csr_matrix((v, (r, c)), shape=A.shape)).tocsr()


def geodesic_targets(X: torch.Tensor, landmarks: torch.Tensor, k: int = 15, seed: int = 0) -> torch.Tensor:
    A, _, _ = _knn_graph(X, k)
    A = _connect(X, A, seed)
    D = dijkstra(A, directed=False, indices=landmarks.cpu().numpy())
    return torch.as_tensor(D.T, dtype=torch.float32, device=X.device)


def diffusion_coordinates(X: torch.Tensor, k: int = 15, n_eig: int = 30, seed: int = 0) -> np.ndarray:
    A, d, idx = _knn_graph(X, k)
    A = _connect(X, A, seed)
    n = X.shape[0]
    sigma = d[:, -1] + 1e-12
    Ac = A.tocoo()
    W = np.exp(-(Ac.data ** 2) / (sigma[Ac.row] * sigma[Ac.col]))
    W = sparse.csr_matrix((W, (Ac.row, Ac.col)), shape=(n, n))
    q = np.asarray(W.sum(1)).ravel()
    Wt = sparse.diags(1 / q) @ W @ sparse.diags(1 / q)            # alpha = 1
    deg = np.asarray(Wt.sum(1)).ravel()
    S = sparse.diags(deg ** -0.5) @ Wt @ sparse.diags(deg ** -0.5)
    n_eig = min(n_eig + 1, n - 2)
    lam, V = eigsh(S, k=n_eig, which="LA", v0=np.random.default_rng(seed).standard_normal(n))
    order = np.argsort(-lam)
    lam, V = lam[order][1:], V[:, order][:, 1:]
    psi = V / np.sqrt(deg)[:, None]
    lam = np.clip(lam, -1 + 1e-6, 1 - 1e-6)
    return (psi * (lam / (1 - lam))[None, :]).astype(np.float32)


def diffusion_targets(X: torch.Tensor, landmarks: torch.Tensor, k: int = 15, n_eig: int = 30, seed: int = 0):
    Phi = torch.as_tensor(diffusion_coordinates(X, k, n_eig, seed), device=X.device)
    return torch.cdist(Phi, Phi[landmarks]), Phi


def intrinsic_coordinates(targets: torch.Tensor, landmarks: torch.Tensor, n_components: int = 20) -> torch.Tensor:
    """Euclidean coordinates whose distances approximate the target distances (landmark MDS with up to
    ``n_components`` positive eigenvalues). Used to measure coarse-scale neighbourhoods for the
    geodesic target (an Isomap embedding at landmark resolution)."""
    return landmark_mds(targets, landmarks, min(n_components, landmarks.shape[0] - 1), positive_only=True)


def landmark_mds(targets: torch.Tensor, landmarks: torch.Tensor, n_components: int = 2,
                 positive_only: bool = False) -> torch.Tensor:
    """Landmark MDS (de Silva and Tenenbaum 2004): classical scaling on the landmark block,
    triangulation of every point from its squared distances to the landmarks."""
    T = targets.double()
    Dl = T[landmarks]
    Dl = 0.5 * (Dl + Dl.T)
    D2 = Dl ** 2
    L = D2.shape[0]
    J = torch.eye(L, dtype=T.dtype, device=T.device) - 1.0 / L
    B = -0.5 * J @ D2 @ J
    lam, V = torch.linalg.eigh(B)
    lam, V = lam.flip(0)[:n_components], V.flip(1)[:, :n_components]
    if positive_only:
        keep = lam > 1e-9 * lam[0]
        lam, V = lam[keep], V[:, keep]
    lam = lam.clamp_min(1e-12)
    Lsharp = V / lam.sqrt()[None, :]
    mu = D2.mean(0)
    Y = -0.5 * (T ** 2 - mu[None, :]) @ Lsharp
    return (Y - Y.mean(0)).float()
