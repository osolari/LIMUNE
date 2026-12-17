"""Normalisation Z and repulsive field of the Student-t kernel.

For w(r) = (1 + r^2 / nu)^(-(nu+1)/2) and g(r) = w(r) / (1 + r^2 / nu) the KL gradient needs

    Z   = sum_{i != j} w(y_i - y_j)
    F_i = sum_{j != i} g(y_i - y_j) (y_i - y_j).

``exact_fields`` computes both by blocked direct summation. ``fft_fields`` (2-D) deposits points on a
square grid by cloud-in-cell interpolation, convolves with w and with g(r) r by zero-padded FFT, and
gathers back, as in FIt-SNE (Linderman et al. 2019) and MERIDIAN's particle mesh. Two differences
from MERIDIAN: (i) the self-interaction that the interpolation adds to Z is subtracted exactly
(a 4 x 4 corner sum per point), so Z excludes i = j; (ii) points outside the robust box
[q_0.001, q_0.999] (MERIDIAN's ``robust_quantile_bounds`` idea) are not damped but handled by exact
direct summation against all points, so the field is the gradient of the stated objective up to
grid error. The self-force of the interpolation vanishes by antisymmetry of g(r) r.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def kernel_w(d2: torch.Tensor, nu: float) -> torch.Tensor:
    if nu == 1.0:
        return 1.0 / (1.0 + d2)
    return torch.pow(1.0 + d2 / nu, -(nu + 1.0) / 2.0)


def kernel_g(d2: torch.Tensor, nu: float) -> torch.Tensor:
    if nu == 1.0:
        t = 1.0 / (1.0 + d2)
        return t * t
    return torch.pow(1.0 + d2 / nu, -(nu + 3.0) / 2.0)


def _sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)


@torch.no_grad()
def exact_fields(
    Yq: torch.Tensor,
    Yref: torch.Tensor,
    nu: float,
    self_index: torch.Tensor | None = None,
    block: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query sums  z_q = sum_j w(y_q - y_j)  and  F_q = sum_j g(y_q - y_j) (y_q - y_j).

    ``self_index[q]`` (optional) is the reference index of query q itself, excluded from its sums.
    """
    n_ref = Yref.shape[0]
    if block is None:
        block = max(1, int(2e7 // max(n_ref, 1)))
    z = torch.empty(Yq.shape[0], dtype=torch.float64, device=Yq.device)
    F = torch.empty_like(Yq)
    for s in range(0, Yq.shape[0], block):
        q = Yq[s:s + block]
        d2 = _sqdist(q, Yref)
        w = kernel_w(d2, nu)
        g = kernel_g(d2, nu)
        if self_index is not None:
            r = torch.arange(q.shape[0], device=q.device)
            w[r, self_index[s:s + block]] = 0.0
            g[r, self_index[s:s + block]] = 0.0
        z[s:s + block] = w.sum(1, dtype=torch.float64)
        F[s:s + block] = q * g.sum(1, keepdim=True) - g @ Yref
    return z, F


@dataclass
class Grid:
    lo: torch.Tensor      # (2,) lower-left corner
    h: float              # spacing
    G: int                # nodes per axis

    def inside(self, Y: torch.Tensor) -> torch.Tensor:
        hi = self.lo + self.h * (self.G - 1)
        return ((Y >= self.lo) & (Y <= hi)).all(dim=1)


def make_grid(Y: torch.Tensor, nu: float, q: float = 1e-3, margin: float = 0.05, h_target: float = 0.1,
              g_min: int = 64, g_max: int = 1024) -> Grid:
    """Square grid over the robust box. Spacing h_target * sqrt(nu) relative to the kernel width,
    coarsened only if more than g_max nodes per axis would be needed."""
    if Y.shape[0] >= 1000:
        qs = torch.tensor([q, 1.0 - q], device=Y.device, dtype=Y.dtype)
        b = torch.quantile(Y[torch.randperm(Y.shape[0], device=Y.device)[:200_000]], qs, dim=0)
        lo, hi = b[0], b[1]
    else:
        lo, hi = Y.min(0).values, Y.max(0).values
    c = 0.5 * (lo + hi)
    half = 0.5 * float((hi - lo).max()) * (1.0 + 2.0 * margin) + 1e-6
    span = 2.0 * half
    need = int(math.ceil(span / (h_target * math.sqrt(nu)))) + 1
    G = min(g_max, max(g_min, 1 << (need - 1).bit_length()))
    return Grid(lo=(c - half).to(Y.dtype), h=span / (G - 1), G=G)


def _cic(Y: torch.Tensor, grid: Grid):
    f = (Y - grid.lo) / grid.h
    a0 = torch.floor(f).long().clamp_(0, grid.G - 2)
    t = (f - a0.to(f.dtype)).clamp_(0.0, 1.0)
    ix, iy = a0[:, 0], a0[:, 1]
    tx, ty = t[:, 0], t[:, 1]
    idx = torch.stack([ix * grid.G + iy, (ix + 1) * grid.G + iy, ix * grid.G + iy + 1, (ix + 1) * grid.G + iy + 1], 1)
    W = torch.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return idx, W


def _kernel_spectra(grid: Grid, nu: float, device, dtype):
    G2 = 2 * grid.G
    o = torch.arange(G2, device=device, dtype=dtype)
    o = torch.where(o < grid.G, o, o - G2) * grid.h
    dx, dy = torch.meshgrid(o, o, indexing="ij")
    d2 = dx * dx + dy * dy
    w = kernel_w(d2, nu)
    g = kernel_g(d2, nu)
    return torch.fft.rfft2(w), torch.fft.rfft2(g * dx), torch.fft.rfft2(g * dy)


def _corner_self(W: torch.Tensor, grid: Grid, nu: float) -> torch.Tensor:
    corners = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], device=W.device, dtype=W.dtype) * grid.h
    M = kernel_w(_sqdist(corners, corners), nu)
    return torch.einsum("nc,cd,nd->n", W, M, W)


class GridField:
    """Convolved fields of a set of source points on a grid; evaluate at any targets inside the box."""

    def __init__(self, Ysrc: torch.Tensor, grid: Grid, nu: float):
        self.grid, self.nu = grid, nu
        G = grid.G
        idx, W = _cic(Ysrc, grid)
        rho = torch.zeros(G * G, device=Ysrc.device, dtype=Ysrc.dtype)
        rho.index_add_(0, idx.reshape(-1), W.reshape(-1))
        pad = torch.zeros(2 * G, 2 * G, device=Ysrc.device, dtype=Ysrc.dtype)
        pad[:G, :G] = rho.view(G, G)
        R = torch.fft.rfft2(pad)
        Kw, Kx, Ky = _kernel_spectra(grid, nu, Ysrc.device, Ysrc.dtype)
        s = (2 * G, 2 * G)
        self.phi_w = torch.fft.irfft2(R * Kw, s=s)[:G, :G].reshape(-1)
        self.phi_x = torch.fft.irfft2(R * Kx, s=s)[:G, :G].reshape(-1)
        self.phi_y = torch.fft.irfft2(R * Ky, s=s)[:G, :G].reshape(-1)

    def at(self, Yt: torch.Tensor):
        idx, W = _cic(Yt, self.grid)
        z = (self.phi_w[idx] * W).sum(1)
        F = torch.stack([(self.phi_x[idx] * W).sum(1), (self.phi_y[idx] * W).sum(1)], 1)
        return z, F, W


@torch.no_grad()
def fft_fields(Y: torch.Tensor, nu: float, grid: Grid | None = None, **grid_kwargs) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (Z, F, info) for all points (2-D only)."""
    if Y.shape[1] != 2:
        raise ValueError("FFT repulsion is implemented for 2-D embeddings; use exact for other dimensions")
    if grid is None:
        grid = make_grid(Y, nu, **grid_kwargs)
    ins = grid.inside(Y)
    I = torch.nonzero(ins).squeeze(1)
    O = torch.nonzero(~ins).squeeze(1)
    F = torch.zeros_like(Y)
    field = GridField(Y[I], grid, nu)
    zI, FI, WI = field.at(Y[I])
    zI = zI - _corner_self(WI, grid, nu)                  # exact removal of the interpolated self term
    Z = zI.sum(dtype=torch.float64)
    F[I] = FI
    if O.numel():
        z_o, F_o = exact_fields(Y[O], Y, nu, self_index=O)   # outliers against everyone
        F[O] = F_o
        z_oi, F_io = exact_fields(Y[I], Y[O], nu)            # in-box points against outliers
        F[I] = F[I] + F_io
        Z = Z + z_o.sum() + z_oi.sum()
    info = {"G": grid.G, "h": grid.h, "n_out": int(O.numel())}
    return Z, F, info


@torch.no_grad()
def repulsion(Y: torch.Tensor, nu: float, exact_threshold: int = 4096, **grid_kwargs):
    if Y.shape[0] <= exact_threshold or Y.shape[1] != 2:
        z, F = exact_fields(Y, Y, nu, self_index=torch.arange(Y.shape[0], device=Y.device))
        return z.sum(), F, {"G": 0, "h": 0.0, "n_out": 0}
    return fft_fields(Y, nu, **grid_kwargs)


class FrozenReference:
    """Fields of a fixed reference embedding, for placing new points (``transform``)."""

    def __init__(self, Yref: torch.Tensor, nu: float, exact_threshold: int = 4096, **grid_kwargs):
        self.Yref, self.nu = Yref, nu
        self.exact = Yref.shape[0] <= exact_threshold or Yref.shape[1] != 2
        if not self.exact:
            self.grid = make_grid(Yref, nu, **grid_kwargs)
            ins = self.grid.inside(Yref)
            self.O = torch.nonzero(~ins).squeeze(1)
            self.field = GridField(Yref[ins], self.grid, nu)

    @torch.no_grad()
    def at(self, Yq: torch.Tensor):
        if self.exact:
            return exact_fields(Yq, self.Yref, self.nu)
        z = torch.zeros(Yq.shape[0], dtype=torch.float64, device=Yq.device)
        F = torch.zeros_like(Yq)
        ins = self.grid.inside(Yq)
        I, O = torch.nonzero(ins).squeeze(1), torch.nonzero(~ins).squeeze(1)
        if I.numel():
            zI, FI, _ = self.field.at(Yq[I])
            z[I], F[I] = zI.double(), FI
            if self.O.numel():
                z2, F2 = exact_fields(Yq[I], self.Yref[self.O], self.nu)
                z[I] += z2
                F[I] += F2
        if O.numel():
            z[O], F[O] = exact_fields(Yq[O], self.Yref, self.nu)
        return z, F
