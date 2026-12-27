"""Normalisation Z and repulsive field of the Student-t kernel in 2-D and 3-D.

For w(r) = (1 + r^2 / nu)^(-(nu+1)/2) and g(r) = w(r) / (1 + r^2 / nu) the KL gradient needs

    Z   = sum_{i != j} w(y_i - y_j)
    F_i = sum_{j != i} g(y_i - y_j) (y_i - y_j).

``exact_fields`` computes both by blocked BLAS matrix products. ``fft_fields`` (2-D and 3-D)
deposits points on a regular grid by cloud-in-cell (bilinear/trilinear) interpolation, convolves
with w and with g(r) r by zero-padded real FFT, and gathers back, following FIt-SNE (Linderman et
al. 2019) and MERIDIAN's particle mesh. Four features keep it fast, deterministic, and exact up to
grid spacing:
  (i)   the self-interaction that interpolation adds to Z is subtracted in closed form (a 2^m x 2^m
        corner quadratic form per point), while self-force vanishes by odd symmetry of g(r) r;
  (ii)  points outside the robust quantile box [q_0.001, q_0.999] are handled by exact direct
        summation against all points rather than damped;
  (iii) during fit(), Z = <rho, rho * w> is evaluated directly in Fourier space by Parseval's
        theorem, avoiding an inverse FFT, and quantised grid spans allow stateless kernel caching;
  (iv)  grid quantiles use deterministic striding rather than random permutations, never mutating
        global RNG state.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch

from ._triton import triton_available, triton_cic_deposit_2d, triton_cic_gather_2d

_KERNEL_CACHE: OrderedDict[tuple, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = OrderedDict()
_MAX_CACHE_ENTRIES = 8


def kernel_w(d2: torch.Tensor, nu: float) -> torch.Tensor:
    if nu == 1.0:
        return 1.0 / (1.0 + d2)
    return torch.pow(1.0 + d2 / nu, -(nu + 1.0) / 2.0)


def kernel_g(d2: torch.Tensor, nu: float) -> torch.Tensor:
    if nu == 1.0:
        t = 1.0 / (1.0 + d2)
        return t * t
    return torch.pow(1.0 + d2 / nu, -(nu + 3.0) / 2.0)


def _sqdist_small(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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
    ref_chunk = 262_144
    if n_ref > ref_chunk:
        z_tot = torch.zeros(Yq.shape[0], dtype=torch.float64, device=Yq.device)
        F_tot = torch.zeros_like(Yq)
        for r0 in range(0, n_ref, ref_chunk):
            rb = Yref[r0:r0 + ref_chunk]
            si = None
            if self_index is not None:
                loc = self_index - r0
                si = torch.where((loc >= 0) & (loc < rb.shape[0]), loc, torch.full_like(loc, -1))
            zb, Fb = exact_fields(Yq, rb, nu, self_index=si, block=block)
            z_tot += zb
            F_tot += Fb
        return z_tot, F_tot
    if block is None:
        block = max(1, min(4096, int(2e7 // max(n_ref, 1))))
    z = torch.empty(Yq.shape[0], dtype=torch.float64, device=Yq.device)
    F = torch.empty_like(Yq)
    y_sq = (Yref * Yref).sum(1)
    for s in range(0, Yq.shape[0], block):
        q = Yq[s:s + block]
        d2 = (q * q).sum(1, keepdim=True) + y_sq[None, :] - 2.0 * (q @ Yref.T)
        d2.clamp_(min=0.0)
        w = kernel_w(d2, nu)
        g = kernel_g(d2, nu)
        if self_index is not None:
            idx_self = self_index[s:s + block]
            valid = idx_self >= 0
            if bool(valid.any()):
                r = torch.nonzero(valid).squeeze(1)
                c_idx = idx_self[valid]
                w[r, c_idx] = 0.0
                g[r, c_idx] = 0.0
        z[s:s + block] = w.sum(1, dtype=torch.float64)
        F[s:s + block] = q * g.sum(1, keepdim=True) - g @ Yref
    return z, F


@dataclass
class Grid:
    lo: torch.Tensor      # (m,) lower corner
    h: float              # uniform node spacing
    G: int                # nodes per axis
    dim: int = 2

    def inside(self, Y: torch.Tensor) -> torch.Tensor:
        hi = self.lo + self.h * (self.G - 1)
        return ((Y >= self.lo) & (Y <= hi)).all(dim=1)


def make_grid(
    Y: torch.Tensor,
    nu: float,
    q: float = 1e-3,
    margin: float = 0.08,
    h_target: float | None = None,
    g_min: int | None = None,
    g_max: int | None = None,
    quantise_span: bool = True,
) -> Grid:
    """Hypercube grid over the deterministic robust quantile box in 2-D or 3-D."""
    dim = int(Y.shape[1])
    if dim not in (2, 3):
        raise ValueError(f"Grid requires 2-D or 3-D coordinates, got dim={dim}")
    if h_target is None:
        h_target = 0.1 if dim == 2 else 0.22
    if g_min is None:
        g_min = 64 if dim == 2 else 32
    if g_max is None:
        g_max = 1024 if dim == 2 else 128

    n = Y.shape[0]
    if n >= 1000:
        # Above 250k points, cap each tail at ~125 extreme outliers so exact outlier handling stays O(1)
        q_eff = min(q, 250.0 / n) if n > 250_000 else q
        qs = torch.tensor([q_eff, 1.0 - q_eff], device=Y.device, dtype=Y.dtype)
        if n > 200_000:
            step = max(1, n // 200_000)
            Ysub = Y[::step][:200_000]
        else:
            Ysub = Y
        b = torch.quantile(Ysub, qs, dim=0)
        lo, hi = b[0], b[1]
    else:
        lo, hi = Y.min(0).values, Y.max(0).values

    c = 0.5 * (lo + hi)
    raw_span = max(float((hi - lo).max()) * (1.0 + 2.0 * margin), 1e-6)
    if quantise_span:
        # Stateless 16-steps-per-octave upward quantisation (~4.4% step) enables high-hit spectrum caching
        k_bin = math.ceil(16.0 * math.log2(raw_span))
        span = 2.0 ** (k_bin / 16.0)
    else:
        span = raw_span + 1e-6
    half = 0.5 * span
    need = int(math.ceil(span / (h_target * math.sqrt(nu)))) + 1
    G = min(g_max, max(g_min, 1 << (need - 1).bit_length()))
    return Grid(lo=(c - half).to(Y.dtype), h=span / (G - 1), G=G, dim=dim)


def _cic(Y: torch.Tensor, grid: Grid) -> tuple[torch.Tensor, torch.Tensor]:
    f = (Y - grid.lo) / grid.h
    a0 = torch.floor(f).long().clamp_(0, grid.G - 2)
    t = (f - a0.to(f.dtype)).clamp_(0.0, 1.0)
    G = grid.G
    if grid.dim == 2:
        ix, iy = a0[:, 0], a0[:, 1]
        tx, ty = t[:, 0], t[:, 1]
        idx = torch.stack([
            ix * G + iy,
            (ix + 1) * G + iy,
            ix * G + (iy + 1),
            (ix + 1) * G + (iy + 1),
        ], dim=1)
        W = torch.stack([
            (1.0 - tx) * (1.0 - ty),
            tx * (1.0 - ty),
            (1.0 - tx) * ty,
            tx * ty,
        ], dim=1)
        return idx, W

    # 3-D trilinear cloud-in-cell (8 corners)
    ix, iy, iz = a0[:, 0], a0[:, 1], a0[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    G2 = G * G
    idx_list, w_list = [], []
    for dx in (0, 1):
        wx = tx if dx else (1.0 - tx)
        ox = (ix + dx) * G2
        for dy in (0, 1):
            wxy = wx * (ty if dy else (1.0 - ty))
            oxy = ox + (iy + dy) * G
            for dz in (0, 1):
                idx_list.append(oxy + (iz + dz))
                w_list.append(wxy * (tz if dz else (1.0 - tz)))
    return torch.stack(idx_list, dim=1), torch.stack(w_list, dim=1)


def _kernel_spectra(grid: Grid, nu: float, device: torch.device, dtype: torch.dtype):
    key = (grid.dim, grid.G, round(grid.h, 12), float(nu), str(device), dtype)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        _KERNEL_CACHE.move_to_end(key)
        return cached

    G2 = 2 * grid.G
    o = torch.arange(G2, device=device, dtype=dtype)
    o = torch.where(o < grid.G, o, o - G2) * grid.h
    coords = torch.meshgrid(*([o] * grid.dim), indexing="ij")
    d2 = sum(c * c for c in coords)
    w = kernel_w(d2, nu)
    g = kernel_g(d2, nu)
    dims = tuple(range(grid.dim))
    Kw = torch.fft.rfftn(w, dim=dims)
    Kf = tuple(torch.fft.rfftn(g * c, dim=dims) for c in coords)
    out = (Kw, Kf)
    _KERNEL_CACHE[key] = out
    if len(_KERNEL_CACHE) > _MAX_CACHE_ENTRIES:
        _KERNEL_CACHE.popitem(last=False)
    return out


def _corner_self(W: torch.Tensor, grid: Grid, nu: float) -> torch.Tensor:
    if grid.dim == 2:
        pts = [[0, 0], [1, 0], [0, 1], [1, 1]]
    else:
        pts = [[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    corners = torch.tensor(pts, device=W.device, dtype=W.dtype) * grid.h
    M = kernel_w(_sqdist_small(corners, corners), nu)
    return torch.einsum("nc,cd,nd->n", W, M, W)


def _parseval_z(R: torch.Tensor, Kw: torch.Tensor, G: int, dim: int) -> torch.Tensor:
    """Evaluate <pad, pad * w> directly in Fourier space from rfftn spectra."""
    mag2 = R.real.double() ** 2 + R.imag.double() ** 2
    prod = mag2 * Kw.real.double()
    # Last axis of rfftn has length G + 1: modes 0 and G have multiplicity 1; modes 1..G-1 have 2
    dc_nyq = prod[..., 0].sum() + prod[..., G].sum()
    interior = 2.0 * prod[..., 1:G].sum()
    return (dc_nyq + interior) / float((2 * G) ** dim)


class GridField:
    """Convolved fields of source points on a 2-D or 3-D grid; evaluate at targets inside the box."""

    def __init__(self, Ysrc: torch.Tensor, grid: Grid, nu: float, need_potential: bool = True):
        self.grid, self.nu = grid, nu
        self._Ysrc = Ysrc
        G, dim = grid.G, grid.dim
        self._triton_self_z: torch.Tensor | None = None
        if dim == 2 and triton_available(Ysrc):
            lo_x = float(grid.lo[0].item())
            lo_y = float(grid.lo[1].item())
            rho, self._triton_self_z = triton_cic_deposit_2d(Ysrc, lo_x, lo_y, grid.h, G, nu)
            self._src_idx, self._src_W = None, None
        else:
            rho = torch.zeros(G ** dim, device=Ysrc.device, dtype=Ysrc.dtype)
            if Ysrc.shape[0] <= 1_000_000:
                idx, W = _cic(Ysrc, grid)
                self._src_idx, self._src_W = idx, W
                rho.index_add_(0, idx.reshape(-1), W.reshape(-1))
            else:
                self._src_idx, self._src_W = None, None
                for s in range(0, Ysrc.shape[0], 1_000_000):
                    idx_b, W_b = _cic(Ysrc[s:s + 1_000_000], grid)
                    rho.index_add_(0, idx_b.reshape(-1), W_b.reshape(-1))
        pad_shape = (2 * G,) * dim
        pad = torch.zeros(pad_shape, device=Ysrc.device, dtype=Ysrc.dtype)
        slices = tuple(slice(0, G) for _ in range(dim))
        pad[slices] = rho.view(*((G,) * dim))
        dims = tuple(range(dim))
        R = torch.fft.rfftn(pad, dim=dims)
        Kw, Kf = _kernel_spectra(grid, nu, Ysrc.device, Ysrc.dtype)
        self.z_total_raw = _parseval_z(R, Kw, G, dim)
        self.phi_w = (
            torch.fft.irfftn(R * Kw, s=pad_shape, dim=dims)[slices].reshape(-1)
            if need_potential
            else None
        )
        self.phi_f = tuple(
            torch.fft.irfftn(R * K_axis, s=pad_shape, dim=dims)[slices].reshape(-1)
            for K_axis in Kf
        )

    def source_force_and_z(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast path for fit(): uses cached source CIC weights and Parseval Z without irfftn(phi_w)."""
        if self._triton_self_z is not None:
            lo_x = float(self.grid.lo[0].item())
            lo_y = float(self.grid.lo[1].item())
            F = triton_cic_gather_2d(self._Ysrc, self.phi_f[0], self.phi_f[1], lo_x, lo_y, self.grid.h, self.grid.G)
            return self.z_total_raw - self._triton_self_z, F
        if self._src_idx is not None and self._src_W is not None:
            idx, W = self._src_idx, self._src_W
            F = torch.stack([(phi[idx] * W).sum(1) for phi in self.phi_f], dim=1)
            self_z = _corner_self(W, self.grid, self.nu).sum(dtype=torch.float64)
            return self.z_total_raw - self_z, F
        Ysrc = self._Ysrc
        F = torch.empty_like(Ysrc)
        self_z = torch.zeros((), dtype=torch.float64, device=Ysrc.device)
        for s in range(0, Ysrc.shape[0], 1_000_000):
            e = min(Ysrc.shape[0], s + 1_000_000)
            idx_b, W_b = _cic(Ysrc[s:e], self.grid)
            F[s:e] = torch.stack([(phi[idx_b] * W_b).sum(1) for phi in self.phi_f], dim=1)
            self_z = self_z + _corner_self(W_b, self.grid, self.nu).sum(dtype=torch.float64)
        return self.z_total_raw - self_z, F

    def at(self, Yt: torch.Tensor):
        if self.phi_w is None:
            raise RuntimeError("GridField was built with need_potential=False")
        idx, W = _cic(Yt, self.grid)
        z = (self.phi_w[idx] * W).sum(1)
        F = torch.stack([(phi[idx] * W).sum(1) for phi in self.phi_f], dim=1)
        return z, F, W


@torch.no_grad()
def fft_fields(Y: torch.Tensor, nu: float, grid: Grid | None = None, **grid_kwargs) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Return (Z, F, info) for all points (2-D or 3-D)."""
    if Y.shape[1] not in (2, 3):
        raise ValueError("FFT repulsion is implemented for 2-D and 3-D embeddings; use exact for other dimensions")
    if grid is None:
        grid = make_grid(Y, nu, **grid_kwargs)
    ins = grid.inside(Y)
    I = torch.nonzero(ins).squeeze(1)
    O = torch.nonzero(~ins).squeeze(1)
    F = torch.zeros_like(Y)
    if I.numel():
        field = GridField(Y[I], grid, nu, need_potential=False)
        Z, FI = field.source_force_and_z()
        F[I] = FI
    else:
        Z = torch.zeros((), dtype=torch.float64, device=Y.device)
    if O.numel():
        z_o, F_o = exact_fields(Y[O], Y, nu, self_index=O)   # outliers against everyone
        F[O] = F_o
        if I.numel():
            z_oi, F_io = exact_fields(Y[I], Y[O], nu)        # in-box points against outliers
            F[I] = F[I] + F_io
            Z = Z + z_o.sum() + z_oi.sum()
        else:
            Z = Z + z_o.sum()
    info = {"G": grid.G, "h": grid.h, "n_out": int(O.numel())}
    return Z, F, info


def _resolve_threshold(exact_threshold: int | str, Y: torch.Tensor) -> int:
    if exact_threshold == "auto":
        if Y.shape[1] == 3:
            return 2048 if Y.is_cuda else 1024
        return 4096 if Y.is_cuda else 1024
    return int(exact_threshold)


@torch.no_grad()
def repulsion(Y: torch.Tensor, nu: float, exact_threshold: int | str = "auto", **grid_kwargs):
    thresh = _resolve_threshold(exact_threshold, Y)
    if Y.shape[0] <= thresh or Y.shape[1] not in (2, 3):
        z, F = exact_fields(Y, Y, nu, self_index=torch.arange(Y.shape[0], device=Y.device))
        return z.sum(), F, {"G": 0, "h": 0.0, "n_out": 0}
    return fft_fields(Y, nu, **grid_kwargs)


class FrozenReference:
    """Fields of a fixed reference embedding, for placing new points (``transform``)."""

    def __init__(self, Yref: torch.Tensor, nu: float, exact_threshold: int | str = "auto", **grid_kwargs):
        self.Yref, self.nu = Yref, nu
        thresh = _resolve_threshold(exact_threshold, Yref)
        self.exact = Yref.shape[0] <= thresh or Yref.shape[1] not in (2, 3)
        if not self.exact:
            self.grid = make_grid(Yref, nu, **grid_kwargs)
            ins = self.grid.inside(Yref)
            self.O = torch.nonzero(~ins).squeeze(1)
            self.field = GridField(Yref[ins], self.grid, nu, need_potential=True)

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
