"""Global term: a measurement model for global point-pair distances (maximum-likelihood MDS).

Supports two pair graphs over M global pairs with target distance delta and map distance d(Y):
- Regular random pair graph (default, ``peers`` of shape (N, K)): each point i is paired with K
  random peers j != i, so every vertex has uniform expected degree 2K (eliminating the N/L
  hub-degree asymmetry that allows fixed landmarks to detach from local neighbourhoods).
- Bipartite landmark graph (``landmarks`` of shape (L,)): all point-to-landmark pairs (i, a),
  retained for out-of-sample placement and controlled ablation comparisons.

Three measurement models (data as response, map as latent):
- copula (default):    u(delta) = alpha + beta d(Y) + eps, u = empirical CDF rank in [0, 1].
                       Linear correlation loss l_copula(Y) = 1 - r_+(d(Y), u(delta)) has bounded
                       gradient on all datasets (no 1/(1-r^2) singularity near r = 1) and is
                       invariant to monotone transforms of delta as well as similarities of Y.
- gauss:               delta = alpha + beta d(Y) + eps, beta >= 0.
                       Profile NLL / M = (1/2) log(1 - r_+^2) + const.
- lognormal (Ramsay):  log delta = alpha + log d(Y) + eps.
                       Profile NLL / M = (1/2) log Var(log delta - log d) + const.
"""
from __future__ import annotations

import math

import torch

from ._triton import HAS_TRITON, triton_available, triton_pair_grad_2d, triton_pair_moments_2d

_CHUNK_THRESHOLD = 250_000


class DistanceLikelihood:
    def __init__(
        self,
        targets: torch.Tensor,
        landmarks: torch.Tensor | None = None,
        model: str = "copula",
        peers: torch.Tensor | None = None,
    ):
        if model not in ("gauss", "lognormal", "copula"):
            raise ValueError(f"global_model must be 'copula', 'gauss' or 'lognormal', got {model!r}")
        if (landmarks is None) == (peers is None):
            raise ValueError("pass exactly one of landmarks (bipartite) or peers (regular pair graph)")
        self.model = model
        self._regular = peers is not None
        self.landmarks = landmarks
        self.peers = peers
        self.targets = targets
        n, K = targets.shape
        self._chunked = (n > _CHUNK_THRESHOLD) or (targets.device.type == "cpu" and peers is not None and peers.device.type == "cpu" and n > _CHUNK_THRESHOLD)
        self._cdf_knots: torch.Tensor | None = None
        self._triton_peers: torch.Tensor | None = None
        self._triton_targ: torch.Tensor | None = None
        self._triton_u16: bool = False

        if not self._chunked:
            dev = targets.device
            mask = torch.ones(n, K, device=dev, dtype=torch.bool)
            if not self._regular:
                assert landmarks is not None
                mask[landmarks, torch.arange(K, device=dev)] = False
            else:
                assert peers is not None
                self._peers_l = peers.to(dev).long()
                self._peers_flat = self._peers_l.reshape(-1)
                mask &= self._peers_l != torch.arange(n, device=dev)[:, None]
            if model == "lognormal":
                pos_mean = targets[mask].mean()
                mask &= targets > 1e-6 * pos_mean
            self.mask = mask
            self.w = mask.double()
            self.M = float(self.w.sum())
            if self.M < 1.0:
                raise ValueError("not enough valid global pairs for DistanceLikelihood")
            deg = self.w.sum(dim=1)
            if not self._regular:
                assert landmarks is not None
                deg = deg.index_add(0, landmarks, self.w.sum(dim=0))
            else:
                deg = deg.index_add(0, self._peers_flat, self.w.reshape(-1))
            self.pair_deg = deg
            t = targets.double()
            if model == "copula":
                flat = t[mask]
                order = torch.argsort(flat)
                ranks = torch.empty_like(flat)
                ranks[order] = torch.linspace(0.0, 1.0, flat.numel(), device=dev, dtype=torch.float64)
                k_knots = min(4096, flat.numel())
                knot_pos = torch.linspace(0, flat.numel() - 1, k_knots, device=dev).long()
                self._cdf_knots = flat[order[knot_pos]].float()
                t_cop = torch.zeros_like(t)
                t_cop[mask] = ranks
                self._t_cop = t_cop
                tm = (t_cop * self.w).sum() / self.M
                tc = (t_cop - tm) * self.w
                t_norm_t = tc.norm().clamp_min(1e-30)
                self.tz = tc / t_norm_t
                self._tm = float(tm.item())
                self._t_norm = float(t_norm_t.item())
                if self._regular and HAS_TRITON and dev.type == "cuda":
                    assert peers is not None
                    self._triton_peers = peers.to(dev, dtype=torch.int32).T.contiguous()
                    self._triton_targ = t_cop.float().T.contiguous()
                    self._triton_u16 = False
            elif model == "gauss":
                tm = (t * self.w).sum() / self.M
                tc = (t - tm) * self.w
                t_norm_t = tc.norm().clamp_min(1e-30)
                self.tz = tc / t_norm_t
                self._tm = float(tm.item())
                self._t_norm = float(t_norm_t.item())
                if self._regular and HAS_TRITON and dev.type == "cuda":
                    assert peers is not None
                    self._triton_peers = peers.to(dev, dtype=torch.int32).T.contiguous()
                    self._triton_targ = targets.float().T.contiguous()
                    self._triton_u16 = False
            else:
                self.logt = torch.log(t.clamp_min(1e-30)) * self.w
            return

        # Bounded-memory exact streaming setup for N > 250k (targets/peers may reside on CPU or GPU)
        t_dev = targets.device
        if not self._regular:
            assert landmarks is not None
            self._lm_col = torch.full((n,), -1, device=t_dev, dtype=torch.long)
            self._lm_col[landmarks.to(t_dev)] = torch.arange(K, device=t_dev, dtype=torch.long)
        step = _CHUNK_THRESHOLD
        M_tot = 0.0
        t_sum = 0.0
        self._pos_floor = 0.0
        if model == "copula":
            gen = torch.Generator(device="cpu").manual_seed(0)
            s_rows = torch.randperm(n, generator=gen)[: min(n, 4096)].to(t_dev)
            sample_vals = targets[s_rows].reshape(-1)
            sample_vals = sample_vals[sample_vals > 0]
            if sample_vals.numel() == 0:
                sample_vals = targets[s_rows].reshape(-1)
            sorted_s = torch.sort(sample_vals).values
            k_knots = min(4096, sorted_s.numel())
            knot_pos = torch.linspace(0, sorted_s.numel() - 1, k_knots, device=t_dev).long()
            self._cdf_knots = sorted_s[knot_pos].float().cpu()
        elif model == "lognormal":
            s_tmp, c_tmp = 0.0, 0
            for s in range(0, n, step):
                tb = targets[s:s + step].double()
                mb = self._chunk_mask(s, tb, ignore_floor=True)
                s_tmp += float(tb[mb].sum().item())
                c_tmp += int(mb.sum().item())
            self._pos_floor = 1e-6 * (s_tmp / max(c_tmp, 1))

        # If regular + copula/gauss + Triton/CUDA available, precompute GPU-resident compact targets
        # (uint16 for copula: 1.28 GB at 10M x 64; peers int32: 2.56 GB at 10M x 64) for zero-PCIe kernels.
        use_gpu_triton = self._regular and model in ("copula", "gauss") and HAS_TRITON and torch.cuda.is_available()
        gpu_dev = targets.device if targets.is_cuda else (torch.device("cuda") if use_gpu_triton else t_dev)
        triton_targ_buf: torch.Tensor | None = None
        if use_gpu_triton:
            try:
                assert peers is not None
                # Store coalesced (K, N) layout on GPU for stride-1 warp loads
                self._triton_peers = torch.empty((K, n), device=gpu_dev, dtype=torch.int32)
                for s in range(0, n, step):
                    e = min(n, s + step)
                    self._triton_peers[:, s:e] = peers[s:e].to(gpu_dev, dtype=torch.int32).T
                if model == "copula":
                    triton_targ_buf = torch.empty((K, n), device=gpu_dev, dtype=torch.uint16)
                    self._triton_u16 = True
                else:
                    triton_targ_buf = torch.empty((K, n), device=gpu_dev, dtype=torch.float32)
                    self._triton_u16 = False
            except torch.cuda.OutOfMemoryError:
                self._triton_peers = None
                triton_targ_buf = None
                torch.cuda.empty_cache()

        deg = torch.zeros(n, device=t_dev, dtype=torch.float32)
        col_deg = torch.zeros(K, device=t_dev, dtype=torch.float64) if not self._regular else None
        for s in range(0, n, step):
            e = min(n, s + step)
            tb_raw = targets[s:e]
            tb = tb_raw.double()
            wb = self._chunk_mask(s, tb).double()
            M_tot += float(wb.sum().item())
            deg[s:e] += wb.sum(dim=1).float()
            if not self._regular:
                assert col_deg is not None
                col_deg += wb.sum(dim=0)
            else:
                assert peers is not None
                pb = peers[s:e].to(t_dev).long()
                deg.index_add_(0, pb.reshape(-1), wb.reshape(-1).float())
            if model == "copula":
                ub = self._eval_copula_chunk(tb_raw)
                if triton_targ_buf is not None:
                    u16 = (ub.clamp(0.0, 1.0) * 65535.0).round().to(torch.uint16)
                    triton_targ_buf[:, s:e] = u16.to(gpu_dev).T
                    ub = u16.double() * (1.0 / 65535.0)
                t_sum += float((ub * wb).sum().item())
            elif model == "gauss":
                if triton_targ_buf is not None:
                    triton_targ_buf[:, s:e] = tb_raw.float().to(gpu_dev).T
                t_sum += float((tb * wb).sum().item())
            else:
                t_sum += float((torch.log(tb.clamp_min(1e-30)) * wb).sum().item())
        if M_tot < 1.0:
            raise ValueError("not enough valid global pairs for DistanceLikelihood")
        self.M = M_tot
        if not self._regular:
            assert landmarks is not None and col_deg is not None
            deg.index_add_(0, landmarks.to(t_dev), col_deg.float())
        self.pair_deg = deg
        self._tm = t_sum / self.M
        self._triton_targ = triton_targ_buf
        if model in ("gauss", "copula"):
            ss_t = 0.0
            for s in range(0, n, step):
                e = min(n, s + step)
                tb_raw = targets[s:e]
                tb = tb_raw.double()
                wb = self._chunk_mask(s, tb).double()
                if model == "copula":
                    if triton_targ_buf is not None:
                        t_eff = triton_targ_buf[:, s:e].T.to(t_dev).double() * (1.0 / 65535.0)
                    else:
                        t_eff = self._eval_copula_chunk(tb_raw)
                else:
                    t_eff = tb
                tc = (t_eff - self._tm) * wb
                ss_t += float((tc * tc).sum().item())
            self._t_norm = max(math.sqrt(ss_t), 1e-30)

    def _eval_copula_chunk(self, tb_f32: torch.Tensor) -> torch.Tensor:
        assert self._cdf_knots is not None
        knots = self._cdf_knots.to(tb_f32.device)
        k = float(max(knots.numel() - 1, 1))
        return torch.searchsorted(knots, tb_f32.contiguous()).double().clamp_(0.0, k) / k

    def _chunk_mask(self, s: int, tb: torch.Tensor, ignore_floor: bool = False) -> torch.Tensor:
        bsz, K = tb.shape
        mb = torch.ones((bsz, K), device=tb.device, dtype=torch.bool)
        if not self._regular:
            cols = self._lm_col[s:s + bsz].to(tb.device)
            has_lm = cols >= 0
            if bool(has_lm.any()):
                rows = torch.nonzero(has_lm).squeeze(1)
                mb[rows, cols[has_lm]] = False
        else:
            assert self.peers is not None
            pb = self.peers[s:s + bsz].to(tb.device).long()
            mb &= pb != torch.arange(s, s + bsz, device=tb.device)[:, None]
        if self.model == "lognormal" and not ignore_floor:
            mb &= tb > self._pos_floor
        return mb

    def _diff_and_dist(self, Y64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._regular:
            assert self.landmarks is not None
            Yl = Y64[self.landmarks]
            diff = Y64[:, None, :] - Yl[None, :, :]
        else:
            diff = Y64[:, None, :] - Y64[self._peers_l]
        d2 = (diff * diff).sum(-1)
        d2_mean = (d2 * self.w).sum() / self.M
        eps2 = (1e-12 * d2_mean).clamp_min(1e-60)
        return diff, torch.sqrt(d2 + eps2)

    def _map_dist(self, Y: torch.Tensor) -> torch.Tensor:
        _, d = self._diff_and_dist(Y.double())
        return d

    @torch.no_grad()
    def value(self, Y: torch.Tensor) -> torch.Tensor:
        if self._chunked:
            val, _, _ = self.loss_grad_curv(Y, need_curvature=False)
            return torch.tensor(val, device=Y.device, dtype=torch.float64)
        d = self._map_dist(Y)
        if self.model in ("gauss", "copula"):
            dm = (d * self.w).sum() / self.M
            dc = (d - dm) * self.w
            r = ((dc * self.tz).sum() / dc.norm().clamp_min(1e-30)).clamp_min(0.0)
            if self.model == "copula":
                return 1.0 - r
            return 0.5 * torch.log((1.0 - r * r).clamp_min(1e-12))
        e = torch.log(d) * self.w - self.logt
        em = e.sum() / self.M
        var = (((e - em) * self.w) ** 2).sum() / self.M
        return 0.5 * torch.log(var.clamp_min(1e-30))

    @torch.no_grad()
    def _loss_grad_curv_triton(self, Y: torch.Tensor, need_curvature: bool) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        assert self._triton_peers is not None and self._triton_targ is not None
        n = Y.shape[0]
        dev = Y.device
        # Exact identity E[||Y_i - Y_j||^2] = 2 * tr(Cov(Y)) avoids a separate pass for eps2
        yc = Y - Y.mean(0, keepdim=True)
        d2_mean = 2.0 * float((yc * yc).sum(dtype=torch.float64).item()) / max(n, 1)
        eps2 = max(1e-12 * d2_mean, 1e-60)
        sd, sd2, sdt, scnt = triton_pair_moments_2d(Y, self._triton_peers, self._triton_targ, eps2, self._triton_u16)
        M = max(scnt, 1.0)
        dm = sd / M
        ss_d = max(sd2 - M * dm * dm, 0.0)
        dot_dt = sdt - M * dm * self._tm
        norm_dc = max(math.sqrt(ss_d), 1e-30)
        r_raw = dot_dt / (norm_dc * self._t_norm)
        if r_raw <= 0.0:
            z_grad = torch.zeros_like(Y)
            z_curv = torch.zeros(n, device=dev, dtype=Y.dtype) if need_curvature else None
            return (1.0 if self.model == "copula" else 0.0), z_grad, z_curv
        r2 = r_raw * r_raw
        omr2 = max(1.0 - r2, 1e-12)
        val = (1.0 - r_raw) if self.model == "copula" else 0.5 * math.log(omr2)
        if self.model == "copula" or (1.0 - r2 > 1e-12):
            coef = (-1.0 / norm_dc) if self.model == "copula" else (-r_raw / (omr2 * norm_dc))
            inv_t = 1.0 / self._t_norm
            inv_d = r_raw / norm_dc
            grad = triton_pair_grad_2d(
                Y, self._triton_peers, self._triton_targ,
                eps2, coef, self._tm, inv_t, dm, inv_d, self._triton_u16,
            )
        else:
            grad = torch.zeros_like(Y)
        curv = None
        if need_curvature:
            scale_c = (r_raw / max(ss_d, 1e-60)) if self.model == "copula" else (r2 / (omr2 * max(ss_d, 1e-60)))
            curv = (self.pair_deg.to(dev).double() * scale_c).to(Y.dtype)
        return val, grad, curv

    @torch.no_grad()
    def loss_grad_curv(self, Y: torch.Tensor, need_curvature: bool = True) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        """Closed-form analytical value, gradient, and Gauss-Newton diagonal curvature."""
        if (
            self._triton_peers is not None
            and self._triton_targ is not None
            and Y.shape[1] == 2
            and triton_available(Y)
        ):
            return self._loss_grad_curv_triton(Y, need_curvature)
        if self._chunked:
            return self._loss_grad_curv_chunked(Y, need_curvature)
        Y64 = Y.double()
        diff, d = self._diff_and_dist(Y64)
        w = self.w
        if self.model in ("gauss", "copula"):
            dm = (d * w).sum() / self.M
            dc = (d - dm) * w
            ss_d = (dc * dc).sum()
            norm_dc = ss_d.clamp_min(1e-60).sqrt()
            r_raw = float(((dc * self.tz).sum() / norm_dc).item())
            if r_raw <= 0.0:
                z_grad = torch.zeros_like(Y)
                z_curv = torch.zeros(Y.shape[0], device=Y.device, dtype=Y.dtype) if need_curvature else None
                return (1.0 if self.model == "copula" else 0.0), z_grad, z_curv
            d_tilde = dc / norm_dc
            e = (self.tz - r_raw * d_tilde) * w
            if self.model == "copula":
                val = 1.0 - r_raw
                G = (-1.0 / float(norm_dc.item())) * e
                scale_c = r_raw / max(float(ss_d.item()), 1e-60)
            else:
                r2 = r_raw * r_raw
                omr2 = max(1.0 - r2, 1e-12)
                val = 0.5 * math.log(omr2)
                G = torch.zeros_like(d) if (1.0 - r2 <= 1e-12) else (-r_raw / (omr2 * float(norm_dc.item()))) * e
                scale_c = r2 / (omr2 * max(float(ss_d.item()), 1e-60))
            U = (G / d)[..., None] * diff
            grad64 = U.sum(dim=1)
            if not self._regular:
                assert self.landmarks is not None
                grad64.index_add_(0, self.landmarks, -U.sum(dim=0))
            else:
                grad64.index_add_(0, self._peers_flat, -U.reshape(-1, Y.shape[1]))
            curv = (self.pair_deg * scale_c).to(Y.dtype) if need_curvature else None
            return val, grad64.to(Y.dtype), curv

        e = torch.log(d) * w - self.logt
        em = e.sum() / self.M
        ec = (e - em) * w
        ss = float((ec * ec).sum().item())
        var = max(ss / self.M, 1e-30)
        val = 0.5 * math.log(var)
        if ss <= 1e-30 * self.M:
            G_over_d = torch.zeros_like(d)
        else:
            G_over_d = ec / (ss * d * d)
        U = G_over_d[..., None] * diff
        grad64 = U.sum(dim=1)
        if not self._regular:
            assert self.landmarks is not None
            grad64.index_add_(0, self.landmarks, -U.sum(dim=0))
        else:
            grad64.index_add_(0, self._peers_flat, -U.reshape(-1, Y.shape[1]))
        curv = None
        if need_curvature:
            per = w / (d * d)
            h = per.sum(dim=1)
            if not self._regular:
                assert self.landmarks is not None
                h = h.index_add(0, self.landmarks, per.sum(dim=0))
            else:
                h = h.index_add(0, self._peers_flat, per.reshape(-1))
            curv = (h / max(ss, 1e-30)).to(Y.dtype)
        return val, grad64.to(Y.dtype), curv

    def _chunk_diff(self, Y: torch.Tensor, s: int, e_idx: int, Yl: torch.Tensor | None):
        yb = Y[s:e_idx].double()
        if not self._regular:
            assert Yl is not None
            return yb[:, None, :] - Yl[None, :, :], None
        assert self.peers is not None
        pb = self.peers[s:e_idx].to(Y.device).long()
        return yb[:, None, :] - Y[pb].double(), pb

    @torch.no_grad()
    def _loss_grad_curv_chunked(self, Y: torch.Tensor, need_curvature: bool) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        n, m_dim = Y.shape
        dev = Y.device
        K = self.targets.shape[1]
        step = _CHUNK_THRESHOLD
        Yl = Y[self.landmarks].double() if not self._regular and self.landmarks is not None else None

        # Pass 1: scale-homogeneous eps2
        d2_sum = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            d2_b = (diff * diff).sum(-1)
            d2_sum += float((d2_b * wb).sum().item())
        eps2 = max(1e-12 * (d2_sum / self.M), 1e-60)

        if self.model in ("gauss", "copula"):
            d_sum = 0.0
            for s in range(0, n, step):
                e_idx = min(n, s + step)
                tb = self.targets[s:e_idx].to(dev).double()
                wb = self._chunk_mask(s, tb).double()
                diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
                db = torch.sqrt((diff * diff).sum(-1) + eps2)
                d_sum += float((db * wb).sum().item())
            dm = d_sum / self.M

            ss_d = 0.0
            dot_dt = 0.0
            for s in range(0, n, step):
                e_idx = min(n, s + step)
                tb_raw = self.targets[s:e_idx].to(dev)
                tb = tb_raw.double()
                wb = self._chunk_mask(s, tb).double()
                t_eff = self._eval_copula_chunk(tb_raw) if self.model == "copula" else tb
                diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
                db = torch.sqrt((diff * diff).sum(-1) + eps2)
                dc = (db - dm) * wb
                tc = (t_eff - self._tm) * wb
                ss_d += float((dc * dc).sum().item())
                dot_dt += float((dc * tc).sum().item())
            norm_dc = max(math.sqrt(ss_d), 1e-30)
            r_raw = dot_dt / (norm_dc * self._t_norm)
            if r_raw <= 0.0:
                z_grad = torch.zeros_like(Y)
                z_curv = torch.zeros(n, device=dev, dtype=Y.dtype) if need_curvature else None
                return (1.0 if self.model == "copula" else 0.0), z_grad, z_curv
            r2 = r_raw * r_raw
            omr2 = max(1.0 - r2, 1e-12)
            val = (1.0 - r_raw) if self.model == "copula" else 0.5 * math.log(omr2)
            grad = torch.zeros_like(Y)
            if self.model == "copula" or (1.0 - r2 > 1e-12):
                lm_acc = torch.zeros((K, m_dim), device=dev, dtype=torch.float64) if not self._regular else None
                coef = (-1.0 / norm_dc) if self.model == "copula" else (-r_raw / (omr2 * norm_dc))
                inv_t = 1.0 / self._t_norm
                inv_d = r_raw / norm_dc
                for s in range(0, n, step):
                    e_idx = min(n, s + step)
                    tb_raw = self.targets[s:e_idx].to(dev)
                    tb = tb_raw.double()
                    wb = self._chunk_mask(s, tb).double()
                    t_eff = self._eval_copula_chunk(tb_raw) if self.model == "copula" else tb
                    diff, pb = self._chunk_diff(Y, s, e_idx, Yl)
                    db = torch.sqrt((diff * diff).sum(-1) + eps2)
                    eb = ((t_eff - self._tm) * inv_t - (db - dm) * inv_d) * wb
                    Ub = ((coef * eb) / db)[..., None] * diff
                    grad[s:e_idx] += Ub.sum(dim=1).to(Y.dtype)
                    if not self._regular:
                        assert lm_acc is not None
                        lm_acc -= Ub.sum(dim=0)
                    else:
                        assert pb is not None
                        grad.index_add_(0, pb.reshape(-1), -Ub.reshape(-1, m_dim).to(Y.dtype))
                if not self._regular:
                    assert self.landmarks is not None and lm_acc is not None
                    grad.index_add_(0, self.landmarks, lm_acc.to(Y.dtype))
            curv = None
            if need_curvature:
                scale_c = (r_raw / max(ss_d, 1e-60)) if self.model == "copula" else (r2 / (omr2 * max(ss_d, 1e-60)))
                curv = (self.pair_deg.to(dev).double() * scale_c).to(Y.dtype)
            return val, grad, curv

        # Chunked lognormal
        e_sum = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            db = torch.sqrt((diff * diff).sum(-1) + eps2)
            eb = (torch.log(db) - torch.log(tb.clamp_min(1e-30))) * wb
            e_sum += float(eb.sum().item())
        em = e_sum / self.M
        ss = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            db = torch.sqrt((diff * diff).sum(-1) + eps2)
            ec = (torch.log(db) - torch.log(tb.clamp_min(1e-30)) - em) * wb
            ss += float((ec * ec).sum().item())
        var = max(ss / self.M, 1e-30)
        val = 0.5 * math.log(var)
        grad = torch.zeros_like(Y)
        curv64 = torch.zeros(n, device=dev, dtype=torch.float64) if need_curvature else None
        lm_acc = torch.zeros((K, m_dim), device=dev, dtype=torch.float64) if not self._regular else None
        lm_curv = torch.zeros(K, device=dev, dtype=torch.float64) if not self._regular else None
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, pb = self._chunk_diff(Y, s, e_idx, Yl)
            d2_b = (diff * diff).sum(-1) + eps2
            db = torch.sqrt(d2_b)
            if ss > 1e-30 * self.M:
                ec = (torch.log(db) - torch.log(tb.clamp_min(1e-30)) - em) * wb
                Ub = (ec / (ss * d2_b))[..., None] * diff
                grad[s:e_idx] += Ub.sum(dim=1).to(Y.dtype)
                if not self._regular:
                    assert lm_acc is not None
                    lm_acc -= Ub.sum(dim=0)
                else:
                    assert pb is not None
                    grad.index_add_(0, pb.reshape(-1), -Ub.reshape(-1, m_dim).to(Y.dtype))
            if need_curvature and curv64 is not None:
                per = wb / d2_b
                curv64[s:e_idx] += per.sum(dim=1)
                if not self._regular:
                    assert lm_curv is not None
                    lm_curv += per.sum(dim=0)
                else:
                    assert pb is not None
                    curv64.index_add_(0, pb.reshape(-1), per.reshape(-1))
        if not self._regular:
            assert self.landmarks is not None and lm_acc is not None
            grad.index_add_(0, self.landmarks, lm_acc.to(Y.dtype))
            if need_curvature and curv64 is not None and lm_curv is not None:
                curv64.index_add_(0, self.landmarks, lm_curv)
        curv = (curv64 / max(ss, 1e-30)).to(Y.dtype) if (need_curvature and curv64 is not None) else None
        return val, grad, curv

    @torch.no_grad()
    def loss_grad(self, Y: torch.Tensor) -> tuple[float, torch.Tensor]:
        val, grad, _ = self.loss_grad_curv(Y, need_curvature=False)
        return val, grad

    @torch.no_grad()
    def curvature(self, Y: torch.Tensor) -> torch.Tensor:
        """Gauss-Newton diagonal of the per-pair NLL with respect to each point (scalar per point)."""
        _, _, curv = self.loss_grad_curv(Y, need_curvature=True)
        assert curv is not None
        return curv

    @torch.no_grad()
    def fit_params(self, Y: torch.Tensor) -> dict:
        """Fitted measurement model at Y, for placing new points: alpha, beta, residual variance, r."""
        if (
            self._triton_peers is not None
            and self._triton_targ is not None
            and self.model in ("gauss", "copula")
            and Y.shape[1] == 2
            and triton_available(Y)
        ):
            n = Y.shape[0]
            yc = Y - Y.mean(0, keepdim=True)
            d2_mean = 2.0 * float((yc * yc).sum(dtype=torch.float64).item()) / max(n, 1)
            eps2 = max(1e-12 * d2_mean, 1e-60)
            sd, sd2, sdt, scnt = triton_pair_moments_2d(Y, self._triton_peers, self._triton_targ, eps2, self._triton_u16)
            M = max(scnt, 1.0)
            dm = sd / M
            vd = max((sd2 - M * dm * dm) / M, 1e-30)
            cov = (sdt - M * dm * self._tm) / M
            vt = (self._t_norm ** 2) / M
            beta = max(cov / vd, 0.0)
            alpha = self._tm - beta * dm
            res = max(vt - 2.0 * beta * cov + beta * beta * vd, 0.0)
            r = cov / (math.sqrt(max(vt, 1e-30)) * math.sqrt(vd))
            out = dict(model=self.model, alpha=float(alpha), beta=float(beta), sigma2=float(res), r=float(r))
            if self.model == "copula":
                out["cdf_knots"] = self._cdf_knots
                out["vt"] = float(vt)
            return out
        if not self._chunked:
            d = self._map_dist(Y)
            w = self.w
            if self.model in ("gauss", "copula"):
                t = self._t_cop if self.model == "copula" else self.targets.double()
                tm = (t * w).sum() / self.M
                dm = (d * w).sum() / self.M
                cov = (((t - tm) * (d - dm)) * w).sum() / self.M
                vt = (((t - tm) ** 2) * w).sum() / self.M
                vd = (((d - dm) ** 2) * w).sum() / self.M
                beta = (cov / vd.clamp_min(1e-30)).clamp_min(0.0)
                alpha = tm - beta * dm
                res = (((t - alpha - beta * d) ** 2) * w).sum() / self.M
                r = cov / (vt.clamp_min(1e-30).sqrt() * vd.clamp_min(1e-30).sqrt())
                out = dict(model=self.model, alpha=float(alpha), beta=float(beta), sigma2=float(res), r=float(r))
                if self.model == "copula":
                    out["cdf_knots"] = self._cdf_knots
                    out["vt"] = float(vt)
                return out
            e = self.logt - torch.log(d) * w
            alpha = e.sum() / self.M
            res = (((e - alpha) * w) ** 2).sum() / self.M
            return dict(model="lognormal", alpha=float(alpha), beta=1.0, sigma2=float(res), r=float("nan"))

        n = Y.shape[0]
        dev = Y.device
        step = _CHUNK_THRESHOLD
        Yl = Y[self.landmarks].double() if not self._regular and self.landmarks is not None else None
        d2_sum = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            d2_sum += float(((diff * diff).sum(-1) * wb).sum().item())
        eps2 = max(1e-12 * (d2_sum / self.M), 1e-60)
        if self.model in ("gauss", "copula"):
            d_sum = 0.0
            for s in range(0, n, step):
                e_idx = min(n, s + step)
                tb = self.targets[s:e_idx].to(dev).double()
                wb = self._chunk_mask(s, tb).double()
                diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
                db = torch.sqrt((diff * diff).sum(-1) + eps2)
                d_sum += float((db * wb).sum().item())
            dm = d_sum / self.M
            cov_sum = vd_sum = 0.0
            for s in range(0, n, step):
                e_idx = min(n, s + step)
                tb_raw = self.targets[s:e_idx].to(dev)
                tb = tb_raw.double()
                wb = self._chunk_mask(s, tb).double()
                t_eff = self._eval_copula_chunk(tb_raw) if self.model == "copula" else tb
                diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
                db = torch.sqrt((diff * diff).sum(-1) + eps2)
                dc = (db - dm) * wb
                tc = (t_eff - self._tm) * wb
                cov_sum += float((tc * dc).sum().item())
                vd_sum += float((dc * dc).sum().item())
            vt = (self._t_norm ** 2) / self.M
            vd = max(vd_sum / self.M, 1e-30)
            cov = cov_sum / self.M
            beta = max(cov / vd, 0.0)
            alpha = self._tm - beta * dm
            res_sum = 0.0
            for s in range(0, n, step):
                e_idx = min(n, s + step)
                tb_raw = self.targets[s:e_idx].to(dev)
                tb = tb_raw.double()
                wb = self._chunk_mask(s, tb).double()
                t_eff = self._eval_copula_chunk(tb_raw) if self.model == "copula" else tb
                diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
                db = torch.sqrt((diff * diff).sum(-1) + eps2)
                res_sum += float((((t_eff - alpha - beta * db) ** 2) * wb).sum().item())
            r = cov / (math.sqrt(max(vt, 1e-30)) * math.sqrt(vd))
            out = dict(model=self.model, alpha=float(alpha), beta=float(beta), sigma2=float(res_sum / self.M), r=float(r))
            if self.model == "copula":
                out["cdf_knots"] = self._cdf_knots
                out["vt"] = float(vt)
            return out
        e_sum = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            db = torch.sqrt((diff * diff).sum(-1) + eps2)
            e_sum += float(((torch.log(tb.clamp_min(1e-30)) - torch.log(db)) * wb).sum().item())
        alpha = e_sum / self.M
        res_sum = 0.0
        for s in range(0, n, step):
            e_idx = min(n, s + step)
            tb = self.targets[s:e_idx].to(dev).double()
            wb = self._chunk_mask(s, tb).double()
            diff, _ = self._chunk_diff(Y, s, e_idx, Yl)
            db = torch.sqrt((diff * diff).sum(-1) + eps2)
            res_sum += float((((torch.log(tb.clamp_min(1e-30)) - torch.log(db) - alpha) ** 2) * wb).sum().item())
        return dict(model="lognormal", alpha=float(alpha), beta=1.0, sigma2=float(res_sum / self.M), r=float("nan"))


def point_loss_grad(
    y: torch.Tensor,
    Yl: torch.Tensor,
    delta: torch.Tensor,
    params: dict,
    return_curvature: bool = False,
):
    """Gradient of the per-point conditional NLL  sum_a res_a^2 / (2 L sigma^2)  for new points y (m, c),
    with res the residual of the fitted measurement model; optionally its Gauss-Newton curvature."""
    diff = y[:, None, :] - Yl[None, :, :]
    d2 = (diff * diff).sum(-1)
    eps2 = (1e-12 * d2.mean()).clamp_min(1e-30)
    d = (d2 + eps2).sqrt()
    L = Yl.shape[0]
    if params["model"] == "copula":
        knots = params["cdf_knots"].to(delta.device)
        k = float(max(knots.numel() - 1, 1))
        u = torch.searchsorted(knots, delta.float().contiguous()).to(d.dtype).clamp_(0.0, k) / k
        res = u - params["alpha"] - params["beta"] * d
        dres_dd = torch.full_like(d, -params["beta"])
        s2 = L * max(params.get("vt", 1.0 / 12.0), 1e-6)
    elif params["model"] == "gauss":                        # res = delta - alpha - beta d
        res = delta - params["alpha"] - params["beta"] * d
        dres_dd = torch.full_like(d, -params["beta"])
        s2 = L * max(params["sigma2"], 1e-30)
    else:                                                 # res = log delta - alpha - log d
        res = torch.log(delta.clamp_min(1e-30)) - params["alpha"] - torch.log(d)
        dres_dd = -1.0 / d
        s2 = L * max(params["sigma2"], 1e-30)
    coef = (res * dres_dd / s2)[..., None]
    g = (coef * diff / d[..., None]).sum(1)
    if return_curvature:
        return g, (dres_dd ** 2).sum(1) / s2
    return g
