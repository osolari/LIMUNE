"""Global term: a measurement model for point-to-landmark distances (maximum-likelihood MDS).

Pairs (i, a), i = 1..N, a in the landmark set, i != a. Target delta_ia, map distance d_ia(Y).

The data are the response and the map is latent, as in the graph-coupling reading of the KL term:

gauss (affine Gaussian):  delta = alpha + beta d(Y) + eps, eps ~ N(0, s^2), beta >= 0.
    Profiling out (alpha, beta, s^2): NLL / M = (1/2) log(1 - r_+^2) + const, r = Pearson corr(d, delta),
    r_+ = max(r, 0) (for r <= 0 the constrained optimum is beta = 0 and the term is flat),
    because SS_res = SS_tot(delta) (1 - r^2) and SS_tot(delta) does not depend on Y. (Regressing d on delta
    instead would add (1/2) log SS_tot(d), which rewards shrinking the map: the scale would not be identified.)
lognormal (Ramsay 1977):  log delta = alpha + log d(Y) + eps.
    Profiling out (alpha, s^2):      NLL / M = (1/2) log Var(log delta - log d) + const.

Both are invariant to translation, rotation and scaling of Y, so they never compete with the KL term
over the scale of the map. The per-pair normalisation puts the term on the same per-unit footing as
KL(P || Q); its weight lambda is a generalised-Bayes learning rate (Bissiri, Holmes and Walker 2016).
"""
from __future__ import annotations

import math

import torch


class DistanceLikelihood:
    def __init__(self, targets: torch.Tensor, landmarks: torch.Tensor, model: str = "gauss"):
        if model not in ("gauss", "lognormal"):
            raise ValueError(f"global_model must be 'gauss' or 'lognormal', got {model!r}")
        self.model = model
        self.landmarks = landmarks
        n, L = targets.shape
        mask = torch.ones(n, L, device=targets.device, dtype=torch.bool)
        mask[landmarks, torch.arange(L, device=targets.device)] = False
        if model == "lognormal":
            pos_mean = targets[mask].mean()
            mask &= targets > 1e-6 * pos_mean
        self.mask = mask
        self.w = mask.double()
        self.M = float(self.w.sum())
        if self.M < 1.0:
            raise ValueError("not enough valid point-to-landmark pairs for DistanceLikelihood")
        # Precompute pair degree n_i = #{pairs containing point i} for O(N) Gaussian curvature
        deg = self.w.sum(dim=1)
        deg = deg.index_add(0, landmarks, self.w.sum(dim=0))
        self.pair_deg = deg
        t = targets.double()
        if model == "gauss":
            tm = (t * self.w).sum() / self.M
            tc = (t - tm) * self.w
            self.tz = tc / tc.norm().clamp_min(1e-30)
        else:
            self.logt = torch.log(t.clamp_min(1e-30)) * self.w
        self.targets = targets

    def _diff_and_dist(self, Y64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Yl = Y64[self.landmarks]
        diff = Y64[:, None, :] - Yl[None, :, :]
        d2 = (diff * diff).sum(-1)
        # Scale-homogeneous smoothing floor preserves exact invariance under Y -> c Y across all scales
        d2_mean = (d2 * self.w).sum() / self.M
        eps2 = (1e-12 * d2_mean).clamp_min(1e-60)
        return diff, torch.sqrt(d2 + eps2)

    def _map_dist(self, Y: torch.Tensor) -> torch.Tensor:
        _, d = self._diff_and_dist(Y.double())
        return d

    @torch.no_grad()
    def value(self, Y: torch.Tensor) -> torch.Tensor:
        d = self._map_dist(Y)
        if self.model == "gauss":
            dm = (d * self.w).sum() / self.M
            dc = (d - dm) * self.w
            r = ((dc * self.tz).sum() / dc.norm().clamp_min(1e-30)).clamp_min(0.0)
            return 0.5 * torch.log((1.0 - r * r).clamp_min(1e-12))
        e = torch.log(d) * self.w - self.logt
        em = e.sum() / self.M
        var = (((e - em) * self.w) ** 2).sum() / self.M
        return 0.5 * torch.log(var.clamp_min(1e-30))

    @torch.no_grad()
    def loss_grad_curv(self, Y: torch.Tensor, need_curvature: bool = True) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        """Closed-form analytical value, gradient, and Gauss-Newton diagonal curvature in a single pass."""
        Y64 = Y.double()
        diff, d = self._diff_and_dist(Y64)
        w = self.w
        if self.model == "gauss":
            dm = (d * w).sum() / self.M
            dc = (d - dm) * w
            ss_d = (dc * dc).sum()
            norm_dc = ss_d.clamp_min(1e-60).sqrt()
            r_raw = float(((dc * self.tz).sum() / norm_dc).item())
            if r_raw <= 0.0:
                z_grad = torch.zeros_like(Y)
                z_curv = torch.zeros(Y.shape[0], device=Y.device, dtype=Y.dtype) if need_curvature else None
                return 0.0, z_grad, z_curv
            r2 = r_raw * r_raw
            omr2 = max(1.0 - r2, 1e-12)
            val = 0.5 * math.log(omr2)
            if 1.0 - r2 <= 1e-12:
                G = torch.zeros_like(d)
            else:
                d_tilde = dc / norm_dc
                e = (self.tz - r_raw * d_tilde) * w
                G = (-r_raw / (omr2 * float(norm_dc.item()))) * e
            U = (G / d)[..., None] * diff
            grad64 = U.sum(dim=1)
            grad64.index_add_(0, self.landmarks, -U.sum(dim=0))
            curv = None
            if need_curvature:
                # beta^2 / SS_res = r^2 / ((1 - r^2) * SS_tot(d))
                scale_c = r2 / (omr2 * max(float(ss_d.item()), 1e-60))
                curv = (self.pair_deg * scale_c).to(Y.dtype)
            return val, grad64.to(Y.dtype), curv

        # lognormal: (1/2) log(SS / M), SS = sum_{pairs} ((log d - log delta) - mean)^2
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
        grad64.index_add_(0, self.landmarks, -U.sum(dim=0))
        curv = None
        if need_curvature:
            per = w / (d * d)
            h = per.sum(dim=1)
            h = h.index_add(0, self.landmarks, per.sum(dim=0))
            curv = (h / max(ss, 1e-30)).to(Y.dtype)
        return val, grad64.to(Y.dtype), curv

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
        d = self._map_dist(Y)
        t = self.targets.double()
        w = self.w
        if self.model == "gauss":                         # delta = alpha + beta d + eps
            tm = (t * w).sum() / self.M
            dm = (d * w).sum() / self.M
            cov = (((t - tm) * (d - dm)) * w).sum() / self.M
            vt = (((t - tm) ** 2) * w).sum() / self.M
            vd = (((d - dm) ** 2) * w).sum() / self.M
            beta = (cov / vd.clamp_min(1e-30)).clamp_min(0.0)
            alpha = tm - beta * dm
            res = (((t - alpha - beta * d) ** 2) * w).sum() / self.M
            r = cov / (vt.clamp_min(1e-30).sqrt() * vd.clamp_min(1e-30).sqrt())
            return dict(model="gauss", alpha=float(alpha), beta=float(beta), sigma2=float(res), r=float(r))
        e = self.logt - torch.log(d) * w                  # log delta = alpha + log d + eps
        alpha = e.sum() / self.M
        res = (((e - alpha) * w) ** 2).sum() / self.M
        return dict(model="lognormal", alpha=float(alpha), beta=1.0, sigma2=float(res), r=float("nan"))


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
    if params["model"] == "gauss":                        # res = delta - alpha - beta d
        res = delta - params["alpha"] - params["beta"] * d
        dres_dd = torch.full_like(d, -params["beta"])
    else:                                                 # res = log delta - alpha - log d
        res = torch.log(delta.clamp_min(1e-30)) - params["alpha"] - torch.log(d)
        dres_dd = -1.0 / d
    s2 = L * max(params["sigma2"], 1e-30)
    coef = (res * dres_dd / s2)[..., None]
    g = (coef * diff / d[..., None]).sum(1)
    if return_curvature:
        return g, (dres_dd ** 2).sum(1) / s2
    return g
