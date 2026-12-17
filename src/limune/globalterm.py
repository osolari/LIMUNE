"""Global term: a measurement model for point-to-landmark distances (maximum-likelihood MDS).

Pairs (i, a), i = 1..N, a in the landmark set, i != a. Target delta_ia, map distance d_ia(Y).

gauss (affine Gaussian):  d = alpha + beta delta + eps, eps ~ N(0, s^2).
    Profiling out (alpha, beta, s^2): NLL / M = (1/2) log(1 - r^2) + const, r = Pearson corr(d, delta).
lognormal (Ramsay 1977):  log d = alpha + log delta + eps.
    Profiling out (alpha, s^2):      NLL / M = (1/2) log Var(log d - log delta) + const.

Both are invariant to translation, rotation and scaling of Y, so they never compete with the KL term
over the scale of the map. The per-pair normalisation puts the term on the same per-unit footing as
KL(P || Q); its weight lambda is a generalised-Bayes learning rate (Bissiri, Holmes and Walker 2016).
"""
from __future__ import annotations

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
            mask &= targets > 1e-6 * targets[mask].mean()
        self.mask = mask
        self.w = mask.double()
        self.M = float(self.w.sum())
        t = targets.double()
        if model == "gauss":
            tm = (t * self.w).sum() / self.M
            tc = (t - tm) * self.w
            self.tz = tc / tc.norm()
        else:
            self.logt = torch.log(t.clamp_min(1e-30)) * self.w
        self.targets = targets

    def _map_dist(self, Y: torch.Tensor) -> torch.Tensor:
        Yl = Y[self.landmarks]
        d2 = ((Y[:, None, :] - Yl[None, :, :]) ** 2).sum(-1)
        eps2 = 1e-12 + 1e-8 * d2.detach().mean()
        return torch.sqrt(d2 + eps2)

    def value(self, Y: torch.Tensor) -> torch.Tensor:
        d = self._map_dist(Y.double())
        if self.model == "gauss":
            dm = (d * self.w).sum() / self.M
            dc = (d - dm) * self.w
            r = (dc * self.tz).sum() / dc.norm().clamp_min(1e-30)
            return 0.5 * torch.log((1.0 - r * r).clamp_min(1e-12))
        e = (torch.log(d) * self.w - self.logt)
        em = e.sum() / self.M
        var = (((e - em) * self.w) ** 2).sum() / self.M
        return 0.5 * torch.log(var.clamp_min(1e-30))

    def loss_grad(self, Y: torch.Tensor) -> tuple[float, torch.Tensor]:
        Yv = Y.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            val = self.value(Yv)
            (g,) = torch.autograd.grad(val, Yv)
        return float(val.detach()), g.to(Y.dtype)

    @torch.no_grad()
    def curvature(self, Y: torch.Tensor) -> torch.Tensor:
        """Gauss-Newton diagonal of the per-pair NLL with respect to each point (scalar per point).

        gauss: (1/2) log SS_res has Hessian ~ sum_pairs grad(res) grad(res)^T / SS_res, |grad d| = 1, so
        h_i = n_i / SS_res with n_i the number of pairs that involve i (landmarks appear in every row).
        lognormal: residual log d, |grad log d| = 1 / d, so h_i = sum_pairs(i) d^-2 / SS_res."""
        d = self._map_dist(Y.double())
        w = self.w
        if self.model == "gauss":
            t = self.targets.double()
            tm = (t * w).sum() / self.M
            dm = (d * w).sum() / self.M
            beta = (((t - tm) * (d - dm)) * w).sum() / (((t - tm) ** 2) * w).sum()
            res = (d - dm - beta * (t - tm)) * w
            ss = (res ** 2).sum().clamp_min(1e-30)
            per = w
        else:
            e = (torch.log(d) * w - self.logt)
            em = e.sum() / self.M
            ss = (((e - em) * w) ** 2).sum().clamp_min(1e-30)
            per = w / (d * d)
        h = per.sum(1)
        h = h.index_add(0, self.landmarks, per.sum(0))
        return (h / ss).to(Y.dtype)

    @torch.no_grad()
    def fit_params(self, Y: torch.Tensor) -> dict:
        """Fitted measurement model at Y, for placing new points: alpha, beta, residual variance, r."""
        d = self._map_dist(Y.double())
        t = self.targets.double()
        w = self.w
        if self.model == "gauss":
            tm = (t * w).sum() / self.M
            dm = (d * w).sum() / self.M
            cov = (((t - tm) * (d - dm)) * w).sum() / self.M
            vt = (((t - tm) ** 2) * w).sum() / self.M
            vd = (((d - dm) ** 2) * w).sum() / self.M
            beta = cov / vt
            alpha = dm - beta * tm
            res = ((d - alpha - beta * t) ** 2 * w).sum() / self.M
            r = cov / (vt.sqrt() * vd.sqrt())
            return dict(model="gauss", alpha=float(alpha), beta=float(beta), sigma2=float(res), r=float(r))
        e = (torch.log(d) * w - self.logt)
        alpha = e.sum() / self.M
        res = (((e - alpha) * w) ** 2).sum() / self.M
        return dict(model="lognormal", alpha=float(alpha), beta=1.0, sigma2=float(res), r=float("nan"))


def point_loss_grad(y: torch.Tensor, Yl: torch.Tensor, delta: torch.Tensor, params: dict,
                    return_curvature: bool = False):
    """Gradient of the per-point conditional NLL  sum_a res_a^2 / (2 L sigma^2)  for new points y (m, 2);
    optionally its Gauss-Newton curvature (scalar per point)."""
    diff = y[:, None, :] - Yl[None, :, :]
    d = (diff ** 2).sum(-1).add(1e-12).sqrt()
    L = Yl.shape[0]
    if params["model"] == "gauss":
        res = d - params["alpha"] - params["beta"] * delta
        dres_dd = torch.ones_like(d)
    else:
        res = torch.log(d) - torch.log(delta.clamp_min(1e-30)) - params["alpha"]
        dres_dd = 1.0 / d
    s2 = L * max(params["sigma2"], 1e-30)
    coef = (res * dres_dd / s2)[..., None]
    g = (coef * diff / d[..., None]).sum(1)
    if return_curvature:
        return g, (dres_dd ** 2).sum(1) / s2
    return g
