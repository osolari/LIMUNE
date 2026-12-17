import torch

from limune.affinities import multiscale_affinities
from limune.globalterm import DistanceLikelihood
from limune.repulsion import repulsion
from limune.targets import ambient_targets


def _kl(Y, rows, cols, P, plogp, nu):
    d2 = ((Y[rows] - Y[cols]) ** 2).sum(1)
    logw = -0.5 * (nu + 1) * torch.log1p(d2 / nu)
    D2 = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    W = (1 + D2 / nu) ** (-(nu + 1) / 2)
    W.fill_diagonal_(0)
    return plogp - (P * logw).sum() + torch.log(W.sum())


def test_kl_gradient_matches_finite_differences():
    torch.set_default_dtype(torch.float64)
    try:
        X = torch.randn(60, 4)
        msa = multiscale_affinities(X.float(), affinity="ea")
        rows, cols, P = msa.rows, msa.cols, msa.vals.double()
        for nu in (1.0, 0.6, 3.0):
            Y = torch.randn(60, 2) * 2
            c = 2 * (nu + 1) / nu
            diff = Y[rows] - Y[cols]
            u = 1 / (1 + (diff ** 2).sum(1) / nu)
            A = torch.zeros_like(Y).index_add_(0, rows, (P * u)[:, None] * diff)
            Z, F, _ = repulsion(Y, nu)
            grad = c * (A - F / Z)
            num = torch.zeros_like(Y)
            h = 1e-6
            for i in range(60):
                for k in range(2):
                    Yp, Ym = Y.clone(), Y.clone()
                    Yp[i, k] += h
                    Ym[i, k] -= h
                    num[i, k] = (_kl(Yp, rows, cols, P, 0.0, nu) - _kl(Ym, rows, cols, P, 0.0, nu)) / (2 * h)
            assert float((grad - num).norm() / num.norm()) < 1e-5
    finally:
        torch.set_default_dtype(torch.float32)


def test_distance_likelihood_is_scale_invariant_and_fits_r():
    X = torch.randn(200, 5)
    lm = torch.arange(0, 200, 10)
    T = ambient_targets(X, lm)
    for model in ("gauss", "lognormal"):
        dl = DistanceLikelihood(T, lm, model)
        Y = torch.randn(200, 2)
        v1, g1 = dl.loss_grad(Y)
        v2, g2 = dl.loss_grad(7.0 * Y + 3.0)
        assert abs(v1 - v2) < 1e-6
        assert torch.allclose(g1, 7.0 * g2, rtol=1e-3, atol=1e-8)       # degree -1 homogeneity
        assert abs(float((g1 * Y).sum())) < 1e-5 * float(g1.norm() * Y.norm())   # no radial component
    dl = DistanceLikelihood(T, lm, "gauss")
    Yp = X[:, :2]
    r = dl.fit_params(Yp)["r"]
    assert abs(0.5 * torch.log(torch.tensor(1 - r * r)).item() - dl.loss_grad(Yp)[0]) < 1e-6
