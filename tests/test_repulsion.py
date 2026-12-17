import torch

from limune.repulsion import FrozenReference, exact_fields, fft_fields, repulsion


def _layout(n_per=400, outliers=8):
    g = torch.Generator().manual_seed(1)
    c = torch.randn(8, 2, generator=g) * 25
    Y = torch.cat([c[i] + 3 * torch.randn(n_per, 2, generator=g) for i in range(8)])
    return torch.cat([Y, 300 * torch.randn(outliers, 2, generator=g)])


def test_fft_matches_exact_including_outliers():
    Y = _layout()
    n = Y.shape[0]
    for nu in (1.0, 0.5, 2.0):
        z, F = exact_fields(Y, Y, nu, self_index=torch.arange(n))
        Z2, F2, info = fft_fields(Y, nu)
        assert info["n_out"] > 0
        assert abs(float(Z2) - float(z.sum())) / float(z.sum()) < 2e-3
        assert float((F2 - F).norm() / F.norm()) < 3e-2


def test_exact_excludes_self():
    Y = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    Z, F, _ = repulsion(Y, 1.0)
    assert abs(float(Z) - 2 * 0.5) < 1e-6           # w(1) = 1/2, both ordered pairs
    assert torch.allclose(F[0], torch.tensor([-0.25, 0.0]))   # g(1) (y0 - y1) = 1/4 * (-1, 0)


def test_frozen_reference_matches_exact():
    Y = _layout(n_per=700)
    q = torch.randn(50, 2) * 30
    fr = FrozenReference(Y, 1.0, exact_threshold=100)
    z, F = fr.at(q)
    z0, F0 = exact_fields(q, Y, 1.0)
    assert float((z - z0).abs().max() / z0.abs().max()) < 5e-3
    assert float((F - F0).norm() / F0.norm()) < 3e-2
