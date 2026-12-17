import math

import torch

from limune.affinities import (
    _undirected_edges,
    dyadic_scales,
    entropic_rows,
    multiscale_affinities,
    symmetric_entropic_affinity,
)
from limune.knn import knn


def test_entropic_rows_hit_perplexity():
    X = torch.randn(300, 5)
    d2, _ = knn(X, 90, exclude_self=True)
    for K in (2, 8, 30):
        p, _ = entropic_rows(d2, K)
        H = -(p.double() * torch.log(p.double().clamp_min(1e-300))).sum(1)
        assert torch.allclose(p.sum(1), torch.ones(300), atol=1e-5)
        assert float((H - math.log(K)).abs().max()) < 1e-3


def test_dyadic_scales():
    assert dyadic_scales(1000) == [2, 4, 8, 16, 32, 64, 128]
    assert dyadic_scales(1000, "sqrt") == [2, 4, 8, 16]
    assert dyadic_scales(1000, 10) == [2, 4, 8]


def test_multiscale_joint_is_symmetric_distribution(blobs):
    X, _ = blobs
    msa = multiscale_affinities(torch.tensor(X), affinity="ea")
    n = X.shape[0]
    assert abs(float(msa.vals.double().sum()) - 1.0) < 1e-6
    assert float(msa.vals.min()) >= 0
    P = torch.sparse_coo_tensor(torch.stack([msa.rows, msa.cols]), msa.vals.double(), (n, n)).to_dense()
    assert torch.allclose(P, P.T, atol=1e-10)
    assert float(P.diagonal().abs().max()) == 0.0
    assert msa.scales[-1] <= n / 4 and set(msa.subsamples) == {K for K in msa.scales if K > 32}


def test_sea_converges_at_moderate_perplexity():
    X = torch.randn(300, 10)
    K = 32
    d2, idx = knn(X, 3 * K, exclude_self=True)
    _, beta = entropic_rows(d2, K)
    ei, ej, cost = _undirected_edges(idx, d2, 300)
    res = symmetric_entropic_affinity(ei, ej, cost, 300, K, beta, max_iter=4000)
    assert res.max_row_error < 1e-2 and res.max_entropy_error < 5e-2
