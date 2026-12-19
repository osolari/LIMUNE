import warnings

import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.neighbors import NearestNeighbors

from limune import LIMUNE, ConformalNovelty, benjamini_hochberg, benjamini_yekutieli
from limune._utils import InputScaler
from limune.affinities import conditional_affinities, multiscale_affinities
from limune.globalterm import DistanceLikelihood
from limune.repulsion import FrozenReference, GridField, exact_fields, fft_fields, make_grid
from limune.targets import (
    ambient_targets,
    diffusion_targets,
    geodesic_targets,
    intrinsic_coordinates,
)


def test_sea_converges_across_all_dyadic_scales_on_digits():
    X_raw, y = load_digits(return_X_y=True)
    X = InputScaler("euclidean").fit_transform(X_raw[:600], torch.device("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        msa = multiscale_affinities(X, affinity="sea", seed=0)
    assert set(msa.diagnostics["sea"]) == {2, 4, 8, 16, 32}
    for K, info in msa.diagnostics["sea"].items():
        assert info["row_err"] < 1e-3, f"SEA row error at K={K}: {info['row_err']}"
        assert info["entropy_err"] < 5e-3, f"SEA entropy error at K={K}: {info['entropy_err']}"
    m = LIMUNE(affinity="sea", max_iter=200, seed=0).fit(X_raw[:300])
    assert np.isfinite(m.embedding_.numpy()).all()


def test_conditional_affinities_merges_duplicates_uniquely():
    torch.manual_seed(0)
    X = torch.randn(400, 6)
    msa = multiscale_affinities(X, affinity="ea", seed=0)
    cols, probs = conditional_affinities(X[:30] + 0.05 * torch.randn(30, 6), X, msa)
    assert torch.allclose(probs.sum(dim=1), torch.ones(30), atol=1e-5)
    for q in range(30):
        nz = cols[q][probs[q] > 0]
        assert len(nz) == len(torch.unique(nz))


def test_analytical_distance_likelihood_matches_fd_and_16_decade_scale():
    torch.manual_seed(7)
    Xd = torch.randn(45, 6, dtype=torch.float64)
    lm = torch.arange(0, 45, 5)
    T = ambient_targets(Xd.float(), lm).double()
    Y = Xd[:, :2] + 0.5 * torch.randn(45, 2, dtype=torch.float64)
    for mod in ("gauss", "lognormal"):
        dl = DistanceLikelihood(T, lm, mod)
        val, grad, curv = dl.loss_grad_curv(Y)
        assert curv is not None
        num = torch.zeros_like(Y)
        h = 1e-6
        for i in range(45):
            for k in range(2):
                Yp, Ym = Y.clone(), Y.clone()
                Yp[i, k] += h
                Ym[i, k] -= h
                num[i, k] = (float(dl.value(Yp)) - float(dl.value(Ym))) / (2 * h)
        assert float((grad - num).norm() / num.norm()) < 1e-8
        for scale in (1e-8, 1e8):
            vs, gs, cs = dl.loss_grad_curv(Y * scale)
            assert cs is not None
            assert abs(vs - val) < 1e-12
            assert float((gs * scale - grad).norm() / grad.norm()) < 1e-12
            assert float((cs * (scale ** 2) - curv).norm() / curv.norm()) < 1e-12


def test_affine_input_invariance_fit_transform_and_novelty(blobs):
    X, _ = blobs
    X_tr, X_te = X[:450].astype(np.float64), X[450:].astype(np.float64)
    X_tr_scaled = X_tr * 1e4 + np.linspace(-1e5, 1e5, X.shape[1])
    X_te_scaled = X_te * 1e4 + np.linspace(-1e5, 1e5, X.shape[1])

    m1 = LIMUNE(max_iter=200, seed=3).fit(X_tr)
    m2 = LIMUNE(max_iter=200, seed=3).fit(X_tr_scaled)
    assert np.allclose(m1.embedding_.numpy(), m2.embedding_.numpy(), atol=1e-4, rtol=1e-4)
    assert np.allclose(m1.transform(X_te), m2.transform(X_te_scaled), atol=1e-3, rtol=1e-3)
    assert np.allclose(m1.novelty_pvalues(X_te), m2.novelty_pvalues(X_te_scaled), atol=1e-12)


def test_parseval_z_and_zero_rng_grid_and_3d_fft():
    g = torch.Generator().manual_seed(11)
    c3 = torch.randn(6, 3, generator=g) * 10.0
    Y3 = torch.cat([c3[i] + 2.0 * torch.randn(700, 3, generator=g) for i in range(6)] + [180.0 * torch.randn(6, 3, generator=g)])

    # make_grid must not touch global torch RNG state
    torch.manual_seed(12345)
    state_before = torch.get_rng_state()
    grid3 = make_grid(Y3, 1.0)
    assert torch.equal(state_before, torch.get_rng_state())

    # Parseval Z must match potential gather identically (to float32 / float64 FFT precision)
    ins = grid3.inside(Y3)
    gf = GridField(Y3[ins], grid3, 1.0, need_potential=True)
    z_gather, _, _ = gf.at(Y3[ins])
    assert abs(float(gf.z_total_raw) - float(z_gather.sum(dtype=torch.float64))) / float(gf.z_total_raw) < 1e-6
    grid3_64 = make_grid(Y3.double(), 1.0)
    gf64 = GridField(Y3[ins].double(), grid3_64, 1.0, need_potential=True)
    z_gather64, _, _ = gf64.at(Y3[ins].double())
    assert abs(float(gf64.z_total_raw) - float(z_gather64.sum(dtype=torch.float64))) / float(gf64.z_total_raw) < 1e-12

    # 3-D FFT fields vs exact fields (with outliers)
    n = Y3.shape[0]
    for nu in (0.5, 1.0, 2.0):
        z_ex, F_ex = exact_fields(Y3, Y3, nu, self_index=torch.arange(n))
        Z_fft, F_fft, info = fft_fields(Y3, nu)
        assert info["n_out"] > 0
        assert abs(float(Z_fft) - float(z_ex.sum())) / float(z_ex.sum()) < 1e-2
        assert float((F_fft - F_ex).norm() / F_ex.norm()) < 6e-2

    # 3-D FrozenReference vs exact
    q3 = torch.randn(40, 3, generator=g) * 20.0
    fr3 = FrozenReference(Y3, 1.0, exact_threshold=100)
    zf, Ff = fr3.at(q3)
    ze, Fe = exact_fields(q3, Y3, 1.0)
    assert float((zf - ze).abs().max() / ze.abs().max()) < 1e-2
    assert float((Ff - Fe).norm() / Fe.norm()) < 5e-2


def test_diffusion_nystrom_roll_and_disconnected_clusters():
    X, _ = make_swiss_roll(1600, noise=0.05, random_state=0)
    X = X.astype(np.float32)
    tr, te = np.arange(1400), np.arange(1400, 1600)
    m = LIMUNE(target="diffusion", max_iter=350, seed=0).fit(X[tr])
    Ytr = m.embedding_.numpy()
    Yte = m.transform(X[te])
    a = NearestNeighbors(n_neighbors=10).fit(X[tr]).kneighbors(X[te], return_distance=False)
    b = NearestNeighbors(n_neighbors=10).fit(Ytr).kneighbors(Yte, return_distance=False)
    recall10 = float(np.mean([len(set(u) & set(v)) / 10.0 for u, v in zip(a, b)]))
    assert recall10 > 0.75, f"Nystrom diffusion held-out recall too low: {recall10}"

    # Disconnected clusters do not blow up under diffusion target
    rng = np.random.default_rng(0)
    c20 = np.concatenate([rng.normal(0, 8, (1, 20)) + 0.3 * rng.normal(size=(120, 20)) for _ in range(5)]).astype(np.float32)
    Xc = InputScaler("euclidean").fit_transform(c20, torch.device("cpu"))
    Td, _, _ = diffusion_targets(Xc, torch.arange(0, 600, 20), k=15, seed=0, return_state=True)
    assert torch.isfinite(Td).all() and float(Td.max() / Td[Td > 0].min()) < 1e5


def test_geodesic_lmds_triangulation_and_multicomponent_bridges():
    rng = np.random.default_rng(2)
    X_roll, _ = make_swiss_roll(1000, noise=0.05, random_state=0)
    b1 = np.array([35.0, 10.0, 0.0]) + rng.normal(size=(150, 3))
    b2 = np.array([35.0, 10.0, 20.0]) + rng.normal(size=(150, 3))
    X = np.vstack([X_roll, b1, b2]).astype(np.float32)
    Xt = torch.tensor(X)
    # Put landmarks in b1 and b2: direct inter-blob bridge is ~20, whereas star-MST through roll would be >60
    lm = torch.tensor([0, 500, 1050, 1200])
    Tg = geodesic_targets(Xt, lm, k=15, seed=0)
    d_b1_b2 = float(Tg[1050, 3])
    assert d_b1_b2 < 30.0, f"blob-to-blob geodesic detoured through sheet: {d_b1_b2}"

    Xc, st = intrinsic_coordinates(Tg, lm, n_components=3, return_state=True)
    assert float((Xc[:15] - st.transform(Tg[:15])).abs().max()) < 1e-5


def test_stratified_mondrian_rare_class_validity_and_by():
    rng = np.random.default_rng(4)
    # Rare class has only 20 points out of 2,020 (~1%): unstratified 5% split often assigns 0 cal points
    X_maj = rng.normal(size=(2000, 4))
    X_rare = 0.25 * rng.normal(size=(20, 4)) + 8.0
    X = torch.tensor(np.vstack([X_maj, X_rare]), dtype=torch.float32)
    lab = np.r_[np.zeros(2000, dtype=int), np.ones(20, dtype=int)]
    for seed in range(5):
        cn = ConformalNovelty(k=5, cal_size=100, seed=seed).fit(X, lab)
        assert 1 in cn.ref_by_class and len(cn.cal_by_class[1]) >= 1
        q_rare = torch.tensor(0.25 * rng.normal(size=(500, 4)) + 8.0, dtype=torch.float32)
        p_rare = cn.pvalues(q_rare)
        assert np.mean(p_rare <= 0.1) <= 0.25  # never 100% false-positive from dropped rare class

    p = np.array([0.0005, 0.002, 0.04, 0.2, 0.8])
    assert benjamini_yekutieli(p, 0.05).sum() <= benjamini_hochberg(p, 0.05).sum()
    assert len(benjamini_yekutieli(np.array([]), 0.1)) == 0


def test_validation_and_sklearn_params(blobs):
    X, _ = blobs
    with pytest.raises(ValueError):
        LIMUNE(nu=-1.0)
    with pytest.raises(ValueError):
        LIMUNE(lam=-0.1)
    with pytest.raises(RuntimeError):
        LIMUNE().transform(X[:10])
    X_bad = X.copy()
    X_bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        LIMUNE().fit(X_bad)

    m = LIMUNE(max_iter=150, metric="cosine", seed=0)
    params = m.get_params()
    assert params["metric"] == "cosine"
    m.set_params(lam=0.5)
    assert m.lam == 0.5
    m.fit(X * 1e15)  # float64 cosine preprocessing prevents float32 norm overflow
    with pytest.raises(ValueError):
        m.transform(X[:5, :-1])
