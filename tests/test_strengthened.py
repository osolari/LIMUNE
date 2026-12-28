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
        msa = multiscale_affinities(X, max_scale="n/4", k_dense=32, affinity="sea", seed=0)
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


def test_double_blocked_exact_knn_and_ivf_recall():
    from limune.knn import knn

    rng = np.random.default_rng(17)
    centers = rng.normal(0.0, 5.0, size=(8, 12))
    X = np.vstack([c + rng.normal(size=(150, 12)) for c in centers]).astype(np.float32)
    Xt = torch.tensor(X)
    d_full, i_full = knn(Xt, 15, exclude_self=True, ref_block=10_000, method="exact")
    d_blk, i_blk = knn(Xt, 15, exclude_self=True, ref_block=211, block=97, method="exact")
    assert torch.equal(i_full, i_blk)
    assert float((d_full - d_blk).abs().max()) < 1e-5

    d_ivf, i_ivf = knn(Xt, 15, exclude_self=True, method="ivf", n_probe=12, seed=0)
    assert not bool((i_ivf == torch.arange(len(Xt))[:, None]).any())
    recall = np.mean([len(np.intersect1d(a, b)) / 15.0 for a, b in zip(i_full.numpy(), i_ivf.numpy())])
    assert recall > 0.96, f"IVF recall too low: {recall}"


def test_chunked_distance_likelihood_matches_unchunked(monkeypatch):
    import limune.globalterm as gt

    rng = np.random.default_rng(23)
    X = torch.tensor(rng.normal(size=(420, 6)), dtype=torch.float32)
    Y = torch.tensor(X[:, :2].numpy() + 0.2 * rng.normal(size=(420, 2)), dtype=torch.float32)
    lm = torch.arange(0, 400, 16)
    T = torch.cdist(X, X[lm])

    for model_kind in ("gauss", "lognormal"):
        dl_vec = gt.DistanceLikelihood(T, lm, model=model_kind)
        v_vec, g_vec, c_vec = dl_vec.loss_grad_curv(Y, need_curvature=True)
        p_vec = dl_vec.fit_params(Y)

        monkeypatch.setattr(gt, "_CHUNK_THRESHOLD", 95)
        dl_chk = gt.DistanceLikelihood(T, lm, model=model_kind)
        assert dl_chk._chunked
        v_chk, g_chk, c_chk = dl_chk.loss_grad_curv(Y, need_curvature=True)
        p_chk = dl_chk.fit_params(Y)
        monkeypatch.setattr(gt, "_CHUNK_THRESHOLD", 250_000)

        assert abs(v_vec - v_chk) < 1e-11
        assert float((g_vec - g_chk).abs().max()) < 1e-6
        assert c_vec is not None and c_chk is not None
        assert float((c_vec - c_chk).abs().max()) < 1e-6
        assert abs(p_vec["sigma2"] - p_chk["sigma2"]) < 1e-10


def test_megascale_undirected_affinities_match_directed():
    from limune.affinities import _build_megascale_undirected, dyadic_scales

    rng = np.random.default_rng(31)
    Xt = torch.tensor(rng.normal(size=(300, 8)), dtype=torch.float32)
    msa_dir = multiscale_affinities(Xt, max_scale="n/4", k_dense=32, k_coarse=8, affinity="ea", seed=0)
    scales = dyadic_scales(300, "n/4")
    scale_w = {K: 1.0 / len(scales) for K in scales}
    fine = [K for K in scales if K <= 32]
    coarse = [K for K in scales if K > 32]
    ur, uc, uv, _ = _build_megascale_undirected(
        Xt, Xt, scales, scale_w, fine, coarse, 32, 8, "exact", seed=0, row_prune_tol=0.0
    )
    assert bool((ur < uc).all())
    assert abs(2.0 * float(uv.double().sum().item()) - 1.0) < 1e-6
    msa_und = multiscale_affinities(Xt, max_scale="n/4", k_dense=32, k_coarse=8, affinity="ea", seed=0, megascale_threshold=100, knn_method="exact")
    assert msa_und.undirected
    assert abs(2.0 * float(msa_und.vals.double().sum().item()) - 1.0) < 1e-6

    # Compare one attraction + KL evaluation between directed and unpruned undirected representation
    Y = Xt[:, :2].clone()
    diff_d = Y[msa_dir.rows] - Y[msa_dir.cols]
    d2_d = (diff_d * diff_d).sum(1)
    u_d = 1.0 / (1.0 + d2_d)
    A_d = torch.zeros_like(Y).index_add_(0, msa_dir.rows, (msa_dir.vals * u_d)[:, None] * diff_d)

    ri, cj = ur.long(), uc.long()
    diff_u = Y[ri] - Y[cj]
    d2_u = (diff_u * diff_u).sum(1)
    pu = uv * (1.0 / (1.0 + d2_u))
    f_e = pu[:, None] * diff_u
    A_u = torch.zeros_like(Y).index_add_(0, ri, f_e).index_add_(0, cj, -f_e)
    assert float((A_d - A_u).abs().max()) < 1e-6


def test_copula_gradient_and_monotone_invariance():
    from limune.globalterm import DistanceLikelihood

    rng = np.random.default_rng(7)
    X = torch.tensor(rng.normal(size=(80, 6)), dtype=torch.float32)
    lm = torch.arange(0, 80, 8, dtype=torch.long)
    T = ambient_targets(X, lm)
    Y = torch.tensor(rng.normal(size=(80, 2)), dtype=torch.float32)
    # Orient Y so r > 0
    Y = X[:, :2] + 0.3 * Y

    dl = DistanceLikelihood(T, lm, model="copula")
    val, grad, curv = dl.loss_grad_curv(Y, need_curvature=True)
    assert curv is not None and bool((curv >= 0).all())

    # Finite-difference gradient check on a subset of coordinates
    eps = 1e-4
    for i in (0, 5, 16, 41):
        for j in (0, 1):
            Yp = Y.clone()
            Yp[i, j] += eps
            Ym = Y.clone()
            Ym[i, j] -= eps
            fd = (float(dl.value(Yp)) - float(dl.value(Ym))) / (2 * eps)
            assert abs(fd - float(grad[i, j])) < 2e-4

    # Strict monotone invariance on target distances & similarity invariance on Y
    T_mono = T ** 3 + 2.0 * T + 5.0
    dl_mono = DistanceLikelihood(T_mono, lm, model="copula")
    assert abs(float(dl.value(Y)) - float(dl_mono.value(Y))) < 1e-10
    theta = 0.73
    R = torch.tensor([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=torch.float32)
    Y_sim = 3.7 * (Y @ R) + torch.tensor([11.0, -4.0])
    assert abs(float(dl.value(Y)) - float(dl.value(Y_sim))) < 1e-6


def test_regular_pair_graph_gradient_and_chunking(monkeypatch):
    import limune.globalterm as gt
    from limune.targets import pair_targets, regular_pair_graph

    rng = np.random.default_rng(19)
    X = torch.tensor(rng.normal(size=(160, 6)), dtype=torch.float32)
    Y = X[:, :2] + 0.25 * torch.tensor(rng.normal(size=(160, 2)), dtype=torch.float32)
    peers = regular_pair_graph(160, 24, seed=3, device=torch.device("cpu"))
    assert not bool((peers == torch.arange(160, dtype=torch.int32)[:, None]).any())
    T = pair_targets(X, peers)

    for model_kind in ("copula", "gauss", "lognormal"):
        dl_vec = gt.DistanceLikelihood(T, model=model_kind, peers=peers)
        v_vec, g_vec, c_vec = dl_vec.loss_grad_curv(Y, need_curvature=True)
        p_vec = dl_vec.fit_params(Y)
        assert c_vec is not None and bool((c_vec >= 0).all())

        # Finite-difference gradient check
        eps = 1e-4
        for i in (0, 17, 73):
            for j in (0, 1):
                Yp, Ym = Y.clone(), Y.clone()
                Yp[i, j] += eps
                Ym[i, j] -= eps
                fd = (float(dl_vec.value(Yp)) - float(dl_vec.value(Ym))) / (2 * eps)
                assert abs(fd - float(g_vec[i, j])) < 2e-4

        # Chunked == unchunked exact equivalence
        monkeypatch.setattr(gt, "_CHUNK_THRESHOLD", 53)
        dl_chk = gt.DistanceLikelihood(T, model=model_kind, peers=peers)
        assert dl_chk._chunked
        v_chk, g_chk, c_chk = dl_chk.loss_grad_curv(Y, need_curvature=True)
        p_chk = dl_chk.fit_params(Y)
        monkeypatch.setattr(gt, "_CHUNK_THRESHOLD", 250_000)

        tol_v = 2e-3 if model_kind == "copula" else 1e-10
        tol_g = 3e-3 if model_kind == "copula" else 1e-6
        assert abs(v_vec - v_chk) < tol_v
        assert float((g_vec - g_chk).abs().max()) < tol_g
        assert c_chk is not None
        assert float((c_vec - c_chk).abs().max()) < tol_g
        assert abs(p_vec["beta"] - p_chk["beta"]) < tol_v


def test_heldout_suite_disjoint_from_dev71_and_pilot():
    import os
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "bench"))
    import extra_data

    dev71 = set(open(os.path.join(root, "bench", "anchormap", "datasets71.txt")).read().split())
    heldout = open(os.path.join(root, "bench", "datasets_heldout.txt")).read().split()
    assert len(heldout) >= 30
    assert len(heldout) == len(set(heldout)), "duplicate dataset names in datasets_heldout.txt"
    assert all("_" not in name for name in heldout), "held-out names must not contain underscores"
    assert dev71.isdisjoint(heldout), f"overlap between dev71 and heldout: {dev71 & set(heldout)}"
    assert set(extra_data.PILOT).isdisjoint(heldout), f"overlap between PILOT and heldout: {set(extra_data.PILOT) & set(heldout)}"


def test_pair_targets_multichunk_exactness():
    """Verify pair_targets matches exact pairwise Euclidean distances across multiple blocks
    even when peers reside on CPU and X resides on GPU (catches async D2H DMA races)."""
    from limune.targets import pair_targets, regular_pair_graph

    rng = np.random.default_rng(42)
    n, d, k = 1500, 16, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(rng.normal(size=(n, d)), dtype=torch.float32, device=dev)
    peers_cpu = regular_pair_graph(n, k, seed=7, device=torch.device("cpu"))
    out = pair_targets(X, peers_cpu, block=256)
    assert out.device.type == "cpu"
    X_cpu = X.cpu()
    for idx in (0, 255, 256, 700, 1499):
        ref = (X_cpu[idx][None, :] - X_cpu[peers_cpu[idx].long()]).norm(dim=-1)
        assert float((out[idx] - ref).abs().max()) < 1e-5


def test_developability_select_target_sheets_vs_controls():
    """Verify Gauss developability auto-selection detects coiled sheets and rejects non-sheet controls."""
    from sklearn.datasets import make_s_curve

    from limune import select_target

    m = LIMUNE(seed=0)
    # Coiled developable sheets -> must select geodesic
    X_roll, _ = make_swiss_roll(2000, noise=0.05, random_state=0)
    X_hole, _ = make_swiss_roll(2000, noise=0.05, random_state=1, hole=True)
    X_sc, _ = make_s_curve(2000, noise=0.05, random_state=2)
    for X_sh in (X_roll, X_hole, X_sc):
        res = select_target(m, X_sh.astype(np.float32))
        assert res["choice"] == "geodesic", f"expected geodesic, got {res}"

    # Non-sheet controls (sphere, torus, cylinder, flat disk, 20-D Gaussian) -> must keep ambient
    rng = np.random.default_rng(0)
    v = rng.normal(size=(1500, 3))
    X_sphere = v / np.linalg.norm(v, axis=1, keepdims=True)
    a, b = rng.uniform(0, 2 * np.pi, 1800), rng.uniform(0, 2 * np.pi, 1800)
    X_torus = np.c_[(3 + np.cos(b)) * np.cos(a), (3 + np.cos(b)) * np.sin(a), np.sin(b)]
    X_cyl = np.c_[np.cos(a), np.sin(a), rng.uniform(0, 4, 1800)]
    X_disk = np.c_[rng.normal(size=(1500, 2)), np.zeros(1500)]
    X_g20 = rng.normal(size=(1500, 20))
    for X_ctl in (X_sphere, X_torus, X_cyl, X_disk, X_g20):
        res = select_target(m, X_ctl.astype(np.float32))
        assert res["choice"] == "ambient", f"false geodesic trigger on control: {res}"


def test_streaming_atlas_and_batched_transform():
    """Verify density-tempered streaming atlas mode, rare-cluster preservation, batched transform,
    and out-of-sample novelty p-values."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(11)
    # 3 unbalanced clusters: 600 + 500 + 100 (rare cluster = 8.3%)
    c0 = rng.normal(loc=[0.0, 0.0, 0.0, 0.0], scale=0.4, size=(600, 4))
    c1 = rng.normal(loc=[6.0, 0.0, 0.0, 0.0], scale=0.4, size=(500, 4))
    c2 = rng.normal(loc=[0.0, 7.0, 0.0, 0.0], scale=0.4, size=(100, 4))
    X = np.vstack([c0, c1, c2]).astype(np.float32)
    y = np.array([0] * 600 + [1] * 500 + [2] * 100)

    with pytest.raises(ValueError, match="atlas_size"):
        LIMUNE(atlas_size=16)

    m = LIMUNE(atlas_size=300, max_iter=300, seed=0, device="cpu", novelty=True).fit(X, labels=y)
    Y = m.embedding_.cpu().numpy()
    assert Y.shape == (1200, 2)
    assert np.isfinite(Y).all()
    assert m.atlas_indices_ is not None and len(m.atlas_indices_) == 300
    # Zero drift on atlas points
    assert np.allclose(Y[m.atlas_indices_], m._Y_ref.cpu().numpy(), atol=1e-6)
    # Density-tempered atlas over-represents the rare cluster (> 8.3% uniform expectation)
    rare_frac = float((y[m.atlas_indices_] == 2).mean())
    assert rare_frac > 0.09, f"rare cluster not tempered in atlas: {rare_frac:.3f}"
    # Global distance Spearman across all 1200 points (including 900 streamed points)
    sub = rng.choice(1200, 400, replace=False)
    dx = np.linalg.norm(X[sub, None, :] - X[None, sub, :], axis=-1)
    dy = np.linalg.norm(Y[sub, None, :] - Y[None, sub, :], axis=-1)
    iu = np.triu_indices(400, 1)
    sp = float(spearmanr(dx[iu], dy[iu]).statistic)
    assert sp > 0.80, f"low global Spearman in streaming atlas mode: {sp:.3f}"

    # Batched transform matches unbatched transform (exact at fixed n_iter, within tol with early stop)
    X_new = np.vstack([
        rng.normal(loc=[0.0, 0.0, 0.0, 0.0], scale=0.4, size=(40, 4)),
        rng.normal(loc=[6.0, 0.0, 0.0, 0.0], scale=0.4, size=(40, 4)),
    ]).astype(np.float32)
    Y_one = m.transform(X_new, n_iter=60, tol=0.0, batch_size=1000)
    Y_bat = m.transform(X_new, n_iter=60, tol=0.0, batch_size=19)
    assert np.allclose(Y_one, Y_bat, atol=1e-4, rtol=1e-4)
    assert np.allclose(m.transform(X_new, batch_size=1000), m.transform(X_new, batch_size=19), atol=2e-2)

    # Conformal novelty p-values work cleanly on atlas-fitted model
    X_ood = rng.normal(loc=[30.0, 30.0, 30.0, 30.0], scale=0.2, size=(20, 4)).astype(np.float32)
    pv_in = m.novelty_pvalues(X_new[:20])
    pv_out = m.novelty_pvalues(X_ood)
    assert float(pv_in.mean()) > 0.25 and float(pv_out.max()) <= 0.06


def test_c1_early_exaggeration_homotopy():
    """Verify parameter-free C^1 raised-cosine rho_t schedule boundary smoothness and stability."""
    # Exact endpoints and C^1 tangential landing at t = 1 and t = n_early + 1
    assert LIMUNE._early_schedule(1, 250, 4.0) == (4.0, 0.5)
    assert LIMUNE._early_schedule(251, 250, 4.0) == (1.0, 0.8)
    assert LIMUNE._early_schedule(400, 250, 4.0) == (1.0, 0.8)
    rho_2, _ = LIMUNE._early_schedule(2, 250, 4.0)
    rho_250, mom_250 = LIMUNE._early_schedule(250, 250, 4.0)
    assert 4.0 - rho_2 < 2e-4
    assert rho_250 - 1.0 < 2e-4 and abs(mom_250 - 0.8) < 2e-5

    # Strictly decreasing rho and strictly increasing momentum across 1..251
    rhos = [LIMUNE._early_schedule(t, 250, 4.0)[0] for t in range(1, 252)]
    moms = [LIMUNE._early_schedule(t, 250, 4.0)[1] for t in range(1, 252)]
    assert all(rhos[i] > rhos[i + 1] for i in range(250))
    assert all(moms[i] < moms[i + 1] for i in range(250))

    # Identity when exaggeration == 1.0 or n_early == 0
    for t in (1, 10, 250, 251):
        assert LIMUNE._early_schedule(t, 250, 1.0) == (1.0, 0.8)
        assert LIMUNE._early_schedule(t, 0, 4.0) == (1.0, 0.8)

    # End-to-end fit converges smoothly without transition capping spikes after n_early
    rng = np.random.default_rng(3)
    X = np.vstack([
        rng.normal(loc=[0.0, 0.0, 0.0], scale=0.4, size=(120, 3)),
        rng.normal(loc=[6.0, 0.0, 0.0], scale=0.4, size=(120, 3)),
        rng.normal(loc=[3.0, 5.5, 0.0], scale=0.4, size=(120, 3)),
    ]).astype(np.float32)
    m = LIMUNE(n_early=80, max_iter=220, min_iter=140, seed=0, device="cpu", novelty=False).fit(X)
    assert np.isfinite(m.embedding_.cpu().numpy()).all()
    # Zero step-cap triggers around the t = n_early transition (t = 75..95)
    assert int(m.capped_history_[74:95].sum()) == 0





