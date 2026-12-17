import numpy as np
import torch
from sklearn.datasets import make_swiss_roll
from sklearn.neighbors import NearestNeighbors

from limune import LIMUNE, rnx_auc_cross, select_target


def _purity(Y, y, k=10):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())


def test_fit_separates_blobs_and_reports_state(blobs):
    X, y = blobs
    m = LIMUNE(max_iter=400, seed=0)
    Y = m.fit_transform(X)
    assert Y.shape == (600, 2) and np.isfinite(Y).all()
    assert _purity(Y, y) > 0.95
    assert m.global_params_["r"] > 0.5
    assert len(m.loss_history_) == m.n_iter_


def test_lambda_zero_and_lognormal_run(blobs):
    X, y = blobs
    for kw in (dict(lam=0.0), dict(global_model="lognormal"), dict(nu=0.7)):
        Y = LIMUNE(max_iter=300, seed=1, **kw).fit_transform(X)
        assert _purity(Y, y) > 0.9


def test_transform_places_held_out_points(blobs):
    X, y = blobs
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    tr, te = perm[:500], perm[500:]
    m = LIMUNE(max_iter=400, seed=0).fit(X[tr])
    Yte = m.transform(X[te])
    Ytr = m.embedding_.numpy()
    idx = NearestNeighbors(n_neighbors=10).fit(Ytr).kneighbors(Yte, return_distance=False)
    assert float((y[tr][idx] == y[te][:, None]).mean()) > 0.95


def test_geodesic_and_diffusion_targets_on_swiss_roll():
    X, t = make_swiss_roll(1200, noise=0.05, random_state=0)
    X = X.astype(np.float32)
    for target in ("geodesic", "diffusion"):
        m = LIMUNE(target=target, max_iter=300, seed=0).fit(X)
        assert np.isfinite(m.embedding_.numpy()).all()
        assert m.global_params_["r"] > 0.5


def test_select_target_and_rnx():
    X, _ = make_swiss_roll(900, noise=0.05, random_state=1)
    X = X.astype(np.float32)
    res = select_target(LIMUNE(max_iter=250, seed=0), X, candidates=("ambient", "geodesic"), n_sub=900)
    assert set(res["scores"]) == {"ambient", "geodesic"} and res["choice"] in res["scores"]
    Xt = torch.tensor(X)
    assert rnx_auc_cross(Xt[:50], Xt[50:], Xt[:50, :2], Xt[50:, :2]) <= 1.0


def test_novelty_pvalues_from_model(blobs):
    X, y = blobs
    m = LIMUNE(max_iter=250, seed=0).fit(X, labels=y)
    p_far = m.novelty_pvalues(X[:20] + 50.0)
    assert (p_far < 0.05).all()
