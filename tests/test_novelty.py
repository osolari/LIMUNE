import numpy as np
import torch

from limune.novelty import ConformalNovelty, benjamini_hochberg


def test_conformal_pvalues_are_valid_and_powerful():
    rng = np.random.default_rng(0)
    X = torch.tensor(rng.normal(size=(4000, 5)), dtype=torch.float32)
    cn = ConformalNovelty(k=10, cal_size=1000, seed=0).fit(X)
    p_in = cn.pvalues(torch.tensor(rng.normal(size=(3000, 5)), dtype=torch.float32))
    p_out = cn.pvalues(torch.tensor(rng.normal(size=(500, 5)) + 4.0, dtype=torch.float32))
    assert np.mean(p_in <= 0.1) <= 0.12
    assert np.mean(p_out <= 0.1) > 0.9


def test_mondrian_mode_is_valid_per_class():
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(size=(3000, 4)), 0.2 * rng.normal(size=(300, 4)) + 6])
    lab = np.r_[np.zeros(3000, int), np.ones(300, int)]
    cn = ConformalNovelty(k=5, cal_size=800, seed=1).fit(torch.tensor(X, dtype=torch.float32), lab)
    p_rare = cn.pvalues(torch.tensor(0.2 * rng.normal(size=(2000, 4)) + 6, dtype=torch.float32))
    assert np.mean(p_rare <= 0.1) <= 0.13


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert benjamini_hochberg(p, 0.05).sum() == 2
