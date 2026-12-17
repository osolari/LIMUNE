"""Split-conformal novelty p-values (Bates, Candes, Lei, Romano and Sesia 2023, Ann. Statist.).

Score s(x) = distance from x to its k-th nearest neighbour in a reference index R (ambient space).
A calibration set C, disjoint from R, gives exchangeable scores, so for a new x from the reference
distribution p(x) = (1 + #{c in C: s_c >= s(x)}) / (|C| + 1) is super-uniform. Benjamini-Hochberg
on a batch of such p-values controls the FDR (the p-values are PRDS; Bates et al. 2023).

Mondrian mode (labels given): calibration within each class k, with the class-k score computed
against class-k reference points only. p(x) = max_k p_k(x) is still a valid p-value for the null
"x is drawn from one of the reference classes" (it dominates p_k for the true class k). This keeps
validity for rare classes whose scores differ from the pooled distribution. (The class-conditional
idea comes from the CPR-UOT note; its prediction-set and tri-state rules are not used.)
"""
from __future__ import annotations

import numpy as np
import torch

from .knn import knn


class ConformalNovelty:
    def __init__(self, k: int = 10, cal_size: int | str = "auto", seed: int = 0):
        self.k, self.cal_size, self.seed = k, cal_size, seed

    @torch.no_grad()
    def fit(self, X: torch.Tensor, labels: np.ndarray | None = None) -> "ConformalNovelty":
        n = X.shape[0]
        m = self.cal_size if isinstance(self.cal_size, int) else int(np.clip(0.05 * n, 200, 5000))
        m = min(m, n // 2)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        cal, ref = np.sort(perm[:m]), np.sort(perm[m:])
        self.X_ref = X[torch.as_tensor(ref, device=X.device)]
        Xc = X[torch.as_tensor(cal, device=X.device)]
        self.labels = None
        if labels is None:
            self.cal_scores = np.sort(self._score(Xc, self.X_ref))
        else:
            labels = np.asarray(labels)
            self.labels = labels
            self.classes = np.unique(labels)
            self.ref_by_class, self.cal_by_class = {}, {}
            for c in self.classes:
                rc = ref[labels[ref] == c]
                cc = cal[labels[cal] == c]
                if len(rc) <= self.k or len(cc) == 0:
                    continue
                Xr = X[torch.as_tensor(rc, device=X.device)]
                self.ref_by_class[c] = Xr
                self.cal_by_class[c] = np.sort(self._score(X[torch.as_tensor(cc, device=X.device)], Xr))
        self.cal_index, self.ref_index = cal, ref
        return self

    def _score(self, Xq: torch.Tensor, Xr: torch.Tensor) -> np.ndarray:
        d2, _ = knn(Xr, min(self.k, Xr.shape[0]), query=Xq)
        return d2[:, -1].clamp_min(0).sqrt().cpu().numpy()

    @staticmethod
    def _pvalue(cal_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
        ge = len(cal_sorted) - np.searchsorted(cal_sorted, s, side="left")
        return (1.0 + ge) / (len(cal_sorted) + 1.0)

    @torch.no_grad()
    def pvalues(self, Xq: torch.Tensor) -> np.ndarray:
        if self.labels is None:
            return self._pvalue(self.cal_scores, self._score(Xq, self.X_ref))
        p = np.zeros(Xq.shape[0])
        for c, Xr in self.ref_by_class.items():
            p = np.maximum(p, self._pvalue(self.cal_by_class[c], self._score(Xq, Xr)))
        return p


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Boolean rejections of the BH step-up procedure at level alpha."""
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    thresh = alpha * np.arange(1, n + 1) / n
    below = p[order] <= thresh
    rej = np.zeros(n, dtype=bool)
    if below.any():
        kmax = np.max(np.nonzero(below)[0])
        rej[order[:kmax + 1]] = True
    return rej
