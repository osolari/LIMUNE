"""Split-conformal novelty p-values (Bates, Candes, Lei, Romano and Sesia 2023, Ann. Statist.).

Score s(x) = distance from x to its k-th nearest neighbour in a reference index R (ambient space).
A calibration set C, disjoint from R, gives exchangeable scores, so for a new x from the reference
distribution p(x) = (1 + #{c in C: s_c >= s(x)}) / (|C| + 1) is super-uniform. Benjamini-Hochberg
on a batch of pooled p-values controls the FDR (the p-values are PRDS; Bates et al. 2023).

Mondrian mode (labels given): stratified calibration split within each class c, with the class-c
score computed against class-c reference points only. p(x) = max_c p_c(x) is a valid finite-sample
p-value for the null "x is drawn from one of the reference classes" (it dominates p_c for the true
class c). Stratifying the split guarantees every class with at least two observations retains both
reference and calibration points, preserving rare-class validity. For arbitrary dependence across
the class-wise maximum, ``benjamini_yekutieli`` provides guaranteed FDR control.
"""
from __future__ import annotations

import numpy as np
import torch

from .knn import knn


class ConformalNovelty:
    def __init__(self, k: int = 10, cal_size: int | str = "auto", seed: int = 0):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k, self.cal_size, self.seed = k, cal_size, seed

    @torch.no_grad()
    def fit(self, X: torch.Tensor, labels: np.ndarray | None = None) -> "ConformalNovelty":
        n = X.shape[0]
        if n < 2:
            raise ValueError("ConformalNovelty requires at least 2 reference observations")
        m_total = self.cal_size if isinstance(self.cal_size, int) else int(np.clip(0.05 * n, 200, 5000))
        m_total = max(1, min(m_total, n // 2))
        rng = np.random.default_rng(self.seed)

        self.labels = None
        self.singleton_classes_: set = set()
        if labels is None:
            perm = rng.permutation(n)
            cal, ref = np.sort(perm[:m_total]), np.sort(perm[m_total:])
            self.X_ref = X[torch.as_tensor(ref, device=X.device)]
            Xc = X[torch.as_tensor(cal, device=X.device)]
            self.cal_scores = np.sort(self._score(Xc, self.X_ref, self.k))
        else:
            labels = np.asarray(labels)
            if len(labels) != n:
                raise ValueError(f"labels length {len(labels)} does not match X length {n}")
            self.labels = labels
            self.classes = np.unique(labels)
            self.ref_by_class: dict = {}
            self.cal_by_class: dict = {}
            self.k_by_class: dict = {}
            frac = m_total / float(n)
            cal_parts, ref_parts = [], []
            for c in self.classes:
                idx_c = np.flatnonzero(labels == c)
                n_c = len(idx_c)
                if n_c < 2:
                    # Singleton class cannot be split into disjoint ref and cal; keep conservative p_c = 1
                    self.singleton_classes_.add(c)
                    ref_parts.append(idx_c)
                    continue
                perm_c = rng.permutation(idx_c)
                m_c = int(np.clip(round(frac * n_c), 1, max(1, n_c // 2)))
                cc = np.sort(perm_c[:m_c])
                rc = np.sort(perm_c[m_c:])
                cal_parts.append(cc)
                ref_parts.append(rc)
                Xr = X[torch.as_tensor(rc, device=X.device)]
                Xc = X[torch.as_tensor(cc, device=X.device)]
                k_c = min(self.k, len(rc))
                self.ref_by_class[c] = Xr
                self.k_by_class[c] = k_c
                self.cal_by_class[c] = np.sort(self._score(Xc, Xr, k_c))
            cal = np.sort(np.concatenate(cal_parts)) if cal_parts else np.empty(0, dtype=np.int64)
            ref = np.sort(np.concatenate(ref_parts)) if ref_parts else np.empty(0, dtype=np.int64)
            self.X_ref = X[torch.as_tensor(ref, device=X.device)]

        self.cal_index, self.ref_index = cal, ref
        return self

    @staticmethod
    def _score(Xq: torch.Tensor, Xr: torch.Tensor, k: int) -> np.ndarray:
        d2, _ = knn(Xr, min(k, Xr.shape[0]), query=Xq)
        return d2[:, -1].clamp_min(0.0).sqrt().cpu().numpy()

    @staticmethod
    def _pvalue(cal_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
        ge = len(cal_sorted) - np.searchsorted(cal_sorted, s, side="left")
        return (1.0 + ge) / (len(cal_sorted) + 1.0)

    @torch.no_grad()
    def pvalues(self, Xq: torch.Tensor) -> np.ndarray:
        if self.labels is None:
            return self._pvalue(self.cal_scores, self._score(Xq, self.X_ref, self.k))
        if self.singleton_classes_ and not self.ref_by_class:
            return np.ones(Xq.shape[0], dtype=np.float64)
        p = np.zeros(Xq.shape[0], dtype=np.float64)
        for c, Xr in self.ref_by_class.items():
            sc = self._score(Xq, Xr, self.k_by_class[c])
            p = np.maximum(p, self._pvalue(self.cal_by_class[c], sc))
        if self.singleton_classes_:
            return np.ones(Xq.shape[0], dtype=np.float64)
        return p


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Boolean rejections of the Benjamini-Hochberg step-up procedure at level alpha."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresh = alpha * np.arange(1, n + 1) / n
    below = p[order] <= thresh
    rej = np.zeros(n, dtype=bool)
    if below.any():
        kmax = int(np.max(np.nonzero(below)[0]))
        rej[order[:kmax + 1]] = True
    return rej


def benjamini_yekutieli(p: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Boolean rejections of the Benjamini-Yekutieli step-up procedure under arbitrary dependence."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    harmonic = float(np.sum(1.0 / np.arange(1, n + 1)))
    return benjamini_hochberg(p, alpha / harmonic)
