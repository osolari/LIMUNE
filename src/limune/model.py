"""LIMUNE: Likelihood-Integrated MUlti-scale Neighbour Embedding.

Objective (one function of the map Y):

    L(Y) = KL(P || Q(Y)) + lambda * l_glob(Y)

P   : log-uniform mixture over dyadic neighbourhood sizes (``affinities.py``).
Q   : normalised Student-t kernel with nu degrees of freedom.
l_glob : profile negative log-likelihood per pair of a measurement model for point-to-landmark
         distances (``globalterm.py``).

Gradient (nu = 1 gives t-SNE's 4 sum (p - q) (1 + d^2)^-1 (y_i - y_j)):

    dKL/dy_i = c sum_j (p_ij - q_ij) u_ij (y_i - y_j),  c = 2 (nu + 1) / nu,  u = (1 + d^2 / nu)^-1.

Optimiser: gradient descent with momentum and per-coordinate gains (openTSNE's schedule), learning
rate N / exaggeration. Stopping: relative change of L over 50 iterations below ``tol``.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from ._utils import as_float_tensor, get_device, preprocess
from .affinities import conditional_affinities, multiscale_affinities
from .globalterm import DistanceLikelihood, point_loss_grad
from .knn import knn
from .novelty import ConformalNovelty
from .repulsion import FrozenReference, repulsion
from .targets import ambient_targets, diffusion_targets, geodesic_targets, intrinsic_coordinates, landmark_mds


class LIMUNE:
    """Multi-scale neighbour embedding with a distance-likelihood global term.

    Parameters
    ----------
    nu : Student-t degrees of freedom (tail heaviness; 1 = t-SNE / Cauchy).
    lam : weight of the global distance likelihood (generalised-Bayes learning rate). 0 disables it.
    global_model : 'gauss' (affine Gaussian, profile = log(1 - r^2)) or 'lognormal' (Ramsay 1977).
    target : 'ambient', 'geodesic', 'diffusion', or 'auto' (held-out cross-validation, see
        ``select_target``).
    affinity : 'ea' (t-SNE's entropic affinities, symmetrised by averaging; default) or 'sea'
        (symmetric entropic affinities at fine scales; experimental: the dual solver does not yet
        converge at perplexity 2 to 4, see docs/dev/PLANS_01.md).
    init_scale : standard deviation of the first initial coordinate. 1 = the Student-t kernel's
        width. The distance likelihood is scale-invariant, so its gradient grows as 1/scale; from
        openTSNE's 1e-4 the first steps at learning rate N blow the map up.
    max_scale : largest neighbourhood size K_H: 'n/4', 'sqrt' or an int; a list gives explicit scales.
    lam, nu and the target are the method's knobs; the rest are numerical settings.
    """

    def __init__(
        self,
        n_components: int = 2,
        nu: float = 1.0,
        lam: float = 1.0,
        global_model: str = "gauss",
        target: str = "ambient",
        n_landmarks: int = 64,
        affinity: str = "ea",
        max_scale: str | int | list = "n/4",
        k_dense: int = 32,
        k_coarse: int = 8,
        graph_k: int = 15,
        metric: str = "euclidean",
        init: str = "lmds",
        init_scale: float = 1.0,
        exaggeration: float = 1.0,
        n_early: int = 250,
        learning_rate: float | str = "auto",
        max_iter: int = 1500,
        min_iter: int = 250,
        tol: float = 1e-4,
        step_cap: float = 0.1,
        exact_threshold: int = 4096,
        novelty: bool = True,
        device: str = "auto",
        seed: int = 0,
        verbose: bool = False,
    ):
        self.n_components = n_components
        self.nu = float(nu)
        self.lam = float(lam)
        self.global_model = global_model
        self.target = target
        self.n_landmarks = n_landmarks
        self.affinity = affinity
        self.max_scale = max_scale
        self.k_dense = k_dense
        self.k_coarse = k_coarse
        self.graph_k = graph_k
        self.metric = metric
        self.init = init
        self.init_scale = init_scale
        self.exaggeration = float(exaggeration)
        self.n_early = n_early
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.tol = tol
        self.step_cap = step_cap
        self.exact_threshold = exact_threshold
        self.novelty = novelty
        self.device = device
        self.seed = seed
        self.verbose = verbose

    # ------------------------------------------------------------------------------------------
    def _log(self, *a):
        if self.verbose:
            print("[limune]", *a, flush=True)

    def _targets(self, X: torch.Tensor, landmarks: torch.Tensor, target: str) -> torch.Tensor:
        if target == "ambient":
            return ambient_targets(X, landmarks)
        if target == "geodesic":
            return geodesic_targets(X, landmarks, k=self.graph_k, seed=self.seed)
        if target == "diffusion":
            T, self._phi = diffusion_targets(X, landmarks, k=self.graph_k, seed=self.seed)
            return T
        raise ValueError(f"unknown target {target!r}")

    # ------------------------------------------------------------------------------------------
    def fit(self, X, y=None, labels=None) -> "LIMUNE":
        t0 = time.perf_counter()
        dev = get_device(self.device)
        torch.manual_seed(self.seed)
        Xt = preprocess(as_float_tensor(X, dev), self.metric)
        n = Xt.shape[0]
        if n < 8:
            raise ValueError("LIMUNE needs at least 8 points")
        target = self.target
        if target == "auto":
            target = select_target(self, X)["choice"]
        self.target_ = target
        timings = {}

        t = time.perf_counter()
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        L = min(self.n_landmarks, n)
        landmarks = torch.randperm(n, generator=gen)[:L].sort().values.to(dev)
        T = self._targets(Xt, landmarks, target)
        glob = DistanceLikelihood(T, landmarks, self.global_model) if self.lam > 0 else None
        # coarse-scale neighbourhoods in the target's geometry (see affinities.multiscale_affinities)
        if target == "diffusion":
            self._Xcoarse = self._phi
        elif target == "geodesic":
            self._Xcoarse = intrinsic_coordinates(T, landmarks)
        else:
            self._Xcoarse = None
        timings["targets"] = time.perf_counter() - t

        t = time.perf_counter()
        self.msa_ = multiscale_affinities(Xt, self.max_scale, self.k_dense, self.k_coarse, self.affinity, self.seed,
                                          X_coarse=self._Xcoarse)
        timings["affinities"] = time.perf_counter() - t
        rows, cols, P = self.msa_.rows, self.msa_.cols, self.msa_.vals
        plogp = self.msa_.plogp

        if self.init == "lmds":
            Y = landmark_mds(T, landmarks, self.n_components)
        elif self.init == "pca":
            Xc = Xt - Xt.mean(0)
            _, _, V = torch.linalg.svd(Xc[torch.randperm(n, generator=gen)[:20000].to(dev)], full_matrices=False)
            Y = Xc @ V[: self.n_components].T
        elif self.init == "random":
            Y = torch.randn(n, self.n_components, generator=gen).to(dev)
        else:
            raise ValueError(f"unknown init {self.init!r}")
        Y = (Y - Y.mean(0)) / Y[:, 0].std().clamp_min(1e-12) * self.init_scale
        Y = Y.contiguous()

        nu, c = self.nu, 2.0 * (self.nu + 1.0) / self.nu
        upd = torch.zeros_like(Y)
        gains = torch.ones_like(Y)
        hist, glob_hist, capped_hist = [], [], []
        converged, it = False, 0
        t = time.perf_counter()
        for it in range(1, self.max_iter + 1):
            early = it <= self.n_early
            rho = self.exaggeration if early else 1.0
            mom = 0.5 if early else 0.8
            lr = max(n / rho, 50.0) if self.learning_rate == "auto" else float(self.learning_rate)

            diff = Y[rows] - Y[cols]
            d2 = (diff * diff).sum(1)
            u = 1.0 / (1.0 + d2 / nu)
            A = torch.zeros_like(Y).index_add_(0, rows, (P * u)[:, None] * diff)
            Z, F, info = repulsion(Y, nu, self.exact_threshold)
            grad = c * (rho * A - F / Z.to(Y.dtype))
            k_att = c * rho * torch.zeros(n, device=dev, dtype=Y.dtype).index_add_(0, rows, P * u)   # KL curvature
            logw = -0.5 * (nu + 1.0) * torch.log1p(d2.double() / nu)
            kl = plogp - float((P.double() * logw).sum()) + float(torch.log(Z))
            loss = kl
            if glob is not None:
                gval, ggrad = glob.loss_grad(Y)
                grad = grad + self.lam * ggrad
                loss = kl + self.lam * gval
                glob_hist.append(gval)
                # Jacobi preconditioning: the learning rate N is calibrated to the KL curvature k_i; where the
                # distance likelihood's curvature lam * h_i dominates (r near 1), scale the step by
                # k_i / (k_i + lam h_i) so that each point takes a Newton-sized step for the combined objective.
                h = self.lam * glob.curvature(Y)
                grad = grad * (k_att / (k_att + h).clamp_min(1e-30))[:, None]
            hist.append(loss)

            same = torch.sign(grad) == torch.sign(upd)
            gains = torch.where(same, gains * 0.8, gains + 0.2).clamp_(min=0.01)
            upd = mom * upd - lr * gains * grad
            # trust region: no point moves more than ``step_cap`` x the map's RMS radius per iteration
            # (floor: 0.1 kernel widths). A numerical safeguard only; the objective is unchanged. Needed
            # because the profile likelihood's curvature grows as 1 / (1 - r^2) when the target is nearly
            # representable in 2-D (e.g. a flat sheet), where gradient steps at lr = N would diverge.
            cap = max(self.step_cap * float(Y.pow(2).sum(1).mean().sqrt()), 0.1)
            norm = upd.norm(dim=1, keepdim=True)
            capped = norm > cap
            n_capped = int(capped.sum())
            upd = torch.where(capped, upd * (cap / norm.clamp_min(1e-30)), upd)
            Y = Y + upd
            Y = Y - Y.mean(0)
            capped_hist.append(n_capped)

            if self.verbose and (it % 50 == 0 or it <= 5 or it in (10, 20, 30)):
                self._log(f"it {it} loss {loss:.5f} KL {kl:.5f}" + (f" glob {glob_hist[-1]:.4f}" if glob_hist else "")
                          + f" grid {info['G']} out {info['n_out']} capped {n_capped}")
            if it > max(self.min_iter, self.n_early + 50) and it % 10 == 0:
                prev = hist[-51]
                if abs(loss - prev) <= self.tol * max(abs(loss), 1e-12):
                    converged = True
                    break
        timings["optimise"] = time.perf_counter() - t

        self.embedding_ = Y.detach()
        self.n_iter_, self.converged_ = it, converged
        self.loss_history_ = np.asarray(hist)
        self.capped_history_ = np.asarray(capped_hist)
        self.kl_ = kl
        self.landmarks_ = landmarks
        self.targets_ = T
        self.global_params_ = glob.fit_params(Y) if glob is not None else None
        self._X = Xt
        self._frozen = None
        if self.novelty:
            t = time.perf_counter()
            self.novelty_ = ConformalNovelty(seed=self.seed).fit(Xt, labels)
            timings["novelty"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        self.timings_ = timings
        self._log(f"done: {it} iterations, converged={converged}, KL={kl:.4f}, timings={timings}")
        return self

    def fit_transform(self, X, y=None, labels=None) -> np.ndarray:
        return self.fit(X, y, labels).embedding_.cpu().numpy()

    # ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _query_targets(self, Xq: torch.Tensor, cols: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        if self.target_ == "ambient":
            return torch.cdist(Xq, self._X[self.landmarks_])
        # graph extension: a new point reaches a landmark through its nearest reference neighbours
        k = min(self.graph_k, self._X.shape[0])
        d2, idx = knn(self._X, k, query=Xq)
        d = d2.clamp_min(0).sqrt()
        if self.target_ == "geodesic":
            return (d[:, :, None] + self.targets_[idx]).min(1).values
        w = torch.softmax(-d / d[:, -1:].clamp_min(1e-12), dim=1)       # diffusion: neighbour average
        return (w[:, :, None] * self.targets_[idx]).sum(1)

    def transform(self, X, n_iter: int = 200, damping: float = 0.5) -> np.ndarray:
        """Place new points by the conditional MAP of the same objective, reference held fixed."""
        dev = self.embedding_.device
        Xq = preprocess(as_float_tensor(X, dev), self.metric)
        Yref = self.embedding_
        qc = None
        if self._Xcoarse is not None:      # query intrinsic coordinates: neighbour average of the reference's
            d2, idx = knn(self._X, min(self.graph_k, self._X.shape[0]), query=Xq)
            d = d2.clamp_min(0).sqrt()
            w = torch.softmax(-d / d[:, -1:].clamp_min(1e-12), dim=1)
            qc = (w[:, :, None] * self._Xcoarse[idx]).sum(1)
        cols, probs = conditional_affinities(Xq, self._X, self.msa_, qc, self._Xcoarse)
        if self._frozen is None:
            self._frozen = FrozenReference(Yref, self.nu, self.exact_threshold)
        top = torch.topk(probs, min(10, probs.shape[1]), dim=1).indices
        y = Yref[torch.gather(cols, 1, top)].median(dim=1).values
        use_glob = self.global_params_ is not None and self.lam > 0
        if use_glob:
            Tq = self._query_targets(Xq, cols, probs)
            Yl = Yref[self.landmarks_]
        nu, c = self.nu, 2.0 * (self.nu + 1.0) / self.nu
        cap = max(0.05 * float(Yref.pow(2).sum(1).mean().sqrt()), 0.5)
        # damped diagonal Newton on the per-point conditional objective (reference fixed): step =
        # -grad / (k + h), k the KL attraction curvature, h the distance-likelihood curvature. Gradient
        # steps with a fixed rate oscillate when h is large (r near 1); Newton steps do not.
        for it in range(n_iter):
            diff = y[:, None, :] - Yref[cols]
            u = 1.0 / (1.0 + (diff * diff).sum(-1) / nu)
            A = ((probs * u)[..., None] * diff).sum(1)
            z, F = self._frozen.at(y)
            grad = c * (A - F / z[:, None].to(y.dtype))
            curv = c * (probs * u).sum(1)
            if use_glob:
                gg, hh = point_loss_grad(y, Yl, Tq, self.global_params_, return_curvature=True)
                grad = grad + self.lam * gg
                curv = curv + self.lam * hh
            step = -damping * grad / curv.clamp_min(1e-12)[:, None]
            norm = step.norm(dim=1, keepdim=True)
            step = torch.where(norm > cap, step * (cap / norm.clamp_min(1e-30)), step)
            y = y + step
        return y.cpu().numpy()

    def novelty_pvalues(self, X) -> np.ndarray:
        """Split-conformal p-values for 'X comes from the reference distribution' (small = novel)."""
        if not getattr(self, "novelty_", None):
            raise RuntimeError("fit with novelty=True first")
        dev = self.embedding_.device
        return self.novelty_.pvalues(preprocess(as_float_tensor(X, dev), self.metric))


# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def rnx_auc_cross(Xq: torch.Tensor, Xr: torch.Tensor, Yq: torch.Tensor, Yr: torch.Tensor,
                  k_max: int | None = None, per_query: bool = False):
    """R_NX AUC with log-K weights (Lee, Peluffo-Ordonez and Verleysen 2015) of queries against a
    reference: co-ranking of the reference points by distance from each query, in data space and in the
    map, over K = 1..k_max (default all). ``per_query`` returns one AUC per query."""
    m, n = Xq.shape[0], Xr.shape[0]
    k_max = n - 1 if k_max is None else min(k_max, n - 1)
    rx = torch.cdist(Xq, Xr).argsort(1).argsort(1)
    ry = torch.cdist(Yq, Yr).argsort(1).argsort(1)
    mx = torch.maximum(rx, ry)
    hits = torch.zeros(m, k_max + 1, device=Xq.device, dtype=torch.float64)
    keep = mx < k_max
    hits.scatter_add_(1, torch.where(keep, mx, torch.full_like(mx, k_max)), keep.double())
    q = hits[:, :k_max].cumsum(1)                                     # (m, k_max): |both ranks < K|
    K = torch.arange(1, k_max + 1, device=Xq.device, dtype=torch.float64)
    rnx = (n * q / K - K) / (n - K).clamp_min(1)
    w = 1.0 / K
    auc = (rnx * w).sum(1) / w.sum()
    return auc if per_query else float(auc.mean())


def select_target(model: LIMUNE, X, candidates=("ambient", "geodesic", "diffusion"), n_sub: int = 8000,
                  holdout: float = 0.1, k_local: int | None = None) -> dict:
    """Choose the global target by held-out predictive fit of local neighbourhoods.

    Fit on 90% of a subsample with each candidate, place the held-out 10% with ``transform``, and score
    the held-out points' R_NX AUC over K <= k_local (default ``k_dense``), the scales where ambient and
    intrinsic neighbourhoods agree, so the criterion does not favour either geometry by construction.
    Ambient is kept unless another candidate beats it by more than two paired standard errors.
    """
    rng = np.random.default_rng(model.seed + 7)
    Xn = np.asarray(X, dtype=np.float32)
    idx = rng.permutation(len(Xn))[: min(n_sub, len(Xn))]
    n_ho = max(10, int(holdout * len(idx)))
    ho, tr = idx[:n_ho], idx[n_ho:]
    k_local = k_local or model.k_dense
    per_q, scores = {}, {}
    for cand in candidates:
        params = {k: v for k, v in vars(model).items() if not k.endswith("_") and not k.startswith("_")}
        params.update(target=cand, novelty=False, verbose=False)
        sub = LIMUNE(**params).fit(Xn[tr])
        dev = sub.embedding_.device
        Yho = torch.as_tensor(sub.transform(Xn[ho]), device=dev)
        Xq = preprocess(as_float_tensor(Xn[ho], dev), model.metric)
        per_q[cand] = rnx_auc_cross(Xq, sub._X, Yho, sub.embedding_, k_max=k_local, per_query=True)
        scores[cand] = float(per_q[cand].mean())
    choice, margins = "ambient" if "ambient" in candidates else max(scores, key=scores.get), {}
    if "ambient" in candidates:
        best = scores["ambient"]
        for cand in candidates:
            if cand == "ambient":
                continue
            d = per_q[cand] - per_q["ambient"]
            se = float(d.std() / math.sqrt(len(d)))
            margins[cand] = (float(d.mean()), se)
            if float(d.mean()) > 2 * se and scores[cand] > best:
                choice, best = cand, scores[cand]
    return {"scores": scores, "margins": margins, "choice": choice, "k_local": k_local}
