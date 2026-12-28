"""LIMUNE: Likelihood-Integrated MUlti-scale Neighbour Embedding.

Objective (one function of the map Y):

    L(Y) = KL(P || Q(Y)) + lambda * l_glob(Y)

P      : log-uniform mixture over dyadic neighbourhood sizes (``affinities.py``).
Q      : normalised Student-t kernel with nu degrees of freedom.
l_glob : profile negative log-likelihood per pair of a measurement model for point-to-landmark
         distances (``globalterm.py``).

Gradient (nu = 1 gives t-SNE's 4 sum (p - q) (1 + d^2)^-1 (y_i - y_j)):

    dKL/dy_i = c sum_j (p_ij - q_ij) u_ij (y_i - y_j),  c = 2 (nu + 1) / nu,  u = (1 + d^2 / nu)^-1.

Optimiser: gradient descent with momentum and per-coordinate gains (openTSNE's schedule), learning
rate N / exaggeration, Jacobi preconditioning with the two likelihood curvatures, and a per-point
step cap. Stopping: relative change of L over 50 iterations below ``tol``.
"""
from __future__ import annotations

import inspect
import math
import time

import numpy as np
import torch

from ._triton import (
    build_directed_csr,
    triton_attract_2d,
    triton_attract_csr_2d,
    triton_available,
    triton_dbd_step_2d,
    triton_transform_step_2d,
)
from ._utils import InputScaler, as_float_tensor, get_device
from .affinities import conditional_affinities, multiscale_affinities
from .globalterm import DistanceLikelihood, point_loss_grad
from .knn import IVFIndex, knn
from .novelty import ConformalNovelty
from .repulsion import FrozenReference, repulsion
from .targets import (
    DiffusionState,
    LMDSState,
    ambient_targets,
    developability_diagnostics,
    diffusion_targets,
    geodesic_targets,
    intrinsic_coordinates,
    landmark_mds,
    pair_targets,
    regular_pair_graph,
)


class LIMUNE:
    """Multi-scale neighbour embedding with a distance-likelihood global term.

    Parameters
    ----------
    nu : Student-t degrees of freedom (tail heaviness; 1 = t-SNE / Cauchy).
    lam : weight of the global distance likelihood (generalised-Bayes learning rate). 0 disables it.
    global_model : 'gauss' (affine Gaussian, profile = (1/2) log(1 - r_+^2)) or 'lognormal' (Ramsay 1977).
    target : 'ambient', 'geodesic', 'diffusion', or 'auto' (held-out cross-validation, see
        ``select_target``).
    affinity : 'ea' (t-SNE's entropic affinities, symmetrised by averaging; default) or 'sea'
        (symmetric entropic affinities at fine scales; Van Assel et al. 2023).
    init_scale : standard deviation of the first initial coordinate. 1 = the Student-t kernel's
        width. The distance likelihood is scale-invariant, so its gradient grows as 1/scale; from
        openTSNE's 1e-4 the first steps at learning rate N blow the map up.
    max_scale : largest neighbourhood size K_H: 'n/4', 'sqrt' or an int; a list gives explicit scales.
    exact_threshold : 'auto' (1024 on CPU, 4096 on CUDA; 2048 in 3-D on CUDA) or an integer cutoff
        below which repulsion uses exact blocked sums instead of the particle-mesh FFT.
    atlas_size : optional integer cap on the jointly optimised atlas size (e.g. ``200_000``). When
        set and ``N > atlas_size``, LIMUNE selects a density-tempered atlas of ``atlas_size``
        points (sampling weight proportional to cell size ``n_c^{-1/2}``), fits the exact joint
        objective on the atlas, and streams the remaining points through the exact conditional MAP
        ``transform()`` objective with bounded memory and linear wall-clock scaling. ``None``
        (default) jointly optimises all ``N`` points.
    lam, nu and the target are the primary hyperparameters; the rest are numerical settings.
    """

    @staticmethod
    def _early_schedule(it: int, n_early: int, rho0: float) -> tuple[float, float]:
        """Parameter-free C^1 raised-cosine attraction-repulsion homotopy over 1..n_early.

        Satisfies rho(1) = rho0, rho(n_early + 1) = 1, and zero first derivative at both endpoints
        without introducing additional schedule parameters. Momentum transitions from 0.5 to 0.8
        along the same progress ratio.
        """
        if n_early <= 0 or it > n_early or abs(rho0 - 1.0) <= 1e-12:
            return 1.0, 0.8
        theta = 0.5 * (1.0 + math.cos(math.pi * (it - 1) / n_early))
        rho = 1.0 + (rho0 - 1.0) * theta
        mom = (0.8 - 0.3 * theta) if rho0 > 1.0 else 0.8
        return rho, mom

    def __init__(
        self,
        n_components: int = 2,
        nu: float = 1.0,
        lam: float = 2.0,
        global_model: str = "copula",
        target: str = "ambient",
        n_landmarks: int = 128,
        pair_graph: str = "regular",
        n_global_pairs: int = 64,
        affinity: str = "ea",
        max_scale: str | int | list = "adaptive",
        k_dense: int = 64,
        k_coarse: int = 12,
        graph_k: int = 15,
        metric: str = "euclidean",
        init: str = "lmds",
        init_scale: float = 1.0,
        repulsion_weight: float = 1.0,
        exaggeration: float = 4.0,
        n_early: int = 250,
        learning_rate: float | str = "auto",
        max_iter: int = 750,
        min_iter: int = 250,
        tol: float = 1e-4,
        step_cap: float = 0.1,
        precondition: bool = True,
        exact_threshold: int | str = "auto",
        knn_method: str = "auto",
        atlas_size: int | None = None,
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
        self.pair_graph = pair_graph
        self.n_global_pairs = n_global_pairs
        self.affinity = affinity
        self.max_scale = max_scale
        self.k_dense = k_dense
        self.k_coarse = k_coarse
        self.graph_k = graph_k
        self.metric = metric
        self.init = init
        self.init_scale = float(init_scale)
        self.repulsion_weight = float(repulsion_weight)
        self.exaggeration = float(exaggeration)
        self.n_early = n_early
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_iter = min_iter
        self.tol = float(tol)
        self.step_cap = float(step_cap)
        self.precondition = precondition
        self.exact_threshold = exact_threshold
        self.knn_method = knn_method
        self.atlas_size = None if atlas_size is None else int(atlas_size)
        self.novelty = novelty
        self.device = device
        self.seed = seed
        self.verbose = verbose
        self._validate_params()

    # ------------------------------------------------------------------------------------------
    def _validate_params(self) -> None:
        if self.n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {self.n_components}")
        if not math.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError(f"nu must be > 0, got {self.nu}")
        if not math.isfinite(self.lam) or self.lam < 0.0:
            raise ValueError(f"lam must be >= 0, got {self.lam}")
        if self.global_model not in ("copula", "gauss", "lognormal"):
            raise ValueError(f"global_model must be 'copula', 'gauss' or 'lognormal', got {self.global_model!r}")
        if self.target not in ("ambient", "geodesic", "diffusion", "auto"):
            raise ValueError(f"target must be 'ambient', 'geodesic', 'diffusion' or 'auto', got {self.target!r}")
        if self.pair_graph not in ("regular", "bipartite"):
            raise ValueError(f"pair_graph must be 'regular' or 'bipartite', got {self.pair_graph!r}")
        if self.n_global_pairs < 1:
            raise ValueError(f"n_global_pairs must be >= 1, got {self.n_global_pairs}")
        if self.affinity not in ("ea", "sea"):
            raise ValueError(f"affinity must be 'ea' or 'sea', got {self.affinity!r}")
        if self.knn_method not in ("auto", "exact", "ivf"):
            raise ValueError(f"knn_method must be 'auto', 'exact' or 'ivf', got {self.knn_method!r}")
        if self.n_landmarks < 2:
            raise ValueError(f"n_landmarks must be >= 2, got {self.n_landmarks}")
        if self.k_dense < 2 or self.k_coarse < 2 or self.graph_k < 2:
            raise ValueError("k_dense, k_coarse and graph_k must all be >= 2")
        if self.metric not in ("euclidean", "cosine", "correlation"):
            raise ValueError(f"unknown metric {self.metric!r}; use 'euclidean', 'cosine' or 'correlation'")
        if self.init not in ("lmds", "pca", "random"):
            raise ValueError(f"init must be 'lmds', 'pca' or 'random', got {self.init!r}")
        if self.init_scale <= 0.0 or self.repulsion_weight <= 0.0 or self.exaggeration <= 0.0 or self.step_cap <= 0.0:
            raise ValueError("init_scale, repulsion_weight, exaggeration and step_cap must be > 0")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.atlas_size is not None and self.atlas_size < 32:
            raise ValueError(f"atlas_size must be None or >= 32, got {self.atlas_size}")

    def get_params(self, deep: bool = True) -> dict:
        sig = inspect.signature(self.__init__)
        return {name: getattr(self, name) for name in sig.parameters}

    def set_params(self, **params) -> "LIMUNE":
        valid = set(inspect.signature(self.__init__).parameters)
        for k, v in params.items():
            if k not in valid:
                raise ValueError(f"invalid parameter {k!r} for LIMUNE")
            setattr(self, k, v)
        self._validate_params()
        return self

    def _check_is_fitted(self) -> None:
        if not hasattr(self, "embedding_"):
            raise RuntimeError("This LIMUNE instance is not fitted yet. Call fit() before using this method.")

    def _log(self, *a):
        if self.verbose:
            print("[limune]", *a, flush=True)

    def _targets(
        self, X: torch.Tensor, landmarks: torch.Tensor, target: str
    ) -> tuple[torch.Tensor, DiffusionState | None]:
        if target == "ambient":
            return ambient_targets(X, landmarks), None
        if target == "geodesic":
            return geodesic_targets(X, landmarks, k=self.graph_k, seed=self.seed), None
        if target == "diffusion":
            T, _, diff_st = diffusion_targets(X, landmarks, k=self.graph_k, seed=self.seed, return_state=True)
            return T, diff_st
        raise ValueError(f"unknown target {target!r}")

    @staticmethod
    @torch.no_grad()
    def _select_atlas_indices(
        X_raw,
        scaler: InputScaler,
        atlas_size: int,
        seed: int,
        dev: torch.device,
    ) -> np.ndarray:
        """Density-tempered atlas sampling (weight proportional to cell size n_c^{-1/2}).

        Partitions the input by deterministic 8-iteration Lloyd k-means on a subsample, counts
        full-dataset cell occupancies in bounded chunks, and draws ``atlas_size`` indices without
        replacement via Efraimidis-Spirakis exponential keys so expected representation per cell
        scales as sqrt(n_c), preserving rare populations without hard quotas.
        """
        n = int(X_raw.shape[0])
        rng = np.random.default_rng(seed + 17)
        n_cells = min(512, max(8, int(round(math.sqrt(atlas_size)))))
        m_train = min(n, max(65_536, min(200_000, atlas_size)))
        train_idx = np.unique(rng.integers(0, n, size=m_train, dtype=np.int64))
        Xtr = scaler.transform(X_raw[train_idx], dev)
        d = int(Xtr.shape[1])
        n_cells = min(n_cells, max(1, int(Xtr.shape[0]) // 4))
        # Deterministic k-means++ seeding on up to 8,192 random rows so rare clusters get cells
        m_seed = min(int(Xtr.shape[0]), 8192)
        seed_perm = torch.as_tensor(rng.choice(int(Xtr.shape[0]), m_seed, replace=False), device=dev, dtype=torch.long)
        Xseed = Xtr[seed_perm]
        centroids = torch.empty((n_cells, d), device=dev, dtype=Xtr.dtype)
        centroids[0] = Xseed[int(rng.integers(0, m_seed))]
        min_d2 = ((Xseed - centroids[0]) ** 2).sum(dim=1)
        for ci in range(1, n_cells):
            probs_c = min_d2.double()
            s_p = float(probs_c.sum().item())
            if s_p > 0.0:
                p_np = (probs_c / s_p).cpu().numpy()
                pick = int(rng.choice(m_seed, p=p_np))
            else:
                pick = int(rng.integers(0, m_seed))
            centroids[ci] = Xseed[pick]
            d2_new = ((Xseed - centroids[ci]) ** 2).sum(dim=1)
            min_d2 = torch.minimum(min_d2, d2_new)
        del Xseed, min_d2
        for _ in range(8):
            _, assign_tr = knn(centroids, 1, query=Xtr, method="exact")
            assign_tr = assign_tr.squeeze(1)
            cnt = torch.bincount(assign_tr, minlength=n_cells)
            sums = torch.zeros((n_cells, d), device=dev, dtype=torch.float32)
            sums.index_add_(0, assign_tr, Xtr.float())
            nz = cnt > 0
            centroids[nz] = sums[nz] / cnt[nz, None].float()
        del Xtr

        assign_cpu = np.empty(n, dtype=np.int16)
        c_sq = (centroids * centroids).sum(1)
        step = 262_144
        for s0 in range(0, n, step):
            e0 = min(n, s0 + step)
            xb = scaler.transform(X_raw[s0:e0], dev)
            d2 = (xb * xb).sum(1, keepdim=True) + c_sq[None, :] - 2.0 * (xb @ centroids.T)
            assign_cpu[s0:e0] = d2.argmin(dim=1).to(torch.int16).cpu().numpy()
            del xb, d2

        counts = np.bincount(assign_cpu.astype(np.int64), minlength=n_cells).astype(np.float64)
        w_cell = np.where(counts > 0, np.maximum(counts, 1.0) ** -0.5, 0.0).astype(np.float32)
        u = rng.random(n, dtype=np.float32)
        np.clip(u, 1e-7, 1.0 - 1e-7, out=u)
        keys = np.log(u) / w_cell[assign_cpu]
        top_idx = np.argpartition(keys, -atlas_size)[-atlas_size:]
        return np.sort(top_idx.astype(np.int64))

    # ------------------------------------------------------------------------------------------
    def fit(self, X, y=None, labels=None) -> "LIMUNE":
        self._validate_params()
        t0 = time.perf_counter()
        dev = get_device(self.device)
        torch.manual_seed(self.seed)
        self.scaler_ = InputScaler(self.metric)
        X_arr = X if isinstance(X, torch.Tensor) else np.ascontiguousarray(X)
        if X_arr.ndim != 2 or X_arr.shape[0] < 8 or X_arr.shape[1] < 1:
            # Delegate validation error formatting to InputScaler
            self.scaler_.fit_transform(X, dev, min_samples=8)
        n_total = int(X_arr.shape[0])
        use_atlas = self.atlas_size is not None and n_total > self.atlas_size
        timings: dict[str, float] = {}

        if use_atlas:
            assert self.atlas_size is not None
            t_sel = time.perf_counter()
            self.scaler_.fit(X_arr, dev, min_samples=8)
            self.n_features_in_ = self.scaler_.n_features_in_
            atlas_idx = self._select_atlas_indices(X_arr, self.scaler_, self.atlas_size, self.seed, dev)
            X_atlas_raw = X_arr[atlas_idx]
            Xt = self.scaler_.transform(X_atlas_raw, dev)
            timings["atlas_select"] = time.perf_counter() - t_sel
            target = select_target(self, X_atlas_raw)["choice"] if self.target == "auto" else self.target
            knn_method_fit = "ivf" if (self.knn_method == "auto" and Xt.shape[0] >= 100_000) else self.knn_method
        else:
            atlas_idx = None
            Xt = self.scaler_.fit_transform(X_arr, dev, min_samples=8)
            self.n_features_in_ = self.scaler_.n_features_in_
            target = select_target(self, X_arr)["choice"] if self.target == "auto" else self.target
            knn_method_fit = self.knn_method

        n = Xt.shape[0]
        self.target_ = target
        self.atlas_indices_ = atlas_idx

        t = time.perf_counter()
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        L = min(self.n_landmarks, n)
        landmarks = torch.randperm(n, generator=gen)[:L].sort().values.to(dev)
        T, self._diff_state = self._targets(Xt, landmarks, target)
        # coarse-scale neighbourhoods in the target's geometry (see affinities.multiscale_affinities)
        self._lmds_state: LMDSState | None = None
        if target == "diffusion":
            assert self._diff_state is not None
            self._Xcoarse = self._diff_state.coords
        elif target == "geodesic":
            self._Xcoarse, self._lmds_state = intrinsic_coordinates(T, landmarks, return_state=True)
        else:
            self._Xcoarse = None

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
        if self.pair_graph == "regular" and target == "ambient" and n > 250_000:
            T = None  # free (N, L) init table before affinities & global term; transform() uses _X[landmarks_]
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        Y = (Y - Y.mean(0)) / Y[:, 0].std().clamp_min(1e-12) * self.init_scale
        Y = Y.contiguous()
        t_init_targets = time.perf_counter() - t

        t = time.perf_counter()
        self.msa_ = multiscale_affinities(
            Xt, self.max_scale, self.k_dense, self.k_coarse, self.affinity, self.seed,
            X_coarse=self._Xcoarse, knn_method=knn_method_fit,
        )
        timings["affinities"] = time.perf_counter() - t
        if dev.type == "cuda" and n > 250_000:
            torch.cuda.empty_cache()
        rows, cols, P = self.msa_.rows, self.msa_.cols, self.msa_.vals
        undirected_msa = self.msa_.undirected
        plogp = self.msa_.plogp

        t = time.perf_counter()
        if self.lam > 0:
            if self.pair_graph == "regular":
                peers = regular_pair_graph(n, self.n_global_pairs, self.seed, dev)
                X_pair = Xt if self._Xcoarse is None else self._Xcoarse
                T_pair = pair_targets(X_pair, peers)
                glob = DistanceLikelihood(T_pair, model=self.global_model, peers=peers)
            else:
                assert T is not None
                glob = DistanceLikelihood(T, landmarks=landmarks, model=self.global_model)
        else:
            glob = None
        timings["targets"] = t_init_targets + (time.perf_counter() - t)

        use_triton_attr = triton_available(Xt) and self.n_components == 2
        csr_ptr = csr_cols = csr_vals = None
        if use_triton_attr and n <= 2_147_483_647:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            n_dir_edges = int(P.shape[0]) * (2 if undirected_msa else 1)
            free_mem = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else 0
            csr_bytes = n_dir_edges * 8 + (n + 1) * 8 + n * 4
            coo_bytes = int(P.shape[0]) * 12
            headroom = 5_000_000_000
            if n_dir_edges <= 2_100_000_000 and csr_bytes + headroom < free_mem:
                try:
                    csr_ptr, csr_cols, csr_vals = build_directed_csr(rows, cols, P, n, undirected_msa, dev)
                except torch.cuda.OutOfMemoryError:
                    csr_ptr = csr_cols = csr_vals = None
                    torch.cuda.empty_cache()
            if csr_ptr is None:
                if rows.dtype != torch.int32:
                    rows = rows.to(torch.int32)
                    cols = cols.to(torch.int32)
                if not rows.is_cuda and coo_bytes + headroom < free_mem:
                    try:
                        rows = rows.to(dev)
                        cols = cols.to(dev)
                        P = P.to(dev)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()

        nu, c = self.nu, 2.0 * (self.nu + 1.0) / self.nu
        gamma = self.repulsion_weight
        upd = torch.zeros_like(Y)
        gains = torch.ones_like(Y)
        hist, glob_hist, capped_hist = [], [], []
        kl_last = 0.0
        converged, it = False, 0
        t = time.perf_counter()
        for it in range(1, self.max_iter + 1):
            early = it <= self.n_early
            rho, mom = self._early_schedule(it, self.n_early, self.exaggeration)
            lr = max(n / rho, 50.0) if self.learning_rate == "auto" else float(self.learning_rate)
            # Keep global-to-local balance during early exaggeration; at it > n_early rho=1 so exact stationary point of L(Y)
            lam_now = (rho * self.lam) if (early and self.global_model == "copula") else self.lam

            if use_triton_attr:
                need_loss = (it == 1) or (it % 10 == 0) or (it == self.max_iter) or (self.verbose and it <= 5)
                if csr_ptr is not None and csr_cols is not None and csr_vals is not None:
                    A, k_raw, p_logw = triton_attract_csr_2d(Y, csr_ptr, csr_cols, csr_vals, nu, compute_loss=need_loss)
                else:
                    A, k_raw, p_logw = triton_attract_2d(Y, rows, cols, P, nu, undirected_msa, compute_loss=need_loss)
                Z, F, info = repulsion(Y, nu, self.exact_threshold)
                if need_loss:
                    kl_last = plogp - p_logw + gamma * float(torch.log(Z))
                kl = kl_last
                loss = kl
                ggrad = gcurv = None
                if glob is not None:
                    gval, ggrad, gcurv = glob.loss_grad_curv(Y, need_curvature=self.precondition)
                    loss = kl + lam_now * gval
                    glob_hist.append(gval)
                hist.append(loss)
                cap = max(self.step_cap * float(Y.pow(2).sum(1).mean().sqrt().item()), 0.1)
                triton_dbd_step_2d(
                    Y, A, F, k_raw, ggrad, gcurv, upd, gains,
                    c * rho, c * gamma / float(Z.item()), lam_now, mom, lr, cap, self.precondition,
                )
                n_capped = 0
                capped_hist.append(n_capped)
            else:
                if not undirected_msa:
                    diff = Y[rows] - Y[cols]
                    d2 = (diff * diff).sum(1)
                    u = 1.0 / (1.0 + d2 / nu)
                    A = torch.zeros_like(Y).index_add_(0, rows, (P * u)[:, None] * diff)
                    Z, F, info = repulsion(Y, nu, self.exact_threshold)
                    grad = c * (rho * A - gamma * F / Z.to(Y.dtype))
                    k_att = c * rho * torch.zeros(n, device=dev, dtype=Y.dtype).index_add_(0, rows, P * u)   # KL curvature
                    logw = -0.5 * (nu + 1.0) * torch.log1p(d2.double() / nu)
                    kl = plogp - float((P.double() * logw).sum()) + gamma * float(torch.log(Z))
                else:
                    A = torch.zeros_like(Y)
                    k_raw = torch.zeros(n, device=dev, dtype=Y.dtype)
                    p_logw = 0.0
                    edge_step = 16_000_000
                    for es in range(0, P.shape[0], edge_step):
                        ee = min(P.shape[0], es + edge_step)
                        ri = rows[es:ee].to(dev).long()
                        cj = cols[es:ee].to(dev).long()
                        pv = P[es:ee].to(dev)
                        diff = Y[ri] - Y[cj]
                        d2 = (diff * diff).sum(1)
                        u = 1.0 / (1.0 + d2 / nu)
                        pu = pv * u
                        f_edge = pu[:, None] * diff
                        A.index_add_(0, ri, f_edge)
                        A.index_add_(0, cj, -f_edge)
                        k_raw.index_add_(0, ri, pu)
                        k_raw.index_add_(0, cj, pu)
                        logw = -0.5 * (nu + 1.0) * torch.log1p(d2.double() / nu)
                        p_logw += 2.0 * float((pv.double() * logw).sum().item())
                    Z, F, info = repulsion(Y, nu, self.exact_threshold)
                    grad = c * (rho * A - gamma * F / Z.to(Y.dtype))
                    k_att = c * rho * k_raw
                    kl = plogp - p_logw + gamma * float(torch.log(Z))
                loss = kl
                if glob is not None:
                    gval, ggrad, gcurv = glob.loss_grad_curv(Y, need_curvature=self.precondition)
                    grad = grad + lam_now * ggrad
                    loss = kl + lam_now * gval
                    glob_hist.append(gval)
                    if self.precondition and gcurv is not None:
                        h = lam_now * gcurv
                        grad = grad * (k_att / (k_att + h).clamp_min(1e-30))[:, None]
                hist.append(loss)

                oscillating = (grad * upd) > 0
                gains = torch.where(oscillating, gains * 0.8, gains + 0.2).clamp_(min=0.01)
                upd = mom * upd - lr * gains * grad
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

        self._Y_ref = Y.detach()
        self.embedding_ = self._Y_ref
        self.n_iter_, self.converged_ = it, converged
        self.loss_history_ = np.asarray(hist)
        self.capped_history_ = np.asarray(capped_hist)
        self.kl_ = kl
        self.landmarks_ = landmarks
        self.targets_ = T
        self.global_params_ = glob.fit_params(Y) if glob is not None else None
        self._X = Xt
        self._frozen = None
        self._ivf_fine = None
        self._ivf_coarse = None
        del glob, csr_ptr, csr_cols, csr_vals, upd, gains

        if use_atlas:
            assert atlas_idx is not None
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_proj = time.perf_counter()
            self._ensure_transform_caches()
            Y_full = torch.empty((n_total, self.n_components), device=dev, dtype=self._Y_ref.dtype)
            atlas_t = torch.as_tensor(atlas_idx, device=dev, dtype=torch.long)
            Y_full[atlas_t] = self._Y_ref
            rest_mask = np.ones(n_total, dtype=bool)
            rest_mask[atlas_idx] = False
            rest_idx = np.flatnonzero(rest_mask)
            stream_batch = 131_072 if dev.type == "cuda" else 16_384
            for s0 in range(0, len(rest_idx), stream_batch):
                e0 = min(len(rest_idx), s0 + stream_batch)
                idx_b = rest_idx[s0:e0]
                Xq_b = self.scaler_.transform(X_arr[idx_b], dev)
                Yq_b = self._transform_batch(Xq_b, n_iter=45, damping=0.5, tol=1e-3)
                Y_full[torch.as_tensor(idx_b, device=dev, dtype=torch.long)] = Yq_b
                del Xq_b, Yq_b
            self.embedding_ = Y_full
            timings["stream_project"] = time.perf_counter() - t_proj

        if self.novelty:
            t = time.perf_counter()
            if use_atlas and labels is not None:
                assert atlas_idx is not None
                labels_fit = np.asarray(labels)[atlas_idx]
            else:
                labels_fit = labels
            self.novelty_ = ConformalNovelty(seed=self.seed).fit(Xt, labels_fit)
            timings["novelty"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        self.timings_ = timings
        self._log(f"done: {it} iterations, converged={converged}, KL={kl:.4f}, timings={timings}")
        return self

    def fit_transform(self, X, y=None, labels=None) -> np.ndarray:
        return self.fit(X, y, labels).embedding_.cpu().numpy()

    # ------------------------------------------------------------------------------------------
    @torch.no_grad()
    def _ensure_transform_caches(self) -> None:
        if self._frozen is None:
            self._frozen = FrozenReference(self._Y_ref, self.nu, self.exact_threshold)
        n_ref = int(self._X.shape[0])
        use_ivf = (self.knn_method == "ivf") or (self.knn_method == "auto" and n_ref >= 50_000)
        if use_ivf and self._ivf_fine is None:
            n_lists = min(1024, max(32, int(round(math.sqrt(n_ref)))))
            self._ivf_fine = IVFIndex.build(self._X, n_lists=n_lists, n_probe=14, seed=self.seed)
        if use_ivf and self._ivf_coarse is None:
            ivf_c: dict[int, IVFIndex] = {}
            rc = self._X if self._Xcoarse is None else self._Xcoarse
            for K, S in self.msa_.subsamples.items():
                if int(S.shape[0]) >= 8192:
                    nl = min(128, max(16, int(round(math.sqrt(int(S.shape[0]))))))
                    ivf_c[K] = IVFIndex.build(rc[S], n_lists=nl, n_probe=10, seed=self.seed + K)
            self._ivf_coarse = ivf_c

    @torch.no_grad()
    def _query_geometry(self, Xq: torch.Tensor, need_targets: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute out-of-sample coarse intrinsic coordinates and landmark target distances consistently."""
        if self.target_ == "ambient":
            Tq = torch.cdist(Xq, self._X[self.landmarks_]) if need_targets else None
            return None, Tq

        if self.target_ == "geodesic":
            k = min(self.graph_k, self._X.shape[0])
            if self._ivf_fine is not None:
                d2, idx = self._ivf_fine.query(Xq, k)
            else:
                d2, idx = knn(self._X, k, query=Xq)
            d = d2.clamp_min(0.0).sqrt()
            Tq = (d[:, :, None] + self.targets_[idx]).min(1).values
            assert self._lmds_state is not None
            qc = self._lmds_state.transform(Tq) if self._Xcoarse is not None else None
            return qc, (Tq if need_targets else None)

        if self.target_ == "diffusion":
            assert self._diff_state is not None and self._Xcoarse is not None
            qc = self._diff_state.transform(Xq, self._X)
            Tq = torch.cdist(qc, self._Xcoarse[self.landmarks_]) if need_targets else None
            return qc, Tq

        raise ValueError(f"unknown target {self.target_!r}")

    @torch.no_grad()
    def _transform_batch(
        self,
        Xq: torch.Tensor,
        n_iter: int = 200,
        damping: float = 0.5,
        tol: float = 1e-4,
    ) -> torch.Tensor:
        """Exact conditional MAP placement for one device-resident batch ``Xq``."""
        Yref = self._Y_ref
        use_glob = self.global_params_ is not None and self.lam > 0
        qc, Tq = self._query_geometry(Xq, need_targets=use_glob)
        cols, probs = conditional_affinities(
            Xq, self._X, self.msa_, qc, self._Xcoarse,
            ivf_fine=self._ivf_fine, ivf_coarse=self._ivf_coarse,
        )
        assert self._frozen is not None
        top = torch.topk(probs, min(10, probs.shape[1]), dim=1).indices
        y = Yref[torch.gather(cols, 1, top)].median(dim=1).values.contiguous()
        Yl = Yref[self.landmarks_].contiguous() if use_glob else None
        nu, c = self.nu, 2.0 * (self.nu + 1.0) / self.nu
        gamma = self.repulsion_weight
        rms_ref = max(float(Yref.pow(2).sum(1).mean().sqrt().item()), 1e-6)
        cap = max(0.05 * rms_ref, 0.5)
        stop_thresh = tol * rms_ref

        can_triton = (
            triton_available(Yref)
            and self.n_components == 2
            and (not self._frozen.exact)
            and (not use_glob or self.global_params_["model"] in ("copula", "gauss"))
        )
        if can_triton:
            cols_cm = cols.to(torch.int32).T.contiguous()
            probs_cm = probs.to(torch.float32).T.contiguous()
            Yout = Yref[self._frozen.O].contiguous() if self._frozen.O.numel() else None
            grid = self._frozen.grid
            lo_x = float(grid.lo[0].item())
            lo_y = float(grid.lo[1].item())
            phi_w = self._frozen.field.phi_w.contiguous()
            phi_fx = self._frozen.field.phi_f[0].contiguous()
            phi_fy = self._frozen.field.phi_f[1].contiguous()
            Teff_lm = None
            alpha_g = beta_g = inv_s2 = 0.0
            eps2_g = max(1e-12 * rms_ref * rms_ref, 1e-30)
            if use_glob:
                assert Tq is not None and Yl is not None and self.global_params_ is not None
                params = self.global_params_
                L = int(Yl.shape[0])
                if params["model"] == "copula":
                    knots = params["cdf_knots"].to(Tq.device)
                    k_knots = float(max(knots.numel() - 1, 1))
                    teff = torch.searchsorted(knots, Tq.float().contiguous()).float().clamp_(0.0, k_knots) / k_knots
                    s2 = L * max(params.get("vt", 1.0 / 12.0), 1e-6)
                else:
                    teff = Tq.float()
                    s2 = L * max(params["sigma2"], 1e-30)
                Teff_lm = teff.T.contiguous()
                alpha_g = float(params["alpha"])
                beta_g = float(params["beta"])
                inv_s2 = 1.0 / s2

            for it in range(n_iter):
                out_flag, max_step = triton_transform_step_2d(
                    y, Yref, cols_cm, probs_cm, phi_w, phi_fx, phi_fy,
                    lo_x, lo_y, grid.h, grid.G, nu, gamma, self.lam, damping, cap,
                    Yout=Yout, Yl=Yl, Teff_lm=Teff_lm,
                    alpha_g=alpha_g, beta_g=beta_g, inv_s2=inv_s2, eps2_g=eps2_g,
                )
                out_any = bool(out_flag.any().item())
                if out_any:
                    o_idx = torch.nonzero(out_flag != 0).squeeze(1)
                    yo = y[o_idx]
                    diff = yo[:, None, :] - Yref[cols[o_idx]]
                    u = 1.0 / (1.0 + (diff * diff).sum(-1) / nu)
                    A = ((probs[o_idx] * u)[..., None] * diff).sum(1)
                    zo, Fo = self._frozen.at(yo)
                    grad = c * (A - gamma * Fo / zo.clamp_min(1e-30)[:, None].to(yo.dtype))
                    curv = c * (probs[o_idx] * u).sum(1)
                    if use_glob:
                        assert Tq is not None and Yl is not None and self.global_params_ is not None
                        gg, hh = point_loss_grad(yo, Yl, Tq[o_idx], self.global_params_, return_curvature=True)
                        grad = grad + self.lam * gg
                        curv = curv + self.lam * hh
                    step = -damping * grad / curv.clamp_min(1e-12)[:, None]
                    norm = step.norm(dim=1, keepdim=True)
                    step = torch.where(norm > cap, step * (cap / norm.clamp_min(1e-30)), step)
                    y[o_idx] = yo + step
                    max_step = max(max_step, float(norm.max().item()))
                if it >= 15 and tol > 0.0 and (it % 5 == 0) and max_step <= stop_thresh:
                    break
            return y

        # Exact PyTorch path (CPU, 3-D, small exact reference, or lognormal model)
        Y_nb = Yref[cols]
        for it in range(n_iter):
            diff = y[:, None, :] - Y_nb
            u = 1.0 / (1.0 + (diff * diff).sum(-1) / nu)
            A = ((probs * u)[..., None] * diff).sum(1)
            z, F = self._frozen.at(y)
            grad = c * (A - gamma * F / z.clamp_min(1e-30)[:, None].to(y.dtype))
            curv = c * (probs * u).sum(1)
            if use_glob:
                assert Tq is not None and Yl is not None and self.global_params_ is not None
                gg, hh = point_loss_grad(y, Yl, Tq, self.global_params_, return_curvature=True)
                grad = grad + self.lam * gg
                curv = curv + self.lam * hh
            step = -damping * grad / curv.clamp_min(1e-12)[:, None]
            norm = step.norm(dim=1, keepdim=True)
            step = torch.where(norm > cap, step * (cap / norm.clamp_min(1e-30)), step)
            y = y + step
            if it >= 15 and tol > 0.0 and float(norm.max().item()) <= stop_thresh:
                break
        return y

    def transform(
        self,
        X,
        n_iter: int = 200,
        damping: float = 0.5,
        tol: float = 1e-4,
        batch_size: int = 65_536,
    ) -> np.ndarray:
        """Place new points by the conditional MAP of the same objective, reference held fixed."""
        self._check_is_fitted()
        self._ensure_transform_caches()
        dev = self._Y_ref.device
        X_arr = X if isinstance(X, torch.Tensor) else np.ascontiguousarray(X)
        if X_arr.ndim != 2 or X_arr.shape[0] < 1:
            Xq = self.scaler_.transform(X, dev)
            return self._transform_batch(Xq, n_iter=n_iter, damping=damping, tol=tol).cpu().numpy()
        n_q = int(X_arr.shape[0])
        if n_q <= batch_size:
            Xq = self.scaler_.transform(X_arr, dev)
            return self._transform_batch(Xq, n_iter=n_iter, damping=damping, tol=tol).cpu().numpy()
        out = np.empty((n_q, self.n_components), dtype=np.float32)
        for s0 in range(0, n_q, batch_size):
            e0 = min(n_q, s0 + batch_size)
            Xq_b = self.scaler_.transform(X_arr[s0:e0], dev)
            out[s0:e0] = self._transform_batch(Xq_b, n_iter=n_iter, damping=damping, tol=tol).cpu().numpy()
            del Xq_b
        return out

    def novelty_pvalues(self, X) -> np.ndarray:
        """Split-conformal p-values for 'X comes from the reference distribution' (small = novel)."""
        self._check_is_fitted()
        if not getattr(self, "novelty_", None):
            raise RuntimeError("fit with novelty=True first")
        dev = self.embedding_.device
        return self.novelty_.pvalues(self.scaler_.transform(X, dev))


# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def rnx_auc_cross(
    Xq: torch.Tensor,
    Xr: torch.Tensor,
    Yq: torch.Tensor,
    Yr: torch.Tensor,
    k_max: int | None = None,
    per_query: bool = False,
    block: int = 1024,
):
    """R_NX AUC with log-K weights (Lee, Peluffo-Ordonez and Verleysen 2015) of queries against a
    reference: co-ranking of the reference points by distance from each query, in data space and in the
    map, over K = 1..k_max (default all). ``per_query`` returns one AUC per query."""
    m, n = Xq.shape[0], Xr.shape[0]
    k_max = n - 1 if k_max is None else min(k_max, n - 1)
    K = torch.arange(1, k_max + 1, device=Xq.device, dtype=torch.float64)
    w = 1.0 / K
    w_sum = w.sum()
    aucs = torch.empty(m, device=Xq.device, dtype=torch.float64)
    for s in range(0, m, block):
        e = min(s + block, m)
        rx = torch.cdist(Xq[s:e], Xr).argsort(1).argsort(1)
        ry = torch.cdist(Yq[s:e], Yr).argsort(1).argsort(1)
        mx = torch.maximum(rx, ry)
        hits = torch.zeros(e - s, k_max + 1, device=Xq.device, dtype=torch.float64)
        keep = mx < k_max
        hits.scatter_add_(1, torch.where(keep, mx, torch.full_like(mx, k_max)), keep.double())
        q = hits[:, :k_max].cumsum(1)
        rnx = (n * q / K - K) / (n - K).clamp_min(1)
        aucs[s:e] = (rnx * w).sum(1) / w_sum
    return aucs if per_query else float(aucs.mean())


def select_target(
    model: LIMUNE,
    X,
    candidates=("ambient", "geodesic", "diffusion"),
    n_sub: int = 4000,
    holdout: float = 0.1,
    k_local: int | None = None,
    method: str = "developability",
) -> dict:
    """Choose the global target geometry automatically.

    Default ``method="developability"`` applies a fast (~0.1 s), scale- and dimension-invariant
    intrinsic developability screen (Gauss's Theorema Egregium) via
    :func:`limune.targets.developability_diagnostics`: a major connected component selects
    ``"geodesic"`` iff its pairwise geodesic distances embed nearly isometrically into R^2
    (``geo_r >= 0.93``) while strongly disagreeing with ambient chords (``r_gain >= 0.04`` and
    90th-percentile stretch ``>= 1.60``); otherwise ``"ambient"`` is kept.

    Pass ``method="holdout"`` to run the slower held-out local R_NX cross-validation across all
    ``candidates``.
    """
    if method not in ("developability", "holdout"):
        raise ValueError(f"method must be 'developability' or 'holdout', got {method!r}")
    dev = get_device(model.device)
    if method == "developability" and "ambient" in candidates:
        Xt = InputScaler(model.metric).fit_transform(X, dev, min_samples=8)
        diag = developability_diagnostics(Xt, k=model.graph_k, n_sub=n_sub, seed=model.seed)
        choice = "geodesic" if ("geodesic" in candidates and diag["is_developable"]) else "ambient"
        scores = {c: (diag["geo_r"] if c == "geodesic" else (diag["amb_r"] if c == "ambient" else 0.0)) for c in candidates}
        margins = {
            c: (diag["r_gain"], diag["stretch90"]) if c == "geodesic" else (0.0, 1.0)
            for c in candidates if c != "ambient"
        }
        return {"scores": scores, "margins": margins, "choice": choice, "developability": diag}

    X_valid = as_float_tensor(X, torch.device("cpu"), dtype=torch.float32).numpy()
    rng = np.random.default_rng(model.seed + 7)
    idx = rng.permutation(len(X_valid))[: min(n_sub, len(X_valid))]
    n_ho = max(10, int(holdout * len(idx)))
    ho, tr = idx[:n_ho], idx[n_ho:]
    k_local = k_local or model.k_dense
    per_q, scores = {}, {}
    for cand in candidates:
        params = model.get_params()
        params.update(target=cand, novelty=False, verbose=False)
        sub = LIMUNE(**params).fit(X_valid[tr])
        Yho = torch.as_tensor(sub.transform(X_valid[ho]), device=dev)
        Xq = sub.scaler_.transform(X_valid[ho], dev)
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
