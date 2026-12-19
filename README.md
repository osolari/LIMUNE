<p align="center"><img src="docs/assets/limune-wordmark.png" alt="LIMUNE" width="640"></p>

# LIMUNE: Likelihood-Integrated MUlti-scale Neighbour Embedding

**Status: pre-alpha (strengthened implementation, `docs/dev/PLANS_02.md`).** The method is implemented, mathematically verified, and tested on controlled CPU benchmarks; the 71-dataset development and held-out benchmark suites remain pre-registered for GPU execution. Nothing here should be read as a comparative benchmark claim.

LIMUNE embeds high-dimensional data in 2-D or 3-D (or higher dimensions via exact sums) by minimising one explicit objective:

$$
\mathcal L(Y) = \mathrm{KL}\big(P \,\Vert\, Q(Y)\big) + \lambda\, \ell_{\mathrm{glob}}(Y).
$$

- **P** is a log-uniform mixture of neighbour distributions over dyadic neighbourhood sizes $K_h = 2^h$ (equal weight per octave, the Jeffreys prior on scale), so there is no perplexity to choose. Fine scales use the exact kNN graph (either t-SNE row-entropic symmetrisation `affinity="ea"` or symmetric entropic affinities `affinity="sea"` solved by Newton-PCG and Schur-complement dual ascent); coarse scales use fixed random subsamples.
- **Q** is the normalised Student-t kernel with $\nu$ degrees of freedom ($\nu = 1$: t-SNE).
- **$\ell_{\mathrm{glob}}$** is the per-pair negative log-likelihood of a measurement model for point-to-landmark distances (maximum-likelihood MDS), evaluated analytically in a single pass with its Gauss-Newton curvature. The affine Gaussian model ($\beta \ge 0$) profiles to $\tfrac12\log(1-r_+^2)$, with $r$ the correlation between target and map distances; a log-normal model (Ramsay 1977) is the alternative. Targets are ambient, graph-geodesic (with all-pairs component bridges) or truncated commute-time diffusion distances; when the target is intrinsic, coarse scales of $P$ are measured in the same geometry.
- **$\lambda$** weighs the two likelihoods (a generalised-Bayes learning rate).

Euclidean inputs are standardised in double precision by $(\mu, s)$, stored for subsequent queries so that fits, placements, and conformal $p$-values are invariant to translation and uniform scaling. Repulsion is evaluated deterministically by 2-D or 3-D particle-mesh FFT (using Parseval's theorem for $Z$, stateless quantised spectrum caching, exact $2^m \times 2^m$ corner self-term removal, and exact sums for points outside the robust quantile box). Optimisation is gradient descent with momentum and delta-bar-delta gains (openTSNE's schedule), Jacobi preconditioning across both curvatures, and a per-point trust region. New points are placed by damped diagonal Newton steps on the conditional objective (`transform`, using exact Landmark-MDS triangulation or Coifman-Lafon Nyström extension for intrinsic targets), and novelty comes as split-conformal $p$-values (pooled or class-stratified Mondrian), so `benjamini_hochberg` (or `benjamini_yekutieli` under class-conditional dependence) controls the false discovery rate.

## Install

```bash
pip install -e ".[dev,bench]"
pytest
```

## Use

```python
from limune import LIMUNE, benjamini_hochberg, benjamini_yekutieli

model = LIMUNE(lam=1.0, target="ambient", seed=0)     # target: "ambient", "geodesic", "diffusion" or "auto"
Y = model.fit_transform(X)                            # X: (n, d) float array
Y_new = model.transform(X_new)                        # reference held fixed
p = model.novelty_pvalues(X_new)                      # small = novel; benjamini_hochberg(p, 0.1) for FDR control
```

## Remote GPU execution (Docker + SSH)

Benchmark runs on remote CUDA nodes use `Dockerfile` (CUDA 12.4, PyTorch 2.5, LIMUNE, and the Phase 1 to 4 competitor suite) driven over SSH by `scripts/remote_gpu.sh`:

```bash
scripts/remote_gpu.sh build  a10x4-1                         # sync repo and build limune-gpu:latest
scripts/remote_gpu.sh data   a10x4-1 pilot                   # populate remote data/ cache
scripts/remote_gpu.sh queue  a10x4-1 jobs/phase2_pilot.txt   # detached multi-GPU queue across all GPUs
scripts/remote_gpu.sh status a10x4-1 jobs/phase2_pilot.txt   # GPU utilisation, progress, and logs
scripts/remote_gpu.sh pull   a10x4-1                         # pull runs/ and job logs locally
```

## Repository

| Path | Contents |
|---|---|
| `src/limune/` | the method: affinities, repulsion, distance likelihood, targets, novelty, model |
| `tests/` | gradient checks against finite differences, FFT against exact sums, affinity and conformal properties, smoke fits |
| `bench/anchormap/` | AnchorMap's 71-dataset harness (loaders, published scorer, published scores), vendored |
| `bench/meridian/` | MERIDIAN's benchmark scripts (metrics, unrolling battery, scaling and novelty generators), vendored |
| `bench/extra_data.py` | MERIDIAN's core datasets not in the 71 |
| `bench/stats.py` | mean ranks with bootstrap CIs, Friedman/Nemenyi, Bayesian signed-rank tests |
| `Dockerfile` | CUDA 12.4 benchmark container (LIMUNE plus Phase 1 to 4 baselines) |
| `scripts/` | data cache, job generation, GPU job queue, Docker + SSH launcher (`remote_gpu.sh`), pilot runner, manuscript experiments and figures (`paper_experiments.py`, `paper_figures.py`), Overleaf sync |
| `docs/dev/` | plans: `PLANS_00.md` (design, Gate 0), `PLANS_01.md` (Phases 1 and 2), `PLANS_02.md` (strengthening and debugging) |
| `docs/manuscripts/limune-paper/` | the manuscript (SAIM template, pdfLaTeX + BibTeX); `make paper` builds it |
| `results/` | archived outputs: `phase1/ranks71_published/` (re-analysis of published scores), `paper/` (controlled experiments) |

Third-party code and changes: `THIRD_PARTY_NOTICES.md`.

## Licence

MIT (code). Vendored benchmark code keeps its own licence. The manuscript is CC BY 4.0 (`docs/manuscripts/LICENSE.md`), except the SAIM template files.
