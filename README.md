<p align="center"><img src="docs/assets/limune-wordmark.png" alt="LIMUNE" width="640"></p>

# LIMUNE: Likelihood-Integrated MUlti-scale Neighbour Embedding

**Status: pre-alpha (Phase 2 of `docs/dev/PLANS_00.md`).** The method is implemented and tested on small CPU cases; no benchmark results yet. Nothing here should be read as a performance claim.

LIMUNE embeds high-dimensional data in 2-D (or more) by minimising one explicit objective:

$$
\mathcal L(Y) = \mathrm{KL}\big(P \,\Vert\, Q(Y)\big) + \lambda\, \ell_{\mathrm{glob}}(Y).
$$

- **P** is a log-uniform mixture of neighbour distributions over dyadic neighbourhood sizes $K_h = 2^h$ (equal weight per octave, the Jeffreys prior on scale), so there is no perplexity to choose. Fine scales use the exact kNN graph; coarse scales use fixed random subsamples.
- **Q** is the normalised Student-t kernel with $\nu$ degrees of freedom ($\nu = 1$: t-SNE).
- **$\ell_{\mathrm{glob}}$** is the per-pair negative log-likelihood of a measurement model for point-to-landmark distances (maximum-likelihood MDS). The affine Gaussian model profiles to $\tfrac12\log(1-r^2)$, with $r$ the correlation between target and map distances; a log-normal model (Ramsay 1977) is the alternative. Targets are ambient, graph-geodesic or diffusion distances; when the target is intrinsic, the coarse scales of $P$ are measured in the same geometry.
- **$\lambda$** weighs the two likelihoods (a generalised-Bayes learning rate).

Repulsion is evaluated deterministically by particle-mesh FFT, with exact handling of the rare points outside the robust grid box. Optimisation is gradient descent with momentum and gains (openTSNE's schedule), a Jacobi preconditioner for the distance likelihood, and a trust region. New points are placed by the conditional MAP of the same objective (`transform`), and novelty comes as split-conformal p-values (optionally class-conditional), so Benjamini-Hochberg controls the false discovery rate.

## Install

```bash
pip install -e ".[dev,bench]"
pytest
```

## Use

```python
from limune import LIMUNE, benjamini_hochberg

model = LIMUNE(lam=1.0, target="ambient", seed=0)     # target: "ambient", "geodesic", "diffusion" or "auto"
Y = model.fit_transform(X)                            # X: (n, d) float array
Y_new = model.transform(X_new)                        # reference held fixed
p = model.novelty_pvalues(X_new)                      # small = novel; benjamini_hochberg(p, 0.1) for FDR control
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
| `scripts/` | data cache, job generation, GPU job queue, pilot runner |
| `docs/dev/` | plans: `PLANS_00.md` (design, Gate 0), `PLANS_01.md` (Phases 1 and 2) |

Third-party code and changes: `THIRD_PARTY_NOTICES.md`.

## Licence

MIT (code). Vendored benchmark code keeps its own licence.
