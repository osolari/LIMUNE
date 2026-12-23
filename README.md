<p align="center"><img src="docs/assets/limune-wordmark.png" alt="LIMUNE" width="640"></p>

<p align="center">
  <a href="https://osolari.github.io/LIMUNE/"><strong>Documentation & Interactive Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/manuscripts/build/limune-paper.pdf"><strong>Paper PDF (v1.0)</strong></a> &nbsp;&middot;&nbsp;
  <a href="results/PROVENANCE.md"><strong>Provenance & Artifact Reuse</strong></a>
</p>

# LIMUNE: Likelihood-Integrated MUlti-scale Neighbour Embedding

**Status: v1.0 (full pre-registered benchmark evaluation complete).** LIMUNE embeds high-dimensional data into 2-D or 3-D by minimising **one explicit objective** combining a multi-scale neighbour likelihood and a global distance-preservation loss with a single trade-off weight $\lambda$:

$$
\mathcal L(Y) = \mathrm{KL}\big(P \,\Vert\, Q_\nu(Y)\big) + \lambda\, \ell_{\mathrm{glob}}(Y).
$$

- **$P$ (multi-scale neighbour distribution):** adaptive 3-scale dyadic mixture $\{15, \mathrm{round}(\sqrt{15 K_{\max}}), K_{\max}\}$ with $K_{\max} = \min(240, \lfloor\sqrt{N}\rfloor)$, eliminating single-perplexity tuning (`affinity="ea"` default; symmetric entropic affinities `affinity="sea"` optional).
- **$Q_\nu$ (map kernel):** normalised Student-$t$ kernel ($\nu = 1$ default), evaluated via deterministic Parseval particle-mesh FFT repulsion with exact self-term removal and out-of-box fallback.
- **$\ell_{\mathrm{glob}}$ (global distance loss on a regular random pair graph):** rank-copula loss (`global_model="copula"`, default; profile-Gaussian $\tfrac12\log(1-r_+^2)$ and log-normal optional) over a symmetric $K_{\mathrm{glob}}$-regular random pair graph (`pair_graph="regular"`, $K_{\mathrm{glob}} = 64$), eliminating the $N/L$ hub-overfitting pathology of bipartite landmark graphs while streaming in $O(N)$ memory to $N = 10^7$ points on a single 24 GB GPU.
- **Intrinsic targets, placement & conformal novelty:** ambient, graph-geodesic, or commute-time diffusion targets (`target="auto"` selects by held-out local fit); conditional damped-Newton out-of-sample `transform()`; and finite-sample calibrated split-conformal `novelty_pvalues()` (pooled BH or class-stratified Mondrian BY).

## Headline Benchmark Results (16 Methods, 5 Seeds)

Full tables, statistical tests, and visualisations are archived in `results/` and presented interactively on the [GitHub Pages site](https://osolari.github.io/LIMUNE/).

| Benchmark / Audit | LIMUNE | MERIDIAN 0.7 | AnchorMap | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **All-scale $\mathrm{R}_{NX}$ AUC (Dev 71)** | **0.490 (#1, rank 1.41)** | 0.476 (rank 2.54) | 0.480 (rank 2.66) | Beats both ($P=1.00$; 54–17 & 64–7 wins) |
| **All-scale $\mathrm{R}_{NX}$ AUC (Held-out 32)** | **0.480 (#1, rank 1.56)** | 0.479 (rank 1.75) | 0.471 (rank 3.00) | Beats AnchorMap 31/32 ($P=1.00$); ROPE vs MER 0.7 |
| **Global Spearman (Dev 71 / Held-out 32)** | **0.781 / 0.805** | 0.769 / 0.776 | 0.771 / 0.795 | Passes (P3) global non-inferiority on both suites |
| **Overfitting gap (Held-out $-$ Dev rank)** | **$-0.22$ ($5.50 \to 5.27$)** | $-0.18$ ($4.27 \to 4.09$) | $+0.44$ ($4.48 \to 4.92$) | Zero overfitting; improves on unseen data |
| **Fixed-$K=10$ LCMC (Dev 71 / Held-out 32)** | 0.475 / 0.450 | **0.488 / 0.470** | 0.483 / 0.457 | Misses (P2) $-0.005$ margin vs MERIDIAN chart polish |
| **Atlas novelty FDP @ $q=0.10$ (6 atlases)** | **0.000–0.049 (mean 0.022)** | 0.114–0.560 (violates 5/6) | n/a | Finite-sample conformal FDR guarantee |
| **OOS displacement vs refit (12 sets)** | **0.231** (15-NN 0.440) | 0.283 (15-NN 0.414) | n/a | 18.6% lower drift vs full refit |
| **8-seed Procrustes $R^2$ (12 sets)** | **0.935** | 0.913 | 0.967 | Random-init retains 0.793 (vs UMAP 0.178) |
| **Single-A10G VRAM ($10^6$ / $10^7$ pts)** | **7.99 / 13.55 GB** | 8.75 / 8.60 GB | 7.62 GB (stops at $3\times10^6$) | Completes all four $10^7$-pt benchmarks under 15 GB |

## Install & Quickstart

```bash
pip install -e ".[dev,bench]"
pytest
```

```python
from limune import LIMUNE, benjamini_hochberg, benjamini_yekutieli

model = LIMUNE(lam=2.0, target="ambient", seed=0)     # target: "ambient", "geodesic", "diffusion" or "auto"
Y = model.fit_transform(X)                            # X: (n, d) float array
Y_new = model.transform(X_new)                        # reference held fixed
p = model.novelty_pvalues(X_new)                      # small = novel; benjamini_hochberg(p, 0.1) for FDR control
```

## Artifact Sync & Single-Method Re-runs

Large caches (`data/` ~16 GB, `runs/` 15,125 `.npy` embeddings ~2.1 GB, Apptainer `containers/` ~11 GB, and `.npz` scatter archives ~13 MB) live on the GPU cluster NFS and are excluded from git. Use the bundled helper scripts to download artifacts or re-run **only LIMUNE** while reusing all 15 cached baselines (see [results/PROVENANCE.md](results/PROVENANCE.md)):

```bash
./scripts/sync_artifacts.sh status                    # inspect remote NFS sizes & counts
./scripts/sync_artifacts.sh pull-npz                  # fetch ~13 MB figure .npz archives
./scripts/sync_artifacts.sh pull-runs "*_limune*.npy" # fetch specific cached embeddings
./scripts/rerun_limune_only.sh dev71 limune_v02       # generate LIMUNE-only jobs (15 baselines untouched)
```

## Documentation Site (MkDocs)

```bash
mkdocs serve                                          # live local preview at http://127.0.0.1:8000
mkdocs gh-deploy --force                              # publish to gh-pages branch
```

## Repository Layout

| Path | Contents |
|---|---|
| `src/limune/` | Core library: affinities, Parseval FFT repulsion, regular-pair global term, targets, conformal novelty, model |
| `tests/` | Unit tests (`34` tests: finite-difference gradients, FFT exactness, regular-pair chunking, SEA, conformal validity, disjointness) |
| `bench/` | Vendored AnchorMap 71-dataset & MERIDIAN harnesses, plus 32-dataset held-out loaders (`heldout_data.py`) and `stats.py` |
| `scripts/` | Data fetchers, multi-GPU queue, `sync_artifacts.sh`, `rerun_limune_only.sh`, secondary experiments, table & figure generators |
| `results/` | Archived CSVs, SHA-256 freeze manifest (`gate3_freeze_manifest.json`), baseline inventory (`baseline_runs_manifest.json`), `PROVENANCE.md` |
| `docs/manuscripts/limune-paper/` | Complete v1.0 LaTeX manuscript, tables, and vector figures (`make -C docs/manuscripts paper`) |
| `docs/site/` & `mkdocs.yml` | Animated MkDocs Material documentation & interactive benchmark explorer (`gh-pages`) |

Third-party licences and changes: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence

MIT (code). Vendored benchmark code keeps its own licence. The manuscript is CC BY 4.0 (`docs/manuscripts/LICENSE.md`), except the SAIM template files.
