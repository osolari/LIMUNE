<p align="center"><img src="docs/assets/limune-wordmark.png" alt="LIMUNE" width="640"></p>

<p align="center">
  <a href="https://github.com/osolari/LIMUNE/releases/tag/v1.2.0"><img src="https://img.shields.io/badge/release-v1.2.0-1d4ed8" alt="GitHub Release"></a>
  <a href="https://pypi.org/project/limune/"><img src="https://img.shields.io/badge/PyPI-limune-0d9488" alt="PyPI"></a>
  <a href="https://osolari.github.io/LIMUNE/"><img src="https://img.shields.io/badge/docs-GitHub%20Pages-2563eb" alt="Docs"></a>
  <a href="https://doi.org/10.5281/zenodo.25730245"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25730245.svg" alt="DOI: 10.5281/zenodo.25730245"></a>
  <a href="https://arxiv.org/abs/2612.45805"><img src="https://img.shields.io/badge/arXiv-2612.45805-b91c1c" alt="arXiv:2612.45805"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-15803d" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.45805"><strong>arXiv:2612.45805</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://osolari.github.io/LIMUNE/"><strong>Interactive Docs & Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/osolari/LIMUNE/releases/tag/v1.2.0"><strong>Paper PDF & Release v1.2.0</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://pypi.org/project/limune/"><strong>PyPI Package</strong></a> &nbsp;&middot;&nbsp;
  <a href="results/PROVENANCE.md"><strong>Provenance & Zenodo Sync</strong></a>
</p>

# LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure

**LIMUNE (`v1.2.0`)** embeds high-dimensional data into 2-D or 3-D by minimising **one unified, mathematically analysed objective** combining a perplexity-free multi-scale neighbour likelihood and a regular-pair global distance likelihood under a single interpretable trade-off weight $\lambda$, paired with a parameter-free $C^1$ cosine attraction--repulsion homotopy and accelerated on CUDA by **six fused Triton GPU kernels**:

$$
\mathcal L(Y) = \mathrm{KL}\big(P \,\Vert\, Q_\nu(Y)\big) + \lambda\, \ell_{\mathrm{glob}}(Y).
$$

- **$P$ (multi-scale neighbour distribution):** adaptive 3-scale dyadic mixture $\{15, \mathrm{round}(\sqrt{15 K_{\max}}), K_{\max}\}$ with $K_{\max} = \min(240, \lfloor\sqrt{N}\rfloor)$, eliminating single-perplexity tuning (`affinity="ea"` default; symmetric entropic affinities `affinity="sea"` optional).
- **$Q_\nu$ (Student-$t$ map kernel):** $\nu = 1$ default, evaluated via deterministic Parseval particle-mesh FFT repulsion with exact $2^m \times 2^m$ self-term removal and exact blocked sums for out-of-box points.
- **$\ell_{\mathrm{glob}}$ (monotone rank-copula distance loss on a regular pair graph):** evaluated over a symmetric $K_{\mathrm{glob}}$-regular random pair graph (`pair_graph="regular"`, $K_{\mathrm{glob}} = 64$, uniform expected degree $128$), eliminating the $N/L$ radial hub-inflation pathology ($1.41\times \to 1.08\times$ on MNIST; $+0.060$ Spearman across 71 datasets) of bipartite landmark stars while streaming in $O(N)$ memory.
- **Gauss-developability target selection, conditional MAP placement & conformal novelty:** ambient, graph-geodesic, or commute-time diffusion targets (`target="auto"` runs a $\approx 0.1\text{ s}$ intrinsic developability screen grounded in Gauss's *Theorema Egregium*); damped diagonal Newton out-of-sample `transform()`; finite-sample calibrated split-conformal `novelty_pvalues()` (pooled BH or class-stratified Mondrian BY); and optional density-tempered 200k-subsample streaming mode (`atlas_size=200_000`, matching MERIDIAN 0.7's 200k-subsample regime above $250{,}000$ points) scaling to $10^7$ points inside flat $9.5\text{ GB}$ VRAM.

<p align="center">
  <img src="docs/assets/limune_swiss_roll_unroll.gif" alt="LIMUNE unrolling a 3-D Swiss roll live" width="840">
</p>

---

## Install & Quickstart

```bash
pip install limune
# Or from source with development and benchmark extras:
git clone https://github.com/osolari/LIMUNE.git
cd LIMUNE
pip install -e ".[dev,bench]"
pytest -q
```

```python
import limune

# 1. Fit a reference map (device="auto" uses fused Triton CUDA kernels when available)
model = limune.LIMUNE(lam=2.0, target="auto", seed=0)  # "ambient", "geodesic", "diffusion", "auto"
Y_ref = model.fit_transform(X_ref)                     # (N_ref, 2) float32 array

# 2. Place unseen points without moving the reference map (-19.4% lower refit drift)
Y_new = model.transform(X_new)

# 3. Finite-sample split-conformal novelty detection at nominal FDR alpha = 0.10
pvals = model.novelty_pvalues(X_new)
is_novel = limune.benjamini_hochberg(pvals, alpha=0.10)

# 4. Mega-scale 200k-subsample streaming (10^6 to 10^7 points inside flat ~9.5 GB VRAM)
big = limune.LIMUNE(lam=2.0, atlas_size=200_000, novelty=False, seed=0)
Y_big = big.fit_transform(X_big)
```

---

## Headline Benchmark Results (16 Methods, 103 Datasets, 5 Seeds)

Interactive charts, ablation heatmaps, and publication figures are live on [GitHub Pages](https://osolari.github.io/LIMUNE/).

| Dimension | LIMUNE (`v1.2.0`) | MERIDIAN 0.7 | AnchorMap | Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **All-scale $\mathrm{R}_{NX}$ AUC (Dev 71)** | **0.492 (#1, rank 1.28)** | 0.476 (rank 2.61) | 0.480 (rank 2.70) | **LIMUNE** ($P=1.00$; 59-12 & 67-4) |
| **All-scale $\mathrm{R}_{NX}$ AUC (Held-out 32)** | **0.481 (#1, rank 1.41)** | 0.479 (rank 1.88) | 0.471 (rank 3.03) | **LIMUNE** (99/103 vs AM, 32/32 HO; 79/103 vs MER) |
| **Multi-scale $Q_{\mathrm{local}}$ (Dev 71)** | **0.596 (#1 of 16)** | 0.556 | 0.569 | **LIMUNE** (+0.040 vs MER; 57/71 datasets) |
| **All-pairs Global Spearman (Dev / Held-out)** | **0.779 (#1) / 0.804** | 0.769 / 0.776 | 0.771 / 0.795 | **LIMUNE** (#1 over 103 sets; +0.011 dev, +0.028 HO vs MER) |
| **Generalisation shift (Held-out $-$ Dev rank)** | **$-0.10$ ($5.39 \to 5.29$)** | $-0.19$ ($4.28 \to 4.09$) | $+0.43$ ($4.50 \to 4.93$) | Zero overfitting; improves on unseen data |
| **Auto sheet unrolling (50-case battery)** | **22/26, $t$-Sp 0.906 (24/24 ctrl)** | 21/26, $t$-Sp 0.866 (24/24 ctrl) | 0/26 (24/24 ctrl) | **LIMUNE** (22/26 vs 21/26; +0.040 $t$-Spearman) |
| **Atlas novelty FDP @ $q=0.10$ (6 atlases)** | **0.000-0.049 (Mond BY: 0.000)** | 0.114-0.560 (5/6 $>q$) | n/a | **LIMUNE** (0/6 vs 5/6 FDR exceedances) |
| **OOS displacement vs full refit (12 sets)** | **0.228** ($R_{15}$ 0.440) | 0.283 ($R_{15}$ 0.414) | n/a | **LIMUNE** (19.4% lower refit drift) |
| **8-seed Procrustes $R^2$ stability (12 sets)** | **0.932** | 0.913 | 0.967 | Random-init retains 0.785 (vs UMAP 0.178) |
| **$10^7$-pt Global Spearman (`nest`/`sh`/`norm`)** | **0.829 / 0.684 / 0.293** *(200k)* | 0.781 / 0.675 / 0.117 | OOM $>3\times10^6$ | **LIMUNE** (higher on 3/4 at $10^7$; `nested` 99.998% pur.) |
| **Fixed-$K=10$ LCMC (Dev / Held-out)** | 0.477 / 0.452 | **0.488 / 0.470** | 0.483 / 0.457 | MERIDIAN 0.7 (post-hoc local chart refinement) |
| **Single-A10G speed (`300k`/`1M`/`3M`/`10M`)** | 10 / 19-35 / **45** / 138-155 s *(9.5 GB)* | **9 / 11-12 / 15 / 19-25 s** *(8.6 GB)* | 5 / 17-18 / 72 s / OOM | MERIDIAN fastest at $10^7$; LIMUNE faster than AM at 3M |

---

## Releases, Zenodo Archive, PyPI & arXiv

- **GitHub Repository & Releases (`v1.2.0` / `v1.1.1`):** <https://github.com/osolari/LIMUNE/releases>
- **Interactive Documentation (`gh-pages`):** <https://osolari.github.io/LIMUNE/>
- **PyPI Package (`limune`):** <https://pypi.org/project/limune/> (automated OIDC Trusted Publishing via `.github/workflows/publish-pypi.yml`, or `uv build && uv publish`)
- **Zenodo Archive (`10.5281/zenodo.25730245`):** <https://doi.org/10.5281/zenodo.25730245> (metadata in [`.zenodo.json`](.zenodo.json) and [`CITATION.cff`](CITATION.cff); baseline `.npy` runs archive in `10.5281/zenodo.25701777` via `./scripts/sync_artifacts.sh pull-zenodo`, see [`results/PROVENANCE.md`](results/PROVENANCE.md))
- **arXiv Preprint (`arXiv:2612.45805`):** <https://arxiv.org/abs/2612.45805> (rebuild standalone bundle with `./scripts/build_arxiv_bundle.sh`)

---

## Repository Layout

| Path | Contents |
|---|---|
| `src/limune/` | Core library: affinities, Parseval FFT repulsion, regular-pair global term, targets, conformal novelty, model, 6 fused Triton CUDA kernels |
| `tests/` | Unit test suite (`38` tests: finite-difference gradients, monotone copula invariance, FFT exactness, regular-pair chunking, $C^1$ repulsion homotopy, SEA, Gauss developability, streaming atlas, conformal validity) |
| `bench/` | Vendored AnchorMap 71-dataset & MERIDIAN harnesses, 32-dataset held-out loaders (`heldout_data.py`), and `stats.py` |
| `scripts/` | Multi-GPU runners, `sync_artifacts.sh`, `rerun_limune_only.sh`, `build_arxiv_bundle.sh`, `publish_zenodo.py`, table & figure generators |
| `results/` | Archived CSVs, SHA-256 pre-freeze manifest (`gate3_freeze_manifest.json`), baseline inventory (`baseline_runs_manifest.json`), `PROVENANCE.md` |
| `docs/manuscripts/limune-paper/` | Complete `v1.2.0` LaTeX manuscript, generated tables, and vector figures (`make -C docs/manuscripts paper`) |
| `docs/site/` & `mkdocs.yml` | Interactive MkDocs Material documentation & benchmark explorer (`gh-pages`) |

## Citation

```bibtex
@article{solari2026limune,
  title         = {{LIMUNE}: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure},
  author        = {Solari, Omid Shams},
  year          = {2026},
  eprint        = {2612.45805},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.5281/zenodo.25730245},
  url           = {https://arxiv.org/abs/2612.45805}
}
```

## Licence

MIT (code; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The manuscript is CC BY 4.0 (`docs/manuscripts/LICENSE.md`), except the SAIM template files.
