# PLANS_03: complete experimental execution, plotting, and manuscript completion plan

Status: Drafted on 18 Dec 2026. Builds on `PLANS_00.md` (Gate 0 design and pre-registered protocol), `PLANS_01.md` (benchmark harness and Phase 1/2 scaffold), and `PLANS_02.md` (mathematical, numerical, and engineering strengthening + CUDA Docker workflow). All rules in `CLAUDE.md` remain strictly in force: British English, no em-dashes, zero overwriting of `bench/anchormap/results/`, strict dev-before-held-out freeze discipline, no AI co-author trailers, and every manuscript number machine-traced to `results/`.

---

## 1. Definition of "paper complete"

Sections 1 to 7 (theory, objective, invariances, algorithm, related work), Section 9 (statistical re-analysis of AnchorMap's published 71-dataset scores, `fig_published_ranks.pdf`, `tab:published`), and Section 10 (controlled mechanism experiments on CPU, `fig_fft.pdf`, `fig_roll.pdf`, `fig_digits.pdf`, `fig_novelty.pdf`, `tab:roll`, `tab:digits`, `tab:select`) are already complete and tagged `\MeasuredTag` (or `\ExternalTag` in Section 9).

For `docs/manuscripts/limune-paper/` to be submission-complete with **zero `\PlannedTag` placeholders remaining**, we must execute the pre-registered benchmark protocol of Section 8 (`08-protocol.tex`), archive the resulting CSV/NPZ summaries under `results/`, generate the six remaining benchmark figures and all main-text and appendix tables automatically from `results/`, and update Sections 0, 1, 8, 11, 12, and the Appendix to report the measured outcomes honestly (whether primary criteria P1 to P4 pass or fail).

### Available compute and execution model
- **Remote GPU hosts (via SSH + Docker only):** `a10x4-1` (4x NVIDIA A10 24 GB, 48 cores, 192 GB RAM), `a10x4-2` (4x NVIDIA A10 24 GB, 48 cores, 192 GB RAM), and `a10x1` (1x NVIDIA A10 24 GB, 8 cores, 32 GB RAM), giving **8 parallel A10 slots** across the two 4-GPU nodes (9 total with `a10x1` reserved for isolated single-GPU timing/scaling runs).
- **Container workflow:** All GPU runs execute inside `Dockerfile` (`limune-gpu:latest`, CUDA 12.4, PyTorch 2.5.1) driven from macOS via `scripts/remote_gpu.sh`. Raw `.npy` embeddings and logs live in remote `runs/` and `jobs/*.logs/` (pulled locally to git-ignored `runs/`), while compact scored CSV/JSON/NPZ summaries are committed under `results/`.
- **Local macOS host (Apple M4 Pro, 12 cores):** Runs statistical aggregation (`bench/stats.py`), table generation (`scripts/paper_tables.py`), figure rendering (`scripts/paper_figures.py`), `pytest`, `ruff`, and manuscript compilation (`make -C docs/manuscripts paper`).

---

## 2. Master matrix: experiments, archived data, figures, and manuscript targets

| ID | Stage & Gate | Scope (datasets x methods x seeds) | Archived output in `results/` | Generated PDF figure(s) (`figures/`) | Manuscript table(s) & sections |
|---|---|---|---|---|---|
| **E0** | Stage 0 (Pre-flight) | Harness patches, 16-method Docker verification, dataset cache (`71` + `pilot` + `32 held-out`) | `results/phase0/data_manifest.csv` | None | `08-protocol.tex`, `99-appendix.tex` (`\ref{app:repro}`) |
| **E1** | Phase 1 (Gate 1) | `DEV10` + `PILOT` (18 unique sets) x 4 methods (`meridian07`, `anchormap`, `tsne`, `dreams`) x 3 seeds = 216 runs | `results/phase1/gate1_replication.csv` | None (verification table) | `09-published.tex` (v0.7 replication note), `99-appendix.tex` |
| **E2** | Phase 2 (Gate 2) | 12 `PILOT` sets x 16 LIMUNE arms x 3 seeds = 576 runs | `results/phase2/pilot_arms.csv` | Integrated into `fig_ablations.pdf` | `08-protocol.tex` (confirms frozen defaults before Phase 3) |
| **E3** | Phase 3 (Gate 3) | **71 dev datasets** x **16 methods** x **5 seeds** = 5,680 runs | `results/phase3_dev/scores_per_seed.csv`, `scores_mean.csv`, `mean_ranks.csv`, `bootstrap_ranks.csv`, `friedman_nemenyi.csv`, `pairwise.csv`, `gallery_maps.npz` | `fig_bench_cd.pdf`, `fig_gallery.pdf` | `11-benchmarks.tex` (`tab:bench-dev`, `\ref{fig:bench-cd}`, `\ref{fig:gallery}`), `99-appendix.tex` (`tab:app-dev71`) |
| **E4** | Phase 3 (Gate 3) | **71 dev datasets** x **16 LIMUNE ablation arms** (incl. $\lambda$ path) x **5 seeds** = 5,680 LIMUNE fits | `results/phase3_dev/ablations_mean.csv`, `lambda_pareto71.csv` | `fig_ablations.pdf` | `11-benchmarks.tex` (`tab:ablations`, `\ref{fig:ablations}`) |
| **E5** | Phase 4 (Gate 4) | **32 held-out datasets** x **16 methods** x **5 seeds** = 2,560 runs (one shot after Gate 3 freeze) | `results/phase4_heldout/scores_per_seed.csv`, `scores_mean.csv`, `primary_criteria.csv`, `overfitting_gap.csv` | `fig_heldout_audit.pdf` | `00-abstract.tex`, `01-introduction.tex`, `11-benchmarks.tex` (`tab:bench-primary`, `\ref{fig:heldout-audit}`), `99-appendix.tex` (`tab:app-heldout`) |
| **E6** | Phase 4 (Secondary) | **50-case unrolling battery** (26 sheets x 3 seeds + 24 controls x 1 seed) x 5 methods (`LIMUNE auto`, `geodesic`, `ambient`, `MERIDIAN 0.7`, `AnchorMap`) = 510 runs | `results/phase4_secondary/unroll50.csv` | Panel (a) of `fig_secondary_audits.pdf` | `11-benchmarks.tex` (`tab:unroll50`), `12-discussion.tex` |
| **E7** | Phase 4 (Secondary) | **Atlas novelty & OOS placement:** (i) 6 multi-class atlases x 8 class-pair holdout splits x (`LIMUNE` pooled/Mondrian, `MERIDIAN 0.7`, `15-NN`); (ii) 12 core sets x 5 seeds 90/10 `transform()` vs full refit | `results/phase4_secondary/atlas_novelty.csv`, `atlas_fdr_curve.csv`, `oos_displacement.csv` | Panels (b, c) of `fig_secondary_audits.pdf` | `11-benchmarks.tex` (`tab:novelty-oos`), `12-discussion.tex` |
| **E8** | Phase 4 (Secondary) | **8-seed Procrustes stability:** 12 core datasets x 6 methods (`LIMUNE`, `MERIDIAN 0.7`, `AnchorMap`, `DREAMS`, `t-SNE`, `UMAP`) x 8 seeds (`0..7`) | `results/phase4_secondary/procrustes8.csv` | Panel (d) of `fig_secondary_audits.pdf` | `11-benchmarks.tex` (`\ref{fig:secondary-audits}`) |
| **E9** | Phase 4 (Secondary) | **Mega-scale ($10^5$ to $10^7$) on 1xA10 + 8-core CPU races:** `branch`, `nested`, `sheet`, `normal` ($10^5..10^7$) + `covtype` ($5.81\times 10^5$) on `a10x1`; 8-core CPU races on `mammoth`, `immune`, `mnistpca` | `results/phase4_secondary/scaling_a10.csv`, `cpu_races.csv`, `core13_meridian_protocol.csv` | `fig_scaling.pdf` | `11-benchmarks.tex` (`tab:scaling`, `\ref{fig:scaling}`), `99-appendix.tex` (`tab:core13`) |

---

## 3. Stage 0: pre-flight harness, container, and dataset engineering (`E0`)

An audit of `bench/` and `src/limune/` identified five concrete prerequisites to complete before launching GPU queues so that every method, metric, and dataset runs cleanly without mid-experiment intervention.

### 3.1 Harness and Docker prerequisites (H1 to H5)

1. **H1. Fix `bench/anchormap/prep_embed.py` data path and embedding build deps.**
   - *Issue:* Line 25 of `bench/anchormap/prep_embed.py` sets `ROOT = dirname(dirname(__file__)) / 'data'`, which resolves to `bench/data/` instead of repo-level `data/` (`LIMUNE_DATA`).
   - *Fix:* Patch line 25 to match `bench/anchormap/data.py` (`os.environ.get('LIMUNE_DATA') or <repo>/data`) with a `# LIMUNE:` comment, record in `THIRD_PARTY_NOTICES.md`, and add `torchvision huggingface_hub pyarrow` to `INSTALL_EMBED=1` in `Dockerfile`.
2. **H2. Full 16-method container coverage (`ncvisplus`, `cuml_umap`, `cuml_tsne`, `torchdr_umap`).**
   - *Issue:* `Dockerfile` currently installs 12 of the 15 baselines (`anchormap`, `meridian07`, `tsne`, `dreams`, `umap`, `pacmap`, `localmap`, `trimap`, `phate`, `umato`, `pca`); `ncvisplus` (`SeanPedersen/ncvis-plus@e2d6af1`, rank #3 in AnchorMap's table) was omitted from `scripts/install_baselines.sh`, and `cuml_umap`, `cuml_tsne`, and `torchdr_umap` require RAPIDS `cuml-cu12` / `torchdr==0.5` in an isolated Python environment so RAPIDS' NumPy pin does not clash with `anchormap`/`meridian-embed`.
   - *Fix:*
     - Add `pip install "git+https://github.com/SeanPedersen/ncvis-plus@e2d6af1"` (plus `cmake` in `apt-get`) to `Dockerfile` so 13 methods (including `limune`, `meridian07`, `anchormap`, `ncvisplus`, `dreams`, `tsne`) run in `limune-gpu:latest`.
     - Add `Dockerfile.gpu_ext` (based on `rapidsai/base:24.10-cuda12.5-py3.11` + `pip install torchdr==0.5`) and `scripts/run_gpu_ext.py` saving `runs/<data>_{cuml_umap,cuml_tsne,torchdr_umap}_s<seed>.npy` and wall-clock JSON timings, supported via `scripts/remote_gpu.sh build-ext <host>` and `queue-ext`.
3. **H3. Unified 8-score suite scorer (`scripts/score_suite.py`) and multi-seed `bench/stats.py`.**
   - *Issue:* `score_final.py` computes 6 ranked metrics (`lcmc_raw`, `trust`, `knn10`, `spearman`, `demap`, `centroid_spearman`) plus `ari`; `score_tc.py` computes `cont` in a separate file `runs/tc10.csv`; neither writes the 8th protocol score (`rnx_auc`, weights $1/K$ over all $K$, primary criterion P1).
   - *Fix:* Create `scripts/score_suite.py` that (i) runs/merges `score_final.py` and `score_tc.py`, (ii) evaluates exact `_rnx_auc` on the same deterministic `Side` 10k subsamples (`seed in {0, 1}` when $N > 10{,}000$, `seed = 0` otherwise) for every saved `.npy` embedding, and (iii) writes `scores_per_seed.csv` and seed-averaged `scores_mean.csv`. Extend `bench/stats.py` to output `rnx_auc` ranks, paired 5-seed non-inferiority bootstrap CIs for `(P2)` and `(P3)`, Bayesian signed-rank posteriors with `ROPE = 0.005` for `(P1)`, and dev-vs-held-out rank gap CIs.
4. **H4. Reproducible automated dataset preparation (`scripts/fetch_manual_data.py`).**
   - Automate downloading and checksum-verifying the static files required by `datasets71.txt` and `PILOT`:
     - `data/mammoth_3d.json` (PAIR `Understanding UMAP` 10k 3-D point cloud).
     - `data/pbmc3k_processed.h5ad` (Scanpy reference PBMC 2,638 x 50 PCA + Louvain cell types).
     - `data/raw/coil-20-proc.zip` (Columbia CAVE COIL-20 processed images).
     - `data/CIFAR10-resnet50.npy` (verify official URL or deterministic torchvision ResNet-50 feature extraction checked against AnchorMap's PCA baseline score on `cifar10`).
     - Single-cell atlases (`pancreas.h5ad`, `hydra.h5ad`, `immune.h5ad`, `heart.h5ad`): scripted download from their public CellxGene / Figshare / GEO repositories with standardised 50-component PCA in `obsm["X_pca"]` and cell-type annotations in `obs["cell_type"]`, logging exact row/class counts in `results/phase0/data_manifest.csv`.
5. **H5. Pre-registered Held-Out Dataset Suite (`bench/datasets_heldout.txt` and `bench/heldout_data.py`, 32 datasets).**
   - Before Gate 3 closes (and before **any** method is run on held-out data), commit `bench/datasets_heldout.txt` containing **32 datasets strictly disjoint from `datasets71.txt`**, balanced across four categories:
     1. *Single-cell and spatial omics (8 sets, 50-D PCA + cell-type labels):* `pancreas`, `hydra`, `immune`, `heart` (MERIDIAN's 4 biological atlases, none of which are in `datasets71.txt`), plus `tabulamuris` (Tabula Muris FACS), `hlca` (Human Lung Cell Atlas core subset, 50k), `allenbrain` (Allen Mouse Motor Cortex snRNA-seq, 40k), `macosko` (mouse retina, 44.8k).
     2. *Pretrained foundation-model embeddings (8 sets):* `jinaclip` (multimodal image-text embeddings), `bgearxiv` (arXiv abstracts, BGE-base-en-v1.5, 768-D), `e5pubmed` (PubMed RCT sentences, E5-base, 768-D), `nomicwiki` (Wikipedia topic articles, Nomic-Embed, 768-D), `esm2prot` (Swiss-Prot protein families, ESM-2 650M mean representations, 1280-D), `cifar100clip` (CIFAR-100 test+train CLIP ViT-L/14, 768-D, disjoint encoder from dev `dino_cifar100`), `eurosatdino` (EuroSAT satellite imagery, DINOv2-base, 768-D), `speechwav2vec` (Speech Commands v2, Wav2Vec2, 768-D).
     3. *Tabular, physical, and sensor benchmarks not in the 71 (10 sets, OpenML/UCI):* `miniboone` (particle physics, 50k subsample x 50), `higgs50k` (50k x 28), `drybean` (13,611 x 16, 7 classes), `ricecammeo` (3,810 x 7), `htru2` (pulsar candidates, 17,898 x 8), `avila` (medieval script layout, 20,867 x 10, 12 classes), `anuran` (frog calls MFCCs, 7,195 x 22), `musk2` (6,598 x 166), ` crowdsource` (satellite land cover, 10,845 x 28), `phoneme` (5,404 x 5).
     4. *Synthetic manifolds with analytical intrinsic geometry (6 sets):* `merroll` (15k Swiss roll, noise 0.05), `swissrollhole` (15k Swiss roll with rectangular hole), `twinpeaks` (12k 2-D height sheet), `severedsphere` (12k punctured sphere), `helicoid12k` (12k 2-D minimal surface in 3-D), `branching30k` (MERIDIAN's 12-branch geometrically imbalanced trajectory in 48-D).
   - *Note on `PILOT` overlap:* `merroll`, `pancreas`, `hydra`, `immune`, and `heart` appear in `PILOT`. To preserve strict separation between tuning and held-out testing, Phase 2 pilot decisions use **only** the dev-overlapping / synthetic pilot sets (`merscurve`, `mammoth`, `mertree`, `digits`, `mnistpca`, `fmnistpca`, `pbmc3k`, `kmnistpca`), reserving `pancreas`, `hydra`, `immune`, and `heart` exclusively for the held-out suite and novelty audit! Update `PILOT` in `bench/extra_data.py` accordingly before Phase 2 runs.

---

## 4. Step-by-step experimental execution plan (Phases 1 to 4)

### Phase 1 (`E1`): Harness verification and baseline replication (Gate 1)
1. Build images on `a10x4-1` and `a10x4-2`:
   ```bash
   scripts/remote_gpu.sh build a10x4-1 --with-embed
   scripts/remote_gpu.sh build a10x4-2
   ```
2. Populate and verify the 71-dataset dev cache and 8 dev-safe pilot sets on `a10x4-1`, then mirror `data/` to `a10x4-2`.
3. Run `jobs/phase1_baselines.txt` (`meridian07`, `anchormap`, `tsne`, `dreams` x 3 seeds `0, 1, 2` on `DEV10` + 8 pilot sets = 216 jobs, ~25 minutes across 8 A10 GPUs).
4. Score with `scripts/score_suite.py` and `scripts/pilot.py score`; archive `results/phase1/gate1_replication.csv`.
5. **Gate 1 verification:**
   - Check `anchormap` on `DEV10` against `bench/anchormap/results/scores.csv` (target agreement within $\pm 0.01$ on mean LCMC and Spearman).
   - Check `meridian07` on `merroll`, `merscurve`, `mammoth`, `mnistpca`, `fmnistpca` against MERIDIAN v0.7's README numbers (within $\pm 0.01$). Record exact deltas before proceeding.

### Phase 2 (`E2`): LIMUNE pilot and hyperparameter check (Gate 2)
1. Run `jobs/phase2_pilot.txt` across the 8 dev-safe pilot datasets x 16 LIMUNE arms (`default`, `lam0`, `lam0.3`, `lam3`, `lognormal`, `geodesic`, `diffusion`, `auto`, `sqrtscale`, `single30`, `sea`, `ee12`, `pcainit`, `nu0.5`, `lm256`, `noprecond`) x 3 seeds = 384 jobs (~30 minutes across 8 A10 GPUs).
2. Archive `results/phase2/pilot_arms.csv`.
3. **Gate 2 verification (go/no-go):**
   - Confirm `default` Pareto-dominates `DREAMS` on mean 15-NN recall and mean global Spearman.
   - Check whether any pre-registered structural question (`max_scale="n/4"` vs `"sqrt"`, `gauss` vs `lognormal`, `ea` vs `sea`) contradicts the current default; record decision in `docs/dev/PLANS_03.md` §8 log.

### Phase 3 (`E3` & `E4`): Full 71-dataset development suite and ablations (Gate 3)
1. **Generate Phase 3 job queues (`scripts/make_jobs.py --phase 3`):**
   - `jobs/phase3_dev_main.txt`: 71 datasets x 13 main-container methods x 5 seeds (`0..4`) = 4,615 jobs.
   - `jobs/phase3_dev_gpu_ext.txt`: 71 datasets x 3 RAPIDS/TorchDR methods (`cuml_umap`, `cuml_tsne`, `torchdr_umap`) x 5 seeds = 1,065 jobs.
   - `jobs/phase3_dev_ablations.txt`: 71 datasets x 16 LIMUNE arms (`default` reused from `E3`, plus 15 leave-one-out arms including $\lambda \in \{0, 0.1, 0.3, 3, 10\}$, `lognormal`, `geodesic`, `diffusion`, `auto`, `sqrtscale`, `single30`, `sea`, `ee12`, `pcainit`, `nu0.5`, `lm256`, `noprecond`) x 5 seeds = 5,325 jobs.
2. **Execute across `a10x4-1` and `a10x4-2` (sharded odd/even job lines or split dataset lists so each node operates on local SSD without NFS needed):**
   - Estimated wall-clock across 8 A10 GPUs: ~6 to 9 hours for `E3` (dominated by CPU-bound `phate`, `umato`, `trimap`, and `openTSNE` on the 50k–131k sets; enforce a 3,600 s per-job timeout matching `competitors.sh`) and ~3 hours for `E4` (GPU LIMUNE fits average 2 to 15 s each).
3. **Score and archive:**
   - Run `scripts/score_suite.py --data 71` on the GPU nodes (fast GPU kNN + Dijkstra DEMaP + `_rnx_auc`), pull scored CSVs, and run `bench/stats.py` to produce `results/phase3_dev/{scores_per_seed,scores_mean,mean_ranks,bootstrap_ranks,friedman_nemenyi,pairwise,ablations_mean,lambda_pareto71}.csv`.
   - Export compressed 2-D coordinates (subsampled to $\le 15{,}000$ points per panel for vector/rasterised PDF plotting) for the gallery datasets into `results/phase3_dev/gallery_maps.npz`.
4. **Gate 3 freeze (mandatory pre-registration lock):**
   - Freeze all LIMUNE default hyperparameters (`src/limune/model.py`).
   - Verify `bench/datasets_heldout.txt` (32 datasets, zero overlap with `datasets71.txt`) and `bench/heldout_data.py` cache cleanly on `a10x4-1`.
   - Commit and push a signed git tag `gate3-freeze` to `github.com/osolari/LIMUNE` **before launching `E5`**.

### Phase 4 (`E5` to `E9`): Held-out suite, secondary audits, and mega-scale A10 benchmark (Gate 4)

#### `E5`: Held-out suite (one shot, zero tuning)
1. Run `jobs/phase4_heldout_main.txt` and `jobs/phase4_heldout_gpu_ext.txt`: 32 held-out datasets x 16 methods x 5 seeds (`0..4`) = 2,560 jobs (~3.5 to 5 hours across 8 A10 GPUs).
2. Score with `scripts/score_suite.py --datasets bench/datasets_heldout.txt` and compute:
   - `(P1)` Bayesian signed-rank posterior $(P(\text{LIMUNE better}), P(\text{ROPE}), P(\text{other better}))$ on held-out 5-seed mean $\mathrm{R}_{NX}$ AUC with $\text{ROPE} = \pm 0.005$ against `meridian07` and `anchormap`.
   - `(P2)` Paired difference `LIMUNE - meridian07` on held-out `LCMC@10` with 95% percentile bootstrap CI (2,000 dataset resamples) tested against the $-0.005$ margin.
   - `(P3)` Paired difference `LIMUNE - anchormap` on the mean of `{spearman, demap, centroid_spearman}` with 95% bootstrap CI tested against the $-0.01$ margin.
   - `(P4)` Held-out overall mean rank, 95% bootstrap CI, Friedman $p$-value, and Nemenyi CD.
   - **Overfitting audit:** For all 16 methods, $\Delta\text{rank}_m = \text{rank}_{\mathrm{heldout}}(m) - \text{rank}_{\mathrm{dev}}(m)$ with paired bootstrap 95% CI.
3. Archive in `results/phase4_heldout/`.

#### `E6`: 50-case unrolling battery (`scripts/exp_unroll_battery.py`)
1. Wrap `bench/meridian/unroll_battery.py` (`--extended`: 26 developable sheets across aspect ratios, widths, turns, holes, noise levels, 50-D rotations, `s_curve`, `roll+blobs`, `roll+blobs50d`, `two_rolls+blobs` + 24 non-sheet controls).
2. Run 5 methods on one A10 GPU: `LIMUNE(target="auto")`, `LIMUNE(target="geodesic")`, `LIMUNE(target="ambient")`, `MERIDIAN 0.7`, and `AnchorMap` (3 seeds `0, 1, 2` on the 26 sheet cases; seed 0 on the 24 controls = 510 fits, ~25 minutes on 4 GPUs).
3. Record for sheets: `chosen_target` (for `LIMUNE auto`) or `alpha_geo_` (for `MERIDIAN 0.7`), `t_sp`, `sheet_r2`, `knn_purity`, `pass` (`t_sp >= TARGET.get(case, 0.95)`); for controls: whether `LIMUNE auto` selected `ambient` (vs `geodesic`/`diffusion`) and held-out/global $\mathrm{R}_{NX}$ AUC change. Archive in `results/phase4_secondary/unroll50.csv`.

#### `E7`: Multi-atlas conformal novelty, FDR calibration, and out-of-sample placement (`scripts/exp_novelty_oos.py`)
1. **Novelty & realised FDR across 6 multi-class atlases** (`pancreas`, `hydra`, `immune`, `heart`, `llm_banking77`, `fmnistpca`):
   - Use `bench/meridian/novelty_splits.py::splits` (8 class-pair holdout splits per dataset = 48 splits).
   - Compare: (i) `LIMUNE` pooled conformal $p$-values + Benjamini-Hochberg (`q in {0.05, 0.10, 0.15, 0.20}`), (ii) `LIMUNE` stratified Mondrian class-conditional $p$-values + BH and Benjamini-Yekutieli, (iii) `MERIDIAN 0.7` `transform_with_diagnostics()["novelty"]` (both AUROC and naive threshold `novelty > 1 - q` to test whether its score is calibrated), and (iv) plain `15-NN` distance AUROC.
   - Archive `results/phase4_secondary/atlas_novelty.csv` and `atlas_fdr_curve.csv`.
2. **Out-of-sample placement vs full refit** (12 core datasets: `digits`, `mammoth`, `merroll`, `merscurve`, `mertree`, `mnistpca`, `fmnistpca`, `pbmc3k`, `llm_news20`, `dino_cifar100`, `pancreas`, `immune`, 5 random 90/10 splits each):
   - Fit `LIMUNE` (and `MERIDIAN 0.7` for comparison) on 90%, place the 10% held-out points via `transform()`, and also fit a full 100% model from the aligned initialisation.
   - Report: held-out cross-$\mathrm{R}_{NX}$ AUC ($K \le 32$ and all $K$), 15-NN recall against the reference, `transform()` runtime per 1,000 queries, and Procrustes-aligned RMS displacement $\|Y_{\mathrm{placed}} - Y_{\mathrm{refit}}^{(10\%)}\|_{\mathrm{RMS}} / \mathrm{RMS}(Y_{\mathrm{ref}})$. Archive `results/phase4_secondary/oos_displacement.csv`.

#### `E8`: 8-seed Procrustes $R^2$ stability (`scripts/exp_stability.py`)
1. On the same 12 core datasets, run seeds `0..7` (reusing `0..4` from `E3`/`E5` and running `5, 6, 7`) for `LIMUNE`, `MERIDIAN 0.7`, `AnchorMap`, `DREAMS`, `t-SNE`, and `UMAP`.
2. Compute all $\binom{8}{2} = 28$ pairwise Procrustes $R^2$ scores (`bench/meridian/metrics.py::procrustes_r2`, allowing reflection + orthogonal rotation + isotropic scale) per `(dataset, method)`. Archive `results/phase4_secondary/procrustes8.csv`.

#### `E9`: Mega-scale ($10^5$ to $10^7$) on one A10 GPU and 8-core CPU races (`scripts/exp_scaling.py`)
1. **Required Phase 4 mega-scale engineering in `src/limune/` (preserves the exact objective $\mathcal{L}(Y)$):**
   - *Double-blocked exact kNN (`src/limune/knn.py`):* Tile over `ref_block = 262_144` whenever `n_ref > 262_144` so exact kNN never allocates more than 2 GB VRAM.
   - *Optional pure-PyTorch GPU IVF-Flat kNN (`knn_method: str = "auto"` in `LIMUNE`, `src/limune/knn.py`):* Exact up to $N = 250{,}000$ (so **every** dev and held-out benchmark run in `E1`–`E8` uses 100% exact kNN); above $N = 250{,}000$, train $C = \min(4096, 2\lceil\sqrt{N}\rceil)$ k-means centroids on a 65,536-point subsample (15 Lloyd iterations on GPU) and probe the nearest `nprobe = 24` inverted lists in blocked `float32` GEMMs (~98%+ 32-NN recall at $N = 10^7$ in $< 20$ s on one A10, zero FAISS-GPU binary dependency).
   - *Compact undirected edge storage & chunked GPU attraction (`src/limune/affinities.py`, `src/limune/model.py`):* Store merged undirected edges ($i < j$) with `int32` node indices and `float32` weights (`12 bytes` per undirected edge instead of `40+ bytes` for bidirectional `int64`), and when `nnz_undir > 40_000_000` ($N \gtrsim 2\times 10^6$), keep `(ei, ej, P_undir)` in pinned host RAM and stream 16M-edge chunks to GPU during `_attract`, keeping peak VRAM below **14 GB on a 24 GB A10 even at $N = 10^7$** while evaluating the exact gradient of $\mathcal{L}(Y)$!
   - Add unit tests verifying IVF kNN recall $> 0.96$ against exact kNN and verifying chunked undirected `_attract` matches dense `_attract` to float32 machine precision ($< 10^{-6}$).
2. **Single-A10 GPU scaling run (on isolated `a10x1`, 1x A10 24 GB):**
   - Datasets (`bench/meridian/scaling.py`): `branch`, `nested`, `sheet`, `normal` at $N \in \{10^5, 3\times 10^5, 10^6, 3\times 10^6, 10^7\}$ ($D = 48$) plus real `covtype` ($N = 581{,}012, D = 10$).
   - Methods: `LIMUNE`, `MERIDIAN 0.7`, and `AnchorMap` (recording exact `OOM` cutoff where a competitor exceeds 24 GB VRAM).
   - Record: `fit_seconds`, `peak_vram_gb` (`torch.cuda.max_memory_allocated`), `knn15_recall` (exact `float64` 3,000-probe full-$N$ search via `scaling.py::evaluate`), `global_spearman` (50k pairs), and `canvas_occupancy`. Archive `results/phase4_secondary/scaling_a10.csv`.
3. **Warmed 8-core CPU races:**
   - Extend `bench/meridian/cpu_timing.py` (`--threads 8 --repeats 3`, alternating order after 10k warmup) to compare `LIMUNE(device="cpu")`, `MERIDIAN 0.7(device="cpu")`, `AnchorMap(device="cpu")`, `openTSNE(n_jobs=8)`, and `UMAP(n_jobs=8)` on `mammoth` (10k x 3), `immune` (~33k x 50), and `mnistpca` (70k x 50). Archive `results/phase4_secondary/cpu_races.csv`.
4. **MERIDIAN Table 1 like-for-like 13-dataset table:**
   - Score 5-seed embeddings of `LIMUNE`, `MERIDIAN 0.7`, `AnchorMap`, `DREAMS`, `t-SNE`, and `UMAP` on MERIDIAN's core datasets under MERIDIAN's own 3,000-probe 15-NN / 50k-pair scorer (`bench/meridian/metrics.py`). Archive `results/phase4_secondary/core13_meridian_protocol.csv`.

---

## 5. Complete figure and table specification (Phase 5)

All figures are rendered by `scripts/paper_figures.py` at `WIDTH = 6.0` in (SAIM single-column measure), full black box spines (`axes.linewidth = 0.8`), `pdf.fonttype = 42`, font sizes `9 / 8 / 7 pt`, and fixed method colours (`LIMUNE` `steelblue`, `MERIDIAN` `crimson`, `AnchorMap` `goldenrod`, `t-SNE` `forestgreen`, `UMAP` `black`, other methods `#8C8C8C`).

### 5.1 Complete list of 11 manuscript figures

| Fig # | File (`figures/`) | Section | Panel-by-panel specification | Status |
|---|---|---|---|---|
| **1** | `fig_published_ranks.pdf` | §9 (`09-published.tex`) | 15-method overall mean rank + 95% bootstrap CIs + Nemenyi CD bar on AnchorMap's published 71-dataset CSV. | **Done** (`\ExternalTag`) |
| **2** | `fig_fft.pdf` | §10.2 (`10-controlled.tex`) | (a) Field $F$ rel. $L_2$ error vs $G$; (b) Normaliser $Z$ rel. error vs $G$ ($\nu \in \{0.5, 1, 2\}$); (c) Single-thread evaluation time vs $N$. | **Done** (`\MeasuredTag`) |
| **3** | `fig_roll.pdf` | §10.3 (`10b-roll.tex`) | (a) 3-D Swiss roll; (b) Ambient folded; (c) Commute-time diffusion; (d) Geodesic without preconditioner; (e) Geodesic with Jacobi preconditioner. | **Done** (`\MeasuredTag`) |
| **4** | `fig_digits.pdf` | §10.4 (`10-controlled.tex`) | (a) $\lambda$ path (`0..10`) 10-NN recall vs Spearman + SEA, log-normal, single-scale, t-SNE, PCA; (b) $\mathrm{R}_{NX}$ AUC vs $\lambda$; (c-e) Embeddings at $\lambda \in \{0, 1, 10\}$. | **Done** (`\MeasuredTag`) |
| **5** | `fig_novelty.pdf` | §10.6 (`10-controlled.tex`) | (a) Realised FPR vs nominal $\alpha$ on known digits (pooled vs stratified Mondrian); (b) Power on unseen digits 8 & 9 over 20 splits. | **Done** (`\MeasuredTag`) |
| **6** | `fig_bench_cd.pdf` | §11.1 (`11-benchmarks.tex`) | **(a)** 16-method overall 7-metric mean rank + 95% bootstrap CI + Nemenyi CD on the 71-dataset dev suite (5 seeds); **(b)** 16-method all-scale $\mathrm{R}_{NX}$ AUC rank + 95% bootstrap CI + Nemenyi CD; **(c)** Local (`LCMC@10`) vs Global (`Mean of Spearman, DEMaP, Centroid`) 71-dataset Pareto scatter for all 16 methods with LIMUNE's 71-dataset $\lambda \in \{0, 0.1, 0.3, 1, 3, 10\}$ trajectory overlaid. | **To generate (`E3`, `E4`)** |
| **7** | `fig_gallery.pdf` | §11.1 (`11-benchmarks.tex`) | **5x5 embedding gallery + paired shift panel (height 7.4 in):** Rows: `merroll` (15k), `mammoth` (10k), `mertree` (30k), `immune` (held-out scRNA-seq atlas), `llm_agnews` (30k LLM embeddings). Columns: `t-SNE`, `UMAP`, `AnchorMap`, `MERIDIAN 0.7`, `LIMUNE` (each subtitle showing `LCMC@10 / Spearman / R_NX`). Bottom panel **(f)**: per-dataset shift vectors $(\Delta\text{LCMC@10}, \Delta\text{Global})$ from `MERIDIAN 0.7` to `LIMUNE` across all 71 dev sets (filled steelblue markers) and 32 held-out sets (open markers) with mean shift crosshairs. | **To generate (`E3`, `E5`)** |
| **8** | `fig_heldout_audit.pdf` | §11.2 (`11-benchmarks.tex`) | **(a)** Primary criteria `(P1)` stacked Bayesian signed-rank posterior bars (`LIMUNE better` / `ROPE` / `Competitor better`) on held-out $\mathrm{R}_{NX}$ AUC vs `MERIDIAN 0.7` and `AnchorMap`; **(b)** Forest plot of paired differences and 95% CIs for `(P2)` `LCMC@10` vs `-0.005` margin and `(P3)` `Global mean` vs `-0.01` margin; **(c)** Overfitting audit: dev mean rank vs held-out mean rank (diagonal = zero generalisation gap) and horizontal bars of $\text{rank}_{\mathrm{heldout}} - \text{rank}_{\mathrm{dev}}$ with 95% bootstrap CIs for all 16 methods. | **To generate (`E5`)** |
| **9** | `fig_ablations.pdf` | §11.3 (`11-benchmarks.tex`) | **Leave-one-out ablation matrix + paired deltas (71 dev datasets, 5 seeds):** Left: colour-coded signed difference tile table ($\Delta$ from `LIMUNE default`) across all 15 single-change arms x 7 metrics (`LCMC@10`, `10-NN`, `Spearman`, `DEMaP`, `Centroid`, `R_NX AUC`, `Overall Rank`) with bold entries where paired 95% bootstrap CI excludes 0; Right: paired per-dataset $\Delta\mathrm{R}_{NX}$ AUC box/strip distributions for the 6 headline design choices (`single30`, `lam=0`, `lognormal`, `sea`, `target=auto`, `no preconditioner`). | **To generate (`E4`)** |
| **10** | `fig_secondary_audits.pdf` | §11.3 (`11-benchmarks.tex`) | **2x2 secondary audit panel:** **(a)** 50-case unrolling battery: sheet $t$-Spearman distribution across 26 sheets + pass counts on 26 sheets and 24 controls (`LIMUNE auto` vs `LIMUNE geodesic` vs `MERIDIAN 0.7` vs `AnchorMap`); **(b)** Multi-atlas class-holdout novelty: realised FDP vs nominal $q \in [0.02, 0.25]$ (dashed $y=q$ validity line) and AUROC bars across 6 atlases (`LIMUNE` BH/BY vs `MERIDIAN 0.7`); **(c)** Out-of-sample `transform()` cross-$\mathrm{R}_{NX}$ retention and relative displacement vs full refit across 12 datasets; **(d)** 8-seed pairwise Procrustes $R^2$ violin/box plots across 12 datasets for 6 methods. | **To generate (`E6`, `E7`, `E8`)** |
| **11** | `fig_scaling.pdf` | §11.3 (`11-benchmarks.tex`) | **1x3 compute and mega-scale panel:** **(a)** Single-A10 GPU wall-clock fit time vs $N \in [10^5, 10^7]$ on `branching` (`LIMUNE`, `MERIDIAN 0.7`, `AnchorMap` up to OOM); **(b)** Single-A10 peak GPU memory (GB, horizontal 24 GB ceiling line) and exact 15-NN probe recall vs $N \in [10^5, 10^7]$; **(c)** Warmed 8-core CPU fit time (log scale) vs 15-NN label purity on `mammoth` (10k), `immune` (33k), and `mnistpca` (70k). | **To generate (`E9`)** |

*(TikZ architectural diagram `shared/figures/limune-diagrams.tex` in Section 4 remains as the conceptual overview diagram.)*

### 5.2 Complete list of machine-generated LaTeX tables (`scripts/paper_tables.py`)

Create `scripts/paper_tables.py` (invoked by `make tables`) to emit LaTeX fragments under `docs/manuscripts/limune-paper/tables/` directly from `results/` CSVs:
1. `tables/tab_bench_dev.tex` (`\label{tab:bench-dev}`, §11.1): All 16 methods on the 71-dataset dev suite (5 seeds): `LCMC@10`, `10-NN`, `Trust`, `Cont`, `Spearman`, `DEMaP`, `Centroid`, `R_NX AUC`, `Local rank`, `Global rank`, and `Overall rank (95% CI)`.
2. `tables/tab_bench_heldout.tex` (`\label{tab:bench-heldout}` + `\label{tab:bench-primary}`, §11.2): Primary criteria `(P1)`–`(P4)` decision table against `MERIDIAN 0.7` and `AnchorMap`, plus the 16-method held-out summary table and dev-minus-held-out rank gap.
3. `tables/tab_ablations.tex` (`\label{tab:ablations}`, §11.3): 16 LIMUNE arms on the 71-dataset dev suite with paired deltas and bootstrap SEs.
4. `tables/tab_secondary.tex` (`\label{tab:unroll50}`, `\label{tab:novelty-oos}`, `\label{tab:scaling}`, §11.3): Compact summary tables for the 50-case unrolling battery, 6-atlas novelty AUROC & realised FDR at $q=0.1$, and $10^5$–$10^7$ A10 scaling + `covtype`.
5. `tables/tab_app_core13.tex` (`\label{tab:core13}`, Appendix): Like-for-like 5-seed mean $\pm$ s.d. comparison on MERIDIAN's 13 core datasets under MERIDIAN's own Table 1 evaluation protocol.
6. `tables/tab_app_per_dataset.tex` (`\label{tab:app-dev71}`, `\label{tab:app-heldout}`, Appendix): Compact per-dataset $\mathrm{R}_{NX}$ AUC, `LCMC@10`, and `Spearman` tables across all 71 dev sets and all 32 held-out sets for the top 6 methods (`LIMUNE`, `MERIDIAN 0.7`, `AnchorMap`, `NCVis+`, `DREAMS`, `t-SNE`), with full 16-method CSVs archived in `results/`.

---

## 6. Manuscript update checklist (Phase 5)

Once `E1` through `E9` are archived in `results/` and all figures and tables are generated:

1. **`sections/00-abstract.tex` and `sections/01-introduction.tex`:** Replace the pre-benchmark scope note with a concise, exact summary of the held-out primary outcomes `(P1)`–`(P4)`, 71-dataset and 32-dataset rank intervals, conformal FDR validity across multi-class atlases, and single-A10 scaling to $10^7$ points.
2. **`sections/06-algorithm.tex` and `sections/99-appendix.tex` (`tab:settings`):** Document the Phase 4 `knn_method="auto"` rule (exact kNN for $N \le 250{,}000$; blocked GPU IVF-Flat with chunked undirected edge streaming above $250{,}000$).
3. **`sections/08-protocol.tex`:** Switch from `\PlannedTag` future tense to `\MeasuredTag` past tense, referencing the committed `gate3-freeze` tag and the 32-dataset list in `bench/datasets_heldout.txt`.
4. **`sections/09-published.tex`:** Add one sentence cross-referencing the Phase 1 paired rerun of `MERIDIAN 0.7` versus `AnchorMap`.
5. **`sections/11-benchmarks.tex`:** Remove the placeholder `cautionbox` and `\PlannedTag`, `\input` the machine-generated tables from `tables/`, embed `fig_bench_cd.pdf`, `fig_gallery.pdf`, `fig_heldout_audit.pdf`, `fig_ablations.pdf`, `fig_secondary_audits.pdf`, and `fig_scaling.pdf`, and report every pre-registered test without post-hoc spin.
6. **`sections/12-discussion.tex`:** Replace "No comparative benchmark result" with an empirical discussion of where LIMUNE wins, ties (inside the ROPE), or loses (e.g., specific non-convex hole / noisy sheet cases in `E6`, or extreme-$N$ IVF approximation trade-offs in `E9`).
7. **`sections/99-appendix.tex`:** Append the per-dataset tables, the MERIDIAN-protocol 13-dataset table, and the exact `scripts/remote_gpu.sh` + `make` reproduction commands.
8. **Final quality gate:**
   - `pytest` (all unit + scaling + harness tests pass) and `ruff check` clean.
   - Zero `\PlannedTag` occurrences, zero `??` unresolved LaTeX references, zero em-dashes (U+2014 or `---` in prose), and zero overfull boxes $> 3\text{ pt}$ in `docs/manuscripts/build/limune-paper.pdf`.

---

## 7. Execution order and estimated wall-clock budget (8x A10 GPUs + 1x isolated A10)

| Step | Work item | Where it runs | Est. wall-clock |
|---|---|---|---:|
| **1** | Implement Stage 0 harness items (`H1`–`H5`) + Phase 4 IVF/streaming mega-scale path + unit tests | Local Mac | ~2–3 h |
| **2** | Build Docker images (`limune-gpu` + `limune-gpu-ext`) and cache all `71` + `pilot` datasets (`E0`) | `a10x4-1`, `a10x4-2` | ~1.5 h |
| **3** | Run Phase 1 baseline replication (`E1`) and pass **Gate 1** | `a10x4-1`, `a10x4-2` (8 GPUs) | ~0.5 h |
| **4** | Run Phase 2 pilot (`E2`) and pass **Gate 2** | `a10x4-1`, `a10x4-2` (8 GPUs) | ~0.5 h |
| **5** | Run Phase 3 71-dataset dev suite (`E3`, 16 methods x 5 seeds) + 15-arm ablations (`E4`) | `a10x4-1`, `a10x4-2` (8 GPUs) | ~10–13 h |
| **6** | Cache 32 held-out sets, verify zero overlap, tag **`gate3-freeze`** on GitHub (**Gate 3**) | Local Mac + `a10x4-1` | ~1.0 h |
| **7** | Run Phase 4 32-dataset held-out suite (`E5`, 16 methods x 5 seeds, one shot) | `a10x4-1`, `a10x4-2` (8 GPUs) | ~4–5 h |
| **8** | Run Phase 4 secondary audits (`E6` 50-case unroll, `E7` atlas novelty/OOS, `E8` 8-seed stability) | `a10x4-1`, `a10x4-2` (8 GPUs) | ~2.5 h |
| **9** | Run Phase 4 single-A10 scaling $10^5..10^7$ & 8-core CPU races (`E9`) | Isolated `a10x1` | ~2.5 h |
| **10** | Implement `paper_tables.py` & new figure functions in `paper_figures.py`, update TeX, compile PDF | Local Mac | ~2–3 h |
| **Total** | **End-to-end completion (all experiments, plots, tables, and compiled manuscript)** | **Local + 9 A10 GPUs** | **~27–32 h** |
