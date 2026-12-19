# PLANS_01: Phases 1 and 2 (harness, baselines, reference implementation, pilot)

Status, 16 Dec 2026. Everything below "Done" was built and run on a 2-core CPU in the cloud workspace with small inputs; nothing has run on the A10 nodes yet. Numbers marked *smoke test* are single-seed checks that the code does what it should, not results.

---

## 1. Done

### 1.1 Repository and harness

- Repo scaffold after xgpo's conventions (`CLAUDE.md`, MIT `LICENSE`, `pyproject.toml`, `Makefile`).
- Vendored AnchorMap's `bench/` (BSD-3) as `bench/anchormap/` and MERIDIAN's `benchmarks/` (MIT) as `bench/meridian/`, with every change listed in `THIRD_PARTY_NOTICES.md` and marked `LIMUNE:` in the source.
- `bench/extra_data.py`: MERIDIAN's core sets that are not in the 71 (`merroll`, `merscurve`, `mertree`, `mnistpca`, `fmnistpca`, `kmnistpca`, and loaders for `pancreas`, `hydra`, `immune`, `heart` from local `.h5ad` files), registered into AnchorMap's `LOADERS` so `run.py` and `score_final.py` handle them.
- `bench/anchormap/run.py` gains methods `limune` and `meridian07` (refuses to run unless meridian-embed 0.7.x is installed).
- `scripts/`: `fetch_data.py` (cache plus a report of manual downloads), `make_jobs.py`, `run_queue.py` (one GPU per slot, atomic claims so two nodes can share one jobs file), `pilot.py` (fit and score with MERIDIAN's protocol plus R_NX AUC), `install_baselines.sh`.

### 1.2 Ranks on AnchorMap's published scores (recorded run)

`bench/stats.py` reproduces `ranks71.py` exactly (maximum difference 0.0 on local, global and overall mean rank) and adds uncertainty and tests. Output archived in `results/phase1/ranks71_published/`. On AnchorMap's published CSV (15 methods, 71 datasets; the `meridian` rows there are v0.4.0):

| Method | Overall mean rank | 95% bootstrap CI over datasets |
|---|---:|---|
| AnchorMap | 3.972 | 3.698 to 4.273 |
| MERIDIAN 0.4.0 | 4.984 | 4.715 to 5.244 |
| NCVis+ | 5.009 | 4.744 to 5.291 |
| DREAMS | 5.569 | 5.261 to 5.925 |
| t-SNE | 6.251 | 5.909 to 6.593 |

- Friedman tests reject equal ranks for every metric (largest p below 1e-40). Nemenyi critical difference at alpha 0.05: **2.55 ranks** (71 datasets, 15 methods); 2.89 for centroid order (55 labelled sets).
- Per-method CI half-widths are about 0.26 to 0.30 ranks. MERIDIAN v0.7's README lead over AnchorMap is 0.221 ranks; whether that is a real difference needs a paired test on per-dataset v0.7 scores, which do not exist yet (Phase 1 reruns).
- Paired example, AnchorMap vs MERIDIAN 0.4.0: AnchorMap higher on LCMC in 65 of 71 datasets (mean +0.072) and on distance Spearman in 66 of 71 (mean +0.139); MERIDIAN 0.4.0 higher on continuity in 66 of 71, but by less than the 0.01 ROPE (Bayesian signed-rank P(ROPE) = 1.00).
- AnchorMap vs NCVis+ on distance Spearman: AnchorMap's mean is 0.027 higher, yet NCVis+ wins 47 of 71 datasets (Wilcoxon p = 0.26; Bayesian P(NCVis+ better) = 0.78). Means and ranks disagree; the paper should report both.

### 1.3 Reference implementation v0 (`src/limune/`)

| Module | Content |
|---|---|
| `affinities.py` | log-uniform mixture over K_h = 2^h up to N/4; fine scales (K <= 32) on the exact kNN graph (EA or SEA); coarse scales on fixed subsamples of size N k_c / K_h with k_c = 8; optional coarse coordinates (see D5) |
| `repulsion.py` | exact blocked sums (N <= 4096) and 2-D particle-mesh FFT for general nu; exact removal of the interpolated self term; exact sums for points outside the robust box |
| `globalterm.py` | distance likelihood, Gaussian (profile (1/2) log(1 - r^2)) and log-normal (Ramsay); Gauss-Newton curvature for preconditioning; per-point conditional likelihood for `transform` |
| `targets.py` | ambient, graph-geodesic (kNN graph joined by a component MST), diffusion (Haghverdi et al. 2016); landmark MDS initialisation and intrinsic coordinates |
| `novelty.py` | split-conformal p-values, optional class-conditional (Mondrian) mode, Benjamini-Hochberg |
| `model.py` | `LIMUNE` (fit, transform, novelty p-values), `select_target`, `rnx_auc_cross` |
| `anndata.py` | AnnData helper adapted from MERIDIAN |

### 1.4 Tests (`tests/`, 18 tests)

Finite-difference check of the KL gradient for nu in {0.6, 1, 3} (relative error below 1e-5); FFT against exact sums with far outliers; frozen-reference fields; entropic rows hit the target perplexity; the multi-scale P is a symmetric distribution with zero diagonal; SEA converges at perplexity 32; the distance likelihood is scale-invariant and its gradient homogeneous of degree -1 with no radial part; conformal validity (pooled and class-conditional) and power; BH; smoke fits (blobs, lambda = 0, log-normal, nu = 0.7, transform, geodesic and diffusion targets on a Swiss roll, `select_target`, novelty). Status: see §5.

### 1.5 Smoke tests (CPU, seed 0)

FFT repulsion, 5,010 points (8 clusters plus 10 far outliers), grid 1024: relative error in Z 2.1e-4 and in the force field 4.9e-3 (nu = 1); 2.0e-4 and 1.0e-2 (nu = 0.5); 1.2e-3 and 1.5e-2 (nu = 3).

Digits (1,797 x 64), 500 iterations, 10-NN recall and distance Spearman (20,000 random pairs):

| Setting | 10-NN recall | Spearman | 10-NN label purity |
|---|---:|---:|---:|
| lambda = 0 (multi-scale KL only) | 0.555 | 0.550 | 0.979 |
| lambda = 1 (default) | 0.542 | 0.647 | 0.978 |

Swiss roll (MERIDIAN's `roll(3000, 0.05)`), 700 iterations:

| Target | r (landmark distances) | Spearman with roll coordinate | Sheet R^2 | 10-NN recall |
|---|---:|---:|---:|---:|
| ambient | 0.873 | 0.230 | 0.202 | 0.803 |
| geodesic | 0.9998 | 0.9999 | 1.000 | 0.885 |
| true flat sheet (reference) | | 1 | 1 | 0.952 |

Held out (2,700 fitted, 300 placed by `transform`): geodesic target 10-NN recall 0.918 and roll-coordinate Spearman 1.000; ambient 0.763 and 0.231.

---

## 2. Deviations from PLANS_00 (for sign-off at Gate 2)

Each was forced by a failure seen in the smoke tests. D1 to D4 and D7 leave the objective unchanged; D5 and D6 change the model.

- **D1. Fine-scale affinities default to EA, not SEA.** My dual-ascent SEA solver does not converge at perplexity 2 to 4 (max row error about 1 after 2,000 steps on digits; also on a dense 300-point problem), and only slowly at 8 to 32. SEA stays as an option that warns when unconverged. Fix before the SEA-vs-EA ablation: try TorchDR's SNEkhorn implementation, or L-BFGS on the dual; check feasibility of SEA on sparse kNN supports at small perplexity.
- **D2. Initial scale 1 (the kernel width), not openTSNE's 1e-4.** The distance likelihood is scale-invariant, so its gradient grows as 1/scale; from 1e-4 the first steps at learning rate N blew the map up (digits: purity 0.262, r 0.098).
- **D3. Trust region.** No point moves more than 0.1 x the map's RMS radius per iteration (floor 0.1). Numerical safeguard.
- **D4. Jacobi preconditioning of the distance likelihood.** Its curvature per point is about lambda n_i / SS_res, which grows without bound as r approaches 1 (flat sheets). Each point's step is scaled by k_i / (k_i + lambda h_i), with k_i the KL attraction curvature. Without it the geodesic map of the roll is globally right but locally scrambled (held-out 10-NN recall 0.636 before, 0.918 after). This is the step that makes the two-likelihood objective work.
- **D5. Coarse scales measured in the target's geometry.** With an intrinsic target, coarse-scale neighbourhoods computed in ambient space bridge the turns of a roll and fight the global term (geodesic r stayed at 0.11). Coarse kNN now uses diffusion coordinates (diffusion target) or 20-D landmark-MDS coordinates of the geodesic distances (geodesic target); fine scales stay ambient. P therefore depends on the target, a modelling change.
- **D6. Target selection criterion.** Held-out R_NX AUC over K <= 32 only (where ambient and intrinsic neighbourhoods agree), ambient unless another target wins by more than two paired standard errors. The plan's full-range R_NX favours the ambient target by construction. Results: §5.
- **D7. `transform` by damped diagonal Newton** (MERIDIAN's placement also uses damped Newton steps). Gradient steps oscillated when the per-point likelihood was sharp.
- **D8. Diffusion distance added as a third candidate target** (from the CPR-UOT note, §6). Heat-geodesics (Huguet et al. 2023) are not implemented yet; graph geodesics (the DEMaP construction) and diffusion distances stand in.
- **D9. Class-conditional (Mondrian) conformal mode** (also from §6): p = max over classes of the within-class p-value, valid for "x comes from one of the reference classes".
- **D10. Direction of the measurement model made consistent (16 Dec 2026).** The objective's value, (1/2) log(1 - r^2), was already the profile of the targets-on-map regression and is symmetric in r. But `curvature`, `fit_params` and `point_loss_grad` had been written for the reverse regression (map distances on targets), whose profile adds (1/2) log SS_tot(d) and does not identify the map's scale. All three now follow delta = alpha + beta d + eps. This changes the preconditioner and the placement of new points, not the fitted objective. The smoke numbers in §1.5 and §5 predate the fix; the manuscript's controlled experiments (`results/paper/`) were rerun after it.
- **D11. Slope constrained to beta >= 0 (16 Dec 2026).** The unconstrained Gaussian profile depends on r^2, so an anti-correlated map would fit as well as a correlated one. With beta >= 0 the profile is (1/2) log(1 - max(r, 0)^2) and the term is flat for r <= 0. The experiments in `results/paper/` ran before this change; it alters the objective only where r <= 0, and the Swiss roll fits ended with r between 0.87 and 0.9998.

---

## 3. Phase 1 on the A10 nodes (runbook)

1. Environment (one per node): `conda create -n limune python=3.11`, PyTorch for CUDA 12, then `bash scripts/install_baselines.sh`. cuML and TorchDR baselines need separate environments (AnchorMap's `bench/gpu_baselines.py`, not vendored); skipped in Phase 1.
2. Data: `python scripts/fetch_data.py --set all`, then `python bench/anchormap/prep_embed.py` for the text and image-embedding sets. Files to place by hand in `data/` (sources to confirm before download):
   - `mammoth_3d.json` (PAIR, "Understanding UMAP"),
   - `pbmc3k_processed.h5ad` (scanpy's processed PBMC 3k),
   - `raw/coil-20-proc.zip` (Columbia COIL-20),
   - `CIFAR10-resnet50.npy` (AnchorMap's earlier benchmark; source unclear, ask the authors if needed),
   - `pancreas.h5ad`, `hydra.h5ad`, `immune.h5ad`, `heart.h5ad` (MERIDIAN's single-cell sets, as 50-component PCA with a cell-type column; MERIDIAN cites Siebert et al. 2019, Luecken et al. 2022 and Litvinukova et al. 2020 but ships no files or links).
3. Jobs: `python scripts/make_jobs.py`, then on each node `python scripts/run_queue.py --jobs jobs/phase1_baselines.txt --slots <gpus>` (80 jobs: MERIDIAN 0.7.0, AnchorMap, t-SNE and DREAMS on 10 dev sets plus the pilot sets, seeds 0 to 2).
4. Scoring: `python bench/anchormap/score_final.py --data <sets> --methods meridian07 anchormap tsne dreams`, `python bench/anchormap/score_tc.py ...`; `python scripts/pilot.py score --data <set>` for MERIDIAN's protocol.
5. **Gate 1 checks.** (a) Rank reproduction (done, exact). (b) MERIDIAN 0.7.0 on its core sets within 0.01 of its README per-dataset 15-NN recall and global r (MERIDIAN's protocol, `pilot.py score`). (c) AnchorMap on the 10 dev sets within 0.01 of its published per-dataset scores. A failure in (b) or (c) is reported, not tuned away.

## 4. Phase 2 pilot

- `jobs/phase2_pilot.txt`: 12 sets (MERIDIAN's core; the 4 single-cell sets only once their files exist) x 15 arms x 3 seeds = 540 fits. Arms (`scripts/pilot.py`): default; lambda in {0, 0.3, 3}; log-normal; geodesic, diffusion and `auto` targets; K up to sqrt(N); single scale (perplexity 30); SEA; early exaggeration 12; PCA initialisation; nu = 0.5; 256 landmarks.
- Cost: not yet measured. Before the full grid, time `default` on `mnistpca` (70k) on one A10 and extrapolate. Expectation, to be checked: kNN and the attraction over about 40M edges dominate; MERIDIAN's 1 s per 70k fit is not a target for Phase 2.
- **Gate 2 (go/no-go).** Default arm Pareto-dominates DREAMS on the pilot (mean 15-NN recall and mean global Spearman, MERIDIAN's protocol), as PLANS_00 set. The pilot also settles: the K upper limit, Gaussian vs log-normal, the lambda grid for Phase 3, SEA vs EA (after D1's fix), and the deviations in §2.

## 5. Open items and results pending

- Test suite on the final v0 code: 18 passed (CPU, 16 min on 2 shared cores; the smoke fits dominate). Lint: `ruff --select F,E9,I` clean.
- `select_target` (smoke test, 3,000-point subsample or all of digits, 500 iterations), held-out local R_NX AUC (K <= 32) and choice:

  | Data | ambient | geodesic | diffusion | Choice | Geodesic minus ambient (paired SE) |
  |---|---:|---:|---:|---|---|
  | Swiss roll | 0.785 | 0.869 | 0.337 | geodesic | +0.084 (0.010) |
  | 8 Gaussian clusters, 20-D | 0.017 | 0.015 | 0.005 | ambient | -0.003 (0.003) |
  | sphere | 0.767 | 0.761 | 0.764 | ambient | -0.006 (0.006) |
  | digits | 0.606 | 0.601 | 0.531 | ambient | -0.005 (0.012) |

  The rule behaves as intended on these four. The diffusion target places held-out points poorly (0.337 on the roll, where its fitted map unrolls the sheet): its `transform` extension, a neighbour average of diffusion distances, needs a proper Nystrom extension. The 50-case unrolling battery and its 24 non-sheet controls (Phase 3) are the real test of the rule; four cases are not.
- Speed: kernel spectra are rebuilt every iteration; edges are stored as int64 COO; exact kNN is O(N^2 D). Phase 4 work, measured first.
- 3-D embeddings use exact repulsion only (N <= a few thousand).
- `score_tc.py` scores seed 0 only; multi-seed trust and continuity need a patch.
- Heat-geodesic target (D8).

## 6. External input: the CPR-UOT note (Gemini)

The note specifies a count-model variance stabilisation, an anisotropic diffusion metric, log-domain unbalanced optimal transport and Mondrian conformal sets for single-cell reference mapping. It rests on a misreading: it treats MERIDIAN as a reference-mapping and perturbation-transport method, whereas MERIDIAN is a neighbour-embedding visualiser. Its five "failure modes of MERIDIAN" do not describe MERIDIAN. Used here:

- Multiscale diffusion distance (Phi = lambda / (1 - lambda) psi, i.e. diffusion pseudotime) as a candidate global target (D8).
- Class-conditional calibration, but as a valid novelty p-value (max over classes), not the note's prediction-set rule (D9).
- Pearson residuals for raw-count inputs: a possible preprocessing option for single-cell sets in the held-out suite. Not the default: comparability requires the same input representation (50-component PCA) for every method.

Not used: unbalanced transport, barycentric projection, the tri-state classifier, the roadmap and CI gates. Claims in the note that are wrong or unsupported:

- The NB variance-stabilising transform is 2 sqrt(theta) arsinh(sqrt(x / theta)); the note drops the factor 2, so its "Var approximately 1" is about 1/4.
- No VST reaches unit variance at means around 0.01 to 0.1, where most counts are 0; the claimed variance range "for all mu >= 0.1 and all theta" is not attainable at the low end.
- Pearson residuals have unit variance by construction under the fitted model, so that check is not evidence.
- Conformal guarantees cover coverage, not detection power: the targets of 90% abstention on OOD data and 85% flagging of shifted cells cannot be guaranteed.
- Primal-dual gaps of Sinkhorn iterations need not decrease monotonically.
- float64 underflow of exp(-x) is gradual from x of about 708 to about 745 (subnormals), not a hard limit at 710.
