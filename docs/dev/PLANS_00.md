# PLANS_00: principled successor to MERIDIAN (LIMUNE)

Status: Phase 0 closed at Gate 0 on 16 Dec 2026 (decisions in §10). Kept as written at the gate, apart from this header and §10; later changes are recorded in `PLANS_01.md`.

Inputs read in full: MERIDIAN repo (v0.7.0 source, README, `docs/design-constants.md`, `benchmarks/`), MERIDIAN paper (v0.3.0, 23 pp; the uploaded PDF is the same file as `paper/MERIDIAN.pdf`), the deep-research report ("LUMEN"), and AnchorMap's repo (`jacobgil/anchormap`, including `bench/`).

---

## 1. Corrections to the research report (checked against source)

| Report claim | What the source says | Consequence |
|---|---|---|
| MERIDIAN's overall rank 4.001 "is not the mean of its local (4.356) and global (3.528) ranks, so the aggregation rule needs stating" | `bench/ranks71.py`: overall = mean over the 7 metric ranks. (4 x 4.356 + 3 x 3.528) / 7 = 4.001 exactly | Not an inconsistency. Drop this criticism. |
| MERIDIAN's run of AnchorMap gives higher means than AnchorMap's own README (Spearman 0.769 vs 0.706 to 0.718) | AnchorMap's published `bench/results/scores.csv` gives AnchorMap mean Spearman **0.770** over 71 sets | No discrepancy in the published CSV; the 0.706 came from older README text. |
| Metric code and dataset list not retrievable | Both are in the repo: `bench/score_final.py`, `bench/metrics.py`, `bench/datasets71.txt` | We can reuse the exact scorer (§4). |
| (implicit) MERIDIAN v0.7 scores exist per dataset | The CSV's `meridian` rows are **v0.4.0** (LCMC 0.412, Spearman 0.632, DEMaP 0.692). v0.7 exists only as README aggregates | We must rerun v0.7 ourselves on the same scorer. |

Still valid from the report: no significance testing, single seed (seed 0), no independent replication of MERIDIAN, about 40 fixed constants tuned across v0.3 to v0.7 on the evaluation suite.

Published 71-suite means (from AnchorMap's CSV, 14 baselines plus AnchorMap; MERIDIAN is v0.4.0):

| Method | LCMC@10 | 10-NN recall | Trust | Cont | Spearman | DEMaP | Centroid |
|---|---:|---:|---:|---:|---:|---:|---:|
| AnchorMap | 0.483 | 0.477 | 0.958 | 0.960 | 0.770 | 0.722 | 0.838 |
| NCVis+ | 0.418 | 0.433 | 0.960 | 0.959 | 0.743 | 0.698 | 0.845 |
| PCA | 0.122 | 0.132 | 0.824 | 0.938 | 0.695 | 0.628 | 0.812 |
| MERIDIAN 0.4.0 | 0.412 | 0.425 | 0.952 | 0.967 | 0.632 | 0.692 | 0.808 |
| DREAMS | 0.455 | 0.463 | 0.961 | 0.958 | 0.617 | 0.629 | 0.808 |
| t-SNE (openTSNE) | 0.470 | 0.471 | 0.962 | 0.959 | 0.501 | 0.589 | 0.685 |
| UMAP | 0.329 | 0.354 | 0.938 | 0.962 | 0.447 | 0.586 | 0.585 |

MERIDIAN v0.7 (self-reported, README): LCMC 0.487, Spearman 0.769, DEMaP 0.736, Centroid 0.860.

---

## 2. Design change I recommend to the report's proposal

**Problem.** The report's global mechanism, a Gaussian prior pulling Y towards scaled PCA with lambda = 0.15, *is* DREAMS. On this suite DREAMS reaches Spearman 0.617, below PCA alone (0.695) and well below AnchorMap (0.770). As specified, LUMEN inherits DREAMS' ceiling on the three global metrics, which are 3 of the 7 ranked scores. It is also close to Ms-DREAMS (multi-scale t-SNE plus the same prior), so its novelty would rest on SEA, conformal novelty and engineering.

**Proposal: two likelihoods, one tempering weight.**

Local term (graph-coupling likelihood, Van Assel et al. 2022):

- Scales K_h = 2^h, h = 1..H, H = floor(log2(N/4)). The upper limit is a pilot ablation (§7).
- P^(h): symmetric entropic affinity at perplexity K_h (SNEkhorn; Van Assel et al. 2023), zero diagonal, unit mass.
- P = (1/H) sum_h P^(h). Equal weight per octave is the log-uniform (Jeffreys) prior over the scale parameter K. That is a cleaner justification than the report's "matches R_NX AUC" argument, which the report itself calls a matching heuristic.
- Q_ij(Y) proportional to (1 + ||y_i - y_j||^2 / nu)^(-(nu+1)/2), normalised over all pairs.
- l_loc(Y) = KL(P || Q(Y)).

Global term (measurement model for distances; maximum-likelihood MDS, Ramsay 1977, *Psychometrika*):

- L landmarks, M point-to-landmark pairs (i, a). Target delta_ia (ambient, or heat-geodesic; chosen by held-out CV as in the report). Map distance d_ia(Y).
- Error model G (Gaussian, affine): d = alpha + beta * delta + eps. Profiling out (alpha, beta, sigma^2) gives NLL = (M/2) log(1 - r^2) + const, with r the Pearson correlation over the M pairs.
- Error model LN (log-normal, scale-free; Ramsay): log d = alpha + log delta + eps. Profile NLL = (M/2) log Var[log d - log delta] + const. Penalises relative error, so long distances do not dominate.
- Normalised per pair: l_glob(Y) = (1/2) log(1 - r^2) (G) or (1/2) log Var[...] (LN).

Objective:

    L(Y) = KL(P || Q(Y)) + lambda * l_glob(Y)

- lambda is a generalised-Bayes learning rate (Bissiri, Holmes and Walker 2016, *JRSS B*) between two likelihoods on a common per-unit scale. Pairs are dependent, so lambda cannot be read off M; it is one declared constant, set once on the dev suite, frozen before the held-out suite, and always reported with its full path.
- Observation worth stating in the paper: AnchorMap's LMC and MERIDIAN's landmark Pearson term are monotone transforms of model G's profile likelihood. The principled step is to use it *as* a likelihood (log form, one weight), not as a raw correlation with weights 4.8 gamma and 1.5 gamma plus a separate patch-centroid term.
- Risk: model G is closely aligned with the suite's Spearman metric (teaching to the test). Mitigation: held-out suite, and DEMaP, R_NX AUC and centroid order, which it does not target directly. Model LN is less aligned; the ablation decides.

Unchanged from the report: SEA affinities, PCA (or landmark-MDS) initialisation, FFT repulsion, stopping by relative-loss and gradient-norm criteria, conditional-MAP `transform()`, split-conformal novelty p-values with Benjamini-Hochberg.

Remaining knobs: nu (default 1, optionally learned), lambda, error model (G or LN; ablation), target (ambient or geodesic; CV per dataset). No k, no perplexity, no early-exaggeration schedule unless the pilot shows it is needed.

---

## 3. What "better" must mean (pre-registered, for approval)

Primary claims, tested on the **held-out** suite with 5 seeds:

1. R_NX AUC (log-K weights, Lee et al. 2015): superior to MERIDIAN v0.7 and AnchorMap (Bayesian signed-rank, ROPE 0.005).
2. Local non-inferiority: LCMC@10 not worse than MERIDIAN v0.7 by more than 0.005.
3. Global: mean of {Spearman, DEMaP, centroid} not worse than AnchorMap by more than 0.01.
4. Overall mean rank (AnchorMap protocol) with bootstrap CI over datasets, plus a Friedman/Nemenyi critical-difference diagram.

Secondary: unrolling battery pass rate, conformal novelty (AUROC plus realised FDR at nominal 0.1), out-of-sample R_NX and displacement against refit, run-to-run Procrustes R^2, wall-clock and memory on identical hardware.

Overfitting audit: report the dev-minus-held-out gap in mean rank for every method.

---

## 4. Reuse inventory

Both licences permit copying with notices retained. Add `THIRD_PARTY_NOTICES.md` listing each vendored file with its source commit.

### From AnchorMap (BSD-3, (c) 2026 Jacob Gildenblat and Jens Pahnke)

| File | Use |
|---|---|
| `bench/data.py` | Loaders for all 71 datasets, `.npz` cache, OpenML and duplicate-row handling. **Primary data layer.** |
| `bench/prep_embed.py` | Builds the text, LLM and image-embedding sets (needs `transformers`). |
| `bench/datasets71.txt` | Dev-suite list, as published. |
| `bench/score_final.py`, `bench/score_tc.py` | The published scorer (fixed 10k subsamples, 2M pairs, DEMaP on 10-NN graph). Using it unchanged makes our numbers directly comparable with `scores.csv`. |
| `bench/metrics.py` | `_rnx_auc` (R_NX AUC, Q_local and Q_global), ZADU measures, local Spearman. |
| `bench/ranks71.py` | Rank aggregation; extend with bootstrap CIs and Friedman/Nemenyi. |
| `bench/competitors.sh`, `bench/run.py` | Installs and runs the 15 methods; add our method and MERIDIAN 0.7 as entries. |
| `bench/results/scores.csv` | Published scores for 14 baselines; reuse as-is for methods we do not rerun. |

### From MERIDIAN (MIT, (c) 2026 Alexander Tarashansky, OpenEvidence)

| File / function | Use |
|---|---|
| `benchmarks/metrics.py`: `_exact_knn`, `_exact_trust_cont`, `evaluate_embedding`, `evaluate_transform`, `procrustes_r2` | MERIDIAN's own Table 1 protocol (3,000 probes against all N, 50k pairs), so we can reproduce its tables like for like. |
| `benchmarks/unroll_battery.py`: `roll`, `roll_plus_blobs`, `controls`, `more_controls`, `CASES`, `EXTENDED`, `TARGET`, `t_spearman`, `sheet_r2`, `knn_purity` | The 50-case developable battery, unchanged. |
| `benchmarks/scaling.py`: `branching`, `synthetic`, `cover_type`, `exact_neighbors` (with cache), `canvas_occupancy`, `repeat_error` | Mega-scale generators and exact-recall evaluation. |
| `benchmarks/novelty_splits.py`: `splits`, `run_split` | Class-holdout novelty protocol; we add realised FDR. |
| `benchmarks/ablation.py`: `pieces_per_class`, `sheet_spearman` | Fragmentation and roll metrics for the ablation table. |
| `benchmarks/cpu_timing.py` | Warmed paired CPU races. |
| `src/meridian/primitives.py`: `fft_cauchy_repulsion_2d` (with `core=False`, the exact t-SNE gradient), `robust_quantile_bounds`, `ivf_knn`, `density_tempered_seeding` | Repulsion and kNN plumbing. Needs extending to nu != 1. |
| `src/meridian/_metrics.py`, `anndata.py` | Metric preprocessing (cosine, correlation, precomputed CSR) and the AnnData helper. |

### Gaps we must write

- Loaders for Hydra (Siebert et al. 2019), Human Immune (Luecken et al. 2022) and Human Heart (Litvinukova et al. 2020). MERIDIAN uses them but ships no loaders; they are not in the 71.
- MERIDIAN's 30k "Cluster Tree" (3 branches, 12 groups, 60 clusters) generator is not shipped. AnchorMap's `hierarchy` and `tree` are close but not identical.
- Mammoth source: AnchorMap expects `data/mammoth_3d.json` (PAIR "Understanding UMAP"); needs a download step.
- MERIDIAN v0.7 per-dataset scores: rerun.

---

## 5. Experiments and figures (modelled on the MERIDIAN paper)

Figure style: full box spines, black axes. Method colours: ours steelblue, MERIDIAN crimson, AnchorMap goldenrod, t-SNE forestgreen, UMAP black, all others greys.

| MERIDIAN paper | Our counterpart | Changes |
|---|---|---|
| Fig 1A: architecture (three forces) | Fig 1A: the objective. Multi-scale P (dyadic K), Student-t Q, landmark distance likelihood, one lambda | Equations, not force cartoons |
| Fig 1B: FFT force error vs grid G, vs negative sampling; time per step vs N | Same panel for our kernel (nu = 1 and nu != 1) | Reuse MERIDIAN's measurement design |
| Fig 1C: flat-chart unrolling | Fig 1C: R_NX(K) curves, single-scale vs multi-scale P | Shows what the scale prior buys |
| Fig 1D: streaming and transform | Fig 1D: lambda path as a local-global Pareto curve against MERIDIAN and AnchorMap points | Trade-off as a curve, not a point |
| Fig 2: gallery (data, UMAP, PaCMAP, MERIDIAN) with metric bars; G: shift vectors UMAP to MERIDIAN | Fig 2: gallery (data, t-SNE, AnchorMap, MERIDIAN v0.7, ours) on Swiss roll, Mammoth, hierarchy, one atlas, MNIST; G: shift vectors MERIDIAN to ours, open markers for held-out sets | Same layout, stronger comparators |
| Table 1: 12 sets, MERIDIAN vs UMAP | Table 1: MERIDIAN's 13 core sets, mean +/- sd over 5 seeds, all methods | Seeds and spread added |
| Table 2: 6 methods on 4 sets | Table 2: 71-suite mean ranks with bootstrap CIs (dev) and held-out suite; Fig: critical-difference diagrams | Significance testing added |
| Table 3 and Fig S1A: leave-one-out ablation heat tiles | Same format. Arms: single-scale P; standard symmetrisation vs SEA; lambda = 0; G vs LN; ambient vs geodesic vs CV target; nu fixed vs learned; PCA vs random init; exaggeration on vs off; K upper limit N/4 vs sqrt(N) | |
| Fig 3A: CPU races vs UMAP | Same harness vs openTSNE, UMAP, MERIDIAN | |
| Fig 3B and Table S2: 50-case unrolling battery | Same battery, unchanged code | Direct test of CV-selected geodesic target against MERIDIAN's alpha detector |
| Fig 3C left: 8-start Procrustes R^2 | Same | |
| Fig 3C right: novelty AUROC gain | AUROC plus realised FDR at nominal 0.1 (calibration plot) | Error control, not just ranking |
| Table 4 and Fig 3D: 581k to 1e8 on one H100 | 1e5 to 1e7 on one A10 (24 GB), MERIDIAN rerun on the same card | Same hardware for both; no H100/H200 numbers quoted against ours |
| Fig S1B: w_2d vs intrinsic dimension | Fig S: fitted nu (if learned) vs intrinsic dimension | Tests van der Maaten's dof argument directly |
| (none) | Dev-minus-held-out rank gap per method | Overfitting audit |

Held-out suite: at least 30 datasets from sources not in the 71 (start with Hydra, Immune, Heart, Pedersen's jinaclip set, further scRNA atlases, text and image embeddings, tabular sets, synthetic manifolds with known geodesics). List frozen and committed to `docs/dev/` before any held-out run.

---

## 6. Name

The method is now two likelihoods (multi-scale neighbour coupling plus a distance measurement model), so the report's LUMEN acronym no longer describes it. PyPI checked today; GitHub not checked (CLI unauthenticated).

| Name | Expansion / reading | PyPI | Notes |
|---|---|---|---|
| **LIMN** (recommended) | Likelihood-Integrated Multi-scale Neighbour embedding; "to limn" = to depict | `limn` taken; `limn-embed` free | Understated, a real word, the acronym is accurate. Mirrors `meridian-embed`. |
| LUMEN | Log-Uniform Multi-scale Entropic Neighbour embedding | `lumen` taken (HoloViz Lumen); `lumen-embed` free | Says nothing about the global term; crowded search space. |
| GRATICULE | The grid of meridians and parallels | `graticule` free | Apt (local plus global grid) but reads as a riff on MERIDIAN. |
| JLNE | Joint-Likelihood Neighbour Embedding | free | Most descriptive, XGPO-style; hard to say. |
| PLANE | Profile-Likelihood Anchored Neighbour Embedding | `plane-embed` free | Fits only error model G; generic for search. |
| LATITUDE | Pairs with MERIDIAN (longitude) | `latitude` free | No acronym; also a riff on the competitor. |

Avoid: AZIMUTH (Seurat's Azimuth reference mapper in single-cell), MSLE (mean squared log error), OCTAVE (GNU Octave).

---

## 7. Phases and gates

**Phase 1: harness and baselines.** Repo scaffold; vendor §4 files with notices; build the data cache on an A10 host; reproduce `ranks71.py` from `scores.csv` exactly; add bootstrap CIs and Friedman/Nemenyi; rerun MERIDIAN v0.7 and current AnchorMap on 10 dev sets and check against their README numbers. Output: `docs/dev/dev_01/report.md`. **Gate 1.**

**Phase 2: reference implementation and pilot.** PyTorch GPU implementation: SEA per scale (coarse scales on subsamples, following de Bodt et al. TNNLS 2022), vendored FFT repulsion extended to nu, landmark likelihood (G and LN), PCA init, stopping rule, `transform()`, conformal novelty. Tests: finite-difference gradient checks; FFT vs exact repulsion; SEA marginals and entropies. Pilot on MERIDIAN's 13 core sets. Go/no-go criterion: Pareto-dominates DREAMS on the pilot (LCMC and Spearman). The pilot also settles the K upper limit and G vs LN. **Gate 2.**

**Phase 3: dev suite and ablations.** All 71 sets, 5 seeds, full ablation table, unrolling battery, novelty, out-of-sample. Freeze lambda and defaults. Commit the held-out list. **Gate 3.**

**Phase 4: held-out suite and scaling.** Held-out runs (one shot, no further tuning), CPU races, 1e5 to 1e7 scaling on A10. **Gate 4.**

**Phase 5: manuscript.** SAIM template, single column, Overleaf-ready zip; figures per §5.

---

## 8. Risks

1. **Local loss from the scale prior.** With log-uniform weights at N = 70k, only about 4 of 14 octaves (K <= 16) carry local mass, so LCMC@10 may drop below t-SNE's. The Jeffreys argument fixes the shape of the prior, not its range; the K upper limit is the pilot's first ablation.
2. **Metric alignment.** Model G nearly optimises the suite's Spearman. Held-out results and the non-targeted global metrics decide whether any gain is real.
3. **SEA cost at coarse scales.** The subsampling scheme must be specified exactly; budget profiling in Phase 2.
4. **lambda is a declared constant**, not derived. The paper should say so and show the path.
5. **Unrolling.** CV between ambient and geodesic targets may fail cases MERIDIAN's detector passes (it passes 49 of 50). Report honestly.
6. **Speed.** AnchorMap's median is 0.28 s at <= 70k; MERIDIAN reports 10M in 10.4 s on an H200. Our hardware is A10; compare only on identical hardware.

---

## 9. Gate 0 decisions (as asked)

1. Name (section 6).
2. Global term: two-likelihood objective (recommended), the report's DREAMS-style prior, or both as ablation arms.
3. Repo and compute: create `~/workspace/projects/<name>` on the Mac (GitHub `osolari/<NAME>`), run on the A10 nodes; or scaffold in the cloud and deliver a zip.
4. Approve Phases 1 and 2 and the pre-registered criteria in section 3.

---

## 10. Gate 0 outcome (16 Dec 2026)

1. **Name: LIMUNE** (Likelihood-Integrated MUlti-scale Neighbour Embedding); logo: a chambered nautilus (`docs/assets/`). PyPI `limune` and `limune-embed` were both free on 16 Dec 2026.
2. **Global term: the two-likelihood objective of §2** (multi-scale neighbour coupling plus a maximum-likelihood MDS distance model, one weight lambda).
3. **Repo:** `~/workspace/projects/limune`, GitHub `osolari/LIMUNE`; runs on the 4xA10 and 8xA10 nodes.
4. **Phases 1 and 2 and the pre-registered criteria of §3 approved.**
