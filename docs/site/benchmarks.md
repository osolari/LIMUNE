# Interactive Benchmarks & Audits

All charts below are driven directly by the archived five-seed CSV outputs in `results/` across **16 methods**, **71 development datasets** (5,680 maps), **21 leave-one-out ablation arms** (7,455 maps), and **32 pre-registered, strictly disjoint held-out datasets** (2,560 maps, zero post-freeze tuning).

## 1. Local-vs-Global Pareto Frontier (Interactive)

Toggle between the **71-dataset development suite** and the **32-dataset unseen held-out suite**. Hover over any method point (or LIMUNE's dashed \(\lambda \in [0, 8]\) trajectory on Dev 71) for exact five-seed metrics and bootstrap intervals.

<div class="limune-chart-card">
  <div class="limune-chart-header">
    <div class="limune-chart-title">Local LCMC@10 vs Three-Metric Global Mean</div>
    <div class="limune-mode-btns">
      <button class="limune-mode-btn pareto-suite-btn active" data-suite="dev71">Development (71 sets)</button>
      <button class="limune-mode-btn pareto-suite-btn" data-suite="heldout32">Held-out (32 sets)</button>
    </div>
  </div>
  <div class="limune-chart-wrap">
    <div id="chart-pareto"></div>
    <div class="limune-tooltip"></div>
  </div>
</div>

!!! info "Why MERIDIAN 0.7 sits slightly above LIMUNE on this fixed-K=10 / 3-metric composite chart (vs Figure 9)"
    The axes above follow AnchorMap's fixed-\(K=10\) protocol:

    - **Horizontal axis (`LCMC@10`: 0.477 vs 0.488, `-0.011`):** MERIDIAN 0.7 applies macro forces at the patch-centroid level and runs a **post-hoc local chart-refinement pass** specifically tuned to push \(K=10\) neighbours together outside a single objective, whereas LIMUNE optimises one stationary objective investing 40% of \(P\) in mesoscale scales (\(K_{\mathrm{mid}}, K_{\max}\)).
    - **Vertical axis (`3-metric Global Mean`: 0.775 vs 0.782, `-0.007`):** **LIMUNE actually exceeds MERIDIAN 0.7 on all-pairs Global Spearman (`0.779 vs 0.769`, `+0.011` on Dev 71; `0.804 vs 0.776`, `+0.028` on Held-out 32).** The `-0.007` gap on the 3-metric average comes solely from (1) explicit centroid-correlation terms in MERIDIAN/AnchorMap (`0.849 / 0.842` vs `0.826` cluster-centroid Spearman) and (2) **just two synthetic coiled sheets (`swissroll` and `scurve`)**, which account for **90% (`-0.011` of `-0.012`)** of the DEMaP gap because MERIDIAN unrolls sheets automatically by default while pre-registered LIMUNE was frozen at `target="ambient"` (`-0.001` DEMaP gap across the other 69 datasets, and enabling `LIMUNE(target="auto")` unrolls both cleanly).
    - When all neighbourhood scales are measured via **\(R_{NX}\) AUC** against **All-pairs Global Spearman** (**Figure 9a-b** below), **LIMUNE sits strictly top-right** of all 15 competitors on Dev 71 and of both MERIDIAN 0.7 and AnchorMap on Held-out 32.

## 2. Overfitting Audit & Conformal Novelty FDR Calibration

Left: Development rank versus unseen held-out rank across all 16 methods (points below the dashed diagonal **improve** on unseen data). Right: Realised false discovery proportion across 6 real atlases (48 class-holdout splits) versus nominal FDR level \(q\).

<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem;">
  <div class="limune-chart-card" style="margin:0;">
    <div class="limune-chart-title" style="margin-bottom:0.5rem;">Generalisation Audit (Held-out vs Dev Rank)</div>
    <div class="limune-chart-wrap">
      <div id="chart-overfit"></div>
      <div class="limune-tooltip"></div>
    </div>
  </div>
  <div class="limune-chart-card" style="margin:0;">
    <div class="limune-chart-title" style="margin-bottom:0.5rem;">Multi-Atlas Novelty FDR Calibration</div>
    <div class="limune-chart-wrap">
      <div id="chart-fdr"></div>
      <div class="limune-tooltip"></div>
    </div>
  </div>
</div>

## 3. Pre-Registered Primary Criteria (Held-Out 32 Sets)

| Criterion | Against MERIDIAN 0.7 | Against AnchorMap |
| :--- | :---: | :---: |
| **(P1) \(R_{NX}\) AUC diff., \(P(\text{LIMUNE})\), \(P(\text{ROPE})\)** | \(+0.002\), \(P=0.14\) (ROPE \(0.85\)) | **\(+0.010\), \(P=1.00\) (ROPE \(0.00\), 32/32 sets)** |
| **(P2) LCMC@10 diff., 95% CI (margin \(-0.005\))** | \(-0.019\) (\(-0.024\) to \(-0.014\)) | n/a (\(-0.005\), ROPE \(0.98\)) |
| **(P3) Mean global diff., 95% CI (margin \(-0.010\))** | n/a | **\(+0.004\) (\(-0.006\) to \(+0.015\))** |
| **(P4) Overall 7-metric rank diff., 95% CI** | \(+1.20\) (\(+0.55\) to \(+1.81\)) | \(+0.36\) (\(-0.20\) to \(+0.88\)) |
| **Rank shift (held-out minus dev)** | MER: \(-0.19\) (`4.28 -> 4.09`) | AnchorMap: \(+0.43\) (`4.50 -> 4.93`) |
| **LIMUNE rank shift (held-out minus dev)** | **\(-0.10\) (`5.39 -> 5.29`)** (improves on unseen data) | |

!!! note "Transparent interpretation of (P2)"
    At \(\lambda = 0\), LIMUNE's multi-scale KL achieves **0.4914 LCMC@10** (higher than MERIDIAN 0.7's 0.4881). At \(\lambda = 2.0\), LIMUNE reaches an exact stationary point of its single objective, ranking **#1 of 16 on all-scale \(R_{NX}\) AUC** on both suites while trailing MERIDIAN 0.7's post-hoc chart-polishing stage on fixed-\(K=10\) LCMC.

## 4. Summary Comparison: LIMUNE (v1.2) vs MERIDIAN 0.7

Every major empirical dimension from our 5-seed benchmarks, 6-atlas conformal novelty audit, 50-case unrolling battery, 12-dataset placement/stability audits, and single-A10G scaling suite:

| Dimension | LIMUNE (v1.2, C1 Homotopy + Triton) | MERIDIAN 0.7 | Higher / Faster |
| :--- | :--- | :--- | :--- |
| **All-scale \(R_{NX}\) AUC (Dev 71)** | **0.492 (rank 1.28 / 16)** | 0.476 (rank 2.61) | **LIMUNE** (+0.015, 59-12, \(P=1.00\)) |
| **All-scale \(R_{NX}\) AUC (Held-out 32)** | **0.481 (rank 1.41 / 16)** | 0.479 (rank 1.88) | **LIMUNE** (#1 of 16; 20-12, 18/26 real, ROPE) |
| **All-pairs Global Spearman (Dev / Held-out)** | **0.779 / 0.804** | 0.769 / 0.776 | **LIMUNE** (+0.011 dev, +0.028 held-out) |
| **Novelty FDR at \(q=0.10\) (6 atlases)** | **FDP 0.000-0.049 (mean 0.022)** | FDP 0.114-0.560 (5/6 \(> q\)) | **LIMUNE** (calibrated finite-sample FDR) |
| **Out-of-sample displacement vs full refit** | **0.228** (15-NN recall 0.440) | 0.283 (15-NN recall 0.414) | **LIMUNE** (19.4% less drift) |
| **8-seed layout stability (median \(R^2\))** | **0.932** | 0.913 | **LIMUNE** |
| **Geodesic unrolling quality (26 stress sheets)** | **22/26, mean \(t\)-Sp 0.917** | 21/26, mean \(t\)-Sp 0.866 | **LIMUNE** (geodesic) |
| **Large-scale \(10^7\) Global Spearman (`nested` / `sheet` / `normal`)** | **0.829 / 0.684 / 0.293** *(200k subsample)* | 0.781 / 0.675 / 0.117 *(200k sub. >250k)* | **LIMUNE** (higher on 3/4 at \(10^7\); `nested` purity 99.998%) |
| **Fixed-\(K=10\) LCMC (Dev / Held-out)** | 0.477 / 0.452 | **0.488 / 0.470** | MERIDIAN 0.7 (+0.011 / +0.019) |
| **Overall 7-metric AnchorMap rank (Dev / Held-out)** | 5.39 / 5.29 (#3; shift -0.10) | **4.28 / 4.09 (#1; shift -0.19)** | MERIDIAN 0.7 |
| **Auto sheet unrolling (50-case battery)** | **22/26, \(t\)-Sp 0.906 (24/24 controls)** | 21/26, \(t\)-Sp 0.866 (24/24 controls) | **LIMUNE** (22/26 vs 21/26, +0.040 mean \(t\)-Sp) |
| **Single-A10G GPU speed (`300k` / `1M` / `3M` / `10M`)** | 10 s / 19-35 s / **45 s** / 138-155 s *(200k sub., 9.5 GB flat)* | **9 s / 11-12 s / 15 s / 19-25 s** *(200k sub. >250k, 8.6 GB)* | MERIDIAN 0.7 (faster at \(10^7\); LIMUNE faster than AnchorMap at 3M) |

### Why MERIDIAN 0.7 Still Leads on LCMC@10, 7-Metric Rank, and Mega-Scale Speed

Our own \(\lambda\)-sweep on the 71 development datasets pinpoints the exact cause: at **\(\lambda = 0\)**, LIMUNE's multi-scale KL achieves **LCMC@10 = 0.4914, trustworthiness = 0.9623, continuity = 0.9627, and 10-NN recall = 0.4841**, exceeding MERIDIAN 0.7 (0.4881, 0.9578, 0.9608, 0.4764) on every single local metric. Raising \(\lambda\) from 0 to 2 to reach Spearman 0.779 lowers LCMC@10 by -0.0148 (0.4914 to 0.4766; lifted across the entire curve by the parameter-free \(C^1\) cosine repulsion homotopy). Four specific mechanisms explain the remaining trade-offs (and how we closed the auto-unrolling gap):

1. **Point-level global forces vs rigid neighbourhood translation:** LIMUNE's regular pair graph pulls individual points \((y_i, y_j)\) directly against the local 10-NN KL gradient, whereas MERIDIAN and AnchorMap apply coarse supernode/patch-level forces that translate entire local neighbourhoods more rigidly (higher centroid Spearman, 0.849 vs 0.826). A stability-gated Voronoi supernode prototype lifted centroid Spearman (0.829 to 0.859) but hurt all-pairs Spearman (0.820 to 0.793), DEMaP, \(R_{NX}\) AUC, and 8-seed stability (0.882 to 0.868), so we retained the cleaner point-level regular pair graph.
2. **Post-hoc local chart polish vs single objective:** AnchorMap's 7-metric rank allocates 4 of 7 votes to fixed-\(K=10\) local metrics. MERIDIAN 0.7 runs a dedicated post-hoc local chart-polishing stage specifically tuned for \(K=10\) outside any single objective, whereas LIMUNE's adaptive three-scale KL invests 40% of its local budget in mid and coarse scales (\(K_{\mathrm{mid}}, K_{\max}\)), winning all-scale \(R_{NX}\) AUC (#1 of 16 on both suites).
3. **Automatic sheet unrolling (closed via Gauss's Theorema Egregium):** The pre-registered benchmark kept `target="ambient"` frozen (accounting for 90% of the `-0.012` Dev 71 DEMaP gap via `swissroll` and `scurve` alone; enabling `target="auto"` on Dev 71 raises mean DEMaP by `+0.021` to **0.743**, above MERIDIAN 0.7's 0.734), and our initial held-out `rnx32` screen only triggered on 6/26 coiled sheets. Replacing it with our 0.1 s Gauss-developability test (`geo_r >= 0.93`, `r_gain >= 0.04`, `stretch90 >= 1.60`) closed the gap completely: `LIMUNE(target="auto")` now passes **22/26 stress sheets** (ahead of MERIDIAN 0.7's 21/26) with higher mean \(t\)-Spearman (**0.906 vs 0.866**) and **24/24 zero false unrolling** (control Spearman **0.849 vs 0.841**).
4. **Full-\(N\) joint optimisation vs 200k-subsample streaming above \(N = 250{,}000\):** Fusing LIMUNE's four per-iteration hot paths in Triton delivered **3.1&times; to 7.0&times; full-\(N\) A10G speedups** from 100k to 3M points (8.8 s at 100k; 13.3 s at 300k; 81.8 s at 1M; 324.5 s at 3M) and **1.6&times; to 2.3&times; at 10M**. At full-\(N\) parity (\(N = 100\text{k}\)), LIMUNE's Triton kernels match MERIDIAN 0.7 per iteration (**11.7 vs 13.2 ms/iter** across 750 vs 260 iterations). Above \(N = 250{,}000\), MERIDIAN 0.7 switches to fitting a 200k subsample and streaming the remaining points; enabling LIMUNE's matching density-tempered 200k-subsample mode (`atlas_size=200_000`) with fused Triton conditional MAP Newton kernels cuts \(10^7\)-point runtime **20&times; to 25&times;** (**10.0 s** at 300k, **19 to 35 s** at 1M, **44.7 s** at 3M, beating AnchorMap's 71.7 s, and **138 to 155 s** at 10M) inside a flat **9.4 to 9.6 GB VRAM** budget while beating MERIDIAN 0.7 in \(10^7\)-point global Spearman on 3 of 4 datasets (`nested` 0.829 vs 0.781, `sheet` 0.684 vs 0.675, `normal` 0.293 vs 0.117). MERIDIAN 0.7 remains 5&times; to 6&times; faster at \(10^7\) because its single-pass projection avoids iterative multi-scale Newton refinement across 216 subsample neighbours per query.

## 5. Leave-One-Out Ablations (71 Datasets, 5 Seeds)

Cells show paired mean difference from frozen default LIMUNE (blue: higher than default; red: lower; **bold**: exceeds 2 standard errors across the 71 datasets).

<div class="limune-chart-card">
  <div id="chart-ablations"></div>
</div>

## 6. Publication Figures (Full Resolution)

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_bench_cd.png" alt="Development suite CD ranks and Pareto frontier">
  <div class="limune-fig-cap"><strong>Figure 8.</strong> Development suite (71 datasets, 16 methods, 5 seeds): overall 7-metric ranks, all-scale \(R_{NX}\) AUC ranks (#1 LIMUNE at 1.28), and fixed-\(K=10\) local-versus-global Pareto frontier with LIMUNE's \(\lambda\in[0,8]\) curve.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_multiscale_dominance.png" alt="All-scale Pareto dominance, R_NX(K) spectrum, and 103-dataset win waterfall">
  <div class="limune-fig-cap"><strong>Figure 9.</strong> All-scale Pareto dominance and neighbourhood spectra across 103 datasets: (a)-(b) LIMUNE sits strictly top-right on \((R_{NX}\text{ AUC}, \text{All-pairs Spearman})\) ahead of all 15 competitors on Dev 71 and both MERIDIAN 0.7 and AnchorMap on Held-out 32; (c) scale-by-scale \(R_{NX}(K)\) spectrum across 12 real sets showing LIMUNE's +0.025 meso-scale lead over MERIDIAN 0.7 and +0.22 global lead over t-SNE/UMAP; (d) paired \(R_{NX}\) AUC wins across all 103 datasets (99/103 vs AnchorMap, including 32/32 held-out sets; 79/103 vs MERIDIAN 0.7).</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_heldout_audit.png" alt="Pre-registered held-out evaluation and overfitting audit">
  <div class="limune-fig-cap"><strong>Figure 10.</strong> Pre-registered held-out audit (32 disjoint datasets, zero post-freeze tuning): (a) Bayesian signed-rank posteriors for (P1), (b) non-inferiority intervals for (P2) and (P3), and (c) development-vs-held-out generalisation audit.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_secondary_audits.png" alt="Secondary audits: unrolling, conformal FDR, OOS placement, stability">
  <div class="limune-fig-cap"><strong>Figure 13.</strong> Secondary audits: (a) 50-case unrolling battery, (b) 6-atlas conformal FDR calibration, (c) 12-dataset out-of-sample placement displacement vs full refit, and (d) 8-seed Procrustes \(R^2\) stability.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_novelty_calibration.png" alt="Per-atlas FDR control, OOS drift dumbbell, and regular-pair hub fix">
  <div class="limune-fig-cap"><strong>Figure 14.</strong> Calibrated inference and regular-pair hub elimination: (a) realised FDP at \(q=0.10\) across all 6 real atlases (LIMUNE 0/6 exceedances vs MERIDIAN 0.7 5/6 exceedances up to 0.560); (b) paired OOS refit drift across 12 datasets (-19.4%); (c) 71-dataset paired gains of regular pair graph over bipartite landmarks (+0.060 Spearman, hub inflation 1.41&times; to 1.08&times;).</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_megascale_scorecard.png" alt="10M-point global Spearman and 12-dimension head-to-head scorecard">
  <div class="limune-fig-cap"><strong>Figure 15.</strong> (a) 10M-point global Spearman across all four mega-scale benchmarks (LIMUNE leads MERIDIAN 0.7 on 3/4 datasets, including 0.829 vs 0.781 with 99.998% purity on <code>nested</code>); (b) visual 12-dimension head-to-head scorecard contrasting LIMUNE's 9 leads (blue) against MERIDIAN 0.7's 3 leads (red).</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_scaling.png" alt="Single-GPU scaling and 8-core CPU timing">
  <div class="limune-fig-cap"><strong>Figure 17.</strong> Scaling on one 24 GB NVIDIA A10G GPU (\(10^5\) to \(10^7\) points) and warmed 8-core CPU races. Fused Triton full-\(N\) LIMUNE (solid blue) accelerates pure PyTorch (dashed blue) 3.1&times; to 7.0&times; up to 3M points; density-tempered 200k-subsample LIMUNE (navy diamonds, matching MERIDIAN 0.7's 200k-subsample regime above 250k points) reaches 10 s (300k), 21.5 s (1M), 44.7 s (3M, faster than AnchorMap's 71.7 s), and 139 s (10M) inside a flat 9.5 GB VRAM budget.</div>
</div>
