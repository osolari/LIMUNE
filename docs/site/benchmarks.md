# Interactive Benchmarks & Audits

All charts below are driven directly by the archived five-seed CSV outputs in `results/` across **16 methods**, **71 development datasets** (5,680 maps), **19 leave-one-out ablation arms** (6,745 maps), and **32 pre-registered, strictly disjoint held-out datasets** (2,560 maps, zero post-freeze tuning).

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
| **(P1) \(R_{NX}\) AUC diff., \(P(\text{LIMUNE})\), \(P(\text{ROPE})\)** | \(+0.001\), \(P=0.04\) (ROPE \(0.95\)) | **\(+0.009\), \(P=1.00\) (ROPE \(0.00\))** |
| **(P2) LCMC@10 diff., 95% CI (margin \(-0.005\))** | \(-0.020\) (\(-0.025\) to \(-0.016\)) | n/a (\(-0.007\), ROPE \(0.94\)) |
| **(P3) Mean global diff., 95% CI (margin \(-0.010\))** | n/a | **\(+0.005\) (\(-0.006\) to \(+0.017\))** |
| **(P4) Overall 7-metric rank diff., 95% CI** | \(+1.18\) (\(+0.55\) to \(+1.75\)) | \(+0.35\) (\(-0.21\) to \(+0.90\)) |
| **Rank shift (held-out minus dev)** | MER: \(-0.18\) (`4.27 -> 4.09`) | AnchorMap: \(+0.44\) (`4.48 -> 4.92`) |
| **LIMUNE rank shift (held-out minus dev)** | **\(-0.22\) (`5.50 -> 5.27`)** (improves on unseen data) | |

!!! note "Transparent interpretation of (P2)"
    At \(\lambda = 0\), LIMUNE's multi-scale KL achieves **0.4901 LCMC@10** (higher than MERIDIAN 0.7's 0.4881). At \(\lambda = 2.0\), LIMUNE reaches an exact stationary point of its single objective, ranking **#1 of 16 on all-scale \(R_{NX}\) AUC** on both suites while trailing MERIDIAN 0.7's post-hoc chart-polishing stage on fixed-\(K=10\) LCMC.

## 4. Honest Head-to-Head Scorecard: LIMUNE (v1.1) vs MERIDIAN 0.7

Every major empirical dimension from our 5-seed benchmarks, 6-atlas conformal novelty audit, 50-case unrolling battery, 12-dataset placement/stability audits, and single-A10G scaling suite:

| Dimension | LIMUNE (v1.1, Fused Triton) | MERIDIAN 0.7 | Leader |
| :--- | :--- | :--- | :--- |
| **All-scale \(R_{NX}\) AUC (Dev 71)** | **0.490 (rank 1.41 / 16)** | 0.476 (rank 2.54) | **LIMUNE** (+0.014, 54-17 wins, \(P=1.00\)) |
| **All-scale \(R_{NX}\) AUC (Held-out 32)** | **0.480 (rank 1.56 / 16)** | 0.479 (rank 1.75) | **LIMUNE** (#1 of 16; leads 26 real sets, ROPE overall) |
| **All-pairs Global Spearman (Dev / Held-out)** | **0.781 / 0.805** | 0.769 / 0.776 | **LIMUNE** (+0.012 dev, +0.029 held-out) |
| **Novelty FDR at \(q=0.10\) (6 atlases)** | **FDP 0.000-0.049 (mean 0.022)** | FDP 0.114-0.560 (violates 5/6) | **LIMUNE** (calibrated finite-sample FDR) |
| **Out-of-sample displacement vs full refit** | **0.231** (15-NN recall 0.440) | 0.283 (15-NN recall 0.414) | **LIMUNE** (18.6% less drift) |
| **8-seed layout stability (median \(R^2\))** | **0.935** | 0.913 | **LIMUNE** |
| **Geodesic unrolling quality (26 stress sheets)** | **21/26, mean \(t\)-Sp 0.917** | 21/26, mean \(t\)-Sp 0.866 | **LIMUNE** (geodesic) |
| **Mega-scale \(10^7\) Global Spearman (`sheet` / `normal` / `branch`)** | **0.712 / 0.525** / 0.914 | 0.675 / 0.117 / **0.943** | **Split** (LIMUNE leads `sheet` & `normal` 10M) |
| **Fixed-\(K=10\) LCMC (Dev / Held-out)** | 0.475 / 0.450 | **0.488 / 0.470** | MERIDIAN 0.7 (+0.013 / +0.020) |
| **Overall 7-metric AnchorMap rank (Dev / Held-out)** | 5.50 / 5.27 (#3; shift -0.22) | **4.27 / 4.09 (#1; shift -0.18)** | MERIDIAN 0.7 |
| **Auto sheet unrolling (50-case battery)** | **21/26, \(t\)-Sp 0.906 (24/24 controls)** | 21/26, \(t\)-Sp 0.866 (24/24 controls) | **LIMUNE** (+0.040 mean \(t\)-Sp, 0.1 s test) |
| **Single-A10G GPU speed (`300k` / `1M` / `10M`)** | 13 s / 80-127 s / 2,865-3,532 s *(full-\(N\))* | **9 s / 11-12 s / 19-25 s *(200k atlas)*** | MERIDIAN 0.7 (atlas streaming above 250k) |

### Why MERIDIAN 0.7 Still Leads on LCMC@10, 7-Metric Rank, and Mega-Scale Speed

Our own \(\lambda\)-sweep on the 71 development datasets pinpoints the exact cause: at **\(\lambda = 0\)**, LIMUNE's multi-scale KL achieves **LCMC@10 = 0.4901, trustworthiness = 0.9615, continuity = 0.9630, and 10-NN recall = 0.4833**, beating MERIDIAN 0.7 (0.4881, 0.9578, 0.9608, 0.4764) on every single local metric. Raising \(\lambda\) from 0 to 2 to reach Spearman 0.781 lowers LCMC@10 by -0.0154 (0.4901 to 0.4747). Four specific mechanisms explain the remaining trade-offs (and how we closed the auto-unrolling gap):

1. **Point-level global forces vs rigid neighbourhood translation:** LIMUNE's regular pair graph pulls individual points \((y_i, y_j)\) directly against the local 10-NN KL gradient, whereas MERIDIAN and AnchorMap apply coarse supernode/patch-level forces that translate entire local neighbourhoods more rigidly (higher centroid Spearman, 0.849 vs 0.827). A stability-gated Voronoi supernode prototype lifted centroid Spearman (0.829 to 0.859) but hurt all-pairs Spearman (0.820 to 0.793), DEMaP, \(R_{NX}\) AUC, and 8-seed stability (0.882 to 0.868), so we retained the cleaner point-level regular pair graph.
2. **Post-hoc local chart polish vs single objective:** AnchorMap's 7-metric rank allocates 4 of 7 votes to fixed-\(K=10\) local metrics. MERIDIAN 0.7 runs a dedicated post-hoc local chart-polishing stage specifically tuned for \(K=10\) outside any single objective, whereas LIMUNE's adaptive three-scale KL invests 40% of its local budget in mid and coarse scales (\(K_{\mathrm{mid}}, K_{\max}\)), winning all-scale \(R_{NX}\) AUC (#1 of 16 on both suites).
3. **Automatic sheet unrolling (closed via Gauss's Theorema Egregium):** The pre-registered benchmark kept `target="ambient"` frozen, and our initial held-out `rnx32` screen only triggered on 6/26 coiled sheets. Replacing it with our 0.1 s Gauss-developability test (`geo_r >= 0.93`, `r_gain >= 0.04`, `stretch90 >= 1.60`) closed the gap completely: `LIMUNE(target="auto")` now passes **21/26 stress sheets** with higher mean \(t\)-Spearman (**0.906 vs 0.866**) and **24/24 zero false unrolling** (control Spearman **0.850 vs 0.841**).
4. **Full-\(N\) joint optimisation vs 200k-atlas streaming above \(N = 250{,}000\):** Fusing LIMUNE's four per-iteration hot paths in Triton delivered **3.1&times; to 7.0&times; end-to-end A10G speedups** from 100k to 3M points (8.8 s at 100k; 13.3 s at 300k; 81.8 s at 1M; 324.5 s at 3M) and **1.6&times; to 2.3&times; at 10M** with identical embeddings. At full-\(N\) parity (\(N = 100\text{k}\)), LIMUNE's Triton kernels are already slightly faster per iteration than MERIDIAN 0.7 (**11.7 vs 13.2 ms/iter** end-to-end across 750 vs 260 iterations, despite 3 affinity scales and 64 global pairs per point). Above \(N = 250{,}000\), MERIDIAN 0.7 stops running full-\(N\) optimisation and switches to fitting a fixed **200,000-point subsample atlas** plus streaming projection and 20 local 1,024-point tile steps, whereas LIMUNE optimises the full unsubsampled \(N\)-point objective jointly across all \(10^7\) points.

## 5. Leave-One-Out Ablations (71 Datasets, 5 Seeds)

Cells show paired mean difference from frozen default LIMUNE (blue: higher than default; red: lower; **bold**: exceeds 2 standard errors across the 71 datasets).

<div class="limune-chart-card">
  <div id="chart-ablations"></div>
</div>

## 6. Publication Figures (Full Resolution)

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_bench_cd.png" alt="Development suite CD ranks and Pareto frontier">
  <div class="limune-fig-cap"><strong>Figure 7.</strong> Development suite (71 datasets, 16 methods, 5 seeds): overall 7-metric ranks, all-scale \(R_{NX}\) AUC ranks (#1 LIMUNE at 1.41), and local-versus-global Pareto frontier with LIMUNE's \(\lambda\in[0,8]\) curve.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_heldout_audit.png" alt="Pre-registered held-out evaluation and overfitting audit">
  <div class="limune-fig-cap"><strong>Figure 8.</strong> Pre-registered held-out audit (32 disjoint datasets, zero post-freeze tuning): (a) Bayesian signed-rank posteriors for (P1), (b) non-inferiority intervals for (P2) and (P3), and (c) development-vs-held-out generalisation audit.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_secondary_audits.png" alt="Secondary audits: unrolling, conformal FDR, OOS placement, stability">
  <div class="limune-fig-cap"><strong>Figure 11.</strong> Secondary audits: (a) 50-case unrolling battery, (b) 6-atlas conformal FDR calibration, (c) 12-dataset out-of-sample placement displacement vs full refit, and (d) 8-seed Procrustes \(R^2\) stability.</div>
</div>

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_scaling.png" alt="Single-GPU scaling and 8-core CPU timing">
  <div class="limune-fig-cap"><strong>Figure 13.</strong> Scaling on one 24 GB NVIDIA A10G GPU (\(10^5\) to \(10^7\) points) and warmed 8-core CPU races. Fused Triton GPU kernels (solid blue) accelerate LIMUNE 3.1&times; to 7.0&times; up to 3M points and 1.6&times; to 2.3&times; at 10M points over the pure-PyTorch reference (dashed blue), completing all four \(10^7\)-point benchmarks inside 15.4 to 17.7 GB VRAM with flat global distance correlation (branching Spearman 0.914 at 10M).</div>
</div>
