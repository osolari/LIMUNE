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

## 4. Leave-One-Out Ablations (71 Datasets, 5 Seeds)

Cells show paired mean difference from frozen default LIMUNE (blue: higher than default; red: lower; **bold**: exceeds 2 standard errors across the 71 datasets).

<div class="limune-chart-card">
  <div id="chart-ablations"></div>
</div>

## 5. Publication Figures (Full Resolution)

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
  <div class="limune-fig-cap"><strong>Figure 13.</strong> Scaling on one 24 GB NVIDIA A10G GPU (\(10^5\) to \(10^7\) points) and warmed 8-core CPU races. LIMUNE completes all four \(10^7\)-point benchmarks inside 13.5 to 15.0 GB VRAM.</div>
</div>
