---
hide:
  - navigation
  - toc
---

<div class="limune-hero">
  <div class="limune-hero-grid">
    <div>
      <div class="limune-hero-brand">
        <img class="limune-hero-logo" src="assets/limune-logo.svg" alt="LIMUNE logo">
        <div class="limune-pill" style="margin-bottom:0;"><span class="limune-pill-dot"></span> v1.2.0 &middot; PyPI &middot; C1 Homotopy &amp; Triton Kernels &middot; 16 Methods &middot; 103 Datasets</div>
      </div>
      <h1>One Objective for Local&nbsp;&amp;&nbsp;Global Embedding</h1>
      <p class="lead">
        <strong>LIMUNE</strong> (<em>Likelihood-Integrated MUlti-scale Neighbour Embedding</em>) combines a
        perplexity-free multi-scale neighbour likelihood with a symmetric regular-pair distance loss under a
        single interpretable trade-off weight \(\lambda\), with conditional out-of-sample placement and
        finite-sample conformal novelty testing.
      </p>
      <div class="limune-cta-row">
        <a class="limune-btn limune-btn-primary" href="benchmarks/">Explore Live Benchmarks</a>
        <a class="limune-btn limune-btn-secondary" href="https://arxiv.org/abs/2612.45805" target="_blank">arXiv:2612.45805</a>
        <a class="limune-btn limune-btn-secondary" href="assets/limune-paper.pdf" target="_blank">Paper PDF (v1.2.0)</a>
        <a class="limune-btn limune-btn-secondary" href="https://github.com/osolari/LIMUNE/releases" target="_blank">GitHub Releases &amp; Archives</a>
        <a class="limune-btn limune-btn-secondary" href="https://doi.org/10.5281/zenodo.25730245" target="_blank">Zenodo (10.5281/zenodo.25730245)</a>
      </div>
    </div>
    <div class="limune-sim-box">
      <canvas id="limune-hero-canvas" class="limune-sim-canvas"></canvas>
      <div class="limune-sim-controls">
        <div class="limune-mode-btns">
          <button class="limune-mode-btn active" data-mode="regular">LIMUNE (Regular Pairs)</button>
          <button class="limune-mode-btn" data-mode="local">Local Only (&lambda; = 0)</button>
          <button class="limune-mode-btn" data-mode="bipartite">Bipartite Hubs (V &times; L)</button>
        </div>
        <span style="opacity:0.65;font-weight:600;">Interactive Simulation</span>
      </div>
      <div id="limune-sim-caption" class="limune-sim-caption"></div>
    </div>
  </div>
</div>

<div class="limune-kpi-grid">
  <div class="limune-kpi">
    <div class="limune-kpi-val">#1 / 16</div>
    <div class="limune-kpi-title">All-Scale \(R_{NX}\) AUC</div>
    <div class="limune-kpi-sub">First of 16 methods on both the 71-set dev suite (rank 1.28) and 32-set held-out suite (rank 1.41).</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val amber">0.804</div>
    <div class="limune-kpi-title">Held-Out Global Spearman</div>
    <div class="limune-kpi-sub">Leads AnchorMap (+0.009) and MERIDIAN 0.7 (+0.028); passes global non-inferiority on both suites.</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val emerald">&le; 0.049</div>
    <div class="limune-kpi-title">Novelty FDP at \(q = 0.10\)</div>
    <div class="limune-kpi-sub">Split-conformal BH holds nominal FDR on all 6 real atlases (vs MERIDIAN 0.7 up to 0.560).</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val">-0.10</div>
    <div class="limune-kpi-title">Zero Overfitting Gap</div>
    <div class="limune-kpi-sub">Overall rank improves from dev (5.39) to unseen held-out (5.29), while AnchorMap degrades (+0.43).</div>
  </div>
</div>

## Why LIMUNE?

Two-dimensional embeddings typically force an unstated compromise between local neighbourhoods (t-SNE, UMAP) and global distances (MDS, Isomap), or stack multi-phase schedules and dozens of tuned constants without a single objective. LIMUNE minimises one explicit function:

$$
\mathcal{L}(Y) \;=\; \mathrm{KL}\!\left(P \,\Vert\, Q_\nu(Y)\right) \;+\; \lambda\,\ell_{\mathrm{glob}}(Y).
$$

<div class="limune-fig-frame" style="margin: 1.25rem 0 1.75rem 0;">
  <img src="assets/figures/fig_overview.png" alt="LIMUNE architectural overview and headline empirical results">
  <div class="limune-fig-cap"><strong>Figure 1.</strong> LIMUNE semantic architecture schematic (input standardisation, multi-scale neighbour likelihood, regular-pair distance likelihood, unified Jacobi-preconditioned objective, and calibrated query inference) alongside headline empirical results across 103 datasets, 6-atlas conformal FDR calibration, and \(10^7\)-point single-A10G scaling (showing 200k-subsample parity with MERIDIAN 0.7 above \(N = 250{,}000\)).</div>
</div>

<div class="limune-feature-grid">
  <div class="limune-feature">
    <h3>1. Unified, Analysed Objective</h3>
    <p>Two per-pair log-likelihood losses coupled by one scalar trade-off weight \(\lambda\), with exact stationary points, proved scale invariance, parameter-free \(C^1\) cosine repulsion homotopy, Jacobi curvature preconditioning, and no multi-stage schedule or post-hoc refinement pass.</p>
  </div>
  <div class="limune-feature">
    <h3>2. #1 All-Scale \(R_{NX}\) AUC, Zero Overfitting</h3>
    <p>Ranks first of 16 methods on both the 71-dataset dev suite (rank 1.28) and the 32-dataset unseen held-out suite (rank 1.41), improving overall rank on unseen data (<code>5.39 &rarr; 5.29</code>) while AnchorMap degrades (<code>+0.43</code>).</p>
  </div>
  <div class="limune-feature">
    <h3>3. #1 All-Pairs Global Spearman (103 Sets)</h3>
    <p>Replaces bipartite landmark stars (\(V \times \mathcal{L}\), which impose an \(N/L\) hub-degree drift) with a symmetric \(K_{\mathrm{glob}}\)-regular random pair graph, reaching 0.779 (#1 on dev) and 0.804 (held-out, ahead of AnchorMap 0.795 and MERIDIAN 0.7 0.776; +0.060 over bipartite).</p>
  </div>
  <div class="limune-feature">
    <h3>4. Finite-Sample Calibrated Inference</h3>
    <p>Inductive split-conformal novelty testing holds FDP \(\le 0.049\) at \(q=0.10\) across all 6 atlases where MERIDIAN 0.7 exceeds nominal FDR on 5/6 (up to 0.560), plus 19.4% lower out-of-sample refit drift (0.228 vs 0.283) and higher 8-seed stability (0.932 vs 0.913).</p>
  </div>
</div>

!!! tip "Parameter-Free C1 Repulsion Homotopy, Fused Triton GPU Kernels & 200k-Subsample Mode (v1.2)"
    Early exaggeration anneals smoothly along a zero-knob \(C^1\) raised-cosine schedule (\(\rho_t: 4 \to 1\)), eliminating the transition velocity spike of discontinuous step exaggeration, while all hot paths (Parseval FFT CIC deposit/gather, coalesced `(K, N)` regular-pair moments and gradients, zero-atomic CSR sparse attraction, delta-bar-delta + Jacobi preconditioning, plus `entropic_rows` and conditional MAP Newton steps) run in fused Triton CUDA kernels verified to \(10^{-6}\)--\(10^{-8}\) equivalence against PyTorch. Full-\(N\) joint optimisation accelerates **3.1&times; to 7.0&times;** up to 3M points, and optional density-tempered 200k-subsample streaming (`atlas_size=200_000`, matching MERIDIAN 0.7's 200k-subsample regime above 250k points) embeds **1M points in 19-35 s**, **3M points in 44.7 s** (faster than AnchorMap), and **10M points in 138-155 s** inside a flat **9.5 GB VRAM** budget.

## Install, Links & Citation

- **PyPI:** `pip install limune` (<https://pypi.org/project/limune/>)
- **GitHub & Releases (`v1.2.0` / `v1.1.1`):** <https://github.com/osolari/LIMUNE> &middot; <https://github.com/osolari/LIMUNE/releases>
- **Zenodo Archive (`10.5281/zenodo.25730245`):** <https://doi.org/10.5281/zenodo.25730245>
- **arXiv Preprint (`arXiv:2612.45805`):** <https://arxiv.org/abs/2612.45805>

```python
import limune

model = limune.LIMUNE(lam=2.0, target="ambient", seed=0)  # "ambient", "geodesic", "diffusion", "auto"
Y = model.fit_transform(X)                                # X: (N, D) array
Y_new = model.transform(X_new)                            # conditional placement, reference fixed
pvals = model.novelty_pvalues(X_new)                      # finite-sample split-conformal p-values
novel = limune.benjamini_hochberg(pvals, alpha=0.10)      # rigorous FDR control
```
