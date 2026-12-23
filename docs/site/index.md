---
hide:
  - navigation
  - toc
---

<div class="limune-hero">
  <div class="limune-hero-grid">
    <div>
      <div class="limune-pill"><span class="limune-pill-dot"></span> v1.0 &middot; 16 Methods &middot; 103 Datasets &middot; 5 Seeds</div>
      <h1>One Objective for Local&nbsp;&amp;&nbsp;Global Embedding</h1>
      <p class="lead">
        <strong>LIMUNE</strong> (<em>Likelihood-Integrated MUlti-scale Neighbour Embedding</em>) combines a
        perplexity-free multi-scale neighbour likelihood with a symmetric regular-pair distance loss under a
        single interpretable trade-off weight \(\lambda\), with conditional out-of-sample placement and
        finite-sample conformal novelty testing.
      </p>
      <div class="limune-cta-row">
        <a class="limune-btn limune-btn-primary" href="benchmarks/">Explore Live Benchmarks</a>
        <a class="limune-btn limune-btn-secondary" href="assets/limune-paper.pdf" target="_blank">Read Paper PDF (v1.0)</a>
        <a class="limune-btn limune-btn-secondary" href="quickstart/">Quickstart &amp; API</a>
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
    <div class="limune-kpi-sub">First of 16 methods on both the 71-set dev suite (rank 1.41) and 32-set held-out suite (rank 1.56).</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val amber">0.805</div>
    <div class="limune-kpi-title">Held-Out Global Spearman</div>
    <div class="limune-kpi-sub">Leads AnchorMap (+0.010) and MERIDIAN 0.7 (+0.029); passes global non-inferiority on both suites.</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val emerald">&le; 0.049</div>
    <div class="limune-kpi-title">Novelty FDP at \(q = 0.10\)</div>
    <div class="limune-kpi-sub">Split-conformal BH holds nominal FDR on all 6 real atlases (vs MERIDIAN 0.7 up to 0.560).</div>
  </div>
  <div class="limune-kpi">
    <div class="limune-kpi-val">-0.22</div>
    <div class="limune-kpi-title">Zero Overfitting Gap</div>
    <div class="limune-kpi-sub">Overall rank improves from dev (5.50) to unseen held-out (5.27), while AnchorMap degrades (+0.44).</div>
  </div>
</div>

## Why LIMUNE?

Two-dimensional embeddings typically force an unstated compromise between local neighbourhoods (t-SNE, UMAP) and global distances (MDS, Isomap), or stack multi-phase schedules and dozens of tuned constants without a single objective. LIMUNE minimises one explicit function:

$$
\mathcal{L}(Y) \;=\; \mathrm{KL}\!\left(P \,\Vert\, Q_\nu(Y)\right) \;+\; \lambda\,\ell_{\mathrm{glob}}(Y).
$$

<div class="limune-feature-grid">
  <div class="limune-feature">
    <h3>1. Perplexity-Free Multi-Scale KL</h3>
    <p>Mixes adaptive dyadic neighbourhood scales \(\{15, K_{\mathrm{mid}}, K_{\max}\}\) with deterministic Parseval particle-mesh FFT repulsion, removing manual perplexity tuning.</p>
  </div>
  <div class="limune-feature">
    <h3>2. Regular Random Pair Graph</h3>
    <p>Replaces bipartite landmark stars (\(V \times \mathcal{L}\), which impose an \(N/L\) hub-degree drift) with a symmetric \(K_{\mathrm{glob}}\)-regular random pair graph, lifting Spearman by +0.059 across 71 sets while streaming in \(O(N)\) memory.</p>
  </div>
  <div class="limune-feature">
    <h3>3. Calibrated Conformal Inference</h3>
    <p>Places unseen points via damped Newton steps on the conditional objective (18.6% lower refit drift than MERIDIAN 0.7) and tests novelty via finite-sample split-conformal \(p\)-values.</p>
  </div>
</div>

## Quickstart

```python
from limune import LIMUNE, benjamini_hochberg

model = LIMUNE(lam=2.0, target="ambient", seed=0)   # target: "ambient", "geodesic", "diffusion", "auto"
Y = model.fit_transform(X)                          # X: (N, D) array
Y_new = model.transform(X_new)                      # conditional placement, reference fixed
pvals = model.novelty_pvalues(X_new)                # finite-sample split-conformal p-values
novel = benjamini_hochberg(pvals, q=0.10)           # rigorous FDR control
```
