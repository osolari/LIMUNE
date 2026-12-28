# Method & Theory

LIMUNE defines a single differentiable objective over 2-D or 3-D coordinates \(Y \in \mathbb{R}^{N \times m}\):

$$
\mathcal{L}(Y) \;=\; \mathrm{KL}\!\left(P \,\Vert\, Q_\nu(Y)\right) \;+\; \lambda\,\ell_{\mathrm{glob}}(Y),
$$

where \(\lambda \ge 0\) is a single generalised-Bayes learning rate weighing the multi-scale neighbour likelihood against the global distance-preservation loss.

<div class="limune-fig-frame" style="margin: 1.25rem 0 1.75rem 0;">
  <img src="../assets/figures/fig_geometric_intuition.png" alt="Geometric mechanism of LIMUNE clustering, global layout, sheet unrolling, and query placement">
  <div class="limune-fig-cap"><strong>Figure 2 (Geometric Intuition).</strong> (a) Fine-scale (\(K=15\)) attraction and mesoscale (\(K_{\max}\)) bridges balanced against the Student-\(t\) Parseval FFT repulsive potential \(-\nabla\log Z\). (b) Bipartite landmark stars (\(V\times\mathcal{L}\)) detach hub landmarks radially under \(N/L\) degree asymmetry, whereas LIMUNE's uniform-degree \(K_{\mathrm{glob}}\)-regular pair graph \(\mathcal{M}_{\mathrm{reg}}\) positions clusters without radial drift (+0.060 Spearman). (c) Shared intrinsic coarse geometry eliminates ambient fold shortcuts while Jacobi curvature preconditioning \(k_i/(k_i+\lambda h_i)\) damps near-isometric stiffness. (d) Damped diagonal Newton conditional MAP placement and split-conformal \(k\)-NN novelty contours.</div>
</div>

### Live Optimisation Animations

<div class="limune-fig-frame" style="margin: 1.0rem 0 1.25rem 0;">
  <img src="../assets/limune_swiss_roll_unroll.gif" alt="LIMUNE live 3-D Swiss roll unrolling animation">
  <div class="limune-fig-cap"><strong>Live Swiss-Roll Unrolling.</strong> Minimalist real LIMUNE optimisation trace: a 3-D Swiss roll smoothly rotates into the plane, triggers the 0.1 s Gauss <em>Theorema Egregium</em> screen (<code>r_flat = 1.000</code>, <code>stretch90 = 5.1x</code>), and uncoils live via regular-pair geodesic distances and Jacobi curvature preconditioning into a flat sheet (<code>t-Spearman 0.25 -&gt; 1.000</code>, <code>10-NN recall 0.48 -&gt; 0.87</code>).</div>
</div>

<div class="limune-fig-frame" style="margin: 1.0rem 0 1.5rem 0;">
  <img src="../assets/limune_clustering_comparison.gif" alt="Live clustering comparison: Local KL vs Bipartite Landmarks vs LIMUNE Regular Pairs">
  <div class="limune-fig-cap"><strong>Live Clustering &amp; Global Layout (From Random Init).</strong> Synchronised real traces on 3 macro-groups &times; 2 sister clusters in 16-D: local KL alone (<code>lam = 0</code>) scatters sister groups (Spearman 0.452), bipartite landmarks detach hub stars radially under \(N/L\) degree imbalance, and LIMUNE's symmetric regular pair graph recovers both tight clusters and exact macro-geometry (Spearman 0.960).</div>
</div>

## 1. Multi-Scale Neighbour Likelihood

Rather than committing to a single perplexity, LIMUNE forms a uniform mixture of entropic neighbour distributions across an adaptive 3-scale dyadic ladder:

$$
\mathcal{K} \;=\; \left\{15,\; \mathrm{round}\!\left(\sqrt{15 K_{\max}}\right),\; K_{\max}\right\}, \qquad K_{\max} = \min\!\left(240, \lfloor\sqrt{N}\rfloor\right).
$$

Fine scales (\(K \le k_d = 64\)) are solved on exact \(k\)-nearest neighbours; coarse scales use fixed random subsamples (\(k_c = 12\)). Averaging distributions over scales is equivalent to averaging their KL losses up to a constant (Proposition 4.1). Repulsion for the Student-\(t\) kernel \(w_{ij} = (1 + \|y_i - y_j\|^2/\nu)^{-(\nu+1)/2}\) is computed deterministically via 2-D/3-D Parseval particle-mesh FFT with exact corner self-term removal and exact summation for out-of-box points.

## 2. Regular Pair Graph vs Bipartite Landmarks

A key theoretical and empirical finding of this paper is **bipartite landmark hub overfitting**:

- On a naive bipartite star graph \(V \times \mathcal{L}\) with \(L = 128\) landmarks, each landmark participates in \(N - 1\) global pairs while each non-landmark participates in \(L\) pairs.
- This \(N/L\) degree imbalance exerts excessive radial gradient on landmarks (observed RMS radius ratio \(1.39\times\) on EMNIST), inflating landmark-only correlation while scrambling non-landmark pairs.
- **LIMUNE's solution (`pair_graph="regular"`):** Every point is paired with \(K_{\mathrm{glob}} = 64\) deterministic random peers, giving uniform expected vertex degree \(2 K_{\mathrm{glob}} = 128\) for all \(N\) points, zero hub drift, and \(O(N)\) chunked streaming up to \(N = 10^7\) on a single 24 GB GPU. Across 71 datasets, switching from bipartite landmarks to the regular pair graph gains **+0.060 Spearman**, **+0.034 DEMaP**, and **+0.007 \(R_{NX}\) AUC** (all \(> 2\) SE).

## 3. Monotone Rank-Copula & Measurement Models

Let \(d_p = \|y_i - y_j\|\) be the map distance and \(\delta_p\) the target distance (ambient Euclidean, graph-geodesic, or truncated commute-time diffusion) on pair \(p \in \mathcal{E}_{\mathrm{glob}}\).

- **Default rank-copula loss (`global_model="copula"`):** Transforms target distances to uniform empirical ranks \(u(\delta_p) \in (0, 1)\) and minimises \(\ell_{\mathrm{glob}}^{\mathrm{C}}(Y) = 1 - r_+(d, u(\delta))\), which is invariant to uniform scaling of \(Y\) and monotone transformations of high-dimensional distances.
- **Profile-Gaussian model (`global_model="gaussian"`):** Regresses target distance \(\delta\) on map distance \(d\) (\(\beta \ge 0\)), profiling to \(\tfrac12\log(1 - r_+^2)\). Reversing the regression direction collapses the map scale to zero (Proposition 4.4).
- **Log-normal model (`global_model="lognormal"`):** Ramsay's multiplicative log-distance model.

## 4. Diagonal Curvature & Jacobi Preconditioning

Because the global curvature grows as \((1 - r^2)^{-1}\) near isometry, step sizes tuned for KL stall or oscillate on flat or developable sheets. LIMUNE applies a diagonal Jacobi preconditioner:

$$
D_i \;=\; \frac{k_i}{k_i + \lambda h_i} \in (0, 1], \qquad \tilde{g}_i = D_i g_i,
$$

combining the local KL curvature \(k_i\) and global Gauss-Newton curvature \(h_i\). Every stationary point \(g = 0\) is preserved exactly (verified empirically: \(+0.000\) across all metrics on 71 ambient datasets, while lifting Swiss-roll 10-NN recall from 0.594 to 0.908).

## 5. Gauss-Developability Auto Target Selection

With `target="auto"`, LIMUNE applies a fast (~0.1 s), scale- and dimension-invariant intrinsic developability screen grounded in Gauss's Theorema Egregium. On a subsample (\(n \le 4{,}000\), \(k = 15\)), each major connected component (\(\ge 15\%\) of points) compares pairwise landmark geodesic distances \(D_G\) against both its 2-D classical-MDS fit \(D_{\mathrm{2D}}\) and ambient chords \(D_E\). It selects `"geodesic"` iff a component is intrinsically near-2-D flat (\(r_{\mathrm{flat}} = \mathrm{corr}(D_G, D_{\mathrm{2D}}) \ge 0.93\)) and extrinsically folded (\(\Delta r \ge 0.04\), \(q_{0.90}(D_G / D_E) \ge 1.60\)). Across MERIDIAN's 50-case unrolling battery, `LIMUNE(target="auto")` passes **22/26** coiled sheets (ahead of MERIDIAN 0.7's 21/26) with higher mean \(t\)-Spearman (**0.906 vs 0.866**) and **24/24** zero false unrolling on non-sheet controls.

## 6. Frozen Defaults (`gate3-freeze`)

| Setting | Frozen Default | Role |
| :--- | :--- | :--- |
| `lam` (\(\lambda\)) | `2.0` | Single local-versus-global trade-off weight |
| `nu` (\(\nu\)) | `1.0` | Student-\(t\) map kernel degrees of freedom |
| `target` | `"ambient"` | `"ambient"`, `"geodesic"`, `"diffusion"`, or `"auto"` |
| `global_model` | `"copula"` | Rank-copula (`"gaussian"`, `"lognormal"` optional) |
| `pair_graph` | `"regular"` (\(K_{\mathrm{glob}}=64\)) | Uniform-degree random pair graph (`"bipartite"` optional) |
| `max_scale` | `"adaptive"` | 3-scale ladder \(\{15, K_{\mathrm{mid}}, \min(240, \lfloor\sqrt{N}\rfloor)\}\) |
| `exaggeration` | `4.0 -> 1.0` (250 steps) | Parameter-free \(C^1\) cosine homotopy (\(\lambda_t = \rho_t\lambda\), \(\mu_t = 0.8 - 0.3\theta_t\)); exact \(\mathcal{L}(Y)\) after |
| `max_iter` | `750` | Delta-bar-delta + Jacobi preconditioning + trust region |
| `atlas_size` | `None` (optional `200_000`) | Full-\(N\) joint fit (`None`) or density-tempered 200k subsample + conditional MAP streaming |
