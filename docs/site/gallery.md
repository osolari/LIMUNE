# Visual Gallery & 10-Million-Point Scaling

## Six-Benchmark Qualitative Gallery

Seed-0 embeddings (Procrustes-aligned per row) across six diverse structures: Swiss roll (15k), Mammoth (10k), hierarchical cluster tree (30k), Hydra single-cell atlas (28.0k), human immune atlas (25.4k), and MNIST (70k), paired with per-dataset 10-NN recall (solid bars), global distance correlation (hatched bars), and shift vectors across all 103 development and held-out datasets.

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_gallery.png" alt="Six-benchmark qualitative gallery and shift vectors">
  <div class="limune-fig-cap"><strong>Figure 11.</strong> Qualitative gallery comparing UMAP, t-SNE, AnchorMap, MERIDIAN 0.7 and LIMUNE (using <code>target="auto"</code> on Row 1 to match MERIDIAN's default automatic sheet unrolling: \(t\)-Spearman 1.000, DEMaP 0.984; ambient on Rows 2 to 6), plus paired shift vectors on \((Q_{\mathrm{local}}, \text{All-pairs Spearman})\) across all 71 development (filled) and 32 held-out (open) datasets (+0.024 mean \(\Delta Q_{\mathrm{local}}\) on 69/103 sets; +0.016 mean \(\Delta\) Spearman).</div>
</div>

## Developable Unrolling Stress Cases & \(10^7\)-Point Single-GPU Maps

Top two rows: 3-D stress manifolds from the 50-case unrolling battery and their LIMUNE geodesic embeddings (tall \(\times 3\) roll: \(t\)-Spearman 0.999; rectangular hole: 0.999; high-noise \(\sigma=1\) shortcut failure shared with MERIDIAN 0.7: 0.318; roll plus 4 blobs: 0.993). Bottom row: \(512 \times 512\) log-density rasters of LIMUNE fits on a single 24 GB NVIDIA A10G GPU at **10,000,000 points** (branching, nested cluster tree, curved sheet) plus real Forest Covertype (581k).

<div class="limune-fig-frame">
  <img src="../assets/figures/fig_unroll_megascale.png" alt="Unrolling stress cases and 10M-point density maps">
  <div class="limune-fig-cap"><strong>Figure 16.</strong> Geodesic unrolling stress cases (a to d) and single-A10G log-density maps up to \(10^7\) points (e to h). All four full-\(N\) \(10^7\)-point fits complete inside 15.4 to 17.7 GB peak allocated VRAM with flat global distance correlation (branching Spearman 0.914 at 10M; 0.926 with 200k-subsample streaming inside 9.5 GB VRAM).</div>
</div>
