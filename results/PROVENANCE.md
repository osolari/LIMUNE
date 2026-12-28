# LIMUNE Benchmark Provenance & Artifact Reuse Guide

This document records the exact provenance of all cached datasets, baseline competitor runs,
and archived scores so that future LIMUNE iterations (e.g. Triton kernels or v0.2 algorithmic
refinements) can **re-run only LIMUNE** without ever re-fitting the 15 baseline methods.

## 1. Where Large Artifacts Live (Gitignored)

Large binary caches live on the shared GPU cluster NFS (`~/ws/workspace/projects/limune`) and
are intentionally excluded from git via `.gitignore`:

| Directory / File | Size (NFS) | Contents | How to pull locally |
| :--- | :---: | :--- | :--- |
| `data/` | ~16 GB | 140 cached dataset files (71 dev + 32 held-out + Core-13 + synthetic) | `./scripts/sync_artifacts.sh pull-data` |
| `runs/` | ~2.1 GB (`1.9 GB` tar.gz) | **15,125** `.npy` embeddings (16 methods × 5 seeds across Dev71 & Heldout32, 19 ablation arms × 71 × 5, Core-13 extras) | `./scripts/sync_artifacts.sh pull-zenodo 25701777` or `pull-runs` |
| `containers/` | ~11 GB | Pinned Apptainer `.sif` images (main PyTorch/CUDA + RAPIDS cuML) | Built via `Dockerfile` / `Dockerfile.gpu_ext` |
| `results/*/*.npz` | ~16 MB tar.gz | Compact figure archives (`gallery_maps.npz`, `unroll_gallery.npz`, `scaling_density_maps.npz`, `digits_maps.npz`, `roll_maps.npz`) | `./scripts/sync_artifacts.sh pull-zenodo 25701777` or `pull-npz` |
| `release_artifacts/` | ~1.92 GB (local, gitignored) | Zenodo `v1.2.0` (`10.5281/zenodo.25730245`), `v1.1.1` (`10.5281/zenodo.25701777`) & GitHub Release bundles (`runs_v1.1.tar.gz`, `figure_npz_v1.1.tar.gz`, `results_csv_v1.2.0.tar.gz`, `limune-paper-v1.2.0.pdf`, `limune-arxiv-v1.2.0.tar.gz`, `SHA256SUMS-v1.2.0.txt`) | Live at <https://doi.org/10.5281/zenodo.25730245> & GitHub Releases |

All tabular results (`results/**/*.csv`) and manifests (`results/**/*.json`) **are tracked in git**,
so every table, statistical test, and non-scatter figure is reproducible directly from this repo.

## 2. Cryptographic Freeze & Baseline Integrity

- **Pre-held-out code freeze:** `results/phase3_dev/gate3_freeze_manifest.json` records SHA-256
  digests of all 10 `src/limune/*.py` modules and both disjoint dataset lists (`datasets71.txt`,
  `datasets_heldout.txt`, overlap = 0) prior to any held-out execution.
- **Baseline inventory:** `results/baseline_runs_manifest.json` records exact seed counts
  (`355/355` on Dev71 and `160/160` on Held-out32 for all 16 methods) and SHA-256 digests of all
  10 archived result CSVs.
- **Vendored external harnesses:** AnchorMap (`df7e45e`, BSD-3-Clause) and MERIDIAN (`351828a`,
  MIT) are vendored under `bench/` with notices in `THIRD_PARTY_NOTICES.md`.

## 3. Re-running ONLY LIMUNE When Iterating

Because `scripts/score_suite.py` caches rows in `scores_per_seed.csv` keyed by `(data, method, seed, mtime)`,
and all 15 baseline competitors (`meridian07`, `anchormap`, `ncvisplus`, `dreams`, `tsne`, `umap`,
`pacmap`, `localmap`, `umato`, `trimap`, `phate`, `pca`, `torchdr_umap`, `cuml_umap`, `cuml_tsne`)
are permanently cached in `runs/*.npy` on NFS:

1. Never delete or overwrite non-`limune` files in `runs/`.
2. Generate a LIMUNE-only job list with `./scripts/rerun_limune_only.sh dev71 limune`.
3. Re-score incrementally with `python scripts/score_suite.py --suite 71 --methods limune --runs runs --out results/phase3_dev --skip-ari`
   (existing rows for the 15 baselines remain untouched and are re-aggregated automatically).
4. Recompute ranks and paired tests with `python bench/stats.py ...`, then regenerate tables and
   figures via `scripts/paper_tables.py` and `scripts/paper_figures.py`.

## 4. Versioned Experiment Archives (Non-Destructive)

Previous valid runs are never overwritten; new sweeps write to versioned directories while
reusing cached competitor rows:

- `results/phase3_dev/` & `results/phase4_heldout/`: frozen v1.0 16-method x 5-seed benchmarks
  and 19-arm ablations (`15,125` cached `.npy` maps).
- `results/phase4_secondary/`: archived v1.0 secondary audits (E6-E9), including the pure-PyTorch
  single-A10G scaling baseline (`scaling_a10.csv`, preserved intact).
- `results/v02_proto/`: stability-gated ablation prototypes on cached baselines (D.1 Voronoi
  supernode global term and D.3 wider `k_local=128` auto target selector; both rejected cleanly).
- `results/v02_triton/`: v1.1 fused Triton GPU kernel single-A10G scaling (`scaling_a10.csv` and
  `scaling_density_maps.npz`), re-running ONLY `limune` and reusing the archived `meridian07` and
  `anchormap` rows from `results/phase4_secondary/scaling_a10.csv`.
- `results/v02_auto/`: Gauss-developability `target="auto"` evaluation (`unroll50.csv`: 22/26
  sheets passed under `v1.2.0`, mean $t$-Spearman 0.906, 24/24 zero false unrolling, plus
  `gallery_merroll_auto.npz` for Figure 11 Row 1).
- `results/v02_atlas/`: v1.1 density-tempered 200k-atlas streaming scaling on isolated 1x A10G
  (`scaling_a10.csv` and `scaling_density_maps.npz`), running ONLY `limune_atlas`
  (`atlas_size=200_000`) and reusing all cached `limune` (full-N Triton), `meridian07`, and
  `anchormap` rows from `results/v02_triton/scaling_a10.csv`, plus scale-by-scale $R_{NX}(K)$
  spectra (`rnx_curves.csv`, 12 real datasets from cached runs) and landmark hub-inflation
  measurements (`bipartite_hub_drift.csv`).

- `results/archive_v1.1.1/`: permanent snapshot of all v1.1.1 CSVs and JSON manifests prior to
  introducing the v1.2.0 parameter-free $C^1$ raised-cosine early-exaggeration homotopy.
- `runs_v12/` (on GPU NFS): isolated v1.2.0 LIMUNE-only 5-seed embeddings across all 71 dev and
  32 held-out datasets plus all leave-one-out Dev 71 ablation arms (`runs/` remains untouched with
  all 15,125 v1.0/v1.1 baseline embeddings).

## 5. Compute Hardware Record

- **Primary benchmark & ablation runs:** NVIDIA A10G (24 GB, `a10x8-1` and `a10x4`) and NVIDIA L4 (24 GB, `l4x4`).
- **Isolated mega-scale $10^5$–$10^7$ scaling (`E9`):** Dedicated single NVIDIA A10G (24 GB, 768 GB host RAM, zero concurrent GPU workloads).
- **Warmed 8-core CPU races (`E9`):** Pinned `NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8` on `a10x4`.
- **Controlled CPU mechanism experiments (`sec:controlled`):** Apple M4 Pro, Python 3.12.
