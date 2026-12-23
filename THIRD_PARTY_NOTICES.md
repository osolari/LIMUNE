# Third-party code

## AnchorMap benchmark (`bench/anchormap/`)

Source: https://github.com/jacobgil/anchormap, commit `df7e45e187b1f86cfb62797b390cb072a72f3b5d`, folder `bench/`.
Licence: BSD 3-Clause, (c) 2026 Jacob Gildenblat and Jens Pahnke (`bench/anchormap/LICENSE`).

Vendored files: `README.md`, `data.py`, `prep_embed.py`, `metrics.py`, `score_final.py`, `score_tc.py`, `tables.py`,
`ranks71.py`, `run.py`, `competitors.sh`, `datasets71.txt`, `results/scores.csv`, `results/timing_warm.csv`.

Changes (each marked `LIMUNE:` in the source):

- `data.py`: data root is `$LIMUNE_DATA` or the repository's `data/` (was `bench/../data`); the cache folder is
  created on first use; MERIDIAN's core datasets from `bench/extra_data.py` and held-out datasets from
  `bench/heldout_data.py` are registered into `LOADERS`.
- `prep_embed.py`: data root is `$LIMUNE_DATA` or the repository's `data/`; falls back to `'cpu'` when CUDA is
  unavailable.
- `score_final.py`, `score_tc.py`, `run.py`: default runs folder is the repository's `runs/`.
- `score_final.py`: falls back to `'cpu'` when CUDA is unavailable.
- `score_tc.py`: parses multi-seed `<data>_<method>[_s<seed>].npy` files and glob patterns, matching `score_final.py`.
- `tables.py`: `ROOT` is the repository root.
- `run.py`: imports from its own folder; adds methods `limune`/`limunecpu` (this package, keyword options via
  `--opt`) and `meridian07` (requires meridian-embed 0.7.x).
- `results/`: unchanged; these are AnchorMap's published scores and must not be overwritten.

## MERIDIAN benchmarks (`bench/meridian/`)

Source: https://github.com/openevidence/meridian, commit `351828a6323eea71abae4c9e5ed9e758387301be`, folder `benchmarks/`.
Licence: MIT, (c) 2026 Alexander Tarashansky, OpenEvidence (`bench/meridian/LICENSE`).

Vendored files: `metrics.py`, `unroll_battery.py`, `scaling.py`, `novelty_splits.py`, `ablation.py`, `cpu_timing.py`.

Changes: `scaling.py` and `ablation.py` import `meridian` inside a `try` block so the data generators and helpers
import without meridian-embed installed.

## Code adapted into `src/limune/`

- `knn.py`: blocked exact kNN after MERIDIAN's `benchmarks/metrics.py::_exact_knn` (MIT).
- `anndata.py`: after MERIDIAN's `anndata.py` (MIT).
- `repulsion.py`: the robust-quantile grid box follows MERIDIAN's `robust_quantile_bounds` idea (MIT); the
  particle-mesh FFT scheme follows FIt-SNE (Linderman et al. 2019). Written anew for general degrees of freedom,
  exact self-term removal and exact handling of out-of-box points.
