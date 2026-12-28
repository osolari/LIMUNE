# Reproducibility & Artifact Provenance

Every number, table, and figure in the LIMUNE manuscript is generated programmatically from archived CSV outputs under `results/` with zero manual edits.

## 1. Cryptographic Freeze & Baseline Preservation

- **Pre-held-out freeze manifest:** `results/phase3_dev/gate3_freeze_manifest.json` records SHA-256 hashes of all ten `src/limune/*.py` files and both disjoint dataset lists (`71` dev, `32` held-out, overlap = `0`) prior to any held-out execution.
- **Baseline inventory manifest:** `results/baseline_runs_manifest.json` inventories all **15,125** `.npy` baseline embeddings (`runs/`) and **140** cached datasets stored on the GPU cluster NFS (archived on Zenodo at [`10.5281/zenodo.25730245`](https://doi.org/10.5281/zenodo.25730245) and [`10.5281/zenodo.25701777`](https://doi.org/10.5281/zenodo.25701777)), while `runs_v12/` stores the isolated `v1.2.0` LIMUNE embeddings without overwriting `runs/`.
- **Full provenance notes:** See `results/PROVENANCE.md` in the repository.

## 2. Syncing Large Artifacts from GPU Cluster NFS

Large binary caches (`data/` ~16 GB, `runs/` ~2.1 GB, Apptainer `containers/` ~11 GB, and dense scatter `.npz` archives ~13 MB) are gitignored so the repository remains fast and lightweight. Pull any subset with one command:

```bash
./scripts/sync_artifacts.sh status                      # inspect NFS sizes & counts
./scripts/sync_artifacts.sh pull-npz                    # fetch ~13 MB figure .npz archives
./scripts/sync_artifacts.sh pull-runs "*_limune*.npy"   # fetch specific cached embeddings
./scripts/sync_artifacts.sh pull-data "hydra*"          # fetch specific cached datasets
```

## 3. Single-Method Re-runs (Iterating on LIMUNE Only)

Because all 15 baseline competitors are permanently cached in `runs/*.npy` on NFS and `scripts/score_suite.py` caches scores keyed by `(data, method, seed, mtime)`, iterating on LIMUNE never requires re-running any baseline method:

```bash
# Generate LIMUNE-only jobs (15 baselines untouched)
./scripts/rerun_limune_only.sh dev71 limune_v02 "0 1 2 3 4 5 6 7"

# Incrementally score only the new LIMUNE tag against frozen baselines
python scripts/score_suite.py --suite 71 --methods limune_v02 --runs runs --out results/phase3_dev --skip-ari
```

## 4. Rebuilding Tables, Figures, Paper & Docs

```bash
# Regenerate all LaTeX tables from archived results/ CSVs
python scripts/paper_tables.py --results results --out docs/manuscripts/limune-paper/tables

# Regenerate all publication PDF figures
python scripts/paper_figures.py --results-root results --out docs/manuscripts/limune-paper/figures all

# Compile the manuscript PDF and standalone-verified arXiv bundle
make -C docs/manuscripts paper
./scripts/build_arxiv_bundle.sh

# Export docs assets and preview MkDocs site locally
python scripts/build_docs_assets.py
mkdocs serve
```

## Citation

```bibtex
@article{solari2026limune,
  author  = {Solari, Omid Shams},
  title   = {{LIMUNE}: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure},
  year    = {2026},
  doi     = {10.5281/zenodo.25730245},
  note    = {LIMUNE v1.2.0. Code and benchmarks: https://github.com/osolari/LIMUNE}
}
```
