# Reproducibility & Artifact Provenance

Every number, table, and figure in the LIMUNE manuscript is generated programmatically from archived CSV outputs under `results/` with zero manual edits.

## 1. Cryptographic Freeze & Baseline Preservation

- **Pre-held-out freeze manifest:** `results/phase3_dev/gate3_freeze_manifest.json` records SHA-256 hashes of all ten `src/limune/*.py` files and both disjoint dataset lists (`71` dev, `32` held-out, overlap = `0`) prior to any held-out execution.
- **Baseline inventory manifest:** `results/baseline_runs_manifest.json` inventories all **15,125** `.npy` embeddings and **140** cached datasets stored on the GPU cluster NFS, plus SHA-256 digests of all 10 archived result CSVs.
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

# Compile the 46-page manuscript PDF
make -C docs/manuscripts paper

# Export docs assets and preview MkDocs site locally
python scripts/build_docs_assets.py
mkdocs serve
```

## Citation

```bibtex
@techreport{solari2026limune,
  author      = {Omid Shams Solari},
  title       = {Multi-Scale Neighbour Embedding with a Distance Likelihood for Local and Global Structure},
  institution = {sAIm Labs},
  year        = {2026},
  url         = {https://github.com/osolari/LIMUNE}
}
```
