# Quickstart & Python API

## Installation

```bash
pip install limune
# Or from source with development and benchmark extras:
git clone https://github.com/osolari/LIMUNE.git
cd LIMUNE
pip install -e ".[dev,bench]"
pytest -q
```

LIMUNE runs on both CPU and CUDA GPUs (`device="auto"` automatically selects CUDA when available).

## Basic Embedding

```python
from limune import LIMUNE

# Frozen v1.2 default: lam=2.0, global_model="copula", pair_graph="regular", max_scale="adaptive", C1 homotopy
model = LIMUNE(lam=2.0, seed=0)
Y = model.fit_transform(X)          # (N, 2) float32 array
```

### Tuning the Single Trade-Off Knob \(\lambda\)

- `lam=0.0`: pure multi-scale neighbour embedding (highest local LCMC@10: 0.491 across 71 sets, exceeding MERIDIAN 0.7's 0.488).
- `lam=2.0` *(default)*: maximises all-scale \(R_{NX}\) AUC (#1 of 16 methods on dev and held-out).
- `lam=4.0` to `8.0`: emphasises global geometry (distance Spearman 0.815 to 0.842).

## Intrinsic Manifold Targets

```python
# Graph-geodesic target (unrolls developable sheets, e.g. Swiss roll, holed sheets)
Y_geo = LIMUNE(lam=2.0, target="geodesic", seed=0).fit_transform(X_sheet)

# Automatic Gauss-developability target selection (22/26 sheets, 24/24 zero false unrolling)
Y_auto = LIMUNE(lam=2.0, target="auto", seed=0).fit_transform(X)
```

## Mega-Scale 200k-Subsample Streaming (\(10^6\) to \(10^7\) Points)

```python
# Optional density-tempered 200k-point subsample + fused Triton conditional MAP projection
# (architecturally matching MERIDIAN 0.7's 200k-subsample mode above N = 250,000):
# 1M points in 19-35 s, 3M in 44.7 s, 10M in 138-155 s inside a flat 9.5 GB VRAM budget
model_big = LIMUNE(lam=2.0, atlas_size=200_000, novelty=False, seed=0)
Y_big = model_big.fit_transform(X_10M)
```

## Out-of-Sample Placement & Conformal Novelty Testing

```python
import limune

# Fit reference atlas (pooled conformal calibration)
model = limune.LIMUNE(lam=2.0, seed=0).fit(X_ref)

# Place unseen query points without moving the reference map
Y_query = model.transform(X_query)

# Pooled split-conformal p-values (Benjamini-Hochberg guarantees finite-sample FDR <= alpha)
p_pooled = model.novelty_pvalues(X_query)
is_novel = limune.benjamini_hochberg(p_pooled, alpha=0.10)

# Class-conditional Mondrian calibration (pass reference labels; Benjamini-Yekutieli FDR)
model_m = limune.LIMUNE(lam=2.0, seed=0).fit(X_ref, labels=y_ref)
p_mond = model_m.novelty_pvalues(X_query)
is_novel_mond = limune.benjamini_yekutieli(p_mond, alpha=0.10)
```

## Single-Cell `AnnData` Integration

```python
import scanpy as sc
from limune.anndata import run_limune

adata = sc.read_h5ad("atlas.h5ad")
run_limune(adata, use_rep="X_pca", key_added="X_limune", lam=2.0)
sc.pl.embedding(adata, basis="limune", color="cell_type")
```
