"""Pre-registered 32-dataset held-out suite loaders (strictly disjoint from datasets71.txt and Phase 2 PILOT).

Names deliberately avoid underscores so ``<data>_<method>[_s<seed>].npy`` parses unambiguously.
Categories:
  - 8 single-cell RNA-seq atlases (50-component PCA): pancreas, hydra, immune, heart, lungatlas,
    pbmc5k, neuron10k, mouseheart10k
  - 8 foundation-model embeddings (text & vision): bgearxiv, e5medical, minilmimdb, qwenyelp,
    clipstl10, dinostl10, clipsvhn, dinosvhn (cached via scripts/fetch_manual_data.py --embeds)
  - 10 OpenML tabular/physical/sensor sets: svhn20k, drybean, htru2, phoneme, electricity,
    miniboone, higgs35k, bankmarketing, sylva, gina
  - 6 manifolds with known intrinsic geometry: merroll, swissrollhole, twinpeaks, severedsphere,
    helicoid12k, branching30k
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

TENX_URLS = {
    "pbmc5k": "https://cf.10xgenomics.com/samples/cell-exp/3.0.2/5k_pbmc_v3/5k_pbmc_v3_filtered_feature_bc_matrix.h5",
    "neuron10k": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/neuron_10k_v3/neuron_10k_v3_filtered_feature_bc_matrix.h5",
    "mouseheart10k": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/heart_10k_v3/heart_10k_v3_filtered_feature_bc_matrix.h5",
}

# (OpenML dataset name or integer data_id, version, cap)
HELDOUT_OPENML: dict[str, tuple[str | int, int | None, int | None]] = {
    "htru2": (45558, None, None),            # HTRU2 pulsar candidates (17,898 x 8, 2 classes)
}

# HuggingFace inria-soda/tabular-benchmark (Grinsztajn et al., NeurIPS 2022) — zero OpenML outage dependency
HELDOUT_HF_TABULAR: dict[str, tuple[str, int | None]] = {
    "pol": ("clf_num/pol.csv", None),
    "electricity": ("clf_num/electricity.csv", 30000),
    "miniboone": ("clf_num/MiniBooNE.csv", 35000),
    "higgs35k": ("clf_num/Higgs.csv", 35000),
    "bankmarketing": ("clf_num/bank-marketing.csv", 30000),
    "jannis": ("clf_num/jannis.csv", 35000),
    "eyemovements": ("clf_num/eye_movements.csv", None),
}


def _bands(t: np.ndarray, k: int = 8) -> np.ndarray:
    return np.minimum((np.argsort(np.argsort(t)) * k) // len(t), k - 1).astype(np.int64)


def _tenx_pca50(key: str) -> tuple[np.ndarray, None]:
    """Same library-size + log1p + top-2000 HVG + clipped z-score + 50-PCA pipeline as data.pbmc10k."""
    import h5py
    from data import ROOT
    from scipy.sparse import csc_matrix

    os.makedirs(ROOT, exist_ok=True)
    path = os.path.join(ROOT, f"{key}_raw.h5")
    if not os.path.exists(path):
        req = urllib.request.Request(TENX_URLS[key], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        M = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
    C = M.T.tocsr().astype(np.float32)
    lib = np.maximum(np.asarray(C.sum(1)).ravel(), 1.0)
    C = C.multiply(1e4 / lib[:, None]).tocsr()
    C.data = np.log1p(C.data)
    mu = np.asarray(C.mean(0)).ravel()
    var = np.asarray(C.multiply(C).mean(0)).ravel() - mu ** 2
    top = np.argsort(var)[::-1][:min(2000, C.shape[1])]
    X = C[:, top].toarray()
    X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -10, 10)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return (U[:, :50] * S[:50]).astype(np.float32), None


def _openml_numeric(spec: str | int, version: int | None, cap: int | None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    from data import ROOT, _fetch_openml, _uniq_rows

    kw = dict(as_frame=True, parser="auto", data_home=os.path.join(ROOT, "sklearn"))
    if isinstance(spec, int):
        try:
            d = _fetch_openml(data_id=spec, **kw)
        except Exception:
            # Fallback by name if data_id redirects differently
            alt = {42769: "Dry_Bean_Dataset", 45558: "HTRU2"}.get(spec)
            if alt is None:
                raise
            d = _fetch_openml(name=alt, **kw)
    else:
        d = _fetch_openml(name=spec, version=version or 1, **kw)
    df = d.data
    num = df.select_dtypes(["number", "bool"]).astype(np.float32)
    if num.shape[1] == 0:
        num = df.apply(lambda col: col.astype("category").cat.codes).astype(np.float32)
    X = num.to_numpy(np.float32)
    if np.isnan(X).any():
        col_means = np.nanmean(X, axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        X = np.where(np.isnan(X), col_means, X)
    if cap and len(X) > cap:
        p = np.sort(np.random.default_rng(seed).choice(len(X), cap, replace=False))
        X_sub = X[p]
        t_sub = np.asarray(d.target)[p]
    else:
        X_sub = X
        t_sub = np.asarray(d.target)
    keep = X_sub.std(0) > 1e-5
    X_sub = X_sub[:, keep]
    X_sub = (X_sub - X_sub.mean(0)) / (X_sub.std(0) + 1e-6)
    _, y = np.unique(t_sub.astype(str), return_inverse=True)
    return _uniq_rows(X_sub.astype(np.float32), y.astype(np.int64))


def swissrollhole(n: int = 15000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_swiss_roll
    X, t = make_swiss_roll(n, noise=0.05, random_state=seed, hole=True)
    return X.astype(np.float32), _bands(t)


def twinpeaks(n: int = 12000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    y = rng.uniform(-1.0, 1.0, n)
    z = np.sin(np.pi * x) * np.tanh(3.0 * y)
    X = np.c_[x, y, z] + rng.normal(0.0, 0.03, (n, 3))
    return X.astype(np.float32), _bands(x + y)


def severedsphere(n: int = 12000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts, phis = [], []
    while sum(len(p) for p in pts) < n:
        u = rng.uniform(0.55, np.pi - 0.55, n)       # remove polar caps
        v = rng.uniform(0.0, 2.0 * np.pi - 0.55, n)  # cut open longitudinal seam
        X_c = np.c_[np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)]
        pts.append(X_c)
        phis.append(v)
    X = np.concatenate(pts)[:n] + rng.normal(0.0, 0.02, (n, 3))
    phi = np.concatenate(phis)[:n]
    return X.astype(np.float32), _bands(phi)


def helicoid12k(n: int = 12000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 4.0 * np.pi, n)
    r = rng.uniform(-1.2, 1.2, n)
    X = np.c_[r * np.cos(a), r * np.sin(a), 0.45 * a] + rng.normal(0.0, 0.03, (n, 3))
    return X.astype(np.float32), _bands(a)


def branching30k() -> tuple[np.ndarray, np.ndarray]:
    from scaling import branching
    X, y = branching(30000, d=48, seed=2026)
    return X.astype(np.float32), y.astype(np.int64)


def _drybean_uci() -> tuple[np.ndarray, np.ndarray]:
    """Official UCI Dry Bean Dataset (13,611 x 16, 7 classes; archive.ics.uci.edu id=602)."""
    import io
    import zipfile

    import pandas as pd
    from data import ROOT, _uniq_rows

    os.makedirs(ROOT, exist_ok=True)
    cache_p = os.path.join(ROOT, "drybean_uci.npz")
    if os.path.exists(cache_p):
        z = np.load(cache_p)
        return z["X"].astype(np.float32), z["y"].astype(np.int64)
    url = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith((".xlsx", ".arff", ".csv")))
        data_bytes = zf.read(member)
    if member.lower().endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(data_bytes))
    elif member.lower().endswith(".arff"):
        from scipy.io import arff
        arr, _ = arff.loadarff(io.StringIO(data_bytes.decode("utf-8", errors="ignore")))
        df = pd.DataFrame(arr)
    else:
        df = pd.read_csv(io.BytesIO(data_bytes))
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col]).apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    _, y = np.unique(df[target_col].astype(str).to_numpy(), return_inverse=True)
    X, y = _uniq_rows(X.astype(np.float32), y.astype(np.int64))
    np.savez(cache_p, X=X, y=y)
    return X, y


def _hf_tabular(name: str, filename: str, cap: int | None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Load numeric tabular benchmark from HuggingFace inria-soda/tabular-benchmark."""
    import io

    import pandas as pd
    from data import ROOT, _uniq_rows

    os.makedirs(ROOT, exist_ok=True)
    cache_p = os.path.join(ROOT, f"hf_tab_{name}.npz")
    if os.path.exists(cache_p):
        z = np.load(cache_p)
        return z["X"].astype(np.float32), z["y"].astype(np.int64)
    url = f"https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/main/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=180) as r:
        df = pd.read_csv(io.BytesIO(r.read()))
    target_col = df.columns[-1]
    X_df = df.drop(columns=[target_col]).select_dtypes(["number", "bool"]).astype(np.float32)
    X = X_df.to_numpy(np.float32)
    if np.isnan(X).any():
        cm = np.where(np.isfinite(np.nanmean(X, axis=0)), np.nanmean(X, axis=0), 0.0)
        X = np.where(np.isnan(X), cm, X)
    t_arr = df[target_col].to_numpy()
    if cap and len(X) > cap:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), cap, replace=False))
        X, t_arr = X[idx], t_arr[idx]
    keep = X.std(0) > 1e-5
    X = X[:, keep]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    _, y = np.unique(t_arr.astype(str), return_inverse=True)
    X, y = _uniq_rows(X.astype(np.float32), y.astype(np.int64))
    np.savez(cache_p, X=X, y=y)
    return X, y


def register(LOADERS: dict, extra_mod) -> None:
    LOADERS["lungatlas"] = lambda: extra_mod._h5ad("lungatlas")
    LOADERS["drybean"] = _drybean_uci
    for k in TENX_URLS:
        LOADERS[k] = (lambda key=k: _tenx_pca50(key))
    for k, (spec, ver, cap) in HELDOUT_OPENML.items():
        LOADERS[k] = (lambda s=spec, v=ver, c=cap: _openml_numeric(s, v, c))
    for k, (fname, cap) in HELDOUT_HF_TABULAR.items():
        LOADERS[k] = (lambda nm=k, fn=fname, c=cap: _hf_tabular(nm, fn, c))
    LOADERS.update(
        swissrollhole=swissrollhole,
        twinpeaks=twinpeaks,
        severedsphere=severedsphere,
        helicoid12k=helicoid12k,
        branching30k=branching30k,
    )
