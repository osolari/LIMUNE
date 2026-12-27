"""Phase 4 secondary audit E9:
(1) Single-A10 GPU mega-scale benchmark (10^5 to 10^7 points on branch, nested, sheet, normal
    plus Forest Covertype 581,012 x 10), recording fit wall-clock time, peak allocated/reserved
    VRAM, exact float64 3,000-probe 15-NN recall across all N points, 50k-pair global Spearman,
    canvas occupancy, and 512x512 2-D density rasters (for the mega-scale figure panel).
(2) Warmed 8-core CPU paired races on mammoth (10k), immune (33.5k), and mnistpca (70k).
(3) Like-for-like 5-seed MERIDIAN Table 1 evaluation across MERIDIAN_CORE13.

    python scripts/exp_scaling.py --gpu-scale --cpu-races --core13 --out results/phase4_secondary
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap"), os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))


def _density_raster(Y: np.ndarray, bins: int = 512) -> np.ndarray:
    lo, hi = np.quantile(Y, [0.003, 0.997], axis=0)
    span = max(float((hi - lo).max()), 1e-12) * 1.04
    c = 0.5 * (lo + hi)
    edges_x = np.linspace(c[0] - 0.5 * span, c[0] + 0.5 * span, bins + 1)
    edges_y = np.linspace(c[1] - 0.5 * span, c[1] + 0.5 * span, bins + 1)
    H, _, _ = np.histogram2d(Y[:, 0], Y[:, 1], bins=[edges_x, edges_y])
    return H.T.astype(np.float32)


def run_gpu_scaling(
    out_dir: str,
    max_n: int = 10_000_000,
    methods: list[str] | None = None,
    seed_from_csv: str | None = None,
    only_dataset: str | None = None,
    only_n: int | None = None,
) -> None:
    from scaling import cover_type, evaluate, synthetic

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU scaling", flush=True)
        return
    methods = methods or ["limune", "meridian07", "anchormap"]
    csv_path = os.path.join(out_dir, "scaling_a10.csv")
    if os.path.exists(csv_path):
        rows = pd.read_csv(csv_path).to_dict("records")
    elif seed_from_csv and os.path.exists(seed_from_csv):
        # Reuse cached baseline rows (e.g. meridian07, anchormap) without re-running them
        prev = pd.read_csv(seed_from_csv)
        rows = prev[~prev["method"].isin(methods)].to_dict("records")
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    else:
        rows = []
    done = {(r["dataset"], int(r["n"]), r["method"]) for r in rows}
    rasters: dict[str, np.ndarray] = {}
    raster_path = os.path.join(out_dir, "scaling_density_maps.npz")
    if os.path.exists(raster_path):
        with np.load(raster_path) as z:
            rasters.update({k: z[k] for k in z.files})
    elif seed_from_csv:
        seed_npz = os.path.join(os.path.dirname(seed_from_csv), "scaling_density_maps.npz")
        if os.path.exists(seed_npz):
            with np.load(seed_npz) as z:
                rasters.update({k: z[k] for k in z.files if not any(k.endswith(f"_{m}") for m in methods)})

    sizes = [n for n in (100_000, 300_000, 1_000_000, 3_000_000, 10_000_000) if n <= max_n]
    specs: list[tuple[str, int]] = [("covtype", 581_012)]
    for n in sizes:
        specs.append(("branch", n))
    for kind in ("nested", "sheet", "normal"):
        for n in (1_000_000, max_n):
            if n <= max_n and (kind, n) not in specs:
                specs.append((kind, n))
    if only_dataset is not None:
        specs = [(k, n) for (k, n) in specs if k == only_dataset]
    if only_n is not None:
        specs = [(k, n) for (k, n) in specs if n == only_n]

    cache_dir = os.path.join(ROOT, "runs", "knn_scale_cache")
    os.makedirs(cache_dir, exist_ok=True)
    from pathlib import Path

    for kind, n_req in specs:
        todo_m = [m for m in methods if (kind, n_req, m) not in done]
        if not todo_m:
            continue
        if kind == "covtype":
            X, labels = cover_type()
        else:
            X, labels = synthetic(kind, n_req, d=48, seed=2026)
        n = len(X)
        cache_file = Path(cache_dir) / f"nx_{kind}_{n}.npy"

        for m in todo_m:
            if m == "anchormap" and n > 3_000_000:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            Y = None
            err_msg = ""
            try:
                if m == "limune":
                    from limune import LIMUNE
                    max_it = 600 if n >= 3_000_000 else 750
                    model = LIMUNE(device="cuda", seed=0, max_iter=max_it, novelty=False).fit(X)
                    Y = model.embedding_.cpu().numpy()
                elif m == "limune_atlas":
                    from limune import LIMUNE
                    model = LIMUNE(device="cuda", seed=0, atlas_size=200_000, novelty=False).fit(X)
                    Y = model.embedding_.cpu().numpy()
                elif m == "meridian07":
                    from meridian import MERIDIAN
                    Y = np.asarray(MERIDIAN(device="cuda", seed=42).fit_transform(X), dtype=np.float32)
                elif m == "anchormap":
                    from anchormap import AnchorMap
                    Y = np.asarray(AnchorMap(device="cuda", random_state=0).fit_transform(X), dtype=np.float32)
            except Exception as e:
                err_msg = repr(e)[:200]
                print(f"OOM/FAIL {kind} N={n:,} {m}: {err_msg}", flush=True)

            fit_s = round(time.perf_counter() - t0, 3)
            alloc_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            res_gb = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
            if Y is None:
                rows.append(dict(
                    dataset=kind, n=n, d=X.shape[1], method=m, status="failed",
                    fit_s=fit_s, peak_alloc_gb=alloc_gb, peak_reserved_gb=res_gb, error=err_msg,
                ))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                continue

            ev = evaluate(X, Y, labels, kind, probes=3000, cache=cache_file)
            row = dict(
                dataset=kind, n=n, d=X.shape[1], method=m, status="ok",
                fit_s=fit_s, peak_alloc_gb=alloc_gb, peak_reserved_gb=res_gb,
                **{k: round(v, 5) if isinstance(v, float) else v for k, v in ev.items()},
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(json.dumps(row), flush=True)

            if kind in ("covtype", "branch", "nested", "sheet") and n in (581_012, 1_000_000, 3_000_000, 10_000_000):
                rasters[f"{kind}_{n}_{m}"] = _density_raster(Y)
                if kind == "covtype" and "covtype_Y_limune" not in rasters and m == "limune":
                    idx_s = np.random.default_rng(0).choice(n, 40000, replace=False)
                    rasters["covtype_sub_Y_limune"] = Y[idx_s]
                    rasters["covtype_sub_y"] = labels[idx_s]
                np.savez_compressed(raster_path, **rasters)
            del Y
        del X, labels
        gc.collect()
        torch.cuda.empty_cache()


def run_cpu_races(out_dir: str, threads: int = 8, repeats: int = 3) -> None:
    import sklearn.utils as _sku
    import sklearn.utils.validation as _skv

    _orig_ca = _skv.check_array

    def _compat_ca(*args, **kw):
        if "force_all_finite" in kw:
            kw["ensure_all_finite"] = kw.pop("force_all_finite")
        return _orig_ca(*args, **kw)

    _skv.check_array = _compat_ca
    _sku.check_array = _compat_ca
    try:
        import umap.umap_ as _uu
        _uu.check_array = _compat_ca
    except Exception:
        pass
    for key in ("NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    from data import load
    from scipy.spatial import cKDTree

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from limune import LIMUNE
    builders: dict[str, object] = {
        "limune": lambda: LIMUNE(device="cpu", seed=0, novelty=False),
    }
    try:
        from meridian import MERIDIAN
        builders["meridian07"] = lambda: MERIDIAN(device="cpu", seed=42)
    except ImportError:
        pass
    try:
        from anchormap import AnchorMap
        builders["anchormap"] = lambda: AnchorMap(device="cpu", random_state=0, n_jobs=threads)
    except ImportError:
        pass
    try:
        import umap
        builders["umap"] = lambda: umap.UMAP(n_jobs=threads, random_state=None)
    except ImportError:
        pass
    try:
        import inspect

        import openTSNE.tsne as _otsne
        from openTSNE import TSNE
        if "X" not in inspect.signature(_otsne.gradient_descent.__call__).parameters and not getattr(_otsne.gradient_descent.__call__, "_limune_patched", False):
            _orig_gd_call = _otsne.gradient_descent.__call__

            def _patched_gd_call(self, *args, **kwargs):
                kwargs.pop("X", None)
                return _orig_gd_call(self, *args, **kwargs)

            _patched_gd_call._limune_patched = True
            _otsne.gradient_descent.__call__ = _patched_gd_call
        builders["tsne"] = lambda: TSNE(n_jobs=threads, random_state=0, negative_gradient_method="fft")
    except ImportError:
        pass

    warm = np.random.default_rng(0).normal(size=(4000, 20)).astype(np.float32)
    for fn in builders.values():
        try:
            m = fn()
            (m.fit(warm) if hasattr(m, "fit") and not hasattr(m, "fit_transform") else m.fit_transform(warm))
        except Exception:
            pass

    csv_path = os.path.join(out_dir, "cpu_races.csv")
    rows = []
    for dname in ("mammoth", "immune", "mnistpca"):
        try:
            X, labels = load(dname)
        except Exception as e:
            print(f"skip cpu_race {dname}: {e}", flush=True)
            continue
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        probes = np.random.default_rng(42).choice(len(Xf), min(3000, len(Xf)), replace=False)
        m_list = list(builders)
        for r in range(repeats):
            for m in m_list[::(-1 if r % 2 else 1)]:
                obj = builders[m]()
                t0 = time.perf_counter()
                if m == "tsne":
                    Y = np.asarray(obj.fit(Xf), dtype=np.float32)
                else:
                    Y = np.asarray(obj.fit_transform(Xf), dtype=np.float32)
                dt = round(time.perf_counter() - t0, 3)
                purity = float("nan")
                if labels is not None:
                    _, nb = cKDTree(Y).query(Y, k=16, workers=threads)
                    other = nb != np.arange(len(Xf))[:, None]
                    same = labels[nb] == labels[:, None]
                    hit = (same & other & (other.cumsum(1) <= 15)).sum(1) / 15.0
                    purity = float(hit[probes].mean())
                row = dict(data=dname, n=len(Xf), d=Xf.shape[1], method=m, repeat=r, threads=threads, fit_s=dt, purity15=purity)
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(json.dumps(row), flush=True)


def run_core13_protocol(out_dir: str, runs_dir: str) -> None:
    """Score saved 5-seed maps on MERIDIAN_CORE13 under MERIDIAN's exact Table 1 protocol."""
    from ablation import pieces_per_class
    from data import load
    from metrics import evaluate_embedding
    from unroll_battery import roll, sheet_r2, t_spearman

    from extra_data import MERIDIAN_CORE13

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    methods = ["limune", "limune-auto", "meridian07", "anchormap", "ncvisplus", "dreams", "tsne", "umap", "pacmap", "pca"]
    rows = []
    csv_path = os.path.join(out_dir, "core13_meridian_protocol.csv")

    for dname in MERIDIAN_CORE13:
        try:
            X, y = load(dname)
        except Exception as e:
            print(f"skip core13 {dname}: {e}", flush=True)
            continue
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        t_roll, h_roll = (roll(15000, 0.05, 0)[1:] if dname == "merroll" else (None, None))
        eval_y = y if (y is not None and dname not in ("merroll", "merscurve", "mammoth")) else None

        for m in methods:
            for s in range(5):
                f = os.path.join(runs_dir, f"{dname}_{m}" + (f"_s{s}" if s else "") + ".npy")
                if not os.path.exists(f):
                    continue
                Y = np.load(f).astype(np.float32)
                ev = evaluate_embedding(Xf, Y, eval_y, device=dev)
                pcs = float(pieces_per_class(Y, y)) if (y is not None and dname not in ("merroll", "merscurve")) else float("nan")
                row = dict(data=dname, method=m, seed=s, pieces_per_class=pcs, **ev)
                if t_roll is not None:
                    row["t_spearman"] = float(t_spearman(Y, t_roll))
                    row["sheet_r2"] = float(sheet_r2(Y, t_roll, h_roll))
                rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"core13  {dname:12s} scored", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase4_secondary"))
    ap.add_argument("--runs", default=os.environ.get("BENCH_RUNS") or os.path.join(ROOT, "runs"))
    ap.add_argument("--max-n", type=int, default=10_000_000)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--seed-from-csv", default=None)
    ap.add_argument("--only-dataset", default=None)
    ap.add_argument("--only-n", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gpu-scale", action="store_true")
    ap.add_argument("--cpu-races", action="store_true")
    ap.add_argument("--core13", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.gpu_scale:
        run_gpu_scaling(
            a.out, max_n=a.max_n, methods=a.methods, seed_from_csv=a.seed_from_csv,
            only_dataset=a.only_dataset, only_n=a.only_n,
        )
    if a.cpu_races:
        run_cpu_races(a.out, threads=a.threads, repeats=a.repeats)
    if a.core13:
        run_core13_protocol(a.out, a.runs)


if __name__ == "__main__":
    main()
