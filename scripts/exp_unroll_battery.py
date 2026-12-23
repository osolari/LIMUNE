"""Phase 4 secondary audit E6: MERIDIAN's 50-case extended developable unrolling battery
(26 coiled-sheet stress cases + 24 non-sheet controls), comparing LIMUNE (target='auto',
'geodesic', 'ambient'), MERIDIAN 0.7, and AnchorMap, and saving 3D+2D coordinates for the
visual stress gallery (tall x3, rectangular hole, heavy noise sigma=1.0, roll + 4 clusters).

    python scripts/exp_unroll_battery.py --out results/phase4_secondary --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.datasets import make_s_curve, make_swiss_roll

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from unroll_battery import (  # noqa: E402
    CASES,
    EXTENDED,
    TARGET,
    controls,
    knn_purity,
    more_controls,
    roll,
    roll_plus_blobs,
    sheet_r2,
    t_spearman,
)

GALLERY_CASES = ("height_x3", "holed", "noise1.0", "roll+blobs")


def _global_sp(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(X), size=(2, 30000))
    m = i != j
    i, j = i[m], j[m]
    dx = np.linalg.norm(X[i].astype(np.float64) - X[j], axis=1)
    dy = np.linalg.norm(Y[i].astype(np.float64) - Y[j], axis=1)
    return float(spearmanr(dx, dy).statistic)


def _run_model(method: str, X: np.ndarray, seed: int, dev: str) -> tuple[np.ndarray, dict]:
    from limune import LIMUNE

    Xf = np.ascontiguousarray(X, dtype=np.float32)
    if method == "limune_auto":
        m = LIMUNE(target="auto", seed=seed, device=dev).fit(Xf)
        return m.embedding_.cpu().numpy(), {"chosen_target": m.target_}
    if method == "limune_geodesic":
        m = LIMUNE(target="geodesic", seed=seed, device=dev).fit(Xf)
        return m.embedding_.cpu().numpy(), {"chosen_target": "geodesic"}
    if method == "limune_ambient":
        m = LIMUNE(target="ambient", seed=seed, device=dev).fit(Xf)
        return m.embedding_.cpu().numpy(), {"chosen_target": "ambient"}
    if method == "meridian07":
        from meridian import MERIDIAN
        m = MERIDIAN(seed=42 + seed, device=dev).fit(Xf)
        return np.asarray(m.embedding_, dtype=np.float32), {"alpha_geo": float(getattr(m, "alpha_geo_", 0.0))}
    if method == "anchormap":
        from anchormap import AnchorMap
        Y = AnchorMap(device=dev, random_state=seed).fit_transform(Xf)
        return np.asarray(Y, dtype=np.float32), {}
    raise ValueError(method)


def _make_sheet_case(name: str, cases: dict, seed: int):
    if name.startswith("roll+blobs") or name == "two_rolls+blobs":
        X, t, lab = roll_plus_blobs(seed=seed, dim=50 if name.endswith("50d") else 3, two_rolls=name.startswith("two"))
        return X, t, None, lab
    if name == "s_curve":
        X, t = make_s_curve(15000, noise=0.05, random_state=seed)
        return X.astype(np.float32), t, X[:, 1].copy(), None
    if name == "sk_hole":
        X, t = make_swiss_roll(15000, noise=0.05, random_state=seed, hole=True)
        return X.astype(np.float32), t, X[:, 1].copy(), None
    X, t, h = roll(seed=seed, **cases[name])
    return X, t, h, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase4_secondary"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--methods", nargs="+", default=["limune_auto", "limune_geodesic", "limune_ambient", "meridian07", "anchormap"])
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "unroll50.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    done = set()
    rows_existing = []
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        rows_existing = prev.to_dict("records")
        done = set(zip(prev["case"], prev["method"], prev["seed"]))

    cases = dict(CASES, **EXTENDED)
    sheet_names = list(CASES) + ["roll+blobs", "s_curve"] + list(EXTENDED) + ["roll+blobs50d", "two_rolls+blobs", "sk_hole"]
    ctl_dict = dict(controls(0))
    ctl_dict.update({k + "_s1": v for k, v in controls(1).items()})
    ctl_dict.update(more_controls(0))

    rows = list(rows_existing)
    gallery_arrays: dict[str, np.ndarray] = {}

    for name in sheet_names:
        for seed in a.seeds:
            X = None
            for m in a.methods:
                if (name, m, seed) in done:
                    continue
                if X is None:
                    X, t, h, lab = _make_sheet_case(name, cases, seed)
                t0 = time.perf_counter()
                try:
                    Y, meta = _run_model(m, X, seed, dev)
                except Exception as e:
                    print("FAILED", name, m, seed, repr(e)[:200], flush=True)
                    continue
                dt = round(time.perf_counter() - t0, 3)
                row: dict[str, object] = dict(
                    kind="sheet", case=name, method=m, seed=seed, n=len(X), fit_s=dt,
                    chosen_target=meta.get("chosen_target", ""),
                    alpha_geo=meta.get("alpha_geo", float("nan")),
                )
                if lab is None:
                    tsp = float(t_spearman(Y, t))
                    sr2 = float(sheet_r2(Y, t, h)) if (h is not None and name != "s_curve") else float("nan")
                    row.update(t_sp=round(tsp, 5), sheet_r2=round(sr2, 5) if np.isfinite(sr2) else float("nan"), purity=float("nan"))
                else:
                    r_mask = lab == 0
                    t1 = t[0] if isinstance(t, tuple) else t
                    tsp = float(t_spearman(Y[r_mask], t1))
                    if isinstance(t, tuple):
                        tsp = min(tsp, float(t_spearman(Y[lab == -1], t[1])))
                    row.update(t_sp=round(tsp, 5), sheet_r2=float("nan"), purity=round(float(knn_purity(Y, lab)), 5))
                row["global_sp"] = round(_global_sp(X, Y, seed), 5)
                row["pass_case"] = bool(row["t_sp"] >= TARGET.get(name, 0.95))
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"sheet   {name:18s} {m:16s} s={seed} t_sp={row['t_sp']:.4f} pass={row['pass_case']} ({dt:.1f}s)", flush=True)

                if seed == 0 and name in GALLERY_CASES:
                    gallery_arrays[f"{name}_X"] = X[:, :3]
                    if lab is None:
                        gallery_arrays[f"{name}_c"] = np.asarray(t, dtype=np.float32)
                    else:
                        c_vec = np.zeros(len(X), dtype=np.float32)
                        t1 = t[0] if isinstance(t, tuple) else t
                        c_vec[lab == 0] = (t1 - t1.min()) / max(float(t1.max() - t1.min()), 1e-8)
                        c_vec[lab > 0] = -lab[lab > 0].astype(np.float32)
                        gallery_arrays[f"{name}_c"] = c_vec
                    gallery_arrays[f"{name}_{m}"] = Y

    for cname, X in ctl_dict.items():
        full_name = f"ctl:{cname}"
        for m in a.methods:
            if m == "limune_geodesic":
                continue
            if (full_name, m, 0) in done:
                continue
            t0 = time.perf_counter()
            try:
                Y, meta = _run_model(m, X, 0, dev)
            except Exception as e:
                print("FAILED", full_name, m, repr(e)[:200], flush=True)
                continue
            dt = round(time.perf_counter() - t0, 3)
            ct = meta.get("chosen_target", "")
            ag = meta.get("alpha_geo", float("nan"))
            if m == "limune_auto":
                passed = ct != "geodesic"
            elif m == "meridian07":
                passed = ag == 0.0
            else:
                passed = True
            row = dict(
                kind="control", case=full_name, method=m, seed=0, n=len(X), fit_s=dt,
                chosen_target=ct, alpha_geo=ag,
                t_sp=float("nan"), sheet_r2=float("nan"), purity=float("nan"),
                global_sp=round(_global_sp(X, Y, 0), 5), pass_case=bool(passed),
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"control {full_name:22s} {m:16s} target={ct or ag} sp={row['global_sp']:.4f} pass={passed}", flush=True)

    if gallery_arrays:
        np.savez_compressed(os.path.join(a.out, "unroll_gallery.npz"), **gallery_arrays)
        print("saved unroll_gallery.npz", flush=True)


if __name__ == "__main__":
    main()
