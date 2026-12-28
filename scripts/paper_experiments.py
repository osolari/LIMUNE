"""Controlled experiments reported in the manuscript (CPU-sized; the benchmark suites are in jobs/).

    python scripts/paper_experiments.py fft roll digits novelty select --out results/paper

Each experiment writes CSV (and NPZ for maps) to --out. Seeds are fixed; timings depend on the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", os.path.join("bench", "meridian"), os.path.join("bench", "anchormap")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from limune import (  # noqa: E402
    LIMUNE,
    ConformalNovelty,
    benjamini_hochberg,
    benjamini_yekutieli,
    select_target,
)
from limune.repulsion import exact_fields, fft_fields, make_grid  # noqa: E402


def _recall(X, Y, k=10):
    from sklearn.neighbors import NearestNeighbors
    a = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    return float(np.mean([len(set(u) & set(v)) / k for u, v in zip(a, b)]))


def _rnx_auc(X, Y):
    import importlib.util
    spec = importlib.util.spec_from_file_location("am_metrics", os.path.join(ROOT, "bench", "anchormap", "metrics.py"))
    am = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(am)
    return am._rnx_auc(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32))


def _spearman_all_pairs(X, Y, n_pairs=200_000, seed=0):
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(X), (2, n_pairs))
    keep = i != j
    return float(spearmanr(np.linalg.norm(X[i[keep]] - X[j[keep]], axis=1),
                           np.linalg.norm(Y[i[keep]] - Y[j[keep]], axis=1)).statistic)


# ----------------------------------------------------------------------------------------------
def exp_fft(out):
    """Particle-mesh FFT repulsion against exact sums: error vs grid size, time vs N (1 CPU thread)."""
    g = torch.Generator().manual_seed(1)
    c = torch.randn(8, 2, generator=g) * 25
    Y = torch.cat([c[i] + 3 * torch.randn(510, 2, generator=g) for i in range(8)] + [300 * torch.randn(16, 2, generator=g)])
    n = Y.shape[0]
    rows = []
    for nu in (0.5, 1.0, 2.0):
        z, F = exact_fields(Y, Y, nu, self_index=torch.arange(n))
        Z = float(z.sum())
        for G in (64, 128, 256, 512, 1024):
            grid = make_grid(Y, nu, g_min=G, g_max=G)
            Z2, F2, info = fft_fields(Y, nu, grid=grid)
            cos = float((F2 * F).sum() / (F2.norm() * F.norm()))
            rows.append(dict(nu=nu, G=G, h=info["h"], n=n, n_out=info["n_out"], rel_err_Z=abs(float(Z2) - Z) / Z,
                             rel_err_F=float((F2 - F).norm() / F.norm()), cos_F=cos))
    pd.DataFrame(rows).to_csv(os.path.join(out, "fft_accuracy.csv"), index=False)

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trows = []
        for N in (1000, 2000, 4000, 8000, 16000, 32000):
            Yn = torch.randn(N, 2, generator=g) * (np.sqrt(N) / 4)
            grid_512 = make_grid(Yn, 1.0, g_min=512, g_max=512)
            # Warm kernel spectrum cache once before steady-state per-step timing
            fft_fields(Yn, 1.0, grid=grid_512)
            for method in ("exact", "fft"):
                if method == "exact" and N > 16000:
                    continue
                best = []
                for _ in range(3):
                    t = time.perf_counter()
                    if method == "exact":
                        exact_fields(Yn, Yn, 1.0, self_index=torch.arange(N))
                    else:
                        fft_fields(Yn, 1.0, grid=grid_512)
                    best.append(time.perf_counter() - t)
                trows.append(dict(N=N, method=method, seconds=min(best), threads=1))
        pd.DataFrame(trows).to_csv(os.path.join(out, "fft_timing.csv"), index=False)
    finally:
        torch.set_num_threads(prev_threads)


def exp_roll(out):
    """Swiss roll (MERIDIAN's generator): targets and the preconditioner, plus held-out placement."""
    from unroll_battery import roll, sheet_r2, t_spearman
    X, t, h = roll(3000, 0.05, 0)
    s = 0.5 * (t * np.sqrt(1 + t * t) + np.arcsinh(t))
    S = np.c_[s, h]
    arms = {
        "ambient": dict(target="ambient"),
        "geodesic, no preconditioner": dict(target="geodesic", precondition=False),
        "geodesic": dict(target="geodesic"),
        "diffusion": dict(target="diffusion"),
    }
    rows = [dict(arm="true sheet", r=np.nan, t_spearman=1.0, sheet_r2=1.0, recall10=_recall(X, S))]
    maps = {"X": X, "t": t, "h": h}
    base_kw = dict(lam=1.0, global_model="gauss", pair_graph="bipartite", max_scale="n/4", k_dense=32, max_iter=700, seed=0)
    for name, kw in arms.items():
        m = LIMUNE(**base_kw, **kw).fit(X)
        Y = m.embedding_.numpy()
        maps[name] = Y
        rows.append(dict(arm=name, r=m.global_params_["r"], t_spearman=t_spearman(Y, t), sheet_r2=sheet_r2(Y, t, h),
                         recall10=_recall(X, Y), n_iter=m.n_iter_, seconds=m.timings_["total"]))
    pd.DataFrame(rows).to_csv(os.path.join(out, "roll_targets.csv"), index=False)

    perm = np.random.default_rng(0).permutation(len(X))
    tr, te = perm[:2700], perm[2700:]
    from sklearn.neighbors import NearestNeighbors
    hrows = []
    for target in ("ambient", "geodesic", "diffusion"):
        m = LIMUNE(**base_kw, target=target).fit(X[tr])
        Yte = m.transform(X[te])
        maps[f"heldout {target}"] = Yte
        maps[f"fit {target}"] = m.embedding_.numpy()
        a = NearestNeighbors(n_neighbors=10).fit(X[tr]).kneighbors(X[te], return_distance=False)
        b = NearestNeighbors(n_neighbors=10).fit(m.embedding_.numpy()).kneighbors(Yte, return_distance=False)
        hrows.append(dict(
            target=target,
            heldout_recall10=float(np.mean([len(set(u) & set(v)) / 10 for u, v in zip(a, b)])),
            heldout_t_spearman=t_spearman(Yte, t[te]),
        ))
    pd.DataFrame(hrows).to_csv(os.path.join(out, "roll_heldout.csv"), index=False)
    np.savez_compressed(
        os.path.join(out, "roll_maps.npz"),
        tr=tr, te=te,
        **{k.replace(" ", "_").replace(",", ""): v for k, v in maps.items()},
    )


def exp_digits(out):
    """Digits: the lambda path of the local-global trade-off, SEA, log-normal, single scale, references."""
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE, trustworthiness
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32)
    rows, maps = [], {"y": y}

    def score(name, Y, family, lam=np.nan, extra=None):
        rows.append(dict(method=name, family=family, lam=lam, recall10=_recall(X, Y), rnx_auc=_rnx_auc(X, Y),
                         spearman=_spearman_all_pairs(X, Y), trust10=float(trustworthiness(X, Y, n_neighbors=10)),
                         **(extra or {})))

    ctrl_kw = dict(global_model="gauss", pair_graph="bipartite", max_scale="n/4", k_dense=32, max_iter=800, seed=0)
    for lam in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
        m = LIMUNE(lam=lam, **ctrl_kw).fit(X)
        Y = m.embedding_.numpy()
        maps[f"lam{lam}"] = Y
        score(f"LIMUNE lambda={lam:g}", Y, "LIMUNE gauss", lam, dict(n_iter=m.n_iter_, converged=m.converged_))
    m = LIMUNE(lam=1.0, affinity="sea", **ctrl_kw).fit(X)
    score("LIMUNE SEA lambda=1", m.embedding_.numpy(), "LIMUNE sea", 1.0, dict(n_iter=m.n_iter_, converged=m.converged_))
    m = LIMUNE(lam=1.0, global_model="lognormal", pair_graph="bipartite", max_scale="n/4", k_dense=32, max_iter=800, seed=0).fit(X)
    score("LIMUNE log-normal lambda=1", m.embedding_.numpy(), "LIMUNE lognormal", 1.0,
          dict(n_iter=m.n_iter_, converged=m.converged_))
    m = LIMUNE(lam=0.0, max_scale=[30], k_dense=32, max_iter=800, seed=0).fit(X)
    score("single scale (perplexity 30), lambda=0", m.embedding_.numpy(), "single scale", 0.0,
          dict(n_iter=m.n_iter_, converged=m.converged_))
    score("PCA", PCA(2, random_state=0).fit_transform(X), "PCA")
    Yt = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(X)
    maps["tsne"] = Yt
    score("t-SNE (scikit-learn, perplexity 30)", Yt, "t-SNE")
    pd.DataFrame(rows).to_csv(os.path.join(out, "digits_path.csv"), index=False)
    np.savez_compressed(os.path.join(out, "digits_maps.npz"), **{k.replace(".", "p"): v for k, v in maps.items()})


def exp_novelty(out, n_splits=20):
    """Split-conformal novelty on digits: classes 8 and 9 unseen; validity, power, BH and BY FDR."""
    from sklearn.datasets import load_digits

    from limune._utils import InputScaler
    X_raw, y = load_digits(return_X_y=True)
    rows = []
    for s in range(n_splits):
        rng = np.random.default_rng(s)
        known = np.flatnonzero(y < 8)
        novel = np.flatnonzero(y >= 8)
        perm = rng.permutation(known)
        ref, test_in = perm[: int(0.8 * len(perm))], perm[int(0.8 * len(perm)):]
        scaler = InputScaler("euclidean")
        X_ref = scaler.fit_transform(X_raw[ref], torch.device("cpu"))
        X_in = scaler.transform(X_raw[test_in], torch.device("cpu"))
        X_out = scaler.transform(X_raw[novel], torch.device("cpu"))
        for mode in ("pooled", "class-conditional"):
            cn = ConformalNovelty(k=10, cal_size=300, seed=s).fit(
                X_ref, y[ref] if mode == "class-conditional" else None
            )
            p_in, p_out = cn.pvalues(X_in), cn.pvalues(X_out)
            for a in (0.01, 0.05, 0.1, 0.2):
                rows.append(dict(split=s, mode=mode, alpha=a, fpr=float(np.mean(p_in <= a)),
                                 power=float(np.mean(p_out <= a))))
            p = np.r_[p_in, p_out]
            rej_bh = benjamini_hochberg(p, 0.1)
            fd_bh = rej_bh[: len(p_in)].sum()
            rej_by = benjamini_yekutieli(p, 0.1)
            fd_by = rej_by[: len(p_in)].sum()
            rows.append(dict(
                split=s, mode=mode, alpha=np.nan, bh_q=0.1,
                fdp=float(fd_bh / max(rej_bh.sum(), 1)),
                bh_power=float(rej_bh[len(p_in):].mean()),
                by_fdp=float(fd_by / max(rej_by.sum(), 1)),
                by_power=float(rej_by[len(p_in):].mean()),
            ))
    pd.DataFrame(rows).to_csv(os.path.join(out, "novelty_digits.csv"), index=False)


def exp_select(out):
    """Held-out target selection across four developable/curved sheets and four non-sheet controls."""
    from sklearn.datasets import load_digits, make_s_curve
    from unroll_battery import controls, roll, roll_plus_blobs
    X_roll, _, _ = roll(3000, 0.05, 0)
    X_hole, _, _ = roll(3600, 0.05, 0, hole="rect")
    X_scurve, _ = make_s_curve(3000, noise=0.05, random_state=0)
    X_mix, _, _ = roll_plus_blobs(n_roll=2000, n_blob=250, n_blobs=4, seed=0)
    c = controls(0)
    sets = {
        "Swiss roll": X_roll,
        "Swiss roll with hole": X_hole[:3000],
        "S-curve": X_scurve.astype(np.float32),
        "Roll + 4 clusters": X_mix,
        "Sphere": c["sphere"][:3000],
        "Torus": c["torus"][:3000],
        "Gaussian clusters (20-D)": c["clusters20d"][:3000],
        "Digits": load_digits().data.astype(np.float32),
    }
    rows = []
    for name, D in sets.items():
        probe = LIMUNE(lam=1.0, global_model="gauss", pair_graph="bipartite", max_scale="n/4", k_dense=32, max_iter=500, seed=0)
        res = select_target(probe, D, n_sub=3000, k_local=32, method="holdout")
        row = dict(data=name, n=min(len(D), 3000), choice=res["choice"],
                   **{f"auc_{k}": v for k, v in res["scores"].items()})
        for k, (d, se) in res["margins"].items():
            row[f"diff_{k}"], row[f"se_{k}"] = d, se
        rows.append(row)
        print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "target_selection.csv"), index=False)


EXPERIMENTS = {"fft": exp_fft, "roll": exp_roll, "digits": exp_digits, "novelty": exp_novelty, "select": exp_select}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+", choices=sorted(EXPERIMENTS))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paper"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for e in a.experiments:
        t = time.perf_counter()
        EXPERIMENTS[e](a.out)
        print(f"{e}: {time.perf_counter() - t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
