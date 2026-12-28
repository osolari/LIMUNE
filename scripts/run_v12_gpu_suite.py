"""Non-destructive v1.2.0 LIMUNE-only 8-GPU benchmark updater.

Writes fresh v1.2.0 LIMUNE embeddings exclusively into ``runs_v12/`` (leaving ``runs/`` untouched)
and outputs updated CSVs and compact figure archives under ``results/v12_suite/`` while reusing
100% of cached external baseline rows (MERIDIAN 0.7, AnchorMap, DREAMS, NCVis+, t-SNE, UMAP, etc.).

Run inside the GPU container on an 8-GPU node:
    python scripts/run_v12_gpu_suite.py --gpus 0 1 2 3 4 5 6 7
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _read_list(path: Path) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("[v12]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _merge_suite_scores(
    cached_per_seed: Path,
    new_limune_per_seed: Path,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(cached_per_seed)
    # Keep all 15 external baselines untouched; replace only main 'limune' rows
    keep = base[base["method"] != "limune"].copy()
    fresh = pd.read_csv(new_limune_per_seed)
    fresh = fresh[fresh["method"] == "limune"].copy()
    merged = pd.concat([keep, fresh], ignore_index=True)
    per_p = out_dir / "scores_per_seed.csv"
    mean_p = out_dir / "scores_mean.csv"
    merged.to_csv(per_p, index=False)

    sys.path.insert(0, str(ROOT / "scripts"))
    from score_suite import aggregate_means

    aggregate_means(str(per_p), str(mean_p))
    print(f"[v12] merged {len(fresh)} fresh limune rows + {len(keep)} cached rows -> {mean_p}", flush=True)


def _update_core13(runs_v12: Path, cached_c13_csv: Path, out_csv: Path, gpu_id: str) -> None:
    """Recompute ONLY limune rows in core13_meridian_protocol.csv from runs_v12/ and cached runs/."""
    code = f"""
import os, sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = {str(ROOT)!r}
for sub in ("src", "bench", "bench/anchormap", "bench/meridian"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from data import load
from limune.knn import knn

prev = pd.read_csv({str(cached_c13_csv)!r})
keep = prev[prev["method"] != "limune"].copy()
datasets = list(prev["data"].unique())
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
new_rows = []
for d in datasets:
    X, y = load(d)
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    Xt = torch.as_tensor(Xf, device=dev)
    n = len(Xf)
    rng_p = np.random.default_rng(0)
    probes = np.sort(rng_p.choice(n, min(3000, n), replace=False))
    _, nn_hi = knn(Xt, 16, query=Xt[probes], method="exact")
    nn_hi_np = nn_hi[:, 1:].cpu().numpy()
    i_sp, j_sp = np.random.default_rng(0).integers(0, n, size=(2, 50000))
    m_sp = i_sp != j_sp
    i_sp, j_sp = i_sp[m_sp], j_sp[m_sp]
    dx = np.linalg.norm(Xf[i_sp].astype(np.float64) - Xf[j_sp], axis=1)

    for s in range(5):
        f_v12 = os.path.join({str(runs_v12)!r}, f"{{d}}_limune" + (f"_s{{s}}" if s else "") + ".npy")
        if not os.path.exists(f_v12):
            from limune import LIMUNE
            Y = LIMUNE(device="cuda" if torch.cuda.is_available() else "cpu", seed=s).fit_transform(Xf)
            np.save(f_v12, np.asarray(Y, dtype=np.float32))
        else:
            Y = np.load(f_v12).astype(np.float32)
        Yt = torch.as_tensor(Y, device=dev)
        _, nn_lo = knn(Yt, 16, query=Yt[probes], method="exact")
        nn_lo_np = nn_lo[:, 1:].cpu().numpy()
        r15 = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / 15.0 for a, b in zip(nn_hi_np, nn_lo_np)]))
        dy = np.linalg.norm(Y[i_sp].astype(np.float64) - Y[j_sp], axis=1)
        sp = float(spearmanr(dx, dy).statistic)
        pur = np.nan
        if y is not None and len(np.unique(y)) > 1:
            _, nn_all = knn(Yt, 16, query=Yt[probes], method="exact")
            nb = nn_all[:, 1:].cpu().numpy()
            pur = float((y[nb] == y[probes, None]).mean())
        new_rows.append(dict(data=d, method="limune", seed=s, knn15_recall=r15, global_spearman=sp, knn15_purity=pur))
    print(f"[v12 core13] {{d}} done", flush=True)

out = pd.concat([keep, pd.DataFrame(new_rows)], ignore_index=True)
out.to_csv({str(out_csv)!r}, index=False)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    _run([sys.executable, "-c", code], env=env)


def _update_rnx_and_gallery(runs_orig: Path, runs_v12: Path, out_root: Path, gpu_id: str) -> None:
    """Update rnx_curves.csv (LIMUNE curve only) and gallery_maps.npz + gallery_merroll_auto.npz."""
    code = f"""
import os, sys, shutil, tempfile
import numpy as np
import pandas as pd
import torch

ROOT = {str(ROOT)!r}
for sub in ("src", "bench", "bench/anchormap", "bench/meridian"):
    sys.path.insert(0, os.path.join(ROOT, sub))
from data import load
from limune import LIMUNE
import score_final, metrics as am_metrics

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Update gallery_merroll_auto.npz with v1.2 LIMUNE(target='auto')
Xm, _ = load("merroll")
Xm = np.ascontiguousarray(Xm, dtype=np.float32)
Ym_auto = LIMUNE(target="auto", seed=0, device="cuda" if torch.cuda.is_available() else "cpu").fit_transform(Xm)
# Score knn10 and demap using score_suite's UnifiedSide for exact protocol parity
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from score_suite import UnifiedSide
Xmt = torch.as_tensor(Xm, device=dev)
Ymt = torch.as_tensor(Ym_auto, device=dev)
idx0 = np.random.default_rng(0).choice(len(Xm), min(10000, len(Xm)), replace=False)
idx1 = np.random.default_rng(1).choice(len(Xm), min(10000, len(Xm)), replace=False)
sc0 = UnifiedSide(Xmt, idx0, 0, dev).score(Ymt)
sc1 = UnifiedSide(Xmt, idx1, 1, dev).score(Ymt)
knn10 = 0.5 * (sc0["knn10"] + sc1["knn10"])
demap = 0.5 * (sc0["demap"] + sc1["demap"])
auto_dir = os.path.join({str(out_root)!r}, "v02_auto")
os.makedirs(auto_dir, exist_ok=True)
np.savez_compressed(
    os.path.join(auto_dir, "gallery_merroll_auto.npz"),
    merroll_limune_auto=Ym_auto.astype(np.float32),
    knn10=np.float32(knn10),
    demap=np.float32(demap),
)
print(f"[v12] merroll auto: knn10={{knn10:.4f}} demap={{demap:.4f}}", flush=True)

# 2. Export gallery_maps.npz combining cached baselines in runs_orig with fresh limune in runs_v12
with tempfile.TemporaryDirectory() as td:
    for d in ["merroll", "mammoth", "mertree", "hydra", "immune", "mnist"]:
        for m in ["umap", "tsne", "anchormap", "meridian07"]:
            for suf in ("", "_s0"):
                src = os.path.join({str(runs_orig)!r}, f"{{d}}_{{m}}{{suf}}.npy")
                if os.path.exists(src):
                    os.symlink(src, os.path.join(td, f"{{d}}_{{m}}{{suf}}.npy"))
        for suf in ("", "_s0"):
            src = os.path.join({str(runs_v12)!r}, f"{{d}}_limune{{suf}}.npy")
            if os.path.exists(src):
                os.symlink(src, os.path.join(td, f"{{d}}_limune{{suf}}.npy"))
    np.save(os.path.join(td, "merroll_limune-auto.npy"), Ym_auto.astype(np.float32))
    import subprocess
    subprocess.run([
        sys.executable, os.path.join(ROOT, "scripts", "export_gallery_maps.py"),
        "--runs", td, "--out", os.path.join({str(out_root)!r}, "phase3_dev", "gallery_maps.npz")
    ], check=True)

# 3. Update rnx_curves.csv (replace ONLY limune rows on the 12 datasets)
rnx_src = os.path.join(ROOT, "results", "v02_atlas", "rnx_curves.csv")
if os.path.exists(rnx_src):
    rc = pd.read_csv(rnx_src)
    keep_rc = rc[rc["method"] != "limune"].copy()
    k_grid = sorted(rc["K"].unique())
    ds_rc = list(rc["data"].unique())
    new_rc = []
    for d in ds_rc:
        Xd, _ = load(d)
        Xd = np.ascontiguousarray(Xd, dtype=np.float32)
        f_y = os.path.join({str(runs_v12)!r}, f"{{d}}_limune.npy")
        if not os.path.exists(f_y):
            f_y = os.path.join({str(runs_v12)!r}, f"{{d}}_limune_s0.npy")
        if not os.path.exists(f_y):
            Yd = LIMUNE(seed=0, device="cuda" if torch.cuda.is_available() else "cpu").fit_transform(Xd)
            np.save(os.path.join({str(runs_v12)!r}, f"{{d}}_limune.npy"), Yd.astype(np.float32))
        else:
            Yd = np.load(f_y).astype(np.float32)
        n = len(Xd)
        sub = np.random.default_rng(0).choice(n, min(2000, n), replace=False)
        ns = len(sub)
        xs = torch.as_tensor(Xd[sub], device=dev)
        ys = torch.as_tensor(Yd[sub], device=dev)
        dh = torch.cdist(xs, xs); dh.fill_diagonal_(-1.0)
        dl = torch.cdist(ys, ys); dl.fill_diagonal_(-1.0)
        rk_h = am_metrics._rank_rows(dh)
        rk_l = am_metrics._rank_rows(dl)
        not_d = ~torch.eye(ns, dtype=torch.bool, device=dev)
        m_rk = torch.maximum(rk_h, rk_l)[not_d]
        q = torch.bincount(m_rk, minlength=ns).double().cumsum(0)
        for K in k_grid:
            if 1 <= int(K) < ns - 1:
                qnx = float(q[int(K)].item()) / (int(K) * ns)
                rnx = ((ns - 1) * qnx - int(K)) / (ns - 1 - int(K))
                new_rc.append(dict(data=d, method="limune", K=int(K), rnx=rnx))
    atlas_dir = os.path.join({str(out_root)!r}, "v02_atlas")
    os.makedirs(atlas_dir, exist_ok=True)
    pd.concat([keep_rc, pd.DataFrame(new_rc)], ignore_index=True).to_csv(os.path.join(atlas_dir, "rnx_curves.csv"), index=False)
    print("[v12] updated rnx_curves.csv", flush=True)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    _run([sys.executable, "-c", code], env=env)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3", "4", "5", "6", "7"])
    a = ap.parse_args()

    t0 = time.perf_counter()
    runs_orig = ROOT / "runs"
    runs_v12 = ROOT / "runs_v12"
    out_root = ROOT / "results" / "v12_suite"
    runs_v12.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Build LIMUNE-only job list for all 71 dev + 32 held-out datasets (5 seeds each = 515 embeddings)
    dev71 = _read_list(ROOT / "bench" / "anchormap" / "datasets71.txt")
    ho32 = _read_list(ROOT / "bench" / "datasets_heldout.txt")
    all_ds = list(dict.fromkeys(dev71 + ho32))
    job_file = ROOT / "jobs" / "v12_limune_all103.txt"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(
        "\n".join(
            f"{sys.executable} scripts/fit_suite.py --data {d} --methods limune --seeds 0 1 2 3 4 --skip-done"
            for d in all_ds
        )
        + "\n"
    )

    # Partition GPUs: 6 GPUs for the 103x5 suite queue, 1 GPU for unroll50, 1 GPU for stability + OOS
    if len(a.gpus) >= 8:
        suite_gpus = a.gpus[:6]
        unroll_gpu = a.gpus[6]
        stab_gpu = a.gpus[7]
    else:
        suite_gpus = a.gpus
        unroll_gpu = a.gpus[0]
        stab_gpu = a.gpus[-1]

    # Seed secondary outputs with cached external comparator rows (zero external baseline reruns!)
    sec_out = out_root / "phase4_secondary"
    auto_out = out_root / "v02_auto"
    sec_out.mkdir(parents=True, exist_ok=True)
    auto_out.mkdir(parents=True, exist_ok=True)

    cached_unroll = ROOT / "results" / "v02_auto" / "unroll50.csv"
    if cached_unroll.exists():
        u_df = pd.read_csv(cached_unroll)
        u_keep = u_df[~u_df["method"].str.startswith("limune")].copy()
        u_keep.to_csv(auto_out / "unroll50.csv", index=False)

    cached_stab = ROOT / "results" / "phase4_secondary" / "procrustes8.csv"
    if cached_stab.exists():
        s_df = pd.read_csv(cached_stab)
        s_keep = s_df[~s_df["method"].str.startswith("limune")].copy()
        s_keep.to_csv(sec_out / "procrustes8.csv", index=False)

    env_suite = os.environ.copy()
    env_suite["BENCH_RUNS"] = str(runs_v12)

    env_unroll = os.environ.copy()
    env_unroll["CUDA_VISIBLE_DEVICES"] = unroll_gpu

    env_stab = os.environ.copy()
    env_stab["CUDA_VISIBLE_DEVICES"] = stab_gpu

    print(f"[v12] Launching parallel GPU workers: suite={suite_gpus}, unroll={unroll_gpu}, stab/oos={stab_gpu}", flush=True)
    p_suite = subprocess.Popen(
        [sys.executable, "scripts/run_queue.py", "--jobs", str(job_file), "--slots", *suite_gpus],
        cwd=str(ROOT), env=env_suite,
    )
    p_unroll = None
    p_stab = None
    if len(a.gpus) >= 8:
        p_unroll = subprocess.Popen(
            [sys.executable, "scripts/exp_unroll_battery.py", "--out", str(auto_out), "--seeds", "0", "1", "2",
             "--methods", "limune_auto", "limune_geodesic", "limune_ambient"],
            cwd=str(ROOT), env=env_unroll,
        )
        p_stab = subprocess.Popen(
            [sys.executable, "scripts/exp_stability.py", "--out", str(sec_out), "--methods", "limune", "limune_rand"],
            cwd=str(ROOT), env=env_stab,
        )

    rc_suite = p_suite.wait()
    if rc_suite != 0:
        raise RuntimeError(f"suite queue failed with {rc_suite}")

    # Score Dev71 & Heldout32 on 2 GPUs in parallel while unroll/stab finish!
    print("[v12] Suite fits complete! Scoring Dev71 and Heldout32...", flush=True)
    tmp_dev = out_root / "_limune_only_dev"
    tmp_ho = out_root / "_limune_only_ho"
    e_s0 = os.environ.copy()
    e_s0["CUDA_VISIBLE_DEVICES"] = suite_gpus[0]
    e_s1 = os.environ.copy()
    e_s1["CUDA_VISIBLE_DEVICES"] = suite_gpus[1 % len(suite_gpus)]
    ps_dev = subprocess.Popen(
        [sys.executable, "scripts/score_suite.py", "--suite", "71", "--methods", "limune",
         "--runs", str(runs_v12), "--out", str(tmp_dev)],
        cwd=str(ROOT), env=e_s0,
    )
    ps_ho = subprocess.Popen(
        [sys.executable, "scripts/score_suite.py", "--suite", "heldout", "--methods", "limune",
         "--runs", str(runs_v12), "--out", str(tmp_ho)],
        cwd=str(ROOT), env=e_s1,
    )
    # Also run OOS (LIMUNE-only) on suite_gpus[2] and Core-13 + gallery/rnx on suite_gpus[3..4] in parallel!
    e_oos = os.environ.copy()
    e_oos["CUDA_VISIBLE_DEVICES"] = suite_gpus[2 % len(suite_gpus)]
    ps_oos = subprocess.Popen(
        [sys.executable, "scripts/exp_novelty_oos.py", "--out", str(sec_out), "--skip-novelty", "--limune-only",
         "--cached-oos", str(ROOT / "results" / "phase4_secondary" / "oos_displacement.csv")],
        cwd=str(ROOT), env=e_oos,
    )

    if ps_dev.wait() != 0 or ps_ho.wait() != 0:
        raise RuntimeError("score_suite failed")

    # Merge fresh LIMUNE scores with cached 15-baseline CSVs & run bench/stats.py
    dev_out = out_root / "phase3_dev"
    ho_out = out_root / "phase4_heldout"
    _merge_suite_scores(ROOT / "results" / "phase3_dev" / "scores_per_seed.csv", tmp_dev / "scores_per_seed.csv", dev_out)
    _merge_suite_scores(ROOT / "results" / "phase4_heldout" / "scores_per_seed.csv", tmp_ho / "scores_per_seed.csv", ho_out)

    _run([
        sys.executable, "bench/stats.py", str(dev_out / "scores_mean.csv"),
        "--datasets", "bench/anchormap/datasets71.txt",
        "--primary", "limune", "meridian07", "anchormap",
        "--out", str(dev_out),
    ])
    _run([
        sys.executable, "bench/stats.py", str(ho_out / "scores_mean.csv"),
        "--datasets", "bench/datasets_heldout.txt",
        "--dev-ranks", str(dev_out / "mean_ranks.csv"),
        "--primary", "limune", "meridian07", "anchormap",
        "--out", str(ho_out),
    ])

    # Run Core-13 & Gallery/RNX updates
    _update_core13(runs_v12, ROOT / "results" / "phase4_secondary" / "core13_meridian_protocol.csv",
                   sec_out / "core13_meridian_protocol.csv", suite_gpus[3 % len(suite_gpus)])
    _update_rnx_and_gallery(runs_orig, runs_v12, out_root, suite_gpus[4 % len(suite_gpus)])

    if p_unroll is None:
        _run([sys.executable, "scripts/exp_unroll_battery.py", "--out", str(auto_out), "--seeds", "0", "1", "2",
              "--methods", "limune_auto", "limune_geodesic", "limune_ambient"], env=env_unroll)
    else:
        if p_unroll.wait() != 0:
            raise RuntimeError("exp_unroll_battery failed")

    if p_stab is None:
        _run([sys.executable, "scripts/exp_stability.py", "--out", str(sec_out), "--methods", "limune", "limune_rand"], env=env_stab)
    else:
        if p_stab.wait() != 0:
            raise RuntimeError("exp_stability failed")

    if ps_oos.wait() != 0:
        raise RuntimeError("exp_novelty_oos failed")

    # Copy unroll_gallery.npz if generated
    if (auto_out / "unroll_gallery.npz").exists():
        shutil.copy2(auto_out / "unroll_gallery.npz", sec_out / "unroll_gallery.npz")

    print(f"[v12] ALL DONE in {time.perf_counter() - t0:.1f}s! Outputs in {out_root}", flush=True)


if __name__ == "__main__":
    main()
