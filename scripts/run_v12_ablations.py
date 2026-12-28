"""Generate and/or score pure v1.2.0 leave-one-out ablation arms on Dev 71 into ``runs_v12/``.

Preserves ``runs/`` (all 15,125 v1.0/v1.1 maps) and ``results/archive_v1.1.1/`` untouched:
- ``limune-stepee`` is preserved verbatim from ``results/archive_v1.1.1/phase3_dev/scores_mean.csv``
  (discontinuous step early exaggeration, rho = 4 -> 1 at t = 250).
- ``limune-holdout`` preserves the v1.0/v1.1 held-out predictive target-selection arm.
- ``limune-ee1`` has exaggeration = 1.0 (theta_t = 0 identically; bit-identical across v1.1 and v1.2).
- ``limune-auto`` evaluates v1.2.0 ``LIMUNE(target="auto")`` (Gauss-developability screen): on datasets
  where ``select_target`` chooses ``"ambient"``, ``LIMUNE.fit`` is bit-identical to default ``limune``
  and reuses ``runs_v12/<data>_limune[_s<seed>].npy`` directly.
- The remaining 16 arms (``lam0``, ``lam0.5``, ``lam1``, ``lam1.5``, ``lam4``, ``lam8``, ``noprecond``,
  ``pcainit``, ``bipartite``, ``gauss``, ``lognormal``, ``n4scale``, ``single30``, ``nu0.5``,
  ``geodesic``, ``diffusion``, ``sea``) are fitted under the v1.2.0 C^1 cosine homotopy into ``runs_v12/``.

Usage:
    python scripts/run_v12_ablations.py prep          # create fast auto links & jobs/v12_ablations.txt
    python scripts/run_v12_ablations.py score         # score runs_v12/ & assemble ablations_mean.csv
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
for sub in ("src", "bench", "bench/anchormap", "scripts"):
    sys.path.insert(0, str(ROOT / sub))

FIT_ARMS = [
    "lam0",
    "lam0.5",
    "lam1",
    "lam1.5",
    "lam4",
    "lam8",
    "noprecond",
    "pcainit",
    "bipartite",
    "gauss",
    "lognormal",
    "n4scale",
    "single30",
    "nu0.5",
    "geodesic",
    "sea",
    "diffusion",
]


def _read_dev71() -> list[str]:
    out = []
    for line in (ROOT / "bench" / "anchormap" / "datasets71.txt").read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def cmd_prep() -> None:
    from data import load

    from limune import LIMUNE, select_target

    runs_v12 = ROOT / "runs_v12"
    runs_v12.mkdir(parents=True, exist_ok=True)
    dev71 = _read_dev71()
    dev_sel = "cuda" if torch.cuda.is_available() else "cpu"

    # Measure dataset sizes & handle limune-auto deterministically
    sizes: dict[str, int] = {}
    auto_non_ambient: list[str] = []
    for d in dev71:
        X, _ = load(d)
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        sizes[d] = len(Xf)
        # Check Gauss-developability choice across seeds 0..4
        need_fit_seeds = []
        for s in range(5):
            out_auto = runs_v12 / (f"{d}_limune-auto" + (f"_s{s}" if s else "") + ".npy")
            if out_auto.exists():
                continue
            choice = select_target(LIMUNE(target="auto", seed=s, device=dev_sel), Xf)["choice"]
            src_amb = runs_v12 / (f"{d}_limune" + (f"_s{s}" if s else "") + ".npy")
            if choice == "ambient" and src_amb.exists():
                shutil.copy2(src_amb, out_auto)
            else:
                need_fit_seeds.append(s)
        if need_fit_seeds:
            auto_non_ambient.append((d, need_fit_seeds))
            print(f"[v12-abl] auto non-ambient on {d}: seeds={need_fit_seeds}", flush=True)

    # Sort datasets largest-N first to eliminate tail stragglers across multi-node GPUs
    ordered_ds = sorted(dev71, key=lambda name: sizes[name], reverse=True)
    py = sys.executable
    lines: list[str] = []

    # 1. Put heavy diffusion jobs on large datasets (N >= 15,000) as per-seed jobs right at the front
    for d in ordered_ds:
        if sizes[d] >= 15_000:
            for s in range(5):
                lines.append(
                    f"BENCH_RUNS={runs_v12} {py} scripts/fit_suite.py --data {d} --methods limune-diffusion --seeds {s} --skip-done"
                )

    # 2. Put any non-ambient limune-auto fits next
    for d, seeds in auto_non_ambient:
        s_str = " ".join(map(str, seeds))
        lines.append(
            f"BENCH_RUNS={runs_v12} {py} scripts/fit_suite.py --data {d} --methods limune-auto --seeds {s_str} --skip-done"
        )

    # 3. Put remaining arms grouped in fast 4-arm batches per dataset (loads X once, keeps jobs granular across 16 GPUs)
    fast_arms = [a for a in FIT_ARMS if a != "diffusion"]
    batches = [fast_arms[i : i + 4] for i in range(0, len(fast_arms), 4)]
    for d in ordered_ds:
        for b in batches:
            m_str = " ".join(f"limune-{a}" for a in b)
            lines.append(
                f"BENCH_RUNS={runs_v12} {py} scripts/fit_suite.py --data {d} --methods {m_str} --seeds 0 1 2 3 4 --skip-done"
            )
        if sizes[d] < 15_000:
            lines.append(
                f"BENCH_RUNS={runs_v12} {py} scripts/fit_suite.py --data {d} --methods limune-diffusion --seeds 0 1 2 3 4 --skip-done"
            )

    job_file = ROOT / "jobs" / "v12_ablations.txt"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    # Clear old claims/logs for clean start if needed
    for ext in (".claims", ".logs"):
        p = job_file.with_suffix(job_file.suffix + ext)
        if p.exists():
            shutil.rmtree(p)
    job_file.write_text("\n".join(lines) + "\n")
    print(f"[v12-abl] wrote {len(lines)} jobs -> {job_file}", flush=True)


def cmd_score(gpus: list[str]) -> None:
    runs_v12 = ROOT / "runs_v12"
    out_dir = ROOT / "results" / "v12_suite" / "abl_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev71 = _read_dev71()

    # Shard scoring across available GPUs on this node for speed
    shards = [dev71[i :: len(gpus)] for i in range(len(gpus))]
    procs = []
    shard_dirs = []
    for idx, (gpu, ds_chunk) in enumerate(zip(gpus, shards)):
        if not ds_chunk:
            continue
        sd = out_dir / f"shard_{idx}"
        sd.mkdir(parents=True, exist_ok=True)
        shard_dirs.append(sd)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        cmd = [
            sys.executable,
            "scripts/score_suite.py",
            "--data",
            *ds_chunk,
            "--methods",
            "limune-*",
            "--runs",
            str(runs_v12),
            "--out",
            str(sd),
            "--skip-ari",
        ]
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT), env=env))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("score_suite shard failed")

    # Concatenate per-seed scores across shards
    per_dfs = [pd.read_csv(sd / "scores_per_seed.csv") for sd in shard_dirs if (sd / "scores_per_seed.csv").exists()]
    fresh_per = pd.concat(per_dfs, ignore_index=True)
    per_p = out_dir / "ablations_v12_per_seed.csv"
    mean_p = out_dir / "ablations_v12_mean.csv"
    fresh_per.to_csv(per_p, index=False)

    from score_suite import aggregate_means

    fresh_mean = aggregate_means(str(per_p), str(mean_p))

    # Assemble complete ablations_mean.csv:
    # 1. Default 'limune' (v1.2.0) from results/v12_suite/phase3_dev/scores_mean.csv (or results/phase3_dev/scores_mean.csv)
    dev_scores_p = ROOT / "results" / "v12_suite" / "phase3_dev" / "scores_mean.csv"
    if not dev_scores_p.exists():
        dev_scores_p = ROOT / "results" / "phase3_dev" / "scores_mean.csv"
    dev_sc = pd.read_csv(dev_scores_p)
    limune_default = dev_sc[dev_sc["method"] == "limune"].copy()

    # 2. Preserved arms from results/archive_v1.1.1/phase3_dev/:
    #    - 'limune-stepee': v1.1.1 default 'limune' (discontinuous step exaggeration)
    #    - 'limune-ee1': rho = 1 (bit-identical between v1.1.1 and v1.2.0)
    #    - 'limune-holdout': v1.1.1 'limune-auto' (held-out predictive target selection)
    arch_dev_p = ROOT / "results" / "archive_v1.1.1" / "phase3_dev" / "scores_mean.csv"
    arch_abl_p = ROOT / "results" / "archive_v1.1.1" / "phase3_dev" / "ablations_mean.csv"
    keep_frames = [limune_default, fresh_mean]
    if arch_dev_p.exists():
        arch_dev = pd.read_csv(arch_dev_p)
        stepee = arch_dev[arch_dev["method"] == "limune"].copy()
        stepee["method"] = "limune-stepee"
        keep_frames.append(stepee)
    if arch_abl_p.exists():
        arch_abl = pd.read_csv(arch_abl_p)
        ee1 = arch_abl[arch_abl["method"] == "limune-ee1"].copy()
        holdout = arch_abl[arch_abl["method"] == "limune-auto"].copy()
        holdout["method"] = "limune-holdout"
        keep_frames.extend([ee1, holdout])

    combined = pd.concat(keep_frames, ignore_index=True)
    combined = combined.drop_duplicates(["data", "method"], keep="first")
    final_out = ROOT / "results" / "v12_suite" / "phase3_dev" / "ablations_mean.csv"
    final_out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(final_out, index=False)
    print(
        f"[v12-abl] wrote {len(combined)} rows across {combined['method'].nunique()} methods -> {final_out}",
        flush=True,
    )
    print(combined.groupby("method")["data"].count().to_string(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "score"])
    ap.add_argument("--gpus", nargs="+", default=["0", "1", "2", "3", "4", "5", "6", "7"])
    a = ap.parse_args()
    if a.cmd == "prep":
        cmd_prep()
    else:
        cmd_score(a.gpus)


if __name__ == "__main__":
    main()
