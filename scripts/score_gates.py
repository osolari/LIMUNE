"""Score and audit Gate 1 (Phase 1 baseline replication) and Gate 2 (Phase 2 LIMUNE pilot).

    python scripts/score_gates.py gate1
    python scripts/score_gates.py gate2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from extra_data import PILOT  # noqa: E402
from make_jobs import DEV10, PHASE1_METHODS  # noqa: E402


def run_gate1() -> None:
    p1_sets = list(dict.fromkeys(DEV10 + list(PILOT)))
    out_dir = os.path.join(ROOT, "results", "phase1")
    os.makedirs(out_dir, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts", "score_suite.py"),
            "--data", *p1_sets,
            "--methods", *PHASE1_METHODS,
            "--out", out_dir,
        ],
        check=True,
    )

    mean_df = pd.read_csv(os.path.join(out_dir, "scores_mean.csv"))
    pub_path = os.path.join(ROOT, "bench", "anchormap", "results", "scores.csv")
    pub_df = pd.read_csv(pub_path)
    pub_sub = pub_df[pub_df["data"].isin(p1_sets) & pub_df["method"].isin(["anchormap", "meridian", "tsne", "dreams"])]
    pub_ren = pub_sub[["data", "method", "lcmc_raw", "trust", "knn10", "spearman", "demap", "centroid_spearman"]].rename(
        columns={c: f"pub_{c}" for c in ["lcmc_raw", "trust", "knn10", "spearman", "demap", "centroid_spearman"]}
    )
    merged = mean_df.merge(pub_ren, on=["data", "method"], how="left")
    gate1_csv = os.path.join(out_dir, "gate1_replication.csv")
    merged.to_csv(gate1_csv, index=False)

    print("\n=== Gate 1: Phase 1 16-dataset 3-seed mean scores ===")
    cols = ["lcmc_raw", "knn10", "trust", "cont", "spearman", "demap", "centroid_spearman", "rnx_auc"]
    summary = mean_df.groupby("method")[cols].mean().sort_values("rnx_auc", ascending=False)
    print(summary.round(4).to_string())

    am_check = merged[merged["method"] == "anchormap"].dropna(subset=["pub_lcmc_raw", "pub_spearman"])
    if not am_check.empty:
        dl = float((am_check["lcmc_raw"] - am_check["pub_lcmc_raw"]).mean())
        ds = float((am_check["spearman"] - am_check["pub_spearman"]).mean())
        print(
            f"\nAnchorMap replication vs published CSV ({len(am_check)} overlapping sets): "
            f"mean delta LCMC={dl:+.4f}, Spearman={ds:+.4f} (target within +-0.015)"
        )

    # Also score the 8 dev-safe PILOT datasets under MERIDIAN's 3,000-probe Table 1 protocol for Gate 2 comparison
    for d in PILOT:
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "pilot.py"), "score", "--data", d],
            check=True,
        )
    print(f"wrote {gate1_csv}")


def run_gate2() -> None:
    pilot_jsonl = os.path.join(ROOT, "runs", "pilot.jsonl")
    if not os.path.exists(pilot_jsonl):
        raise SystemExit(f"missing {pilot_jsonl}")
    rows = [json.loads(line) for line in open(pilot_jsonl) if line.strip()]
    df = pd.DataFrame(rows)
    df = df[df["data"].isin(PILOT)].drop_duplicates(["data", "method", "seed"], keep="last")

    out_dir = os.path.join(ROOT, "results", "phase2")
    os.makedirs(out_dir, exist_ok=True)
    metric_cols = [
        c for c in [
            "rnx_auc", "knn15_recall", "meso100_recall", "trust15", "cont15",
            "global_spearman", "centroid_spearman", "knn15_purity", "silhouette_2d",
            "t_spearman", "seconds",
        ]
        if c in df.columns
    ]
    per_ds = df.groupby(["data", "method"], as_index=False)[metric_cols].mean()
    per_ds.to_csv(os.path.join(out_dir, "pilot_per_dataset.csv"), index=False)

    arms = per_ds.groupby("method", as_index=False)[metric_cols].mean()
    counts = df.groupby("method", as_index=False).agg(
        n_datasets=("data", "nunique"),
        n_runs=("seed", "count"),
    )
    arms = counts.merge(arms, on="method").sort_values("rnx_auc", ascending=False)
    out_csv = os.path.join(out_dir, "pilot_arms.csv")
    arms.to_csv(out_csv, index=False)

    print("\n=== Gate 2: Phase 2 Pilot Summary (8 dev-safe PILOT datasets, 3 seeds) ===")
    print(arms.round(4).to_string(index=False))

    idx_df = arms.set_index("method")
    def_key = "limune-default" if "limune-default" in idx_df.index else "limune"
    if def_key in idx_df.index and "dreams" in idx_df.index:
        d_rec = float(idx_df.loc[def_key, "knn15_recall"] - idx_df.loc["dreams", "knn15_recall"])
        d_sp = float(idx_df.loc[def_key, "global_spearman"] - idx_df.loc["dreams", "global_spearman"])
        d_rnx = float(idx_df.loc[def_key, "rnx_auc"] - idx_df.loc["dreams", "rnx_auc"])
        pareto = (d_rec >= 0.0 and d_sp >= 0.0) and (d_rec > 0.0 or d_sp > 0.0)
        print(
            f"\nGate 2 Pareto check ({def_key} vs dreams): "
            f"d_knn15_recall={d_rec:+.4f}, d_global_spearman={d_sp:+.4f}, d_rnx_auc={d_rnx:+.4f} -> "
            f"{'PASS' if pareto else 'CHECK'}"
        )
    print(f"wrote {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gate", choices=["gate1", "gate2"])
    a = ap.parse_args()
    if a.gate == "gate1":
        run_gate1()
    else:
        run_gate2()


if __name__ == "__main__":
    main()
