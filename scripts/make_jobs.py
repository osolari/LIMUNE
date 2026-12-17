"""Write the jobs files for scripts/run_queue.py.

    python scripts/make_jobs.py        # jobs/phase1_baselines.txt, jobs/phase2_pilot.txt
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from extra_data import PILOT  # noqa: E402
from pilot import ARMS  # noqa: E402

# Phase 1: reproduce MERIDIAN v0.7.0 and current AnchorMap on 10 dev sets (+ the pilot sets), with the
# t-SNE and DREAMS references, 3 seeds; then score with the published scorer.
DEV10 = ["mnist", "fmnist", "kmnist", "usps", "coil20", "mammoth", "swissroll", "pbmc3k", "cnae9", "news20"]
BASELINES = ["meridian07", "anchormap", "tsne", "dreams"]
SEEDS = [0, 1, 2]


def main():
    os.makedirs(os.path.join(ROOT, "jobs"), exist_ok=True)
    with open(os.path.join(ROOT, "jobs", "phase1_baselines.txt"), "w") as f:
        f.write("# Phase 1: baselines on DEV10 + pilot sets (run.py appends to runs/results.csv; maps in runs/)\n")
        for d in DEV10 + [p for p in PILOT if p not in DEV10]:
            for m in BASELINES:
                f.write(f"python bench/anchormap/run.py --data {d} --methods {m} --seeds {' '.join(map(str, SEEDS))} --skip-done\n")
    with open(os.path.join(ROOT, "jobs", "phase2_pilot.txt"), "w") as f:
        f.write("# Phase 2 pilot: LIMUNE arms x MERIDIAN's core sets x 3 seeds (rows in runs/pilot.jsonl)\n")
        for d in PILOT:
            for arm in ARMS:
                for s in SEEDS:
                    f.write(f"python scripts/pilot.py fit --data {d} --arm {arm} --seed {s}\n")
    print("wrote jobs/phase1_baselines.txt and jobs/phase2_pilot.txt")


if __name__ == "__main__":
    main()
