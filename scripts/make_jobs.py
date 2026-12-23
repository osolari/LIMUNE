"""Write the job queues for Phases 1, 2, 3, and 4 executed by scripts/run_queue.py.

    python scripts/make_jobs.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from extra_data import PILOT  # noqa: E402
from pilot import ARMS  # noqa: E402

DEV10 = ["mnist", "fmnist", "kmnist", "usps", "coil20", "mammoth", "swissroll", "pbmc3k", "cnae9", "news20"]
PHASE1_METHODS = ["limune", "meridian07", "anchormap", "tsne", "dreams"]
MAIN_13 = [
    "limune", "meridian07", "anchormap", "ncvisplus", "dreams", "tsne",
    "umap", "pacmap", "localmap", "trimap", "pca", "umato", "phate",
]
MAIN_TORCHDR = ["torchdr_umap"]
EXT_2 = ["cuml_umap", "cuml_tsne"]
SEEDS3 = [0, 1, 2]
SEEDS5 = [0, 1, 2, 3, 4]


def _write(path: str, header: str, cmds: list[str]) -> None:
    with open(path, "w") as f:
        f.write(header + "\n")
        for c in cmds:
            f.write(c + "\n")
    print(f"wrote {os.path.relpath(path, ROOT):34s} ({len(cmds):5d} jobs)")


def main() -> None:
    jobs_dir = os.path.join(ROOT, "jobs")
    os.makedirs(jobs_dir, exist_ok=True)
    dev71 = open(os.path.join(ROOT, "bench", "anchormap", "datasets71.txt")).read().split()
    heldout32 = open(os.path.join(ROOT, "bench", "datasets_heldout.txt")).read().split()

    # Phase 1: baseline replication + LIMUNE sanity on DEV10 + dev-safe PILOT (3 seeds)
    p1_sets = list(dict.fromkeys(DEV10 + list(PILOT)))
    s3 = " ".join(map(str, SEEDS3))
    s5 = " ".join(map(str, SEEDS5))
    p1_cmds = [
        f"python scripts/fit_suite.py --data {d} --methods {m} --seeds {s3} --skip-done"
        for m in PHASE1_METHODS
        for d in p1_sets
    ]
    _write(os.path.join(jobs_dir, "phase1_baselines.txt"), "# Phase 1: Gate 1 baseline replication (3 seeds)", p1_cmds)

    # Phase 2: 18 LIMUNE arms on 8 dev-safe PILOT datasets (3 seeds, scored via MERIDIAN + R_NX protocol)
    p2_cmds = [
        f"python scripts/pilot.py fit --data {d} --arm {arm} --seed {s}"
        for d in PILOT
        for arm in ARMS
        for s in SEEDS3
    ]
    _write(os.path.join(jobs_dir, "phase2_pilot.txt"), "# Phase 2: Gate 2 LIMUNE pilot arms (3 seeds)", p2_cmds)

    # Phase 3a: 71 dev datasets x 14 main-container methods x 5 seeds (ordered by method family, GPU first)
    p3_main = [
        f"python scripts/fit_suite.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in MAIN_13
        for d in dev71
    ] + [
        f"python scripts/run_gpu_ext.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in MAIN_TORCHDR
        for d in dev71
    ]
    _write(os.path.join(jobs_dir, "phase3_dev_main.txt"), "# Phase 3: 71 dev sets x 14 main/TorchDR methods (5 seeds)", p3_main)

    # Phase 3b: 71 dev datasets x 2 RAPIDS cuML methods x 5 seeds
    p3_ext = [
        f"python scripts/run_gpu_ext.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in EXT_2
        for d in dev71
    ]
    _write(os.path.join(jobs_dir, "phase3_dev_gpu_ext.txt"), "# Phase 3: 71 dev sets x 2 RAPIDS cuML methods (5 seeds)", p3_ext)

    # Phase 3c: 71 dev datasets x non-default LIMUNE ablation arms x 5 seeds (default 'limune' is already in phase3_dev_main)
    abl_arms = [arm for arm in ARMS if arm != "default"]
    p3_abl = [
        f"python scripts/fit_suite.py --data {d} --methods limune-{arm} --seeds {s5} --skip-done"
        for arm in abl_arms
        for d in dev71
    ]
    _write(os.path.join(jobs_dir, "phase3_dev_ablations.txt"), "# Phase 3: 71 dev sets x LIMUNE ablation arms (5 seeds)", p3_abl)

    # Phase 4a: 32 held-out datasets x 14 main-container methods x 5 seeds (run ONLY after Gate 3 freeze!)
    p4_main = [
        f"python scripts/fit_suite.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in MAIN_13
        for d in heldout32
    ] + [
        f"python scripts/run_gpu_ext.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in MAIN_TORCHDR
        for d in heldout32
    ]
    _write(os.path.join(jobs_dir, "phase4_heldout_main.txt"), "# Phase 4: 32 held-out sets x 14 main/TorchDR methods (5 seeds)", p4_main)

    # Phase 4b: 32 held-out datasets x 2 RAPIDS cuML methods x 5 seeds
    p4_ext = [
        f"python scripts/run_gpu_ext.py --data {d} --methods {m} --seeds {s5} --skip-done"
        for m in EXT_2
        for d in heldout32
    ]
    _write(os.path.join(jobs_dir, "phase4_heldout_gpu_ext.txt"), "# Phase 4: 32 held-out sets x 2 RAPIDS cuML methods (5 seeds)", p4_ext)


if __name__ == "__main__":
    main()
