"""Build the dataset cache (data/<name>.npz) and report what still needs a manual download.

    python scripts/fetch_data.py --set 71        # AnchorMap's dev suite
    python scripts/fetch_data.py --set pilot     # MERIDIAN's core sets (bench/extra_data.PILOT)
    python scripts/fetch_data.py mnist digits    # by name

Text, LLM and image-embedding sets need ``python bench/anchormap/prep_embed.py`` first (GPU,
``transformers``). Several sets read local files (mammoth_3d.json, pbmc3k_processed.h5ad,
coil-20-proc.zip, CIFAR10-resnet50.npy, the single-cell .h5ad files): the report lists them.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench", "anchormap"))
sys.path.insert(0, os.path.join(ROOT, "bench"))

import data  # noqa: E402

import extra_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--set", choices=["71", "pilot", "heldout", "all"], default=None)
    a = ap.parse_args()
    names = list(a.names)
    if a.set in ("71", "all"):
        names += open(os.path.join(ROOT, "bench", "anchormap", "datasets71.txt")).read().split()
    if a.set in ("pilot", "all"):
        names += extra_data.PILOT
    if a.set in ("heldout", "all"):
        names += open(os.path.join(ROOT, "bench", "datasets_heldout.txt")).read().split()
    ok, missing = [], []
    for name in dict.fromkeys(names):
        t = time.time()
        try:
            X, y = data.load(name)
            ok.append(name)
            print(f"ok      {name:16s} {X.shape[0]:>9,} x {X.shape[1]:<5} labels={'yes' if y is not None else 'no '} {time.time() - t:6.1f}s", flush=True)
        except Exception as e:  # report, keep going
            missing.append(name)
            print(f"MISSING {name:16s} {type(e).__name__}: {str(e)[:150]}", flush=True)
    print(f"\n{len(ok)} cached, {len(missing)} missing: {' '.join(missing)}")


if __name__ == "__main__":
    main()
