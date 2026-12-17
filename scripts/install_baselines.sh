#!/usr/bin/env bash
# Install the baselines for Phase 1 into the current environment (A10 node, CUDA 12).
# AnchorMap's bench/anchormap/competitors.sh pins meridian-embed==0.4.0 (the version in its published
# table); LIMUNE reruns MERIDIAN 0.7.0 as method 'meridian07', so the pin differs here. Everything else
# follows AnchorMap's install line.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -e ".[dev,bench]"
pip install "anchormap[gpu]" umap-learn==0.5.6 faiss-cpu==1.16.0 pacmap==0.8.0 trimap==1.1.4 "meridian-embed[cuda]==0.7.0"
pip install --no-deps phate==1.0.11 graphtools==1.5.3 pygsp==0.5.1 tasklogger==1.2.0 Deprecated==1.2.14 wrapt==1.16.0 \
    s_gd2==1.8.1 future==1.0.0 scprep==1.2.3 umato==1.0.0 zadu==0.5.4 hdbscan==0.8.40
# DREAMS ships its own openTSNE build (also used for the t-SNE baseline), branch tp of berenslab/DREAMS
pip install cython && pip install --no-build-isolation "git+https://github.com/berenslab/DREAMS.git@tp"
python -c "import meridian, anchormap; print('meridian', meridian.__version__)"
