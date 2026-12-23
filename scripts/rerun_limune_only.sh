#!/usr/bin/env bash
# Re-run ONLY LIMUNE (preserving all 15 cached baseline competitors in runs/*.npy on NFS)
# and re-score against the frozen baseline scores.
#
# Example (on GPU host or via remote_gpu.sh exec):
#   ./scripts/rerun_limune_only.sh dev71 limune_v02 "0 1 2 3 4 5 6 7"
#   ./scripts/rerun_limune_only.sh heldout32 limune_v02 "0 1 2 3"
#
# By default, embeddings are written under method tag `limune` (overwriting only `*_limune*.npy`)
# or a custom tag (e.g. `limune_v02`) so v0.1 and v0.2 can be compared side by side without ever
# touching meridian07, anchormap, ncvisplus, dreams, tsne, umap, pacmap, localmap, umato,
# trimap, phate, pca, torchdr_umap, cuml_umap, or cuml_tsne.

set -euo pipefail

SUITE="${1:-dev71}"
TAG="${2:-limune}"
SLOTS="${3:-0 1 2 3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

case "$SUITE" in
    dev71)
        DS_FILE="bench/anchormap/datasets71.txt"
        OUT_DIR="results/phase3_dev"
        ;;
    heldout32)
        DS_FILE="bench/datasets_heldout.txt"
        OUT_DIR="results/phase4_heldout"
        ;;
    *)
        echo "Usage: $0 {dev71|heldout32} [method_tag=limune] [gpu_slots='0 1 2 3']" >&2
        exit 2
        ;;
esac

JOB_FILE="jobs/rerun_${SUITE}_${TAG}.txt"
mkdir -p jobs "$OUT_DIR"
: > "$JOB_FILE"
while IFS= read -r d; do
    [[ -z "$d" || "$d" == \#* ]] && continue
    if [[ "$TAG" == "limune" ]]; then
        echo "python scripts/fit_suite.py --data $d --methods limune --seeds 0 1 2 3 4" >> "$JOB_FILE"
    else
        echo "python scripts/fit_suite.py --data $d --methods limune --seeds 0 1 2 3 4 --alias $TAG" >> "$JOB_FILE"
    fi
done < "$DS_FILE"

echo "Wrote $JOB_FILE ($(wc -l < "$JOB_FILE") datasets; 15 baseline competitors untouched)."
echo "Run with: python scripts/run_queue.py --jobs $JOB_FILE --slots $SLOTS"
echo "Then re-score only $TAG incrementally: python scripts/score_suite.py --suite ${SUITE/dev71/71} --methods $TAG --runs runs --out $OUT_DIR --skip-ari"
