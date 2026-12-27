#!/usr/bin/env bash
# Sync large LIMUNE benchmark artifacts (cached datasets, 15k+ baseline .npy runs,
# dense plot .npz archives, and containers) between the GPU cluster NFS and a local checkout.
#
# Large binary caches live on the GPU cluster NFS (gitignored) so the GitHub repository stays
# fast and lightweight while keeping every baseline embedding immediately reusable when iterating
# on LIMUNE alone.
#
# Usage:
#   ./scripts/sync_artifacts.sh status                      # show sizes & counts on remote NFS
#   ./scripts/sync_artifacts.sh pull-results                # pull all CSVs + .npz plot archives
#   ./scripts/sync_artifacts.sh pull-npz                    # pull only the 3 .npz figure archives (~13 MB)
#   ./scripts/sync_artifacts.sh pull-runs [METHOD_GLOB]     # pull cached embeddings (e.g. "*_limune*.npy")
#   ./scripts/sync_artifacts.sh pull-data [DATASET_GLOB]    # pull cached datasets from data/
#   ./scripts/sync_artifacts.sh push-code                   # push tracked code/docs/scripts to NFS
#
# Override remote host/path via environment variables:
#   LIMUNE_REMOTE_HOST=a10x8-1 LIMUNE_REMOTE_DIR="~/ws/workspace/projects/limune" ./scripts/sync_artifacts.sh ...

set -euo pipefail

HOST="${LIMUNE_REMOTE_HOST:-a10x8-1}"
REMOTE_DIR="${LIMUNE_REMOTE_DIR:-~/ws/workspace/projects/limune}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        ssh "$HOST" "cd $REMOTE_DIR && echo '=== Disk usage ===' && du -sh data runs results containers 2>/dev/null && echo '=== Counts ===' && echo \"runs/*.npy: \$(ls runs/*.npy 2>/dev/null | wc -l)\" && echo \"data/*:     \$(ls data/ 2>/dev/null | wc -l)\""
        ;;
    pull-results)
        mkdir -p "$ROOT/results"
        rsync -avz --exclude 'shards/' "$HOST:$REMOTE_DIR/results/" "$ROOT/results/"
        echo "Pulled results/ from $HOST:$REMOTE_DIR/results/"
        ;;
    pull-npz)
        mkdir -p "$ROOT/results/phase3_dev" "$ROOT/results/phase4_secondary" "$ROOT/results/v02_triton"
        rsync -avz "$HOST:$REMOTE_DIR/results/phase3_dev/gallery_maps.npz" "$ROOT/results/phase3_dev/"
        rsync -avz "$HOST:$REMOTE_DIR/results/phase4_secondary/unroll_gallery.npz" \
                   "$HOST:$REMOTE_DIR/results/phase4_secondary/scaling_density_maps.npz" \
                   "$ROOT/results/phase4_secondary/"
        rsync -avz "$HOST:$REMOTE_DIR/results/v02_triton/scaling_density_maps.npz" \
                   "$ROOT/results/v02_triton/" 2>/dev/null || true
        echo "Pulled figure .npz archives from $HOST"
        ;;
    pull-runs)
        PATTERN="${1:-*.npy}"
        mkdir -p "$ROOT/runs"
        rsync -avz --include="$PATTERN" --exclude='*' "$HOST:$REMOTE_DIR/runs/" "$ROOT/runs/"
        echo "Pulled runs/$PATTERN from $HOST"
        ;;
    pull-data)
        PATTERN="${1:-*}"
        mkdir -p "$ROOT/data"
        rsync -avz --include="$PATTERN" --exclude='*' "$HOST:$REMOTE_DIR/data/" "$ROOT/data/"
        echo "Pulled data/$PATTERN from $HOST"
        ;;
    push-code)
        "$ROOT/scripts/remote_gpu.sh" sync "$HOST"
        ;;
    help|-h|--help|*)
        sed -n '2,20p' "$0"
        ;;
esac
