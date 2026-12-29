#!/usr/bin/env bash
# Download and verify archived LIMUNE benchmark artefacts from Zenodo.
#
# Large binary caches (runs/*.npy embeddings and figure .npz archives) are gitignored
# so the GitHub repository stays lightweight, and are archived permanently on Zenodo.
#
# Usage:
#   ./scripts/sync_artifacts.sh pull-zenodo [record_id]   # fetch & verify archives from Zenodo
#   ./scripts/sync_artifacts.sh status                    # inspect local cache sizes & counts
#
# Environment overrides:
#   LIMUNE_ZENODO_RECORD=25701777 ./scripts/sync_artifacts.sh pull-zenodo
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CMD="${1:-help}"
shift || true

case "$CMD" in
    status)
        echo "=== Local cache status ($ROOT) ==="
        for d in data runs results release_artifacts; do
            if [ -d "$ROOT/$d" ]; then
                du -sh "$ROOT/$d"
            else
                echo "0B	$ROOT/$d (not present)"
            fi
        done
        echo "Cached embeddings (.npy): $(find "$ROOT/runs" -name '*.npy' 2>/dev/null | wc -l | tr -d ' ')"
        echo "Cached figure archives (.npz): $(find "$ROOT/results" -name '*.npz' 2>/dev/null | wc -l | tr -d ' ')"
        ;;
    pull-zenodo)
        REC="${1:-${LIMUNE_ZENODO_RECORD:-25701777}}"
        BASE="https://zenodo.org/records/${REC}/files"
        mkdir -p "$ROOT/release_artifacts"
        for F in runs_v1.1.tar.gz figure_npz_v1.1.tar.gz SHA256SUMS.txt; do
            echo "Downloading $F from Zenodo record $REC ..."
            curl -fL "$BASE/$F?download=1" -o "$ROOT/release_artifacts/$F"
        done
        (cd "$ROOT/release_artifacts" && shasum -a 256 -c --ignore-missing SHA256SUMS.txt)
        tar -xzf "$ROOT/release_artifacts/runs_v1.1.tar.gz" -C "$ROOT"
        tar -xzf "$ROOT/release_artifacts/figure_npz_v1.1.tar.gz" -C "$ROOT"
        echo "Extracted runs/ and figure .npz archives from Zenodo record $REC"
        ;;
    help|-h|--help|*)
        sed -n '2,12p' "$0"
        ;;
esac
