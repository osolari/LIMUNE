#!/usr/bin/env bash
# Remote Docker + SSH launcher for LIMUNE GPU benchmark nodes (e.g. a10x4-1, a10x4-2).
#
# Examples:
#   scripts/remote_gpu.sh sync   a10x4-1
#   scripts/remote_gpu.sh build  a10x4-1                  # full image (+ baselines)
#   scripts/remote_gpu.sh build  a10x4-1 --limune-only    # fast LIMUNE-only image
#   scripts/remote_gpu.sh data   a10x4-1 pilot            # populate data/ cache on node
#   scripts/remote_gpu.sh exec   a10x4-1 pytest           # run one command in container
#   scripts/remote_gpu.sh queue  a10x4-1 jobs/phase2_pilot.txt          # all visible GPUs, detached
#   scripts/remote_gpu.sh queue  a10x4-1 jobs/phase2_pilot.txt 0 1 2 3  # explicit GPU slots
#   scripts/remote_gpu.sh status a10x4-1 jobs/phase2_pilot.txt
#   scripts/remote_gpu.sh stop   a10x4-1
#   scripts/remote_gpu.sh pull   a10x4-1                  # pull runs/ and job logs locally
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="${LIMUNE_REMOTE_DIR:-~/workspace/limune}"
IMAGE="${LIMUNE_DOCKER_IMAGE:-limune-gpu:latest}"
CONTAINER="${LIMUNE_QUEUE_CONTAINER:-limune-queue}"

usage() {
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

[ $# -ge 2 ] || usage
CMD="$1"
HOST="$2"
shift 2

docker_run_prefix() {
    echo "mkdir -p $REMOTE_DIR/data $REMOTE_DIR/runs $REMOTE_DIR/jobs && docker run --rm --gpus all --ipc=host --user \$(id -u):\$(id -g) -v $REMOTE_DIR:/workspace -w /workspace $IMAGE"
}

case "$CMD" in
    sync)
        ssh "$HOST" "mkdir -p $REMOTE_DIR"
        rsync -az --delete \
            --exclude '.git/' \
            --exclude '.overleaf/' \
            --exclude '.venv/' \
            --exclude '__pycache__/' \
            --exclude '.pytest_cache/' \
            --exclude '.ruff_cache/' \
            --exclude '*.egg-info/' \
            --exclude 'docs/manuscripts/build/' \
            --exclude 'data/' \
            --exclude 'runs/' \
            --exclude 'jobs/*.claims/' \
            --exclude 'jobs/*.logs/' \
            "$ROOT/" "$HOST:$REMOTE_DIR/"
        echo "synced $ROOT -> $HOST:$REMOTE_DIR"
        ;;

    build)
        BASELINES=1
        EMBED=0
        for arg in "$@"; do
            case "$arg" in
                --limune-only) BASELINES=0 ;;
                --with-embed)  EMBED=1 ;;
                *) echo "unknown build flag: $arg" >&2; exit 2 ;;
            esac
        done
        "$0" sync "$HOST"
        ssh "$HOST" "cd $REMOTE_DIR && docker build --build-arg INSTALL_BASELINES=$BASELINES --build-arg INSTALL_EMBED=$EMBED -t $IMAGE ."
        ;;

    data)
        SET="${1:-pilot}"
        ssh "$HOST" "$(docker_run_prefix) python scripts/fetch_data.py --set $SET"
        ;;

    exec)
        [ $# -ge 1 ] || { echo "exec requires a command" >&2; exit 2; }
        REMOTE_CMD="$(printf '%q ' "$@")"
        ssh "$HOST" "$(docker_run_prefix) bash -lc \"$REMOTE_CMD\""
        ;;

    queue)
        [ $# -ge 1 ] || { echo "queue requires a jobs file (e.g. jobs/phase2_pilot.txt)" >&2; exit 2; }
        JOBS_FILE="$1"
        shift
        SLOTS="$*"
        ssh "$HOST" "set -euo pipefail
            mkdir -p $REMOTE_DIR/data $REMOTE_DIR/runs $REMOTE_DIR/jobs
            if docker ps -q -f name=^/${CONTAINER}\$ | grep -q .; then
                echo 'container ${CONTAINER} is already running on $HOST (use status or stop)' >&2
                exit 1
            fi
            docker rm -f ${CONTAINER} >/dev/null 2>&1 || true
            SLOTS_USE=\"$SLOTS\"
            if [ -z \"\$SLOTS_USE\" ]; then
                SLOTS_USE=\$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')
            fi
            if [ ! -f $REMOTE_DIR/$JOBS_FILE ]; then
                docker run --rm --user \$(id -u):\$(id -g) -v $REMOTE_DIR:/workspace -w /workspace $IMAGE python scripts/make_jobs.py
            fi
            CID=\$(docker run -d --name ${CONTAINER} --gpus all --ipc=host --user \$(id -u):\$(id -g) \
                -v $REMOTE_DIR:/workspace -w /workspace $IMAGE \
                bash -lc \"python scripts/run_queue.py --jobs $JOBS_FILE --slots \$SLOTS_USE\")
            echo \"started ${CONTAINER} (\$CID) on $HOST with slots: \$SLOTS_USE\"
        "
        ;;

    status)
        JOBS_FILE="${1:-jobs/phase2_pilot.txt}"
        ssh "$HOST" "set -euo pipefail
            nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
            echo '--- container ---'
            docker ps -a -f name=^/${CONTAINER}\$
            if [ -f $REMOTE_DIR/$JOBS_FILE ]; then
                TOTAL=\$(grep -cve '^\s*\(#\|$\)' $REMOTE_DIR/$JOBS_FILE || true)
                CLAIMED=\$(ls -1 $REMOTE_DIR/${JOBS_FILE}.claims 2>/dev/null | wc -l | tr -d ' ')
                echo \"--- progress ($JOBS_FILE): \$CLAIMED / \$TOTAL claimed ---\"
            fi
            echo '--- recent queue output ---'
            docker logs --tail 25 ${CONTAINER} 2>&1 || true
        "
        ;;

    stop)
        ssh "$HOST" "docker stop ${CONTAINER} && docker rm ${CONTAINER}"
        ;;

    pull)
        mkdir -p "$ROOT/runs" "$ROOT/jobs"
        rsync -az "$HOST:$REMOTE_DIR/runs/" "$ROOT/runs/" || true
        rsync -az --include='*.logs/***' --include='*.claims/***' --exclude='*' "$HOST:$REMOTE_DIR/jobs/" "$ROOT/jobs/" || true
        echo "pulled runs/ and job logs from $HOST:$REMOTE_DIR"
        ;;

    *)
        usage
        ;;
esac
