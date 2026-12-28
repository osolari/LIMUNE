#!/usr/bin/env bash
# Remote Container (Docker --gpus / Apptainer --nv) + SSH launcher for LIMUNE GPU nodes.
#
# Automatically uses `docker run --gpus all` when nvidia-container-toolkit is active, or
# exports `Dockerfile` -> `.sif` and runs `apptainer exec --nv` on Slurm/HPC GPU nodes.
#
# Examples:
#   scripts/remote_gpu.sh sync      a10x4-2
#   scripts/remote_gpu.sh build     a10x4-2 [--limune-only] [--with-embed]
#   scripts/remote_gpu.sh build-ext a10x4-2
#   scripts/remote_gpu.sh data      a10x4-2 [pilot|71|heldout|all]
#   scripts/remote_gpu.sh exec      a10x4-2 <command...>
#   scripts/remote_gpu.sh exec-ext  a10x4-2 <command...>
#   scripts/remote_gpu.sh queue     a10x4-2 jobs/phase3_dev_main.txt [--shard 0/2] [--slots "0 1 2 3"] [--node gpu-node]
#   scripts/remote_gpu.sh queue-ext a10x4-2 jobs/phase3_dev_gpu_ext.txt [--shard 0/2]
#   scripts/remote_gpu.sh status    a10x4-2 [jobs_file] [--node gpu-node]
#   scripts/remote_gpu.sh stop      a10x4-2 [--node gpu-node]
#   scripts/remote_gpu.sh pull      a10x4-2
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="${LIMUNE_REMOTE_DIR:-~/ws/workspace/projects/limune}"
IMAGE="${LIMUNE_DOCKER_IMAGE:-limune-gpu:latest}"
IMAGE_EXT="${LIMUNE_DOCKER_IMAGE_EXT:-limune-gpu-ext:latest}"
SIF_MAIN="containers/limune-gpu.sif"
SIF_EXT="containers/limune-gpu-ext.sif"
CONTAINER="${LIMUNE_QUEUE_CONTAINER:-limune-queue}"

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

[ $# -ge 2 ] || usage
CMD="$1"
HOST="$2"
shift 2

# Execute command either directly on HOST or via HOST onto an internal cluster node (--node <nodename>)
run_ssh() {
    local target_node="$1"
    local script="$2"
    if [ -z "$target_node" ]; then
        ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 "$HOST" "$script"
    else
        ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 "$HOST" "ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 $target_node $(printf '%q' "$script")"
    fi
}

container_exec_snippet() {
    local img="$1"
    local sif="$2"
    cat <<EOF
mkdir -p $REMOTE_DIR/data $REMOTE_DIR/runs $REMOTE_DIR/jobs /tmp/limune_\$\$
export APPTAINERENV_PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export APPTAINERENV_PYTHONPATH=/workspace/src:/workspace/containers/py_overlay
export APPTAINERENV_NUMBA_CACHE_DIR=/tmp/limune_\$\$/numba
export APPTAINERENV_MPLCONFIGDIR=/tmp/limune_\$\$/mpl
export APPTAINERENV_TORCH_HOME=/workspace/data/.torch
export APPTAINERENV_HF_HOME=/workspace/data/.hf
export APPTAINERENV_TSNE_NGM=fft
if [ -f $REMOTE_DIR/$sif ] && command -v apptainer >/dev/null 2>&1; then
    REAL_DIR=\$(readlink -f $REMOTE_DIR)
    SCR_TMP=\$( [ -d /scratch ] && echo /scratch/limune_tmp_\$\$ || echo /tmp/limune_tmp_\$\$ )
    mkdir -p "\$SCR_TMP"
    export APPTAINERENV_TMPDIR="\$SCR_TMP"
    BIND_ARGS="--bind \$REAL_DIR:/workspace"
    [ -d /scratch ] && BIND_ARGS="\$BIND_ARGS --bind /scratch:/scratch"
    RUN_IN_CONT() { apptainer exec --nv \$BIND_ARGS --pwd /workspace \$REAL_DIR/$sif "\$@"; }
else
    RUN_IN_CONT() { docker run --rm --gpus all --ipc=host --user \$(id -u):\$(id -g) -v $REMOTE_DIR:/workspace -w /workspace $img "\$@"; }
fi
trap 'rm -rf /tmp/limune_\$\$ /scratch/limune_tmp_\$\$ 2>/dev/null || true' EXIT
EOF
}

launch_queue() {
    local img="$1"
    local sif="$2"
    local tag="$3"
    [ $# -ge 4 ] || { echo "queue requires a jobs file" >&2; exit 2; }
    local jobs_file="$4"
    shift 4
    local shard="0/1"
    local slots=""
    local node=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --shard) shard="$2"; shift 2 ;;
            --slots) slots="$2"; shift 2 ;;
            --node)  node="$2"; shift 2 ;;
            *) slots="$slots $1"; shift ;;
        esac
    done

    local remote_script
    remote_script=$(cat <<EOF
set -euo pipefail
HNAME=\$(hostname -s)
PIDFILE=$REMOTE_DIR/jobs/${tag}_\${HNAME}.pid
LOGFILE=$REMOTE_DIR/jobs/${tag}_\${HNAME}.out
mkdir -p $REMOTE_DIR/data $REMOTE_DIR/runs $REMOTE_DIR/jobs
if [ -f "\$PIDFILE" ] && kill -0 "\$(cat "\$PIDFILE")" 2>/dev/null; then
    echo "queue ${tag} already running on \$HNAME (pid \$(cat "\$PIDFILE"))" >&2
    exit 1
fi
SLOTS_USE="\$(echo $slots | xargs)"
if [ -z "\$SLOTS_USE" ]; then
    SLOTS_USE=\$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ' | xargs)
fi
if [ -f $REMOTE_DIR/$sif ] && command -v apptainer >/dev/null 2>&1; then
    REAL_DIR=\$(readlink -f $REMOTE_DIR)
    TMPH=/tmp/limune_${tag}_\${HNAME}
    mkdir -p "\$TMPH"
    BIND_ARGS="--bind \$REAL_DIR:/workspace"
    [ -d /scratch ] && { mkdir -p /scratch/limune_${tag}; BIND_ARGS="\$BIND_ARGS --bind /scratch:/scratch"; }
    nohup env \
        APPTAINERENV_PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        APPTAINERENV_PYTHONPATH=/workspace/src:/workspace/containers/py_overlay \
        APPTAINERENV_TMPDIR="\$( [ -d /scratch ] && echo /scratch/limune_${tag} || echo "\$TMPH" )" \
        APPTAINERENV_NUMBA_CACHE_DIR="\$TMPH/numba" \
        APPTAINERENV_MPLCONFIGDIR="\$TMPH/mpl" \
        APPTAINERENV_TORCH_HOME=/workspace/data/.torch \
        APPTAINERENV_HF_HOME=/workspace/data/.hf \
        APPTAINERENV_TSNE_NGM=fft \
        apptainer exec --nv \$BIND_ARGS --pwd /workspace \$REAL_DIR/$sif \
        /opt/conda/bin/python scripts/run_queue.py --jobs $jobs_file --shard $shard --slots \$SLOTS_USE \
        > "\$LOGFILE" 2>&1 < /dev/null &
    QPID=\$!
    echo "\$QPID" > "\$PIDFILE"
    echo "started apptainer queue ${tag} (pid \$QPID) on \$HNAME (shard $shard) slots: \$SLOTS_USE"
else
    docker rm -f ${tag} >/dev/null 2>&1 || true
    CID=\$(docker run -d --name ${tag} --gpus all --ipc=host --user \$(id -u):\$(id -g) \
        -v $REMOTE_DIR:/workspace -w /workspace $img \
        bash -lc "python scripts/run_queue.py --jobs $jobs_file --shard $shard --slots \$SLOTS_USE")
    echo "started docker queue ${tag} (\$CID) on \$HNAME (shard $shard) slots: \$SLOTS_USE"
fi
EOF
)
    run_ssh "$node" "$remote_script"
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
            --exclude 'containers/' \
            --exclude 'data/' \
            --exclude 'runs/' \
            --exclude 'runs_v12/' \
            --exclude 'results/' \
            --exclude 'jobs/*.claims/' \
            --exclude 'jobs/*.logs/' \
            --exclude 'jobs/*.pid' \
            --exclude 'jobs/*.out' \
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
        ssh "$HOST" "set -euo pipefail
            cd $REMOTE_DIR
            docker build --build-arg INSTALL_BASELINES=$BASELINES --build-arg INSTALL_EMBED=$EMBED -t $IMAGE .
            if command -v apptainer >/dev/null 2>&1; then
                mkdir -p $REMOTE_DIR/containers
                SCR=\$( [ -d /scratch ] && echo /scratch/apptainer_\$(whoami) || echo /tmp/apptainer_\$(whoami) )
                mkdir -p \"\$SCR/tmp\" \"\$SCR/cache\"
                APPTAINER_TMPDIR=\"\$SCR/tmp\" APPTAINER_CACHEDIR=\"\$SCR/cache\" \
                    apptainer build --force $REMOTE_DIR/$SIF_MAIN docker-daemon://$IMAGE
                ls -lh $REMOTE_DIR/$SIF_MAIN
            fi
        "
        ;;

    build-ext)
        "$0" sync "$HOST"
        ssh "$HOST" "set -euo pipefail
            cd $REMOTE_DIR
            docker build -f Dockerfile.gpu_ext -t $IMAGE_EXT .
            if command -v apptainer >/dev/null 2>&1; then
                mkdir -p $REMOTE_DIR/containers
                SCR=\$( [ -d /scratch ] && echo /scratch/apptainer_\$(whoami) || echo /tmp/apptainer_\$(whoami) )
                mkdir -p \"\$SCR/tmp\" \"\$SCR/cache\"
                APPTAINER_TMPDIR=\"\$SCR/tmp\" APPTAINER_CACHEDIR=\"\$SCR/cache\" \
                    apptainer build --force $REMOTE_DIR/$SIF_EXT docker-daemon://$IMAGE_EXT
                ls -lh $REMOTE_DIR/$SIF_EXT
            fi
        "
        ;;

    prep-env)
        "$0" sync "$HOST"
        ssh "$HOST" "set -euo pipefail
            REAL=\$(readlink -f $REMOTE_DIR)
            mkdir -p \"\$REAL/jobs\" \"\$REAL/containers/py_overlay\" /scratch/apptainer_ext_\$(whoami)/tmp /scratch/apptainer_ext_\$(whoami)/cache
            nohup bash -c 'set -euo pipefail
                cd '\"\$REAL\"'
                apptainer exec --bind '\"\$REAL\"':/workspace --pwd /workspace '\"\$REAL/$SIF_MAIN\"' \
                    /opt/conda/bin/pip install --no-deps --target /workspace/containers/py_overlay \"setuptools<81\" torchdr==0.5
                apptainer exec --env PYTHONPATH=/workspace/src:/workspace/containers/py_overlay --bind '\"\$REAL\"':/workspace --pwd /workspace '\"\$REAL/$SIF_MAIN\"' \
                    /opt/conda/bin/python -c \"import trimap, torchdr; print(\\\"trimap_torchdr_ok\\\", torchdr.__version__)\"
                if [ ! -f '\"\$REAL/$SIF_EXT\"' ]; then
                    docker build -f Dockerfile.gpu_ext -t $IMAGE_EXT .
                    APPTAINER_TMPDIR=/scratch/apptainer_ext_'\"\$(whoami)\"'/tmp APPTAINER_CACHEDIR=/scratch/apptainer_ext_'\"\$(whoami)\"'/cache \
                        apptainer build --force '\"\$REAL/$SIF_EXT\"' docker-daemon://$IMAGE_EXT
                fi
                apptainer exec --nv --bind '\"\$REAL\"':/workspace --pwd /workspace '\"\$REAL/$SIF_EXT\"' \
                    /opt/conda/bin/python -c \"import cuml, torchdr, torch; print(\\\"ext_ok\\\", cuml.__version__, torchdr.__version__, torch.cuda.is_available())\"
                echo DONE_PREP_ENV
            ' > \"\$REAL/jobs/build_ext.out\" 2>&1 < /dev/null &
            echo \$! > \"\$REAL/jobs/build_ext.pid\"
            echo started prep-env pid=\$(cat \"\$REAL/jobs/build_ext.pid\")
        "
        ;;

    prep-data-dev)
        ssh "$HOST" "set -euo pipefail
            REAL=\$(readlink -f $REMOTE_DIR)
            mkdir -p \"\$REAL/jobs\" \"\$REAL/data\" \"\$REAL/runs\" /scratch/limune_cache
            nohup env \
                APPTAINERENV_PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
                APPTAINERENV_PYTHONPATH=/workspace/src:/workspace/containers/py_overlay \
                APPTAINERENV_CUDA_VISIBLE_DEVICES=0 \
                APPTAINERENV_TMPDIR=/scratch/limune_cache \
                APPTAINERENV_TORCH_HOME=/workspace/data/.torch \
                APPTAINERENV_HF_HOME=/workspace/data/.hf \
                apptainer exec --nv --bind \"\$REAL:/workspace\" --bind /scratch:/scratch --pwd /workspace \"\$REAL/$SIF_MAIN\" \
                bash -c 'set -euo pipefail
                    python scripts/fetch_manual_data.py --dev
                    python bench/anchormap/prep_embed.py
                    python scripts/fetch_data.py --set pilot
                    python scripts/fetch_data.py --set 71
                    echo DONE_PREP_DATA_DEV
                ' > \"\$REAL/jobs/cache_data_dev.out\" 2>&1 < /dev/null &
            echo \$! > \"\$REAL/jobs/cache_data_dev.pid\"
            echo started prep-data-dev pid=\$(cat \"\$REAL/jobs/cache_data_dev.pid\")
        "
        ;;

    prep-data-heldout)
        ssh "$HOST" "set -euo pipefail
            REAL=\$(readlink -f $REMOTE_DIR)
            mkdir -p \"\$REAL/jobs\" \"\$REAL/data\" \"\$REAL/runs\" /scratch/limune_cache_ho
            nohup env \
                APPTAINERENV_PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
                APPTAINERENV_PYTHONPATH=/workspace/src:/workspace/containers/py_overlay \
                APPTAINERENV_CUDA_VISIBLE_DEVICES=0 \
                APPTAINERENV_TMPDIR=/scratch/limune_cache_ho \
                APPTAINERENV_TORCH_HOME=/workspace/data/.torch \
                APPTAINERENV_HF_HOME=/workspace/data/.hf \
                apptainer exec --nv --bind \"\$REAL:/workspace\" --bind /scratch:/scratch --pwd /workspace \"\$REAL/$SIF_MAIN\" \
                bash -c 'set -euo pipefail
                    python scripts/fetch_manual_data.py --atlases --heldout-embeds
                    python scripts/fetch_data.py --set heldout
                    echo DONE_PREP_DATA_HELDOUT
                ' > \"\$REAL/jobs/cache_data_heldout.out\" 2>&1 < /dev/null &
            echo \$! > \"\$REAL/jobs/cache_data_heldout.pid\"
            echo started prep-data-heldout pid=\$(cat \"\$REAL/jobs/cache_data_heldout.pid\")
        "
        ;;

    check-logs)
        NAME="${1:-cache_data_dev}"
        LINES="${2:-25}"
        ssh -o ServerAliveInterval=30 "$HOST" "set -euo pipefail
            REAL=\$(readlink -f $REMOTE_DIR)
            PF=\"\$REAL/jobs/${NAME}.pid\"
            LF=\"\$REAL/jobs/${NAME}.out\"
            if [ -f \"\$PF\" ]; then
                P=\$(cat \"\$PF\")
                if kill -0 \"\$P\" 2>/dev/null; then
                    echo \"[${NAME}] RUNNING (pid \$P)\"
                else
                    echo \"[${NAME}] EXITED (pid \$P)\"
                fi
            fi
            if [ -f \"\$LF\" ]; then
                tr '\r' '\n' < \"\$LF\" | grep -v '^[[:space:]]*\$' | tail -n $LINES || true
            else
                echo \"[${NAME}] no log yet\"
            fi
        "
        ;;

    run-bg)
        TAG="${1:?run-bg requires <tag> <cmd>}"
        shift
        REMOTE_CMD="$1"
        ssh -o ServerAliveInterval=30 "$HOST" "set -euo pipefail
            REAL=\$(readlink -f $REMOTE_DIR)
            mkdir -p \"\$REAL/jobs\" \"\$REAL/data\" \"\$REAL/runs\" /tmp/limune_${TAG}
            BIND_ARGS=\"--bind \$REAL:/workspace\"
            [ -d /scratch ] && { mkdir -p /scratch/limune_${TAG}; BIND_ARGS=\"\$BIND_ARGS --bind /scratch:/scratch\"; }
            nohup env \
                APPTAINERENV_PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
                APPTAINERENV_PYTHONPATH=/workspace/src:/workspace/containers/py_overlay \
                APPTAINERENV_TMPDIR=\"\$( [ -d /scratch ] && echo /scratch/limune_${TAG} || echo /tmp/limune_${TAG} )\" \
                APPTAINERENV_NUMBA_CACHE_DIR=/tmp/limune_${TAG}/numba \
                APPTAINERENV_MPLCONFIGDIR=/tmp/limune_${TAG}/mpl \
                APPTAINERENV_TORCH_HOME=/workspace/data/.torch \
                APPTAINERENV_HF_HOME=/workspace/data/.hf \
                APPTAINERENV_TSNE_NGM=fft \
                apptainer exec --nv \$BIND_ARGS --pwd /workspace \"\$REAL/$SIF_MAIN\" \
                bash -c $(printf '%q' "$REMOTE_CMD") \
                > \"\$REAL/jobs/${TAG}.out\" 2>&1 < /dev/null &
            echo \$! > \"\$REAL/jobs/${TAG}.pid\"
            echo started bg ${TAG} pid=\$(cat \"\$REAL/jobs/${TAG}.pid\") on \$(hostname -s)
        "
        ;;

    data)
        SET="${1:-pilot}"
        SNIP=$(container_exec_snippet "$IMAGE" "$SIF_MAIN")
        ssh "$HOST" "$SNIP
            RUN_IN_CONT python scripts/fetch_data.py --set $SET
        "
        ;;

    exec)
        NODE=""
        if [ "${1:-}" = "--node" ]; then
            NODE="$2"; shift 2
        fi
        [ $# -ge 1 ] || { echo "exec requires a command" >&2; exit 2; }
        if [ $# -eq 1 ]; then
            REMOTE_CMD="$1"
        else
            REMOTE_CMD="$(printf '%q ' "$@")"
        fi
        SNIP=$(container_exec_snippet "$IMAGE" "$SIF_MAIN")
        run_ssh "$NODE" "$SNIP
            RUN_IN_CONT bash -c $(printf '%q' "$REMOTE_CMD")
        "
        ;;

    exec-ext)
        NODE=""
        if [ "${1:-}" = "--node" ]; then
            NODE="$2"; shift 2
        fi
        [ $# -ge 1 ] || { echo "exec-ext requires a command" >&2; exit 2; }
        if [ $# -eq 1 ]; then
            REMOTE_CMD="$1"
        else
            REMOTE_CMD="$(printf '%q ' "$@")"
        fi
        SNIP=$(container_exec_snippet "$IMAGE_EXT" "$SIF_EXT")
        run_ssh "$NODE" "$SNIP
            RUN_IN_CONT bash -c $(printf '%q' "$REMOTE_CMD")
        "
        ;;

    queue)
        launch_queue "$IMAGE" "$SIF_MAIN" "$CONTAINER" "$@"
        ;;

    queue-ext)
        launch_queue "$IMAGE_EXT" "$SIF_EXT" "${CONTAINER}-ext" "$@"
        ;;

    status)
        JOBS_FILE="jobs/phase2_pilot.txt"
        NODE=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --node) NODE="$2"; shift 2 ;;
                *) JOBS_FILE="$1"; shift ;;
            esac
        done
        run_ssh "$NODE" "set -euo pipefail
            HNAME=\$(hostname -s)
            echo \"=== \$HNAME ===\"
            nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
            for TAG in ${CONTAINER} ${CONTAINER}-ext; do
                PF=$REMOTE_DIR/jobs/\${TAG}_\${HNAME}.pid
                LF=$REMOTE_DIR/jobs/\${TAG}_\${HNAME}.out
                if [ -f \"\$PF\" ]; then
                    P=\$(cat \"\$PF\")
                    if kill -0 \"\$P\" 2>/dev/null; then
                        echo \"\$TAG: RUNNING (pid \$P)\"
                    else
                        echo \"\$TAG: FINISHED (last pid \$P)\"
                    fi
                    tail -n 12 \"\$LF\" 2>/dev/null || true
                fi
            done
            if [ -f $REMOTE_DIR/$JOBS_FILE ]; then
                TOTAL=\$(grep -cve '^\s*\(#\|$\)' $REMOTE_DIR/$JOBS_FILE || true)
                CLAIMED=\$({ ls -1 $REMOTE_DIR/${JOBS_FILE}.claims 2>/dev/null || true; } | wc -l | tr -d ' ')
                echo \"--- progress ($JOBS_FILE): \$CLAIMED / \$TOTAL claimed ---\"
            fi
        "
        ;;

    stop)
        NODE=""
        [ "${1:-}" = "--node" ] && { NODE="$2"; shift 2; }
        run_ssh "$NODE" "set -euo pipefail
            HNAME=\$(hostname -s)
            for TAG in ${CONTAINER} ${CONTAINER}-ext; do
                PF=$REMOTE_DIR/jobs/\${TAG}_\${HNAME}.pid
                if [ -f \"\$PF\" ] && kill -0 \"\$(cat \"\$PF\")\" 2>/dev/null; then
                    kill \"\$(cat \"\$PF\")\" || true
                    echo \"stopped \$TAG on \$HNAME\"
                fi
                docker rm -f \$TAG >/dev/null 2>&1 || true
            done
        "
        ;;

    pull)
        mkdir -p "$ROOT/runs" "$ROOT/jobs" "$ROOT/results"
        rsync -az "$HOST:$REMOTE_DIR/results/" "$ROOT/results/" || true
        rsync -az --exclude='*.png' "$HOST:$REMOTE_DIR/runs/" "$ROOT/runs/" || true
        echo "pulled results/ and runs/ from $HOST:$REMOTE_DIR"
        ;;

    *)
        usage
        ;;
esac
