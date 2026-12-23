# CUDA 12.4 container for LIMUNE and Phase 1-4 GPU baselines (A10 / Ampere+)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ARG INSTALL_BASELINES=1
ARG INSTALL_EMBED=0

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    GPU_FRAC=0.85 \
    HOME=/tmp \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/mpl \
    TORCH_HOME=/tmp/torch \
    HF_HOME=/workspace/data/.hf

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        g++ \
        git \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install LIMUNE package dependencies first for Docker layer caching
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --upgrade pip "setuptools<81" wheel \
    && pip install -e ".[dev,bench]"

# Optional Phase 1-4 GPU/CPU competitors (default: enabled)
RUN if [ "$INSTALL_BASELINES" = "1" ]; then \
        pip install \
            "anchormap[gpu]" \
            umap-learn==0.5.6 \
            faiss-cpu==1.16.0 \
            pacmap==0.8.0 \
            trimap==1.1.4 \
            "meridian-embed[cuda]==0.7.0" \
        && pip install --no-deps \
            phate==1.0.11 \
            graphtools==1.5.3 \
            pygsp==0.5.1 \
            tasklogger==1.2.0 \
            Deprecated==1.2.14 \
            wrapt==1.16.0 \
            s_gd2==1.8.1 \
            future==1.0.0 \
            scprep==1.2.3 \
            umato==1.0.0 \
            zadu==0.5.4 \
            hdbscan==0.8.40 \
            torchdr==0.5 \
        && pip install cython \
        && pip install --no-build-isolation "git+https://github.com/berenslab/DREAMS.git@tp" \
        && pip install "git+https://github.com/SeanPedersen/ncvis-plus@e2d6af1"; \
    fi

# Optional HuggingFace + vision stack for bench/anchormap/prep_embed.py and CIFAR-10 ResNet-50
RUN if [ "$INSTALL_EMBED" = "1" ]; then \
        pip install transformers accelerate sentencepiece pillow torchvision huggingface_hub pyarrow; \
    fi

COPY bench ./bench
COPY scripts ./scripts
COPY tests ./tests
RUN pip install "setuptools<81"

CMD ["python", "-c", "import torch, limune; print('limune', limune.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"]
