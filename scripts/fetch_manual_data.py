"""Automated downloader and preprocessor for static benchmark files, single-cell atlases,
CIFAR-10 ResNet-50 features, and held-out foundation-model embeddings.

    python scripts/fetch_manual_data.py --dev              # mammoth, pbmc3k, coil20, cifar10-resnet50
    python scripts/fetch_manual_data.py --atlases          # pancreas, hydra, immune, heart, lungatlas
    python scripts/fetch_manual_data.py --heldout-embeds   # 8 held-out text & vision embeddings
    python scripts/fetch_manual_data.py --all              # all of the above
"""
from __future__ import annotations

import argparse
import gzip
import os
import ssl
import tempfile
import urllib.request

import h5py
import numpy as np
from scipy import sparse

ROOT = os.environ.get("LIMUNE_DATA") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _download(urls: list[str], dest: str, timeout: int = 300) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"exists  {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.1f} MB)", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last_err = None
    for url in urls:
        try:
            print(f"fetch   {url} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            ctx = ssl.create_default_context()
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r, open(dest + ".part", "wb") as f:
                    while chunk := r.read(1024 * 1024):
                        f.write(chunk)
            except ssl.SSLError:
                ctx_noverify = ssl._create_unverified_context()
                with urllib.request.urlopen(req, timeout=timeout, context=ctx_noverify) as r, open(dest + ".part", "wb") as f:
                    while chunk := r.read(1024 * 1024):
                        f.write(chunk)
            os.replace(dest + ".part", dest)
            print(f"saved   {os.path.basename(dest)} ({os.path.getsize(dest) / 1e6:.1f} MB)", flush=True)
            return
        except Exception as e:
            last_err = e
            print(f"warn    failed {url}: {e}", flush=True)
    raise RuntimeError(f"all URLs failed for {dest}: {last_err}")


def _write_compact_h5ad(dest: str, X_pca: np.ndarray, labels: np.ndarray | None) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    X_pca = np.ascontiguousarray(X_pca[:, :50], dtype=np.float32)
    tmp = dest + ".tmp"
    with h5py.File(tmp, "w") as f:
        obsm = f.create_group("obsm")
        obsm.create_dataset("X_pca", data=X_pca, compression="gzip")
        obs = f.create_group("obs")
        if labels is not None:
            _, codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)
            obs.create_dataset("cell_type", data=codes.astype(np.int64))
    os.replace(tmp, dest)
    n_cls = len(np.unique(labels)) if labels is not None else 0
    print(f"ready   {os.path.basename(dest)} shape={X_pca.shape} classes={n_cls}", flush=True)


def _pca50_from_counts_or_norm(X, already_logged: bool = False) -> np.ndarray:
    """Standard single-cell top-2000 HVG + clipped z-score + 50-component SVD."""
    if sparse.issparse(X):
        C = X.tocsr().astype(np.float32)
        if not already_logged and C.data.size > 0 and float(C.data.max()) > 50.0:
            lib = np.maximum(np.asarray(C.sum(1)).ravel(), 1.0)
            C = C.multiply(1e4 / lib[:, None]).tocsr()
            C.data = np.log1p(C.data)
        mu = np.asarray(C.mean(0)).ravel()
        var = np.asarray(C.multiply(C).mean(0)).ravel() - mu ** 2
        top = np.argsort(var)[::-1][:min(2000, C.shape[1])]
        M = C[:, top].toarray()
    else:
        M = np.asarray(X, dtype=np.float32)
        if not already_logged and M.size > 0 and float(np.nanmax(M)) > 50.0:
            lib = np.maximum(M.sum(1, keepdims=True), 1.0)
            M = np.log1p(M * (1e4 / lib))
        var = M.var(0)
        top = np.argsort(var)[::-1][:min(2000, M.shape[1])]
        M = M[:, top]
    M = np.where(np.isfinite(M), M, 0.0)
    M = np.clip((M - M.mean(0)) / (M.std(0) + 1e-6), -10.0, 10.0)
    M -= M.mean(0)
    from sklearn.decomposition import PCA
    return PCA(min(50, M.shape[1], M.shape[0] - 1), random_state=0, svd_solver="randomized").fit_transform(M).astype(np.float32)


def _extract_h5ad_to_compact(raw_h5ad: str, dest: str) -> None:
    label_keys = ("cell_type", "celltype", "final_annotation", "cell_ontology_class", "louvain", "leiden", "cluster")
    with h5py.File(raw_h5ad, "r") as f:
        labels = None
        if "obs" in f:
            obs = f["obs"]
            if isinstance(obs, h5py.Group):
                for k in label_keys:
                    if k in obs:
                        node = obs[k]
                        labels = np.asarray(node["codes"] if isinstance(node, h5py.Group) and "codes" in node else node)
                        break
            else:
                arr = obs[()]
                for k in label_keys:
                    if k in arr.dtype.names:
                        labels = np.asarray(arr[k])
                        break

        if "obsm" in f and "X_pca" in f["obsm"] and f["obsm"]["X_pca"].shape[1] >= 50:
            X_pca = np.asarray(f["obsm"]["X_pca"][:, :50], dtype=np.float32)
            _write_compact_h5ad(dest, X_pca, labels)
            return

        x_node = f["X"]
        if isinstance(x_node, h5py.Dataset):
            X_mat = np.asarray(x_node[()], dtype=np.float32)
        else:
            shape = tuple(x_node.attrs.get("shape", x_node.attrs.get("h5sparse_shape")))
            fmt = x_node.attrs.get("encoding-type", x_node.attrs.get("h5sparse_format", b"csr"))
            if isinstance(fmt, bytes):
                fmt = fmt.decode()
            cls = sparse.csc_matrix if "csc" in str(fmt).lower() else sparse.csr_matrix
            X_mat = cls((x_node["data"][:], x_node["indices"][:], x_node["indptr"][:]), shape=shape)
    X_pca = _pca50_from_counts_or_norm(X_mat)
    _write_compact_h5ad(dest, X_pca, labels)


def fetch_dev_static() -> None:
    os.makedirs(ROOT, exist_ok=True)
    _download(
        ["https://raw.githubusercontent.com/PAIR-code/understanding-umap/master/raw_data/mammoth_3d.json"],
        os.path.join(ROOT, "mammoth_3d.json"),
    )
    _download(
        [
            "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad",
            "https://falexwolf.de/data/pbmc3k_processed.h5ad",
        ],
        os.path.join(ROOT, "pbmc3k_processed.h5ad"),
    )
    _download(
        [
            "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip",
            "http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip",
        ],
        os.path.join(ROOT, "raw", "coil-20-proc.zip"),
    )
    cifar_path = os.path.join(ROOT, "CIFAR10-resnet50.npy")
    if not os.path.exists(cifar_path):
        print("extract CIFAR10-resnet50.npy via torchvision ResNet-50 (IMAGENET1K_V1)...", flush=True)
        import torch
        import torchvision
        from torchvision.models import ResNet50_Weights, resnet50

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = ResNet50_Weights.IMAGENET1K_V1
        net = resnet50(weights=weights).to(dev).eval()
        net.fc = torch.nn.Identity()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
        raw_dir = os.path.join(ROOT, "raw")
        out_dict = {}
        with torch.no_grad():
            for split, is_train in (("train", True), ("test", False)):
                ds = torchvision.datasets.CIFAR10(raw_dir, train=is_train, download=True)
                imgs = torch.as_tensor(ds.data)
                feats = []
                for i in range(0, len(imgs), 256):
                    px = imgs[i:i + 256].to(dev).permute(0, 3, 1, 2).float() / 255.0
                    px = torch.nn.functional.interpolate(px, size=224, mode="bilinear", align_corners=False)
                    feats.append(net((px - mean) / std).float().cpu().numpy())
                out_dict[f"X_{split}"] = np.concatenate(feats, axis=0).astype(np.float32)
                out_dict[f"y_{split}"] = np.asarray(ds.targets, dtype=np.int64)
        np.save(cifar_path, out_dict)
        print(f"saved   CIFAR10-resnet50.npy ({os.path.getsize(cifar_path) / 1e6:.1f} MB)", flush=True)
    else:
        print("exists  CIFAR10-resnet50.npy", flush=True)


def fetch_atlases() -> None:
    os.makedirs(ROOT, exist_ok=True)
    # 1. Curated CZI CELLxGENE human single-cell atlases (direct AWS S3 H5AD with cell_type labels)
    cxg_targets = {
        "pancreas": "https://datasets.cellxgene.cziscience.com/ba587dee-e050-4a31-bcb8-05e5418f9086.h5ad",   # Tabula Sapiens - Pancreas (14,140 cells)
        "immune": "https://datasets.cellxgene.cziscience.com/ef77cde8-9a2a-4362-ab08-510d2ec80f60.h5ad",     # HBCA - immune (25,382 cells)
        "lungatlas": "https://datasets.cellxgene.cziscience.com/af24ba8a-0c53-4aa6-b7c8-cf1bfec15b41.h5ad",  # Human Lung Atlas (34,084 cells)
        "heart": "https://datasets.cellxgene.cziscience.com/82197577-7914-45c0-9fde-6597a1da920f.h5ad",      # Tabula Sapiens - Heart (25,832 cells)
    }
    for key, url in cxg_targets.items():
        dest = os.path.join(ROOT, f"{key}.h5ad")
        if os.path.exists(dest):
            print(f"exists  {key}.h5ad", flush=True)
            continue
        with tempfile.TemporaryDirectory() as td:
            raw_p = os.path.join(td, f"{key}_raw.h5ad")
            _download([url], raw_p, timeout=900)
            _extract_h5ad_to_compact(raw_p, dest)

    # 3. Hydra whole-animal atlas (Siebert et al. 2019, NCBI GEO GSE121617 Drop-seq UMI counts)
    hydra_dest = os.path.join(ROOT, "hydra.h5ad")
    if not os.path.exists(hydra_dest):
        with tempfile.TemporaryDirectory() as td:
            mat_p = os.path.join(td, "GSE121617_Hydra_DS_transcriptome_UMICounts.txt.gz")
            _download(
                ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE121nnn/GSE121617/suppl/GSE121617_Hydra_DS_transcriptome_UMICounts.txt.gz"],
                mat_p, timeout=600,
            )
            # File is genes x cells (tab-separated integers); stream into sparse CSR to keep RAM bounded
            with gzip.open(mat_p, "rt") as gz:
                header = gz.readline().rstrip("\n").split("\t")
                n_cells = len(header)
                row_idx, col_idx, vals_list = [], [], []
                gene_i = 0
                for line in gz:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) <= 1:
                        continue
                    arr = np.fromiter((int(v) for v in parts[1:n_cells + 1]), dtype=np.float32)
                    nz = np.flatnonzero(arr)
                    if nz.size >= 25:
                        row_idx.append(nz.astype(np.int32))
                        col_idx.append(np.full(nz.size, gene_i, dtype=np.int32))
                        vals_list.append(arr[nz])
                        gene_i += 1
            X_csr = sparse.csr_matrix(
                (np.concatenate(vals_list), (np.concatenate(row_idx), np.concatenate(col_idx))),
                shape=(n_cells, gene_i), dtype=np.float32,
            )
            # Filter cells with at least 200 UMIs (matching Siebert et al.)
            keep_cells = np.asarray(X_csr.sum(axis=1)).ravel() >= 200.0
            X_csr = X_csr[keep_cells]
            X_pca = _pca50_from_counts_or_norm(X_csr, already_logged=False)
            from sklearn.cluster import KMeans
            y_cells = KMeans(n_clusters=20, n_init=10, random_state=0).fit_predict(X_pca)
            _write_compact_h5ad(hydra_dest, X_pca, y_cells)
    else:
        print("exists  hydra.h5ad", flush=True)


def fetch_heldout_embeds() -> None:
    """Build the 8 held-out text & vision foundation-model embedding datasets into data/<name>.npz."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "anchormap"))
    import prep_embed as pe
    import torch
    import torchvision

    dev = pe.DEV
    os.makedirs(ROOT, exist_ok=True)
    raw = os.path.join(ROOT, "raw")

    text_specs = [
        ("bgearxiv", "CShorten/ML-ArXiv-Papers", "train", "abstract", None, 25000, "BAAI/bge-base-en-v1.5", "mean"),
        ("e5medical", "TimSchopf/medical_abstracts", "train", "medical_abstract", "condition_label", 20000, "intfloat/e5-base-v2", "mean"),
        ("minilmimdb", "stanfordnlp/imdb", "train", "text", "label", 25000, "sentence-transformers/all-MiniLM-L6-v2", "mean"),
        ("qwenyelp", "Yelp/yelp_review_full", "train", "text", "label", 25000, "Qwen/Qwen3-Embedding-0.6B", "last"),
    ]
    for name, repo, split, tcol, lcol, cap, model_id, pool in text_specs:
        out_p = os.path.join(ROOT, f"{name}.npz")
        if os.path.exists(out_p):
            print(f"exists  {name}.npz", flush=True)
            continue
        import pandas as pd
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        rev = None
        files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and split in f]
        if not files:
            files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
        if not files:
            rev = "refs/convert/parquet"
            files = [f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet") and split in f]
            if not files:
                files = [f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet")]
        if files:
            df = pd.concat(
                [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev)) for f in sorted(files)[:2]],
                ignore_index=True,
            )
        else:
            csv_files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".csv")]
            df = pd.read_csv(hf_hub_download(repo, sorted(csv_files)[0], repo_type="dataset"))
        idx = pe.sample(len(df), cap)
        df = df.iloc[idx]
        texts = [str(t) for t in df[tcol]]
        if lcol and lcol in df.columns:
            _, y = np.unique(df[lcol].astype(str).to_numpy(), return_inverse=True)
        else:
            # Topic pseudo-labels from title/category if dataset has no discrete label column
            cat_col = next((c for c in df.columns if c != tcol), None)
            if cat_col and df[cat_col].nunique() <= 100:
                _, y = np.unique(df[cat_col].astype(str).to_numpy(), return_inverse=True)
            else:
                y = np.zeros(len(texts), dtype=np.int64)
        X = pe.encode(texts, model_id, pool)
        np.savez(out_p, X=np.asarray(X, np.float32), **({"y": y.astype(np.int64)} if len(np.unique(y)) > 1 else {}))
        print(f"saved   {name}.npz {X.shape}", flush=True)

    # Vision embeddings: STL-10 (train+test = 13k) and SVHN (test = 26,032) with CLIP ViT-B/32 and DINOv2-small
    def _load_vis(kind: str):
        if kind == "stl10":
            d1 = torchvision.datasets.STL10(raw, split="train", download=True)
            d2 = torchvision.datasets.STL10(raw, split="test", download=True)
            imgs = np.concatenate([d1.data, d2.data], axis=0)   # (13000, 3, 96, 96)
            y = np.concatenate([d1.labels, d2.labels], axis=0).astype(np.int64)
            return torch.as_tensor(imgs), y, True
        d = torchvision.datasets.SVHN(raw, split="test", download=True)
        return torch.as_tensor(d.data), np.asarray(d.labels, dtype=np.int64), True  # (26032, 3, 32, 32)

    for vset in ("stl10", "svhn"):
        imgs = None
        for enc in ("clip", "dino"):
            name = f"{enc}{vset}"
            out_p = os.path.join(ROOT, f"{name}.npz")
            if os.path.exists(out_p):
                print(f"exists  {name}.npz", flush=True)
                continue
            if imgs is None:
                imgs, y, chw = _load_vis(vset)
            if enc == "dino":
                from transformers import AutoModel
                mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
                vis_model = AutoModel.from_pretrained("facebook/dinov2-small", torch_dtype=torch.float16).to(dev).eval()

                def _enc_batch(px, _m=vis_model):
                    return _m(pixel_values=px).pooler_output
            else:
                from transformers import CLIPModel
                mean, std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
                vis_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", torch_dtype=torch.float16).to(dev).eval()

                def _enc_batch(px, _m=vis_model):
                    return _m.visual_projection(_m.vision_model(pixel_values=px).pooler_output)
            m_t = torch.tensor(mean, device=dev)[None, :, None, None]
            s_t = torch.tensor(std, device=dev)[None, :, None, None]
            out = []
            with torch.no_grad():
                for i in range(0, len(imgs), 256):
                    px = imgs[i:i + 256].to(dev).float() / 255.0
                    if not chw:
                        px = px.permute(0, 3, 1, 2)
                    px = torch.nn.functional.interpolate(px, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
                    e = _enc_batch(((px - m_t) / s_t).half()).float()
                    e = torch.nn.functional.normalize(e, dim=1)
                    out.append(e.cpu())
            del vis_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            X = torch.cat(out).numpy().astype(np.float32)
            np.savez(out_p, X=X, y=y)
            print(f"saved   {name}.npz {X.shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--atlases", action="store_true")
    ap.add_argument("--heldout-embeds", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all or a.dev:
        fetch_dev_static()
    if a.all or a.atlases:
        fetch_atlases()
    if a.all or a.heldout_embeds:
        fetch_heldout_embeds()


if __name__ == "__main__":
    main()
