"""Does EmbeddingGemma 2 have a modality gap, and do its modalities disagree about neighbours?

    python scripts/modality_gap_check.py --out results/modality_gap            # real run (downloads ~2 GB)
    python scripts/modality_gap_check.py --out /tmp/gapcheck --selftest        # synthetic data, no downloads

Data: Flickr30k 1K test split (Karpathy), 1,000 images with 5 captions each, from the Hugging Face
dataset nlphuji/flickr_1k_test_image_text_retrieval. Model: google/embeddinggemma-2 (Apache 2.0),
text and image encoders only, float32, 768-D, unit-normalised.

Two questions, with the decision rule fixed before any run (thresholds are ours, set in DECISION):

A. Mixed maps (images and captions as separate points on one map). Worth supporting only if, after at
   most subtracting each modality's mean, (1) modality explains < 5% of total variance, (2) at least
   25% of a point's 10 nearest neighbours are of the other modality (50% = no gap), and (3) for most
   points (>= 50%) the paired item is among its 10 nearest neighbours.
B. Multi-view (one point per item, one LIMUNE term per modality). The gap is irrelevant here. Worth a
   follow-up only if image-space and caption-space neighbourhoods of the same items overlap clearly less
   (ratio < 0.75) than the neighbourhoods given by two different captions of the same images.

Outputs in --out: metrics.csv (one row per text prompt and centring), multiview.csv, verdict.json,
embeddings.npz, and mixed_maps.png (LIMUNE maps of the pooled set, raw and centred, if --maps).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

DATASET = "nlphuji/flickr_1k_test_image_text_retrieval"
MODEL = "google/embeddinggemma-2"
PROMPTS = [None, "Clustering", "SearchQuery"]
DECISION = {"max_modality_var_share": 0.05, "min_cross_frac_10nn": 0.25, "min_partner_in_10nn": 0.50,
            "max_multiview_overlap_ratio": 0.75}


# ---------------------------------------------------------------------------------------------- data
def load_flickr(n, cache):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    rev = "refs/convert/parquet"
    files = [f for f in list_repo_files(DATASET, repo_type="dataset", revision=rev) if f.endswith(".parquet")]
    tab = pa.concat_tables([pq.read_table(hf_hub_download(DATASET, f, repo_type="dataset", revision=rev,
                                                          cache_dir=cache)) for f in files])
    caps = tab.column("caption").to_pylist()[:n]
    imgs = tab.column("image").to_pylist()[:n]
    imgdir = os.path.join(cache, "flickr1k_images")
    os.makedirs(imgdir, exist_ok=True)
    paths = []
    for i, im in enumerate(imgs):
        p = os.path.join(imgdir, f"{i:04d}.jpg")
        if not os.path.exists(p):
            with open(p, "wb") as fh:
                fh.write(im["bytes"])
        paths.append(p)
    return paths, caps


def embed(paths, caps, cache, batch=8):
    import torch
    from sentence_transformers import SentenceTransformer
    kw = {"config_kwargs": {"audio_config": None}, "cache_folder": cache}
    try:
        model = SentenceTransformer(MODEL, model_kwargs={"dtype": torch.float32}, **kw)
    except TypeError:
        model = SentenceTransformer(MODEL, model_kwargs={"torch_dtype": torch.float32}, **kw)
    torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time()
    out = []
    for s in range(0, len(paths), batch):
        chunk = [{"text": "<|image|>", "image": [p]} for p in paths[s:s + batch]]
        out.append(model.encode(chunk, batch_size=batch, normalize_embeddings=True))
        print(f"images {min(s + batch, len(paths))}/{len(paths)}  {time.time() - t0:.0f} s", flush=True)
    E = {"img": np.vstack(out).astype(np.float32)}
    for pr in PROMPTS:
        tag = pr or "none"
        for j in (0, 1):
            texts = [c[j] for c in caps]
            E[f"txt{j + 1}_{tag}"] = model.encode(texts, batch_size=64, normalize_embeddings=True,
                                                  prompt_name=pr).astype(np.float32)
    print(f"embedded in {time.time() - t0:.0f} s", flush=True)
    return E


def synthetic(n=300, d=64, gap=8.0, seed=0):
    """Paired data with a known gap: shared latent z, modality offsets +/- gap/2 along one axis."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    off = np.zeros(d)
    off[0] = gap / 2
    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)
    img = unit(z + 0.5 * rng.normal(size=z.shape) + off)
    E = {"img": img.astype(np.float32)}
    for pr in PROMPTS:
        for j in (0, 1):
            E[f"txt{j + 1}_{pr or 'none'}"] = unit(z + 0.5 * rng.normal(size=z.shape) - off).astype(np.float32)
    return E


# ------------------------------------------------------------------------------------------- metrics
def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def knn(X, k):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, axis=1)[:, :k]


def gap_metrics(I, T, k=10, centred=False):
    n = len(I)
    if centred:
        I, T = unit(I - I.mean(0)), unit(T - T.mean(0))
    S = I @ T.T
    off = ~np.eye(n, dtype=bool)
    m = {
        "matched_cos": float(np.diag(S).mean()),
        "cross_random_cos": float(S[off].mean()),
        "img_img_cos": float((I @ I.T)[off].mean()),
        "txt_txt_cos": float((T @ T.T)[off].mean()),
    }
    Z = np.vstack([I, T])
    tv = float(((Z - Z.mean(0)) ** 2).sum(1).mean())
    delta = float(np.linalg.norm(I.mean(0) - T.mean(0)))
    m["centroid_gap"] = delta
    m["modality_var_share"] = (delta / 2) ** 2 / tv          # between-modality variance, balanced groups
    nb = knn(Z, k)
    mod = np.r_[np.zeros(n, int), np.ones(n, int)]
    m["cross_frac_10nn"] = float((mod[nb] != mod[:, None]).mean())
    partner = np.r_[np.arange(n) + n, np.arange(n)]
    m["partner_in_10nn"] = float((nb == partner[:, None]).any(1).mean())
    m["r1_img2txt"] = float((S.argmax(1) == np.arange(n)).mean())
    m["r1_txt2img"] = float((S.argmax(0) == np.arange(n)).mean())
    m["r5_img2txt"] = float((np.argsort(-S, 1)[:, :5] == np.arange(n)[:, None]).any(1).mean())
    if not centred:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        m["modality_logreg_acc_5fold"] = float(cross_val_score(LogisticRegression(max_iter=2000), Z, mod, cv=5).mean())
    return m


def multiview(I, T1, T2, k=10, pairs=200_000, seed=0):
    from scipy.stats import spearmanr
    n = len(I)
    a, b, c = knn(I, k), knn(T1, k), knn(T2, k)
    def ov(x, y):
        return float(np.mean([len(set(x[i]) & set(y[i])) / k for i in range(n)]))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, pairs), rng.integers(0, n, pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    def dist(X):
        return 1 - (X[i] * X[j]).sum(1)
    return {"overlap_img_cap1": ov(a, b), "overlap_cap1_cap2": ov(b, c), "overlap_chance": k / (n - 1),
            "spearman_img_cap1": float(spearmanr(dist(I), dist(T1))[0]),
            "spearman_cap1_cap2": float(spearmanr(dist(T1), dist(T2))[0])}


def verdict(rows, mv):
    D = DECISION
    ok = [r for r in rows if r["modality_var_share"] < D["max_modality_var_share"]
          and r["cross_frac_10nn"] >= D["min_cross_frac_10nn"] and r["partner_in_10nn"] >= D["min_partner_in_10nn"]]
    ratio = mv["overlap_img_cap1"] / max(mv["overlap_cap1_cap2"], 1e-12)
    return {"mixed_maps_supported": bool(ok),
            "mixed_maps_passing_settings": [f"{r['prompt']}, {'centred' if r['centred'] else 'raw'}" for r in ok],
            "multiview_overlap_ratio": ratio,
            "multiview_followup_warranted": bool(ratio < D["max_multiview_overlap_ratio"]),
            "rule": D}


# ---------------------------------------------------------------------------------------------- maps
def maps(I, T, out, seed=0, max_iter=600):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from limune import LIMUNE
    n = len(I)
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0), layout="constrained")
    for ax, cen, title in zip(axs, (False, True), ("raw", "each modality centred")):
        Ii, Tt = (unit(I - I.mean(0)), unit(T - T.mean(0))) if cen else (I, T)
        Y = LIMUNE(lam=1.0, seed=seed, max_iter=max_iter).fit_transform(np.vstack([Ii, Tt]).astype(np.float32))
        ax.scatter(Y[:n, 0], Y[:n, 1], s=2, c="steelblue", lw=0, label="images", rasterized=True)
        ax.scatter(Y[n:, 0], Y[n:, 1], s=2, c="crimson", lw=0, label="captions", rasterized=True)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"LIMUNE, pooled, {title}", loc="left", fontsize=9)
    axs[0].legend(loc="lower left", fontsize=7, markerscale=4, frameon=False)
    fig.savefig(os.path.join(out, "mixed_maps.png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/modality_gap")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache", "modality_gap"))
    ap.add_argument("--maps", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--selftest", action="store_true", help="synthetic data, no downloads")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    emb_file = os.path.join(a.out, "embeddings.npz")
    if a.selftest:
        E = synthetic()
    elif os.path.exists(emb_file):
        E = dict(np.load(emb_file))
    else:
        paths, caps = load_flickr(a.n, a.cache)
        E = embed(paths, caps, a.cache)
        np.savez_compressed(emb_file, **E)
    import pandas as pd
    rows = []
    for pr in PROMPTS:
        tag = pr or "none"
        for cen in (False, True):
            r = {"prompt": tag, "centred": cen}
            r.update(gap_metrics(E["img"], E[f"txt1_{tag}"], a.k, cen))
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    mv = multiview(E["img"], E["txt1_Clustering"], E["txt2_Clustering"], a.k)
    pd.DataFrame([mv]).to_csv(os.path.join(a.out, "multiview.csv"), index=False)
    v = verdict(rows, mv)
    with open(os.path.join(a.out, "verdict.json"), "w") as fh:
        json.dump(v, fh, indent=2)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
    print(json.dumps(mv, indent=1))
    print(json.dumps(v, indent=1))
    if a.maps:
        maps(E["img"], E["txt1_Clustering"], a.out)
        print("wrote", os.path.join(a.out, "mixed_maps.png"))


if __name__ == "__main__":
    main()
