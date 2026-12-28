"""Phase 4 secondary audit E7:
(1) Multi-atlas class-holdout novelty AUROC and realised false discovery proportion (FDP)
    across nominal levels q in [0.02, 0.25], comparing LIMUNE split-conformal p-values
    (pooled + BH, stratified Mondrian + BH/BY) against MERIDIAN 0.7's two-reading novelty
    and plain 15-NN distance across biological and text/image atlases.
(2) Out-of-sample transform() placement accuracy (cross-R_NX AUC, 15-NN recall, query speed,
    and Procrustes-aligned RMS displacement against a full 100% refit) across 12 datasets.

    python scripts/exp_novelty_oos.py --out results/phase4_secondary
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "bench", os.path.join("bench", "anchormap"), os.path.join("bench", "meridian")):
    sys.path.insert(0, os.path.join(ROOT, sub))

from data import load  # noqa: E402
from metrics import procrustes_r2  # noqa: E402
from novelty_splits import _knn, splits  # noqa: E402

from limune import LIMUNE, benjamini_hochberg, benjamini_yekutieli, rnx_auc_cross  # noqa: E402

NOVELTY_ATLASES = ["immune", "hydra", "heart", "pancreas", "llm_banking77", "fmnistpca"]
OOS_DATASETS = [
    "digits", "mammoth", "merroll", "merscurve", "mertree", "mnistpca",
    "fmnistpca", "pbmc3k", "pancreas", "hydra", "immune", "heart",
]
Q_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25]


def _fdp_tpr(reject: np.ndarray, is_ood: np.ndarray) -> tuple[float, float]:
    n_rej = int(reject.sum())
    if n_rej == 0:
        return 0.0, 0.0
    fp = int((reject & ~is_ood).sum())
    tp = int((reject & is_ood).sum())
    return fp / n_rej, tp / max(int(is_ood.sum()), 1)


def _procrustes_rms_disp(Y_placed_ref: np.ndarray, Y_placed_q: np.ndarray, Y_full_ref: np.ndarray, Y_full_q: np.ndarray) -> float:
    """Align the full refit onto the 90% reference frame via orthogonal Procrustes on the shared 90%
    rows, then return RMS displacement of the 10% placed queries divided by reference RMS radius."""
    mu_a = Y_placed_ref.mean(0, keepdims=True)
    mu_b = Y_full_ref.mean(0, keepdims=True)
    A = (Y_placed_ref - mu_a).astype(np.float64)
    B = (Y_full_ref - mu_b).astype(np.float64)
    U, _, Vt = np.linalg.svd(B.T @ A, full_matrices=False)
    R = U @ Vt
    scale = np.trace((B @ R).T @ A) / max(float((B * B).sum()), 1e-30)
    Yq_full_aligned = (Y_full_q.astype(np.float64) - mu_b) @ R * scale + mu_a
    diff = Y_placed_q.astype(np.float64) - Yq_full_aligned
    rms_disp = float(np.sqrt((diff * diff).sum(1).mean()))
    rms_ref = max(float(np.sqrt((A * A).sum(1).mean())), 1e-12)
    return rms_disp / rms_ref


def run_novelty_audit(out_dir: str, n_pairs: int = 7) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from meridian import MERIDIAN
    except ImportError:
        MERIDIAN = None

    split_rows = []
    fdr_rows = []
    for dname in NOVELTY_ATLASES:
        try:
            X, y = load(dname)
        except Exception as e:
            print(f"skip novelty {dname}: {e}", flush=True)
            continue
        if y is None or len(np.unique(y)) < 4:
            continue
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        yi = np.unique(y, return_inverse=True)[1]

        for sp_idx, (ood_cls, tr, te, oo) in enumerate(splits(yi, n_pairs=n_pairs, seed=7)):
            Xq = np.concatenate([Xf[te], Xf[oo]], axis=0)
            is_ood = np.r_[np.zeros(len(te), dtype=bool), np.ones(len(oo), dtype=bool)]
            lab = is_ood.astype(int)

            # 1. LIMUNE pooled conformal
            m_pool = LIMUNE(seed=42, device=dev, max_iter=500).fit(Xf[tr])
            p_pool = m_pool.novelty_pvalues(Xq)
            Yq_lim = m_pool.transform(Xq)

            # 2. LIMUNE stratified Mondrian class-conditional conformal
            m_mond = LIMUNE(seed=42, device=dev, max_iter=300).fit(Xf[tr], labels=yi[tr])
            p_mond = m_mond.novelty_pvalues(Xq)

            # 3. Plain 15-NN distance baseline
            hi_te, hd_te = _knn(Xf[te], Xf[tr], 15, dev)
            _, hd_oo = _knn(Xf[oo], Xf[tr], 15, dev)
            knn15_score = np.r_[hd_te.mean(1), hd_oo.mean(1)]
            li_te, _ = _knn(Yq_lim[:len(te)], m_pool.embedding_.cpu().numpy(), 15, dev)
            lim_id_recall = float(np.mean([len(np.intersect1d(a, b)) / 15.0 for a, b in zip(hi_te[:2000], li_te[:2000])]))
            lim_id_purity = float((yi[tr][li_te] == yi[te][:, None]).mean())

            row = dict(
                data=dname, split=sp_idx, ood_classes=",".join(map(str, ood_cls)),
                n_train=len(tr), n_id=len(te), n_ood=len(oo),
                auroc_limune_pooled=float(roc_auc_score(lab, 1.0 - p_pool)),
                auroc_limune_mondrian=float(roc_auc_score(lab, 1.0 - p_mond)),
                auroc_knn15=float(roc_auc_score(lab, knn15_score)),
                limune_id_recall15=lim_id_recall,
                limune_id_purity15=lim_id_purity,
            )

            mer_p_pseudo = None
            if MERIDIAN is not None:
                m_mer = MERIDIAN(seed=42, device=dev).fit(Xf[tr])
                diag_q = m_mer.transform_with_diagnostics(Xq)
                mer_nov = np.asarray(diag_q["novelty"], dtype=np.float64)
                mer_sup = np.asarray(diag_q["in_dist_support"], dtype=np.float64)
                mer_p_pseudo = np.clip(mer_sup, 0.0, 1.0)
                li_mer, _ = _knn(diag_q["Y"][:len(te)], np.asarray(m_mer.embedding_), 15, dev)
                row["auroc_meridian07"] = float(roc_auc_score(lab, mer_nov))
                row["meridian_id_recall15"] = float(np.mean([len(np.intersect1d(a, b)) / 15.0 for a, b in zip(hi_te[:2000], li_mer[:2000])]))
                row["meridian_id_purity15"] = float((yi[tr][li_mer] == yi[te][:, None]).mean())

            split_rows.append(row)

            for q in Q_GRID:
                for m_tag, rej in [
                    ("limune_pooled_bh", benjamini_hochberg(p_pool, q)),
                    ("limune_mondrian_bh", benjamini_hochberg(p_mond, q)),
                    ("limune_mondrian_by", benjamini_yekutieli(p_mond, q)),
                ]:
                    fdp, tpr = _fdp_tpr(rej, is_ood)
                    fdr_rows.append(dict(data=dname, split=sp_idx, method=m_tag, q=q, fdp=fdp, power=tpr))
                if mer_p_pseudo is not None:
                    fdp_bh, tpr_bh = _fdp_tpr(benjamini_hochberg(mer_p_pseudo, q), is_ood)
                    fdp_raw, tpr_raw = _fdp_tpr(mer_p_pseudo <= q, is_ood)
                    fdr_rows.append(dict(data=dname, split=sp_idx, method="meridian07_pseudo_bh", q=q, fdp=fdp_bh, power=tpr_bh))
                    fdr_rows.append(dict(data=dname, split=sp_idx, method="meridian07_support_lt_q", q=q, fdp=fdp_raw, power=tpr_raw))

            print(f"novelty {dname:14s} split={sp_idx} AUROC pool={row['auroc_limune_pooled']:.3f} mond={row['auroc_limune_mondrian']:.3f} knn15={row['auroc_knn15']:.3f}", flush=True)

    pd.DataFrame(split_rows).to_csv(os.path.join(out_dir, "atlas_novelty.csv"), index=False)
    pd.DataFrame(fdr_rows).to_csv(os.path.join(out_dir, "atlas_fdr_curve.csv"), index=False)


def run_oos_audit(out_dir: str, n_seeds: int = 5, limune_only: bool = False, cached_csv: str | None = None) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    MERIDIAN = None
    if not limune_only:
        try:
            from meridian import MERIDIAN
        except ImportError:
            MERIDIAN = None

    rows = []
    if limune_only and cached_csv and os.path.exists(cached_csv):
        prev = pd.read_csv(cached_csv)
        rows.extend(prev[prev["method"] != "limune"].to_dict("records"))
    for dname in OOS_DATASETS:
        try:
            X, _ = load(dname)
        except Exception as e:
            print(f"skip oos {dname}: {e}", flush=True)
            continue
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        n = len(Xf)
        target_mode = "geodesic" if dname in ("merroll", "merscurve") else "ambient"

        for s in range(n_seeds):
            perm = np.random.default_rng(100 + s).permutation(n)
            n_tr = int(0.9 * n)
            tr, te = perm[:n_tr], perm[n_tr:]
            sub_q = te[:min(1500, len(te))]
            hi_te, _ = _knn(Xf[sub_q], Xf[tr], 15, dev)

            # LIMUNE 90% fit + transform + 100% refit
            m90 = LIMUNE(target=target_mode, seed=s, device=dev).fit(Xf[tr])
            Y90 = m90.embedding_.cpu().numpy()
            t0 = time.perf_counter()
            Yq_lim = m90.transform(Xf[te])
            dt_lim = time.perf_counter() - t0
            Y100_lim = LIMUNE(target=target_mode, seed=s, device=dev).fit_transform(Xf)

            li_lim, _ = _knn(Yq_lim[:len(sub_q)], Y90, 15, dev)
            rec_lim = float(np.mean([len(np.intersect1d(a, b)) / 15.0 for a, b in zip(hi_te, li_lim)]))
            rnx_lim = float(rnx_auc_cross(
                torch.as_tensor(Xf[sub_q], device=dev), torch.as_tensor(Xf[tr], device=dev),
                torch.as_tensor(Yq_lim[:len(sub_q)], device=dev), torch.as_tensor(Y90, device=dev), k_max=32,
            ))
            disp_lim = _procrustes_rms_disp(Y90, Yq_lim, Y100_lim[tr], Y100_lim[te])
            proc_lim = float(procrustes_r2(Y90, Y100_lim[tr]))
            rows.append(dict(
                data=dname, method="limune", seed=s, n_train=n_tr, n_query=len(te),
                transform_s=round(dt_lim, 4), recall15_oos=rec_lim, rnx32_oos=rnx_lim,
                rel_rms_disp_vs_refit=disp_lim, ref_procrustes_r2=proc_lim,
            ))

            if MERIDIAN is not None:
                mm90 = MERIDIAN(seed=42 + s, device=dev).fit(Xf[tr])
                Ym90 = np.asarray(mm90.embedding_, dtype=np.float32)
                t0 = time.perf_counter()
                Yq_mer = np.asarray(mm90.transform(Xf[te]), dtype=np.float32)
                dt_mer = time.perf_counter() - t0
                Ym100 = np.asarray(MERIDIAN(seed=42 + s, device=dev).fit_transform(Xf), dtype=np.float32)
                li_mer, _ = _knn(Yq_mer[:len(sub_q)], Ym90, 15, dev)
                rec_mer = float(np.mean([len(np.intersect1d(a, b)) / 15.0 for a, b in zip(hi_te, li_mer)]))
                rnx_mer = float(rnx_auc_cross(
                    torch.as_tensor(Xf[sub_q], device=dev), torch.as_tensor(Xf[tr], device=dev),
                    torch.as_tensor(Yq_mer[:len(sub_q)], device=dev), torch.as_tensor(Ym90, device=dev), k_max=32,
                ))
                disp_mer = _procrustes_rms_disp(Ym90, Yq_mer, Ym100[tr], Ym100[te])
                proc_mer = float(procrustes_r2(Ym90, Ym100[tr]))
                rows.append(dict(
                    data=dname, method="meridian07", seed=s, n_train=n_tr, n_query=len(te),
                    transform_s=round(dt_mer, 4), recall15_oos=rec_mer, rnx32_oos=rnx_mer,
                    rel_rms_disp_vs_refit=disp_mer, ref_procrustes_r2=proc_mer,
                ))
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "oos_displacement.csv"), index=False)
        print(f"oos     {dname:14s} done ({n_seeds} splits)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase4_secondary"))
    ap.add_argument("--skip-novelty", action="store_true")
    ap.add_argument("--skip-oos", action="store_true")
    ap.add_argument("--limune-only", action="store_true", help="run only LIMUNE and reuse cached comparator rows")
    ap.add_argument("--cached-oos", default=os.path.join(ROOT, "results", "phase4_secondary", "oos_displacement.csv"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.skip_novelty:
        run_novelty_audit(a.out)
    if not a.skip_oos:
        run_oos_audit(a.out, limune_only=a.limune_only, cached_csv=a.cached_oos)


if __name__ == "__main__":
    main()
