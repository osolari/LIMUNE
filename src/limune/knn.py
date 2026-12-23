"""Exact and inverted-file (IVF-Flat) k-nearest neighbours by blocked matrix products (GPU or CPU).

Exact search adapts MERIDIAN's ``benchmarks/metrics.py::_exact_knn`` (MIT, (c) 2026 Alexander
Tarashansky, OpenEvidence), double-blocked over both query and reference tiles so device memory
stays bounded (< 2.2 GB) at any reference size. Above ``ivf_threshold`` (default 250,000, so every
standard 71-dataset dev and held-out benchmark uses exact search), ``IVFIndex`` partitions the
reference by deterministic Lloyd k-means and evaluates exact distances across the ``n_probe``
nearest inverted lists in centroid-contiguous BLAS blocks.
"""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def knn(
    ref: torch.Tensor,
    k: int,
    query: torch.Tensor | None = None,
    exclude_self: bool = False,
    block: int | None = None,
    ref_block: int = 262_144,
    method: str = "exact",
    ivf_threshold: int = 250_000,
    n_probe: int = 24,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (squared distances, indices), each (n_query, k), sorted ascending.

    With ``query=None`` the reference is queried against itself; ``exclude_self`` then removes
    each point from its own list (by index, so duplicate rows still count as neighbours).
    """
    self_query = query is None
    q_all = ref if self_query else query
    n_ref = ref.shape[0]
    n_q = q_all.shape[0]
    k_eff = min(k, n_ref - (1 if (self_query and exclude_self) else 0))
    if k_eff < 1:
        raise ValueError("not enough reference points for the requested k")

    use_ivf = method == "ivf" or (method == "auto" and n_ref > ivf_threshold and n_q > 4096)
    if use_ivf:
        idx = IVFIndex.build(ref, n_probe=n_probe, seed=seed)
        excl = torch.arange(n_q, device=ref.device, dtype=torch.long) if (self_query and exclude_self) else None
        return idx.query(q_all, k_eff, exclude_ids=excl)
    if method not in ("exact", "auto", "ivf"):
        raise ValueError(f"knn method must be 'exact', 'ivf' or 'auto', got {method!r}")

    if block is None:
        block = 2048 if ref.is_cuda else 512
    out_d = torch.empty(n_q, k_eff, device=ref.device, dtype=torch.float32)
    out_i = torch.empty(n_q, k_eff, device=ref.device, dtype=torch.long)

    if n_ref <= ref_block:
        ref_sq = (ref * ref).sum(1)
        for s in range(0, n_q, block):
            q = q_all[s:s + block]
            d2 = (q * q).sum(1, keepdim=True) + ref_sq[None, :] - 2.0 * (q @ ref.T)
            d2.clamp_(min=0.0)
            if self_query and exclude_self:
                rows = torch.arange(q.shape[0], device=ref.device)
                d2[rows, rows + s] = float("inf")
            d, i = torch.topk(d2, k_eff, dim=1, largest=False, sorted=True)
            out_d[s:s + block] = d.float()
            out_i[s:s + block] = i
        return out_d, out_i

    # Double-blocked exact kNN for large n_ref: keeps peak temporary memory <= O(block * ref_block)
    for s in range(0, n_q, block):
        q = q_all[s:s + block]
        bsz = q.shape[0]
        q_sq = (q * q).sum(1, keepdim=True)
        best_d = torch.full((bsz, k_eff), float("inf"), device=ref.device, dtype=torch.float32)
        best_i = torch.zeros((bsz, k_eff), device=ref.device, dtype=torch.long)
        for r0 in range(0, n_ref, ref_block):
            rb = ref[r0:r0 + ref_block]
            rb_sq = (rb * rb).sum(1)
            d2 = q_sq + rb_sq[None, :] - 2.0 * (q @ rb.T)
            d2.clamp_(min=0.0)
            if self_query and exclude_self:
                local = torch.arange(s, s + bsz, device=ref.device) - r0
                inside = (local >= 0) & (local < rb.shape[0])
                if bool(inside.any()):
                    rows = torch.nonzero(inside).squeeze(1)
                    d2[rows, local[inside]] = float("inf")
            kk = min(k_eff, rb.shape[0])
            d_blk, i_blk = torch.topk(d2, kk, dim=1, largest=False, sorted=False)
            merged_d = torch.cat([best_d, d_blk.float()], dim=1)
            merged_i = torch.cat([best_i, i_blk + r0], dim=1)
            best_d, sel = torch.topk(merged_d, k_eff, dim=1, largest=False, sorted=True)
            best_i = torch.gather(merged_i, 1, sel)
        out_d[s:s + block] = best_d
        out_i[s:s + block] = best_i
    return out_d, out_i


class IVFIndex:
    """Pure-PyTorch inverted-file index (IVF-Flat) for million- to ten-million-point kNN on one GPU."""

    @torch.no_grad()
    def __init__(
        self,
        ref: torch.Tensor,
        centroids: torch.Tensor,
        perm: torch.Tensor,
        offsets: torch.Tensor,
        n_probe: int = 24,
    ):
        self.ref = ref
        self.centroids = centroids
        self.perm = perm                  # (n_ref,) int64 or int32 sorted by cluster
        self.offsets = offsets            # (C + 1,) int64 CSR offsets into perm
        self.n_lists = int(centroids.shape[0])
        self.n_probe = min(max(1, int(n_probe)), self.n_lists)

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        ref: torch.Tensor,
        n_lists: int | None = None,
        n_probe: int = 24,
        n_iter: int = 12,
        seed: int = 0,
    ) -> IVFIndex:
        n, d = ref.shape
        dev = ref.device
        if n_lists is None:
            n_lists = min(2048, max(16, int(2 * round(math.sqrt(n)))))
        n_lists = min(n_lists, max(1, n // 4))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        m_train = min(n, max(65_536, 32 * n_lists))
        train_idx = torch.randperm(n, generator=gen)[:m_train].to(dev)
        Xtr = ref[train_idx]
        centroids = Xtr[:n_lists].clone()

        # Batched Lloyd k-means updates on the training subsample
        for _ in range(n_iter):
            _, assign = knn(centroids, 1, query=Xtr, method="exact")
            assign = assign.squeeze(1)
            counts = torch.bincount(assign, minlength=n_lists)
            sums = torch.zeros((n_lists, d), device=dev, dtype=torch.float32)
            sums.index_add_(0, assign, Xtr.float())
            non_empty = counts > 0
            centroids[non_empty] = (sums[non_empty] / counts[non_empty, None].float()).to(ref.dtype)

        # Partition all reference points across inverted lists in bounded chunks
        assign_all = torch.empty(n, device=dev, dtype=torch.int32)
        c_sq = (centroids * centroids).sum(1)
        step = 262_144
        for s in range(0, n, step):
            xb = ref[s:s + step]
            d2 = (xb * xb).sum(1, keepdim=True) + c_sq[None, :] - 2.0 * (xb @ centroids.T)
            assign_all[s:s + step] = d2.argmin(dim=1).to(torch.int32)
            del d2
        perm = torch.argsort(assign_all)
        counts_all = torch.bincount(assign_all.long(), minlength=n_lists)
        offsets = torch.zeros(n_lists + 1, device=dev, dtype=torch.long)
        offsets[1:] = torch.cumsum(counts_all, dim=0)
        return cls(ref=ref, centroids=centroids, perm=perm, offsets=offsets, n_probe=n_probe)

    @torch.no_grad()
    def query(
        self,
        query: torch.Tensor,
        k: int,
        exclude_ids: torch.Tensor | None = None,
        macro_batch: int = 262_144,
        tile_q: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query the index in bounded macro-batches by inverted centroid-contiguous GEMMs."""
        n_q = query.shape[0]
        dev = self.ref.device
        out_d = torch.empty((n_q, k), device=dev, dtype=torch.float32)
        out_i = torch.empty((n_q, k), device=dev, dtype=torch.long)
        n_probe = self.n_probe

        for q0 in range(0, n_q, macro_batch):
            q1 = min(n_q, q0 + macro_batch)
            qb = query[q0:q1]
            m = q1 - q0
            excl_b = exclude_ids[q0:q1] if exclude_ids is not None else None
            _, probes = knn(self.centroids, n_probe, query=qb, method="exact")  # (m, n_probe)

            # Group (query_local_id, probed_cluster) by cluster so each reference list is gathered once
            flat_c = probes.reshape(-1)
            flat_q = torch.arange(m, device=dev, dtype=torch.int32).repeat_interleave(n_probe)
            order = torch.argsort(flat_c)
            sorted_c = flat_c[order]
            sorted_q = flat_q[order]
            q_counts = torch.bincount(sorted_c, minlength=self.n_lists)
            q_offs = torch.zeros(self.n_lists + 1, device=dev, dtype=torch.long)
            q_offs[1:] = torch.cumsum(q_counts, dim=0)
            del probes, flat_c, flat_q, order

            best_d = torch.full((m, k), float("inf"), device=dev, dtype=torch.float32)
            best_i = torch.full((m, k), -1, device=dev, dtype=torch.long)
            q_offs_cpu = q_offs.cpu().tolist()
            r_offs_cpu = self.offsets.cpu().tolist()

            for c in range(self.n_lists):
                qs0, qs1 = q_offs_cpu[c], q_offs_cpu[c + 1]
                rs0, rs1 = r_offs_cpu[c], r_offs_cpu[c + 1]
                if qs0 == qs1 or rs0 == rs1:
                    continue
                r_ids = self.perm[rs0:rs1]
                rc = self.ref[r_ids]
                rc_sq = (rc * rc).sum(1)
                q_ids_all = sorted_q[qs0:qs1].long()
                kk = min(k, rc.shape[0])

                for t0 in range(0, q_ids_all.shape[0], tile_q):
                    q_ids = q_ids_all[t0:t0 + tile_q]
                    qt = qb[q_ids]
                    d2 = (qt * qt).sum(1, keepdim=True) + rc_sq[None, :] - 2.0 * (qt @ rc.T)
                    d2.clamp_(min=0.0)
                    if excl_b is not None:
                        same = excl_b[q_ids, None] == r_ids[None, :]
                        if bool(same.any()):
                            d2.masked_fill_(same, float("inf"))
                    d_cand, loc_i = torch.topk(d2, kk, dim=1, largest=False, sorted=False)
                    cand_i = r_ids[loc_i]
                    merged_d = torch.cat([best_d[q_ids], d_cand.float()], dim=1)
                    merged_i = torch.cat([best_i[q_ids], cand_i], dim=1)
                    nd, sel = torch.topk(merged_d, k, dim=1, largest=False, sorted=False)
                    best_d[q_ids] = nd
                    best_i[q_ids] = torch.gather(merged_i, 1, sel)

            # Rare fallback if an inverted probe set had fewer than k total points
            missing = (best_i < 0).any(dim=1)
            if bool(missing.any()):
                miss_rows = torch.nonzero(missing).squeeze(1)
                fd, fi = knn(self.ref, k + 1, query=qb[miss_rows], method="exact")
                if excl_b is not None:
                    for r_idx, q_loc in enumerate(miss_rows.tolist()):
                        keep = fi[r_idx] != int(excl_b[q_loc].item())
                        best_d[q_loc] = fd[r_idx][keep][:k]
                        best_i[q_loc] = fi[r_idx][keep][:k]
                else:
                    best_d[miss_rows] = fd[:, :k]
                    best_i[miss_rows] = fi[:, :k]

            # Final ascending sort per query row
            best_d, ord_k = torch.sort(best_d, dim=1)
            best_i = torch.gather(best_i, 1, ord_k)
            out_d[q0:q1] = best_d
            out_i[q0:q1] = best_i
        return out_d, out_i
