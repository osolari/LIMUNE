"""Exact k-nearest neighbours by blocked matrix products (GPU or CPU).

Adapted from MERIDIAN's ``benchmarks/metrics.py::_exact_knn`` (MIT, (c) 2026 Alexander Tarashansky,
OpenEvidence): same blocked ``|q|^2 + |x|^2 - 2 q.x`` scheme, here returning squared distances too.
Exact search costs O(N_q N_ref D); an approximate index for N > 1e6 is planned for Phase 4.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def knn(
    ref: torch.Tensor,
    k: int,
    query: torch.Tensor | None = None,
    exclude_self: bool = False,
    block: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (squared distances, indices), each (n_query, k), sorted ascending.

    With ``query=None`` the reference is queried against itself; ``exclude_self`` then removes
    each point from its own list (by index, so duplicate rows still count as neighbours).
    """
    self_query = query is None
    q_all = ref if self_query else query
    n_ref = ref.shape[0]
    k_eff = min(k, n_ref - (1 if (self_query and exclude_self) else 0))
    if k_eff < 1:
        raise ValueError("not enough reference points for the requested k")
    if block is None:
        block = 2048 if ref.is_cuda else 512
    ref_sq = (ref * ref).sum(1)
    out_d = torch.empty(q_all.shape[0], k_eff, device=ref.device, dtype=torch.float32)
    out_i = torch.empty(q_all.shape[0], k_eff, device=ref.device, dtype=torch.long)
    for s in range(0, q_all.shape[0], block):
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
