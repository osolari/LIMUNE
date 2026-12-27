"""Fused Triton GPU kernels for LIMUNE's three per-iteration hot paths (2-D embeddings):

1. ``triton_attract_csr_2d`` / ``triton_attract_2d``: sparse KL edge attraction gradient,
   diagonal curvature, and optional sum_e P_e log w(d_e^2). The CSR path assigns one thread per
   vertex with zero global atomics and deterministic FP32 accumulation.
2. ``triton_pair_moments_2d`` / ``triton_pair_grad_2d``: coalesced ``(K, N)`` regular-pair-graph
   rank-copula / affine-Gaussian moments and gradient in full FP32 throughput (FP64 block sums).
   When ``symmetric=True`` (every edge (i, j) present in both i's and j's columns), ``grad`` runs
   with zero global atomics.
3. ``triton_cic_deposit_2d`` / ``triton_cic_gather_2d``: fused bilinear particle-mesh deposition
   (with exact 4x4 corner self-interaction accumulation) and force gathering for Parseval FFT.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/macOS environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def triton_available(tensor: torch.Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda and tensor.dtype == torch.float32


if HAS_TRITON:

    @triton.jit
    def _csr_scatter_kernel(
        rows_ptr,
        cols_ptr,
        vals_ptr,
        cursor_ptr,
        out_cols_ptr,
        out_vals_ptr,
        n_edges,
        UNDIRECTED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_edges
        r = tl.load(rows_ptr + offs, mask=mask, other=0).to(tl.int64)
        c = tl.load(cols_ptr + offs, mask=mask, other=0).to(tl.int64)
        v = tl.load(vals_ptr + offs, mask=mask, other=0.0)
        pr = tl.atomic_add(cursor_ptr + r, 1, mask=mask).to(tl.int64)
        tl.store(out_cols_ptr + pr, c.to(tl.int32), mask=mask)
        tl.store(out_vals_ptr + pr, v, mask=mask)
        if UNDIRECTED:
            pc = tl.atomic_add(cursor_ptr + c, 1, mask=mask).to(tl.int64)
            tl.store(out_cols_ptr + pc, r.to(tl.int32), mask=mask)
            tl.store(out_vals_ptr + pc, v, mask=mask)

    @triton.jit
    def _attract_csr_rowblock_2d_kernel(
        Y_ptr,
        row_ptr,
        cols_ptr,
        vals_ptr,
        A_ptr,
        K_ptr,
        plogw_ptr,
        nu,
        COMPUTE_LOSS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """One program per vertex r: coalesced stride-1 loads over r's CSR neighbours, zero atomics."""
        r = tl.program_id(0).to(tl.int64)
        yx = tl.load(Y_ptr + r * 2)
        yy = tl.load(Y_ptr + r * 2 + 1)

        start = tl.load(row_ptr + r).to(tl.int64)
        end = tl.load(row_ptr + r + 1).to(tl.int64)
        deg = end - start

        ax = tl.zeros([BLOCK_E], dtype=tl.float32)
        ay = tl.zeros([BLOCK_E], dtype=tl.float32)
        kacc = tl.zeros([BLOCK_E], dtype=tl.float32)
        lacc = tl.zeros([BLOCK_E], dtype=tl.float32)
        inv_nu = 1.0 / nu
        lane = tl.arange(0, BLOCK_E).to(tl.int64)

        for base in range(0, deg, BLOCK_E):
            e = start + base + lane
            emask = e < end
            c = tl.load(cols_ptr + e, mask=emask, other=0).to(tl.int64)
            p = tl.load(vals_ptr + e, mask=emask, other=0.0)
            cx = tl.load(Y_ptr + c * 2, mask=emask, other=0.0)
            cy = tl.load(Y_ptr + c * 2 + 1, mask=emask, other=0.0)
            dx = yx - cx
            dy = yy - cy
            d2 = dx * dx + dy * dy
            u = 1.0 / (1.0 + d2 * inv_nu)
            pu = tl.where(emask, p * u, 0.0)
            ax += pu * dx
            ay += pu * dy
            kacc += pu
            if COMPUTE_LOSS:
                logw = -0.5 * (nu + 1.0) * tl.log(1.0 + d2 * inv_nu)
                lacc += tl.where(emask, p * logw, 0.0)

        tl.store(A_ptr + r * 2, tl.sum(ax, axis=0))
        tl.store(A_ptr + r * 2 + 1, tl.sum(ay, axis=0))
        tl.store(K_ptr + r, tl.sum(kacc, axis=0))
        if COMPUTE_LOSS:
            tl.store(plogw_ptr + r, tl.sum(lacc, axis=0).to(tl.float64))

    @triton.jit
    def _dbd_step_2d_kernel(
        Y_ptr,
        A_ptr,
        F_ptr,
        K_ptr,
        ggrad_ptr,
        gcurv_ptr,
        upd_ptr,
        gains_ptr,
        c_rho,
        c_gam_invZ,
        lam_now,
        mom,
        lr,
        cap,
        n_rows,
        HAS_GLOB: tl.constexpr,
        PRECOND: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused KL+global gradient combination, Jacobi preconditioning, delta-bar-delta, trust-region cap & Y update."""
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        mask = rows < n_rows
        r64 = rows.to(tl.int64)

        ax = tl.load(A_ptr + r64 * 2, mask=mask, other=0.0)
        ay = tl.load(A_ptr + r64 * 2 + 1, mask=mask, other=0.0)
        fx = tl.load(F_ptr + r64 * 2, mask=mask, other=0.0)
        fy = tl.load(F_ptr + r64 * 2 + 1, mask=mask, other=0.0)

        gx = c_rho * ax - c_gam_invZ * fx
        gy = c_rho * ay - c_gam_invZ * fy

        if HAS_GLOB:
            ggx = tl.load(ggrad_ptr + r64 * 2, mask=mask, other=0.0)
            ggy = tl.load(ggrad_ptr + r64 * 2 + 1, mask=mask, other=0.0)
            gx = gx + lam_now * ggx
            gy = gy + lam_now * ggy
            if PRECOND:
                k_att = c_rho * tl.load(K_ptr + r64, mask=mask, other=0.0)
                h = lam_now * tl.load(gcurv_ptr + r64, mask=mask, other=0.0)
                denom = tl.maximum(k_att + h, 1e-30)
                scale = k_att / denom
                gx = gx * scale
                gy = gy * scale

        ux = tl.load(upd_ptr + r64 * 2, mask=mask, other=0.0)
        uy = tl.load(upd_ptr + r64 * 2 + 1, mask=mask, other=0.0)
        gnx = tl.load(gains_ptr + r64 * 2, mask=mask, other=1.0)
        gny = tl.load(gains_ptr + r64 * 2 + 1, mask=mask, other=1.0)

        gnx = tl.maximum(tl.where(gx * ux > 0.0, gnx * 0.8, gnx + 0.2), 0.01)
        gny = tl.maximum(tl.where(gy * uy > 0.0, gny * 0.8, gny + 0.2), 0.01)

        ux = mom * ux - lr * gnx * gx
        uy = mom * uy - lr * gny * gy

        norm = tl.sqrt(ux * ux + uy * uy)
        capped = norm > cap
        fac = tl.where(capped, cap / tl.maximum(norm, 1e-30), 1.0)
        ux = ux * fac
        uy = uy * fac

        yx = tl.load(Y_ptr + r64 * 2, mask=mask, other=0.0) + ux
        yy = tl.load(Y_ptr + r64 * 2 + 1, mask=mask, other=0.0) + uy

        tl.store(gains_ptr + r64 * 2, gnx, mask=mask)
        tl.store(gains_ptr + r64 * 2 + 1, gny, mask=mask)
        tl.store(upd_ptr + r64 * 2, ux, mask=mask)
        tl.store(upd_ptr + r64 * 2 + 1, uy, mask=mask)
        tl.store(Y_ptr + r64 * 2, yx, mask=mask)
        tl.store(Y_ptr + r64 * 2 + 1, yy, mask=mask)

    @triton.jit
    def _attract_2d_kernel(
        Y_ptr,
        rows_ptr,
        cols_ptr,
        vals_ptr,
        A_ptr,
        K_ptr,
        plogw_ptr,
        nu,
        n_edges,
        UNDIRECTED: tl.constexpr,
        COMPUTE_LOSS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_edges

        r = tl.load(rows_ptr + offs, mask=mask, other=0).to(tl.int64)
        c = tl.load(cols_ptr + offs, mask=mask, other=0).to(tl.int64)
        p = tl.load(vals_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        rx = tl.load(Y_ptr + r * 2, mask=mask, other=0.0)
        ry = tl.load(Y_ptr + r * 2 + 1, mask=mask, other=0.0)
        cx = tl.load(Y_ptr + c * 2, mask=mask, other=0.0)
        cy = tl.load(Y_ptr + c * 2 + 1, mask=mask, other=0.0)

        dx = rx - cx
        dy = ry - cy
        d2 = dx * dx + dy * dy
        inv_nu = 1.0 / nu
        u = 1.0 / (1.0 + d2 * inv_nu)
        pu = p * u
        fx = pu * dx
        fy = pu * dy

        tl.atomic_add(A_ptr + r * 2, fx, mask=mask)
        tl.atomic_add(A_ptr + r * 2 + 1, fy, mask=mask)
        tl.atomic_add(K_ptr + r, pu, mask=mask)
        if UNDIRECTED:
            tl.atomic_add(A_ptr + c * 2, -fx, mask=mask)
            tl.atomic_add(A_ptr + c * 2 + 1, -fy, mask=mask)
            tl.atomic_add(K_ptr + c, pu, mask=mask)

        if COMPUTE_LOSS:
            logw = -0.5 * (nu + 1.0) * tl.log(1.0 + d2 * inv_nu)
            contrib = tl.where(mask, p * logw, 0.0)
            tl.store(plogw_ptr + pid, tl.sum(contrib.to(tl.float64), axis=0))

    @triton.jit
    def _pair_moments_kn_2d_kernel(
        Y_ptr,
        peers_kn_ptr,
        targ_kn_ptr,
        out_d_ptr,
        out_d2_ptr,
        out_dt_ptr,
        out_cnt_ptr,
        eps2,
        n_rows,
        K,
        UINT16_TARG: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Coalesced (K, N) layout: thread r loads peers[m * N + r] with stride 1."""
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        rmask = rows < n_rows
        r64 = rows.to(tl.int64)
        n64 = tl.full((), n_rows, tl.int64)

        yx = tl.load(Y_ptr + r64 * 2, mask=rmask, other=0.0)
        yy = tl.load(Y_ptr + r64 * 2 + 1, mask=rmask, other=0.0)

        acc_d = tl.zeros([BLOCK], dtype=tl.float32)
        acc_d2 = tl.zeros([BLOCK], dtype=tl.float32)
        acc_dt = tl.zeros([BLOCK], dtype=tl.float32)
        acc_cnt = tl.zeros([BLOCK], dtype=tl.float32)
        inv_u16 = 1.0 / 65535.0
        eps2_f = eps2.to(tl.float32)

        for m in range(0, K):
            p_off = m * n64 + r64
            peer = tl.load(peers_kn_ptr + p_off, mask=rmask, other=0).to(tl.int64)
            valid = rmask & (peer != r64)
            px = tl.load(Y_ptr + peer * 2, mask=valid, other=0.0)
            py = tl.load(Y_ptr + peer * 2 + 1, mask=valid, other=0.0)
            dx = yx - px
            dy = yy - py
            d2 = dx * dx + dy * dy + eps2_f
            d = tl.sqrt(d2)
            if UINT16_TARG:
                tval = tl.load(targ_kn_ptr + p_off, mask=valid, other=0).to(tl.float32) * inv_u16
            else:
                tval = tl.load(targ_kn_ptr + p_off, mask=valid, other=0.0)
            w = tl.where(valid, 1.0, 0.0)
            acc_d += d * w
            acc_d2 += d2 * w
            acc_dt += (d * tval) * w
            acc_cnt += w

        tl.store(out_d_ptr + pid, tl.sum(acc_d.to(tl.float64), axis=0))
        tl.store(out_d2_ptr + pid, tl.sum(acc_d2.to(tl.float64), axis=0))
        tl.store(out_dt_ptr + pid, tl.sum(acc_dt.to(tl.float64), axis=0))
        tl.store(out_cnt_ptr + pid, tl.sum(acc_cnt.to(tl.float64), axis=0))

    @triton.jit
    def _pair_grad_kn_2d_kernel(
        Y_ptr,
        peers_kn_ptr,
        targ_kn_ptr,
        grad_ptr,
        eps2,
        coef,
        tm,
        inv_t,
        dm,
        inv_d,
        n_rows,
        K,
        UINT16_TARG: tl.constexpr,
        SYMMETRIC: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Coalesced (K, N) gradient kernel. SYMMETRIC=True writes grad[r] with zero atomics."""
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        rmask = rows < n_rows
        r64 = rows.to(tl.int64)
        n64 = tl.full((), n_rows, tl.int64)

        yx = tl.load(Y_ptr + r64 * 2, mask=rmask, other=0.0)
        yy = tl.load(Y_ptr + r64 * 2 + 1, mask=rmask, other=0.0)

        gx = tl.zeros([BLOCK], dtype=tl.float32)
        gy = tl.zeros([BLOCK], dtype=tl.float32)
        inv_u16 = 1.0 / 65535.0
        eps2_f = eps2.to(tl.float32)
        coef_f = coef.to(tl.float32)
        tm_f = tm.to(tl.float32)
        inv_t_f = inv_t.to(tl.float32)
        dm_f = dm.to(tl.float32)
        inv_d_f = inv_d.to(tl.float32)

        for m in range(0, K):
            p_off = m * n64 + r64
            peer = tl.load(peers_kn_ptr + p_off, mask=rmask, other=0).to(tl.int64)
            valid = rmask & (peer != r64)
            px = tl.load(Y_ptr + peer * 2, mask=valid, other=0.0)
            py = tl.load(Y_ptr + peer * 2 + 1, mask=valid, other=0.0)
            dx = yx - px
            dy = yy - py
            d = tl.sqrt(dx * dx + dy * dy + eps2_f)
            if UINT16_TARG:
                tval = tl.load(targ_kn_ptr + p_off, mask=valid, other=0).to(tl.float32) * inv_u16
            else:
                tval = tl.load(targ_kn_ptr + p_off, mask=valid, other=0.0)
            e = (tval - tm_f) * inv_t_f - (d - dm_f) * inv_d_f
            s = tl.where(valid, (coef_f * e) / d, 0.0)
            ux = s * dx
            uy = s * dy
            gx += ux
            gy += uy
            if not SYMMETRIC:
                tl.atomic_add(grad_ptr + peer * 2, -ux, mask=valid)
                tl.atomic_add(grad_ptr + peer * 2 + 1, -uy, mask=valid)

        if SYMMETRIC:
            # Each undirected pair (i, j) is visited twice (at i and at j) with opposite signs;
            # coef is already scaled for M = K * N directed entries, so total gradient on i is 2 * gx.
            tl.store(grad_ptr + r64 * 2, 2.0 * gx, mask=rmask)
            tl.store(grad_ptr + r64 * 2 + 1, 2.0 * gy, mask=rmask)
        else:
            tl.atomic_add(grad_ptr + r64 * 2, gx, mask=rmask)
            tl.atomic_add(grad_ptr + r64 * 2 + 1, gy, mask=rmask)

    @triton.jit
    def _cic_deposit_2d_kernel(
        Y_ptr,
        rho_ptr,
        selfz_ptr,
        lo_x,
        lo_y,
        inv_h,
        G,
        w_adj,
        w_diag,
        n_pts,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pts
        o64 = offs.to(tl.int64)

        x = tl.load(Y_ptr + o64 * 2, mask=mask, other=0.0)
        y = tl.load(Y_ptr + o64 * 2 + 1, mask=mask, other=0.0)

        fx = (x - lo_x) * inv_h
        fy = (y - lo_y) * inv_h
        max_i = G - 2
        ix = tl.minimum(tl.maximum(tl.floor(fx).to(tl.int32), 0), max_i)
        iy = tl.minimum(tl.maximum(tl.floor(fy).to(tl.int32), 0), max_i)
        tx = tl.minimum(tl.maximum(fx - ix.to(tl.float32), 0.0), 1.0)
        ty = tl.minimum(tl.maximum(fy - iy.to(tl.float32), 0.0), 1.0)

        omx = 1.0 - tx
        omy = 1.0 - ty
        w00 = omx * omy
        w10 = tx * omy
        w01 = omx * ty
        w11 = tx * ty

        G64 = G.to(tl.int64)
        base = ix.to(tl.int64) * G64 + iy.to(tl.int64)

        tl.atomic_add(rho_ptr + base, w00, mask=mask)
        tl.atomic_add(rho_ptr + base + G64, w10, mask=mask)
        tl.atomic_add(rho_ptr + base + 1, w01, mask=mask)
        tl.atomic_add(rho_ptr + base + G64 + 1, w11, mask=mask)

        sq = w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11
        adj = 2.0 * (w00 * w10 + w00 * w01 + w10 * w11 + w01 * w11)
        diag = 2.0 * (w00 * w11 + w10 * w01)
        sz = tl.where(mask, sq + w_adj.to(tl.float32) * adj + w_diag.to(tl.float32) * diag, 0.0)
        tl.store(selfz_ptr + pid, tl.sum(sz.to(tl.float64), axis=0))

    @triton.jit
    def _cic_gather_2d_kernel(
        Y_ptr,
        phi_x_ptr,
        phi_y_ptr,
        F_ptr,
        lo_x,
        lo_y,
        inv_h,
        G,
        n_pts,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_pts
        o64 = offs.to(tl.int64)

        x = tl.load(Y_ptr + o64 * 2, mask=mask, other=0.0)
        y = tl.load(Y_ptr + o64 * 2 + 1, mask=mask, other=0.0)

        fx = (x - lo_x) * inv_h
        fy = (y - lo_y) * inv_h
        max_i = G - 2
        ix = tl.minimum(tl.maximum(tl.floor(fx).to(tl.int32), 0), max_i)
        iy = tl.minimum(tl.maximum(tl.floor(fy).to(tl.int32), 0), max_i)
        tx = tl.minimum(tl.maximum(fx - ix.to(tl.float32), 0.0), 1.0)
        ty = tl.minimum(tl.maximum(fy - iy.to(tl.float32), 0.0), 1.0)

        omx = 1.0 - tx
        omy = 1.0 - ty
        w00 = omx * omy
        w10 = tx * omy
        w01 = omx * ty
        w11 = tx * ty

        G64 = G.to(tl.int64)
        base = ix.to(tl.int64) * G64 + iy.to(tl.int64)
        i00 = base
        i10 = base + G64
        i01 = base + 1
        i11 = base + G64 + 1

        gx = (
            tl.load(phi_x_ptr + i00, mask=mask, other=0.0) * w00
            + tl.load(phi_x_ptr + i10, mask=mask, other=0.0) * w10
            + tl.load(phi_x_ptr + i01, mask=mask, other=0.0) * w01
            + tl.load(phi_x_ptr + i11, mask=mask, other=0.0) * w11
        )
        gy = (
            tl.load(phi_y_ptr + i00, mask=mask, other=0.0) * w00
            + tl.load(phi_y_ptr + i10, mask=mask, other=0.0) * w10
            + tl.load(phi_y_ptr + i01, mask=mask, other=0.0) * w01
            + tl.load(phi_y_ptr + i11, mask=mask, other=0.0) * w11
        )
        tl.store(F_ptr + o64 * 2, gx, mask=mask)
        tl.store(F_ptr + o64 * 2 + 1, gy, mask=mask)

    @triton.jit
    def _entropic_rows_kernel(
        d2_ptr,
        p_ptr,
        beta_ptr,
        target,
        n_rows,
        k_cols,
        N_ITER: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """One program per row: loads k squared distances into registers, runs float64 bisection."""
        r = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, BLOCK_K)
        mask = lane < k_cols
        row_off = r * k_cols

        d_raw = tl.load(d2_ptr + row_off + lane, mask=mask, other=0.0).to(tl.float64)
        d0 = tl.load(d2_ptr + row_off).to(tl.float64)
        d_last = tl.load(d2_ptr + row_off + (k_cols - 1)).to(tl.float64)
        scale = tl.maximum(d_last - d0, 1e-12)
        dn = (d_raw - d0) / scale

        lo = tl.full((), -20.0, tl.float64)
        hi = tl.full((), 20.0, tl.float64)
        for _ in range(N_ITER):
            mid = 0.5 * (lo + hi)
            beta = tl.exp(mid)
            logits = tl.where(mask, -beta * dn, -1e30)
            mmax = tl.max(logits, axis=0)
            ex = tl.where(mask, tl.exp(logits - mmax), 0.0)
            sum_ex = tl.sum(ex, axis=0)
            logz = mmax + tl.log(sum_ex)
            p_row = ex / sum_ex
            H = logz + beta * tl.sum(p_row * dn, axis=0)
            too_flat = H > target
            lo = tl.where(too_flat, mid, lo)
            hi = tl.where(too_flat, hi, mid)

        beta = tl.exp(0.5 * (lo + hi))
        logits = tl.where(mask, -beta * dn, -1e30)
        mmax = tl.max(logits, axis=0)
        ex = tl.where(mask, tl.exp(logits - mmax), 0.0)
        p_row = ex / tl.sum(ex, axis=0)
        tl.store(p_ptr + row_off + lane, p_row.to(tl.float32), mask=mask)
        tl.store(beta_ptr + r, beta / scale)

    @triton.jit
    def _transform_step_2d_kernel(
        Y_ptr,
        Yref_ptr,
        cols_cm_ptr,
        probs_cm_ptr,
        phi_w_ptr,
        phi_fx_ptr,
        phi_fy_ptr,
        Yout_ptr,
        Yl_ptr,
        Teff_lm_ptr,
        out_flag_ptr,
        step_norm_ptr,
        n_q,
        C_cols,
        n_out_ref,
        L_land,
        lo_x,
        lo_y,
        hi_x,
        hi_y,
        inv_h,
        G,
        nu,
        c_const,
        gamma,
        lam,
        alpha_g,
        beta_g,
        inv_s2,
        damping,
        cap,
        eps2_g,
        HAS_OUT_REF: tl.constexpr,
        USE_GLOB: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused 2-D damped diagonal Newton step for conditional MAP placement eq. (9)."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = rows < n_q
        r64 = rows.to(tl.int64)
        m64 = tl.full((), n_q, tl.int64)

        yx = tl.load(Y_ptr + r64 * 2, mask=mask, other=0.0)
        yy = tl.load(Y_ptr + r64 * 2 + 1, mask=mask, other=0.0)

        in_box = (yx >= lo_x) & (yx <= hi_x) & (yy >= lo_y) & (yy <= hi_y)
        active = mask & in_box
        tl.store(out_flag_ptr + r64, tl.where(in_box, 0, 1).to(tl.int8), mask=mask)

        # 1. Multi-scale conditional KL attraction & curvature
        ax = tl.zeros([BLOCK_M], dtype=tl.float32)
        ay = tl.zeros([BLOCK_M], dtype=tl.float32)
        katt = tl.zeros([BLOCK_M], dtype=tl.float32)
        inv_nu = 1.0 / nu
        for j in range(0, C_cols):
            off = j * m64 + r64
            p = tl.load(probs_cm_ptr + off, mask=active, other=0.0)
            c_idx = tl.load(cols_cm_ptr + off, mask=active, other=0).to(tl.int64)
            rx = tl.load(Yref_ptr + c_idx * 2, mask=active, other=0.0)
            ry = tl.load(Yref_ptr + c_idx * 2 + 1, mask=active, other=0.0)
            dx = yx - rx
            dy = yy - ry
            u = 1.0 / (1.0 + (dx * dx + dy * dy) * inv_nu)
            pu = p * u
            ax += pu * dx
            ay += pu * dy
            katt += pu

        # 2. Frozen reference FFT bilinear gather (potential z and repulsive force F)
        fx_g = (yx - lo_x) * inv_h
        fy_g = (yy - lo_y) * inv_h
        max_i = G - 2
        ix = tl.minimum(tl.maximum(tl.floor(fx_g).to(tl.int32), 0), max_i)
        iy = tl.minimum(tl.maximum(tl.floor(fy_g).to(tl.int32), 0), max_i)
        tx = tl.minimum(tl.maximum(fx_g - ix.to(tl.float32), 0.0), 1.0)
        ty = tl.minimum(tl.maximum(fy_g - iy.to(tl.float32), 0.0), 1.0)
        omx = 1.0 - tx
        omy = 1.0 - ty
        w00 = omx * omy
        w10 = tx * omy
        w01 = omx * ty
        w11 = tx * ty

        G64 = G.to(tl.int64)
        base = ix.to(tl.int64) * G64 + iy.to(tl.int64)
        i00 = base
        i10 = base + G64
        i01 = base + 1
        i11 = base + G64 + 1

        z = (
            tl.load(phi_w_ptr + i00, mask=active, other=0.0) * w00
            + tl.load(phi_w_ptr + i10, mask=active, other=0.0) * w10
            + tl.load(phi_w_ptr + i01, mask=active, other=0.0) * w01
            + tl.load(phi_w_ptr + i11, mask=active, other=0.0) * w11
        )
        rep_x = (
            tl.load(phi_fx_ptr + i00, mask=active, other=0.0) * w00
            + tl.load(phi_fx_ptr + i10, mask=active, other=0.0) * w10
            + tl.load(phi_fx_ptr + i01, mask=active, other=0.0) * w01
            + tl.load(phi_fx_ptr + i11, mask=active, other=0.0) * w11
        )
        rep_y = (
            tl.load(phi_fy_ptr + i00, mask=active, other=0.0) * w00
            + tl.load(phi_fy_ptr + i10, mask=active, other=0.0) * w10
            + tl.load(phi_fy_ptr + i01, mask=active, other=0.0) * w01
            + tl.load(phi_fy_ptr + i11, mask=active, other=0.0) * w11
        )

        # Optional exact contribution from reference outliers outside the FFT box
        if HAS_OUT_REF:
            exp_w = -0.5 * (nu + 1.0)
            for o in range(0, n_out_ref):
                ox = tl.load(Yout_ptr + o * 2)
                oy = tl.load(Yout_ptr + o * 2 + 1)
                dx = yx - ox
                dy = yy - oy
                d2 = dx * dx + dy * dy
                t = 1.0 + d2 * inv_nu
                w_o = tl.exp(exp_w * tl.log(t))
                g_o = w_o / t
                z += w_o
                rep_x += g_o * dx
                rep_y += g_o * dy

        inv_z = 1.0 / tl.maximum(z, 1e-30)
        gx = c_const * (ax - gamma * rep_x * inv_z)
        gy = c_const * (ay - gamma * rep_y * inv_z)
        curv = c_const * katt

        # 3. Optional conditional global distance likelihood (copula or affine Gaussian)
        if USE_GLOB:
            ggx = tl.zeros([BLOCK_M], dtype=tl.float32)
            ggy = tl.zeros([BLOCK_M], dtype=tl.float32)
            for l in range(0, L_land):
                lx = tl.load(Yl_ptr + l * 2)
                ly = tl.load(Yl_ptr + l * 2 + 1)
                tval = tl.load(Teff_lm_ptr + l * m64 + r64, mask=active, other=0.0)
                dx = yx - lx
                dy = yy - ly
                d = tl.sqrt(dx * dx + dy * dy + eps2_g)
                res = tval - alpha_g - beta_g * d
                coef = (res * (-beta_g) * inv_s2) / d
                ggx += coef * dx
                ggy += coef * dy
            gx += lam * ggx
            gy += lam * ggy
            curv += lam * (L_land * beta_g * beta_g * inv_s2)

        # 4. Capped damped diagonal Newton update
        inv_curv = -damping / tl.maximum(curv, 1e-12)
        sx = gx * inv_curv
        sy = gy * inv_curv
        snorm = tl.sqrt(sx * sx + sy * sy)
        s_scale = tl.where(snorm > cap, cap / tl.maximum(snorm, 1e-30), 1.0)
        sx *= s_scale
        sy *= s_scale

        tl.store(Y_ptr + r64 * 2, yx + sx, mask=active)
        tl.store(Y_ptr + r64 * 2 + 1, yy + sy, mask=active)
        eff_norm = tl.where(active, snorm * s_scale, 0.0)
        tl.store(step_norm_ptr + pid, tl.max(eff_norm, axis=0))


@torch.no_grad()
def build_directed_csr(
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    n: int,
    undirected: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-temp-VRAM counting-sort conversion of COO edges to directed GPU CSR (row_ptr, cols, vals)."""
    assert HAS_TRITON
    n_edges = int(vals.shape[0])
    n_dir = n_edges * (2 if undirected else 1)
    counts = torch.zeros(n, device=device, dtype=torch.int64)
    chunk = n_edges if (rows.is_cuda and cols.is_cuda) else 16_000_000
    for s in range(0, n_edges, chunk):
        e = min(n_edges, s + chunk)
        rb = rows[s:e].to(device, dtype=torch.long)
        counts += torch.bincount(rb, minlength=n)
        if undirected:
            cb = cols[s:e].to(device, dtype=torch.long)
            counts += torch.bincount(cb, minlength=n)
    row_ptr = torch.zeros(n + 1, device=device, dtype=torch.int64)
    row_ptr[1:] = torch.cumsum(counts, dim=0)
    cursor = row_ptr[:-1].to(torch.int32).clone()
    out_cols = torch.empty(n_dir, device=device, dtype=torch.int32)
    out_vals = torch.empty(n_dir, device=device, dtype=torch.float32)
    BLOCK = 1024
    for s in range(0, n_edges, chunk):
        e = min(n_edges, s + chunk)
        m = e - s
        rb = rows[s:e].to(device, dtype=torch.int32).contiguous()
        cb = cols[s:e].to(device, dtype=torch.int32).contiguous()
        vb = vals[s:e].to(device, dtype=torch.float32).contiguous()
        grid = ((m + BLOCK - 1) // BLOCK,)
        _csr_scatter_kernel[grid](
            rb, cb, vb, cursor, out_cols, out_vals,
            m, UNDIRECTED=undirected, BLOCK=BLOCK,
        )
    return row_ptr, out_cols, out_vals


@torch.no_grad()
def triton_attract_csr_2d(
    Y: torch.Tensor,
    row_ptr: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    nu: float,
    compute_loss: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Zero-atomic, coalesced 1-block-per-vertex 2-D KL attraction from directed CSR edges."""
    assert HAS_TRITON
    Y = Y.contiguous()
    n = Y.shape[0]
    A = torch.empty_like(Y)
    k_raw = torch.empty(n, device=Y.device, dtype=Y.dtype)
    pl_buf = torch.empty(n, device=Y.device, dtype=torch.float64) if compute_loss else torch.empty(1, device=Y.device, dtype=torch.float64)
    _attract_csr_rowblock_2d_kernel[(n,)](
        Y, row_ptr, cols, vals, A, k_raw, pl_buf,
        float(nu), COMPUTE_LOSS=compute_loss, BLOCK_E=128, num_warps=4,
    )
    plogw = float(pl_buf.sum().item()) if compute_loss else 0.0
    return A, k_raw, plogw


@torch.no_grad()
def triton_dbd_step_2d(
    Y: torch.Tensor,
    A: torch.Tensor,
    F: torch.Tensor,
    k_raw: torch.Tensor,
    ggrad: torch.Tensor | None,
    gcurv: torch.Tensor | None,
    upd: torch.Tensor,
    gains: torch.Tensor,
    c_rho: float,
    c_gam_invZ: float,
    lam_now: float,
    mom: float,
    lr: float,
    cap: float,
    precond: bool,
) -> None:
    """In-place fused gradient combination, Jacobi preconditioning, delta-bar-delta, cap & Y update."""
    assert HAS_TRITON
    n = Y.shape[0]
    has_glob = ggrad is not None
    dummy = Y
    gg = ggrad.contiguous() if ggrad is not None else dummy
    gc = gcurv.contiguous() if gcurv is not None else k_raw
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _dbd_step_2d_kernel[grid](
        Y, A, F, k_raw, gg, gc, upd, gains,
        float(c_rho), float(c_gam_invZ), float(lam_now), float(mom), float(lr), float(cap),
        n, HAS_GLOB=has_glob, PRECOND=(has_glob and precond and gcurv is not None), BLOCK=BLOCK,
    )
    Y.sub_(Y.mean(0, keepdim=True))


@torch.no_grad()
def triton_attract_2d(
    Y: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    nu: float,
    undirected: bool,
    compute_loss: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fused 2-D KL attraction gradient A, diagonal curvature k_raw, and optional sum(P * log w)."""
    assert HAS_TRITON
    Y = Y.contiguous()
    n = Y.shape[0]
    A = torch.zeros_like(Y)
    k_raw = torch.zeros(n, device=Y.device, dtype=Y.dtype)
    n_edges = int(vals.shape[0])
    if n_edges == 0:
        return A, k_raw, 0.0

    BLOCK = 1024
    on_gpu = rows.is_cuda and cols.is_cuda and vals.is_cuda
    chunk = n_edges if on_gpu else 16_000_000
    plogw_tot = 0.0
    for s in range(0, n_edges, chunk):
        e = min(n_edges, s + chunk)
        m = e - s
        rb = rows[s:e].to(Y.device).contiguous()
        cb = cols[s:e].to(Y.device).contiguous()
        vb = vals[s:e].to(Y.device).contiguous()
        grid = ((m + BLOCK - 1) // BLOCK,)
        pl_buf = torch.empty(grid[0], device=Y.device, dtype=torch.float64) if compute_loss else torch.empty(1, device=Y.device, dtype=torch.float64)
        _attract_2d_kernel[grid](
            Y, rb, cb, vb, A, k_raw, pl_buf,
            float(nu), m,
            UNDIRECTED=undirected,
            COMPUTE_LOSS=compute_loss,
            BLOCK=BLOCK,
        )
        if compute_loss:
            plogw_tot += float(pl_buf.sum().item()) * (2.0 if undirected else 1.0)
    return A, k_raw, plogw_tot


@torch.no_grad()
def triton_pair_moments_2d(
    Y: torch.Tensor,
    peers_kn: torch.Tensor,
    targ_kn: torch.Tensor,
    eps2: float,
    uint16_targ: bool,
) -> tuple[float, float, float, float]:
    """Fused coalesced (K, N) 2-D regular-pair moments: (sum_d, sum_d2, sum_dt, count)."""
    assert HAS_TRITON
    Y = Y.contiguous()
    K, n = peers_kn.shape
    BLOCK = 256
    grid = ((n + BLOCK - 1) // BLOCK,)
    bd = torch.empty(grid[0], device=Y.device, dtype=torch.float64)
    bd2 = torch.empty(grid[0], device=Y.device, dtype=torch.float64)
    bdt = torch.empty(grid[0], device=Y.device, dtype=torch.float64)
    bc = torch.empty(grid[0], device=Y.device, dtype=torch.float64)
    _pair_moments_kn_2d_kernel[grid](
        Y, peers_kn.contiguous(), targ_kn.contiguous(), bd, bd2, bdt, bc,
        float(eps2), n, K, UINT16_TARG=uint16_targ, BLOCK=BLOCK,
    )
    return float(bd.sum().item()), float(bd2.sum().item()), float(bdt.sum().item()), float(bc.sum().item())


@torch.no_grad()
def triton_pair_grad_2d(
    Y: torch.Tensor,
    peers_kn: torch.Tensor,
    targ_kn: torch.Tensor,
    eps2: float,
    coef: float,
    tm: float,
    inv_t: float,
    dm: float,
    inv_d: float,
    uint16_targ: bool,
    symmetric: bool = False,
) -> torch.Tensor:
    """Fused coalesced (K, N) 2-D regular-pair gradient (zero atomics when symmetric=True)."""
    assert HAS_TRITON
    Y = Y.contiguous()
    K, n = peers_kn.shape
    grad = torch.empty_like(Y) if symmetric else torch.zeros_like(Y)
    BLOCK = 256
    grid = ((n + BLOCK - 1) // BLOCK,)
    _pair_grad_kn_2d_kernel[grid](
        Y, peers_kn.contiguous(), targ_kn.contiguous(), grad,
        float(eps2), float(coef), float(tm), float(inv_t), float(dm), float(inv_d),
        n, K, UINT16_TARG=uint16_targ, SYMMETRIC=symmetric, BLOCK=BLOCK,
    )
    return grad


@torch.no_grad()
def triton_cic_deposit_2d(
    Y: torch.Tensor,
    lo_x: float,
    lo_y: float,
    h: float,
    G: int,
    nu: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-D bilinear deposition onto (G*G,) rho and exact corner self-interaction sum."""
    assert HAS_TRITON
    Y = Y.contiguous()
    n = Y.shape[0]
    rho = torch.zeros(G * G, device=Y.device, dtype=torch.float32)
    if n == 0:
        return rho, torch.zeros((), device=Y.device, dtype=torch.float64)
    h2 = h * h
    if nu == 1.0:
        w_adj = 1.0 / (1.0 + h2)
        w_diag = 1.0 / (1.0 + 2.0 * h2)
    else:
        w_adj = (1.0 + h2 / nu) ** (-(nu + 1.0) / 2.0)
        w_diag = (1.0 + 2.0 * h2 / nu) ** (-(nu + 1.0) / 2.0)
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    sz_buf = torch.empty(grid[0], device=Y.device, dtype=torch.float64)
    _cic_deposit_2d_kernel[grid](
        Y, rho, sz_buf,
        float(lo_x), float(lo_y), float(1.0 / h), int(G),
        float(w_adj), float(w_diag), n, BLOCK=BLOCK,
    )
    return rho, sz_buf.sum()


@torch.no_grad()
def triton_cic_gather_2d(
    Y: torch.Tensor,
    phi_x: torch.Tensor,
    phi_y: torch.Tensor,
    lo_x: float,
    lo_y: float,
    h: float,
    G: int,
) -> torch.Tensor:
    """Fused 2-D bilinear force gather from convolved grid fields (phi_x, phi_y)."""
    assert HAS_TRITON
    Y = Y.contiguous()
    n = Y.shape[0]
    F = torch.empty_like(Y)
    if n == 0:
        return F
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _cic_gather_2d_kernel[grid](
        Y, phi_x.contiguous(), phi_y.contiguous(), F,
        float(lo_x), float(lo_y), float(1.0 / h), int(G), n, BLOCK=BLOCK,
    )
    return F


@torch.no_grad()
def triton_entropic_rows(
    d2: torch.Tensor,
    perplexity: float,
    n_iter: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU row-wise entropic affinity bisection (k <= 256, float64 registers)."""
    assert HAS_TRITON
    import math as _math

    d2_c = d2.contiguous()
    n, k = d2_c.shape
    target = _math.log(min(perplexity, k - 1e-3)) if k > 1 else 0.0
    p = torch.empty((n, k), device=d2_c.device, dtype=torch.float32)
    beta = torch.empty((n,), device=d2_c.device, dtype=torch.float64)
    block_k = triton.next_power_of_2(max(k, 16))
    _entropic_rows_kernel[(n,)](
        d2_c, p, beta, float(target), n, k, N_ITER=n_iter, BLOCK_K=block_k,
    )
    return p, beta


@torch.no_grad()
def triton_transform_step_2d(
    y: torch.Tensor,
    Yref: torch.Tensor,
    cols_cm: torch.Tensor,
    probs_cm: torch.Tensor,
    phi_w: torch.Tensor,
    phi_fx: torch.Tensor,
    phi_fy: torch.Tensor,
    lo_x: float,
    lo_y: float,
    h: float,
    G: int,
    nu: float,
    gamma: float,
    lam: float,
    damping: float,
    cap: float,
    Yout: torch.Tensor | None = None,
    Yl: torch.Tensor | None = None,
    Teff_lm: torch.Tensor | None = None,
    alpha_g: float = 0.0,
    beta_g: float = 0.0,
    inv_s2: float = 0.0,
    eps2_g: float = 1e-12,
) -> tuple[torch.Tensor, float]:
    """Run one fused 2-D damped diagonal Newton step in-place on ``y`` for in-box points.

    Returns ``(out_flag, max_in_box_step_norm)`` where ``out_flag`` is int8 (1 = outside FFT box).
    """
    assert HAS_TRITON
    n_q = int(y.shape[0])
    C_cols = int(cols_cm.shape[0])
    use_glob = (Yl is not None) and (Teff_lm is not None) and (lam > 0.0)
    has_out_ref = (Yout is not None) and (int(Yout.shape[0]) > 0)
    n_out_ref = int(Yout.shape[0]) if has_out_ref and Yout is not None else 0
    L_land = int(Yl.shape[0]) if use_glob and Yl is not None else 0
    dummy = y
    out_flag = torch.empty(n_q, device=y.device, dtype=torch.int8)
    BLOCK_M = 128
    grid_m = (n_q + BLOCK_M - 1) // BLOCK_M
    step_norm = torch.empty(grid_m, device=y.device, dtype=torch.float32)
    hi_x = lo_x + h * (G - 1)
    hi_y = lo_y + h * (G - 1)
    c_const = 2.0 * (nu + 1.0) / nu
    _transform_step_2d_kernel[(grid_m,)](
        y,
        Yref,
        cols_cm,
        probs_cm,
        phi_w,
        phi_fx,
        phi_fy,
        Yout if has_out_ref and Yout is not None else dummy,
        Yl if use_glob and Yl is not None else dummy,
        Teff_lm if use_glob and Teff_lm is not None else dummy,
        out_flag,
        step_norm,
        n_q,
        C_cols,
        n_out_ref,
        L_land,
        float(lo_x),
        float(lo_y),
        float(hi_x),
        float(hi_y),
        float(1.0 / h),
        int(G),
        float(nu),
        float(c_const),
        float(gamma),
        float(lam),
        float(alpha_g),
        float(beta_g),
        float(inv_s2),
        float(damping),
        float(cap),
        float(eps2_g),
        HAS_OUT_REF=has_out_ref,
        USE_GLOB=use_glob,
        BLOCK_M=BLOCK_M,
    )
    return out_flag, float(step_norm.max().item()) if grid_m > 0 else 0.0
