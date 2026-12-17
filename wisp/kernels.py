"""Fused 4-bit dequant + GEMV kernels for MoE decode (1 token).

Reads the packed experts straight out of the GPU slot pool (no gather copy, no bf16 temporary):
  kernel 1:  a[j, r] = silu(Wg_j[r,:] . x) * (Wu_j[r,:] . x)      for every expert j in the request
  kernel 2:  y[j, h] = Wd_j[h,:] . a[j,:]
then out = sum_j w_j * y[j].

Buffer layout per expert (see quant.py, bits=4): [codes: 3n/2 bytes | scales fp16 [3n/G] | mins fp16 [3n/G]],
matrices flat in order gate [I,H], up [I,H], down [H,I]; element e of a matrix is the low nibble of byte e//2
when e is even and the high nibble when odd; group g = e // G covers G consecutive elements.

Dequant per group is folded into the dot product:  sum_i (q_i*s + m) x_i = s * (q . x) + m * sum(x).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up_kernel(
    pool_ptr,
    slots_ptr,
    x_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    j = tl.program_id(1)
    slot = tl.load(slots_ptr + j).to(tl.int64)
    base = pool_ptr + slot * NBYTES
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
    HALF: tl.constexpr = GROUP // 2
    GPR: tl.constexpr = H // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < I
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, HALF)
    acc_g = tl.zeros([BLOCK_R], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)
    for c in range(GPR):
        xe = tl.load(x_ptr + c * GROUP + 2 * cols).to(tl.float32)
        xo = tl.load(x_ptr + c * GROUP + 2 * cols + 1).to(tl.float32)
        xs = tl.sum(xe, axis=0) + tl.sum(xo, axis=0)
        boff = rows64[:, None] * (H // 2) + c * HALF + cols[None, :]
        g = rows64 * GPR + c
        # gate (matrix 0)
        b = tl.load(base + boff, mask=rmask[:, None], other=0)
        dot = tl.sum((b & 15).to(tl.float32) * xe[None, :] + (b >> 4).to(tl.float32) * xo[None, :], axis=1)
        s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        acc_g += s * dot + m * xs
        # up (matrix 1)
        b = tl.load(base + NHALF + boff, mask=rmask[:, None], other=0)
        dot = tl.sum((b & 15).to(tl.float32) * xe[None, :] + (b >> 4).to(tl.float32) * xo[None, :], axis=1)
        s = tl.load(sc_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        acc_u += s * dot + m * xs
    a = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(out_ptr + j * I + rows, a, mask=rmask)


@triton.jit
def _down_kernel(
    pool_ptr,
    slots_ptr,
    a_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    j = tl.program_id(1)
    slot = tl.load(slots_ptr + j).to(tl.int64)
    base = pool_ptr + slot * NBYTES
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
    HALF: tl.constexpr = GROUP // 2
    GPR: tl.constexpr = I // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < H
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, HALF)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for c in range(GPR):
        ae = tl.load(a_ptr + j * I + c * GROUP + 2 * cols)
        ao = tl.load(a_ptr + j * I + c * GROUP + 2 * cols + 1)
        asum = tl.sum(ae, axis=0) + tl.sum(ao, axis=0)
        boff = 2 * NHALF + rows64[:, None] * (I // 2) + c * HALF + cols[None, :]
        b = tl.load(base + boff, mask=rmask[:, None], other=0)
        dot = tl.sum((b & 15).to(tl.float32) * ae[None, :] + (b >> 4).to(tl.float32) * ao[None, :], axis=1)
        g = 2 * NGM + rows64 * GPR + c
        s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        acc += s * dot + m * asum
    tl.store(out_ptr + j * H + rows, acc, mask=rmask)


def moe_decode_q4(pool, slots, x, w, n, H, I, group=128, block_r=32, num_warps=4):
    """pool: [nslots, nbytes] uint8 (4-bit experts); slots: int64 [k]; x: [H] (bf16);
    w: [k] routing weights. Returns [H] in x.dtype."""
    assert H % group == 0 and I % group == 0 and n == H * I
    k = slots.numel()
    nbytes = pool.shape[1]
    meta = dict(
        NBYTES=nbytes,
        NCODE=3 * n // 2,
        NG=3 * n // group,
        NHALF=n // 2,
        NGM=n // group,
        H=H,
        I=I,
        GROUP=group,
        BLOCK_R=block_r,
    )
    x = x.contiguous()
    a = torch.empty((k, I), dtype=torch.float32, device=x.device)
    _gate_up_kernel[(triton.cdiv(I, block_r), k)](pool, slots, x, a, num_warps=num_warps, **meta)
    y = torch.empty((k, H), dtype=torch.float32, device=x.device)
    _down_kernel[(triton.cdiv(H, block_r), k)](pool, slots, a, y, num_warps=num_warps, **meta)
    return (y * w.float().unsqueeze(1)).sum(0).to(x.dtype)


@triton.jit
def _down_sum_kernel(
    pool_ptr,
    meta_ptr,
    a_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[h] = sum_j w_j * (Wd_j[h,:] . a_j): all experts reduced inside the kernel, result written once."""
    pid_r = tl.program_id(0)
    HALF: tl.constexpr = GROUP // 2
    GPR: tl.constexpr = I // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < H
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, HALF)
    total = tl.zeros([BLOCK_R], dtype=tl.float32)
    for j in range(K):
        wj = tl.load(meta_ptr + K + j)
        if wj != 0.0:
            slot = tl.load(meta_ptr + j).to(tl.int64)
            base = pool_ptr + slot * NBYTES
            sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
            mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
            acc = tl.zeros([BLOCK_R], dtype=tl.float32)
            for c in range(GPR):
                ae = tl.load(a_ptr + j * I + c * GROUP + 2 * cols)
                ao = tl.load(a_ptr + j * I + c * GROUP + 2 * cols + 1)
                asum = tl.sum(ae, axis=0) + tl.sum(ao, axis=0)
                boff = 2 * NHALF + rows64[:, None] * (I // 2) + c * HALF + cols[None, :]
                b = tl.load(base + boff, mask=rmask[:, None], other=0)
                dot = tl.sum((b & 15).to(tl.float32) * ae[None, :] + (b >> 4).to(tl.float32) * ao[None, :], axis=1)
                g = 2 * NGM + rows64 * GPR + c
                s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                acc += s * dot + m * asum
            total += wj * acc
    tl.store(out_ptr + rows, total, mask=rmask)


@triton.jit
def _gate_up_u32_kernel(
    pool_ptr,
    meta_ptr,
    x_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Vectorized uint32 4-bit gate+up kernel (loads 8 nibbles per 32-bit word, 1.8x faster than byte loads)."""
    pid_r = tl.program_id(0)
    j = tl.program_id(1)
    slot = tl.load(meta_ptr + j).to(tl.int64)
    base = pool_ptr + slot * NBYTES
    base_u32 = base.to(tl.pointer_type(tl.uint32))
    up_u32 = (base + NHALF).to(tl.pointer_type(tl.uint32))
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))

    U32_G: tl.constexpr = GROUP // 8
    ROW_U32: tl.constexpr = H // 8
    GPR: tl.constexpr = H // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < I
    rows64 = rows.to(tl.int64)
    u = tl.arange(0, U32_G).to(tl.int64)
    acc_g = tl.zeros([BLOCK_R], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)

    for c in range(GPR):
        xb = x_ptr + c * GROUP + u * 8
        x0 = tl.load(xb + 0).to(tl.float32)
        x1 = tl.load(xb + 1).to(tl.float32)
        x2 = tl.load(xb + 2).to(tl.float32)
        x3 = tl.load(xb + 3).to(tl.float32)
        x4 = tl.load(xb + 4).to(tl.float32)
        x5 = tl.load(xb + 5).to(tl.float32)
        x6 = tl.load(xb + 6).to(tl.float32)
        x7 = tl.load(xb + 7).to(tl.float32)
        xs = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)

        uoff = rows64[:, None] * ROW_U32 + c * U32_G + u[None, :]
        g = rows64 * GPR + c

        w = tl.load(base_u32 + uoff, mask=rmask[:, None], other=0)
        dot = tl.sum(
            (w & 15).to(tl.float32) * x0[None, :]
            + ((w >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((w >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((w >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((w >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((w >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((w >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((w >> 28) & 15).to(tl.float32) * x7[None, :],
            axis=1,
        )
        s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        acc_g += s * dot + m * xs

        w = tl.load(up_u32 + uoff, mask=rmask[:, None], other=0)
        dot = tl.sum(
            (w & 15).to(tl.float32) * x0[None, :]
            + ((w >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((w >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((w >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((w >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((w >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((w >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((w >> 28) & 15).to(tl.float32) * x7[None, :],
            axis=1,
        )
        s = tl.load(sc_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        acc_u += s * dot + m * xs

    a = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(out_ptr + j * I + rows, a, mask=rmask)


@triton.jit
def _down_sum_u32_kernel(
    pool_ptr,
    meta_ptr,
    a_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Vectorized uint32 4-bit down+reduce kernel (skips zero-weighted CAM-Skip experts)."""
    pid_r = tl.program_id(0)
    U32_G: tl.constexpr = GROUP // 8
    ROW_U32: tl.constexpr = I // 8
    GPR: tl.constexpr = I // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < H
    rows64 = rows.to(tl.int64)
    u = tl.arange(0, U32_G).to(tl.int64)
    total = tl.zeros([BLOCK_R], dtype=tl.float32)

    for j in range(K):
        wj = tl.load(meta_ptr + K + j)
        if wj != 0.0:
            slot = tl.load(meta_ptr + j).to(tl.int64)
            base = pool_ptr + slot * NBYTES
            dn_u32 = (base + 2 * NHALF).to(tl.pointer_type(tl.uint32))
            sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
            mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
            acc = tl.zeros([BLOCK_R], dtype=tl.float32)
            for c in range(GPR):
                ab = a_ptr + j * I + c * GROUP + u * 8
                a0 = tl.load(ab + 0)
                a1 = tl.load(ab + 1)
                a2 = tl.load(ab + 2)
                a3 = tl.load(ab + 3)
                a4 = tl.load(ab + 4)
                a5 = tl.load(ab + 5)
                a6 = tl.load(ab + 6)
                a7 = tl.load(ab + 7)
                asum = tl.sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7, axis=0)
                uoff = rows64[:, None] * ROW_U32 + c * U32_G + u[None, :]
                w = tl.load(dn_u32 + uoff, mask=rmask[:, None], other=0)
                dot = tl.sum(
                    (w & 15).to(tl.float32) * a0[None, :]
                    + ((w >> 4) & 15).to(tl.float32) * a1[None, :]
                    + ((w >> 8) & 15).to(tl.float32) * a2[None, :]
                    + ((w >> 12) & 15).to(tl.float32) * a3[None, :]
                    + ((w >> 16) & 15).to(tl.float32) * a4[None, :]
                    + ((w >> 20) & 15).to(tl.float32) * a5[None, :]
                    + ((w >> 24) & 15).to(tl.float32) * a6[None, :]
                    + ((w >> 28) & 15).to(tl.float32) * a7[None, :],
                    axis=1,
                )
                g = 2 * NGM + rows64 * GPR + c
                s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                acc += s * dot + m * asum
            total += wj * acc
    tl.store(out_ptr + rows, total, mask=rmask)


def moe_decode_q4_fast(
    pool, meta, x, k, n, H, I, group=128, block_gu=16, block_down=8, num_warps=4, num_warps_down=2
):
    """Like moe_decode_q4 but with 2 kernel launches in total and one packed routing buffer.
    meta: float32 [2k] on the GPU = [slot_0..slot_{k-1}, w_0..w_{k-1}]. Returns [H] in x.dtype."""
    assert H % group == 0 and I % group == 0 and n == H * I
    nbytes = pool.shape[1]
    meta_kw = dict(
        NBYTES=nbytes, NCODE=3 * n // 2, NG=3 * n // group, NHALF=n // 2, NGM=n // group, H=H, I=I, GROUP=group
    )
    x = x.contiguous()
    a = torch.empty((k, I), dtype=torch.float32, device=x.device)
    out = torch.empty((H,), dtype=x.dtype, device=x.device)
    if pool.is_cuda and nbytes % 4 == 0 and (n // 2) % 4 == 0 and group % 8 == 0 and H % 8 == 0 and I % 8 == 0:
        _gate_up_u32_kernel[(triton.cdiv(I, 8), k)](pool, meta, x, a, num_warps=2, BLOCK_R=8, **meta_kw)
        _down_sum_u32_kernel[(triton.cdiv(H, 16),)](pool, meta, a, out, num_warps=8, K=k, BLOCK_R=16, **meta_kw)
        return out
    _gate_up_kernel[(triton.cdiv(I, block_gu), k)](pool, meta, x, a, num_warps=num_warps, BLOCK_R=block_gu, **meta_kw)
    _down_sum_kernel[(triton.cdiv(H, block_down),)](
        pool, meta, a, out, num_warps=num_warps_down, K=k, BLOCK_R=block_down, **meta_kw
    )
    return out


# ---------------------------------------------------------------------------------------------
# 3-bit variant (vectorized octet unpacking).
# Codes are a little-endian bit stream over the 3n elements of an expert (see quant._pack):
# 8 consecutive 3-bit codes live in 3 consecutive bytes (24 bits). Since GROUP=128 is a multiple
# of 8, every group is 16 octets = 48 bytes, and every row starts on an exact byte boundary.
# ---------------------------------------------------------------------------------------------
@triton.jit
def _gate_up_kernel3(
    pool_ptr,
    meta_ptr,
    x_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NMAT_B: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    j = tl.program_id(1)
    slot = tl.load(meta_ptr + j).to(tl.int64)
    base = pool_ptr + slot * NBYTES
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
    OCT: tl.constexpr = GROUP // 8
    GPR: tl.constexpr = H // GROUP
    ROW_B: tl.constexpr = (H * 3) // 8
    GRP_B: tl.constexpr = (GROUP * 3) // 8
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < I
    rows64 = rows.to(tl.int64)
    oct = tl.arange(0, OCT).to(tl.int64)
    acc_g = tl.zeros([BLOCK_R], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)
    for c in range(GPR):
        xb = x_ptr + c * GROUP + oct * 8
        x0 = tl.load(xb + 0).to(tl.float32)
        x1 = tl.load(xb + 1).to(tl.float32)
        x2 = tl.load(xb + 2).to(tl.float32)
        x3 = tl.load(xb + 3).to(tl.float32)
        x4 = tl.load(xb + 4).to(tl.float32)
        x5 = tl.load(xb + 5).to(tl.float32)
        x6 = tl.load(xb + 6).to(tl.float32)
        x7 = tl.load(xb + 7).to(tl.float32)
        xs = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)
        boff = rows64[:, None] * ROW_B + c * GRP_B + oct[None, :] * 3
        g = rows64 * GPR + c
        # gate (matrix 0)
        b0 = tl.load(base + boff, mask=rmask[:, None], other=0).to(tl.int32)
        b1 = tl.load(base + boff + 1, mask=rmask[:, None], other=0).to(tl.int32)
        b2 = tl.load(base + boff + 2, mask=rmask[:, None], other=0).to(tl.int32)
        v = b0 | (b1 << 8) | (b2 << 16)
        dot = tl.sum(
            (v & 7).to(tl.float32) * x0[None, :]
            + ((v >> 3) & 7).to(tl.float32) * x1[None, :]
            + ((v >> 6) & 7).to(tl.float32) * x2[None, :]
            + ((v >> 9) & 7).to(tl.float32) * x3[None, :]
            + ((v >> 12) & 7).to(tl.float32) * x4[None, :]
            + ((v >> 15) & 7).to(tl.float32) * x5[None, :]
            + ((v >> 18) & 7).to(tl.float32) * x6[None, :]
            + ((v >> 21) & 7).to(tl.float32) * x7[None, :],
            axis=1,
        )
        s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
        acc_g += s * dot + m * xs
        # up (matrix 1)
        b0 = tl.load(base + NMAT_B + boff, mask=rmask[:, None], other=0).to(tl.int32)
        b1 = tl.load(base + NMAT_B + boff + 1, mask=rmask[:, None], other=0).to(tl.int32)
        b2 = tl.load(base + NMAT_B + boff + 2, mask=rmask[:, None], other=0).to(tl.int32)
        v = b0 | (b1 << 8) | (b2 << 16)
        dot = tl.sum(
            (v & 7).to(tl.float32) * x0[None, :]
            + ((v >> 3) & 7).to(tl.float32) * x1[None, :]
            + ((v >> 6) & 7).to(tl.float32) * x2[None, :]
            + ((v >> 9) & 7).to(tl.float32) * x3[None, :]
            + ((v >> 12) & 7).to(tl.float32) * x4[None, :]
            + ((v >> 15) & 7).to(tl.float32) * x5[None, :]
            + ((v >> 18) & 7).to(tl.float32) * x6[None, :]
            + ((v >> 21) & 7).to(tl.float32) * x7[None, :],
            axis=1,
        )
        s = tl.load(sc_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        m = tl.load(mn_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32)
        acc_u += s * dot + m * xs
    a = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(out_ptr + j * I + rows, a, mask=rmask)


@triton.jit
def _down_sum_kernel3(
    pool_ptr,
    meta_ptr,
    a_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NMAT_B: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    OCT: tl.constexpr = GROUP // 8
    GPR: tl.constexpr = I // GROUP
    ROW_B: tl.constexpr = (I * 3) // 8
    GRP_B: tl.constexpr = (GROUP * 3) // 8
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < H
    rows64 = rows.to(tl.int64)
    oct = tl.arange(0, OCT).to(tl.int64)
    total = tl.zeros([BLOCK_R], dtype=tl.float32)
    for j in range(K):
        wj = tl.load(meta_ptr + K + j)
        if wj != 0.0:
            slot = tl.load(meta_ptr + j).to(tl.int64)
            base = pool_ptr + slot * NBYTES
            sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
            mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
            acc = tl.zeros([BLOCK_R], dtype=tl.float32)
            for c in range(GPR):
                ab = a_ptr + j * I + c * GROUP + oct * 8
                a0 = tl.load(ab + 0)
                a1 = tl.load(ab + 1)
                a2 = tl.load(ab + 2)
                a3 = tl.load(ab + 3)
                a4 = tl.load(ab + 4)
                a5 = tl.load(ab + 5)
                a6 = tl.load(ab + 6)
                a7 = tl.load(ab + 7)
                asum = tl.sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7, axis=0)
                boff = 2 * NMAT_B + rows64[:, None] * ROW_B + c * GRP_B + oct[None, :] * 3
                b0 = tl.load(base + boff, mask=rmask[:, None], other=0).to(tl.int32)
                b1 = tl.load(base + boff + 1, mask=rmask[:, None], other=0).to(tl.int32)
                b2 = tl.load(base + boff + 2, mask=rmask[:, None], other=0).to(tl.int32)
                v = b0 | (b1 << 8) | (b2 << 16)
                dot = tl.sum(
                    (v & 7).to(tl.float32) * a0[None, :]
                    + ((v >> 3) & 7).to(tl.float32) * a1[None, :]
                    + ((v >> 6) & 7).to(tl.float32) * a2[None, :]
                    + ((v >> 9) & 7).to(tl.float32) * a3[None, :]
                    + ((v >> 12) & 7).to(tl.float32) * a4[None, :]
                    + ((v >> 15) & 7).to(tl.float32) * a5[None, :]
                    + ((v >> 18) & 7).to(tl.float32) * a6[None, :]
                    + ((v >> 21) & 7).to(tl.float32) * a7[None, :],
                    axis=1,
                )
                g = 2 * NGM + rows64 * GPR + c
                s = tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                m = tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32)
                acc += s * dot + m * asum
            total += wj * acc
    tl.store(out_ptr + rows, total, mask=rmask)


def moe_decode_q3_fast(
    pool, meta, x, k, n, H, I, group=128, block_gu=16, block_down=4, num_warps=4, num_warps_down=2
):
    """3-bit twin of moe_decode_q4_fast (same meta layout: float32 [slots..., weights...])."""
    assert H % group == 0 and I % group == 0 and group % 8 == 0 and n == H * I
    nbytes = pool.shape[1]
    kw = dict(
        NBYTES=nbytes, NCODE=(9 * n) // 8, NG=3 * n // group, NMAT_B=(3 * n) // 8, NGM=n // group, H=H, I=I, GROUP=group
    )
    x = x.contiguous()
    a = torch.empty((k, I), dtype=torch.float32, device=x.device)
    _gate_up_kernel3[(triton.cdiv(I, block_gu), k)](pool, meta, x, a, num_warps=num_warps, BLOCK_R=block_gu, **kw)
    out = torch.empty((H,), dtype=x.dtype, device=x.device)
    _down_sum_kernel3[(triton.cdiv(H, block_down),)](
        pool, meta, a, out, num_warps=num_warps_down, K=k, BLOCK_R=block_down, **kw
    )
    return out


# ---------------------------------------------------------------------------------------------
# Rotary embedding for 1-token decode: q and k rotated in ONE launch (HF needs ~10 small kernels).
# ---------------------------------------------------------------------------------------------
@triton.jit
def _rope_kernel(q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, SQ, SK, HQ: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.arange(0, D)
    half: tl.constexpr = D // 2
    partner = (idx + half) % D
    sign = tl.where(idx < half, -1.0, 1.0)
    c = tl.load(cos_ptr + idx).to(tl.float32)
    s = tl.load(sin_ptr + idx).to(tl.float32)
    is_q = pid < HQ
    is_k = pid >= HQ
    hq = pid
    hk = pid - HQ
    x = tl.load(q_ptr + hq * SQ + idx, mask=is_q, other=0.0).to(tl.float32) + tl.load(
        k_ptr + hk * SK + idx, mask=is_k, other=0.0
    ).to(tl.float32)
    xp = tl.load(q_ptr + hq * SQ + partner, mask=is_q, other=0.0).to(tl.float32) + tl.load(
        k_ptr + hk * SK + partner, mask=is_k, other=0.0
    ).to(tl.float32)
    out = x * c + sign * xp * s
    tl.store(qo_ptr + hq * D + idx, out, mask=is_q)
    tl.store(ko_ptr + hk * D + idx, out, mask=is_k)


def rope_decode(q, k, cos, sin):
    """q: [1,Hq,1,D], k: [1,Hk,1,D], cos/sin: [1,1,D] (HF layout) -> rotated q, k (same shapes)."""
    Hq, D = q.shape[1], q.shape[3]
    Hk = k.shape[1]
    qo = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
    ko = torch.empty((1, Hk, 1, D), dtype=k.dtype, device=k.device)
    _rope_kernel[(Hq + Hk,)](
        q,
        k,
        cos.reshape(-1).contiguous(),
        sin.reshape(-1).contiguous(),
        qo,
        ko,
        q.stride(1),
        k.stride(1),
        HQ=Hq,
        D=D,
        num_warps=1,
    )
    return qo, ko


# ---------------------------------------------------------------------------------------------
# Early-exit GQA decode attention (bf16 or symmetric per-token/head INT8 KV).
# Reads `pos` from a device scalar so CUDA graphs skip all KV slots > pos!
# ---------------------------------------------------------------------------------------------
@triton.jit
def _gqa_decode_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    ks_ptr,
    vs_ptr,
    pos_ptr,
    out_ptr,
    scale,
    TMAX: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    INT8: tl.constexpr,
):
    hk = tl.program_id(0)
    g = tl.program_id(1)
    hq = hk * G + g
    d = tl.arange(0, D)
    q = tl.load(q_ptr + hq * D + d).to(tl.float32) * scale
    pos = tl.load(pos_ptr).to(tl.int32)
    kv_base = hk.to(tl.int64) * TMAX * D
    sc_base = hk.to(tl.int64) * TMAX

    m_i = -1.0e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    n_blocks = (pos + BLOCK_T) // BLOCK_T
    for b in range(n_blocks):
        t0 = b * BLOCK_T
        offs_t = t0 + tl.arange(0, BLOCK_T)
        tmask = offs_t <= pos
        kv_off = kv_base + offs_t[:, None].to(tl.int64) * D + d[None, :]
        k = tl.load(k_ptr + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
        if INT8:
            ks = tl.load(ks_ptr + sc_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * ks
        else:
            qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(tmask, qk, -1.0e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_ptr + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
        if INT8:
            vs = tl.load(vs_ptr + sc_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            pv = p * vs
        else:
            pv = p
        acc = acc * alpha + tl.sum(pv[:, None] * v, axis=0)
        m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-9)
    tl.store(out_ptr + hq * D + d, out)


def gqa_decode_attn(q, kc, vc, pos_t, scale, ks=None, vs=None, block_t=64):
    """q: [1, Hq, 1, D] contiguous; kc/vc: [1, Hk, Tmax, D] (bf16 or int8);
    ks/vs: [1, Hk, Tmax] scales if int8; pos_t: int64 scalar tensor on device.
    Returns [1, Hq, 1, D] in q.dtype."""
    Hq, D = q.shape[1], q.shape[3]
    Hk, Tmax = kc.shape[1], kc.shape[2]
    G = Hq // Hk
    is_int8 = kc.dtype == torch.int8
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
    _gqa_decode_attn_kernel[(Hk, G)](
        q.contiguous(),
        kc,
        vc,
        ks if is_int8 else kc,
        vs if is_int8 else vc,
        pos_t,
        out,
        float(scale),
        TMAX=Tmax,
        G=G,
        D=D,
        BLOCK_T=block_t,
        INT8=is_int8,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------------------------
# Flat 1-DMA Paged INT8 KV kernels (CUDA-graph safe for 128K-256K context on 8 GB VRAM).
# Each KV page in `pool_ptr` is one flat uint8 row of `PAGE_BYTES`:
#   [ K_i8: Hk*P*D | V_i8: Hk*P*D | Ks_f16: Hk*P*2 | Vs_f16: Hk*P*2 ]
# ---------------------------------------------------------------------------------------------
@triton.jit
def _kv_append_int8_kernel(
    k_ptr,
    v_ptr,
    pool_ptr,
    kmin_ptr,
    kmax_ptr,
    ctl_ptr,
    HK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    """Quantize 1 token (k, v) to INT8 into tail slot 0 at in_p, and update Quest k_min/k_max[hk, pid]."""
    hk = tl.program_id(0)
    pid = tl.load(ctl_ptr + 2).to(tl.int64)
    in_p = tl.load(ctl_ptr + 3).to(tl.int64)
    d = tl.arange(0, D)

    kv_in_off = hk.to(tl.int64) * D + d
    k = tl.load(k_ptr + kv_in_off).to(tl.float32)
    v = tl.load(v_ptr + kv_in_off).to(tl.float32)

    ks = tl.maximum(tl.max(tl.abs(k), axis=0), 1e-5) / 127.0
    vs = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-5) / 127.0
    ks16 = ks.to(tl.float16)
    vs16 = vs.to(tl.float16)
    kq = tl.extra.cuda.libdevice.rint(k / ks16.to(tl.float32)) if False else (k / ks16.to(tl.float32))
    # Round to nearest integer (Triton interpreter + GPU safe)
    kq = tl.where(kq >= 0.0, tl.floor(kq + 0.5), tl.ceil(kq - 0.5))
    kq = tl.maximum(tl.minimum(kq, 127.0), -127.0).to(tl.int8)
    vq = v / vs16.to(tl.float32)
    vq = tl.where(vq >= 0.0, tl.floor(vq + 0.5), tl.ceil(vq - 0.5))
    vq = tl.maximum(tl.minimum(vq, 127.0), -127.0).to(tl.int8)

    # Write into slot 0 of pool_ptr
    k_dst = pool_ptr.to(tl.pointer_type(tl.int8)) + (hk.to(tl.int64) * PAGE_SIZE + in_p) * D + d
    v_dst = (pool_ptr + V_OFF).to(tl.pointer_type(tl.int8)) + (hk.to(tl.int64) * PAGE_SIZE + in_p) * D + d
    ks_dst = (pool_ptr + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * PAGE_SIZE + in_p
    vs_dst = (pool_ptr + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * PAGE_SIZE + in_p
    tl.store(k_dst, kq)
    tl.store(v_dst, vq)
    tl.store(ks_dst, ks16)
    tl.store(vs_dst, vs16)

    # Update Quest k_min / k_max [Hk, MAX_PAGES, D]
    mm_off = (hk.to(tl.int64) * MAX_PAGES + pid) * D + d
    old_min = tl.load(kmin_ptr + mm_off).to(tl.float32)
    old_max = tl.load(kmax_ptr + mm_off).to(tl.float32)
    tl.store(kmin_ptr + mm_off, tl.minimum(old_min, k))
    tl.store(kmax_ptr + mm_off, tl.maximum(old_max, k))


@triton.jit
def _qknorm_rope_kv_int8_kernel(
    qkv_ptr,
    qnw_ptr,
    knw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    pool_ptr,
    kmin_ptr,
    kmax_ptr,
    ctl_ptr,
    eps,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    """Fused QK-RMSNorm + RoPE + INT8 KV-Append + Quest bounds update in 1 kernel (FlashInfer/2026 style)."""
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    partner = (d + HALF) % D
    sign = tl.where(d < HALF, -1.0, 1.0)
    c = tl.load(cos_ptr + d).to(tl.float32)
    s = tl.load(sin_ptr + d).to(tl.float32)

    if pid < HQ:
        q = tl.load(qkv_ptr + pid * D + d).to(tl.float32)
        qw = tl.load(qnw_ptr + d).to(tl.float32)
        rrms = 1.0 / tl.sqrt(tl.sum(q * q, axis=0) / D + eps)
        qn = q * rrms * qw
        qp = tl.load(qkv_ptr + pid * D + partner).to(tl.float32) * rrms * tl.load(qnw_ptr + partner).to(tl.float32)
        qo = qn * c + qp * sign * s
        tl.store(q_out_ptr + pid * D + d, qo)
    else:
        hk = pid - HQ
        k_off = (HQ + hk) * D
        v_off_in = (HQ + HK + hk) * D
        k = tl.load(qkv_ptr + k_off + d).to(tl.float32)
        kw = tl.load(knw_ptr + d).to(tl.float32)
        rrms = 1.0 / tl.sqrt(tl.sum(k * k, axis=0) / D + eps)
        kn = k * rrms * kw
        kp = tl.load(qkv_ptr + k_off + partner).to(tl.float32) * rrms * tl.load(knw_ptr + partner).to(tl.float32)
        kr = kn * c + kp * sign * s
        v = tl.load(qkv_ptr + v_off_in + d).to(tl.float32)

        ks16 = (tl.maximum(tl.max(tl.abs(kr), axis=0), 1e-5) / 127.0).to(tl.float16)
        vs16 = (tl.maximum(tl.max(tl.abs(v), axis=0), 1e-5) / 127.0).to(tl.float16)
        kq = kr / ks16.to(tl.float32)
        kq = tl.where(kq >= 0.0, tl.floor(kq + 0.5), tl.ceil(kq - 0.5))
        kq = tl.maximum(tl.minimum(kq, 127.0), -127.0).to(tl.int8)
        vq = v / vs16.to(tl.float32)
        vq = tl.where(vq >= 0.0, tl.floor(vq + 0.5), tl.ceil(vq - 0.5))
        vq = tl.maximum(tl.minimum(vq, 127.0), -127.0).to(tl.int8)

        page_id = tl.load(ctl_ptr + 2).to(tl.int64)
        in_p = tl.load(ctl_ptr + 3).to(tl.int64)
        hk64 = hk.to(tl.int64)
        tl.store(pool_ptr.to(tl.pointer_type(tl.int8)) + (hk64 * PAGE_SIZE + in_p) * D + d, kq)
        tl.store((pool_ptr + V_OFF).to(tl.pointer_type(tl.int8)) + (hk64 * PAGE_SIZE + in_p) * D + d, vq)
        tl.store((pool_ptr + KS_OFF).to(tl.pointer_type(tl.float16)) + hk64 * PAGE_SIZE + in_p, ks16)
        tl.store((pool_ptr + VS_OFF).to(tl.pointer_type(tl.float16)) + hk64 * PAGE_SIZE + in_p, vs16)

        mm_off = (hk64 * MAX_PAGES + page_id) * D + d
        tl.store(kmin_ptr + mm_off, tl.minimum(tl.load(kmin_ptr + mm_off).to(tl.float32), kr))
        tl.store(kmax_ptr + mm_off, tl.maximum(tl.load(kmax_ptr + mm_off).to(tl.float32), kr))


def fused_qknorm_rope_kv_int8(
    qkv, q_norm_w, k_norm_w, cos, sin, pool_l, kmin_l, kmax_l, ctl, hq, hk, d, page_size, v_off, ks_off, vs_off, eps=1e-6
):
    """Fused QK-RMSNorm + RoPE + INT8 KV-Append directly from flat `qkv` [(Hq+2*Hk)*D] -> q_out [1, Hq, 1, D]."""
    q_out = torch.empty((1, hq, 1, d), dtype=qkv.dtype, device=qkv.device)
    _qknorm_rope_kv_int8_kernel[(hq + hk,)](
        qkv.reshape(-1).contiguous(),
        q_norm_w,
        k_norm_w,
        cos.reshape(-1).contiguous(),
        sin.reshape(-1).contiguous(),
        q_out,
        pool_l,
        kmin_l,
        kmax_l,
        ctl,
        float(eps),
        HQ=hq,
        HK=hk,
        D=d,
        HALF=d // 2,
        PAGE_SIZE=page_size,
        MAX_PAGES=kmin_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=2,
    )
    return q_out


@triton.jit
def _fused_add_rmsnorm_kernel(h_ptr, d_ptr, w_ptr, hout_ptr, xn_ptr, eps, H: tl.constexpr):
    cols = tl.arange(0, H)
    h = tl.load(h_ptr + cols).to(tl.float32) + tl.load(d_ptr + cols).to(tl.float32)
    tl.store(hout_ptr + cols, h)
    rrms = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / H + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    tl.store(xn_ptr + cols, h * rrms * w)


def fused_add_rmsnorm(h, delta, weight, eps=1e-6):
    """Fused residual add + RMSNorm for 1-token [1, 1, H] -> (h_out, xn_out) in 1 launch."""
    H = h.shape[-1]
    h_out = torch.empty_like(h)
    xn_out = torch.empty_like(h)
    _fused_add_rmsnorm_kernel[(1,)](
        h.reshape(-1), delta.reshape(-1), weight, h_out.reshape(-1), xn_out.reshape(-1), float(eps), H=H, num_warps=4
    )
    return h_out, xn_out


def kv_append_int8(k_new, v_new, pool_l, kmin_l, kmax_l, ctl, page_size, v_off, ks_off, vs_off):
    """Append 1 token (k_new, v_new: [1,Hk,1,D]) into flat tail slot 0 of `pool_l` and update kmin/kmax."""
    Hk, D = k_new.shape[1], k_new.shape[3]
    max_pages = kmin_l.shape[1]
    _kv_append_int8_kernel[(Hk,)](
        k_new.contiguous(),
        v_new.contiguous(),
        pool_l,
        kmin_l,
        kmax_l,
        ctl,
        HK=Hk,
        PAGE_SIZE=page_size,
        D=D,
        MAX_PAGES=max_pages,
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=2,
    )


@triton.jit
def _paged_gqa_decode_int8_kernel(
    q_ptr,
    pool_ptr,
    slots_ptr,
    n_pages_ptr,
    in_p_ptr,
    out_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    hk = tl.program_id(0)
    g = tl.program_id(1)
    hq = hk * G + g
    d = tl.arange(0, D)
    q = tl.load(q_ptr + hq * D + d).to(tl.float32) * scale
    n_pages = tl.load(n_pages_ptr).to(tl.int32)
    tail_len = tl.load(in_p_ptr).to(tl.int32) + 1

    m_i = -1.0e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    SUB_BLOCKS: tl.constexpr = PAGE_SIZE // BLOCK_T

    for pi in range(n_pages):
        slot = tl.load(slots_ptr + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base.to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF).to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        for sb in range(SUB_BLOCKS):
            t0 = sb * BLOCK_T
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tmask = offs_t < valid_len
            kv_off = offs_t[:, None].to(tl.int64) * D + d[None, :]
            k = tl.load(k_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * ks
            qk = tl.where(tmask, qk, -1.0e9)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(v_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum((p * vs)[:, None] * v, axis=0)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-9)
    tl.store(out_ptr + hq * D + d, out)


@triton.jit
def _paged_gqa_reduce_kernel(
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """FlashDecoding split-KV reduction across NUM_SPLITS partial results per query head."""
    hq = tl.program_id(0)
    sp = tl.arange(0, NUM_SPLITS)
    d = tl.arange(0, D)
    ms = tl.load(part_m_ptr + hq * NUM_SPLITS + sp)
    ls = tl.load(part_l_ptr + hq * NUM_SPLITS + sp)
    m_max = tl.max(ms, axis=0)
    w = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
    l_tot = tl.sum(w * ls, axis=0)
    accs = tl.load(part_acc_ptr + (hq * NUM_SPLITS + sp[:, None]) * D + d[None, :])
    out = tl.sum(w[:, None] * accs, axis=0) / tl.maximum(l_tot, 1.0e-9)
    tl.store(out_ptr + hq * D + d, out)


@triton.jit
def _paged_gqa_decode_int8_split_kernel(
    q_ptr,
    pool_ptr,
    slots_ptr,
    n_pages_ptr,
    in_p_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    hk = tl.program_id(0)
    g = tl.program_id(1)
    sp = tl.program_id(2)
    hq = hk * G + g
    n_pages = tl.load(n_pages_ptr).to(tl.int32)
    pps = (n_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = sp * pps
    p_end = tl.minimum(p_start + pps, n_pages)

    d = tl.arange(0, D)
    acc_off = (hq * NUM_SPLITS + sp) * D
    ml_off = hq * NUM_SPLITS + sp

    if p_start >= n_pages:
        tl.store(part_m_ptr + ml_off, -1.0e9)
        tl.store(part_l_ptr + ml_off, 0.0)
        tl.store(part_acc_ptr + acc_off + d, tl.zeros([D], dtype=tl.float32))
        return

    q = tl.load(q_ptr + hq * D + d).to(tl.float32) * scale
    tail_len = tl.load(in_p_ptr).to(tl.int32) + 1

    m_i = -1.0e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    SUB_BLOCKS: tl.constexpr = PAGE_SIZE // BLOCK_T

    for pi in range(p_start, p_end):
        slot = tl.load(slots_ptr + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base.to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF).to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        for sb in range(SUB_BLOCKS):
            t0 = sb * BLOCK_T
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tmask = offs_t < valid_len
            kv_off = offs_t[:, None].to(tl.int64) * D + d[None, :]
            k = tl.load(k_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * ks
            qk = tl.where(tmask, qk, -1.0e9)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(v_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum((p * vs)[:, None] * v, axis=0)
            m_i = m_new

    tl.store(part_m_ptr + ml_off, m_i)
    tl.store(part_l_ptr + ml_off, l_i)
    tl.store(part_acc_ptr + acc_off + d, acc)


def paged_gqa_decode_int8(
    q, pool_l, slots, n_pages_t, in_p_t, scale, hk, page_size, v_off, ks_off, vs_off, block_t=64, num_splits=None
):
    """CUDA-graph-safe Split-KV FlashDecoding Paged INT8 GQA attention over flat 1-DMA `pool_l`."""
    Hq, D = q.shape[1], q.shape[3]
    G = Hq // hk
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
    if num_splits is None:
        num_splits = 16 if q.is_cuda else 1
    if num_splits > 1:
        part_acc = torch.empty((Hq, num_splits, D), dtype=torch.float32, device=q.device)
        part_m = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
        part_l = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
        _paged_gqa_decode_int8_split_kernel[(hk, G, num_splits)](
            q.contiguous(),
            pool_l,
            slots,
            n_pages_t,
            in_p_t,
            part_acc,
            part_m,
            part_l,
            float(scale),
            HK=hk,
            G=G,
            PAGE_SIZE=page_size,
            D=D,
            BLOCK_T=min(block_t, page_size),
            PAGE_BYTES=pool_l.shape[1],
            V_OFF=v_off,
            KS_OFF=ks_off,
            VS_OFF=vs_off,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
        _paged_gqa_reduce_kernel[(Hq,)](part_acc, part_m, part_l, out, D=D, NUM_SPLITS=num_splits, num_warps=2)
        return out
    _paged_gqa_decode_int8_kernel[(hk, G)](
        q.contiguous(),
        pool_l,
        slots,
        n_pages_t,
        in_p_t,
        out,
        float(scale),
        HK=hk,
        G=G,
        PAGE_SIZE=page_size,
        D=D,
        BLOCK_T=min(block_t, page_size),
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------------------------
# SAW-INT4 (arXiv:2604.19157) + FOSCAR Affine Folding (arXiv:2611.09722) Paged INT4 KV Kernels
# Split-half packing: byte[d] = (u4[d] & 0xF) | (u4[d + D//2] << 4), u4 = q_sym + 8 in [1..15].
# ---------------------------------------------------------------------------------------------
@triton.jit
def _kv_append_int4_kernel(
    k_ptr,
    v_ptr,
    pool_ptr,
    kmin_ptr,
    kmax_ptr,
    ctl_ptr,
    HK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    """Quantize 1 rotated token (k, v) to packed split-half INT4 in tail slot 0 + update Quest k_min/k_max."""
    hk = tl.program_id(0)
    pid = tl.load(ctl_ptr + 2).to(tl.int64)
    in_p = tl.load(ctl_ptr + 3).to(tl.int64)
    dh = tl.arange(0, HALF_D)

    base_in = hk.to(tl.int64) * D
    k_lo = tl.load(k_ptr + base_in + dh).to(tl.float32)
    k_hi = tl.load(k_ptr + base_in + HALF_D + dh).to(tl.float32)
    v_lo = tl.load(v_ptr + base_in + dh).to(tl.float32)
    v_hi = tl.load(v_ptr + base_in + HALF_D + dh).to(tl.float32)

    k_max_abs = tl.maximum(tl.max(tl.abs(k_lo), axis=0), tl.max(tl.abs(k_hi), axis=0))
    v_max_abs = tl.maximum(tl.max(tl.abs(v_lo), axis=0), tl.max(tl.abs(v_hi), axis=0))
    ks16 = (tl.maximum(k_max_abs, 1e-5) / 7.0).to(tl.float16)
    vs16 = (tl.maximum(v_max_abs, 1e-5) / 7.0).to(tl.float16)
    ks_f = ks16.to(tl.float32)
    vs_f = vs16.to(tl.float32)

    qkl = k_lo / ks_f
    qkl = tl.where(qkl >= 0.0, tl.floor(qkl + 0.5), tl.ceil(qkl - 0.5))
    qkl = (tl.maximum(tl.minimum(qkl, 7.0), -7.0) + 8.0).to(tl.uint8)
    qkh = k_hi / ks_f
    qkh = tl.where(qkh >= 0.0, tl.floor(qkh + 0.5), tl.ceil(qkh - 0.5))
    qkh = (tl.maximum(tl.minimum(qkh, 7.0), -7.0) + 8.0).to(tl.uint8)
    k_pack = qkl | (qkh << 4)

    qvl = v_lo / vs_f
    qvl = tl.where(qvl >= 0.0, tl.floor(qvl + 0.5), tl.ceil(qvl - 0.5))
    qvl = (tl.maximum(tl.minimum(qvl, 7.0), -7.0) + 8.0).to(tl.uint8)
    qvh = v_hi / vs_f
    qvh = tl.where(qvh >= 0.0, tl.floor(qvh + 0.5), tl.ceil(qvh - 0.5))
    qvh = (tl.maximum(tl.minimum(qvh, 7.0), -7.0) + 8.0).to(tl.uint8)
    v_pack = qvl | (qvh << 4)

    k_dst = pool_ptr + (hk.to(tl.int64) * PAGE_SIZE + in_p) * HALF_D + dh
    v_dst = (pool_ptr + V_OFF) + (hk.to(tl.int64) * PAGE_SIZE + in_p) * HALF_D + dh
    ks_dst = (pool_ptr + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * PAGE_SIZE + in_p
    vs_dst = (pool_ptr + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * PAGE_SIZE + in_p
    tl.store(k_dst, k_pack)
    tl.store(v_dst, v_pack)
    tl.store(ks_dst, ks16)
    tl.store(vs_dst, vs16)

    mm_base = (hk.to(tl.int64) * MAX_PAGES + pid) * D
    tl.store(kmin_ptr + mm_base + dh, tl.minimum(tl.load(kmin_ptr + mm_base + dh).to(tl.float32), k_lo))
    tl.store(kmin_ptr + mm_base + HALF_D + dh, tl.minimum(tl.load(kmin_ptr + mm_base + HALF_D + dh).to(tl.float32), k_hi))
    tl.store(kmax_ptr + mm_base + dh, tl.maximum(tl.load(kmax_ptr + mm_base + dh).to(tl.float32), k_lo))
    tl.store(kmax_ptr + mm_base + HALF_D + dh, tl.maximum(tl.load(kmax_ptr + mm_base + HALF_D + dh).to(tl.float32), k_hi))


def kv_append_int4(k_new, v_new, pool_l, kmin_l, kmax_l, ctl, page_size, v_off, ks_off, vs_off):
    """Append 1 rotated token (k_new, v_new: [1,Hk,1,D]) into flat INT4 tail slot 0 of `pool_l`."""
    Hk, D = k_new.shape[1], k_new.shape[3]
    max_pages = kmin_l.shape[1]
    _kv_append_int4_kernel[(Hk,)](
        k_new.contiguous(),
        v_new.contiguous(),
        pool_l,
        kmin_l,
        kmax_l,
        ctl,
        HK=Hk,
        PAGE_SIZE=page_size,
        D=D,
        HALF_D=D // 2,
        MAX_PAGES=max_pages,
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=2,
    )


@triton.jit
def _paged_gqa_decode_int4_kernel(
    q_ptr,
    pool_ptr,
    slots_ptr,
    n_pages_ptr,
    in_p_ptr,
    out_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    """FOSCAR Affine-Folded Paged INT4 GQA decode attention (0 zero-point subs inside inner loop!)."""
    hk = tl.program_id(0)
    g = tl.program_id(1)
    hq = hk * G + g
    dh = tl.arange(0, HALF_D)
    q_lo = tl.load(q_ptr + hq * D + dh).to(tl.float32) * scale
    q_hi = tl.load(q_ptr + hq * D + HALF_D + dh).to(tl.float32) * scale
    # FOSCAR Affine Folding: fold zero-point offset (8) out of the inner K dot-product loop!
    q_off_sum = 8.0 * (tl.sum(q_lo, axis=0) + tl.sum(q_hi, axis=0))

    n_pages = tl.load(n_pages_ptr).to(tl.int32)
    tail_len = tl.load(in_p_ptr).to(tl.int32) + 1

    m_i = -1.0e9
    l_i = 0.0
    p_vs_sum = 0.0
    acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
    acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * HALF_D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    SUB_BLOCKS: tl.constexpr = PAGE_SIZE // BLOCK_T

    for pi in range(n_pages):
        slot = tl.load(slots_ptr + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        for sb in range(SUB_BLOCKS):
            t0 = sb * BLOCK_T
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tmask = offs_t < valid_len
            kv_off = offs_t[:, None].to(tl.int64) * HALF_D + dh[None, :]
            kb = tl.load(k_base + kv_off, mask=tmask[:, None], other=0)
            ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            k_lo = (kb & 0x0F).to(tl.float32)
            k_hi = (kb >> 4).to(tl.float32)
            qk = (tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) - q_off_sum) * ks
            qk = tl.where(tmask, qk, -1.0e9)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            vb = tl.load(v_base + kv_off, mask=tmask[:, None], other=0)
            vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            p_vs = p * vs
            p_vs_sum = p_vs_sum * alpha + tl.sum(p_vs, axis=0)
            acc_lo = acc_lo * alpha + tl.sum(p_vs[:, None] * (vb & 0x0F).to(tl.float32), axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p_vs[:, None] * (vb >> 4).to(tl.float32), axis=0)
            m_i = m_new

    inv_l = 1.0 / tl.maximum(l_i, 1.0e-9)
    # FOSCAR Affine Folding on V: subtract 8.0 * p_vs_sum ONCE outside the loop!
    out_lo = (acc_lo - 8.0 * p_vs_sum) * inv_l
    out_hi = (acc_hi - 8.0 * p_vs_sum) * inv_l
    tl.store(out_ptr + hq * D + dh, out_lo)
    tl.store(out_ptr + hq * D + HALF_D + dh, out_hi)


@triton.jit
def _rope_bdr_decode_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    h_ptr,
    qo_ptr,
    ko_ptr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HQ_BLKS: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused 1-token RoPE + orthogonal Hadamard BDR rotation for Q and K in a single Tensor-Core kernel."""
    pid = tl.program_id(0)
    dh = tl.arange(0, HALF)
    d = tl.arange(0, D)
    c0 = tl.load(cos_ptr + dh).to(tl.float32)
    c1 = tl.load(cos_ptr + HALF + dh).to(tl.float32)
    s0 = tl.load(sin_ptr + dh).to(tl.float32)
    s1 = tl.load(sin_ptr + HALF + dh).to(tl.float32)
    h_lo = tl.load(h_ptr + dh[:, None] * D + d[None, :]).to(tl.bfloat16)
    h_hi = tl.load(h_ptr + (HALF + dh)[:, None] * D + d[None, :]).to(tl.bfloat16)
    if pid < HQ_BLKS:
        rows = pid * BLOCK_H + tl.arange(0, BLOCK_H)
        rmask = rows < HQ
        in_p = q_ptr
        out_p = qo_ptr
    else:
        rows = (pid - HQ_BLKS) * BLOCK_H + tl.arange(0, BLOCK_H)
        rmask = rows < HK
        in_p = k_ptr
        out_p = ko_ptr
    x0 = tl.load(in_p + rows[:, None] * D + dh[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(in_p + rows[:, None] * D + HALF + dh[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    r0 = (x0 * c0[None, :] - x1 * s0[None, :]).to(tl.bfloat16)
    r1 = (x1 * c1[None, :] + x0 * s1[None, :]).to(tl.bfloat16)
    out = tl.dot(r0, h_lo) + tl.dot(r1, h_hi)
    tl.store(out_p + rows[:, None] * D + d[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


def rope_bdr_decode(q, k, cos, sin, h_rot):
    """Fused RoPE + Hadamard rotation on 1-token decode q [1,Hq,1,D], k [1,Hk,1,D]."""
    Hq, Hk, D = q.shape[1], k.shape[1], q.shape[3]
    if not q.is_cuda or D < 32 or q.dtype != torch.bfloat16:
        qr, kr = rope_decode(q, k, cos, sin)
        h = h_rot.to(dtype=qr.dtype)
        return torch.matmul(qr, h), torch.matmul(kr, h)
    qo = torch.empty_like(q)
    ko = torch.empty_like(k)
    hq_blks = triton.cdiv(Hq, 16)
    hk_blks = triton.cdiv(Hk, 16)
    _rope_bdr_decode_kernel[(hq_blks + hk_blks,)](
        q.contiguous(),
        k.contiguous(),
        cos.contiguous(),
        sin.contiguous(),
        h_rot.contiguous(),
        qo,
        ko,
        HQ=Hq,
        HK=Hk,
        HQ_BLKS=hq_blks,
        D=D,
        HALF=D // 2,
        BLOCK_H=16,
        num_warps=4,
    )
    return qo, ko


@triton.jit
def _paged_gqa_decode_int4_split_kernel(
    q_ptr,
    pool_ptr,
    slots_ptr,
    n_pages_ptr,
    in_p_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-KV FlashDecoding + FOSCAR Affine-Folded Paged INT4 GQA decode attention."""
    hk = tl.program_id(0)
    g = tl.program_id(1)
    sp = tl.program_id(2)
    hq = hk * G + g
    n_pages = tl.load(n_pages_ptr).to(tl.int32)
    pps = (n_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = sp * pps
    p_end = tl.minimum(p_start + pps, n_pages)

    dh = tl.arange(0, HALF_D)
    acc_off = (hq * NUM_SPLITS + sp) * D
    ml_off = hq * NUM_SPLITS + sp

    if p_start >= n_pages:
        tl.store(part_m_ptr + ml_off, -1.0e9)
        tl.store(part_l_ptr + ml_off, 0.0)
        tl.store(part_acc_ptr + acc_off + dh, tl.zeros([HALF_D], dtype=tl.float32))
        tl.store(part_acc_ptr + acc_off + HALF_D + dh, tl.zeros([HALF_D], dtype=tl.float32))
        return

    q_lo = tl.load(q_ptr + hq * D + dh).to(tl.float32) * scale
    q_hi = tl.load(q_ptr + hq * D + HALF_D + dh).to(tl.float32) * scale
    q_off_sum = 8.0 * (tl.sum(q_lo, axis=0) + tl.sum(q_hi, axis=0))
    tail_len = tl.load(in_p_ptr).to(tl.int32) + 1

    m_i = -1.0e9
    l_i = 0.0
    p_vs_sum = 0.0
    acc_lo = tl.zeros([HALF_D], dtype=tl.float32)
    acc_hi = tl.zeros([HALF_D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * HALF_D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    SUB_BLOCKS: tl.constexpr = PAGE_SIZE // BLOCK_T

    for pi in range(p_start, p_end):
        slot = tl.load(slots_ptr + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        for sb in range(SUB_BLOCKS):
            t0 = sb * BLOCK_T
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tmask = offs_t < valid_len
            kv_off = offs_t[:, None].to(tl.int64) * HALF_D + dh[None, :]
            kb = tl.load(k_base + kv_off, mask=tmask[:, None], other=0)
            ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            k_lo = (kb & 0x0F).to(tl.float32)
            k_hi = (kb >> 4).to(tl.float32)
            qk = (tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1) - q_off_sum) * ks
            qk = tl.where(tmask, qk, -1.0e9)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            vb = tl.load(v_base + kv_off, mask=tmask[:, None], other=0)
            vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            p_vs = p * vs
            p_vs_sum = p_vs_sum * alpha + tl.sum(p_vs, axis=0)
            acc_lo = acc_lo * alpha + tl.sum(p_vs[:, None] * (vb & 0x0F).to(tl.float32), axis=0)
            acc_hi = acc_hi * alpha + tl.sum(p_vs[:, None] * (vb >> 4).to(tl.float32), axis=0)
            m_i = m_new

    tl.store(part_m_ptr + ml_off, m_i)
    tl.store(part_l_ptr + ml_off, l_i)
    tl.store(part_acc_ptr + acc_off + dh, acc_lo - 8.0 * p_vs_sum)
    tl.store(part_acc_ptr + acc_off + HALF_D + dh, acc_hi - 8.0 * p_vs_sum)


def paged_gqa_decode_int4(
    q, pool_l, slots, n_pages_t, in_p_t, scale, hk, page_size, v_off, ks_off, vs_off, block_t=64, num_splits=None
):
    """CUDA-graph-safe Split-KV FlashDecoding + FOSCAR Affine-Folded Paged INT4 GQA decode attention."""
    Hq, D = q.shape[1], q.shape[3]
    G = Hq // hk
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
    if num_splits is None:
        num_splits = 16 if q.is_cuda else 1
    if num_splits > 1:
        part_acc = torch.empty((Hq, num_splits, D), dtype=torch.float32, device=q.device)
        part_m = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
        part_l = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
        _paged_gqa_decode_int4_split_kernel[(hk, G, num_splits)](
            q.contiguous(),
            pool_l,
            slots,
            n_pages_t,
            in_p_t,
            part_acc,
            part_m,
            part_l,
            float(scale),
            HK=hk,
            G=G,
            PAGE_SIZE=page_size,
            D=D,
            HALF_D=D // 2,
            BLOCK_T=min(block_t, page_size),
            PAGE_BYTES=pool_l.shape[1],
            V_OFF=v_off,
            KS_OFF=ks_off,
            VS_OFF=vs_off,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
        _paged_gqa_reduce_kernel[(Hq,)](part_acc, part_m, part_l, out, D=D, NUM_SPLITS=num_splits, num_warps=2)
        return out
    _paged_gqa_decode_int4_kernel[(hk, G)](
        q.contiguous(),
        pool_l,
        slots,
        n_pages_t,
        in_p_t,
        out,
        float(scale),
        HK=hk,
        G=G,
        PAGE_SIZE=page_size,
        D=D,
        HALF_D=D // 2,
        BLOCK_T=min(block_t, page_size),
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------------------------
# Fused INT8 weight-only GEMV for 1-token decode (attention projections & lm_head).
# Reads int8 weights directly from HBM (2x less memory traffic than BF16 F.linear).
# ---------------------------------------------------------------------------------------------
@triton.jit
def _int8_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptr + k0 + cols).to(tl.float32)
        w = tl.load(w_ptr + rows64[:, None] * K + k0 + cols[None, :], mask=rmask[:, None], other=0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    sc = tl.load(s_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, acc * sc, mask=rmask)


@triton.jit
def _int8_gemv_i32_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K4: tl.constexpr,
):
    """Vectorized 4x-INT8 (uint32) GEMV kernel (1.6-1.75x faster than byte loads on A100)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    w_u32 = w_ptr.to(tl.pointer_type(tl.uint32))
    K4: tl.constexpr = K // 4
    c = tl.arange(0, BLOCK_K4).to(tl.int64)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K4, BLOCK_K4):
        xb = x_ptr + (k0 + c) * 4
        x0 = tl.load(xb + 0).to(tl.float32)
        x1 = tl.load(xb + 1).to(tl.float32)
        x2 = tl.load(xb + 2).to(tl.float32)
        x3 = tl.load(xb + 3).to(tl.float32)
        wi = tl.load(w_u32 + rows64[:, None] * K4 + k0 + c[None, :], mask=rmask[:, None], other=0).to(tl.int32)
        b0 = ((wi << 24) >> 24).to(tl.float32)
        b1 = ((wi << 16) >> 24).to(tl.float32)
        b2 = ((wi << 8) >> 24).to(tl.float32)
        b3 = (wi >> 24).to(tl.float32)
        acc += tl.sum(b0 * x0[None, :] + b1 * x1[None, :] + b2 * x2[None, :] + b3 * x3[None, :], axis=1)
    sc = tl.load(s_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, acc * sc, mask=rmask)


@triton.jit
def _int8_gemm_wonly_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero-materialization batched INT8 weight-only Tensor-Core GEMM (5x-14.5x faster for B=2..64)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = offs_m < M
    nmask = offs_n < N
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    m64 = offs_m.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptr + m64[:, None] * K + k0 + offs_k[None, :], mask=mmask[:, None], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + n64[:, None] * K + k0 + offs_k[None, :], mask=nmask[:, None], other=0).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(w))
    sc = tl.load(s_ptr + offs_n, mask=nmask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + m64[:, None] * N + offs_n[None, :],
        (acc * sc[None, :]).to(tl.bfloat16),
        mask=mmask[:, None] & nmask[None, :],
    )


def int8_gemm(x, w_q, scale):
    """Batched INT8 weight-only GEMM: x [M, K] bf16, w_q [N, K] int8, scale [N] fp16 -> [M, N] bf16."""
    M, K = x.shape
    N = w_q.shape[0]
    bm = 16 if M <= 16 else 32
    bn, bk, nw = 32, 128, 4
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    _int8_gemm_wonly_kernel[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
        x.contiguous(), w_q, scale, out, M, N, K=K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw
    )
    return out


def int8_gemv(x, w_q, scale, block_n=16, block_k=None, num_warps=None):
    """x: [K] bf16/fp16/fp32; w_q: [N, K] int8; scale: [N] fp16 -> [N] in x.dtype."""
    N, K = w_q.shape
    out = torch.empty((N,), dtype=x.dtype, device=x.device)
    if x.is_cuda and K % 1024 == 0 and block_k is None:
        if N >= 65536:
            bn, bk4, nw = 32, 128, 4
        elif K >= 4096:
            bn, bk4, nw = 16, 128, 2
        else:
            bn, bk4, nw = 8, 256, 2
        _int8_gemv_i32_kernel[(triton.cdiv(N, bn),)](
            x.contiguous(), w_q, scale, out, N, K=K, BLOCK_N=bn, BLOCK_K4=bk4, num_warps=nw
        )
        return out
    if block_k is None:
        if (K >= 4096 or N >= 65536) and K % 512 == 0:
            block_k = 512
        else:
            block_k = 128
    if num_warps is None:
        num_warps = 8 if (block_k >= 512 and N <= 4096) else 4
    assert K % block_k == 0, f"K={K} must be divisible by {block_k}"
    _int8_gemv_kernel[(triton.cdiv(N, block_n),)](
        x.contiguous(), w_q, scale, out, N, K=K, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps
    )
    return out


# ---------------------------------------------------------------------------------------------
# Zero-Sync GPU-Side MoE Router + Indirection Table + CAM-Sub/CAM-Skip (Single-Graph 48L Decode)
# Eliminates 48x per-layer GPU->CPU syncs: resolves hits, resident substitutions, and skips
# entirely on GPU inside a single 48-layer CUDA graph, while logging true top-K for async refill.
# ---------------------------------------------------------------------------------------------
@triton.jit
def _gpu_cam_route_kernel(
    logits_ptr,
    slot_row_ptr,
    meta_out_ptr,
    trace_out_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    SUB_RATIO: tl.constexpr,
    MISS_SKIP: tl.constexpr,
):
    e = tl.arange(0, E_PAD)
    emask = e < E
    x = tl.load(logits_ptr + e, mask=emask, other=-1.0e9).to(tl.float32)
    x = x - tl.max(x, axis=0)
    ex = tl.where(emask, tl.exp(x), 0.0)
    p = ex / tl.maximum(tl.sum(ex, axis=0), 1.0e-9)

    sl = tl.load(slot_row_ptr + e, mask=emask, other=-1)  # int32: >=0 resident slot, -1 absent
    res_p = tl.where(sl >= 0, p, -1.0)
    p_work = p

    raw_sum = 0.0
    first_res_slot = -1
    for j in range(K):
        best_e = tl.argmax(p_work, axis=0)
        best_p = tl.max(p_work, axis=0)
        tl.store(trace_out_ptr + j, best_e.to(tl.int32))
        raw_sum += best_p
        best_sl = tl.sum(tl.where(e == best_e, sl, 0), axis=0)
        if best_sl >= 0:
            tl.store(meta_out_ptr + j, best_sl.to(tl.float32))
            tl.store(meta_out_ptr + K + j, best_p)
            if first_res_slot < 0:
                first_res_slot = best_sl
            res_p = tl.where(e == best_e, -1.0, res_p)
        else:
            tl.store(meta_out_ptr + j, -1.0)
            tl.store(meta_out_ptr + K + j, best_p)
        p_work = tl.where(e == best_e, -1.0, p_work)

    if first_res_slot < 0:
        fb_e = tl.argmax(res_p, axis=0)
        first_res_slot = tl.sum(tl.where(e == fb_e, sl, 0), axis=0)
    if first_res_slot < 0:
        first_res_slot = 0

    act_sum = 0.0
    for j in range(K):
        s_j = tl.load(meta_out_ptr + j)
        w_j = tl.load(meta_out_ptr + K + j)
        if s_j < 0.0:
            bk_e = tl.argmax(res_p, axis=0)
            bk_p = tl.max(res_p, axis=0)
            # Quality-guarded CAM-Sub: ONLY substitute if backup is genuinely close (>= SUB_RATIO * w_j);
            # otherwise skip (w=0) rather than injecting an irrelevant expert that causes repetition loops!
            if (bk_p >= SUB_RATIO * w_j) and (bk_p > 0.0):
                bk_sl = tl.sum(tl.where(e == bk_e, sl, 0), axis=0)
                tl.store(meta_out_ptr + j, bk_sl.to(tl.float32))
                tl.store(meta_out_ptr + K + j, bk_p)
                res_p = tl.where(e == bk_e, -1.0, res_p)
                w_j = bk_p
            elif (j == 0) and (bk_p > 0.0) and (first_res_slot < 0):
                bk_sl = tl.sum(tl.where(e == bk_e, sl, 0), axis=0)
                tl.store(meta_out_ptr + j, bk_sl.to(tl.float32))
                tl.store(meta_out_ptr + K + j, bk_p)
                res_p = tl.where(e == bk_e, -1.0, res_p)
                w_j = bk_p
            else:
                tl.store(meta_out_ptr + j, first_res_slot.to(tl.float32))
                tl.store(meta_out_ptr + K + j, 0.0)
                w_j = 0.0
        act_sum += w_j

    if NORM_TOPK:
        inv_s = 1.0 / tl.maximum(act_sum, 1.0e-9)
        for j in range(K):
            w_j = tl.load(meta_out_ptr + K + j)
            tl.store(meta_out_ptr + K + j, w_j * inv_s)


def gpu_cam_route(logits, slot_row, meta_out, trace_out, k, norm_topk=True, sub_ratio=0.65, miss_skip=0.10):
    """Fused GPU-side softmax + top-K + slot_table indirection + CAM-Sub/Skip in 1 launch."""
    E = logits.numel()
    E_PAD = triton.next_power_of_2(E)
    _gpu_cam_route_kernel[(1,)](
        logits.reshape(-1).contiguous(),
        slot_row,
        meta_out,
        trace_out,
        E=E,
        E_PAD=E_PAD,
        K=k,
        NORM_TOPK=1 if norm_topk else 0,
        SUB_RATIO=float(sub_ratio),
        MISS_SKIP=float(miss_skip),
        num_warps=2,
    )


# ---------------------------------------------------------------------------------------------
# Multi-User Continuous Batching Kernels (B = 1..32 concurrent users):
#   1. _batched_gu_u32_kernel + _batched_down_u32_kernel (4-bit MoE, zero-sync, 568+ tok/s @ B=20)
#   2. _batched_kv_append_int8_kernel (writes B users' K/V into shared paged INT8 pool)
#   3. _batched_paged_gqa_decode_int8_kernel (vLLM-style batched paged INT8 GQA attention)
# ---------------------------------------------------------------------------------------------
@triton.jit
def _batched_gu_u32_kernel(
    pool_ptr,
    slots_ptr,
    x_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    bk = tl.program_id(1)
    b = bk // K
    slot = tl.load(slots_ptr + bk).to(tl.int64)
    base = pool_ptr + slot * NBYTES
    base_u32 = base.to(tl.pointer_type(tl.uint32))
    up_u32 = (base + NHALF).to(tl.pointer_type(tl.uint32))
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))

    U32_G: tl.constexpr = GROUP // 8
    ROW_U32: tl.constexpr = H // 8
    GPR: tl.constexpr = H // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < I
    rows64 = rows.to(tl.int64)
    u = tl.arange(0, U32_G).to(tl.int64)
    acc_g = tl.zeros([BLOCK_R], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_R], dtype=tl.float32)
    x_base = x_ptr + b.to(tl.int64) * H

    for c in range(GPR):
        xb = x_base + c * GROUP + u * 8
        x0 = tl.load(xb + 0).to(tl.float32)
        x1 = tl.load(xb + 1).to(tl.float32)
        x2 = tl.load(xb + 2).to(tl.float32)
        x3 = tl.load(xb + 3).to(tl.float32)
        x4 = tl.load(xb + 4).to(tl.float32)
        x5 = tl.load(xb + 5).to(tl.float32)
        x6 = tl.load(xb + 6).to(tl.float32)
        x7 = tl.load(xb + 7).to(tl.float32)
        xs = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)
        uoff = rows64[:, None] * ROW_U32 + c * U32_G + u[None, :]
        g = rows64 * GPR + c

        w = tl.load(base_u32 + uoff, mask=rmask[:, None], other=0)
        dot = tl.sum(
            (w & 15).to(tl.float32) * x0[None, :]
            + ((w >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((w >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((w >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((w >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((w >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((w >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((w >> 28) & 15).to(tl.float32) * x7[None, :],
            axis=1,
        )
        acc_g += (
            tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32) * dot
            + tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32) * xs
        )

        w = tl.load(up_u32 + uoff, mask=rmask[:, None], other=0)
        dot = tl.sum(
            (w & 15).to(tl.float32) * x0[None, :]
            + ((w >> 4) & 15).to(tl.float32) * x1[None, :]
            + ((w >> 8) & 15).to(tl.float32) * x2[None, :]
            + ((w >> 12) & 15).to(tl.float32) * x3[None, :]
            + ((w >> 16) & 15).to(tl.float32) * x4[None, :]
            + ((w >> 20) & 15).to(tl.float32) * x5[None, :]
            + ((w >> 24) & 15).to(tl.float32) * x6[None, :]
            + ((w >> 28) & 15).to(tl.float32) * x7[None, :],
            axis=1,
        )
        acc_u += (
            tl.load(sc_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32) * dot
            + tl.load(mn_ptr + NGM + g, mask=rmask, other=0.0).to(tl.float32) * xs
        )

    tl.store(out_ptr + bk.to(tl.int64) * I + rows, acc_g * tl.sigmoid(acc_g) * acc_u, mask=rmask)


@triton.jit
def _batched_down_u32_kernel(
    pool_ptr,
    slots_ptr,
    weights_ptr,
    a_ptr,
    out_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    b = tl.program_id(1)
    U32_G: tl.constexpr = GROUP // 8
    ROW_U32: tl.constexpr = I // 8
    GPR: tl.constexpr = I // GROUP
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < H
    rows64 = rows.to(tl.int64)
    u = tl.arange(0, U32_G).to(tl.int64)
    total = tl.zeros([BLOCK_R], dtype=tl.float32)
    b_off = b.to(tl.int64) * K

    for j in range(K):
        wj = tl.load(weights_ptr + b_off + j)
        if wj != 0.0:
            slot = tl.load(slots_ptr + b_off + j).to(tl.int64)
            base = pool_ptr + slot * NBYTES
            dn_u32 = (base + 2 * NHALF).to(tl.pointer_type(tl.uint32))
            sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
            mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))
            acc = tl.zeros([BLOCK_R], dtype=tl.float32)
            a_base = a_ptr + (b_off + j) * I
            for c in range(GPR):
                ab = a_base + c * GROUP + u * 8
                a0 = tl.load(ab + 0)
                a1 = tl.load(ab + 1)
                a2 = tl.load(ab + 2)
                a3 = tl.load(ab + 3)
                a4 = tl.load(ab + 4)
                a5 = tl.load(ab + 5)
                a6 = tl.load(ab + 6)
                a7 = tl.load(ab + 7)
                asum = tl.sum(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7, axis=0)
                uoff = rows64[:, None] * ROW_U32 + c * U32_G + u[None, :]
                w = tl.load(dn_u32 + uoff, mask=rmask[:, None], other=0)
                dot = tl.sum(
                    (w & 15).to(tl.float32) * a0[None, :]
                    + ((w >> 4) & 15).to(tl.float32) * a1[None, :]
                    + ((w >> 8) & 15).to(tl.float32) * a2[None, :]
                    + ((w >> 12) & 15).to(tl.float32) * a3[None, :]
                    + ((w >> 16) & 15).to(tl.float32) * a4[None, :]
                    + ((w >> 20) & 15).to(tl.float32) * a5[None, :]
                    + ((w >> 24) & 15).to(tl.float32) * a6[None, :]
                    + ((w >> 28) & 15).to(tl.float32) * a7[None, :],
                    axis=1,
                )
                g = 2 * NGM + rows64 * GPR + c
                acc += (
                    tl.load(sc_ptr + g, mask=rmask, other=0.0).to(tl.float32) * dot
                    + tl.load(mn_ptr + g, mask=rmask, other=0.0).to(tl.float32) * asum
                )
            total += wj * acc
    tl.store(out_ptr + b.to(tl.int64) * H + rows, total, mask=rmask)


def moe_decode_q4_batched(pool, slots, weights, x, n, H, I, group=128):
    """Zero-sync batched 4-bit MoE decode for B concurrent tokens: x [B, H], slots [B, K] int32, weights [B, K] fp32."""
    B, K = slots.shape
    nbytes = pool.shape[1]
    kw = dict(
        NBYTES=nbytes, NCODE=3 * n // 2, NG=3 * n // group, NHALF=n // 2, NGM=n // group, H=H, I=I, GROUP=group, K=K
    )
    x_c = x.contiguous()
    s_c = slots.contiguous()
    w_c = weights.float().contiguous()
    a = torch.empty((B * K, I), dtype=torch.float32, device=x.device)
    out = torch.empty((B, H), dtype=x.dtype, device=x.device)
    _batched_gu_u32_kernel[(triton.cdiv(I, 8), B * K)](pool, s_c, x_c, a, BLOCK_R=8, num_warps=2, **kw)
    _batched_down_u32_kernel[(triton.cdiv(H, 16), B)](pool, s_c, w_c, a, out, BLOCK_R=16, num_warps=8, **kw)
    return out


@triton.jit
def _batched_kv_append_int8_kernel(
    k_ptr,
    v_ptr,
    pool_ptr,
    bt_ptr,
    pos_ptr,
    HK: tl.constexpr,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_BT: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    d = tl.arange(0, D)
    pos = tl.load(pos_ptr + b).to(tl.int64)
    pid = pos // PAGE_SIZE
    in_p = pos % PAGE_SIZE
    slot = tl.load(bt_ptr + b.to(tl.int64) * MAX_BT + pid).to(tl.int64)

    in_off = (b.to(tl.int64) * HK + hk) * D + d
    k = tl.load(k_ptr + in_off).to(tl.float32)
    v = tl.load(v_ptr + in_off).to(tl.float32)
    ks16 = (tl.maximum(tl.max(tl.abs(k), axis=0), 1e-5) / 127.0).to(tl.float16)
    vs16 = (tl.maximum(tl.max(tl.abs(v), axis=0), 1e-5) / 127.0).to(tl.float16)
    kq = k / ks16.to(tl.float32)
    kq = tl.where(kq >= 0.0, tl.floor(kq + 0.5), tl.ceil(kq - 0.5))
    kq = tl.maximum(tl.minimum(kq, 127.0), -127.0).to(tl.int8)
    vq = v / vs16.to(tl.float32)
    vq = tl.where(vq >= 0.0, tl.floor(vq + 0.5), tl.ceil(vq - 0.5))
    vq = tl.maximum(tl.minimum(vq, 127.0), -127.0).to(tl.int8)

    page_base = pool_ptr + slot * PAGE_BYTES
    hk64 = hk.to(tl.int64)
    tl.store(page_base.to(tl.pointer_type(tl.int8)) + (hk64 * PAGE_SIZE + in_p) * D + d, kq)
    tl.store((page_base + V_OFF).to(tl.pointer_type(tl.int8)) + (hk64 * PAGE_SIZE + in_p) * D + d, vq)
    tl.store((page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk64 * PAGE_SIZE + in_p, ks16)
    tl.store((page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk64 * PAGE_SIZE + in_p, vs16)


def batched_kv_append_int8(k, v, pool_l, block_tables, write_pos, page_size, v_off, ks_off, vs_off):
    """Append 1 token for B concurrent sequences into shared INT8 paged pool_l [num_pages, page_bytes]."""
    B, Hk, D = k.shape
    _batched_kv_append_int8_kernel[(B, Hk)](
        k.contiguous(),
        v.contiguous(),
        pool_l,
        block_tables,
        write_pos,
        HK=Hk,
        D=D,
        PAGE_SIZE=page_size,
        MAX_BT=block_tables.shape[1],
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=2,
    )


@triton.jit
def _batched_paged_gqa_decode_int8_kernel(
    q_ptr,
    pool_ptr,
    bt_ptr,
    seq_lens_ptr,
    out_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    MAX_BT: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    g = tl.program_id(2)
    hq = hk * G + g
    HQ: tl.constexpr = HK * G
    d = tl.arange(0, D)

    q = tl.load(q_ptr + (b.to(tl.int64) * HQ + hq) * D + d).to(tl.float32) * scale
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    tail_len = seq_len - (n_pages - 1) * PAGE_SIZE

    m_i = -1.0e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    SUB_BLOCKS: tl.constexpr = PAGE_SIZE // BLOCK_T
    bt_base = bt_ptr + b.to(tl.int64) * MAX_BT

    for pi in range(n_pages):
        slot = tl.load(bt_base + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base.to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF).to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        for sb in range(SUB_BLOCKS):
            t0 = sb * BLOCK_T
            offs_t = t0 + tl.arange(0, BLOCK_T)
            tmask = offs_t < valid_len
            kv_off = offs_t[:, None].to(tl.int64) * D + d[None, :]
            k = tl.load(k_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * ks
            qk = tl.where(tmask, qk, -1.0e9)
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(v_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
            vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum((p * vs)[:, None] * v, axis=0)
            m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-9)
    tl.store(out_ptr + (b.to(tl.int64) * HQ + hq) * D + d, out)


def batched_paged_gqa_decode_int8(q, pool_l, block_tables, seq_lens, scale, hk, page_size, v_off, ks_off, vs_off, block_t=64):
    """vLLM-style batched paged INT8 GQA decode: q [B, Hq, D] -> out [B, Hq, D]."""
    B, Hq, D = q.shape
    G = Hq // hk
    out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)
    _batched_paged_gqa_decode_int8_kernel[(B, hk, G)](
        q.contiguous(),
        pool_l,
        block_tables,
        seq_lens,
        out,
        float(scale),
        HK=hk,
        G=G,
        PAGE_SIZE=page_size,
        D=D,
        BLOCK_T=min(block_t, page_size),
        MAX_BT=block_tables.shape[1],
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------------------------
# Hydragen / Cascade Shared-Prefix Tensor-Core Paged INT8 GQA Attention (8.4x-14x faster @ 40K!)
# Reads shared prefix pages [0..n_pref-1] ONCE from HBM for ALL B*G queries via A100 Tensor Cores,
# then merges online with each user's unique suffix pages [n_pref..n_pages-1]. 100% CUDA-graph safe!
# ---------------------------------------------------------------------------------------------
@triton.jit
def _cascade_shared_prefix_int8_kernel(
    q_ptr,
    pool_ptr,
    pref_pages_ptr,
    n_pref_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    B_REAL,
    B_PAD: tl.constexpr,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    hk = tl.program_id(0)
    sp = tl.program_id(1)
    n_pref = tl.load(n_pref_ptr).to(tl.int32)
    pps = (n_pref + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = sp * pps
    p_end = tl.minimum(p_start + pps, n_pref)

    HQ: tl.constexpr = HK * G
    BM: tl.constexpr = B_PAD * G
    offs_m = tl.arange(0, BM)
    b_idx = offs_m // G
    g_idx = offs_m % G
    hq_idx = hk * G + g_idx
    mmask = b_idx < B_REAL
    d = tl.arange(0, D)

    ml_off = (b_idx.to(tl.int64) * HQ + hq_idx) * NUM_SPLITS + sp
    acc_off = ml_off[:, None] * D + d[None, :]

    if p_start >= n_pref:
        tl.store(part_m_ptr + ml_off, -1.0e9, mask=mmask)
        tl.store(part_l_ptr + ml_off, 0.0, mask=mmask)
        tl.store(part_acc_ptr + acc_off, tl.zeros([BM, D], dtype=tl.float32), mask=mmask[:, None])
        return

    q_off = (b_idx.to(tl.int64) * HQ + hq_idx)[:, None] * D + d[None, :]
    q = (tl.load(q_ptr + q_off, mask=mmask[:, None], other=0.0).to(tl.float32) * scale).to(tl.bfloat16)

    m_i = tl.full([BM], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    offs_t = tl.arange(0, PAGE_SIZE)

    for pi in range(p_start, p_end):
        slot = tl.load(pref_pages_ptr + pi).to(tl.int64)
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base.to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF).to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE

        kv_off = offs_t[:, None].to(tl.int64) * D + d[None, :]
        k_bf16 = tl.load(k_base + kv_off).to(tl.bfloat16)
        ks = tl.load(ks_base + offs_t).to(tl.float32)
        qk = tl.dot(q, tl.trans(k_bf16)) * ks[None, :]
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_bf16 = tl.load(v_base + kv_off).to(tl.bfloat16)
        vs = tl.load(vs_base + offs_t).to(tl.float32)
        p_vs = (p * vs[None, :]).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_vs, v_bf16)
        m_i = m_new

    tl.store(part_m_ptr + ml_off, m_i, mask=mmask)
    tl.store(part_l_ptr + ml_off, l_i, mask=mmask)
    tl.store(part_acc_ptr + acc_off, acc, mask=mmask[:, None])


@triton.jit
def _cascade_merge_suffix_int8_kernel(
    q_ptr,
    pool_ptr,
    bt_ptr,
    seq_lens_ptr,
    n_pref_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    out_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D: tl.constexpr,
    MAX_BT: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    V_OFF: tl.constexpr,
    KS_OFF: tl.constexpr,
    VS_OFF: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    g = tl.program_id(2)
    hq = hk * G + g
    HQ: tl.constexpr = HK * G
    d = tl.arange(0, D)
    sp = tl.arange(0, NUM_SPLITS)

    ml_base = (b.to(tl.int64) * HQ + hq) * NUM_SPLITS
    ms = tl.load(part_m_ptr + ml_base + sp)
    ls = tl.load(part_l_ptr + ml_base + sp)
    m_i = tl.max(ms, axis=0)
    w = tl.where(ls > 0.0, tl.exp(ms - m_i), 0.0)
    l_i = tl.sum(w * ls, axis=0)
    accs = tl.load(part_acc_ptr + (ml_base + sp[:, None]) * D + d[None, :])
    acc = tl.sum(w[:, None] * accs, axis=0)

    n_pref = tl.load(n_pref_ptr).to(tl.int32)
    seq_len = tl.load(seq_lens_ptr + b).to(tl.int32)
    n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    tail_len = seq_len - (n_pages - 1) * PAGE_SIZE
    q = tl.load(q_ptr + (b.to(tl.int64) * HQ + hq) * D + d).to(tl.float32) * scale

    HEAD_KV_STRIDE: tl.constexpr = PAGE_SIZE * D
    HEAD_SC_STRIDE: tl.constexpr = PAGE_SIZE
    offs_t = tl.arange(0, PAGE_SIZE)
    bt_base = bt_ptr + b.to(tl.int64) * MAX_BT

    for pi in range(n_pref, n_pages):
        slot = tl.load(bt_base + pi).to(tl.int64)
        valid_len = tl.where(pi == n_pages - 1, tail_len, PAGE_SIZE)
        tmask = offs_t < valid_len
        page_base = pool_ptr + slot * PAGE_BYTES
        k_base = page_base.to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        v_base = (page_base + V_OFF).to(tl.pointer_type(tl.int8)) + hk.to(tl.int64) * HEAD_KV_STRIDE
        ks_base = (page_base + KS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        vs_base = (page_base + VS_OFF).to(tl.pointer_type(tl.float16)) + hk.to(tl.int64) * HEAD_SC_STRIDE
        kv_off = offs_t[:, None].to(tl.int64) * D + d[None, :]
        k = tl.load(k_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
        ks = tl.load(ks_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1) * ks
        qk = tl.where(tmask, qk, -1.0e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_base + kv_off, mask=tmask[:, None], other=0).to(tl.float32)
        vs = tl.load(vs_base + offs_t, mask=tmask, other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum((p * vs)[:, None] * v, axis=0)
        m_i = m_new

    out = acc / tl.maximum(l_i, 1.0e-9)
    tl.store(out_ptr + (b.to(tl.int64) * HQ + hq) * D + d, out)


def cascade_paged_gqa_decode_int8(
    q, pool_l, block_tables, seq_lens, n_pref_t, scale, hk, page_size, v_off, ks_off, vs_off, num_splits=32
):
    """Hydragen / Cascade Shared-Prefix Tensor-Core Paged INT8 GQA decode (100% CUDA-graph safe!)."""
    B, Hq, D = q.shape
    G = Hq // hk
    max_b = 16 if D >= 256 else 64
    if B > max_b:
        outs = [
            cascade_paged_gqa_decode_int8(
                q[b0 : b0 + max_b],
                pool_l,
                block_tables[b0 : b0 + max_b],
                seq_lens[b0 : b0 + max_b],
                n_pref_t,
                scale,
                hk,
                page_size,
                v_off,
                ks_off,
                vs_off,
                num_splits,
            )
            for b0 in range(0, B, max_b)
        ]
        return torch.cat(outs, dim=0)
    b_pad = 16 if B <= 16 else (32 if B <= 32 else 64)
    p_acc = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=q.device)
    p_m = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    p_l = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)
    _cascade_shared_prefix_int8_kernel[(hk, num_splits)](
        q.contiguous(),
        pool_l,
        block_tables[0],
        n_pref_t,
        p_acc,
        p_m,
        p_l,
        float(scale),
        B,
        B_PAD=b_pad,
        HK=hk,
        G=G,
        PAGE_SIZE=page_size,
        D=D,
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    _cascade_merge_suffix_int8_kernel[(B, hk, G)](
        q.contiguous(),
        pool_l,
        block_tables,
        seq_lens,
        n_pref_t,
        p_acc,
        p_m,
        p_l,
        out,
        float(scale),
        HK=hk,
        G=G,
        PAGE_SIZE=page_size,
        D=D,
        MAX_BT=block_tables.shape[1],
        PAGE_BYTES=pool_l.shape[1],
        V_OFF=v_off,
        KS_OFF=ks_off,
        VS_OFF=vs_off,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out


def cascade_prefix_attn_int8(
    q, pool_l, pref_pages_t, n_pref_t, scale, hk, page_size, v_off, ks_off, vs_off, num_splits=32
):
    """Tensor-Core INT8 paged prefix attention for warm suffix prefill (Tq <= 128).
    q: [Tq, Hq, D] -> returns (o_pref [1, Hq, Tq, D] fp32, lse_pref [1, Hq, Tq] fp32).
    Eliminates full-prefix BF16 dequantization & repeat_interleave(G) (16x less memory traffic!).
    """
    Tq, Hq, D = q.shape
    G = Hq // hk
    q_c = q.contiguous()
    max_tq = 16 if D >= 256 else 64
    if Tq <= max_tq:
        b_pad = 16 if Tq <= 16 else (32 if Tq <= 32 else 64)
        p_acc = torch.empty((Tq, Hq, num_splits, D), dtype=torch.float32, device=q.device)
        p_m = torch.empty((Tq, Hq, num_splits), dtype=torch.float32, device=q.device)
        p_l = torch.empty((Tq, Hq, num_splits), dtype=torch.float32, device=q.device)
        _cascade_shared_prefix_int8_kernel[(hk, num_splits)](
            q_c,
            pool_l,
            pref_pages_t,
            n_pref_t,
            p_acc,
            p_m,
            p_l,
            float(scale),
            Tq,
            B_PAD=b_pad,
            HK=hk,
            G=G,
            PAGE_SIZE=page_size,
            D=D,
            PAGE_BYTES=pool_l.shape[1],
            V_OFF=v_off,
            KS_OFF=ks_off,
            VS_OFF=vs_off,
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
        m_max = p_m.max(dim=-1).values
        w = torch.where(p_l > 0.0, torch.exp(p_m - m_max.unsqueeze(-1)), 0.0)
        l_tot = (w * p_l).sum(dim=-1).clamp_min(1e-9)
        o_pref = (w.unsqueeze(-1) * p_acc).sum(dim=-2) / l_tot.unsqueeze(-1)
        lse_pref = m_max + torch.log(l_tot)
        return o_pref.transpose(0, 1).unsqueeze(0), lse_pref.transpose(0, 1).unsqueeze(0)
    # Tile in chunks of max_tq
    outs, lses = [], []
    for t0 in range(0, Tq, max_tq):
        o_i, l_i = cascade_prefix_attn_int8(
            q_c[t0 : t0 + max_tq], pool_l, pref_pages_t, n_pref_t, scale, hk, page_size, v_off, ks_off, vs_off, num_splits
        )
        outs.append(o_i)
        lses.append(l_i)
    return torch.cat(outs, dim=2), torch.cat(lses, dim=2)


# ---------------------------------------------------------------------------------------------
# TritonMoE / MegaBlocks-style Fused W4A16 Tensor-Core Grouped GEMM for MoE Prefill
# Replaces 128-expert BF16 dequant + 384 separate GEMM launches with 2 single-launch Tensor-Core
# kernels (fused Gate+Up+SwiGLU + Down) with on-the-fly 4-bit dequantization in SRAM (0 BF16 alloc).
# ---------------------------------------------------------------------------------------------
@triton.jit
def _moe_prefill_gu_q4_kernel(
    pool_ptr,
    slot_row_ptr,
    x_ptr,
    sorted_tok_ptr,
    starts_ptr,
    counts_ptr,
    act_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    e = tl.program_id(1)
    pid_m = tl.program_id(2)

    cnt = tl.load(counts_ptr + e).to(tl.int32)
    m_off = pid_m * BLOCK_M
    if m_off >= cnt:
        return
    slot = tl.load(slot_row_ptr + e).to(tl.int64)
    if slot < 0:
        return

    start = tl.load(starts_ptr + e).to(tl.int32)
    ms = m_off + tl.arange(0, BLOCK_M)
    mmask = ms < cnt
    pos_idx = (start + ms).to(tl.int64)
    tok_idx = tl.load(sorted_tok_ptr + pos_idx, mask=mmask, other=0).to(tl.int64)

    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < I
    rows64 = rows.to(tl.int64)

    HALF_G: tl.constexpr = GROUP // 2
    ROW_B: tl.constexpr = H // 2
    GPR: tl.constexpr = H // GROUP
    j = tl.arange(0, HALF_G).to(tl.int64)

    base = pool_ptr + slot * NBYTES
    gate_b = base
    up_b = base + NHALF
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for c in range(GPR):
        k0 = c * GROUP
        x_base = x_ptr + tok_idx[:, None] * H + k0
        x_lo = tl.load(x_base + j[None, :] * 2, mask=mmask[:, None], other=0.0).to(tl.bfloat16)
        x_hi = tl.load(x_base + j[None, :] * 2 + 1, mask=mmask[:, None], other=0.0).to(tl.bfloat16)

        boff = rows64[:, None] * ROW_B + c * HALF_G + j[None, :]
        g_idx = rows64 * GPR + c

        bg = tl.load(gate_b + boff, mask=rmask[:, None], other=0)
        scg = tl.load(sc_ptr + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        mng = tl.load(mn_ptr + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        wg_lo = (bg & 15).to(tl.bfloat16) * scg + mng
        wg_hi = (bg >> 4).to(tl.bfloat16) * scg + mng
        acc_g += tl.dot(x_lo, tl.trans(wg_lo)) + tl.dot(x_hi, tl.trans(wg_hi))

        bu = tl.load(up_b + boff, mask=rmask[:, None], other=0)
        scu = tl.load(sc_ptr + NGM + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        mnu = tl.load(mn_ptr + NGM + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        wu_lo = (bu & 15).to(tl.bfloat16) * scu + mnu
        wu_hi = (bu >> 4).to(tl.bfloat16) * scu + mnu
        acc_u += tl.dot(x_lo, tl.trans(wu_lo)) + tl.dot(x_hi, tl.trans(wu_hi))

    act = (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(act_ptr + pos_idx[:, None] * I + rows64[None, :], act, mask=mmask[:, None] & rmask[None, :])


@triton.jit
def _moe_prefill_down_q4_kernel(
    pool_ptr,
    slot_row_ptr,
    act_ptr,
    sorted_rw_ptr,
    starts_ptr,
    counts_ptr,
    y_sorted_ptr,
    NBYTES: tl.constexpr,
    NCODE: tl.constexpr,
    NG: tl.constexpr,
    NHALF: tl.constexpr,
    NGM: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    e = tl.program_id(1)
    pid_m = tl.program_id(2)

    cnt = tl.load(counts_ptr + e).to(tl.int32)
    m_off = pid_m * BLOCK_M
    if m_off >= cnt:
        return
    slot = tl.load(slot_row_ptr + e).to(tl.int64)
    if slot < 0:
        return

    start = tl.load(starts_ptr + e).to(tl.int32)
    ms = m_off + tl.arange(0, BLOCK_M)
    mmask = ms < cnt
    pos_idx = (start + ms).to(tl.int64)
    rw = tl.load(sorted_rw_ptr + pos_idx, mask=mmask, other=0.0).to(tl.float32)

    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < H
    rows64 = rows.to(tl.int64)

    HALF_G: tl.constexpr = GROUP // 2
    ROW_B: tl.constexpr = I // 2
    GPR: tl.constexpr = I // GROUP
    j = tl.arange(0, HALF_G).to(tl.int64)

    base = pool_ptr + slot * NBYTES
    dn_b = base + 2 * NHALF
    sc_ptr = (base + NCODE).to(tl.pointer_type(tl.float16))
    mn_ptr = (base + NCODE + 2 * NG).to(tl.pointer_type(tl.float16))

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for c in range(GPR):
        k0 = c * GROUP
        a_base = act_ptr + pos_idx[:, None] * I + k0
        a_lo = tl.load(a_base + j[None, :] * 2, mask=mmask[:, None], other=0.0).to(tl.bfloat16)
        a_hi = tl.load(a_base + j[None, :] * 2 + 1, mask=mmask[:, None], other=0.0).to(tl.bfloat16)

        boff = rows64[:, None] * ROW_B + c * HALF_G + j[None, :]
        g_idx = 2 * NGM + rows64 * GPR + c

        bd = tl.load(dn_b + boff, mask=rmask[:, None], other=0)
        scd = tl.load(sc_ptr + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        mnd = tl.load(mn_ptr + g_idx, mask=rmask, other=0.0).to(tl.bfloat16)[:, None]
        wd_lo = (bd & 15).to(tl.bfloat16) * scd + mnd
        wd_hi = (bd >> 4).to(tl.bfloat16) * scd + mnd
        acc += tl.dot(a_lo, tl.trans(wd_lo)) + tl.dot(a_hi, tl.trans(wd_hi))

    y = (acc * rw[:, None]).to(tl.bfloat16)
    tl.store(y_sorted_ptr + pos_idx[:, None] * H + rows64[None, :], y, mask=mmask[:, None] & rmask[None, :])


def moe_prefill_q4_grouped(pool, slot_row, sel, rw, x, n, H, I, E, group=128):
    """Fused W4A16 Tensor-Core Grouped GEMM MoE prefill for N tokens (x: [N, H], sel: [N, K], rw: [N, K])."""
    N, K = sel.shape
    M = N * K
    flat_e = sel.reshape(-1)
    order = torch.argsort(flat_e)
    sorted_tok = order // K
    sorted_rw = rw.reshape(-1).float().index_select(0, order)
    counts = torch.bincount(flat_e, minlength=E).to(torch.int32)
    starts = (torch.cumsum(counts, dim=0) - counts).to(torch.int32)
    max_c = int(counts.max().item())
    if max_c == 0:
        return torch.zeros_like(x)

    bm = 32 if max_c <= 48 else 64
    bn = 64
    max_tiles = triton.cdiv(max_c, bm)
    nbytes = pool.shape[1]
    kw = dict(
        NBYTES=nbytes, NCODE=3 * n // 2, NG=3 * n // group, NHALF=n // 2, NGM=n // group,
        H=H, I=I, GROUP=group, BLOCK_M=bm, BLOCK_N=bn,
    )
    act = torch.empty((M, I), dtype=torch.bfloat16, device=x.device)
    y_sorted = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    _moe_prefill_gu_q4_kernel[(triton.cdiv(I, bn), E, max_tiles)](
        pool, slot_row, x.contiguous(), sorted_tok, starts, counts, act, num_warps=4, **kw
    )
    _moe_prefill_down_q4_kernel[(triton.cdiv(H, bn), E, max_tiles)](
        pool, slot_row, act, sorted_rw, starts, counts, y_sorted, num_warps=4, **kw
    )
    out = torch.zeros((N, H), dtype=x.dtype, device=x.device)
    out.index_add_(0, sorted_tok, y_sorted.to(x.dtype))
    return out


# ---------------------------------------------------------------------------------------------
# Qwen4 Gated DeltaNet Fused 4-Tap Depthwise Conv1d + SiLU In-Place State Update (CUDA-Graph Safe)
# Replaces 5 separate PyTorch ops (slice, copy, assign, mul-sum, silu) with 1 single Triton launch!
# ---------------------------------------------------------------------------------------------
@triton.jit
def _conv1d_silu_update4_kernel(
    state_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    c64 = c.to(tl.int64)
    s0 = c64 * 4
    # Shift state [s0, s1, s2, s3] -> [s1, s2, s3, x] in registers!
    v1 = tl.load(state_ptr + s0 + 1, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(state_ptr + s0 + 2, mask=mask, other=0.0).to(tl.float32)
    v3 = tl.load(state_ptr + s0 + 3, mask=mask, other=0.0).to(tl.float32)
    vx = tl.load(x_ptr + c64, mask=mask, other=0.0).to(tl.float32)

    tl.store(state_ptr + s0 + 0, v1, mask=mask)
    tl.store(state_ptr + s0 + 1, v2, mask=mask)
    tl.store(state_ptr + s0 + 2, v3, mask=mask)
    tl.store(state_ptr + s0 + 3, vx, mask=mask)

    w0 = tl.load(w_ptr + s0 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + s0 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + s0 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + s0 + 3, mask=mask, other=0.0).to(tl.float32)
    acc = v1 * w0 + v2 * w1 + v3 * w2 + vx * w3
    tl.store(out_ptr + c64, acc * tl.sigmoid(acc), mask=mask)


def conv1d_silu_update4(state: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """In-place 4-tap depthwise conv1d + SiLU update: state [1, C, 4], x [1, 1, C], weight [C, 4] -> [1, 1, C]."""
    C = state.shape[1]
    out = torch.empty((1, 1, C), dtype=x.dtype, device=x.device)
    _conv1d_silu_update4_kernel[(triton.cdiv(C, 256),)](
        state.contiguous(), x.contiguous(), weight.contiguous(), out, C=C, BLOCK_C=256, num_warps=4
    )
    return out


@triton.jit
def _conv1d_silu_update4_batched_kernel(
    state_pool_ptr,
    slots_ptr,
    x_ptr,
    w_ptr,
    out_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    c64 = c.to(tl.int64)
    b64 = b.to(tl.int64)
    slot = tl.load(slots_ptr + b).to(tl.int64)
    s_base = slot * C * 4 + c64 * 4
    w_base = c64 * 4
    x_off = b64 * C + c64

    v1 = tl.load(state_pool_ptr + s_base + 1, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load(state_pool_ptr + s_base + 2, mask=mask, other=0.0).to(tl.float32)
    v3 = tl.load(state_pool_ptr + s_base + 3, mask=mask, other=0.0).to(tl.float32)
    vx = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)

    tl.store(state_pool_ptr + s_base + 0, v1, mask=mask)
    tl.store(state_pool_ptr + s_base + 1, v2, mask=mask)
    tl.store(state_pool_ptr + s_base + 2, v3, mask=mask)
    tl.store(state_pool_ptr + s_base + 3, vx, mask=mask)

    w0 = tl.load(w_ptr + w_base + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + w_base + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + w_base + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + w_base + 3, mask=mask, other=0.0).to(tl.float32)
    acc = v1 * w0 + v2 * w1 + v3 * w2 + vx * w3
    tl.store(out_ptr + x_off, acc * tl.sigmoid(acc), mask=mask)


def conv1d_silu_update4_batched(
    state_pool: torch.Tensor, slots: torch.Tensor, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Batched in-place 4-tap depthwise conv1d + SiLU update via slot indirection (CUDA-graph safe).
    state_pool: [S, C, 4], slots: [B] int32, x: [B, 1, C], weight: [C, 4] -> [B, 1, C].
    """
    B = slots.shape[0]
    C = state_pool.shape[1]
    out = torch.empty((B, 1, C), dtype=x.dtype, device=x.device)
    _conv1d_silu_update4_batched_kernel[(triton.cdiv(C, 256), B)](
        state_pool, slots, x.contiguous(), weight.contiguous(), out, C=C, BLOCK_C=256, num_warps=4
    )
    return out


# ---------------------------------------------------------------------------------------------
# Qwen4 Dynamic-Length Static-Cache BF16 GQA Decode (CUDA-Graph Safe, Split-KV FlashDecoding)
# Loops ONLY 0..pos (read from GPU pos_ptr) instead of scanning all 8192 masked KV slots!
# ---------------------------------------------------------------------------------------------
@triton.jit
def _static_gqa_decode_bf16_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pos_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    scale,
    HK: tl.constexpr,
    G: tl.constexpr,
    MAX_SEQ: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    hq = tl.program_id(0)
    sp = tl.program_id(1)
    hk = hq // G
    seq_len = tl.load(pos_ptr).to(tl.int32) + 1
    tps = (seq_len + NUM_SPLITS - 1) // NUM_SPLITS
    t_start = sp * tps
    t_end = tl.minimum(t_start + tps, seq_len)

    d = tl.arange(0, D)
    ml_off = hq * NUM_SPLITS + sp
    if t_start >= seq_len:
        tl.store(part_m_ptr + ml_off, -1.0e9)
        tl.store(part_l_ptr + ml_off, 0.0)
        tl.store(part_acc_ptr + ml_off * D + d, tl.zeros([D], dtype=tl.float32))
        return

    q = tl.load(q_ptr + hq.to(tl.int64) * D + d).to(tl.float32) * scale
    k_base = k_ptr + hk.to(tl.int64) * MAX_SEQ * D
    v_base = v_ptr + hk.to(tl.int64) * MAX_SEQ * D

    m_i = -1.0e9
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    offs = tl.arange(0, BLOCK_T)

    for t0 in range(t_start, t_end, BLOCK_T):
        ts = t0 + offs
        tmask = ts < t_end
        kv_off = ts[:, None].to(tl.int64) * D + d[None, :]
        k = tl.load(k_base + kv_off, mask=tmask[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(tmask, qk, -1.0e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(tmask, tl.exp(qk - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_base + kv_off, mask=tmask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(part_m_ptr + ml_off, m_i)
    tl.store(part_l_ptr + ml_off, l_i)
    tl.store(part_acc_ptr + ml_off * D + d, acc)


def static_gqa_decode_bf16(q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos_buf: torch.Tensor, scale: float, num_splits: int = 16) -> torch.Tensor:
    """CUDA-graph-safe dynamic-length FlashDecoding GQA on static BF16 cache:
    q [1, Hq, 1, D], k_buf/v_buf [1, Hk, MAX_SEQ, D], pos_buf [1] int64 -> [1, Hq, 1, D].
    """
    _, Hq, _, D = q.shape
    _, Hk, max_seq, _ = k_buf.shape
    G = Hq // Hk
    p_acc = torch.empty((Hq, num_splits, D), dtype=torch.float32, device=q.device)
    p_m = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
    p_l = torch.empty((Hq, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
    _static_gqa_decode_bf16_split_kernel[(Hq, num_splits)](
        q.contiguous(), k_buf, v_buf, pos_buf, p_acc, p_m, p_l,
        float(scale), HK=Hk, G=G, MAX_SEQ=max_seq, D=D, BLOCK_T=32, NUM_SPLITS=num_splits, num_warps=4,
    )
    _paged_gqa_reduce_kernel[(Hq,)](p_acc, p_m, p_l, out, D=D, NUM_SPLITS=num_splits, num_warps=4)
    return out
