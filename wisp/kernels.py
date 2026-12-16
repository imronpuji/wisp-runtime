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
        slot = tl.load(meta_ptr + j).to(tl.int64)
        wj = tl.load(meta_ptr + K + j)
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


def moe_decode_q4_fast(pool, meta, x, k, n, H, I, group=128, block_gu=32, block_down=8, num_warps=4):
    """Like moe_decode_q4 but with 2 kernel launches in total and one packed routing buffer.
    meta: float32 [2k] on the GPU = [slot_0..slot_{k-1}, w_0..w_{k-1}]. Returns [H] in x.dtype."""
    assert H % group == 0 and I % group == 0 and n == H * I
    nbytes = pool.shape[1]
    meta_kw = dict(
        NBYTES=nbytes, NCODE=3 * n // 2, NG=3 * n // group, NHALF=n // 2, NGM=n // group, H=H, I=I, GROUP=group
    )
    x = x.contiguous()
    a = torch.empty((k, I), dtype=torch.float32, device=x.device)
    _gate_up_kernel[(triton.cdiv(I, block_gu), k)](pool, meta, x, a, num_warps=num_warps, BLOCK_R=block_gu, **meta_kw)
    out = torch.empty((H,), dtype=x.dtype, device=x.device)
    _down_sum_kernel[(triton.cdiv(H, block_down),)](
        pool, meta, a, out, num_warps=num_warps, K=k, BLOCK_R=block_down, **meta_kw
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
        slot = tl.load(meta_ptr + j).to(tl.int64)
        wj = tl.load(meta_ptr + K + j)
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


def moe_decode_q3_fast(pool, meta, x, k, n, H, I, group=128, block_gu=8, block_down=16, num_warps=4):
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
        pool, meta, a, out, num_warps=num_warps, K=k, BLOCK_R=block_down, **kw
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


def paged_gqa_decode_int8(q, pool_l, slots, n_pages_t, in_p_t, scale, hk, page_size, v_off, ks_off, vs_off, block_t=64):
    """CUDA-graph-safe Paged INT8 GQA decode attention over flat 1-DMA `pool_l` [gpu_pages, PAGE_BYTES] uint8."""
    Hq, D = q.shape[1], q.shape[3]
    G = Hq // hk
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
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


def paged_gqa_decode_int4(q, pool_l, slots, n_pages_t, in_p_t, scale, hk, page_size, v_off, ks_off, vs_off, block_t=64):
    """CUDA-graph-safe FOSCAR Affine-Folded Paged INT4 GQA decode attention."""
    Hq, D = q.shape[1], q.shape[3]
    G = Hq // hk
    out = torch.empty((1, Hq, 1, D), dtype=q.dtype, device=q.device)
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


def int8_gemv(x, w_q, scale, block_n=16, block_k=128):
    """x: [K] bf16/fp16/fp32; w_q: [N, K] int8; scale: [N] fp16 -> [N] in x.dtype."""
    N, K = w_q.shape
    assert K % block_k == 0, f"K={K} must be divisible by {block_k}"
    out = torch.empty((N,), dtype=x.dtype, device=x.device)
    _int8_gemv_kernel[(triton.cdiv(N, block_n),)](
        x.contiguous(), w_q, scale, out, N, K=K, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4
    )
    return out
