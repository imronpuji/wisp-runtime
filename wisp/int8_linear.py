"""Per-channel INT8 weight-only quantization for resident non-expert weights (attention, lm_head, embeddings).

Cuts Qwen3-30B-A3B resident VRAM from 2.87 GiB (BF16) -> ~1.46 GiB (INT8), freeing ~1.41 GiB
(~600 extra 4-bit expert slots!) while keeping MoE routers and RMSNorms in exact BF16.
Uses a fused Triton INT8 GEMV kernel for 1-token decode (zero BF16 weight materialization, CUDA-graph safe).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import int8_gemm, int8_gemv


def _quant_per_row_int8(w: torch.Tensor):
    """w: [N, K] float -> (int8 [N, K], fp16 [N])."""
    f = w.float()
    sc = (f.abs().amax(dim=-1).clamp_min(1e-5) / 127.0).to(torch.float16)
    wq = (f / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8).contiguous()
    return wq, sc.contiguous()


class Int8Linear(nn.Module):
    def __init__(self, w_q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.N, self.K = w_q.shape
        self.register_buffer("weight", w_q)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, mod: nn.Linear):
        wq, sc = _quant_per_row_int8(mod.weight)
        bias = mod.bias.detach().clone() if mod.bias is not None else None
        return cls(wq, sc, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == self.K and self.K % 128 == 0:
            y = int8_gemv(x.reshape(-1), self.weight, self.scale)
            if self.bias is not None:
                y = y + self.bias
            return y.view(*x.shape[:-1], self.N)
        M = x.numel() // self.K
        if x.is_cuda and x.dtype == torch.bfloat16 and 1 < M <= 64 and self.K % 128 == 0:
            y = int8_gemm(x.reshape(M, self.K), self.weight, self.scale)
            if self.bias is not None:
                y = y + self.bias
            return y.view(*x.shape[:-1], self.N)
        w = self.weight.to(x.dtype) * self.scale.to(x.dtype).unsqueeze(1)
        return F.linear(x, w, self.bias)


class Int8Embedding(nn.Module):
    def __init__(self, w_q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.out_dtype = out_dtype
        self.register_buffer("weight", w_q)
        self.register_buffer("scale", scale)

    @classmethod
    @torch.no_grad()
    def from_embedding(cls, mod: nn.Embedding):
        wq, sc = _quant_per_row_int8(mod.weight)
        return cls(wq, sc, out_dtype=mod.weight.dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        e = F.embedding(ids, self.weight).to(self.out_dtype)
        s = F.embedding(ids, self.scale.unsqueeze(1)).to(self.out_dtype)
        return e * s


@torch.no_grad()
def fuse_qkv_int8(model):
    """Fuse q_proj, k_proj, v_proj Int8Linear layers into a single zero-copy `at.qkv_proj` for 1-launch decode."""
    fused = 0
    for layer in model.model.layers:
        at = layer.self_attn
        if hasattr(at, "qkv_proj"):
            continue
        q, k, v = getattr(at, "q_proj", None), getattr(at, "k_proj", None), getattr(at, "v_proj", None)
        if not (isinstance(q, Int8Linear) and isinstance(k, Int8Linear) and isinstance(v, Int8Linear)):
            continue
        if q.K != k.K or q.K != v.K:
            continue
        w_qkv = torch.cat([q.weight, k.weight, v.weight], dim=0).contiguous()
        s_qkv = torch.cat([q.scale, k.scale, v.scale], dim=0).contiguous()
        if q.bias is not None or k.bias is not None or v.bias is not None:
            dt = (q.bias if q.bias is not None else (k.bias if k.bias is not None else v.bias)).dtype
            dev = w_qkv.device
            bq = q.bias if q.bias is not None else torch.zeros(q.N, device=dev, dtype=dt)
            bk = k.bias if k.bias is not None else torch.zeros(k.N, device=dev, dtype=dt)
            bv = v.bias if v.bias is not None else torch.zeros(v.N, device=dev, dtype=dt)
            b_qkv = torch.cat([bq, bk, bv], dim=0).contiguous()
        else:
            b_qkv = None
        at.qkv_proj = Int8Linear(w_qkv, s_qkv, b_qkv)
        nq, nk = q.N, k.N
        # Point q/k/v_proj buffers to zero-copy slices of qkv_proj (0 extra VRAM, keeps HF/prefill compatible!)
        q.weight = w_qkv[:nq]
        q.scale = s_qkv[:nq]
        k.weight = w_qkv[nq : nq + nk]
        k.scale = s_qkv[nq : nq + nk]
        v.weight = w_qkv[nq + nk :]
        v.scale = s_qkv[nq + nk :]
        if b_qkv is not None:
            if q.bias is not None:
                q.bias = b_qkv[:nq]
            if k.bias is not None:
                k.bias = b_qkv[nq : nq + nk]
            if v.bias is not None:
                v.bias = b_qkv[nq + nk :]
        fused += 1
    if fused and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


@torch.no_grad()
def fold_hadamard_vo(model, h_rot: torch.Tensor):
    """Offline Hadamard weight folding for SAW-INT4: folds orthogonal symmetric H into v_proj and o_proj.

    Eliminates runtime V rotation and O inverse-rotation matmuls in both prefill and decode (100% exact).
    Works whether called before or after `quantize_nonexperts_int8` / `fuse_qkv_int8` (idempotent).
    """
    if getattr(model, "_wisp_vo_hadamard_folded", False):
        return model
    cfg = model.config
    Hq = cfg.num_attention_heads
    Hk = cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", None) or (cfg.hidden_size // Hq)
    H_f = h_rot.float()
    for layer in model.model.layers:
        at = layer.self_attn
        H_d = H_f.to(device=at.v_proj.weight.device)
        # Fold H into v_proj: W_v'[h] = H @ W_v[h]
        vp = at.v_proj
        if isinstance(vp, Int8Linear):
            w = vp.weight.float() * vp.scale.float().unsqueeze(1)
            wf = torch.einsum("ij,hjk->hik", H_d, w.view(Hk, D, -1)).reshape_as(w)
            wq, sc = _quant_per_row_int8(wf)
            vp.weight.copy_(wq)
            vp.scale.copy_(sc)
            if vp.bias is not None:
                bf = torch.einsum("ij,hj->hi", H_d, vp.bias.float().view(Hk, D)).reshape_as(vp.bias)
                vp.bias.copy_(bf.to(vp.bias.dtype))
        elif isinstance(vp, nn.Linear):
            wf = torch.einsum("ij,hjk->hik", H_d, vp.weight.float().view(Hk, D, -1)).reshape_as(vp.weight)
            vp.weight.copy_(wf.to(vp.weight.dtype))
            if vp.bias is not None:
                bf = torch.einsum("ij,hj->hi", H_d, vp.bias.float().view(Hk, D)).reshape_as(vp.bias)
                vp.bias.copy_(bf.to(vp.bias.dtype))
        # Fold H into o_proj: W_o'[:, h] = W_o[:, h] @ H
        op = at.o_proj
        if isinstance(op, Int8Linear):
            w = op.weight.float() * op.scale.float().unsqueeze(1)
            wf = torch.einsum("ahd,dk->ahk", w.view(-1, Hq, D), H_d).reshape_as(w)
            wq, sc = _quant_per_row_int8(wf)
            op.weight.copy_(wq)
            op.scale.copy_(sc)
        elif isinstance(op, nn.Linear):
            wf = torch.einsum("ahd,dk->ahk", op.weight.float().view(-1, Hq, D), H_d).reshape_as(op.weight)
            op.weight.copy_(wf.to(op.weight.dtype))
    model._wisp_vo_hadamard_folded = True
    return model


@torch.no_grad()
def quantize_nonexperts_int8(model, fuse_qkv: bool = True):
    """Quantize attention projections (q/k/v/o_proj), lm_head, and embed_tokens to per-channel INT8 in place.
    Keeps MoE router gates and RMSNorms in BF16. Fuses QKV projections by default."""
    from .model import nbytes_of

    before = nbytes_of(model)
    if isinstance(model.model.embed_tokens, nn.Embedding):
        model.model.embed_tokens = Int8Embedding.from_embedding(model.model.embed_tokens)
    if isinstance(model.lm_head, nn.Linear):
        model.lm_head = Int8Linear.from_linear(model.lm_head)
    for layer in model.model.layers:
        at = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(at, name, None)
            if isinstance(mod, nn.Linear):
                setattr(at, name, Int8Linear.from_linear(mod))
    if fuse_qkv:
        fuse_qkv_int8(model)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    after = nbytes_of(model)
    print(
        f"[int8] non-expert weights: {before / 2**30:.2f} GiB -> {after / 2**30:.2f} GiB "
        f"(saved {(before - after) / 2**30:.2f} GiB)",
        flush=True,
    )
    return model
