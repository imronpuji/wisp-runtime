"""Per-channel INT8 weight-only quantization for resident non-expert weights (attention, lm_head, embeddings).

Cuts Qwen3-30B-A3B resident VRAM from 2.87 GiB (BF16) -> ~1.46 GiB (INT8), freeing ~1.41 GiB
(~600 extra 4-bit expert slots!) while keeping MoE routers and RMSNorms in exact BF16.
Uses a fused Triton INT8 GEMV kernel for 1-token decode (zero BF16 weight materialization, CUDA-graph safe).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import int8_gemv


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
def quantize_nonexperts_int8(model):
    """Quantize attention projections (q/k/v/o_proj), lm_head, and embed_tokens to per-channel INT8 in place.
    Keeps MoE router gates and RMSNorms in BF16."""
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    after = nbytes_of(model)
    print(
        f"[int8] non-expert weights: {before / 2**30:.2f} GiB -> {after / 2**30:.2f} GiB "
        f"(saved {(before - after) / 2**30:.2f} GiB)",
        flush=True,
    )
    return model
