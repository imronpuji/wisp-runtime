"""Native Qwen4-35B-A3B 1-Layer Multi-Token Prediction (MTP) Drafter for WiSP Runtime.

Loads the native `mtp.*` weights from `Qwen4-35B-A3B-FP8` (29 non-expert tensors ~150 MB + 256 4-bit MoE
experts ~400 MB = ~550 MB total VRAM!) and drafts K=1..3 speculative tokens in ~0.8 ms/token with
zero quality loss when paired with exact target verification.
"""

from __future__ import annotations

import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int8_linear import Int8Linear
from .kernels import moe_decode_q4_batched, static_gqa_decode_bf16
from .qwen4 import _dequant_fp8_block
from .store import ExpertStore


def _rms_norm_1p(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), (1.0 + w.float()).to(x.dtype), eps)


class WispQwen4MTP(nn.Module):
    """Lightweight GPU-resident 1-layer Qwen4 MTP drafter (~550 MB VRAM)."""

    def __init__(self, model_dir: str, base_model, store_dir: str = "/content/data/stores", max_seq: int = 32768):
        super().__init__()
        from safetensors import safe_open
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextDecoderLayer,
            Qwen4MoeTextRMSNorm,
        )
        MixerCls = type(base_model.model.hyper_connection_mixer)

        t0 = time.time()
        tc = base_model.config
        self.cfg = tc
        self.dev = base_model.lm_head.weight.device if hasattr(base_model.lm_head, "weight") else base_model.lm_head.w_q.device
        self.dt = torch.bfloat16
        self.H = tc.hidden_size
        self.I = tc.moe_intermediate_size
        self.E = tc.num_experts
        self.n = self.H * self.I
        self.group = 128
        self.hc_count = tc.hc_count
        self.max_seq = max_seq

        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        handles: dict[str, object] = {}

        def get(name: str) -> torch.Tensor:
            f = idx[name]
            if f not in handles:
                handles[f] = safe_open(os.path.join(model_dir, f), framework="pt", device="cpu")
            return handles[f].get_tensor(name)

        # 1. Build or load 4-bit MTP expert store (1 layer x 256 experts = ~400 MB)
        st = ExpertStore(1, self.E, self.n, bits=4, group=self.group, pin=False)
        os.makedirs(store_dir, exist_ok=True)
        store_path = os.path.join(store_dir, f"qwen4_mtp_b4_g128_1x{self.E}x{self.n}.u8")
        if os.path.exists(store_path) and os.path.getsize(store_path) == st.host.numel():
            st._load(store_path)
        else:
            for e in range(self.E):
                p = f"mtp.layers.0.mlp.experts.{e}."
                g = get(p + "gate_proj.weight").to(self.dev)
                gs = get(p + "gate_proj.weight_scale_inv").to(self.dev) if (p + "gate_proj.weight_scale_inv") in idx else None
                u = get(p + "up_proj.weight").to(self.dev)
                us = get(p + "up_proj.weight_scale_inv").to(self.dev) if (p + "up_proj.weight_scale_inv") in idx else None
                d = get(p + "down_proj.weight").to(self.dev)
                ds = get(p + "down_proj.weight_scale_inv").to(self.dev) if (p + "down_proj.weight_scale_inv") in idx else None
                w3 = torch.stack(
                    [
                        _dequant_fp8_block(g, gs).reshape(-1),
                        _dequant_fp8_block(u, us).reshape(-1),
                        _dequant_fp8_block(d, ds).reshape(-1),
                    ]
                )
                st.put(0, e, w3, str(self.dev))
            st._save(store_path)
        self.gpu_pool = st.host.to(self.dev)
        self.slot_row = torch.arange(self.E, dtype=torch.int32, device=self.dev)
        del st

        # 2. Materialize 1 full-attention Qwen4MoeTextDecoderLayer + mixer + pre-fc projections
        import copy

        mtp_cfg = copy.deepcopy(tc)
        mtp_cfg.layer_types = ["full_attention"]
        mtp_cfg.ple_layer_types = []
        with torch.device("meta"):
            self.layer = Qwen4MoeTextDecoderLayer(mtp_cfg, layer_idx=0)
            self.mixer = MixerCls(mtp_cfg)
            self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(self.H, eps=tc.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(self.H * self.hc_count, eps=tc.rms_norm_eps, group_size=self.H)
            self.fc_embedding = nn.Linear(self.H, self.H, bias=False)
            self.fc_hidden = nn.Linear(self.H, self.H, bias=False)

        def _set_p(mod_root: nn.Module, dotted: str, tensor: torch.Tensor):
            parts = dotted.split(".")
            mod = mod_root
            for p in parts[:-1]:
                mod = getattr(mod, p)
            leaf = parts[-1]
            if leaf in mod._parameters:
                mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
            else:
                mod.register_buffer(leaf, tensor)

        for k in idx:
            if not k.startswith("mtp.") or ".mlp.experts." in k or k.endswith("_scale_inv"):
                continue
            t = get(k)
            sk = k + "_scale_inv"
            if sk in idx:
                t = _dequant_fp8_block(t.to(self.dev), get(sk).to(self.dev))
            dt = torch.float32 if t.dtype == torch.float32 else self.dt
            tg = t.to(dtype=dt, device=self.dev)
            sub = k[len("mtp.") :]
            if sub.startswith("layers.0."):
                _set_p(self.layer, sub[len("layers.0.") :], tg)
            elif sub.startswith("hyper_connection_mixer."):
                _set_p(self.mixer, sub[len("hyper_connection_mixer.") :], tg)
            else:
                _set_p(self, sub, tg)
        handles.clear()

        # Attach WiSP 4-bit experts to MTP layer
        from .qwen4 import WispQwen4Experts

        self.layer.mlp.experts = WispQwen4Experts(0, self.gpu_pool, self.slot_row, self.H, self.I, self.E, group=self.group)

        # Quantize large MTP linear layers to INT8 for fast GEMV
        for parent in (self.layer, self):
            for cname, child in list(parent.named_children()):
                if (
                    isinstance(child, nn.Linear)
                    and child.bias is None
                    and child.in_features >= 512
                    and child.out_features >= 512
                    and child.in_features % 128 == 0
                    and not cname.endswith("gate")
                ):
                    setattr(parent, cname, Int8Linear.from_linear(child))

        # Static KV cache & CUDA-graph buffers for the single MTP full_attention layer (B=1 speculative drafting)
        self.Hk = tc.num_key_value_heads
        self.D = tc.head_dim
        self.k_buf = torch.zeros((1, self.Hk, max_seq, self.D), dtype=self.dt, device=self.dev)
        self.v_buf = torch.zeros((1, self.Hk, max_seq, self.D), dtype=self.dt, device=self.dev)
        self.pos_buf = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.h_in_buf = torch.zeros((1, 1, self.hc_count * self.H), dtype=self.dt, device=self.dev)
        self.tok_in_buf = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.h_out_buf = torch.zeros((1, 1, self.hc_count * self.H), dtype=self.dt, device=self.dev)
        self.tok_out_buf = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.eval()
        print(f"[qwen4-mtp] Native MTP head ready in {time.time() - t0:.1f}s (VRAM +{self.gpu_pool.numel()/2**30:.2f} GiB)", flush=True)

    @torch.no_grad()
    def _step_body(self, embed_tokens: nn.Module, rotary_emb: nn.Module, lm_head: nn.Module):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        emb = embed_tokens(self.tok_in_buf)  # [1, 1, H]
        emb_n = self.fc_embedding(self.pre_fc_norm_embedding(emb))  # [1, 1, H]
        h_n = self.pre_fc_norm_hidden(self.h_in_buf).unflatten(-1, (self.hc_count, self.H))
        h = (self.fc_hidden(h_n) + emb_n.unsqueeze(-2)).flatten(-2)

        pos3 = self.pos_buf.view(1, 1, 1).expand(3, 1, 1)
        cos, sin = rotary_emb(emb, pos3)

        h, hyper_in, inj_w = self.layer.attn_hyper_connection(h)
        at = self.layer.self_attn
        qg = at.q_proj(h).view(1, 1, -1, at.head_dim * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(1, 1, -1)
        q = at.q_norm(q.contiguous().view(1, 1, -1, at.head_dim)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(1, 1, -1, at.head_dim)).transpose(1, 2)
        v = at.v_proj(h).view(1, 1, -1, at.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        self.k_buf.index_copy_(2, self.pos_buf, k)
        self.v_buf.index_copy_(2, self.pos_buf, v)
        o = static_gqa_decode_bf16(q, self.k_buf, self.v_buf, self.pos_buf, at.scaling)
        o = o.transpose(1, 2).reshape(1, 1, -1).contiguous() * torch.sigmoid(gate)
        h = at.o_proj(o)
        h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        h, hyper_in, inj_w = self.layer.mlp_hyper_connection(h)
        h = self.layer.mlp(h)
        h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        self.h_out_buf.copy_(h)
        hm = self.mixer(h)
        if isinstance(hm, tuple):
            hm = hm[0]
        logits = lm_head(hm).view(-1)
        self.tok_out_buf.copy_(logits.argmax(-1, keepdim=True))

    @torch.no_grad()
    def capture(self, embed_tokens: nn.Module, rotary_emb: nn.Module, lm_head: nn.Module):
        """Capture the 1-layer MTP draft step into a CUDA Graph (~0.8 ms/step!)."""
        t0 = time.perf_counter()
        self.pos_buf.zero_()
        self.tok_in_buf.zero_()
        self.h_in_buf.zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._step_body(embed_tokens, rotary_emb, lm_head)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step_body(embed_tokens, rotary_emb, lm_head)
        torch.cuda.synchronize()
        self.graph = g
        print(f"[qwen4-mtp] captured 1-layer MTP CUDA Graph in {time.perf_counter() - t0:.2f}s", flush=True)

    @torch.no_grad()
    def draft_k(self, h_pre_mix: torch.Tensor, cur_tok: int, start_pos: int, k: int = 3) -> list[int]:
        """Draft `k` speculative tokens in ~0.8 ms/token using the captured MTP CUDA Graph."""
        assert self.graph is not None
        out: list[int] = []
        self.h_in_buf.copy_(h_pre_mix)
        self.tok_in_buf.fill_(cur_tok)
        p = start_pos % (self.max_seq - k - 2)
        for j in range(k):
            self.pos_buf.fill_(p + j)
            self.graph.replay()
            nxt = int(self.tok_out_buf.item())
            out.append(nxt)
            if j + 1 < k:
                self.h_in_buf.copy_(self.h_out_buf)
                self.tok_in_buf.fill_(nxt)
        return out

    @torch.no_grad()
    def step(
        self,
        h_pre_mix: torch.Tensor,
        tok_id: int,
        pos: int,
        embed_tokens: nn.Module,
        rotary_emb: nn.Module,
        lm_head: nn.Module,
    ) -> tuple[int, torch.Tensor]:
        """Run 1 MTP draft step given pre-mixer hidden state [1, 1, hc*H] and newly sampled token `tok_id`.
        Returns (draft_tok_id, next_h_pre_mix).
        """
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        tok_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.dev)
        emb = embed_tokens(tok_t)  # [1, 1, H]
        emb_n = self.fc_embedding(self.pre_fc_norm_embedding(emb))  # [1, 1, H]
        h_n = self.pre_fc_norm_hidden(h_pre_mix).unflatten(-1, (self.hc_count, self.H))  # [1, 1, hc, H]
        h = (self.fc_hidden(h_n) + emb_n.unsqueeze(-2)).flatten(-2)  # [1, 1, hc*H]

        self.pos_buf.fill_(pos)
        pos3 = self.pos_buf.view(1, 1, 1).expand(3, 1, 1)
        cos, sin = rotary_emb(emb, pos3)

        h, hyper_in, inj_w = self.layer.attn_hyper_connection(h)
        at = self.layer.self_attn
        qg = at.q_proj(h).view(1, 1, -1, at.head_dim * 2)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(1, 1, -1)
        q = at.q_norm(q.contiguous().view(1, 1, -1, at.head_dim)).transpose(1, 2)
        k = at.k_norm(at.k_proj(h).view(1, 1, -1, at.head_dim)).transpose(1, 2)
        v = at.v_proj(h).view(1, 1, -1, at.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        self.k_buf.index_copy_(2, self.pos_buf, k)
        self.v_buf.index_copy_(2, self.pos_buf, v)
        o = static_gqa_decode_bf16(q, self.k_buf, self.v_buf, self.pos_buf, at.scaling)
        o = o.transpose(1, 2).reshape(1, 1, -1).contiguous() * torch.sigmoid(gate)
        h = at.o_proj(o)
        h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        h, hyper_in, inj_w = self.layer.mlp_hyper_connection(h)
        h = self.layer.mlp(h)
        h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        hm = self.mixer(h)
        if isinstance(hm, tuple):
            hm = hm[0]
        logits = lm_head(hm).view(-1)
        return int(logits.argmax(-1).item()), h
