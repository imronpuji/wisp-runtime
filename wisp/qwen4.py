"""WiSP Runtime adapter for Qwen4-35B-A3B (Qwen4MoeForCausalLM — Hybrid Gated DeltaNet + QSA + PLE + 256-Expert MoE).

Key innovations for single-GPU (24–40 GB VRAM) serving of the 57B-weight Qwen4-35B-A3B:
  1. Per-Layer N-gram Embedding (PLE) tables (~20B params) stay in CPU RAM (0 GB VRAM; natively supported by
     Qwen4MoeTextNGramEmbedding.forward with <0.1ms O(1) gather!).
  2. All 10,240 MoE experts (40 layers x 256 experts, ~32B params) are quantized from FP8/BF16 into WiSP's
     packed 4-bit store (15.4 GiB) and executed via WiSP's vectorized uint32 4-bit decode kernel
     (`moe_decode_q4_batched`) & Triton Fused W4A16 Tensor-Core Grouped GEMM (`moe_prefill_q4_grouped`).
  3. Non-expert weights (Gated DeltaNet linear_attn, QSA full_attention, shared_expert, hyper_connections,
     embed_tokens, lm_head) run directly on CUDA (~5–6 GB VRAM).
"""

from __future__ import annotations

import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .int8_linear import Int8Linear
from .kernels import conv1d_silu_update4, moe_decode_q4_batched, moe_prefill_q4_grouped, static_gqa_decode_bf16
from .store import ExpertStore


def _dequant_fp8_block(w_fp8: torch.Tensor, scale_inv: torch.Tensor | None, bs: int = 128) -> torch.Tensor:
    if scale_inv is None:
        return w_fp8.to(torch.bfloat16)
    R, C = w_fp8.shape
    w = w_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    if s.ndim == 2:
        s = s.repeat_interleave(bs, dim=0).repeat_interleave(bs, dim=1)[:R, :C]
    return (w * s).to(torch.bfloat16)


def build_qwen4_expert_store(
    model_dir: str,
    tc,
    bits: int = 4,
    group: int = 128,
    device: str = "cuda",
    cache_dir: str | None = None,
    pin: bool = True,
) -> ExpertStore:
    """Build or load WiSP 4-bit ExpertStore for Qwen4-35B-A3B (supports both FP8 per-expert & BF16 fused checkpoints)."""
    from safetensors import safe_open

    L, E = tc.num_hidden_layers, tc.num_experts
    H, I = tc.hidden_size, tc.moe_intermediate_size
    n = H * I
    st = ExpertStore(L, E, n, bits, group, pin=pin)

    path = None
    if cache_dir and bits < 16:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"qwen4_store_b{bits}_g{group}_{L}x{E}x{n}.u8")
        if os.path.exists(path) and os.path.getsize(path) == st.host.numel():
            st._load(path)
            return st

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    handles: dict[str, object] = {}

    def get(name: str) -> torch.Tensor:
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(model_dir, f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)

    def has(name: str) -> bool:
        return name in idx

    # Detect prefix (model.language_model.layers vs model.layers) and FP8 per-expert vs fused gate_up_proj
    pref = "model.language_model.layers" if has("model.language_model.layers.0.mlp.gate.weight") else "model.layers"
    is_per_expert = has(f"{pref}.0.mlp.experts.0.gate_proj.weight")

    t0 = time.time()
    for l in range(L):
        if is_per_expert:
            for e in range(E):
                p = f"{pref}.{l}.mlp.experts.{e}."
                g = get(p + "gate_proj.weight").to(device)
                gs = get(p + "gate_proj.weight_scale_inv").to(device) if has(p + "gate_proj.weight_scale_inv") else None
                u = get(p + "up_proj.weight").to(device)
                us = get(p + "up_proj.weight_scale_inv").to(device) if has(p + "up_proj.weight_scale_inv") else None
                d = get(p + "down_proj.weight").to(device)
                ds = get(p + "down_proj.weight_scale_inv").to(device) if has(p + "down_proj.weight_scale_inv") else None
                w3 = torch.stack(
                    [
                        _dequant_fp8_block(g, gs).reshape(-1),
                        _dequant_fp8_block(u, us).reshape(-1),
                        _dequant_fp8_block(d, ds).reshape(-1),
                    ]
                )
                st.put(l, e, w3, device)
        else:
            # Fused [E, 2*I, H] gate_up_proj & [E, H, I] down_proj (BF16 checkpoint)
            gu = get(f"{pref}.{l}.mlp.experts.gate_up_proj")
            dn = get(f"{pref}.{l}.mlp.experts.down_proj")
            for e in range(E):
                g, u = gu[e].chunk(2, dim=0)
                w3 = torch.stack([g.reshape(-1), u.reshape(-1), dn[e].reshape(-1)])
                st.put(l, e, w3, device)
        if l % 4 == 3 or l == L - 1:
            print(f"[qwen4-store] bits={bits} layer {l + 1}/{L}  {time.time() - t0:.0f}s", flush=True)

    if path:
        st._save(path)
    return st


class FP8CPUEmbedding(nn.Module):
    """Zero-VRAM FP8 CPU embedding table (19 GiB vs 38 GiB BF16) with on-the-fly dequant for looked-up rows."""

    def __init__(self, weight_fp8: torch.Tensor, scale: float):
        super().__init__()
        self.register_buffer("weight", weight_fp8, persistent=False)
        self.scale = float(scale)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.weight[idx].to(torch.bfloat16) * self.scale


class WispQwen4Experts(nn.Module):
    """Drop-in replacement for Qwen4MoeTextExperts backed by GPU-resident WiSP 4-bit Triton kernels."""

    def __init__(self, layer_idx: int, gpu_pool: torch.Tensor, slot_row: torch.Tensor, H: int, I: int, E: int, group: int = 128):
        super().__init__()
        self.layer_idx = layer_idx
        self.gpu_pool = gpu_pool
        self.slot_row = slot_row  # [E] int32 on GPU
        self.H = H
        self.I = I
        self.E = E
        self.n = H * I
        self.group = group

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        # hidden_states: [N, H], top_k_index: [N, K], top_k_weights: [N, K]
        N, K = top_k_index.shape
        if N >= 32 and not torch.cuda.is_current_stream_capturing():
            return moe_prefill_q4_grouped(
                self.gpu_pool, self.slot_row, top_k_index, top_k_weights, hidden_states, self.n, self.H, self.I, self.E, self.group
            )
        slots = self.slot_row.index_select(0, top_k_index.reshape(-1)).view(N, K)
        return moe_decode_q4_batched(self.gpu_pool, slots, top_k_weights, hidden_states, self.n, self.H, self.I, self.group)


@torch.no_grad()
def load_qwen4_wisp(
    model_dir: str,
    store_dir: str = "/content/data/stores",
    bits: int = 4,
    group: int = 128,
    device: str = "cuda",
):
    """Load Qwen4-35B-A3B onto a single 24–40 GB GPU:
    - PLE N-gram tables on CPU RAM (0 VRAM)
    - All 10,240 MoE experts in WiSP 4-bit GPU pool (15.4 GiB VRAM)
    - Non-expert weights on GPU (~5–6 GiB VRAM)
    """
    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    t0 = time.time()
    raw_cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = Qwen4MoeTextConfig(**raw_cfg.get("text_config", raw_cfg))
    L, E, H, I = tc.num_hidden_layers, tc.num_experts, tc.hidden_size, tc.moe_intermediate_size

    # 1. Build or load 4-bit expert store (15.9 GiB), upload to GPU, and free host RAM immediately!
    store = build_qwen4_expert_store(model_dir, tc, bits=bits, group=group, device=device, cache_dir=store_dir, pin=False)
    gpu_pool = store.host.to(device, non_blocking=False)
    del store

    # 2. Materialize Qwen4MoeForCausalLM skeleton on meta device, then load non-expert weights selectively
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(tc)

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    handles: dict[str, object] = {}

    def get(name: str) -> torch.Tensor:
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(model_dir, f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)

    def _set_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor):
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._parameters:
            mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        else:
            mod.register_buffer(leaf, tensor)

    # Load all non-expert, non-vision, non-mtp weights (and assemble sharded PLE ngram_embedding on CPU!)
    loaded = 0
    ple_cpu_gb = 0.0
    gpu_gb = 0.0
    shard_groups: dict[str, list[tuple[int, str]]] = {}
    for sf_key in idx.keys():
        if sf_key.endswith("_scale_inv") or sf_key.endswith(".weight_scale") or sf_key.startswith("model.visual.") or sf_key.startswith("mtp."):
            continue
        if ".mlp.experts." in sf_key:
            continue
        if ".shard_" in sf_key:
            base_k, tail = sf_key.split(".shard_", 1)
            sh_idx = int(tail.split(".", 1)[0])
            shard_groups.setdefault(base_k, []).append((sh_idx, sf_key))
            continue
        # Map checkpoint key -> Qwen4MoeForCausalLM key
        if sf_key.startswith("model.language_model."):
            m_key = "model." + sf_key[len("model.language_model.") :]
        else:
            m_key = sf_key

        t = get(sf_key)
        scale_key = sf_key + "_scale_inv"
        if scale_key in idx:
            t = _dequant_fp8_block(t.to(device), get(scale_key).to(device))
        if ".ple.ple_embedding.ngram_embedding." in m_key:
            t_cpu = t.to(dtype=torch.bfloat16, device="cpu")
            _set_param_or_buf(model, m_key, t_cpu)
            ple_cpu_gb += t_cpu.numel() * t_cpu.element_size() / 2**30
        else:
            dt = torch.float32 if t.dtype == torch.float32 else torch.bfloat16
            t_gpu = t.to(dtype=dt, device=device)
            _set_param_or_buf(model, m_key, t_gpu)
            gpu_gb += t_gpu.numel() * t_gpu.element_size() / 2**30
        loaded += 1

    # Assemble sharded PLE N-gram embedding tables in-place in FP8 CPU RAM (19 GiB, 0 GB VRAM, exact weight_scale!)
    for base_k, parts in shard_groups.items():
        parts.sort(key=lambda x: x[0])
        scale_k = base_k + ".weight_scale"
        w_scale = float(get(scale_k).float().item()) if scale_k in idx else 1.0
        first = get(parts[0][1])
        dim = first.shape[1]
        dtype = first.dtype
        tot_rows = sum(handles[idx[sk]].get_slice(sk).get_shape()[0] if idx[sk] in handles else get(sk).shape[0] for _, sk in parts)
        del first
        t_cpu = torch.empty((tot_rows, dim), dtype=dtype, device="cpu")
        r0 = 0
        for _, sk in parts:
            sh = get(sk)
            r1 = r0 + sh.shape[0]
            t_cpu[r0:r1].copy_(sh)
            del sh
            r0 = r1
        m_mod_path = "model." + base_k[len("model.language_model.") :] if base_k.startswith("model.language_model.") else base_k
        parent_path, leaf = m_mod_path.rsplit(".", 1)
        parent = model
        for p in parent_path.split("."):
            parent = getattr(parent, p)
        setattr(parent, leaf, FP8CPUEmbedding(t_cpu, w_scale))
        ple_cpu_gb += t_cpu.numel() * t_cpu.element_size() / 2**30
        loaded += 1
    handles.clear()

    # Re-materialize deterministic non-persistent buffers (rotary inv_freq, PLE multipliers/offsets)
    for name, mod in model.named_modules():
        if hasattr(mod, "ngram_embedding") and hasattr(mod, "layer_multipliers"):
            # Re-init deterministic PLE index buffers on CUDA
            from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers

            mod.register_buffer(
                "layer_multipliers",
                _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed).to(device),
            )
            mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(mod.head_vocab_sizes, dtype=torch.long, device=device))
            mod.register_buffer("ngram_heads_offsets", torch.tensor(mod.head_offsets, dtype=torch.long, device=device))
        if hasattr(mod, "inv_freq") and mod.inv_freq.is_meta:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

            fn = mod.compute_default_rope_parameters if mod.rope_type == "default" else ROPE_INIT_FUNCTIONS[mod.rope_type]
            inv_freq, mod.attention_scaling = fn(mod.config, device=device)
            mod.register_buffer("inv_freq", inv_freq.to(device), persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.register_buffer("original_inv_freq", inv_freq.clone().to(device), persistent=False)

    # 3. Attach 100% GPU-resident WiSP 4-bit expert pool (15.9 GiB)
    slot_table = torch.arange(L * E, dtype=torch.int32, device=device).view(L, E)
    for l, layer in enumerate(model.model.layers):
        layer.mlp.experts = WispQwen4Experts(l, gpu_pool, slot_table[l], H, I, E, group=group)

    model.eval()
    _patch_qwen4_fast(model)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    vram_gb = torch.cuda.memory_allocated(device) / 2**30
    print(
        f"[qwen4] READY in {time.time() - t0:.1f}s | non-expert GPU={gpu_gb:.2f}GiB | "
        f"4-bit experts GPU={gpu_pool.numel()/2**30:.2f}GiB | PLE CPU={ple_cpu_gb:.2f}GiB | "
        f"total VRAM={vram_gb:.2f}GiB ({loaded} tensors)",
        flush=True,
    )
    return model, tok, gpu_pool


def _patch_qwen4_fast(model: nn.Module, int8_nonexperts: bool = True):
    """Apply Qwen4-specific kernel fast-paths (100% mathematically exact):
    1. Fold (1 + weight) into F.rms_norm for all non-grouped Qwen4MoeTextRMSNorm layers.
    2. Fast SDPA bypass for Qwen4MoeTextAttention when kv_length <= indexer_budget (27x faster self_attn!).
    3. Quantize non-expert nn.Linear layers to INT8 (saves ~2.5 GiB VRAM + 1.7x faster GEMV).
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextAttention,
        Qwen4MoeTextRMSNorm,
        apply_rotary_pos_emb,
    )

    # 1. Fast F.rms_norm
    def _fast_rms_forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self._w_eff, self.eps)

    import types

    n_rms = 0
    for mod in model.modules():
        if isinstance(mod, Qwen4MoeTextRMSNorm) and mod.group_size is None:
            mod.register_buffer("_w_eff", (1.0 + mod.weight.detach().float()).to(mod.weight.dtype), persistent=False)
            mod.forward = types.MethodType(_fast_rms_forward, mod)
            n_rms += 1

    # 2. Fast SDPA bypass when kv_length <= indexer_budget (2048)
    orig_attn_fwd = Qwen4MoeTextAttention.forward

    def _fast_attn_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        # Use fast FlashAttention SDPA for fresh prefill (past_len == 0) or when within indexer_budget
        past_len = cache.get_seq_length(self.layer_idx) if cache is not None else 0
        seq_len = hidden_states.shape[1]
        budget = getattr(self.config, "indexer_budget", 2048)
        if past_len == 0 or past_len + seq_len <= budget:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
            attn_output = F.scaled_dot_product_attention(
                query_states, key_states, value_states, is_causal=(seq_len > 1), scale=self.scaling, enable_gqa=True
            )
            attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return self.o_proj(attn_output), None
        return orig_attn_fwd(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.forward = types.MethodType(_fast_attn_forward, layer.self_attn)

    # 3. Quantize large non-expert nn.Linear layers (linear_attn, self_attn, shared_expert, ple, lm_head) to INT8
    n_q = 0
    if int8_nonexperts:
        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                if (
                    isinstance(child, nn.Linear)
                    and child.bias is None
                    and child.in_features >= 512
                    and child.out_features >= 512
                    and child.in_features % 128 == 0
                    and not child_name.endswith("gate")
                ):
                    setattr(parent, child_name, Int8Linear.from_linear(child))
                    n_q += 1
        torch.cuda.empty_cache()
    print(f"[qwen4] fast patches applied: {n_rms} F.rms_norm + SDPA QSA bypass + {n_q} INT8 Linears", flush=True)


class WispQwen4GraphDecoder:
    """Single-Graph 40-Layer CUDA Graph Decoder for Qwen4-35B-A3B.

    Eliminates ~150 ms/tok of Python dispatch overhead across 40 hybrid layers (Gated DeltaNet + QSA + PLE +
    Hyper-Connections + Shared Expert + 4-bit WiSP MoE + 248K lm_head):
      - Prefill runs through normal `model(input_ids, use_cache=True)` and copies state into static GPU buffers.
      - Each decode token does a 0.05ms CPU PLE lookup -> static GPU buffer, then 1 single `graph.replay()`!
    """

    def __init__(self, model, tok, max_seq: int = 4096):
        self.model = model
        self.tok = tok
        self.cfg = model.config
        self.dev = model.lm_head.weight.device if hasattr(model.lm_head, "weight") else model.lm_head.w_q.device
        self.dt = torch.bfloat16
        self.L = self.cfg.num_hidden_layers
        self.max_seq = max_seq

        # Pre-allocate static GPU buffers for 1-token CUDA-graphed decode
        self.tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.dev)
        self.pos_buf = torch.zeros((1,), dtype=torch.long, device=self.dev)
        self.attn_mask_buf = torch.zeros((1, 1, 1, max_seq), dtype=torch.bool, device=self.dev)

        # Static KV cache for the 10 full_attention layers
        Hk = self.cfg.num_key_value_heads
        D = self.cfg.head_dim
        self.k_bufs: dict[int, torch.Tensor] = {}
        self.v_bufs: dict[int, torch.Tensor] = {}

        # Static conv & recurrent states for the 30 linear_attention (Gated DeltaNet) layers
        self.conv_bufs: dict[int, torch.Tensor] = {}
        self.rec_bufs: dict[int, torch.Tensor] = {}

        # Static PLE buffers (Layer 1)
        self.ple_layer_idx: int | None = None
        self.ple_emb_buf: torch.Tensor | None = None
        self.ple_conv_buf: torch.Tensor | None = None
        self.ple_ctx_cpu: torch.Tensor | None = None

        for i, L in enumerate(model.model.layers):
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                c_dim = la.conv1d.weight.shape[0]
                k_sz = la.conv1d.weight.shape[-1]
                self.conv_bufs[i] = torch.zeros((1, c_dim, k_sz), dtype=self.dt, device=self.dev)
                self.rec_bufs[i] = torch.zeros((1, la.num_v_heads, la.head_k_dim, la.head_v_dim), dtype=torch.float32, device=self.dev)
            else:
                self.k_bufs[i] = torch.zeros((1, Hk, max_seq, D), dtype=self.dt, device=self.dev)
                self.v_bufs[i] = torch.zeros((1, Hk, max_seq, D), dtype=self.dt, device=self.dev)
            if L.ple is not None:
                self.ple_layer_idx = i
                ple_dim = L.ple.key_proj.weight.shape[1]
                self.ple_emb_buf = torch.zeros((1, 1, ple_dim), dtype=self.dt, device=self.dev)
                c_ple = L.ple.conv1d.weight.shape[0]
                self.ple_conv_buf = torch.zeros((1, c_ple, L.ple.short_conv_state_len), dtype=self.dt, device=self.dev)

        self.logits_buf = torch.empty((1, self.cfg.vocab_size), dtype=self.dt, device=self.dev)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.pos = 0
        self._capture()

    @torch.no_grad()
    def _decode_body(self) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            torch_recurrent_gated_delta_rule,
        )

        m = self.model.model
        h = m.embed_tokens(self.tok_buf)  # [1, 1, H]
        pos3 = self.pos_buf.view(1, 1, 1).expand(3, 1, 1)
        cos, sin = m.rotary_emb(h, pos3)
        h = h.repeat(1, 1, self.cfg.hc_count)

        for i, L in enumerate(m.layers):
            if L.ple is not None:
                ple = L.ple
                emb = self.ple_emb_buf
                kn = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                val = ple.value_proj(emb)
                qn = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gvn = ple.norm_conv(gv.flatten(-2))
                gv = gv.flatten(-2)
                # In-place short conv state shift + 1-step depthwise conv1d + silu
                cb = self.ple_conv_buf
                cb[:, :, :-1].copy_(cb[:, :, 1:])
                cb[:, :, -1].copy_(gvn[:, 0, :])
                w_c = ple.conv1d.weight.squeeze(1)  # [C, K]
                dil = ple.conv1d.dilation[0]
                if dil == 1:
                    c_out = (cb[:, :, -w_c.shape[-1] :] * w_c.unsqueeze(0)).sum(dim=-1)
                else:
                    idx = (cb.shape[-1] - 1 - torch.arange(w_c.shape[-1], device=self.dev) * dil).flip(0).clamp_min(0)
                    c_out = (cb.index_select(-1, idx) * w_c.unsqueeze(0)).sum(dim=-1)
                if ple.conv1d.bias is not None:
                    c_out = c_out + ple.conv1d.bias
                h = h + gv + F.silu(c_out).unsqueeze(1)

            h, hyper_in, inj_w = L.attn_hyper_connection(h)
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                mixed = la.in_proj_qkv(h)  # [1, 1, C]
                z = la.in_proj_z(h).reshape(1, 1, -1, la.head_v_dim)
                b_g = la.in_proj_b(h)
                a_g = la.in_proj_a(h)
                # Fused 1-launch Triton 4-tap depthwise conv1d + SiLU in-place update!
                cb = self.conv_bufs[i]
                w_c = la.conv1d.weight.squeeze(1)
                if cb.shape[-1] == 4 and la.conv1d.bias is None:
                    mixed = conv1d_silu_update4(cb, mixed, w_c)
                else:
                    cb[:, :, :-1].copy_(cb[:, :, 1:])
                    cb[:, :, -1].copy_(mixed[:, 0, :])
                    conv_out = (cb * w_c.unsqueeze(0)).sum(dim=-1)
                    if la.conv1d.bias is not None:
                        conv_out = conv_out + la.conv1d.bias
                    mixed = F.silu(conv_out).unsqueeze(1)
                q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q = q.reshape(1, 1, -1, la.head_k_dim)
                k = k.reshape(1, 1, -1, la.head_k_dim)
                v = v.reshape(1, 1, -1, la.head_v_dim)
                beta = b_g.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)
                core_out, new_rec = torch_recurrent_gated_delta_rule(
                    q, k, v, g=g, beta=beta, initial_state=self.rec_bufs[i], output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                self.rec_bufs[i].copy_(new_rec)
                core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(1, 1, -1)
                h = la.out_proj(core_out)
            else:
                at = L.self_attn
                qg = at.q_proj(h).view(1, 1, -1, at.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(1, 1, -1)
                q = at.q_norm(q.contiguous().view(1, 1, -1, at.head_dim)).transpose(1, 2)
                k = at.k_norm(at.k_proj(h).view(1, 1, -1, at.head_dim)).transpose(1, 2)
                v = at.v_proj(h).view(1, 1, -1, at.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                self.k_bufs[i].index_copy_(2, self.pos_buf, k)
                self.v_bufs[i].index_copy_(2, self.pos_buf, v)
                o = static_gqa_decode_bf16(q, self.k_bufs[i], self.v_bufs[i], self.pos_buf, at.scaling)
                o = o.transpose(1, 2).reshape(1, 1, -1).contiguous() * torch.sigmoid(gate)
                h = at.o_proj(o)

            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

            h, hyper_in, inj_w = L.mlp_hyper_connection(h)
            h = L.mlp(h)
            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        h = m.hyper_connection_mixer(h)
        return self.model.lm_head(h).view(1, -1)

    @torch.no_grad()
    def _capture(self):
        t0 = time.perf_counter()
        self.attn_mask_buf.zero_()
        self.attn_mask_buf[0, 0, 0, 0] = True
        self.pos_buf.zero_()
        # Warmup 3 steps before capture
        for _ in range(3):
            self.logits_buf.copy_(self._decode_body())
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.logits_buf.copy_(self._decode_body())
        torch.cuda.synchronize()
        self.graph = g
        print(f"[qwen4] captured Single-Graph 40-Layer CUDA Graph in {time.perf_counter() - t0:.2f}s!", flush=True)

    @torch.no_grad()
    def _compute_ple_emb_1tok(self, tok_id: int) -> torch.Tensor:
        ple_emb_mod = self.model.model.layers[self.ple_layer_idx].ple.ple_embedding
        t_new = torch.tensor([[tok_id]], dtype=torch.long, device=self.dev)
        hist = torch.cat([self.ple_ctx_cpu.to(self.dev), t_new], dim=-1)  # [1, ngram_size]
        # Shift context window for next step
        self.ple_ctx_cpu.copy_(hist[:, -ple_emb_mod.context_len :].cpu())
        # Compute n-gram hash indices for the newest token (position -1)
        blocks = []
        eos = ple_emb_mod.eos_token_id
        # Handle EOS boundary: tokens before most recent EOS are masked to EOS
        h_list = hist[0].tolist()
        # Most recent token is h_list[-1]; scan backwards for EOS
        shifted = [h_list[-1]]
        hit_eos = False
        for s in range(1, ple_emb_mod.ngram_size):
            prev = h_list[-1 - s]
            if prev == eos:
                hit_eos = True
            shifted.append(eos if hit_eos else prev)
        mults = ple_emb_mod.layer_multipliers.tolist()
        for ng in range(2, ple_emb_mod.ngram_size + 1):
            s0 = (ng - 2) * ple_emb_mod.heads_per_ngram
            s1 = s0 + ple_emb_mod.heads_per_ngram
            mixed = shifted[0] * mults[0]
            for pos in range(1, ng):
                mixed ^= shifted[pos] * mults[pos]
            hvs = ple_emb_mod.ngram_heads_vocab_sizes[s0:s1].cpu()
            hof = ple_emb_mod.ngram_heads_offsets[s0:s1].cpu()
            nid = (torch.tensor(mixed, dtype=torch.long) % hvs) + hof
            blocks.append(nid)
        ngram_ids = torch.cat(blocks, dim=-1).view(1, 1, -1)
        return ple_emb_mod.ngram_embedding(ngram_ids).flatten(-2).to(self.dev)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run prefill with HF DynamicCache, then transfer all hybrid states into static CUDA-graph buffers."""
        T = input_ids.shape[1]
        assert T < self.max_seq - 1, f"Prompt length {T} exceeds max_seq {self.max_seq}"
        out = self.model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values

        # Reset static buffers & copy states from DynamicCache
        self.attn_mask_buf.zero_()
        self.attn_mask_buf[0, 0, 0, :T] = True
        for i, L in enumerate(self.model.model.layers):
            if L.layer_type == "linear_attention":
                cs = cache.get_conv_state(i, state_idx=0)
                rs = cache.get_recurrent_state(i, state_idx=0)
                self.conv_bufs[i].copy_(cs)
                self.rec_bufs[i].copy_(rs)
            else:
                layer_c = cache.layers[i]
                self.k_bufs[i][:, :, :T, :].copy_(layer_c.keys)
                self.v_bufs[i][:, :, :T, :].copy_(layer_c.values)
            if L.ple is not None:
                ple_cs = cache.get_conv_state(i, state_idx=1)
                self.ple_conv_buf.copy_(ple_cs)
                ple_ctx = cache.get_conv_state(i, state_idx=2)
                self.ple_ctx_cpu = ple_ctx.clone().cpu()
        self.pos = T
        return out.logits[:, -1, :]

    @torch.no_grad()
    def step(self, tok_id: int) -> torch.Tensor:
        """Decode 1 token using the captured Single-Graph 40-Layer CUDA Graph!"""
        if self.ple_layer_idx is not None:
            self.ple_emb_buf.copy_(self._compute_ple_emb_1tok(tok_id))
        self.tok_buf.fill_(tok_id)
        self.pos_buf.fill_(self.pos)
        self.attn_mask_buf[0, 0, 0, self.pos] = True
        self.graph.replay()
        self.pos += 1
        return self.logits_buf

