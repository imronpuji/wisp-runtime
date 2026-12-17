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
import os
import time

import torch
import torch.nn as nn

from .kernels import moe_decode_q4_batched, moe_prefill_q4_grouped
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
        if N >= 32:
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
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    vram_gb = torch.cuda.memory_allocated(device) / 2**30
    print(
        f"[qwen4] READY in {time.time() - t0:.1f}s | non-expert GPU={gpu_gb:.2f}GiB | "
        f"4-bit experts GPU={gpu_pool.numel()/2**30:.2f}GiB | PLE CPU={ple_cpu_gb:.2f}GiB | "
        f"total VRAM={vram_gb:.2f}GiB ({loaded} tensors)",
        flush=True,
    )
    return model, tok, gpu_pool
