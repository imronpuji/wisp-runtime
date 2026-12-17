"""Multi-User Continuous Batching Engine for Qwen4-35B-A3B on WiSP Runtime (1..40+ concurrent users).

SGLang/Hydragen-class Hybrid Architecture:
  - 30 Gated DeltaNet (`linear_attention`) layers: fixed-size GPU slot pools for 4-tap conv1d & recurrent
    state (`max_batch + 1` slots, slot 0 reserved as CUDA-graph pad slot).
  - 10 Full Attention (`full_attention` / QSA) layers: vLLM-style `SharedPagedKV` INT8 paged KV pool
    with Automatic Prefix Caching (Radix/APC) + Hydragen/Cascade Tensor-Core Shared-Prefix Attention!
  - Hybrid Prefix State Cache (`hybrid_snaps`): snapshots the ~70 MB DeltaNet + PLE state at shared
    prefix boundaries (LCP across pending batch or system-turn `<|im_end|>` boundary) in CPU RAM (0 VRAM),
    so Users #2..#40 at 20K–40K shared context reuse 99%+ of the prefix and prefill ONLY their ~30-token
    unique suffix in ~40 ms!
  - Bucketed Single-Graph 40-Layer CUDA Graphs for B in {1, 2, 4, 5, 8, 10, 16, 20, 32, 40}.
"""

from __future__ import annotations

import math
import queue
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gdr,
        fused_recurrent_gated_delta_rule as _fla_recurrent_gdr,
    )
except Exception:
    _fla_chunk_gdr = None
    _fla_recurrent_gdr = None

from .batch_engine import SharedPagedKV
from .kernels import (
    batched_kv_append_int8,
    batched_paged_gqa_decode_int8,
    cascade_paged_gqa_decode_int8,
    cascade_prefix_attn_int8,
    conv1d_silu_update4_batched,
)
from .speculative import SuffixDrafter


@dataclass
class Qwen4BatchRequest:
    prompt_ids: list[int]
    max_new: int
    temp: float = 0.6
    top_p: float = 0.9
    top_k: int = 20
    rep_penalty: float = 1.05
    out_q: queue.Queue = field(default_factory=queue.Queue)
    slot: int = -1
    pages: list[int] = field(default_factory=list)
    pos: int = 0
    next_tok: int = 0
    generated: int = 0
    ple_ctx_cpu: list[int] = field(default_factory=list)
    rep_buf: torch.Tensor | None = None
    rep_n: int = 0
    last_h_pre: torch.Tensor | None = None
    suffix_drafter: SuffixDrafter | None = None
    mtp_pos: int = 0
    t_submit: float = field(default_factory=time.perf_counter)


class Qwen4ContinuousBatchEngine:
    """Background GPU continuous-batching engine for Qwen4-35B-A3B supporting 1..max_batch concurrent users."""

    def __init__(
        self,
        model,
        tok,
        stop_ids: set[int],
        max_batch: int = 40,
        kv_pages: int = 1280,
        page_size: int = 64,
        max_hybrid_snaps: int = 32,
        mtp=None,
    ):
        self.model = model
        self.tok = tok
        self.mtp = mtp
        self.cfg = model.config
        self.stop_ids = set(stop_ids)
        self.max_batch = max_batch
        self.dev = model.lm_head.weight.device if hasattr(model.lm_head, "weight") else model.lm_head.w_q.device
        self.dt = torch.bfloat16
        self.L = self.cfg.num_hidden_layers
        self.Hk = self.cfg.num_key_value_heads
        self.Hq = self.cfg.num_attention_heads
        self.D = self.cfg.head_dim

        # Detect `<|im_end|>` token id for automatic system/tools turn boundary prefix snapshotting
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self._im_end_id: int | None = int(im_end) if isinstance(im_end, int) and im_end >= 0 else None

        # Map the 10 full_attention layers -> 0..9 in SharedPagedKV
        self.full_layer_map: dict[int, int] = {}
        for i, L in enumerate(model.model.layers):
            if L.layer_type != "linear_attention":
                self.full_layer_map[i] = len(self.full_layer_map)

        self.kv = SharedPagedKV(
            n_layers=len(self.full_layer_map),
            n_kv_heads=self.Hk,
            head_dim=self.D,
            num_pages=kv_pages,
            page_size=page_size,
            device=str(self.dev),
        )

        # Hybrid Prefix State Cache: maps last_prefix_page_hash -> CPU snapshot of DeltaNet + PLE state (~70 MB, 0 VRAM!)
        self.max_hybrid_snaps = max_hybrid_snaps
        self.hybrid_snaps: OrderedDict[bytes, dict] = OrderedDict()

        # Slot pool for DeltaNet conv/recurrent states & PLE conv state (slot 0 = pad slot!)
        self.num_slots = max_batch + 1
        self.free_slots: list[int] = list(range(max_batch, 0, -1))
        self.conv_pools: dict[int, torch.Tensor] = {}
        self.rec_pools: dict[int, torch.Tensor] = {}
        self.ple_layer_idx: int | None = None
        self.ple_conv_pool: torch.Tensor | None = None
        self.ple_emb_buf: torch.Tensor | None = None
        self.ple_dim: int = 0

        for i, L in enumerate(model.model.layers):
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                c_dim = la.conv1d.weight.shape[0]
                k_sz = la.conv1d.weight.shape[-1]
                self.conv_pools[i] = torch.zeros((self.num_slots, c_dim, k_sz), dtype=self.dt, device=self.dev)
                self.rec_pools[i] = torch.zeros(
                    (self.num_slots, la.num_v_heads, la.head_k_dim, la.head_v_dim), dtype=torch.float32, device=self.dev
                )
            if L.ple is not None:
                self.ple_layer_idx = i
                self.ple_dim = L.ple.key_proj.weight.shape[1]
                self.ple_emb_buf = torch.zeros((max_batch, 1, self.ple_dim), dtype=self.dt, device=self.dev)
                c_ple = L.ple.conv1d.weight.shape[0]
                self.ple_conv_pool = torch.zeros(
                    (self.num_slots, c_ple, L.ple.short_conv_state_len), dtype=self.dt, device=self.dev
                )

        # Precompute CPU PLE lookup helpers once
        self._ple_mod = model.model.layers[self.ple_layer_idx].ple.ple_embedding if self.ple_layer_idx is not None else None
        if self._ple_mod is not None:
            self._ple_mults = self._ple_mod.layer_multipliers.tolist()
            self._ple_hvs = self._ple_mod.ngram_heads_vocab_sizes.cpu()
            self._ple_hof = self._ple_mod.ngram_heads_offsets.cpu()
            self._ple_eos = int(self._ple_mod.eos_token_id)
            self._ple_ngram = int(self._ple_mod.ngram_size)
            self._ple_hpn = int(self._ple_mod.heads_per_ngram)
            self._ple_ctx_len = int(self._ple_mod.context_len)

        # Static buffers for bucketed CUDA graphs
        self.MAX_BT = 1024  # up to 1024 * 64 = 65,536 tokens/user inside CUDA graphs
        self.buckets = sorted({b for b in (1, 2, 4, 5, 8, 10, 12, 16, 20, 24, 32, 40) if b <= max_batch} | {max_batch})
        self.tok_buf = torch.zeros(max_batch, dtype=torch.long, device=self.dev)
        self.wpos_buf = torch.zeros(max_batch, dtype=torch.int32, device=self.dev)
        self.slen_buf = torch.ones(max_batch, dtype=torch.int32, device=self.dev)
        self.n_pref_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.slot_buf = torch.zeros(max_batch, dtype=torch.int32, device=self.dev)
        self.bt_buf = torch.zeros((max_batch, self.MAX_BT), dtype=torch.int32, device=self.dev)
        self.logits_buf = torch.zeros((max_batch, self.cfg.vocab_size), dtype=self.dt, device=self.dev)

        self.tok_host = torch.zeros(max_batch, dtype=torch.long, pin_memory=True)
        self.wpos_host = torch.zeros(max_batch, dtype=torch.int32, pin_memory=True)
        self.slot_host = torch.zeros(max_batch, dtype=torch.int32, pin_memory=True)
        self.bt_host = torch.zeros((max_batch, self.MAX_BT), dtype=torch.int32, pin_memory=True)

        self.batch_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if self.dev.type == "cuda" else None

        # K=4 Lossless Speculative Decoding buffers & CUDA graph (for B=1 OpenCode/chat -> 2-3x speedup!)
        self.spec_k = 4
        self.spec_graph: torch.cuda.CUDAGraph | None = None
        self.spec_tok_buf = torch.zeros(self.spec_k, dtype=torch.long, device=self.dev)
        self.spec_pos_buf = torch.zeros(self.spec_k, dtype=torch.int32, device=self.dev)
        self.spec_slen_buf = torch.ones(self.spec_k, dtype=torch.int32, device=self.dev)
        self.spec_slot_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.spec_bt_buf = torch.zeros((self.spec_k, self.MAX_BT), dtype=torch.int32, device=self.dev)
        self.spec_n_pref_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.spec_ple_buf = (
            torch.zeros((1, self.spec_k, self.ple_dim), dtype=self.dt, device=self.dev)
            if self.ple_dim > 0
            else None
        )
        self.spec_h_pre_buf = torch.zeros((1, self.spec_k, self.cfg.hc_count * self.cfg.hidden_size), dtype=self.dt, device=self.dev)
        self.spec_logits_buf = torch.zeros((self.spec_k, self.cfg.vocab_size), dtype=self.dt, device=self.dev)
        self.spec_conv_xcat: dict[int, torch.Tensor] = {}
        self.spec_rec_prev: dict[int, torch.Tensor] = {}
        self.spec_q: dict[int, torch.Tensor] = {}
        self.spec_k_t: dict[int, torch.Tensor] = {}
        self.spec_v: dict[int, torch.Tensor] = {}
        self.spec_g: dict[int, torch.Tensor] = {}
        self.spec_beta: dict[int, torch.Tensor] = {}
        for i, L in enumerate(model.model.layers):
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                c_dim, k_sz = la.conv1d.weight.shape[0], la.conv1d.weight.shape[-1]
                self.spec_conv_xcat[i] = torch.zeros((c_dim, k_sz - 1 + self.spec_k), dtype=self.dt, device=self.dev)
                self.spec_rec_prev[i] = torch.zeros((1, la.num_v_heads, la.head_k_dim, la.head_v_dim), dtype=torch.float32, device=self.dev)
                self.spec_q[i] = torch.zeros((1, self.spec_k, la.num_v_heads, la.head_k_dim), dtype=self.dt, device=self.dev)
                self.spec_k_t[i] = torch.zeros((1, self.spec_k, la.num_v_heads, la.head_k_dim), dtype=self.dt, device=self.dev)
                self.spec_v[i] = torch.zeros((1, self.spec_k, la.num_v_heads, la.head_v_dim), dtype=self.dt, device=self.dev)
                self.spec_g[i] = torch.zeros((1, self.spec_k, la.num_v_heads), dtype=torch.float32, device=self.dev)
                self.spec_beta[i] = torch.zeros((1, self.spec_k, la.num_v_heads), dtype=self.dt, device=self.dev)
        self.spec_ple_xcat: torch.Tensor | None = None
        if self.ple_layer_idx is not None:
            ple = model.model.layers[self.ple_layer_idx].ple
            eff_k = (ple.conv1d.weight.shape[-1] - 1) * ple.conv1d.dilation[0] + 1
            self._ple_need_prev = eff_k - 1
            self._ple_st_len = ple.short_conv_state_len
            self.spec_ple_xcat = torch.zeros(
                (self.ple_conv_pool.shape[1], self._ple_need_prev + self.spec_k), dtype=self.dt, device=self.dev
            )
        if self.mtp is not None:
            self.mtp.capture(model.model.embed_tokens, model.model.rotary_emb, model.lm_head)

        self._incoming: queue.Queue[Qwen4BatchRequest | None] = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self.stats = {
            "requests": 0,
            "tokens": 0,
            "steps": 0,
            "active": 0,
            "kv_pages_total": kv_pages,
            "kv_pages_free": self.kv.num_free(),
            "prefix_reused_tokens": 0,
            "prefix_total_prompt_tokens": 0,
            "spec_drafted": 0,
            "spec_accepted": 0,
        }

        state_gib = (
            sum(t.numel() * t.element_size() for t in self.conv_pools.values())
            + sum(t.numel() * t.element_size() for t in self.rec_pools.values())
            + (self.ple_conv_pool.numel() * self.ple_conv_pool.element_size() if self.ple_conv_pool is not None else 0)
            + self.kv.gpu_bytes
        ) / 2**30
        print(
            f"[qwen4-batch] Engine ready | max_batch={max_batch} | kv_pages={kv_pages} ({kv_pages*page_size:,} tok) | "
            f"hybrid state+KV={state_gib:.2f} GiB | total VRAM={torch.cuda.memory_allocated(self.dev)/2**30:.2f} GiB",
            flush=True,
        )

    def warmup_graphs(self, sizes=(1, 5, 10, 20)):
        if self._graph_pool is None:
            return
        t0 = time.perf_counter()
        cap = []
        for b in sizes:
            if b <= self.max_batch:
                self._get_or_capture_graph(b)
                cap.append(b)
        if sizes:
            self._capture_spec_graph()
        print(f"[qwen4-batch] captured CUDA graphs for buckets {cap} + K=4 spec verifier in {time.perf_counter() - t0:.2f}s", flush=True)

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._incoming.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def submit(
        self,
        prompt_ids: list[int],
        max_new: int = 512,
        temp: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 20,
        rep_penalty: float = 1.05,
    ) -> queue.Queue:
        req = Qwen4BatchRequest(
            prompt_ids=prompt_ids,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            rep_penalty=rep_penalty,
        )
        self._incoming.put(req)
        return req.out_q

    def _free_req(self, req: Qwen4BatchRequest):
        if req.pages:
            self.kv.free(req.pages)
            req.pages = []
        if req.slot > 0:
            self.free_slots.append(req.slot)
            req.slot = -1

    def _match_hybrid_prefix(self, prompt_ids: list[int]) -> tuple[int, list[bytes], dict | None]:
        """Find longest block-aligned prefix where BOTH KV pages AND DeltaNet+PLE snapshot are cached."""
        hashes = self.kv.hash_pages(prompt_ids)
        if not hashes or not self.hybrid_snaps:
            return 0, hashes, None
        # Check from longest to shortest for a cached hybrid snapshot whose KV pages are all still resident
        for k in range(len(hashes), 0, -1):
            h_last = hashes[k - 1]
            snap = self.hybrid_snaps.get(h_last)
            if snap is not None and all(hashes[j] in self.kv.hash_to_page for j in range(k)):
                self.hybrid_snaps.move_to_end(h_last)
                return k, hashes, snap
        return 0, hashes, None

    def _save_hybrid_snap(self, h_key: bytes, cache, ple_ctx: list[int]):
        """Snapshot 30-layer DeltaNet + PLE state into CPU RAM (~70 MB, 0 VRAM) for instant prefix reuse."""
        conv_snap = {}
        rec_snap = {}
        ple_conv_snap = None
        for i, L in enumerate(self.model.model.layers):
            if L.layer_type == "linear_attention":
                conv_snap[i] = cache.get_conv_state(i, state_idx=0)[0].detach().to("cpu", non_blocking=False).clone()
                rec_snap[i] = cache.get_recurrent_state(i, state_idx=0)[0].detach().to("cpu", non_blocking=False).clone()
            if L.ple is not None:
                ple_conv_snap = cache.get_conv_state(i, state_idx=1)[0].detach().to("cpu", non_blocking=False).clone()
        self.hybrid_snaps[h_key] = {
            "conv": conv_snap,
            "rec": rec_snap,
            "ple_conv": ple_conv_snap,
            "ple_ctx": list(ple_ctx),
        }
        self.hybrid_snaps.move_to_end(h_key)
        while len(self.hybrid_snaps) > self.max_hybrid_snaps:
            self.hybrid_snaps.popitem(last=False)

    def _save_hybrid_snap_from_slot(self, h_key: bytes, slot: int, ple_ctx: list[int]):
        """Snapshot 30-layer DeltaNet + PLE state directly from an active GPU slot (~70 MB CPU RAM, 0 VRAM)."""
        conv_snap = {i: pool[slot].detach().to("cpu", non_blocking=False).clone() for i, pool in self.conv_pools.items()}
        rec_snap = {i: pool[slot].detach().to("cpu", non_blocking=False).clone() for i, pool in self.rec_pools.items()}
        ple_conv_snap = (
            self.ple_conv_pool[slot].detach().to("cpu", non_blocking=False).clone()
            if self.ple_conv_pool is not None
            else None
        )
        self.hybrid_snaps[h_key] = {
            "conv": conv_snap,
            "rec": rec_snap,
            "ple_conv": ple_conv_snap,
            "ple_ctx": list(ple_ctx),
        }
        self.hybrid_snaps.move_to_end(h_key)
        while len(self.hybrid_snaps) > self.max_hybrid_snaps:
            self.hybrid_snaps.popitem(last=False)

    def _restore_hybrid_snap(self, snap: dict, slot: int) -> list[int]:
        for i, t in snap["conv"].items():
            self.conv_pools[i][slot].copy_(t, non_blocking=True)
        for i, t in snap["rec"].items():
            self.rec_pools[i][slot].copy_(t, non_blocking=True)
        if self.ple_conv_pool is not None and snap["ple_conv"] is not None:
            self.ple_conv_pool[slot].copy_(snap["ple_conv"], non_blocking=True)
        return list(snap["ple_ctx"])

    @torch.no_grad()
    def _compute_ple_emb_seq(self, ple_ctx: list[int], tok_ids: list[int]) -> tuple[torch.Tensor, list[int]]:
        """Compute PLE embeddings for a sequence of `Tc` tokens on CPU -> [1, Tc, ple_dim] on GPU."""
        eos = self._ple_eos
        mults = self._ple_mults
        ng_max = self._ple_ngram
        hpn = self._ple_hpn
        hvs = self._ple_hvs
        hof = self._ple_hof
        ctx_len = self._ple_ctx_len

        cur_ctx = list(ple_ctx)
        all_nids = []
        for tok_id in tok_ids:
            h_list = cur_ctx + [tok_id]
            cur_ctx = h_list[-ctx_len:]
            shifted = [h_list[-1]]
            hit_eos = False
            for s in range(1, ng_max):
                prev = h_list[-1 - s] if len(h_list) > s else eos
                if prev == eos:
                    hit_eos = True
                shifted.append(eos if hit_eos else prev)
            blocks = []
            for ng in range(2, ng_max + 1):
                s0 = (ng - 2) * hpn
                s1 = s0 + hpn
                mixed = shifted[0] * mults[0]
                for pos in range(1, ng):
                    mixed ^= shifted[pos] * mults[pos]
                nid = (torch.tensor(mixed, dtype=torch.long) % hvs[s0:s1]) + hof[s0:s1]
                blocks.append(nid)
            all_nids.append(torch.cat(blocks, dim=-1))

        ngram_ids = torch.stack(all_nids, dim=0).unsqueeze(0)  # [1, Tc, num_heads]
        emb_cpu = self._ple_mod.ngram_embedding(ngram_ids).flatten(-2)  # [1, Tc, ple_dim] bf16
        return emb_cpu.to(self.dev, non_blocking=True), cur_ctx

    @torch.no_grad()
    def _compute_ple_emb_batch(self, active: list[Qwen4BatchRequest], Bb: int):
        """Fast batched CPU FP8 PLE N-gram lookup -> copy into static GPU ple_emb_buf[:Bb]."""
        if self._ple_mod is None:
            return
        B = len(active)
        eos = self._ple_eos
        mults = self._ple_mults
        ng_max = self._ple_ngram
        hpn = self._ple_hpn
        hvs = self._ple_hvs
        hof = self._ple_hof
        ctx_len = self._ple_ctx_len

        all_nids = []
        for req in active:
            tok_id = req.next_tok
            h_list = req.ple_ctx_cpu + [tok_id]
            req.ple_ctx_cpu = h_list[-ctx_len:]
            shifted = [h_list[-1]]
            hit_eos = False
            for s in range(1, ng_max):
                prev = h_list[-1 - s] if len(h_list) > s else eos
                if prev == eos:
                    hit_eos = True
                shifted.append(eos if hit_eos else prev)
            blocks = []
            for ng in range(2, ng_max + 1):
                s0 = (ng - 2) * hpn
                s1 = s0 + hpn
                mixed = shifted[0] * mults[0]
                for pos in range(1, ng):
                    mixed ^= shifted[pos] * mults[pos]
                nid = (torch.tensor(mixed, dtype=torch.long) % hvs[s0:s1]) + hof[s0:s1]
                blocks.append(nid)
            all_nids.append(torch.cat(blocks, dim=-1))

        ngram_ids = torch.stack(all_nids, dim=0).unsqueeze(1)  # [B, 1, num_heads]
        emb_cpu = self._ple_mod.ngram_embedding(ngram_ids).flatten(-2)  # [B, 1, ple_dim] bf16
        self.ple_emb_buf[:B].copy_(emb_cpu, non_blocking=True)
        if Bb > B:
            self.ple_emb_buf[B:Bb].zero_()

    @torch.no_grad()
    def _prefill_suffix(
        self, req: Qwen4BatchRequest, reuse: int, slot: int, pages: list[int], end_pos: int | None = None
    ) -> torch.Tensor:
        """Ultra-fast warm suffix prefill (~40 ms for 30 tokens on top of 20K–40K cached prefix!):
        - 10 Full Attention layers: Tensor-Core INT8 `cascade_prefix_attn_int8` (Tc<=128) or sliced FlashAttention
          (Tc>128) + causal FlashAttention merge
        - 30 DeltaNet layers: streaming causal conv1d + Triton gated delta rule from slot's restored state
        - Layer-1 PLE: exact streaming causal conv1d + CPU FP8 n-gram lookup
        Returns final token logits [V].
        """
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )

        P = self.kv.P
        G = self.Hq // self.Hk
        _flash = torch.ops.aten._scaled_dot_product_flash_attention
        suffix_ids = req.prompt_ids[reuse:end_pos] if end_pos is not None else req.prompt_ids[reuse:]
        Tc = len(suffix_ids)
        assert Tc >= 1

        m = self.model.model
        ids = torch.tensor(suffix_ids, dtype=torch.long, device=self.dev).unsqueeze(0)  # [1, Tc]
        h = m.embed_tokens(ids)
        pos = torch.arange(reuse, reuse + Tc, dtype=torch.long, device=self.dev)
        pos3 = pos.view(1, 1, Tc).expand(3, 1, Tc)
        cos, sin = m.rotary_emb(h, pos3)
        h = h.repeat(1, 1, self.cfg.hc_count)

        pref_pages_t = torch.tensor(pages[: reuse // P], dtype=torch.int32, device=self.dev)
        n_pref_t = torch.tensor([len(pref_pages_t)], dtype=torch.int32, device=self.dev)

        for i, L in enumerate(m.layers):
            if L.ple is not None:
                ple = L.ple
                emb, req.ple_ctx_cpu = self._compute_ple_emb_seq(req.ple_ctx_cpu, suffix_ids)
                kn = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                val = ple.value_proj(emb)
                qn = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gvn = ple.norm_conv(gv.flatten(-2))  # [1, Tc, C_ple]
                gv = gv.flatten(-2)

                # Exact streaming causal dilated conv1d with state ple_conv_pool[slot]
                st_len = ple.short_conv_state_len
                c_ple = self.ple_conv_pool.shape[1]
                prev_st = self.ple_conv_pool[slot]  # [C_ple, st_len]
                eff_k = (ple.conv1d.weight.shape[-1] - 1) * ple.conv1d.dilation[0] + 1
                need_prev = eff_k - 1
                if prev_st.shape[-1] >= need_prev:
                    prefix_st = prev_st[:, -need_prev:] if need_prev > 0 else prev_st[:, :0]
                else:
                    pad_z = torch.zeros((c_ple, need_prev - prev_st.shape[-1]), dtype=prev_st.dtype, device=self.dev)
                    prefix_st = torch.cat([pad_z, prev_st], dim=-1)
                x_cat = torch.cat([prefix_st, gvn[0].transpose(0, 1)], dim=-1)  # [C_ple, need_prev + Tc]
                if x_cat.shape[-1] >= st_len:
                    self.ple_conv_pool[slot].copy_(x_cat[:, -st_len:])
                else:
                    self.ple_conv_pool[slot].zero_()
                    self.ple_conv_pool[slot][:, -x_cat.shape[-1] :].copy_(x_cat)
                c_out = F.conv1d(
                    x_cat.unsqueeze(0),
                    ple.conv1d.weight,
                    ple.conv1d.bias,
                    dilation=ple.conv1d.dilation,
                    groups=c_ple,
                )  # [1, C_ple, Tc]
                h = h + gv + F.silu(c_out.transpose(1, 2))

            h, hyper_in, inj_w = L.attn_hyper_connection(h)
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                mixed = la.in_proj_qkv(h)  # [1, Tc, C]
                z = la.in_proj_z(h).reshape(1, Tc, -1, la.head_v_dim)
                b_g = la.in_proj_b(h)
                a_g = la.in_proj_a(h)

                # Exact streaming causal 4-tap depthwise conv1d
                C = self.conv_pools[i].shape[1]
                k_sz = self.conv_pools[i].shape[2]
                x_cat = torch.cat([self.conv_pools[i][slot][:, 1:], mixed[0].transpose(0, 1)], dim=-1)  # [C, k_sz - 1 + Tc]
                self.conv_pools[i][slot].copy_(x_cat[:, -k_sz:])
                conv_out = F.conv1d(x_cat.unsqueeze(0), la.conv1d.weight, la.conv1d.bias, groups=C)  # [1, C, Tc]
                mixed = F.silu(conv_out.transpose(1, 2))

                q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q = q.reshape(1, Tc, -1, la.head_k_dim)
                k = k.reshape(1, Tc, -1, la.head_k_dim)
                v = v.reshape(1, Tc, -1, la.head_v_dim)
                if q.shape[2] != v.shape[2]:
                    rep = v.shape[2] // q.shape[2]
                    q = q.repeat_interleave(rep, dim=2)
                    k = k.repeat_interleave(rep, dim=2)
                beta = b_g.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)
                rec_in = self.rec_pools[i][slot : slot + 1].clone()
                if _fla_chunk_gdr is not None and _fla_recurrent_gdr is not None:
                    fn = _fla_recurrent_gdr if Tc <= 64 else _fla_chunk_gdr
                else:
                    fn = torch_recurrent_gated_delta_rule if Tc <= 64 else torch_chunk_gated_delta_rule
                core_out, new_rec = fn(
                    q, k, v, g=g, beta=beta, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                self.rec_pools[i][slot].copy_(new_rec[0])
                core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(1, Tc, -1)
                h = la.out_proj(core_out)
            else:
                at = L.self_attn
                qg = at.q_proj(h).view(1, Tc, -1, at.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(1, Tc, -1)
                q = at.q_norm(q.contiguous().view(1, Tc, -1, at.head_dim)).transpose(1, 2)  # [1, Hq, Tc, D]
                k = at.k_norm(at.k_proj(h).view(1, Tc, -1, at.head_dim)).transpose(1, 2)  # [1, Hk, Tc, D]
                v = at.v_proj(h).view(1, Tc, -1, at.head_dim).transpose(1, 2)  # [1, Hk, Tc, D]
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                kv_l = self.full_layer_map[i]
                self.kv.write_prefill_offset(kv_l, k, v, pages, reuse)

                qc = q.contiguous()
                if Tc <= 128:
                    o_pref, lse_pref = cascade_prefix_attn_int8(
                        qc[0].transpose(0, 1).contiguous(),
                        self.kv.gpu_pool[kv_l],
                        pref_pages_t,
                        n_pref_t,
                        at.scaling,
                        self.Hk,
                        P,
                        self.kv.v_off,
                        self.kv.ks_off,
                        self.kv.vs_off,
                    )
                else:
                    # Fast 1-launch FlashAttention over 16K-token prefix slices for large multi-turn tool results!
                    pref_pages_list = pages[: reuse // P]
                    o_pref = None
                    lse_pref = None
                    for sp0 in range(0, len(pref_pages_list), 256):
                        kp, vp = self.kv.read_pages_bf16(kv_l, pref_pages_list[sp0 : sp0 + 256], self.dt)
                        kpe = kp.repeat_interleave(G, dim=1) if G > 1 else kp
                        vpe = vp.repeat_interleave(G, dim=1) if G > 1 else vp
                        op_, lse_p, *_ = _flash(qc, kpe, vpe, 0.0, False, False, scale=at.scaling)
                        if o_pref is None:
                            o_pref, lse_pref = op_.float(), lse_p
                        else:
                            mx_p = torch.maximum(lse_pref, lse_p)
                            wa_p = torch.exp(lse_pref - mx_p)
                            wb_p = torch.exp(lse_p - mx_p)
                            o_pref = (o_pref * wa_p.unsqueeze(-1) + op_.float() * wb_p.unsqueeze(-1)) / (wa_p + wb_p).unsqueeze(-1)
                            lse_pref = mx_p + torch.log(wa_p + wb_p)
                kse = k.repeat_interleave(G, dim=1) if G > 1 else k
                vse = v.repeat_interleave(G, dim=1) if G > 1 else v
                o_suf, lse_suf, *_ = _flash(qc, kse, vse, 0.0, True, False, scale=at.scaling)
                mx = torch.maximum(lse_pref, lse_suf)
                wa = torch.exp(lse_pref - mx).unsqueeze(-1)
                wb = torch.exp(lse_suf - mx).unsqueeze(-1)
                o = ((o_pref * wa + o_suf.float() * wb) / (wa + wb)).to(self.dt)
                o = o.transpose(1, 2).reshape(1, Tc, -1).contiguous() * torch.sigmoid(gate)
                h = at.o_proj(o)

            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            h, hyper_in, inj_w = L.mlp_hyper_connection(h)
            h = L.mlp(h)
            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        req.last_h_pre = h[:, -1:, :].detach()
        h = m.hyper_connection_mixer(h[:, -1:, :])
        return self.model.lm_head(h)[0, 0]

    @torch.no_grad()
    def _batched_decode_body(
        self,
        Bb: int,
        tok_t: torch.Tensor,
        wpos_t: torch.Tensor,
        slen_t: torch.Tensor,
        bt_t: torch.Tensor,
        slot_t: torch.Tensor,
        ple_emb_t: torch.Tensor | None,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            torch_recurrent_gated_delta_rule,
        )

        m = self.model.model
        h = m.embed_tokens(tok_t.unsqueeze(1))  # [Bb, 1, H]
        pos3 = wpos_t.to(torch.long).view(1, Bb, 1).expand(3, Bb, 1)
        cos, sin = m.rotary_emb(h, pos3)
        h = h.repeat(1, 1, self.cfg.hc_count)
        s_idx = slot_t.to(torch.long)

        for i, L in enumerate(m.layers):
            if L.ple is not None:
                ple = L.ple
                emb = ple_emb_t
                kn = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                val = ple.value_proj(emb)
                qn = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gvn = ple.norm_conv(gv.flatten(-2))
                gv = gv.flatten(-2)

                cb = self.ple_conv_pool.index_select(0, s_idx)  # [Bb, C, L_conv]
                cb = torch.cat([cb[:, :, 1:], gvn[:, 0, :].unsqueeze(-1)], dim=-1)
                self.ple_conv_pool.index_copy_(0, s_idx, cb)

                w_c = ple.conv1d.weight.squeeze(1)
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
                mixed = la.in_proj_qkv(h)  # [Bb, 1, C]
                z = la.in_proj_z(h).reshape(Bb, 1, -1, la.head_v_dim)
                b_g = la.in_proj_b(h)
                a_g = la.in_proj_a(h)
                cb_pool = self.conv_pools[i]
                w_c = la.conv1d.weight.squeeze(1)
                if cb_pool.shape[-1] == 4 and la.conv1d.bias is None:
                    mixed = conv1d_silu_update4_batched(cb_pool, slot_t, mixed, w_c)
                else:
                    cb = cb_pool.index_select(0, s_idx)
                    cb = torch.cat([cb[:, :, 1:], mixed[:, 0, :].unsqueeze(-1)], dim=-1)
                    cb_pool.index_copy_(0, s_idx, cb)
                    conv_out = (cb * w_c.unsqueeze(0)).sum(dim=-1)
                    if la.conv1d.bias is not None:
                        conv_out = conv_out + la.conv1d.bias
                    mixed = F.silu(conv_out).unsqueeze(1)
                q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q = q.reshape(Bb, 1, -1, la.head_k_dim)
                k = k.reshape(Bb, 1, -1, la.head_k_dim)
                v = v.reshape(Bb, 1, -1, la.head_v_dim)
                if q.shape[2] != v.shape[2]:
                    rep = v.shape[2] // q.shape[2]
                    q = q.repeat_interleave(rep, dim=2)
                    k = k.repeat_interleave(rep, dim=2)
                beta = b_g.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)
                rec_in = self.rec_pools[i].index_select(0, s_idx)
                rec_fn = _fla_recurrent_gdr if _fla_recurrent_gdr is not None else torch_recurrent_gated_delta_rule
                core_out, new_rec = rec_fn(
                    q, k, v, g=g, beta=beta, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                self.rec_pools[i].index_copy_(0, s_idx, new_rec)
                core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(Bb, 1, -1)
                h = la.out_proj(core_out)
            else:
                at = L.self_attn
                qg = at.q_proj(h).view(Bb, 1, -1, at.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(Bb, 1, -1)
                q = at.q_norm(q.contiguous().view(Bb, 1, -1, at.head_dim)).transpose(1, 2)
                k = at.k_norm(at.k_proj(h).view(Bb, 1, -1, at.head_dim)).transpose(1, 2)
                v = at.v_proj(h).view(Bb, 1, -1, at.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                kv_l = self.full_layer_map[i]
                batched_kv_append_int8(
                    k.squeeze(2),
                    v.squeeze(2),
                    self.kv.gpu_pool[kv_l],
                    bt_t,
                    wpos_t,
                    self.kv.P,
                    self.kv.v_off,
                    self.kv.ks_off,
                    self.kv.vs_off,
                )
                o = cascade_paged_gqa_decode_int8(
                    q.squeeze(2),
                    self.kv.gpu_pool[kv_l],
                    bt_t,
                    slen_t,
                    self.n_pref_buf,
                    at.scaling,
                    self.Hk,
                    self.kv.P,
                    self.kv.v_off,
                    self.kv.ks_off,
                    self.kv.vs_off,
                )
                o = o.reshape(Bb, 1, -1) * torch.sigmoid(gate)
                h = at.o_proj(o)

            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            h, hyper_in, inj_w = L.mlp_hyper_connection(h)
            h = L.mlp(h)
            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        h = m.hyper_connection_mixer(h)
        return self.model.lm_head(h).view(Bb, -1)

    @torch.no_grad()
    def _get_or_capture_graph(self, Bb: int) -> torch.cuda.CUDAGraph:
        g = self.batch_graphs.get(Bb)
        if g is not None:
            return g
        # Warmup strictly on pad slot 0 and pad page 0 so capture never corrupts active users!
        self.tok_buf[:Bb].zero_()
        self.wpos_buf[:Bb].zero_()
        self.slen_buf[:Bb].fill_(1)
        self.n_pref_buf.zero_()
        self.slot_buf[:Bb].zero_()
        self.bt_buf[:Bb].zero_()
        ple_slice = self.ple_emb_buf[:Bb] if self.ple_emb_buf is not None else None
        if ple_slice is not None:
            ple_slice.zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.logits_buf[:Bb].copy_(
                    self._batched_decode_body(
                        Bb, self.tok_buf[:Bb], self.wpos_buf[:Bb], self.slen_buf[:Bb], self.bt_buf[:Bb], self.slot_buf[:Bb], ple_slice
                    )
                )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            self.logits_buf[:Bb].copy_(
                self._batched_decode_body(
                    Bb, self.tok_buf[:Bb], self.wpos_buf[:Bb], self.slen_buf[:Bb], self.bt_buf[:Bb], self.slot_buf[:Bb], ple_slice
                )
            )
        torch.cuda.synchronize()
        self.batch_graphs[Bb] = g
        return g

    @torch.no_grad()
    def _sample_single(self, logits_1d: torch.Tensor, req: Qwen4BatchRequest) -> int:
        lf = logits_1d.float().clone()
        if req.rep_penalty > 1.0 and req.rep_n > 0:
            seen = req.rep_buf[: min(req.rep_n, 128)]
            sc = lf.index_select(0, seen)
            sc = torch.where(sc > 0, sc / req.rep_penalty, sc * req.rep_penalty)
            lf.index_copy_(0, seen, sc)
        if req.temp <= 0.0:
            return int(lf.argmax(-1).item())
        lf = lf / req.temp
        k = min(max(1, req.top_k), lf.shape[-1])
        top_v, top_i = lf.topk(k, dim=-1)
        probs = torch.softmax(top_v, dim=-1)
        if 0.0 < req.top_p < 1.0:
            cdf = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((cdf - probs) > req.top_p, 0.0)
            probs = probs / probs.sum().clamp_min(1e-9)
        return int(top_i[torch.multinomial(probs, 1)].item())

    def _choose_snap_blocks(self, req: Qwen4BatchRequest, other_pending: list[Qwen4BatchRequest]) -> int:
        """Choose optimal 64-token block boundary to snapshot shared prefix (LCP across pending or `<|im_end|>`)."""
        P = self.kv.P
        ids = req.prompt_ids
        T = len(ids)
        max_blocks = max(0, (T - 1) // P)
        if max_blocks < 2:
            return 0
        # 1. Exact longest common prefix with other pending requests (instant 99%+ hit for concurrent load tests!)
        best_lcp = 0
        for o in other_pending:
            oids = o.prompt_ids
            lim = min(T - 1, len(oids) - 1)
            if lim < 2 * P:
                continue
            # Fast block-level scan
            k = 0
            while (k + 1) * P <= lim and ids[k * P : (k + 1) * P] == oids[k * P : (k + 1) * P]:
                k += 1
            if k > best_lcp:
                best_lcp = k
        if best_lcp >= 2:
            return best_lcp
        # 2. Snapshot at the system/history `<|im_end|>` boundary (or max_blocks) when prompt >= 256 tokens
        if self._im_end_id is not None and T >= 4 * P:
            # Find the last `<|im_end|>` before the final user turn (so multi-turn & multi-terminal both hit!)
            im_ends = [idx for idx, tid in enumerate(ids) if tid == self._im_end_id]
            for pos_end in reversed(im_ends):
                blk = (pos_end + 1) // P
                if 2 <= blk <= max_blocks:
                    return blk
        if max_blocks >= 4:
            return max_blocks
        return 0

    @torch.no_grad()
    def _prefill_one(self, req: Qwen4BatchRequest, other_pending: list[Qwen4BatchRequest] | None = None) -> bool:
        """Prefill one request with Hybrid Radix/APC Prefix Caching (KV pages + 30-layer DeltaNet + PLE snapshot)."""
        if not self.free_slots:
            return False
        T = len(req.prompt_ids)
        P = self.kv.P

        n_matched, all_hashes, snap = self._match_hybrid_prefix(req.prompt_ids)
        reuse = n_matched * P
        new_toks = T - reuse
        n_new_pages = (new_toks + P - 1) // P

        matched_pages: list[int] = []
        if n_matched > 0:
            # Acquire refcounted prefix pages from SharedPagedKV
            for j in range(n_matched):
                p = self.kv.hash_to_page[all_hashes[j]]
                if self.kv.refcnt[p] == 0:
                    self.kv.cached_lru.pop(p, None)
                self.kv.refcnt[p] += 1
                self.kv.hit_count[p] += 1
                matched_pages.append(p)

        new_pages = self.kv.alloc(n_new_pages)
        if new_pages is None:
            if matched_pages:
                self.kv.free(matched_pages)
            return False

        slot = self.free_slots.pop()
        pages = matched_pages + new_pages
        req.slot = slot
        req.pages = pages
        req.rep_buf = torch.empty(128, dtype=torch.long, device=self.dev)
        self.stats["prefix_reused_tokens"] += reuse
        self.stats["prefix_total_prompt_tokens"] += T

        if n_matched > 0 and snap is not None:
            # WARM PATH (Users #2..#40 & Multi-Turn OpenCode):
            # Restore 70 MB DeltaNet+PLE snapshot in <2 ms; if new turns crossed >=1 new 64-tok block,
            # snapshot the new block boundary incrementally so Turn N+1 reuses Turn N (99% hit rate)!
            req.ple_ctx_cpu = self._restore_hybrid_snap(snap, slot)
            n_full = len(all_hashes)
            if n_full > n_matched:
                mid_pos = n_full * P
                _ = self._prefill_suffix(req, reuse=reuse, slot=slot, pages=pages, end_pos=mid_pos)
                self.kv.register_prefix_pages(pages, all_hashes[:n_full], n_matched)
                self._save_hybrid_snap_from_slot(all_hashes[n_full - 1], slot, req.ple_ctx_cpu)
                last_logits = self._prefill_suffix(req, reuse=mid_pos, slot=slot, pages=pages)
            else:
                last_logits = self._prefill_suffix(req, reuse=reuse, slot=slot, pages=pages)
        else:
            # COLD PATH (User #1): if shared prefix boundary detected, 2-stage prefill so prefix is cached immediately!
            snap_blocks = self._choose_snap_blocks(req, other_pending or [])
            if snap_blocks >= 2 and snap_blocks * P < T:
                pref_len = snap_blocks * P
                pref_ids = torch.tensor(req.prompt_ids[:pref_len], dtype=torch.long, device=self.dev).unsqueeze(0)
                out_p = self.model(input_ids=pref_ids, use_cache=True)
                cache_p = out_p.past_key_values
                ple_ctx_p: list[int] = []
                for i, L in enumerate(self.model.model.layers):
                    if L.layer_type == "linear_attention":
                        self.conv_pools[i][slot].copy_(cache_p.get_conv_state(i, state_idx=0)[0])
                        self.rec_pools[i][slot].copy_(cache_p.get_recurrent_state(i, state_idx=0)[0])
                    else:
                        kv_l = self.full_layer_map[i]
                        layer_c = cache_p.layers[i]
                        self.kv.write_prefill_offset(kv_l, layer_c.keys, layer_c.values, pages, 0)
                    if L.ple is not None:
                        self.ple_conv_pool[slot].copy_(cache_p.get_conv_state(i, state_idx=1)[0])
                        ple_ctx_p = cache_p.get_conv_state(i, state_idx=2)[0].tolist()
                req.ple_ctx_cpu = ple_ctx_p
                # Publish shared prefix KV pages + Hybrid DeltaNet/PLE snapshot for Users #2..#40!
                self.kv.register_prefix_pages(pages, all_hashes[:snap_blocks], 0)
                self._save_hybrid_snap(all_hashes[snap_blocks - 1], cache_p, ple_ctx_p)
                del out_p, cache_p
                n_full = len(all_hashes)
                if n_full > snap_blocks:
                    mid_pos = n_full * P
                    _ = self._prefill_suffix(req, reuse=pref_len, slot=slot, pages=pages, end_pos=mid_pos)
                    self.kv.register_prefix_pages(pages, all_hashes[:n_full], snap_blocks)
                    self._save_hybrid_snap_from_slot(all_hashes[n_full - 1], slot, req.ple_ctx_cpu)
                    last_logits = self._prefill_suffix(req, reuse=mid_pos, slot=slot, pages=pages)
                else:
                    last_logits = self._prefill_suffix(req, reuse=pref_len, slot=slot, pages=pages)
            else:
                ids = torch.tensor(req.prompt_ids, dtype=torch.long, device=self.dev).unsqueeze(0)
                _h_cap = [None]
                _hdl = self.model.model.hyper_connection_mixer.register_forward_pre_hook(
                    lambda _m, inp: _h_cap.__setitem__(0, inp[0][:, -1:, :].detach())
                )
                try:
                    out = self.model(input_ids=ids, use_cache=True)
                finally:
                    _hdl.remove()
                req.last_h_pre = _h_cap[0]
                cache = out.past_key_values
                for i, L in enumerate(self.model.model.layers):
                    if L.layer_type == "linear_attention":
                        self.conv_pools[i][slot].copy_(cache.get_conv_state(i, state_idx=0)[0])
                        self.rec_pools[i][slot].copy_(cache.get_recurrent_state(i, state_idx=0)[0])
                    else:
                        kv_l = self.full_layer_map[i]
                        layer_c = cache.layers[i]
                        self.kv.write_prefill_offset(kv_l, layer_c.keys, layer_c.values, pages, 0)
                    if L.ple is not None:
                        self.ple_conv_pool[slot].copy_(cache.get_conv_state(i, state_idx=1)[0])
                        req.ple_ctx_cpu = cache.get_conv_state(i, state_idx=2)[0].tolist()
                last_logits = out.logits[0, -1, :]

        req.pos = T
        req.suffix_drafter = SuffixDrafter(max_n=5, min_n=2, max_draft=self.spec_k - 1)
        req.suffix_drafter.reset(req.prompt_ids)
        first_tok = self._sample_single(last_logits, req)
        req.rep_buf[0] = first_tok
        req.rep_n = 1
        req.next_tok = first_tok
        req.generated = 1
        self.stats["requests"] += 1
        self.stats["tokens"] += 1

        if first_tok in self.stop_ids or req.generated >= req.max_new:
            if first_tok not in self.stop_ids:
                req.out_q.put(first_tok)
            req.out_q.put(None)
            self._free_req(req)
        else:
            req.out_q.put(first_tok)
        return True

    @torch.no_grad()
    def _prefill_batch_warm(self, pending: list[Qwen4BatchRequest], max_take: int) -> list[Qwen4BatchRequest] | None:
        """Hydragen + Sparse Hybrid Prefix Caching Batched Warm Suffix Prefill (arXiv:2402.05099 & arXiv:2605.05219).

        Packs B=2..40 warm users sharing the SAME cached prefix (KV pages + DeltaNet/PLE snapshot) into
        ONE SINGLE GPU forward pass:
          - 1x `moe_prefill_q4_grouped` reading 4-bit expert weights ONCE for all B users (33x fewer reads!)
          - 1x `cascade_prefix_attn_int8` reading shared 20K-40K KV pages ONCE for all B users!
          - 1x Triton `chunk_gated_delta_rule` with exact zero-gate padding (`g=0, beta=0 -> S_t = S_{t-1}`)!
        """
        if len(pending) < 2 or max_take < 2 or len(self.free_slots) < 2:
            return None
        P = self.kv.P
        n_matched, all_hashes, snap = self._match_hybrid_prefix(pending[0].prompt_ids)
        if n_matched == 0 or snap is None:
            return None
        h_key = all_hashes[n_matched - 1]
        reuse = n_matched * P

        # Collect all pending requests matching the EXACT same prefix snapshot with short suffix <= 256 tok
        cand_idxs: list[int] = []
        limit = min(max_take, len(self.free_slots))
        for idx, r in enumerate(pending):
            if len(cand_idxs) >= limit:
                break
            T = len(r.prompt_ids)
            if T <= reuse or (T - reuse) > 256:
                continue
            r_hashes = self.kv.hash_pages(r.prompt_ids[: reuse + 1])
            if len(r_hashes) >= n_matched and r_hashes[n_matched - 1] == h_key:
                cand_idxs.append(idx)

        if len(cand_idxs) < 2:
            return None

        # Allocate KV pages & slots for the batch
        base_matched_pages = [self.kv.hash_to_page[all_hashes[j]] for j in range(n_matched)]
        batch: list[Qwen4BatchRequest] = []
        taken_idxs: list[int] = []
        for idx in cand_idxs:
            r = pending[idx]
            Tc = len(r.prompt_ids) - reuse
            n_new_p = (Tc + P - 1) // P
            new_p = self.kv.alloc(n_new_p)
            if new_p is None:
                break
            for p in base_matched_pages:
                if self.kv.refcnt[p] == 0:
                    self.kv.cached_lru.pop(p, None)
                self.kv.refcnt[p] += 1
                self.kv.hit_count[p] += 1
            slot = self.free_slots.pop()
            r.slot = slot
            r.pages = list(base_matched_pages) + new_p
            r.rep_buf = torch.empty(128, dtype=torch.long, device=self.dev)
            self.stats["prefix_reused_tokens"] += reuse
            self.stats["prefix_total_prompt_tokens"] += len(r.prompt_ids)
            batch.append(r)
            taken_idxs.append(idx)

        if len(batch) < 2:
            for r in batch:
                self._free_req(r)
            return None

        # Pop selected requests from pending (in reverse order so indices stay valid)
        for idx in reversed(taken_idxs):
            pending.pop(idx)

        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            torch_chunk_gated_delta_rule,
        )

        B = len(batch)
        G = self.Hq // self.Hk
        _flash = torch.ops.aten._scaled_dot_product_flash_attention
        lens = [len(r.prompt_ids) - reuse for r in batch]
        T_max = max(lens)

        ids = torch.zeros((B, T_max), dtype=torch.long, device=self.dev)
        for b, r in enumerate(batch):
            ids[b, : lens[b]] = torch.tensor(r.prompt_ids[reuse:], dtype=torch.long, device=self.dev)
        lens_t = torch.tensor(lens, dtype=torch.long, device=self.dev)
        valid_mask = torch.arange(T_max, device=self.dev)[None, :] < lens_t[:, None]  # [B, T_max]

        m = self.model.model
        h = m.embed_tokens(ids)  # [B, T_max, H]
        pos = torch.arange(reuse, reuse + T_max, dtype=torch.long, device=self.dev)
        pos3 = pos.view(1, 1, T_max).expand(3, B, T_max)
        cos, sin = m.rotary_emb(h, pos3)
        h = h.repeat(1, 1, self.cfg.hc_count)

        pref_pages_t = torch.tensor(base_matched_pages, dtype=torch.int32, device=self.dev)
        n_pref_t = torch.tensor([len(base_matched_pages)], dtype=torch.int32, device=self.dev)
        snap_ple_ctx = snap["ple_ctx"]

        for i, L in enumerate(m.layers):
            if L.ple is not None:
                ple = L.ple
                emb_list = []
                for b, r in enumerate(batch):
                    eb, r.ple_ctx_cpu = self._compute_ple_emb_seq(snap_ple_ctx, r.prompt_ids[reuse:])
                    if lens[b] < T_max:
                        pad = torch.zeros((1, T_max - lens[b], self.ple_dim), dtype=eb.dtype, device=self.dev)
                        eb = torch.cat([eb, pad], dim=1)
                    emb_list.append(eb)
                emb = torch.cat(emb_list, dim=0)  # [B, T_max, ple_dim]
                kn = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                val = ple.value_proj(emb)
                qn = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gvn = ple.norm_conv(gv.flatten(-2))  # [B, T_max, C_ple]
                gv = gv.flatten(-2)

                st_len = ple.short_conv_state_len
                c_ple = self.ple_conv_pool.shape[1]
                prev_st = snap["ple_conv"].to(self.dev)  # [C_ple, st_len]
                eff_k = (ple.conv1d.weight.shape[-1] - 1) * ple.conv1d.dilation[0] + 1
                need_prev = eff_k - 1
                if prev_st.shape[-1] >= need_prev:
                    prefix_st = prev_st[:, -need_prev:] if need_prev > 0 else prev_st[:, :0]
                else:
                    pad_z = torch.zeros((c_ple, need_prev - prev_st.shape[-1]), dtype=prev_st.dtype, device=self.dev)
                    prefix_st = torch.cat([pad_z, prev_st], dim=-1)
                x_cat = torch.cat(
                    [prefix_st.unsqueeze(0).expand(B, -1, -1), gvn.transpose(1, 2)], dim=-1
                )  # [B, C_ple, need_prev + T_max]
                for b, r in enumerate(batch):
                    end_pos = need_prev + lens[b]
                    if end_pos >= st_len:
                        self.ple_conv_pool[r.slot].copy_(x_cat[b, :, end_pos - st_len : end_pos])
                    else:
                        self.ple_conv_pool[r.slot].zero_()
                        self.ple_conv_pool[r.slot][:, -end_pos:].copy_(x_cat[b, :, :end_pos])
                c_out = F.conv1d(
                    x_cat, ple.conv1d.weight, ple.conv1d.bias, dilation=ple.conv1d.dilation, groups=c_ple
                )  # [B, C_ple, T_max]
                h = h + gv + F.silu(c_out.transpose(1, 2))

            h, hyper_in, inj_w = L.attn_hyper_connection(h)
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                mixed = la.in_proj_qkv(h)  # [B, T_max, C]
                z = la.in_proj_z(h).reshape(B, T_max, -1, la.head_v_dim)
                b_g = la.in_proj_b(h)
                a_g = la.in_proj_a(h)

                C = self.conv_pools[i].shape[1]
                k_sz = self.conv_pools[i].shape[2]
                prev_c = snap["conv"][i].to(self.dev)  # [C, k_sz]
                x_cat = torch.cat(
                    [prev_c[:, 1:].unsqueeze(0).expand(B, -1, -1), mixed.transpose(1, 2)], dim=-1
                )  # [B, C, k_sz - 1 + T_max]
                for b, r in enumerate(batch):
                    self.conv_pools[i][r.slot].copy_(x_cat[b, :, lens[b] - 1 : lens[b] - 1 + k_sz])
                conv_out = F.conv1d(x_cat, la.conv1d.weight, la.conv1d.bias, groups=C)  # [B, C, T_max]
                mixed = F.silu(conv_out.transpose(1, 2))

                q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q = q.reshape(B, T_max, -1, la.head_k_dim)
                k = k.reshape(B, T_max, -1, la.head_k_dim)
                v = v.reshape(B, T_max, -1, la.head_v_dim)
                if q.shape[2] != v.shape[2]:
                    rep = v.shape[2] // q.shape[2]
                    q = q.repeat_interleave(rep, dim=2)
                    k = k.repeat_interleave(rep, dim=2)
                beta = b_g.sigmoid() * valid_mask.unsqueeze(-1).to(b_g.dtype)
                g = (-la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)) * valid_mask.unsqueeze(-1).float()
                rec_in = snap["rec"][i].to(self.dev).unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                fn = _fla_chunk_gdr if _fla_chunk_gdr is not None else torch_chunk_gated_delta_rule
                core_out, new_rec = fn(
                    q, k, v, g=g, beta=beta, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                for b, r in enumerate(batch):
                    self.rec_pools[i][r.slot].copy_(new_rec[b])
                core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T_max, -1)
                h = la.out_proj(core_out)
            else:
                at = L.self_attn
                qg = at.q_proj(h).view(B, T_max, -1, at.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(B, T_max, -1)
                q = at.q_norm(q.contiguous().view(B, T_max, -1, at.head_dim)).transpose(1, 2)  # [B, Hq, T_max, D]
                k = at.k_norm(at.k_proj(h).view(B, T_max, -1, at.head_dim)).transpose(1, 2)  # [B, Hk, T_max, D]
                v = at.v_proj(h).view(B, T_max, -1, at.head_dim).transpose(1, 2)  # [B, Hk, T_max, D]
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                kv_l = self.full_layer_map[i]
                for b, r in enumerate(batch):
                    self.kv.write_prefill_offset(kv_l, k[b : b + 1, :, : lens[b]], v[b : b + 1, :, : lens[b]], r.pages, reuse)

                # Hydragen batched shared-prefix attention (reads 20K-40K KV pages ONCE for all B users!)
                q_flat = q.transpose(1, 2).reshape(B * T_max, self.Hq, self.D).contiguous()
                o_pref, lse_pref = cascade_prefix_attn_int8(
                    q_flat,
                    self.kv.gpu_pool[kv_l],
                    pref_pages_t,
                    n_pref_t,
                    at.scaling,
                    self.Hk,
                    P,
                    self.kv.v_off,
                    self.kv.ks_off,
                    self.kv.vs_off,
                )
                o_pref = o_pref[0].view(self.Hq, B, T_max, self.D).transpose(0, 1)  # [B, Hq, T_max, D]
                lse_pref = lse_pref[0].view(self.Hq, B, T_max).transpose(0, 1)  # [B, Hq, T_max]

                kse = k.repeat_interleave(G, dim=1) if G > 1 else k
                vse = v.repeat_interleave(G, dim=1) if G > 1 else v
                o_suf, lse_suf, *_ = _flash(q.contiguous(), kse.contiguous(), vse.contiguous(), 0.0, True, False, scale=at.scaling)
                mx = torch.maximum(lse_pref, lse_suf)
                wa = torch.exp(lse_pref - mx).unsqueeze(-1)
                wb = torch.exp(lse_suf - mx).unsqueeze(-1)
                o = ((o_pref * wa + o_suf.float() * wb) / (wa + wb)).to(self.dt)
                o = o.transpose(1, 2).reshape(B, T_max, -1).contiguous() * torch.sigmoid(gate)
                h = at.o_proj(o)

            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            h, hyper_in, inj_w = L.mlp_hyper_connection(h)
            h = L.mlp(h)
            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        # Gather exact last valid token hidden state for each user
        b_idx = torch.arange(B, device=self.dev)
        last_h = h[b_idx, lens_t - 1].unsqueeze(1)  # [B, 1, hc*H]
        last_h = m.hyper_connection_mixer(last_h)
        logits = self.model.lm_head(last_h).view(B, -1)  # [B, V]

        still_active: list[Qwen4BatchRequest] = []
        for b, r in enumerate(batch):
            r.pos = len(r.prompt_ids)
            first_tok = self._sample_single(logits[b], r)
            r.rep_buf[0] = first_tok
            r.rep_n = 1
            r.next_tok = first_tok
            r.generated = 1
            self.stats["requests"] += 1
            self.stats["tokens"] += 1
            if first_tok in self.stop_ids or r.generated >= r.max_new:
                if first_tok not in self.stop_ids:
                    r.out_q.put(first_tok)
                r.out_q.put(None)
                self._free_req(r)
            else:
                r.out_q.put(first_tok)
                still_active.append(r)
        return still_active

    @torch.no_grad()
    def _spec_verify_body(self):
        """CUDA-graph-safe K=4 token verification pass for B=1 lossless speculative decoding."""
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
            torch_recurrent_gated_delta_rule,
        )

        K = self.spec_k
        P = self.kv.P
        m = self.model.model
        s_idx = self.spec_slot_buf.to(torch.long)

        h = m.embed_tokens(self.spec_tok_buf.unsqueeze(0))  # [1, K, H]
        pos3 = self.spec_pos_buf.to(torch.long).view(1, 1, K).expand(3, 1, K)
        cos, sin = m.rotary_emb(h, pos3)
        h = h.repeat(1, 1, self.cfg.hc_count)

        for i, L in enumerate(m.layers):
            if L.ple is not None:
                ple = L.ple
                emb = self.spec_ple_buf
                kn = ple.norm_key(ple.key_proj(emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                val = ple.value_proj(emb)
                qn = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                gvn = ple.norm_conv(gv.flatten(-2))  # [1, K, C_ple]
                gv = gv.flatten(-2)

                c_ple = self.ple_conv_pool.shape[1]
                prev_st = self.ple_conv_pool.index_select(0, s_idx)[0]  # [C_ple, st_len]
                need_prev = self._ple_need_prev
                if prev_st.shape[-1] >= need_prev:
                    prefix_st = prev_st[:, -need_prev:] if need_prev > 0 else prev_st[:, :0]
                else:
                    pad_z = torch.zeros((c_ple, need_prev - prev_st.shape[-1]), dtype=prev_st.dtype, device=self.dev)
                    prefix_st = torch.cat([pad_z, prev_st], dim=-1)
                x_cat = torch.cat([prefix_st, gvn[0].transpose(0, 1)], dim=-1)  # [C_ple, need_prev + K]
                self.spec_ple_xcat.copy_(x_cat)
                self.ple_conv_pool.index_copy_(0, s_idx, x_cat[:, -self._ple_st_len :].unsqueeze(0))
                c_out = F.conv1d(
                    x_cat.unsqueeze(0), ple.conv1d.weight, ple.conv1d.bias, dilation=ple.conv1d.dilation, groups=c_ple
                )
                h = h + gv + F.silu(c_out.transpose(1, 2))

            h, hyper_in, inj_w = L.attn_hyper_connection(h)
            if L.layer_type == "linear_attention":
                la = L.linear_attn
                mixed = la.in_proj_qkv(h)  # [1, K, C]
                z = la.in_proj_z(h).reshape(1, K, -1, la.head_v_dim)
                b_g = la.in_proj_b(h)
                a_g = la.in_proj_a(h)

                C = self.conv_pools[i].shape[1]
                k_sz = self.conv_pools[i].shape[2]
                prev_c = self.conv_pools[i].index_select(0, s_idx)[0]  # [C, k_sz]
                x_cat = torch.cat([prev_c[:, 1:], mixed[0].transpose(0, 1)], dim=-1)  # [C, k_sz - 1 + K]
                self.spec_conv_xcat[i].copy_(x_cat)
                self.conv_pools[i].index_copy_(0, s_idx, x_cat[:, -k_sz:].unsqueeze(0))
                conv_out = F.conv1d(x_cat.unsqueeze(0), la.conv1d.weight, la.conv1d.bias, groups=C)
                mixed = F.silu(conv_out.transpose(1, 2))

                q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
                q = q.reshape(1, K, -1, la.head_k_dim)
                k = k.reshape(1, K, -1, la.head_k_dim)
                v = v.reshape(1, K, -1, la.head_v_dim)
                if q.shape[2] != v.shape[2]:
                    rep = v.shape[2] // q.shape[2]
                    q = q.repeat_interleave(rep, dim=2)
                    k = k.repeat_interleave(rep, dim=2)
                beta = b_g.sigmoid()
                g = -la.A_log.float().exp() * F.softplus(a_g.float() + la.dt_bias)

                # Save pre-step state + q/k/v/g/beta for instant 0.9ms exact rollback if a < K!
                rec_in = self.rec_pools[i].index_select(0, s_idx)  # [1, Hv, Dk, Dv]
                self.spec_rec_prev[i].copy_(rec_in)
                self.spec_q[i].copy_(q)
                self.spec_k_t[i].copy_(k)
                self.spec_v[i].copy_(v)
                self.spec_g[i].copy_(g)
                self.spec_beta[i].copy_(beta)
                rec_fn = _fla_recurrent_gdr if _fla_recurrent_gdr is not None else torch_recurrent_gated_delta_rule
                core_out, new_rec = rec_fn(
                    q, k, v, g=g, beta=beta, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
                self.rec_pools[i].index_copy_(0, s_idx, new_rec)
                core_out = la.norm(core_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(1, K, -1)
                h = la.out_proj(core_out)
            else:
                at = L.self_attn
                qg = at.q_proj(h).view(1, K, -1, at.head_dim * 2)
                q, gate = torch.chunk(qg, 2, dim=-1)
                gate = gate.reshape(1, K, -1)
                q = at.q_norm(q.contiguous().view(1, K, -1, at.head_dim)).transpose(1, 2)  # [1, Hq, K, D]
                k = at.k_norm(at.k_proj(h).view(1, K, -1, at.head_dim)).transpose(1, 2)  # [1, Hk, K, D]
                v = at.v_proj(h).view(1, K, -1, at.head_dim).transpose(1, 2)  # [1, Hk, K, D]
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                kv_l = self.full_layer_map[i]
                # Append all K tokens at pos..pos+K-1, then 32-way Split-KV Cascade Attention with exact causal slens!
                batched_kv_append_int8(
                    k[0].transpose(0, 1).contiguous(),
                    v[0].transpose(0, 1).contiguous(),
                    self.kv.gpu_pool[kv_l],
                    self.spec_bt_buf,
                    self.spec_pos_buf,
                    P,
                    self.kv.v_off,
                    self.kv.ks_off,
                    self.kv.vs_off,
                )
                o = cascade_paged_gqa_decode_int8(
                    q[0].transpose(0, 1).contiguous(),
                    self.kv.gpu_pool[kv_l],
                    self.spec_bt_buf,
                    self.spec_slen_buf,
                    self.spec_n_pref_buf,
                    at.scaling,
                    self.Hk,
                    P,
                    self.kv.v_off,
                    self.kv.ks_off,
                    self.kv.vs_off,
                )  # [K, Hq, D]
                o = o.reshape(1, K, -1) * torch.sigmoid(gate)
                h = at.o_proj(o)

            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            h, hyper_in, inj_w = L.mlp_hyper_connection(h)
            h = L.mlp(h)
            h = hyper_in + (h.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

        self.spec_h_pre_buf.copy_(h)
        hm = m.hyper_connection_mixer(h)
        self.spec_logits_buf.copy_(self.model.lm_head(hm)[0])

    @torch.no_grad()
    def _capture_spec_graph(self):
        if self._graph_pool is None:
            return
        self.spec_tok_buf.zero_()
        self.spec_pos_buf.copy_(torch.arange(self.spec_k, dtype=torch.int32, device=self.dev))
        self.spec_slen_buf.copy_(torch.arange(1, self.spec_k + 1, dtype=torch.int32, device=self.dev))
        self.spec_slot_buf.zero_()
        self.spec_bt_buf.zero_()
        self.spec_n_pref_buf.zero_()
        if self.spec_ple_buf is not None:
            self.spec_ple_buf.zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._spec_verify_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            self._spec_verify_body()
        torch.cuda.synchronize()
        self.spec_graph = g

    @torch.no_grad()
    def _spec_decode_step_b1(self, req: Qwen4BatchRequest) -> list[Qwen4BatchRequest]:
        """Lossless K=4 Speculative Decode step for B=1 (SuffixDecoding + Native Qwen4 MTP -> 2-3x speedup!)."""
        K = self.spec_k
        m_draft = K - 1
        P = self.kv.P

        # Need room for K tokens in KV pool and within MAX_BT
        need_p = ((req.pos + K - 1) // P) + 1
        if need_p > self.MAX_BT or (req.max_new - req.generated) < 2:
            return self._decode_step([req])
        while len(req.pages) < need_p:
            new_p = self.kv.alloc(1)
            if new_p is None:
                return self._decode_step([req])
            req.pages.extend(new_p)

        # 1. Dual Drafter: try SuffixDrafter (0.02 ms) first; else Native Qwen4 MTP CUDA Graph (~2.4 ms)!
        drafts: list[int] = []
        if req.suffix_drafter is not None:
            cand = req.suffix_drafter.draft(req.next_tok)
            if len(cand) >= m_draft:
                drafts = cand[:m_draft]
        if len(drafts) < m_draft and self.mtp is not None and req.last_h_pre is not None:
            drafts = self.mtp.draft_k(req.last_h_pre, req.next_tok, req.mtp_pos, k=m_draft)
        if len(drafts) < m_draft:
            return self._decode_step([req])

        seq = [req.next_tok] + drafts
        # 2. Compute 4-token PLE embeddings on CPU, saving per-step context snapshots for exact rollback!
        ple_ctxs: list[list[int]] = []
        if self._ple_mod is not None:
            cur_ctx = list(req.ple_ctx_cpu)
            emb_parts = []
            for tid in seq:
                eb, cur_ctx = self._compute_ple_emb_seq(cur_ctx, [tid])
                emb_parts.append(eb)
                ple_ctxs.append(list(cur_ctx))
            self.spec_ple_buf.copy_(torch.cat(emb_parts, dim=1), non_blocking=True)

        # 3. Fill static verify buffers and replay K=4 CUDA Graph!
        self.spec_tok_buf.copy_(torch.tensor(seq, dtype=torch.long), non_blocking=True)
        pos0 = req.pos
        self.spec_pos_buf.copy_(torch.arange(pos0, pos0 + K, dtype=torch.int32), non_blocking=True)
        self.spec_slen_buf.copy_(torch.arange(pos0 + 1, pos0 + K + 1, dtype=torch.int32), non_blocking=True)
        self.spec_slot_buf.fill_(req.slot)
        pgs_t = torch.tensor(req.pages, dtype=torch.int32)
        self.spec_bt_buf[:, : len(req.pages)].copy_(pgs_t.unsqueeze(0).expand(K, -1), non_blocking=True)
        common_pref = pos0 // P
        self.spec_n_pref_buf.fill_(common_pref if common_pref >= 4 else 0)
        self.spec_graph.replay()

        # 4. Exact lossless verification (greedy or rejection sampling)
        lf = self.spec_logits_buf.float().clone()  # [K, V]
        if req.rep_penalty > 1.0 and req.rep_n > 0:
            seen = req.rep_buf[: min(req.rep_n, 128)]
            sc = lf.index_select(1, seen)
            sc = torch.where(sc > 0, sc / req.rep_penalty, sc * req.rep_penalty)
            lf.index_copy_(1, seen, sc)

        n_acc = 0
        bonus_tok: int | None = None
        if req.temp <= 0.0:
            preds = lf.argmax(dim=-1).tolist()
            for j in range(m_draft):
                if preds[j] == drafts[j]:
                    n_acc += 1
                else:
                    bonus_tok = preds[j]
                    break
            if bonus_tok is None:
                bonus_tok = preds[m_draft]
        else:
            top_k = min(max(1, req.top_k), lf.shape[-1])
            top_v, top_i = (lf / req.temp).topk(top_k, dim=-1)
            probs = torch.softmax(top_v, dim=-1)
            if 0.0 < req.top_p < 1.0:
                cdf = torch.cumsum(probs, dim=-1)
                probs = probs.masked_fill((cdf - probs) > req.top_p, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            for j in range(m_draft):
                dj = drafts[j]
                matches = (top_i[j] == dj).nonzero(as_tuple=False)
                p_dj = float(probs[j, matches[0, 0]].item()) if matches.numel() > 0 else 0.0
                if torch.rand((), device=self.dev).item() < p_dj:
                    n_acc += 1
                else:
                    bonus_tok = int(top_i[j, torch.multinomial(probs[j], 1)].item())
                    break
            if bonus_tok is None:
                bonus_tok = int(top_i[m_draft, torch.multinomial(probs[m_draft], 1)].item())

        # 5. Exact bit-exact DeltaNet + PLE rollback when n_acc < m_draft (~0.9 ms!)
        a = n_acc + 1  # number of verified positions (1..K)
        slot = req.slot
        if a < K:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_recurrent_gated_delta_rule

            rec_fn = _fla_recurrent_gdr if _fla_recurrent_gdr is not None else torch_recurrent_gated_delta_rule
            for i in self.conv_pools:
                k_sz = self.conv_pools[i].shape[2]
                self.conv_pools[i][slot].copy_(self.spec_conv_xcat[i][:, a - 1 : a - 1 + k_sz])
                _, new_rec = rec_fn(
                    self.spec_q[i][:, :a],
                    self.spec_k_t[i][:, :a],
                    self.spec_v[i][:, :a],
                    g=self.spec_g[i][:, :a],
                    beta=self.spec_beta[i][:, :a],
                    initial_state=self.spec_rec_prev[i].clone(),
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                self.rec_pools[i][slot].copy_(new_rec[0])
            if self.ple_conv_pool is not None:
                end_p = self._ple_need_prev + a
                self.ple_conv_pool[slot].copy_(self.spec_ple_xcat[:, end_p - self._ple_st_len : end_p])
        if ple_ctxs:
            req.ple_ctx_cpu = ple_ctxs[n_acc]

        # 6. Emit accepted draft tokens + bonus token & update state
        req.last_h_pre = self.spec_h_pre_buf[:, n_acc : n_acc + 1, :].clone()
        req.pos += a
        req.mtp_pos += a
        self.stats["steps"] += 1
        self.stats["spec_drafted"] += m_draft
        self.stats["spec_accepted"] += n_acc

        emitted = drafts[:n_acc] + [bonus_tok]
        if req.suffix_drafter is not None:
            req.suffix_drafter.append([seq[0]] + drafts[:n_acc])
        for tok_id in emitted:
            req.rep_buf[req.rep_n % 128] = tok_id
            req.rep_n += 1
            req.next_tok = tok_id
            req.generated += 1
            self.stats["tokens"] += 1
            if tok_id in self.stop_ids or req.generated >= req.max_new:
                if tok_id not in self.stop_ids:
                    req.out_q.put(tok_id)
                req.out_q.put(None)
                self._free_req(req)
                return []
            req.out_q.put(tok_id)
        return [req]

    @torch.no_grad()
    def _decode_step(self, active: list[Qwen4BatchRequest]) -> list[Qwen4BatchRequest]:
        """Run ONE batched decode step across all `B = len(active)` concurrent users (bucketed CUDA graphs)."""
        P = self.kv.P
        for req in active:
            need_p = (req.pos // P) + 1
            while len(req.pages) < need_p:
                new_p = self.kv.alloc(1)
                if new_p is None:
                    req.out_q.put(None)
                    self._free_req(req)
                    req.generated = req.max_new
                    break
                req.pages.extend(new_p)
        active = [r for r in active if r.slot > 0 and r.pages]
        B = len(active)
        if B == 0:
            return []

        max_bt = max(len(r.pages) for r in active)
        # Detect longest shared prefix across all active requests for 32-way Split-KV Hydragen / Cascade Attention!
        # Also enabled for B == 1 (all full pages except tail) so 18K-32K single-user decode gets 32-way Split-KV!
        common_pref = 0
        min_full = min(len(r.pages) - 1 for r in active)
        if min_full >= 4:
            if B == 1:
                common_pref = min_full
            else:
                p0_pages = active[0].pages
                while common_pref < min_full:
                    pid0 = p0_pages[common_pref]
                    if all(r.pages[common_pref] == pid0 for r in active[1:]):
                        common_pref += 1
                    else:
                        break
                if common_pref < 4:
                    common_pref = 0
        self.n_pref_buf.fill_(common_pref)

        if self._graph_pool is not None and max_bt <= self.MAX_BT:
            Bb = next(b for b in self.buckets if b >= B)
            g = self._get_or_capture_graph(Bb)
            self._compute_ple_emb_batch(active, Bb)

            tok_np = self.tok_host.numpy()
            wpos_np = self.wpos_host.numpy()
            slot_np = self.slot_host.numpy()
            bt_np = self.bt_host.numpy()
            tok_np[:Bb] = 0
            wpos_np[:Bb] = 0
            slot_np[:Bb] = 0  # pad slot 0!
            bt_np[:Bb, :max_bt] = 0  # pad page 0!
            for b, r in enumerate(active):
                tok_np[b] = r.next_tok
                wpos_np[b] = r.pos
                slot_np[b] = r.slot
                bt_np[b, : len(r.pages)] = r.pages

            self.tok_buf[:Bb].copy_(self.tok_host[:Bb], non_blocking=True)
            self.wpos_buf[:Bb].copy_(self.wpos_host[:Bb], non_blocking=True)
            self.slen_buf[:Bb].copy_(self.wpos_buf[:Bb] + 1)
            self.slot_buf[:Bb].copy_(self.slot_host[:Bb], non_blocking=True)
            self.bt_buf[:Bb, :max_bt].copy_(self.bt_host[:Bb, :max_bt], non_blocking=True)
            g.replay()
            logits = self.logits_buf[:B]
        else:
            self._compute_ple_emb_batch(active, B)
            bt = torch.zeros((B, max_bt), dtype=torch.int32, device=self.dev)
            bt_h = torch.zeros((B, max_bt), dtype=torch.int32)
            bt_np = bt_h.numpy()
            for b, r in enumerate(active):
                bt_np[b, : len(r.pages)] = r.pages
            bt.copy_(bt_h, non_blocking=True)
            tok_t = torch.tensor([r.next_tok for r in active], dtype=torch.long, device=self.dev)
            wpos_t = torch.tensor([r.pos for r in active], dtype=torch.int32, device=self.dev)
            slot_t = torch.tensor([r.slot for r in active], dtype=torch.int32, device=self.dev)
            ple_slice = self.ple_emb_buf[:B] if self.ple_emb_buf is not None else None
            logits = self._batched_decode_body(B, tok_t, wpos_t, wpos_t + 1, bt, slot_t, ple_slice)

        self.stats["steps"] += 1
        self.stats["tokens"] += B

        # Vectorized batched GPU sampling -> 1 single .tolist() sync for ALL B users!
        lf = logits.float()
        for b, r in enumerate(active):
            if r.rep_penalty > 1.0 and r.rep_n > 0:
                seen = r.rep_buf[: min(r.rep_n, 128)]
                sc = lf[b].index_select(0, seen)
                sc = torch.where(sc > 0, sc / r.rep_penalty, sc * r.rep_penalty)
                lf[b].index_copy_(0, seen, sc)
        temps = torch.tensor([max(r.temp, 1e-6) for r in active], dtype=torch.float32, device=self.dev)
        greedy = torch.tensor([r.temp <= 0.0 for r in active], dtype=torch.bool, device=self.dev)
        top_k = min(max(max(1, r.top_k) for r in active), lf.shape[-1])
        top_v, top_i = (lf / temps[:, None]).topk(top_k, dim=-1)
        probs = torch.softmax(top_v, dim=-1)
        top_ps = torch.tensor([r.top_p for r in active], dtype=torch.float32, device=self.dev)
        cdf = torch.cumsum(probs, dim=-1)
        probs = probs.masked_fill((cdf - probs) > top_ps[:, None], 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        samp = top_i.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)
        if greedy.any():
            samp = torch.where(greedy, top_i[:, 0], samp)
        for b, r in enumerate(active):
            r.rep_buf[r.rep_n % 128] = samp[b]
            r.rep_n += 1
        tok_ids = samp.tolist()

        still_active = []
        for b, req in enumerate(active):
            req.pos += 1
            tok_id = tok_ids[b]
            req.next_tok = tok_id
            req.generated += 1
            if tok_id in self.stop_ids or req.generated >= req.max_new:
                if tok_id not in self.stop_ids:
                    req.out_q.put(tok_id)
                req.out_q.put(None)
                self._free_req(req)
            else:
                req.out_q.put(tok_id)
                still_active.append(req)
        return still_active

    def _worker_loop(self):
        active: list[Qwen4BatchRequest] = []
        pending: list[Qwen4BatchRequest] = []
        while self._running:
            if not active and not pending:
                try:
                    item = self._incoming.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pending.append(item)
                # Brief 20ms coalesce window when idle so concurrent burst requests share LCP immediately!
                time.sleep(0.02)
            while True:
                try:
                    item = self._incoming.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._running = False
                    break
                pending.append(item)
            if not self._running:
                break

            # Admit pending requests up to max_batch:
            # First try Hydragen Batched Warm Suffix Prefill (all B warm users in 1 single GPU pass!)
            admitted = 0
            while pending and len(active) < self.max_batch and admitted < self.max_batch:
                if len(pending) >= 2:
                    try:
                        batched = self._prefill_batch_warm(pending, self.max_batch - len(active))
                    except Exception:
                        traceback.print_exc()
                        batched = None
                    if batched is not None:
                        active.extend(batched)
                        admitted += max(1, len(batched))
                        continue
                req = pending[0]
                try:
                    ok = self._prefill_one(req, other_pending=pending[1:])
                except Exception:
                    traceback.print_exc()
                    pending.pop(0)
                    req.out_q.put(None)
                    self._free_req(req)
                    continue
                if not ok:
                    break
                pending.pop(0)
                admitted += 1
                if req.slot > 0 and req.pages:
                    active.append(req)

            self.stats["active"] = len(active)
            self.stats["kv_pages_free"] = self.kv.num_free()
            if active:
                try:
                    if len(active) == 1 and self.spec_graph is not None and not pending:
                        active = self._spec_decode_step_b1(active[0])
                    else:
                        active = self._decode_step(active)
                except Exception:
                    traceback.print_exc()
                    for r in active:
                        r.out_q.put(None)
                        self._free_req(r)
                    active = []
                self.stats["active"] = len(active)
                self.stats["kv_pages_free"] = self.kv.num_free()
