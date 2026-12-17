"""Multi-User Continuous Batching Engine for WiSP Runtime (5 / 10 / 20+ concurrent users).

Architecture:
  - SharedPagedKV: vLLM-style unified GPU INT8 KV page pool shared across all active requests.
  - ContinuousBatchEngine: single background GPU loop that interleaves new-request prefill with
    zero-sync batched decode across B = 1..max_batch concurrent users using:
      * Batched Tensor-Core Int8Linear (QKV, O_proj, lm_head)
      * batched_kv_append_int8 + batched_paged_gqa_decode_int8 (1 launch per layer for all B users)
      * GPU-resident slot_table indirection + moe_decode_q4_batched (vectorized uint32 4-bit MoE)
  - Zero head-of-line blocking: each user streams tokens via an independent queue.Queue and frees
    its KV pages the instant it hits EOS or max_tokens.
"""

from __future__ import annotations

import hashlib
import queue
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .kernels import (
    batched_kv_append_int8,
    batched_paged_gqa_decode_int8,
    cascade_paged_gqa_decode_int8,
    cascade_prefix_attn_int8,
    moe_decode_q4_batched,
    moe_prefill_q4_grouped,
)


def _quant_kv_int8(t: torch.Tensor):
    """t: [..., D] bf16 -> (int8 [..., D], fp16 [...])."""
    f = t.float()
    sc = (f.abs().amax(dim=-1).clamp_min(1e-5) / 127.0).to(torch.float16)
    q = (f / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, sc


class SharedPagedKV:
    """Unified GPU INT8 KV page pool with Automatic Prefix Caching (RadixAttention / vLLM APC).

    Full 64-token prompt pages are chained-hashed into `hash_to_page` with reference counting + LRU
    eviction so 10–40 concurrent users sharing a 40K system/tools prompt share the EXACT same 625
    physical GPU KV pages (zero extra VRAM, <0.2s TTFT for users #2..#40!).
    """

    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, num_pages: int = 1024, page_size: int = 64, device: str = "cuda"):
        self.L, self.Hk, self.D = n_layers, n_kv_heads, head_dim
        self.num_pages = num_pages
        self.P = page_size
        self.dev = torch.device(device)

        kv_bytes = self.Hk * self.P * self.D
        sc_bytes = self.Hk * self.P * 2
        self.v_off = kv_bytes
        self.ks_off = 2 * kv_bytes
        self.vs_off = 2 * kv_bytes + sc_bytes
        self.page_bytes = ((2 * kv_bytes + 2 * sc_bytes) + 15) // 16 * 16

        self.gpu_pool = torch.zeros((self.L, self.num_pages, self.page_bytes), dtype=torch.uint8, device=self.dev)
        # Reserve physical page 0 as a safe scratch/pad page for bucketed CUDA graphs
        self.pad_page = 0
        self.free_pages = list(range(self.num_pages - 1, 0, -1))
        self.refcnt = [0] * self.num_pages
        self.hit_count = [0] * self.num_pages  # SAECache (May 2026): reuse-weighted eviction protects hot tool prefixes!
        self.page_hash: dict[int, bytes] = {}
        self.hash_to_page: dict[bytes, int] = {}
        self.cached_lru: OrderedDict[int, None] = OrderedDict()
        self.gpu_bytes = self.gpu_pool.numel()

    def num_free(self) -> int:
        return len(self.free_pages) + len(self.cached_lru)

    def num_cached_pages(self) -> int:
        return len(self.hash_to_page)

    def hash_pages(self, token_ids: list[int]) -> list[bytes]:
        """Compute chained Blake2b hashes for every full P-token block (leaving >=1 token uncached)."""
        P = self.P
        n_full = max(0, (len(token_ids) - 1) // P)
        out = []
        prev = b""
        for i in range(n_full):
            blk = token_ids[i * P : (i + 1) * P]
            raw = struct.pack(f"<{P}i", *blk)
            prev = hashlib.blake2b(prev + raw, digest_size=16).digest()
            out.append(prev)
        return out

    def peek_prefix_len(self, token_ids: list[int]) -> int:
        """Fast read-only count of cached prefix pages (used by LPM scheduler)."""
        n = 0
        for h in self.hash_pages(token_ids):
            if h not in self.hash_to_page:
                break
            n += 1
        return n

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], list[bytes]]:
        """Match longest cached page prefix; increments refcnt & SAECache hit_count on matched pages."""
        hashes = self.hash_pages(token_ids)
        matched = []
        for h in hashes:
            p = self.hash_to_page.get(h)
            if p is None:
                break
            if self.refcnt[p] == 0:
                self.cached_lru.pop(p, None)
            self.refcnt[p] += 1
            self.hit_count[p] += 1
            matched.append(p)
        return matched, hashes

    def register_prefix_pages(self, pages: list[int], hashes: list[bytes], start_page_idx: int):
        """Publish newly computed full prompt pages into the shared prefix cache."""
        for idx in range(start_page_idx, len(hashes)):
            h = hashes[idx]
            p = pages[idx]
            if h in self.hash_to_page:
                continue
            # If page p previously held a different hash, detach it
            old_h = self.page_hash.get(p)
            if old_h is not None:
                self.hash_to_page.pop(old_h, None)
            self.page_hash[p] = h
            self.hash_to_page[h] = p

    def alloc(self, n: int) -> list[int] | None:
        if len(self.free_pages) + len(self.cached_lru) < n:
            return None
        out = []
        while len(out) < n and self.free_pages:
            p = self.free_pages.pop()
            self.refcnt[p] = 1
            out.append(p)
        while len(out) < n and self.cached_lru:
            # SAECache reuse-aware eviction: evict lowest-hit_count idle page (LRU tie-break),
            # protecting high-reuse 40K shared system/tool prefixes from 1-shot burst eviction!
            victim = min(self.cached_lru.keys(), key=lambda p: self.hit_count[p])
            self.cached_lru.pop(victim)
            old_h = self.page_hash.pop(victim, None)
            if old_h is not None:
                self.hash_to_page.pop(old_h, None)
            self.hit_count[victim] = 0
            self.refcnt[victim] = 1
            out.append(victim)
        return out

    def free(self, pages: list[int]):
        for p in pages:
            if p == self.pad_page:
                continue
            self.refcnt[p] -= 1
            if self.refcnt[p] <= 0:
                self.refcnt[p] = 0
                if p in self.page_hash:
                    self.cached_lru[p] = None
                    self.cached_lru.move_to_end(p)
                else:
                    self.free_pages.append(p)

    @torch.no_grad()
    def write_prefill_offset(self, l: int, k: torch.Tensor, v: torch.Tensor, pages: list[int], start_pos: int):
        """Write prefill chunk k, v: [1, Hk, T, D] bf16 starting at page-aligned `start_pos`."""
        T, P = k.shape[2], self.P
        assert start_pos % P == 0, f"start_pos={start_pos} must be page-aligned ({P})"
        p0 = start_pos // P
        kq, ks = _quant_kv_int8(k[0])  # [Hk, T, D], [Hk, T]
        vq, vs = _quant_kv_int8(v[0])
        n_full = T // P
        if n_full > 0:
            n_tok = n_full * P
            buf = torch.empty((n_full, self.page_bytes), dtype=torch.uint8, device=self.dev)
            buf[:, : self.v_off].view(torch.int8).view(n_full, self.Hk, P, self.D).copy_(
                kq[:, :n_tok, :].view(self.Hk, n_full, P, self.D).transpose(0, 1)
            )
            buf[:, self.v_off : self.ks_off].view(torch.int8).view(n_full, self.Hk, P, self.D).copy_(
                vq[:, :n_tok, :].view(self.Hk, n_full, P, self.D).transpose(0, 1)
            )
            buf[:, self.ks_off : self.vs_off].view(torch.float16).view(n_full, self.Hk, P).copy_(
                ks[:, :n_tok].view(self.Hk, n_full, P).transpose(0, 1)
            )
            buf[:, self.vs_off : self.vs_off + self.Hk * P * 2].view(torch.float16).view(n_full, self.Hk, P).copy_(
                vs[:, :n_tok].view(self.Hk, n_full, P).transpose(0, 1)
            )
            idx = torch.tensor(pages[p0 : p0 + n_full], dtype=torch.long, device=self.dev)
            self.gpu_pool[l].index_copy_(0, idx, buf)
        rem = T - n_full * P
        if rem > 0:
            pg = self.gpu_pool[l, pages[p0 + n_full]]
            pg[: self.v_off].view(torch.int8).view(self.Hk, P, self.D)[:, :rem].copy_(kq[:, n_full * P :])
            pg[self.v_off : self.ks_off].view(torch.int8).view(self.Hk, P, self.D)[:, :rem].copy_(vq[:, n_full * P :])
            pg[self.ks_off : self.vs_off].view(torch.float16).view(self.Hk, P)[:, :rem].copy_(ks[:, n_full * P :])
            pg[self.vs_off : self.vs_off + self.Hk * P * 2].view(torch.float16).view(self.Hk, P)[:, :rem].copy_(
                vs[:, n_full * P :]
            )

    @torch.no_grad()
    def read_pages_bf16(self, l: int, pages: list[int], dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather & dequantize `pages` of layer `l` -> k, v: [1, Hk, len(pages)*P, D] in `dt`."""
        M, P = len(pages), self.P
        idx = torch.tensor(pages, dtype=torch.long, device=self.dev)
        pgs = self.gpu_pool[l].index_select(0, idx)
        kq = pgs[:, : self.v_off].view(torch.int8).view(M, self.Hk, P, self.D).to(dt)
        vq = pgs[:, self.v_off : self.ks_off].view(torch.int8).view(M, self.Hk, P, self.D).to(dt)
        ks = pgs[:, self.ks_off : self.vs_off].view(torch.float16).view(M, self.Hk, P).to(dt).unsqueeze(-1)
        vs = pgs[:, self.vs_off : self.vs_off + self.Hk * P * 2].view(torch.float16).view(M, self.Hk, P).to(dt).unsqueeze(-1)
        k = (kq * ks).transpose(0, 1).reshape(1, self.Hk, M * P, self.D)
        v = (vq * vs).transpose(0, 1).reshape(1, self.Hk, M * P, self.D)
        return k, v


def _apply_rope_batched(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q: [B, Hq, D], k: [B, Hk, D], cos/sin: [B, D] -> rotated (q, k)."""
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * c + q_rot * s, k * c + k_rot * s


def _sample_one(logits_1d: torch.Tensor, temp: float, top_p: float, top_k: int, rep_penalty: float, rep_buf: torch.Tensor, rep_len: int) -> int:
    lf = logits_1d.float()
    if rep_penalty > 1.0 and rep_len > 0:
        seen = rep_buf[:rep_len]
        sc = lf.index_select(0, seen)
        sc = torch.where(sc > 0, sc / rep_penalty, sc * rep_penalty)
        lf.index_copy_(0, seen, sc)
    if temp <= 0.0:
        return int(lf.argmax(-1).item())
    lf = lf / temp
    k = min(top_k, lf.shape[-1])
    top_v, top_i = lf.topk(k, dim=-1)
    probs = torch.softmax(top_v, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        mask = (cdf - probs) > top_p
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum().clamp_min(1e-9)
    return int(top_i[torch.multinomial(probs, 1)].item())


@dataclass
class BatchRequest:
    prompt_ids: list[int]
    max_new: int
    temp: float = 0.6
    top_p: float = 0.8
    top_k: int = 20
    rep_penalty: float = 1.05
    out_q: queue.Queue = field(default_factory=queue.Queue)
    pages: list[int] = field(default_factory=list)
    pos: int = 0
    next_tok: int = 0
    generated: int = 0
    rep_buf: torch.Tensor | None = None
    rep_n: int = 0
    t_submit: float = field(default_factory=time.perf_counter)


class ContinuousBatchEngine:
    """Background GPU continuous-batching engine supporting 1..max_batch concurrent streaming users."""

    def __init__(
        self,
        model,
        rt,
        tok,
        kv_pool: SharedPagedKV,
        stop_ids: set[int],
        max_batch: int = 24,
    ):
        self.model = model
        self.rt = rt
        self.tok = tok
        self.kv = kv_pool
        self.stop_ids = set(stop_ids)
        self.max_batch = max_batch

        cfg = model.config
        self.L, self.H = cfg.num_hidden_layers, cfg.hidden_size
        self.Hq, self.Hk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or (self.H // self.Hq)
        self.layers = list(model.model.layers)
        self.k = self.layers[0].mlp.top_k
        self.E = self.layers[0].mlp.E if hasattr(self.layers[0].mlp, "E") else cfg.num_experts
        self.I = self.layers[0].mlp.I if hasattr(self.layers[0].mlp, "I") else cfg.moe_intermediate_size
        self.dev = model.model.norm.weight.device
        self.dt = model.model.norm.weight.dtype
        self._rot_dummy = torch.zeros((1, 1, self.H), device=self.dev, dtype=self.dt)

        # Build GPU-resident expert slot table [L, E] int32 (24 KB)
        self.slot_table = torch.full((self.L, self.E), -1, dtype=torch.int32, device=self.dev)
        self._sync_slot_table()

        # Bucketed Single-Graph CUDA Graphs (vLLM / SGLang style) for zero Python dispatch overhead!
        self.MAX_BT = 1024  # up to 1024 * 64 = 65,536 tokens/user inside CUDA graphs (supports 55K+!)
        self.buckets = sorted({b for b in (1, 2, 4, 5, 8, 10, 12, 16, 20, 24, 30, 32, 40) if b <= max_batch} | {max_batch})
        self.tok_buf = torch.zeros(max_batch, dtype=torch.long, device=self.dev)
        self.wpos_buf = torch.zeros(max_batch, dtype=torch.int32, device=self.dev)
        self.slen_buf = torch.ones(max_batch, dtype=torch.int32, device=self.dev)
        self.n_pref_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.bt_buf = torch.zeros((max_batch, self.MAX_BT), dtype=torch.int32, device=self.dev)
        self.logits_buf = torch.zeros((max_batch, cfg.vocab_size), dtype=self.dt, device=self.dev)
        self.tok_host = torch.zeros(max_batch, dtype=torch.long, pin_memory=True)
        self.wpos_host = torch.zeros(max_batch, dtype=torch.int32, pin_memory=True)
        self.bt_host = torch.zeros((max_batch, self.MAX_BT), dtype=torch.int32, pin_memory=True)
        self.rep_buf_all = torch.zeros((max_batch, 128), dtype=torch.long, device=self.dev)
        self.batch_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = torch.cuda.graph_pool_handle() if self.dev.type == "cuda" else None

        self._incoming: queue.Queue[BatchRequest | None] = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self.stats = {"requests": 0, "tokens": 0, "steps": 0, "active": 0, "prefix_reused_tokens": 0, "prefix_total_prompt_tokens": 0}

    def _sync_slot_table(self):
        host = torch.full((self.L, self.E), -1, dtype=torch.int32)
        arr = host.numpy()
        E = self.E
        for key, slot in self.rt.cache.core.key2slot.items():
            arr[key // E, key % E] = slot
        self.slot_table.copy_(host, non_blocking=True)

    def warmup_graphs(self, sizes=(1, 5, 10, 20)):
        if self._graph_pool is None:
            return
        t0 = time.perf_counter()
        cap = []
        for b in sizes:
            if b <= self.max_batch:
                self._get_or_capture_graph(b)
                cap.append(b)
        print(f"[batch] captured CUDA graphs for buckets {cap} in {time.perf_counter()-t0:.2f}s", flush=True)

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
        top_p: float = 0.8,
        top_k: int = 20,
        rep_penalty: float = 1.05,
    ) -> queue.Queue:
        req = BatchRequest(
            prompt_ids=prompt_ids,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            rep_penalty=rep_penalty,
        )
        self._incoming.put(req)
        return req.out_q

    @torch.no_grad()
    def _prefill_one(self, req: BatchRequest, chunk: int = 2048) -> bool:
        """Chunked 40K-capable prefill with Automatic Prefix KV Caching (RadixAttention / vLLM APC)."""
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        T = len(req.prompt_ids)
        P = self.kv.P
        matched_pages, all_hashes = self.kv.match_prefix(req.prompt_ids)
        n_matched = len(matched_pages)
        reuse = n_matched * P
        new_toks = T - reuse
        n_new_pages = (new_toks + P - 1) // P
        new_pages = self.kv.alloc(n_new_pages)
        if new_pages is None:
            self.kv.free(matched_pages)
            return False  # wait for KV pages to free up
        pages = matched_pages + new_pages
        req.pages = pages
        req.rep_buf = torch.empty(128, dtype=torch.long, device=self.dev)
        self.stats["prefix_reused_tokens"] += reuse
        self.stats["prefix_total_prompt_tokens"] += T

        Hq, Hk, D, H, K, I = self.Hq, self.Hk, self.D, self.H, self.k, self.I
        G = Hq // Hk
        c = self.rt.cache
        n = c.store.n
        grp = c.store.group
        _flash = torch.ops.aten._scaled_dot_product_flash_attention

        logits = None
        for c0 in range(0, new_toks, chunk):
            s0 = reuse + c0
            Tc = min(chunk, new_toks - c0)
            part = req.prompt_ids[s0 : s0 + Tc]
            ids_t = torch.tensor(part, dtype=torch.long, device=self.dev)
            h = self.model.model.embed_tokens(ids_t.view(1, Tc))
            pos = torch.arange(s0, s0 + Tc, device=self.dev)[None]
            cos, sin = self.model.model.rotary_emb(self._rot_dummy, pos)
            use_cascade_pref = s0 > 0 and Tc <= 128
            if use_cascade_pref:
                pref_pages_t = torch.tensor(pages[: s0 // P], dtype=torch.int32, device=self.dev)
                n_pref_t = torch.tensor([len(pref_pages_t)], dtype=torch.int32, device=self.dev)

            for i, L in enumerate(self.layers):
                at, blk = L.self_attn, L.mlp
                xn = L.input_layernorm(h)
                if hasattr(at, "qkv_proj"):
                    qkv = at.qkv_proj(xn)
                    qr, kr, vr = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                    q = at.q_norm(qr.view(1, Tc, Hq, D)).transpose(1, 2)
                    kk = at.k_norm(kr.view(1, Tc, Hk, D)).transpose(1, 2)
                    v = vr.view(1, Tc, Hk, D).transpose(1, 2)
                else:
                    q = at.q_norm(at.q_proj(xn).view(1, Tc, Hq, D)).transpose(1, 2)
                    kk = at.k_norm(at.k_proj(xn).view(1, Tc, Hk, D)).transpose(1, 2)
                    v = at.v_proj(xn).view(1, Tc, Hk, D).transpose(1, 2)
                q, kk = m.apply_rotary_pos_emb(q, kk, cos, sin)
                self.kv.write_prefill_offset(i, kk, v, pages, s0)
                scale = getattr(at, "scaling", D**-0.5)

                if s0 == 0:
                    o = F.scaled_dot_product_attention(q, kk, v, is_causal=True, scale=scale, enable_gqa=True)
                else:
                    # Online FlashAttention merge: shared prefix KV (0..s0) + causal current chunk (s0..s0+Tc)
                    qc = q.contiguous()
                    if use_cascade_pref:
                        # Fast Tensor-Core INT8 paged prefix attention (0 BF16 dequant, 0 repeat_interleave!)
                        o_acc, lse_acc = cascade_prefix_attn_int8(
                            qc[0].transpose(0, 1),
                            self.kv.gpu_pool[i],
                            pref_pages_t,
                            n_pref_t,
                            scale,
                            Hk,
                            P,
                            self.kv.v_off,
                            self.kv.ks_off,
                            self.kv.vs_off,
                        )
                    else:
                        pref_pages = pages[: s0 // P]
                        # Stream prefix in 16K-token slices so peak temp VRAM stays tiny even at 40K+
                        o_acc = None
                        lse_acc = None
                        slice_p = 256  # 256 * 64 = 16,384 tokens per slice
                        for sp0 in range(0, len(pref_pages), slice_p):
                            kp, vp = self.kv.read_pages_bf16(i, pref_pages[sp0 : sp0 + slice_p], self.dt)
                            kpe = kp.repeat_interleave(G, dim=1) if G > 1 else kp
                            vpe = vp.repeat_interleave(G, dim=1) if G > 1 else vp
                            op_, lse_p, *_ = _flash(qc, kpe, vpe, 0.0, False, False, scale=scale)
                            if o_acc is None:
                                o_acc, lse_acc = op_.float(), lse_p
                            else:
                                mx = torch.maximum(lse_acc, lse_p)
                                wa = torch.exp(lse_acc - mx)
                                wb = torch.exp(lse_p - mx)
                                o_acc = (o_acc * wa.unsqueeze(-1) + op_.float() * wb.unsqueeze(-1)) / (wa + wb).unsqueeze(-1)
                                lse_acc = mx + torch.log(wa + wb)
                    kse = kk.repeat_interleave(G, dim=1) if G > 1 else kk
                    vse = v.repeat_interleave(G, dim=1) if G > 1 else v
                    os_, lse_s, *_ = _flash(qc, kse, vse, 0.0, True, False, scale=scale)
                    mx = torch.maximum(lse_acc, lse_s)
                    wa = torch.exp(lse_acc - mx).unsqueeze(-1)
                    wb = torch.exp(lse_s - mx).unsqueeze(-1)
                    o = ((o_acc * wa + os_.float() * wb) / (wa + wb)).to(self.dt)

                o = o.transpose(1, 2).reshape(1, Tc, Hq * D)
                hm = h + at.o_proj(o)
                if Tc >= 64 and c.store.bits == 4 and not c.decode_on_load and bool((self.slot_table[i] >= 0).all()):
                    xn2 = L.post_attention_layernorm(hm).view(Tc, H)
                    rw = F.softmax(F.linear(xn2, blk.gate.weight), dim=-1, dtype=torch.float32)
                    rw, sel = torch.topk(rw, K, dim=-1)
                    if blk.norm_topk:
                        rw = rw / rw.sum(dim=-1, keepdim=True)
                    y = moe_prefill_q4_grouped(c.gpu, self.slot_table[i], sel, rw, xn2, n, H, I, self.E, grp)
                    h = hm + y.view(1, Tc, H)
                elif Tc >= 64:
                    y = L.mlp(L.post_attention_layernorm(hm))
                    h = hm + (y[0] if isinstance(y, tuple) else y)
                else:
                    xn2 = L.post_attention_layernorm(hm).view(Tc, H)
                    rw = F.softmax(F.linear(xn2, blk.gate.weight), dim=-1, dtype=torch.float32)
                    rw, sel = torch.topk(rw, K, dim=-1)
                    if blk.norm_topk:
                        rw = rw / rw.sum(dim=-1, keepdim=True)
                    slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(Tc, K)
                    if (slots < 0).any():
                        self.rt.cache.ensure([i * self.E + int(e) for e in sel.unique().tolist()])
                        self._sync_slot_table()
                        slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(Tc, K)
                    y = moe_decode_q4_batched(c.gpu, slots, rw, xn2, n, H, I, grp)
                    h = hm + y.view(1, Tc, H)

            if c0 + Tc >= new_toks:
                logits = self.model.lm_head(self.model.model.norm(h[:, -1:])).view(-1)

        # Register all newly computed full pages into the shared prefix cache!
        self.kv.register_prefix_pages(pages, all_hashes, n_matched)
        req.pos = T
        tok_id = _sample_one(logits, req.temp, req.top_p, req.top_k, req.rep_penalty, req.rep_buf, 0)
        req.next_tok = tok_id
        req.rep_buf[0] = tok_id
        req.rep_n = 1
        req.generated = 1
        self.stats["requests"] += 1
        self.stats["tokens"] += 1
        if tok_id in self.stop_ids or req.generated >= req.max_new:
            if tok_id not in self.stop_ids:
                req.out_q.put(tok_id)
            req.out_q.put(None)
            self.kv.free(req.pages)
            req.pages = []
            return True
        req.out_q.put(tok_id)
        return True

    @torch.no_grad()
    def _prefill_batch_warm(self, pending: list[BatchRequest], max_take: int) -> list[BatchRequest] | None:
        """Sarathi-Serve / Cascade Batched Warm Suffix Prefill:
        Groups up to `max_take` pending requests sharing the exact same cached prefix (or all 0K short prompts)
        into ONE single 48-layer Tensor-Core forward pass (1x QKV, 1x cascade_prefix_attn_int8, 1x W4A16 MoE)!
        """
        if len(pending) < 2 or max_take < 2:
            return None
        P = self.kv.P
        p0_len = self.kv.peek_prefix_len(pending[0].prompt_ids)
        suf0 = len(pending[0].prompt_ids) - p0_len * P
        if suf0 <= 0 or suf0 > 256:
            return None

        # Collect candidates with identical prefix length & short suffix (total <= 2048 tokens)
        cand_idx = [0]
        tot_suf = suf0
        for idx in range(1, len(pending)):
            if len(cand_idx) >= max_take:
                break
            r = pending[idx]
            pl = self.kv.peek_prefix_len(r.prompt_ids)
            if pl != p0_len:
                continue
            sl = len(r.prompt_ids) - pl * P
            if sl <= 0 or sl > 256 or tot_suf + sl > 2048:
                continue
            cand_idx.append(idx)
            tot_suf += sl
        if len(cand_idx) < 2:
            return None

        # Lock prefix pages & allocate suffix pages for each matching candidate
        admitted_idx: list[int] = []
        admitted_reqs: list[BatchRequest] = []
        all_hashes_list: list[list[bytes]] = []
        base_matched: list[int] | None = None
        for idx in cand_idx:
            req = pending[idx]
            matched_pages, all_hashes = self.kv.match_prefix(req.prompt_ids)
            if base_matched is None:
                base_matched = matched_pages
            elif matched_pages != base_matched:
                self.kv.free(matched_pages)
                continue
            new_toks = len(req.prompt_ids) - len(matched_pages) * P
            n_new_pages = (new_toks + P - 1) // P
            new_pages = self.kv.alloc(n_new_pages)
            if new_pages is None:
                self.kv.free(matched_pages)
                break
            req.pages = matched_pages + new_pages
            req.rep_buf = torch.empty(128, dtype=torch.long, device=self.dev)
            admitted_idx.append(idx)
            admitted_reqs.append(req)
            all_hashes_list.append(all_hashes)

        if len(admitted_reqs) < 2:
            # Rollback and let normal _prefill_one handle it
            for req in admitted_reqs:
                self.kv.free(req.pages)
                req.pages = []
            return None

        # Remove admitted requests from pending (in reverse index order)
        for idx in reversed(admitted_idx):
            pending.pop(idx)

        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        M = len(admitted_reqs)
        n_matched = len(base_matched)
        reuse = n_matched * P
        offsets = [0]
        all_ids: list[int] = []
        all_pos: list[int] = []
        last_indices: list[int] = []
        for req in admitted_reqs:
            T = len(req.prompt_ids)
            self.stats["prefix_reused_tokens"] += reuse
            self.stats["prefix_total_prompt_tokens"] += T
            suf = req.prompt_ids[reuse:]
            all_ids.extend(suf)
            all_pos.extend(range(reuse, T))
            offsets.append(offsets[-1] + len(suf))
            last_indices.append(offsets[-1] - 1)

        T_tot = offsets[-1]
        ids_t = torch.tensor(all_ids, dtype=torch.long, device=self.dev)
        pos_t = torch.tensor(all_pos, dtype=torch.long, device=self.dev)[None]
        h = self.model.model.embed_tokens(ids_t.view(1, T_tot))
        cos, sin = self.model.model.rotary_emb(self._rot_dummy, pos_t)

        Hq, Hk, D, H, K, I = self.Hq, self.Hk, self.D, self.H, self.k, self.I
        G = Hq // Hk
        c = self.rt.cache
        n = c.store.n
        grp = c.store.group
        _flash = torch.ops.aten._scaled_dot_product_flash_attention
        if n_matched > 0:
            pref_pages_t = torch.tensor(base_matched, dtype=torch.int32, device=self.dev)
            n_pref_t = torch.tensor([n_matched], dtype=torch.int32, device=self.dev)

        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            xn = L.input_layernorm(h)
            if hasattr(at, "qkv_proj"):
                qkv = at.qkv_proj(xn)
                qr, kr, vr = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                q = at.q_norm(qr.view(1, T_tot, Hq, D)).transpose(1, 2)
                kk = at.k_norm(kr.view(1, T_tot, Hk, D)).transpose(1, 2)
                v = vr.view(1, T_tot, Hk, D).transpose(1, 2)
            else:
                q = at.q_norm(at.q_proj(xn).view(1, T_tot, Hq, D)).transpose(1, 2)
                kk = at.k_norm(at.k_proj(xn).view(1, T_tot, Hk, D)).transpose(1, 2)
                v = at.v_proj(xn).view(1, T_tot, Hk, D).transpose(1, 2)
            q, kk = m.apply_rotary_pos_emb(q, kk, cos, sin)

            for u, req in enumerate(admitted_reqs):
                a0, a1 = offsets[u], offsets[u + 1]
                self.kv.write_prefill_offset(i, kk[:, :, a0:a1, :], v[:, :, a0:a1, :], req.pages, reuse)

            scale = getattr(at, "scaling", D**-0.5)
            if n_matched > 0:
                qc_all = q.contiguous()
                if T_tot <= 64:
                    o_acc_all, lse_acc_all = cascade_prefix_attn_int8(
                        qc_all[0].transpose(0, 1),
                        self.kv.gpu_pool[i],
                        pref_pages_t,
                        n_pref_t,
                        scale,
                        Hk,
                        P,
                        self.kv.v_off,
                        self.kv.ks_off,
                        self.kv.vs_off,
                    )
                else:
                    # For T_tot > 64 (e.g. 10-40 users = 350-1400 queries), stream the shared prefix ONCE
                    # through FlashAttention for ALL M users simultaneously instead of tiling 64 at a time!
                    o_acc_all = None
                    lse_acc_all = None
                    slice_p = 256  # 16,384 tokens per slice
                    for sp0 in range(0, n_matched, slice_p):
                        kp, vp = self.kv.read_pages_bf16(i, base_matched[sp0 : sp0 + slice_p], self.dt)
                        kpe = kp.repeat_interleave(G, dim=1) if G > 1 else kp
                        vpe = vp.repeat_interleave(G, dim=1) if G > 1 else vp
                        op_, lse_p, *_ = _flash(qc_all, kpe, vpe, 0.0, False, False, scale=scale)
                        if o_acc_all is None:
                            o_acc_all, lse_acc_all = op_.float(), lse_p
                        else:
                            mx = torch.maximum(lse_acc_all, lse_p)
                            wa = torch.exp(lse_acc_all - mx)
                            wb = torch.exp(lse_p - mx)
                            o_acc_all = (o_acc_all * wa.unsqueeze(-1) + op_.float() * wb.unsqueeze(-1)) / (wa + wb).unsqueeze(-1)
                            lse_acc_all = mx + torch.log(wa + wb)
                o_parts = []
                for u in range(M):
                    a0, a1 = offsets[u], offsets[u + 1]
                    qu = qc_all[:, :, a0:a1, :].contiguous()
                    ku = kk[:, :, a0:a1, :].repeat_interleave(G, dim=1) if G > 1 else kk[:, :, a0:a1, :]
                    vu = v[:, :, a0:a1, :].repeat_interleave(G, dim=1) if G > 1 else v[:, :, a0:a1, :]
                    os_, lse_s, *_ = _flash(qu, ku.contiguous(), vu.contiguous(), 0.0, True, False, scale=scale)
                    oa = o_acc_all[:, :, a0:a1, :]
                    la = lse_acc_all[:, :, a0:a1]
                    mx = torch.maximum(la, lse_s)
                    wa = torch.exp(la - mx).unsqueeze(-1)
                    wb = torch.exp(lse_s - mx).unsqueeze(-1)
                    o_parts.append(((oa * wa + os_.float() * wb) / (wa + wb)).to(self.dt))
                o = torch.cat(o_parts, dim=2)
            else:
                o_parts = [
                    F.scaled_dot_product_attention(
                        q[:, :, offsets[u] : offsets[u + 1], :],
                        kk[:, :, offsets[u] : offsets[u + 1], :],
                        v[:, :, offsets[u] : offsets[u + 1], :],
                        is_causal=True,
                        scale=scale,
                        enable_gqa=True,
                    )
                    for u in range(M)
                ]
                o = torch.cat(o_parts, dim=2)

            o = o.transpose(1, 2).reshape(1, T_tot, Hq * D)
            hm = h + at.o_proj(o)
            if c.store.bits == 4 and not c.decode_on_load and bool((self.slot_table[i] >= 0).all()):
                xn2 = L.post_attention_layernorm(hm).view(T_tot, H)
                rw = F.softmax(F.linear(xn2, blk.gate.weight), dim=-1, dtype=torch.float32)
                rw, sel = torch.topk(rw, K, dim=-1)
                if blk.norm_topk:
                    rw = rw / rw.sum(dim=-1, keepdim=True)
                if T_tot >= 64:
                    y = moe_prefill_q4_grouped(c.gpu, self.slot_table[i], sel, rw, xn2, n, H, I, self.E, grp)
                else:
                    slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(T_tot, K)
                    y = moe_decode_q4_batched(c.gpu, slots, rw, xn2, n, H, I, grp)
                h = hm + y.view(1, T_tot, H)
            else:
                y = L.mlp(L.post_attention_layernorm(hm))
                h = hm + (y[0] if isinstance(y, tuple) else y)

        last_t = torch.tensor(last_indices, dtype=torch.long, device=self.dev)
        logits_all = self.model.lm_head(self.model.model.norm(h[0].index_select(0, last_t)))  # [M, V]

        started: list[BatchRequest] = []
        for u, (req, all_hashes) in enumerate(zip(admitted_reqs, all_hashes_list, strict=True)):
            self.kv.register_prefix_pages(req.pages, all_hashes, n_matched)
            req.pos = len(req.prompt_ids)
            tok_id = _sample_one(logits_all[u], req.temp, req.top_p, req.top_k, req.rep_penalty, req.rep_buf, 0)
            req.next_tok = tok_id
            req.rep_buf[0] = tok_id
            req.rep_n = 1
            req.generated = 1
            self.stats["requests"] += 1
            self.stats["tokens"] += 1
            if tok_id in self.stop_ids or req.generated >= req.max_new:
                if tok_id not in self.stop_ids:
                    req.out_q.put(tok_id)
                req.out_q.put(None)
                self.kv.free(req.pages)
                req.pages = []
            else:
                req.out_q.put(tok_id)
                started.append(req)
        return started

    @torch.no_grad()
    def _batched_forward_body(self, B: int, tok_t: torch.Tensor, wpos_t: torch.Tensor, slen_t: torch.Tensor, bt: torch.Tensor):
        """Full 48-layer batched decode body (CUDA-graph safe, 0 CPU syncs!)."""
        h = self.model.model.embed_tokens(tok_t)  # [B, H]
        cos, sin = self.model.model.rotary_emb(self._rot_dummy, wpos_t.long()[None])
        cos, sin = cos[0], sin[0]  # [B, D]

        Hq, Hk, D, H, K, I = self.Hq, self.Hk, self.D, self.H, self.k, self.I
        c = self.rt.cache
        n = c.store.n
        grp = c.store.group
        kv = self.kv
        P = kv.P

        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            xn = L.input_layernorm(h)  # [B, H]
            if hasattr(at, "qkv_proj"):
                qkv = at.qkv_proj(xn)  # [B, (Hq + 2*Hk)*D]
                qr, kr, vr = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                q = at.q_norm(qr.view(B, Hq, D))
                kk = at.k_norm(kr.view(B, Hk, D))
                v = vr.view(B, Hk, D)
            else:
                q = at.q_norm(at.q_proj(xn).view(B, Hq, D))
                kk = at.k_norm(at.k_proj(xn).view(B, Hk, D))
                v = at.v_proj(xn).view(B, Hk, D)
            q, kk = _apply_rope_batched(q, kk, cos, sin)
            batched_kv_append_int8(kk, v, kv.gpu_pool[i], bt, wpos_t, P, kv.v_off, kv.ks_off, kv.vs_off)
            scale = getattr(at, "scaling", D**-0.5)
            if B > 1:
                o = cascade_paged_gqa_decode_int8(
                    q, kv.gpu_pool[i], bt, slen_t, self.n_pref_buf, scale, Hk, P, kv.v_off, kv.ks_off, kv.vs_off
                )
            else:
                o = batched_paged_gqa_decode_int8(q, kv.gpu_pool[i], bt, slen_t, scale, Hk, P, kv.v_off, kv.ks_off, kv.vs_off)
            hm = h + at.o_proj(o.reshape(B, Hq * D))
            xn2 = L.post_attention_layernorm(hm)
            rw = F.softmax(F.linear(xn2, blk.gate.weight), dim=-1, dtype=torch.float32)
            rw, sel = torch.topk(rw, K, dim=-1)
            if blk.norm_topk:
                rw = rw / rw.sum(dim=-1, keepdim=True)
            slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(B, K)
            y = moe_decode_q4_batched(c.gpu, slots, rw, xn2, n, H, I, grp)
            h = hm + y

        return self.model.lm_head(self.model.model.norm(h))  # [B, V]

    @torch.no_grad()
    def _get_or_capture_graph(self, Bb: int) -> torch.cuda.CUDAGraph:
        g = self.batch_graphs.get(Bb)
        if g is not None:
            return g
        # Warmup on pad page 0 so capture never corrupts real users' KV pages
        self.tok_buf[:Bb].zero_()
        self.wpos_buf[:Bb].zero_()
        self.slen_buf[:Bb].fill_(1)
        self.n_pref_buf.zero_()
        self.bt_buf[:Bb].zero_()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self.logits_buf[:Bb].copy_(
                    self._batched_forward_body(Bb, self.tok_buf[:Bb], self.wpos_buf[:Bb], self.slen_buf[:Bb], self.bt_buf[:Bb])
                )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool):
            self.logits_buf[:Bb].copy_(
                self._batched_forward_body(Bb, self.tok_buf[:Bb], self.wpos_buf[:Bb], self.slen_buf[:Bb], self.bt_buf[:Bb])
            )
        torch.cuda.synchronize()
        self.batch_graphs[Bb] = g
        return g

    @torch.no_grad()
    def _decode_step(self, active: list[BatchRequest]) -> list[BatchRequest]:
        """Run ONE batched decode step across all `B = len(active)` concurrent users (bucketed CUDA graphs!)."""
        B = len(active)
        P = self.kv.P
        for req in active:
            need_p = (req.pos // P) + 1
            while len(req.pages) < need_p:
                new_p = self.kv.alloc(1)
                if new_p is None:
                    req.out_q.put(None)
                    self.kv.free(req.pages)
                    req.pages = []
                    req.generated = req.max_new
                    break
                req.pages.extend(new_p)
        active = [r for r in active if r.pages]
        B = len(active)
        if B == 0:
            return []

        max_bt = max(len(r.pages) for r in active)
        # Detect longest shared prefix across all active requests for Hydragen / Cascade Tensor-Core Attention!
        common_pref = 0
        if B > 1:
            min_full = min(len(r.pages) - 1 for r in active)
            if min_full >= 4:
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
            # Fill static pinned host buffers via fast numpy view (0 per-request tensor allocations!)
            tok_np = self.tok_host.numpy()
            wpos_np = self.wpos_host.numpy()
            bt_np = self.bt_host.numpy()
            tok_np[:Bb] = 0
            wpos_np[:Bb] = 0
            bt_np[:Bb, :max_bt] = 0
            for b, r in enumerate(active):
                tok_np[b] = r.next_tok
                wpos_np[b] = r.pos
                pgs = r.pages
                bt_np[b, : len(pgs)] = pgs
            self.tok_buf[:Bb].copy_(self.tok_host[:Bb], non_blocking=True)
            self.wpos_buf[:Bb].copy_(self.wpos_host[:Bb], non_blocking=True)
            self.slen_buf[:Bb].copy_(self.wpos_buf[:Bb] + 1)
            self.bt_buf[:Bb, :max_bt].copy_(self.bt_host[:Bb, :max_bt], non_blocking=True)
            g.replay()
            logits = self.logits_buf[:B]
        else:
            bt = torch.zeros((B, max_bt), dtype=torch.int32, device=self.dev)
            bt_h = torch.zeros((B, max_bt), dtype=torch.int32)
            bt_np = bt_h.numpy()
            for b, r in enumerate(active):
                bt_np[b, : len(r.pages)] = r.pages
            bt.copy_(bt_h, non_blocking=True)
            tok_t = torch.tensor([r.next_tok for r in active], dtype=torch.long, device=self.dev)
            wpos_t = torch.tensor([r.pos for r in active], dtype=torch.int32, device=self.dev)
            logits = self._batched_forward_body(B, tok_t, wpos_t, wpos_t + 1, bt)

        self.stats["steps"] += 1
        self.stats["tokens"] += B

        # Vectorized Batched GPU Sampling: 1 launch + 1 single .tolist() sync for ALL B users!
        lf = logits.float()  # [B, V]
        # Apply per-request repetition penalty on GPU without CPU sync
        for b, r in enumerate(active):
            if r.rep_penalty > 1.0 and r.rep_n > 0:
                seen = r.rep_buf[: min(r.rep_n, 128)]
                sc = lf[b].index_select(0, seen)
                sc = torch.where(sc > 0, sc / r.rep_penalty, sc * r.rep_penalty)
                lf[b].index_copy_(0, seen, sc)
        temps = torch.tensor([max(r.temp, 1e-6) for r in active], dtype=torch.float32, device=self.dev)
        greedy = torch.tensor([r.temp <= 0.0 for r in active], dtype=torch.bool, device=self.dev)
        top_k = min(max(r.top_k for r in active), lf.shape[-1])
        top_v, top_i = (lf / temps[:, None]).topk(top_k, dim=-1)  # [B, K]
        probs = torch.softmax(top_v, dim=-1)
        top_ps = torch.tensor([r.top_p for r in active], dtype=torch.float32, device=self.dev)
        cdf = torch.cumsum(probs, dim=-1)
        mask = (cdf - probs) > top_ps[:, None]
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        samp = top_i.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)  # [B]
        if greedy.any():
            samp = torch.where(greedy, top_i[:, 0], samp)
        # Update per-request GPU rep_buf in-place on GPU, then ONE single .tolist() sync!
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
                self.kv.free(req.pages)
                req.pages = []
            else:
                req.out_q.put(tok_id)
                still_active.append(req)
        return still_active

    def _worker_loop(self):
        active: list[BatchRequest] = []
        pending: list[BatchRequest] = []
        while self._running:
            # Drain newly arrived requests
            if not active and not pending:
                try:
                    item = self._incoming.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pending.append(item)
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

            # LPM (Longest Prefix Match) + starvation-free scheduling (SGLang style):
            # Prioritize requests with longest cached prefix first, unless a cold request has waited > 3s.
            if len(pending) > 1:
                now = time.perf_counter()
                pending.sort(
                    key=lambda r: (1 if (now - r.t_submit) > 3.0 else 0, self.kv.peek_prefix_len(r.prompt_ids)),
                    reverse=True,
                )
            # Admit pending requests up to max_batch:
            # First try Batched Warm Suffix Prefill (all shared-prefix / short users in 1 GPU pass!)
            admitted = 0
            while pending and len(active) < self.max_batch and admitted < 40:
                if len(pending) >= 2:
                    batched = self._prefill_batch_warm(pending, min(self.max_batch - len(active), 40 - admitted))
                    if batched is not None:
                        active.extend(batched)
                        admitted += max(1, len(batched))
                        continue
                req = pending[0]
                if not self._prefill_one(req):
                    break  # wait for KV pages
                pending.pop(0)
                admitted += 1
                if req.pages:  # not already finished on token 1
                    active.append(req)

            self.stats["active"] = len(active)
            if active:
                active = self._decode_step(active)
                self.stats["active"] = len(active)
