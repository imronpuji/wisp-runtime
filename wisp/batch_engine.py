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

import queue
import threading
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .kernels import (
    batched_kv_append_int8,
    batched_paged_gqa_decode_int8,
    moe_decode_q4_batched,
)


def _quant_kv_int8(t: torch.Tensor):
    """t: [..., D] bf16 -> (int8 [..., D], fp16 [...])."""
    f = t.float()
    sc = (f.abs().amax(dim=-1).clamp_min(1e-5) / 127.0).to(torch.float16)
    q = (f / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, sc


class SharedPagedKV:
    """Unified GPU INT8 KV page pool shared dynamically across all concurrent users."""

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
        self.gpu_bytes = self.gpu_pool.numel()

    def num_free(self) -> int:
        return len(self.free_pages)

    def alloc(self, n: int) -> list[int] | None:
        if len(self.free_pages) < n:
            return None
        return [self.free_pages.pop() for _ in range(n)]

    def free(self, pages: list[int]):
        self.free_pages.extend(pages)

    @torch.no_grad()
    def write_prefill(self, l: int, k: torch.Tensor, v: torch.Tensor, pages: list[int]):
        """Write prefill k, v: [1, Hk, T, D] bf16 into physical `pages` of layer `l`."""
        T, P = k.shape[2], self.P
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
            idx = torch.tensor(pages[:n_full], dtype=torch.long, device=self.dev)
            self.gpu_pool[l].index_copy_(0, idx, buf)
        rem = T - n_full * P
        if rem > 0:
            pg = self.gpu_pool[l, pages[n_full]]
            pg[: self.v_off].view(torch.int8).view(self.Hk, P, self.D)[:, :rem].copy_(kq[:, n_full * P :])
            pg[self.v_off : self.ks_off].view(torch.int8).view(self.Hk, P, self.D)[:, :rem].copy_(vq[:, n_full * P :])
            pg[self.ks_off : self.vs_off].view(torch.float16).view(self.Hk, P)[:, :rem].copy_(ks[:, n_full * P :])
            pg[self.vs_off : self.vs_off + self.Hk * P * 2].view(torch.float16).view(self.Hk, P)[:, :rem].copy_(
                vs[:, n_full * P :]
            )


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
        self.MAX_BT = 128  # up to 128 * 64 = 8,192 tokens/user inside CUDA graphs
        self.buckets = sorted({b for b in (1, 2, 4, 5, 8, 10, 12, 16, 20, 24, 30, 32, 40) if b <= max_batch} | {max_batch})
        self.tok_buf = torch.zeros(max_batch, dtype=torch.long, device=self.dev)
        self.wpos_buf = torch.zeros(max_batch, dtype=torch.int32, device=self.dev)
        self.slen_buf = torch.ones(max_batch, dtype=torch.int32, device=self.dev)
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
        self.stats = {"requests": 0, "tokens": 0, "steps": 0, "active": 0}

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
    def _prefill_one(self, req: BatchRequest) -> bool:
        """Prefill one new request and write its INT8 KV pages into SharedPagedKV."""
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        T = len(req.prompt_ids)
        P = self.kv.P
        n_pages = (T + P - 1) // P
        pages = self.kv.alloc(n_pages)
        if pages is None:
            return False  # wait for KV pages to free up
        req.pages = pages
        req.rep_buf = torch.empty(128, dtype=torch.long, device=self.dev)

        ids_t = torch.tensor(req.prompt_ids, dtype=torch.long, device=self.dev)
        h = self.model.model.embed_tokens(ids_t.view(1, T))
        pos = torch.arange(T, device=self.dev)[None]
        cos, sin = self.model.model.rotary_emb(self._rot_dummy, pos)
        Hq, Hk, D, H, K, I = self.Hq, self.Hk, self.D, self.H, self.k, self.I
        c = self.rt.cache
        n = c.store.n
        grp = c.store.group

        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            xn = L.input_layernorm(h)
            if hasattr(at, "qkv_proj"):
                qkv = at.qkv_proj(xn)
                qr, kr, vr = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                q = at.q_norm(qr.view(1, T, Hq, D)).transpose(1, 2)
                kk = at.k_norm(kr.view(1, T, Hk, D)).transpose(1, 2)
                v = vr.view(1, T, Hk, D).transpose(1, 2)
            else:
                q = at.q_norm(at.q_proj(xn).view(1, T, Hq, D)).transpose(1, 2)
                kk = at.k_norm(at.k_proj(xn).view(1, T, Hk, D)).transpose(1, 2)
                v = at.v_proj(xn).view(1, T, Hk, D).transpose(1, 2)
            q, kk = m.apply_rotary_pos_emb(q, kk, cos, sin)
            self.kv.write_prefill(i, kk, v, pages)
            scale = getattr(at, "scaling", D**-0.5)
            o = F.scaled_dot_product_attention(q, kk, v, is_causal=True, scale=scale, enable_gqa=True)
            o = o.transpose(1, 2).reshape(1, T, Hq * D)
            hm = h + at.o_proj(o)
            xn2 = L.post_attention_layernorm(hm).view(T, H)
            rw = F.softmax(F.linear(xn2, blk.gate.weight), dim=-1, dtype=torch.float32)
            rw, sel = torch.topk(rw, K, dim=-1)
            if blk.norm_topk:
                rw = rw / rw.sum(dim=-1, keepdim=True)
            slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(T, K)
            # If any expert isn't in VRAM (e.g. <24GB mode), ensure on CPU cache
            if (slots < 0).any():
                self.rt.cache.ensure([i * self.E + int(e) for e in sel.unique().tolist()])
                self._sync_slot_table()
                slots = self.slot_table[i].index_select(0, sel.reshape(-1)).view(T, K)
            y = moe_decode_q4_batched(c.gpu, slots, rw, xn2, n, H, I, grp)
            h = hm + y.view(1, T, H)

        logits = self.model.lm_head(self.model.model.norm(h[:, -1:])).view(-1)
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

            # Admit pending requests up to max_batch (up to 8 per cycle for fast burst ramp-up)
            admitted = 0
            while pending and len(active) < self.max_batch and admitted < 8:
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
