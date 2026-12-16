"""Dual-Tier Sparse KV Paging for 64K–256K+ context on 8 GB VRAM.

Combines ideas from Quest (bounding-box page landmarks), ArkVale (GPU KV page cache with
temporal locality), ShadowKV (CPU-offloaded INT8 KV), and WiSP (co-designed with MoE expert paging):

  - CPU pinned RAM : full INT8 KV history [L, max_pages, Hk, P, D] + fp16 scales (~12.2 GiB for 256K).
  - GPU index      : per-page key bounding boxes k_min/k_max [L, Hk, max_pages, D] bf16 (~0.19 GiB for 256K, P=128).
  - GPU page cache : small per-layer LRU pool of `gpu_pages` INT8 KV pages (e.g. 64 pages = 8K tokens = ~0.38 GiB).
  - Active tail    : slot 0 per layer holds the currently growing page; flushed to CPU when full.

Total GPU VRAM for 256K context = ~0.57 GiB (42x smaller than 24 GiB BF16 KV!), leaving ~1,300+
MoE expert slots resident on an 8 GB card while preserving Needle-in-a-Haystack recall from anywhere
in the 256K window!
"""

from collections import OrderedDict

import torch
import torch.nn.functional as F

from .kernels import paged_gqa_decode_int8, rope_decode


def quant_kv_int8(t: torch.Tensor):
    """Symmetric per-token, per-head INT8 quantization: [..., D] -> (int8 [..., D], fp16 [...])."""
    f = t.float()
    s = (f.abs().amax(dim=-1).clamp_min(1e-5) / 127.0).to(torch.float16)
    q = (f / s.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, s


class SparsePagedKV:
    """Two-tier (GPU LRU page cache + CPU pinned INT8 store) with Quest min/max page index."""

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_tokens: int = 262144,
        page_size: int = 128,
        gpu_pages: int = 64,
        top_k_pages: int = 24,
        sink_pages: int = 1,
        recent_pages: int = 4,
        device: str = "cuda",
        pin: bool = True,
    ):
        assert max_tokens % page_size == 0
        assert gpu_pages >= top_k_pages + sink_pages + recent_pages + 2, "gpu_pages too small for active set"
        self.L, self.Hk, self.D = n_layers, n_kv_heads, head_dim
        self.max_tokens = max_tokens
        self.P = page_size
        self.max_pages = max_tokens // page_size
        self.gpu_pages = gpu_pages
        self.top_k_pages = top_k_pages
        self.sink_pages = sink_pages
        self.recent_pages = recent_pages
        self.dev = torch.device(device)
        self.cuda = self.dev.type == "cuda"
        use_pin = pin and self.cuda

        # ---- Host (CPU pinned RAM) full INT8 KV store ----
        # Stored as [L, max_pages, Hk, P, D] so each page is a single contiguous DMA block!
        try:
            self.host_k = torch.empty((self.L, self.max_pages, self.Hk, self.P, self.D), dtype=torch.int8, pin_memory=use_pin)
            self.host_v = torch.empty((self.L, self.max_pages, self.Hk, self.P, self.D), dtype=torch.int8, pin_memory=use_pin)
            self.host_ks = torch.empty((self.L, self.max_pages, self.Hk, self.P), dtype=torch.float16, pin_memory=use_pin)
            self.host_vs = torch.empty((self.L, self.max_pages, self.Hk, self.P), dtype=torch.float16, pin_memory=use_pin)
            self.pinned = use_pin
        except RuntimeError:
            self.host_k = torch.empty((self.L, self.max_pages, self.Hk, self.P, self.D), dtype=torch.int8)
            self.host_v = torch.empty((self.L, self.max_pages, self.Hk, self.P, self.D), dtype=torch.int8)
            self.host_ks = torch.empty((self.L, self.max_pages, self.Hk, self.P), dtype=torch.float16)
            self.host_vs = torch.empty((self.L, self.max_pages, self.Hk, self.P), dtype=torch.float16)
            self.pinned = False

        # ---- GPU Quest bounding-box index (k_min, k_max per page) ----
        self.k_min = torch.full((self.L, self.Hk, self.max_pages, self.D), 1e4, dtype=torch.bfloat16, device=self.dev)
        self.k_max = torch.full((self.L, self.Hk, self.max_pages, self.D), -1e4, dtype=torch.bfloat16, device=self.dev)

        # ---- GPU active KV page cache ----
        # Slot 0 of every layer is reserved for the currently-growing tail page.
        # Slots [1, gpu_pages) are managed by per-layer O(1) LRU.
        self.gpu_k = torch.zeros((self.L, self.gpu_pages, self.Hk, self.P, self.D), dtype=torch.int8, device=self.dev)
        self.gpu_v = torch.zeros((self.L, self.gpu_pages, self.Hk, self.P, self.D), dtype=torch.int8, device=self.dev)
        self.gpu_ks = torch.zeros((self.L, self.gpu_pages, self.Hk, self.P), dtype=torch.float16, device=self.dev)
        self.gpu_vs = torch.zeros((self.L, self.gpu_pages, self.Hk, self.P), dtype=torch.float16, device=self.dev)

        self.page2slot = [OrderedDict() for _ in range(self.L)]  # page_id -> gpu_slot in [1..gpu_pages-1]
        self.slot2page = [[-1] * self.gpu_pages for _ in range(self.L)]
        self.free_slots = [list(range(self.gpu_pages - 1, 0, -1)) for _ in range(self.L)]
        self.copy_stream = torch.cuda.Stream(self.dev) if self.cuda else None

        self.pos = 0
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(kv_hits=0, kv_misses=0, kv_h2d_bytes=0, kv_pages_attended=0, kv_calls=0)

    def clear(self):
        self.pos = 0
        self.k_min.fill_(1e4)
        self.k_max.fill_(-1e4)
        self.page2slot = [OrderedDict() for _ in range(self.L)]
        self.slot2page = [[-1] * self.gpu_pages for _ in range(self.L)]
        self.free_slots = [list(range(self.gpu_pages - 1, 0, -1)) for _ in range(self.L)]
        self.reset_stats()

    @property
    def gpu_bytes(self):
        return (
            self.k_min.numel() * self.k_min.element_size() * 2
            + self.gpu_k.numel() * 2
            + self.gpu_ks.numel() * 2 * 2
        )

    @property
    def host_bytes(self):
        return self.host_k.numel() * 2 + self.host_ks.numel() * 2 * 2

    def _evict_or_alloc(self, l: int, protected_slots: set):
        if self.free_slots[l]:
            return self.free_slots[l].pop()
        p2s = self.page2slot[l]
        for pid, s in p2s.items():
            if s not in protected_slots:
                del p2s[pid]
                self.slot2page[l][s] = -1
                return s
        raise RuntimeError(f"KV page cache exhausted at layer {l}")

    def _ensure_pages(self, l: int, page_ids: list[int]) -> list[int]:
        """Make all historical `page_ids` resident in GPU slots [1..gpu_pages-1]. Returns aligned slot list."""
        p2s = self.page2slot[l]
        slots = [None] * len(page_ids)
        prot = set()
        misses = []
        for idx, pid in enumerate(page_ids):
            s = p2s.get(pid)
            if s is not None:
                p2s.move_to_end(pid)
                slots[idx] = s
                prot.add(s)
                self.stats["kv_hits"] += 1
            else:
                misses.append((idx, pid))
        if misses:
            page_bytes = 2 * self.Hk * self.P * (self.D + 2)
            for idx, pid in misses:
                s = self._evict_or_alloc(l, prot)
                p2s[pid] = s
                self.slot2page[l][s] = pid
                slots[idx] = s
                prot.add(s)
                self.gpu_k[l, s].copy_(self.host_k[l, pid], non_blocking=True)
                self.gpu_v[l, s].copy_(self.host_v[l, pid], non_blocking=True)
                self.gpu_ks[l, s].copy_(self.host_ks[l, pid], non_blocking=True)
                self.gpu_vs[l, s].copy_(self.host_vs[l, pid], non_blocking=True)
                self.stats["kv_misses"] += 1
                self.stats["kv_h2d_bytes"] += page_bytes
        return slots

    def _select_pages(self, l: int, q: torch.Tensor, n_hist_pages: int) -> list[int]:
        """Quest upper-bound page selection: sink + recent + top-K highest upper-bound pages."""
        if n_hist_pages == 0:
            return []
        budget = self.sink_pages + self.recent_pages + self.top_k_pages
        if n_hist_pages <= budget:
            return list(range(n_hist_pages))
        # Mandatory pages: sink [0..sink_pages) and recent [n_hist_pages - recent_pages .. n_hist_pages)
        sink_end = min(self.sink_pages, n_hist_pages)
        rec_start = max(sink_end, n_hist_pages - self.recent_pages)
        mandatory = list(range(0, sink_end)) + list(range(rec_start, n_hist_pages))
        if rec_start <= sink_end or self.top_k_pages <= 0:
            return mandatory

        # Exact Quest upper-bound via 2 tiny Tensor-Core BMMs (zero 4D broadcast allocation!):
        # max(q*kmin, q*kmax) == max(q, 0)*kmax + min(q, 0)*kmin
        # q: [1, Hq, Q, D] -> [Hk, G*Q, D]
        Hq, Q, D = q.shape[1], q.shape[2], q.shape[3]
        G = Hq // self.Hk
        qg = q.reshape(self.Hk, G * Q, D)
        kmin = self.k_min[l, :, sink_end:rec_start, :].transpose(1, 2)  # [Hk, D, M]
        kmax = self.k_max[l, :, sink_end:rec_start, :].transpose(1, 2)
        ub = torch.bmm(qg.clamp_min(0), kmax) + torch.bmm(qg.clamp_max(0), kmin)  # [Hk, G*Q, M]
        page_scores = ub.amax(dim=(0, 1))  # [M] max across all query heads & query positions
        k_sel = min(self.top_k_pages, page_scores.numel())
        top_idx = torch.topk(page_scores, k_sel, sorted=False).indices.cpu().tolist()
        selected = sorted(mandatory + [sink_end + i for i in top_idx])
        return selected

    @torch.no_grad()
    def write_chunk(self, l: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        """Write prefill chunk k, v: [1, Hk, T, D] bf16 starting at `start_pos` into host store + GPU index + active tail."""
        T = k.shape[2]
        P = self.P
        k_bh = k[0]  # [Hk, T, D]
        v_bh = v[0]
        kq, ks = quant_kv_int8(k_bh)
        vq, vs = quant_kv_int8(v_bh)
        off = 0
        while off < T:
            pos = start_pos + off
            pid = pos // P
            in_p = pos % P
            take = min(P - in_p, T - off)
            # Update Quest bounding boxes on GPU
            k_slice = k_bh[:, off : off + take, :]
            self.k_min[l, :, pid, :] = torch.minimum(self.k_min[l, :, pid, :], k_slice.amin(dim=1))
            self.k_max[l, :, pid, :] = torch.maximum(self.k_max[l, :, pid, :], k_slice.amax(dim=1))
            # Write to GPU tail slot 0 if this is the latest page; if page completes, flush to host + cache!
            self.gpu_k[l, 0, :, in_p : in_p + take, :].copy_(kq[:, off : off + take, :])
            self.gpu_v[l, 0, :, in_p : in_p + take, :].copy_(vq[:, off : off + take, :])
            self.gpu_ks[l, 0, :, in_p : in_p + take].copy_(ks[:, off : off + take])
            self.gpu_vs[l, 0, :, in_p : in_p + take].copy_(vs[:, off : off + take])
            if in_p + take == P:
                # Completed a full page -> save to pinned CPU RAM
                self.host_k[l, pid].copy_(self.gpu_k[l, 0])
                self.host_v[l, pid].copy_(self.gpu_v[l, 0])
                self.host_ks[l, pid].copy_(self.gpu_ks[l, 0])
                self.host_vs[l, pid].copy_(self.gpu_vs[l, 0])
                # Also admit directly into GPU LRU cache if free slots exist (avoids immediate re-fetch)
                if self.free_slots[l]:
                    s = self.free_slots[l].pop()
                    self.page2slot[l][pid] = s
                    self.slot2page[l][s] = pid
                    self.gpu_k[l, s].copy_(self.gpu_k[l, 0])
                    self.gpu_v[l, s].copy_(self.gpu_v[l, 0])
                    self.gpu_ks[l, s].copy_(self.gpu_ks[l, 0])
                    self.gpu_vs[l, s].copy_(self.gpu_vs[l, 0])
            off += take

    @torch.no_grad()
    def decode_attn(self, l: int, q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor, pos: int, scale: float):
        """Append 1 token (k_new, v_new: [1,Hk,1,D]) at `pos`, recall sparse KV pages, and compute GQA attention."""
        P = self.P
        pid = pos // P
        in_p = pos % P

        # 1. Quantize & write new token into active tail slot 0 + update Quest index
        k1 = k_new[0, :, 0, :]  # [Hk, D]
        v1 = v_new[0, :, 0, :]
        kq, ks = quant_kv_int8(k1)
        vq, vs = quant_kv_int8(v1)
        self.gpu_k[l, 0, :, in_p, :].copy_(kq)
        self.gpu_v[l, 0, :, in_p, :].copy_(vq)
        self.gpu_ks[l, 0, :, in_p].copy_(ks)
        self.gpu_vs[l, 0, :, in_p].copy_(vs)
        self.k_min[l, :, pid, :] = torch.minimum(self.k_min[l, :, pid, :], k1)
        self.k_max[l, :, pid, :] = torch.maximum(self.k_max[l, :, pid, :], k1)

        # 2. Select historical pages [0..pid-1] via Quest upper bound + ensure resident in GPU cache
        hist_pages = self._select_pages(l, q, pid)
        hist_slots = self._ensure_pages(l, hist_pages) if hist_pages else []
        all_slots = hist_slots + [0]  # slot 0 = active tail page (valid up to in_p + 1)
        slots_t = torch.tensor(all_slots, dtype=torch.int32, device=self.dev)

        self.stats["kv_calls"] += 1
        self.stats["kv_pages_attended"] += len(all_slots)

        # 3. Fused Triton Paged INT8 GQA Decode Attention
        out = paged_gqa_decode_int8(
            q, self.gpu_k[l], self.gpu_v[l], self.gpu_ks[l], self.gpu_vs[l], slots_t, in_p + 1, scale
        )

        # 4. If the tail page just became full, flush it to CPU RAM & cache slot so slot 0 is ready for next page
        if in_p + 1 == P:
            self.host_k[l, pid].copy_(self.gpu_k[l, 0], non_blocking=True)
            self.host_v[l, pid].copy_(self.gpu_v[l, 0], non_blocking=True)
            self.host_ks[l, pid].copy_(self.gpu_ks[l, 0], non_blocking=True)
            self.host_vs[l, pid].copy_(self.gpu_vs[l, 0], non_blocking=True)
            s = self._evict_or_alloc(l, set(hist_slots))
            self.page2slot[l][pid] = s
            self.slot2page[l][s] = pid
            self.gpu_k[l, s].copy_(self.gpu_k[l, 0])
            self.gpu_v[l, s].copy_(self.gpu_v[l, 0])
            self.gpu_ks[l, s].copy_(self.gpu_ks[l, 0])
            self.gpu_vs[l, s].copy_(self.gpu_vs[l, 0])

        return out

    @torch.no_grad()
    def fill_synthetic_history(self, n_tokens: int, seed: int = 0):
        """Populate `n_tokens` of realistic-distribution KV history directly into host store + GPU index
        (for fast 64K–256K decode throughput & needle-in-a-haystack benchmarking)."""
        assert n_tokens % self.P == 0 and n_tokens <= self.max_tokens
        n_pages = n_tokens // self.P
        g = torch.Generator(device=self.dev).manual_seed(seed)
        # Generate a small reusable pool of realistic random pages on GPU, then tile into host RAM
        pool_n = min(16, n_pages)
        kp = (torch.randn((pool_n, self.Hk, self.P, self.D), generator=g, device=self.dev) * 0.5).to(torch.bfloat16)
        vp = (torch.randn((pool_n, self.Hk, self.P, self.D), generator=g, device=self.dev) * 0.5).to(torch.bfloat16)
        kmin_p = kp.amin(dim=2)  # [pool_n, Hk, D]
        kmax_p = kp.amax(dim=2)
        kq_p, ks_p = quant_kv_int8(kp)
        vq_p, vs_p = quant_kv_int8(vp)
        kq_c, ks_c = kq_p.cpu(), ks_p.cpu()
        vq_c, vs_c = vq_p.cpu(), vs_p.cpu()
        for l in range(self.L):
            for p in range(n_pages):
                src = (p + l) % pool_n
                self.host_k[l, p].copy_(kq_c[src])
                self.host_v[l, p].copy_(vq_c[src])
                self.host_ks[l, p].copy_(ks_c[src])
                self.host_vs[l, p].copy_(vs_c[src])
                self.k_min[l, :, p, :].copy_(kmin_p[src])
                self.k_max[l, :, p, :].copy_(kmax_p[src])
        self.pos = n_tokens


class SparsePagedDecoder:
    """Qwen3-MoE decoder using SparsePagedKV (supports 64K–256K context on 8 GB VRAM) + WiSP expert paging."""

    def __init__(self, model, rt, kv: SparsePagedKV, miss_skip_thresh: float = 0.0, sub_ratio: float = 0.0):
        self.model, self.rt, self.kv = model, rt, kv
        cfg = model.config
        self.L, self.H = cfg.num_hidden_layers, cfg.hidden_size
        self.Hq, self.Hk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or self.H // self.Hq
        self.G = self.Hq // self.Hk
        self.layers = list(model.model.layers)
        self.k = self.layers[0].mlp.top_k
        self.E = self.layers[0].mlp.E if hasattr(self.layers[0].mlp, "E") else cfg.num_experts
        self.dev = model.model.embed_tokens.weight.device
        self.dt = model.model.embed_tokens.weight.dtype
        self.miss_skip_thresh = float(miss_skip_thresh)
        self.sub_ratio = float(sub_ratio)
        self.cand_k = min(2 * self.k, self.E) if self.sub_ratio > 0 else self.k
        self.min_keep = max(1, self.k // 2)
        self.meta_host = torch.zeros(2 * self.k, dtype=torch.float32, pin_memory=self.dev.type == "cuda")
        self.meta_dev = torch.zeros(2 * self.k, dtype=torch.float32, device=self.dev)
        # Precompute cos/sin lazily or up to kv.max_tokens using model.rotary_emb
        self._rot_pos = torch.zeros((1, 1), dtype=torch.long, device=self.dev)

    def _rotary(self, positions: torch.Tensor):
        """positions: [1, T] long on device -> (cos, sin) [1, T, D]."""
        dummy = torch.empty((1, 1, self.H), dtype=self.dt, device=self.dev)
        return self.model.model.rotary_emb(dummy, positions)

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, start: int = None, chunk: int = 512):
        """Chunked prefill writing directly into SparsePagedKV (uses local+sparse GPU pages so memory stays O(1))."""
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        start = self.kv.pos if start is None else start
        ids = ids.reshape(-1).to(self.dev)
        Hq, Hk, D, G = self.Hq, self.Hk, self.D, self.G
        logits = None
        for c0 in range(0, ids.numel(), chunk):
            part = ids[c0 : c0 + chunk]
            T, s0 = part.numel(), start + c0
            h = self.model.model.embed_tokens(part.view(1, T))
            pos_ids = torch.arange(s0, s0 + T, device=self.dev)[None]
            cos, sin = self._rotary(pos_ids)
            for i, L in enumerate(self.layers):
                at = L.self_attn
                xn = L.input_layernorm(h)
                q = at.q_norm(at.q_proj(xn).view(1, T, Hq, D)).transpose(1, 2)
                k = at.k_norm(at.k_proj(xn).view(1, T, Hk, D)).transpose(1, 2)
                v = at.v_proj(xn).view(1, T, Hk, D).transpose(1, 2)
                q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
                self.kv.write_chunk(i, k, v, s0)
                # Attend to current chunk causally (+ recent resident pages if s0 > 0)
                # For short-to-medium prefill (< 4096) or chunk-local prefill:
                scale = getattr(at, "scaling", D**-0.5)
                if s0 == 0:
                    outs = []
                    for g in range(Hk):
                        kk = k[:, g : g + 1].expand(1, G, T, D).contiguous()
                        vv = v[:, g : g + 1].expand(1, G, T, D).contiguous()
                        outs.append(
                            F.scaled_dot_product_attention(
                                q[:, g * G : (g + 1) * G].contiguous(), kk, vv, is_causal=True, scale=scale
                            )
                        )
                    o = torch.cat(outs, 1).transpose(1, 2).reshape(1, T, Hq * D)
                else:
                    # Gather top-K historical pages using the last 32 query tokens (preserves question queries!)
                    q_rep = q[:, :, -min(32, T) :, :]
                    n_hp = s0 // self.kv.P
                    hp = self.kv._select_pages(i, q_rep, n_hp)
                    hs = self.kv._ensure_pages(i, hp) if hp else []
                    ks_list, vs_list = [], []
                    for s in hs:
                        ks_list.append(self.kv.gpu_k[i, s].to(self.dt) * self.kv.gpu_ks[i, s, :, :, None].to(self.dt))
                        vs_list.append(self.kv.gpu_v[i, s].to(self.dt) * self.kv.gpu_vs[i, s, :, :, None].to(self.dt))
                    # Include any partial tokens in tail page before s0
                    rem = s0 % self.kv.P
                    if rem > 0:
                        ks_list.append(
                            self.kv.gpu_k[i, 0, :, :rem].to(self.dt) * self.kv.gpu_ks[i, 0, :, :rem, None].to(self.dt)
                        )
                        vs_list.append(
                            self.kv.gpu_v[i, 0, :, :rem].to(self.dt) * self.kv.gpu_vs[i, 0, :, :rem, None].to(self.dt)
                        )
                    ks_list.append(k[0])
                    vs_list.append(v[0])
                    k_all = torch.cat(ks_list, dim=1).unsqueeze(0)  # [1, Hk, Lk, D]
                    v_all = torch.cat(vs_list, dim=1).unsqueeze(0)
                    Lk = k_all.shape[2]
                    past_len = Lk - T
                    mask = torch.ones((T, Lk), dtype=torch.bool, device=self.dev)
                    mask[:, past_len:] = torch.tril(torch.ones((T, T), dtype=torch.bool, device=self.dev))
                    outs = []
                    for g in range(Hk):
                        kk = k_all[:, g : g + 1].expand(1, G, Lk, D).contiguous()
                        vv = v_all[:, g : g + 1].expand(1, G, Lk, D).contiguous()
                        outs.append(
                            F.scaled_dot_product_attention(
                                q[:, g * G : (g + 1) * G].contiguous(), kk, vv, attn_mask=mask, scale=scale
                            )
                        )
                    o = torch.cat(outs, 1).transpose(1, 2).reshape(1, T, Hq * D)
                h = h + at.o_proj(o)
                y = L.mlp(L.post_attention_layernorm(h))
                h = h + (y[0] if isinstance(y, tuple) else y)
            logits = self.model.lm_head(self.model.model.norm(h[:, -1:])).view(1, -1)
        self.kv.pos = start + ids.numel()
        return logits

    @torch.no_grad()
    def next(self, token: torch.Tensor):
        """1-token decode at `self.kv.pos` using SparsePagedKV + fused 3/4-bit MoE + optional CAM-Hybrid/Prefetch."""
        from .kernels import moe_decode_q3_fast, moe_decode_q4_fast

        pos = self.kv.pos
        assert pos < self.kv.max_tokens, "context full"
        self._rot_pos[0, 0] = pos
        cos, sin = self._rotary(self._rot_pos)
        h = self.model.model.embed_tokens(token.reshape(1, 1).to(self.dev))
        Hq, Hk, D, H = self.Hq, self.Hk, self.D, self.H
        rt, cache, k, ck = self.rt, self.rt.cache, self.k, self.cand_k
        fn = moe_decode_q4_fast if cache.store.bits == 4 else moe_decode_q3_fast
        do_pf = bool(getattr(rt, "prefetch", False))

        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            xn = L.input_layernorm(h)
            q = at.q_norm(at.q_proj(xn).view(1, 1, Hq, D)).transpose(1, 2)
            kk = at.k_norm(at.k_proj(xn).view(1, 1, Hk, D)).transpose(1, 2)
            v = at.v_proj(xn).view(1, 1, Hk, D).transpose(1, 2).contiguous()
            q, kk = rope_decode(q, kk, cos, sin)
            scale = getattr(at, "scaling", D**-0.5)
            o = self.kv.decode_attn(i, q, kk, v, pos, scale)
            h = h + at.o_proj(o.reshape(1, 1, Hq * D))

            xn2 = L.post_attention_layernorm(h)
            xflat = xn2.view(1, H)
            rw = F.softmax(F.linear(xflat, blk.gate.weight), dim=1, dtype=torch.float32)
            rw, sel = torch.topk(rw, ck, dim=-1)
            if blk.norm_topk and ck == k:
                rw = (rw / rw.sum(dim=-1, keepdim=True)).to(xn2.dtype)
            parts = [sel.float(), rw.float()]
            if do_pf and blk.next_gate is not None:
                parts.append(torch.topk(F.linear(xflat, blk.next_gate.weight), k, dim=-1).indices.float())
            row = torch.cat(parts, 1).cpu()[0].tolist()

            ex = [int(v) for v in row[:k]]
            wt = list(row[ck : ck + k])
            base = i * self.E
            st = rt.stats
            st["layer_calls"] += 1

            if self.sub_ratio > 0.0 or self.miss_skip_thresh > 0.0:
                core = cache.core
                raw_sum = sum(wt) or 1.0
                norm_wt = [w / raw_sum for w in wt] if ck > k else wt
                active = [True] * k
                kept = k
                backups = []
                if self.sub_ratio > 0.0 and ck > k:
                    cset = set(ex)
                    for idx in range(k, ck):
                        ce = int(row[idx])
                        if ce not in cset and core.lookup(base + ce) is not None:
                            backups.append((ce, row[ck + idx]))
                b_used = [False] * len(backups)
                for j in range(k - 1, 0, -1):
                    if core.lookup(base + ex[j]) is not None:
                        continue
                    replaced = False
                    if backups:
                        tp = self.sub_ratio * wt[j]
                        for bi, (ce, cp) in enumerate(backups):
                            if not b_used[bi] and cp >= tp:
                                ex[j], wt[j] = ce, cp
                                b_used[bi] = True
                                st["sub_misses"] = st.get("sub_misses", 0) + 1
                                replaced = True
                                break
                    if replaced:
                        continue
                    if self.miss_skip_thresh > 0.0 and kept > self.min_keep and norm_wt[j] < self.miss_skip_thresh:
                        active[j] = False
                        wt[j] = 0.0
                        kept -= 1
                        st["skipped_misses"] = st.get("skipped_misses", 0) + 1
                if blk.norm_topk:
                    sw = sum(w for w, a in zip(wt, active, strict=True) if a)
                    if sw > 0.0:
                        wt = [w / sw if a else 0.0 for w, a in zip(wt, active, strict=True)]
                act_idx = [j for j in range(k) if active[j]]
                act_slots = cache.ensure([base + ex[j] for j in act_idx])
                slots = [act_slots[0]] * k
                for pa, j in enumerate(act_idx):
                    slots[j] = act_slots[pa]
                prot_slots = list(act_slots)
            else:
                slots = cache.ensure([base + e for e in ex])
                prot_slots = list(slots)

            hn = self.meta_host.numpy()
            hn[:k] = slots
            hn[k:] = wt
            self.meta_dev.copy_(self.meta_host, non_blocking=True)
            y = fn(cache.gpu, self.meta_dev, xn2.view(H), k, cache.store.n, H, blk.I, cache.store.group)
            st["gpu_experts"] += k
            if do_pf and blk.next_gate is not None:
                nb = (i + 1) * self.E
                pf_off = 2 * ck
                st["prefetched"] += cache.prefetch([nb + int(e) for e in set(row[pf_off : pf_off + k])], prot_slots)
            h = h + y.view(1, 1, H)

        self.kv.pos = pos + 1
        return self.model.lm_head(self.model.model.norm(h)).view(1, -1)
