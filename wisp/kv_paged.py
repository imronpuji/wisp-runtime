"""Dual-Tier Sparse KV Paging with Flat 1-DMA Pages, CUDA-Graphed Decode & Periodic Quest Re-Scoring.

Synthesizes 2024–2026 long-context KV offloading research:
  - Quest (ICML 2024) & ArkVale (NeurIPS 2024): per-page bounding-volume digests (k_min/k_max) + recallable CPU paging.
  - TidalDecode (ICLR 2025): position-persistent sparse attention (reusing recalled KV pages across consecutive steps).
  - ShadowKV (ICML 2025) & RetroInfer (2025): INT8 offloaded KV store in pinned host RAM + GPU hot page cache.
  - WiSP (June 2026): co-designed MoE expert paging + KV cache under 8 GB VRAM.

Flat 1-DMA page layout (one contiguous uint8 row per page):
  [ K_i8: Hk*P*D | V_i8: Hk*P*D | Ks_f16: Hk*P*2 | Vs_f16: Hk*P*2 ]
"""

import os
from collections import OrderedDict

import torch
import torch.nn.functional as F

from .kernels import (
    fused_add_rmsnorm,
    fused_qknorm_rope_kv_int8,
    kv_append_int4,
    kv_append_int8,
    paged_gqa_decode_int4,
    paged_gqa_decode_int8,
    rope_bdr_decode,
    rope_decode,
)


def make_hadamard_bdr(block: int = 32, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
    """Normalized orthogonal symmetric Sylvester Hadamard matrix H_b (H^T = H, H^2 = I) for SAW-INT4 BDR."""
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h * (block**-0.5)
    return h.to(device=device, dtype=dtype).contiguous()


def apply_bdr(x: torch.Tensor, h_mat: torch.Tensor) -> torch.Tensor:
    """Apply Block-Diagonal Hadamard Rotation (SAW-INT4 arXiv:2604.19157) along last dim D."""
    b = h_mat.shape[0]
    shape = x.shape
    return torch.matmul(x.reshape(*shape[:-1], shape[-1] // b, b), h_mat).reshape(shape)


def quant_kv_int8(t: torch.Tensor):
    """Symmetric per-token, per-head INT8 quantization: [..., D] -> (int8 [..., D], fp16 [...])."""
    s = (t.abs().amax(dim=-1).clamp_min(1e-5) * (1.0 / 127.0)).to(torch.float16)
    inv = (1.0 / s.to(t.dtype)).unsqueeze(-1)
    q = (t * inv).round_().clamp_(-127, 127).to(torch.int8)
    return q, s


def quant_kv_int4(t: torch.Tensor):
    """Symmetric per-token, per-head split-half packed INT4: [..., D] -> (uint8 [..., D//2], fp16 [...])."""
    D = t.shape[-1]
    hd = D // 2
    s = (t.abs().amax(dim=-1).clamp_min(1e-5) * (1.0 / 7.0)).to(torch.float16)
    inv = (1.0 / s.to(t.dtype)).unsqueeze(-1)
    u4 = ((t * inv).round_().clamp_(-7, 7) + 8).to(torch.uint8)
    packed = u4[..., :hd] | (u4[..., hd:] << 4)
    return packed, s


def dequant_kv_int4(packed: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack split-half INT4 [..., D//2] uint8 + fp16 scale [...] -> [..., D] dtype."""
    lo = (packed & 0x0F).to(dtype) - 8.0
    hi = (packed >> 4).to(dtype) - 8.0
    return torch.cat([lo, hi], dim=-1) * s.to(dtype).unsqueeze(-1)


class SparsePagedKV:
    """Two-tier (GPU LRU flat-page cache + CPU pinned INT8 store) with Quest min/max page index."""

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
        max_active_pages: int | None = None,
        kv_bits: int = 8,
        kascade_stride: int = 1,
    ):
        assert max_tokens % page_size == 0
        assert kv_bits in (4, 8), f"kv_bits must be 4 or 8, got {kv_bits}"
        base_active = top_k_pages + sink_pages + recent_pages + 1  # +1 for active tail slot 0
        self.max_active = max(base_active, int(max_active_pages or 0))
        assert gpu_pages >= self.max_active + 1, "gpu_pages too small for active set"
        self.L, self.Hk, self.D = n_layers, n_kv_heads, head_dim
        self.kv_bits = int(kv_bits)
        self.kascade_stride = max(1, int(kascade_stride))
        self._anchor_pages: list[int] | None = None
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
        self.kv_dim = self.D if self.kv_bits == 8 else (self.D // 2)
        self.H_rot = make_hadamard_bdr(self.D, device=self.dev, dtype=torch.bfloat16) if self.kv_bits == 4 else None
        self.vo_folded = False

        # Flat 1-DMA byte offsets per page (SAW-INT4 halves KV storage & bandwidth!)
        kv_bytes = self.Hk * self.P * self.kv_dim
        sc_bytes = self.Hk * self.P * 2
        self.v_off = kv_bytes
        self.ks_off = 2 * kv_bytes
        self.vs_off = 2 * kv_bytes + sc_bytes
        self.page_bytes = ((2 * kv_bytes + 2 * sc_bytes) + 15) // 16 * 16

        # ---- Host (CPU pinned RAM) flat 1-DMA INT8 KV store ----
        try:
            self.host_pool = torch.empty((self.L, self.max_pages, self.page_bytes), dtype=torch.uint8, pin_memory=use_pin)
            self.pinned = use_pin
        except RuntimeError:
            self.host_pool = torch.empty((self.L, self.max_pages, self.page_bytes), dtype=torch.uint8)
            self.pinned = False

        # ---- GPU Quest bounding-box index (k_min, k_max per page) ----
        self.k_min = torch.full((self.L, self.Hk, self.max_pages, self.D), 1e4, dtype=torch.bfloat16, device=self.dev)
        self.k_max = torch.full((self.L, self.Hk, self.max_pages, self.D), -1e4, dtype=torch.bfloat16, device=self.dev)

        # ---- GPU active KV page cache (slot 0 = active growing tail, slots [1..gpu_pages-1] = LRU) ----
        self.gpu_pool = torch.zeros((self.L, self.gpu_pages, self.page_bytes), dtype=torch.uint8, device=self.dev)
        self.gpu_rows = [self.gpu_pool[l].unbind(0) for l in range(self.L)]
        self.host_rows = [self.host_pool[l].unbind(0) for l in range(self.L)]

        # Static GPU active-slot tables (read directly by CUDA graphs!)
        self.active_slots = torch.zeros((self.L, self.max_active), dtype=torch.int32, device=self.dev)
        self.active_n = torch.ones((self.L,), dtype=torch.int32, device=self.dev)
        self.active_hist_slots = [[] for _ in range(self.L)]

        self.page2slot = [OrderedDict() for _ in range(self.L)]
        self.slot2page = [[-1] * self.gpu_pages for _ in range(self.L)]
        self.free_slots = [list(range(self.gpu_pages - 1, 0, -1)) for _ in range(self.L)]

        self.pos = 0
        self.layer_sink: list[int] | None = None
        self.layer_top_k: list[int] | None = None
        self.reset_stats()

    def set_pyramid_budgets(self, sink_pin: int | None = None, base_sink: int = 2):
        """PyramidKV (arXiv:2406.02069) + DuoAttention (ICLR 2025) layer-wise KV budgets.

        Lower/middle layers (0 .. L//2 - 1) keep full pinned system+tool sink pages and full
        Quest top-K budget for retrieval; upper layers taper pyramidally to slash KV decode
        bandwidth by ~2x while preserving tool-calling and needle recall.
        """
        cap = min(self.gpu_pages - 1, self.max_active - 1)
        pin = self.sink_pages if sink_pin is None else int(sink_pin)
        max_sink = max(base_sink, cap - self.top_k_pages - self.recent_pages)
        pin = min(max(base_sink, pin), max_sink)
        mid = self.L // 2
        lsink, ltopk = [], []
        for l in range(self.L):
            if l < mid:
                s_l = pin
                k_l = self.top_k_pages
            else:
                frac = (l - mid) / max(1, self.L - 1 - mid)  # 0.0 -> 1.0
                s_min = min(pin, max(base_sink, 4))
                k_min = max(12, self.top_k_pages // 2)
                s_l = int(round(pin * (1.0 - 0.85 * frac)))
                s_l = max(s_min, min(pin, s_l))
                k_l = int(round(self.top_k_pages * (1.0 - 0.50 * frac)))
                k_l = max(k_min, min(self.top_k_pages, k_l))
            lsink.append(s_l)
            ltopk.append(k_l)
        self.sink_pages = pin
        self.layer_sink = lsink
        self.layer_top_k = ltopk

    def _k_view(self, page_u8: torch.Tensor):
        if self.kv_bits == 4:
            return page_u8[: self.v_off].view(self.Hk, self.P, self.kv_dim)
        return page_u8[: self.v_off].view(torch.int8).view(self.Hk, self.P, self.D)

    def _v_view(self, page_u8: torch.Tensor):
        if self.kv_bits == 4:
            return page_u8[self.v_off : self.ks_off].view(self.Hk, self.P, self.kv_dim)
        return page_u8[self.v_off : self.ks_off].view(torch.int8).view(self.Hk, self.P, self.D)

    def _ks_view(self, page_u8: torch.Tensor):
        return page_u8[self.ks_off : self.vs_off].view(torch.float16).view(self.Hk, self.P)

    def _vs_view(self, page_u8: torch.Tensor):
        return page_u8[self.vs_off : self.vs_off + self.Hk * self.P * 2].view(torch.float16).view(self.Hk, self.P)

    def reset_stats(self):
        self.stats = dict(kv_hits=0, kv_misses=0, kv_h2d_bytes=0, kv_pages_attended=0, kv_calls=0, kv_rescores=0)

    def clear(self):
        self.pos = 0
        self.k_min.fill_(1e4)
        self.k_max.fill_(-1e4)
        self.active_slots.zero_()
        self.active_n.fill_(1)
        self.active_hist_slots = [[] for _ in range(self.L)]
        self.page2slot = [OrderedDict() for _ in range(self.L)]
        self.slot2page = [[-1] * self.gpu_pages for _ in range(self.L)]
        self.free_slots = [list(range(self.gpu_pages - 1, 0, -1)) for _ in range(self.L)]
        self.reset_stats()

    def truncate(self, new_pos: int):
        """Safely rewind KV cache to `new_pos <= self.pos` without corrupting tail slot 0 or Quest bounds."""
        if new_pos >= self.pos:
            return
        if new_pos <= 0:
            self.clear()
            return
        P = self.P
        pid = new_pos // P
        in_p = new_pos % P
        old_pid = self.pos // P
        for l in range(self.L):
            if pid < old_pid and in_p > 0:
                self.gpu_rows[l][0].copy_(self.host_pool[l, pid])
            drop = [p for p in self.page2slot[l] if p >= pid]
            for p in drop:
                s = self.page2slot[l].pop(p)
                self.slot2page[l][s] = -1
                self.free_slots[l].append(s)
        reset_from = pid if in_p == 0 else pid + 1
        self.k_min[:, :, reset_from:, :].fill_(1e4)
        self.k_max[:, :, reset_from:, :].fill_(-1e4)
        self.pos = new_pos

    @property
    def gpu_bytes(self):
        return self.k_min.numel() * self.k_min.element_size() * 2 + self.gpu_pool.numel()

    @property
    def host_bytes(self):
        return self.host_pool.numel()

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
        """Make all historical `page_ids` resident in GPU slots [1..gpu_pages-1] using 1 flat DMA copy per miss."""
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
            gr, hr = self.gpu_rows[l], self.host_rows[l]
            for idx, pid in misses:
                s = self._evict_or_alloc(l, prot)
                p2s[pid] = s
                self.slot2page[l][s] = pid
                slots[idx] = s
                prot.add(s)
                gr[s].copy_(hr[pid], non_blocking=True)  # SINGLE flat DMA copy!
                self.stats["kv_misses"] += 1
                self.stats["kv_h2d_bytes"] += self.page_bytes
        return slots

    def _select_pages(self, l: int, q: torch.Tensor, n_hist_pages: int) -> list[int]:
        """Exact Tensor-Core BMM Quest upper-bound page selection: sink + recent + top-K middle pages."""
        if n_hist_pages == 0:
            return []
        s_pages = self.layer_sink[l] if self.layer_sink is not None else self.sink_pages
        k_pages = self.layer_top_k[l] if self.layer_top_k is not None else self.top_k_pages
        budget = s_pages + self.recent_pages + k_pages
        if n_hist_pages <= budget:
            return list(range(n_hist_pages))
        sink_end = min(s_pages, n_hist_pages)
        rec_start = max(sink_end, n_hist_pages - self.recent_pages)
        mandatory = list(range(0, sink_end)) + list(range(rec_start, n_hist_pages))
        if rec_start <= sink_end or k_pages <= 0:
            return mandatory

        Hq, Q, D = q.shape[1], q.shape[2], q.shape[3]
        G = Hq // self.Hk
        qg = q.reshape(self.Hk, G * Q, D)
        kmin = self.k_min[l, :, sink_end:rec_start, :].transpose(1, 2)
        kmax = self.k_max[l, :, sink_end:rec_start, :].transpose(1, 2)
        ub = torch.bmm(qg.clamp_min(0), kmax) + torch.bmm(qg.clamp_max(0), kmin)
        page_scores = ub.amax(dim=(0, 1))
        k_sel = min(k_pages, page_scores.numel())
        top_idx = torch.topk(page_scores, k_sel, sorted=False).indices.cpu().tolist()
        return sorted(mandatory + [sink_end + i for i in top_idx])

    def update_active_table(self, l: int, hist_slots: list[int]):
        """Update static GPU active_slots[l] and active_n[l] (always ending with tail slot 0)."""
        if len(hist_slots) >= self.max_active:
            hist_slots = hist_slots[: self.max_active - 1]
        all_slots = hist_slots + [0]
        n = len(all_slots)
        self.active_hist_slots[l] = hist_slots
        self.active_slots[l, :n].copy_(torch.tensor(all_slots, dtype=torch.int32, device=self.dev), non_blocking=True)
        self.active_n[l] = n

    def flush_tail_page(self, l: int, pid: int):
        """Flush completed tail page (slot 0) to CPU host RAM and admit it into the GPU LRU cache."""
        self.host_rows[l][pid].copy_(self.gpu_rows[l][0], non_blocking=True)
        s = self._evict_or_alloc(l, set(self.active_hist_slots[l]))
        self.page2slot[l][pid] = s
        self.slot2page[l][s] = pid
        self.gpu_rows[l][s].copy_(self.gpu_rows[l][0])

    @torch.no_grad()
    def write_chunk(self, l: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        """Write prefill chunk k, v: [1, Hk, T, D] bf16 starting at `start_pos`.

        Fast vectorized path for page-aligned full pages: packs all full pages in one batched
        GPU buffer and issues ONE non-blocking bulk DMA to pinned host RAM (eliminating 59,232
        synchronous per-page host copies at 79K context).
        """
        T, P = k.shape[2], self.P
        k_bh, v_bh = k[0], v[0]
        if self.kv_bits == 4:
            k_bh = apply_bdr(k_bh, self.H_rot)
            if not self.vo_folded:
                v_bh = apply_bdr(v_bh, self.H_rot)
            kq, ks = quant_kv_int4(k_bh)
            vq, vs = quant_kv_int4(v_bh)
        else:
            kq, ks = quant_kv_int8(k_bh)
            vq, vs = quant_kv_int8(v_bh)
        off = 0

        # Fast path: page-aligned bulk full pages
        if start_pos % P == 0 and T >= P:
            n_full = T // P
            n_tok = n_full * P
            p0 = start_pos // P
            # Batched Quest min/max across all n_full pages in 1 kernel
            kp = k_bh[:, :n_tok, :].view(self.Hk, n_full, P, self.D)
            self.k_min[l, :, p0 : p0 + n_full, :] = torch.minimum(
                self.k_min[l, :, p0 : p0 + n_full, :], kp.amin(dim=2)
            )
            self.k_max[l, :, p0 : p0 + n_full, :] = torch.maximum(
                self.k_max[l, :, p0 : p0 + n_full, :], kp.amax(dim=2)
            )
            # Pack all n_full pages into a single contiguous [n_full, page_bytes] GPU buffer
            buf = torch.empty((n_full, self.page_bytes), dtype=torch.uint8, device=self.dev)
            kv_dt = torch.uint8 if self.kv_bits == 4 else torch.int8
            buf[:, : self.v_off].view(kv_dt).view(n_full, self.Hk, P, self.kv_dim).copy_(
                kq[:, :n_tok, :].view(self.Hk, n_full, P, self.kv_dim).transpose(0, 1)
            )
            buf[:, self.v_off : self.ks_off].view(kv_dt).view(n_full, self.Hk, P, self.kv_dim).copy_(
                vq[:, :n_tok, :].view(self.Hk, n_full, P, self.kv_dim).transpose(0, 1)
            )
            buf[:, self.ks_off : self.vs_off].view(torch.float16).view(n_full, self.Hk, P).copy_(
                ks[:, :n_tok].view(self.Hk, n_full, P).transpose(0, 1)
            )
            buf[:, self.vs_off : self.page_bytes].view(torch.float16).view(n_full, self.Hk, P).copy_(
                vs[:, :n_tok].view(self.Hk, n_full, P).transpose(0, 1)
            )
            # ONE non-blocking bulk DMA to host pinned RAM!
            self.host_pool[l, p0 : p0 + n_full].copy_(buf, non_blocking=True)
            # Admit into free GPU slots if available
            n_free = len(self.free_slots[l])
            if n_free > 0:
                admit = min(n_full, n_free)
                dst_slots = [self.free_slots[l].pop() for _ in range(admit)]
                for j, s in enumerate(dst_slots):
                    self.page2slot[l][p0 + j] = s
                    self.slot2page[l][s] = p0 + j
                idx_t = torch.tensor(dst_slots, dtype=torch.long, device=self.dev)
                self.gpu_pool[l].index_copy_(0, idx_t, buf[:admit])
            off = n_tok

        if off >= T:
            return

        tail = self.gpu_rows[l][0]
        tk, tv, tks, tvs = self._k_view(tail), self._v_view(tail), self._ks_view(tail), self._vs_view(tail)
        while off < T:
            pos = start_pos + off
            pid = pos // P
            in_p = pos % P
            take = min(P - in_p, T - off)
            k_slice = k_bh[:, off : off + take, :]
            self.k_min[l, :, pid, :] = torch.minimum(self.k_min[l, :, pid, :], k_slice.amin(dim=1))
            self.k_max[l, :, pid, :] = torch.maximum(self.k_max[l, :, pid, :], k_slice.amax(dim=1))
            tk[:, in_p : in_p + take, :].copy_(kq[:, off : off + take, :])
            tv[:, in_p : in_p + take, :].copy_(vq[:, off : off + take, :])
            tks[:, in_p : in_p + take].copy_(ks[:, off : off + take])
            tvs[:, in_p : in_p + take].copy_(vs[:, off : off + take])
            if in_p + take == P:
                self.host_rows[l][pid].copy_(tail, non_blocking=True)
                if self.free_slots[l]:
                    s = self.free_slots[l].pop()
                    self.page2slot[l][pid] = s
                    self.slot2page[l][s] = pid
                    self.gpu_rows[l][s].copy_(tail)
            off += take

    @torch.no_grad()
    def decode_attn(
        self,
        l: int,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos: int,
        scale: float,
        rotated_qk: bool = False,
    ):
        """Standalone eager 1-token decode attention (SAW-INT4 + FOSCAR / INT8 + Kascade anchor reuse)."""
        P = self.P
        pid, in_p = pos // P, pos % P
        ctl = torch.tensor([0, pos, pid, in_p], dtype=torch.int64, device=self.dev)
        if self.kv_bits == 4:
            q_in = q if rotated_qk else apply_bdr(q, self.H_rot)
            k_in = k_new if rotated_qk else apply_bdr(k_new, self.H_rot)
            v_in = v_new if self.vo_folded else apply_bdr(v_new, self.H_rot)
            kv_append_int4(
                k_in, v_in, self.gpu_pool[l], self.k_min[l], self.k_max[l], ctl, P, self.v_off, self.ks_off, self.vs_off
            )
        else:
            q_in = q
            kv_append_int8(
                k_new, v_new, self.gpu_pool[l], self.k_min[l], self.k_max[l], ctl, P, self.v_off, self.ks_off, self.vs_off
            )

        # Kascade (Microsoft Research 2025) cross-layer anchor index reuse
        if self.kascade_stride > 1 and (l % self.kascade_stride != 0) and self._anchor_pages is not None:
            hist_pages = self._anchor_pages
        else:
            hist_pages = self._select_pages(l, q_in, pid)
            if self.kascade_stride > 1:
                self._anchor_pages = hist_pages
            self.stats["kv_rescores"] += 1

        hist_slots = self._ensure_pages(l, hist_pages) if hist_pages else []
        self.update_active_table(l, hist_slots)
        self.stats["kv_calls"] += 1
        self.stats["kv_pages_attended"] += len(hist_slots) + 1
        fn = paged_gqa_decode_int4 if self.kv_bits == 4 else paged_gqa_decode_int8
        out = fn(
            q_in,
            self.gpu_pool[l],
            self.active_slots[l],
            self.active_n[l : l + 1],
            ctl[3:4],
            scale,
            self.Hk,
            P,
            self.v_off,
            self.ks_off,
            self.vs_off,
        )
        if self.kv_bits == 4 and not self.vo_folded:
            out = apply_bdr(out, self.H_rot)
        if in_p + 1 == P:
            self.flush_tail_page(l, pid)
        return out

    @torch.no_grad()
    def save_prefix(self, base_path: str, ids: list[int]) -> int:
        """Persist full INT8 KV pages + Quest min/max index to disk/tmpfs (LMCache / Mooncake style).

        Returns number of persisted tokens (multiple of page_size).
        """
        import os

        n_full = min(len(ids), self.pos) // self.P
        if n_full <= 0:
            return 0
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        tmp_bin = base_path + ".bin.tmp"
        tmp_meta = base_path + ".meta.tmp"
        with open(tmp_bin, "wb") as f:
            for l in range(self.L):
                f.write(memoryview(self.host_pool[l, :n_full].numpy()))
        torch.save(
            {
                "ids": list(ids[: n_full * self.P]),
                "n_full": n_full,
                "P": self.P,
                "L": self.L,
                "k_min": self.k_min[:, :, :n_full, :].cpu(),
                "k_max": self.k_max[:, :, :n_full, :].cpu(),
            },
            tmp_meta,
        )
        os.replace(tmp_bin, base_path + ".bin")
        os.replace(tmp_meta, base_path + ".meta")
        return n_full * self.P

    @torch.no_grad()
    def load_prefix(self, base_path: str, max_pages: int | None = None) -> list[int]:
        """Restore persisted INT8 KV pages + Quest index directly into pinned host_rows (<1s for 79K!)."""
        meta = torch.load(base_path + ".meta", map_location="cpu", weights_only=False)
        saved_n = int(meta["n_full"])
        assert meta["P"] == self.P and meta["L"] == self.L, "KV snapshot geometry mismatch"
        n_load = saved_n if max_pages is None else min(saved_n, max_pages)
        self.clear()
        if n_load <= 0:
            return []
        row_bytes = self.page_bytes
        saved_layer_bytes = saved_n * row_bytes
        load_layer_bytes = n_load * row_bytes
        with open(base_path + ".bin", "rb") as f:
            for l in range(self.L):
                if n_load < saved_n:
                    f.seek(l * saved_layer_bytes)
                buf = memoryview(self.host_pool[l, :n_load].numpy()).cast("B")
                n_read = f.readinto(buf)
                assert n_read == load_layer_bytes, f"Short read on layer {l}: {n_read} vs {load_layer_bytes}"
        self.k_min[:, :, :n_load, :].copy_(meta["k_min"][:, :, :n_load, :], non_blocking=True)
        self.k_max[:, :, :n_load, :].copy_(meta["k_max"][:, :, :n_load, :], non_blocking=True)
        self.pos = n_load * self.P
        return meta["ids"][: n_load * self.P]

    @torch.no_grad()
    def fill_synthetic_history(self, n_tokens: int, seed: int = 0):
        """Populate `n_tokens` of realistic-distribution KV history into flat host store + GPU index."""
        assert n_tokens % self.P == 0 and n_tokens <= self.max_tokens
        n_pages = n_tokens // self.P
        g = torch.Generator(device=self.dev).manual_seed(seed)
        pool_n = min(16, n_pages)
        kp = (torch.randn((pool_n, self.Hk, self.P, self.D), generator=g, device=self.dev) * 0.5).to(torch.bfloat16)
        vp = (torch.randn((pool_n, self.Hk, self.P, self.D), generator=g, device=self.dev) * 0.5).to(torch.bfloat16)
        if self.kv_bits == 4:
            kp = apply_bdr(kp, self.H_rot)
            vp = apply_bdr(vp, self.H_rot)
            kmin_p, kmax_p = kp.amin(dim=2), kp.amax(dim=2)
            kq_p, ks_p = quant_kv_int4(kp)
            vq_p, vs_p = quant_kv_int4(vp)
        else:
            kmin_p, kmax_p = kp.amin(dim=2), kp.amax(dim=2)
            kq_p, ks_p = quant_kv_int8(kp)
            vq_p, vs_p = quant_kv_int8(vp)
        # Pack `pool_n` flat pages once on CPU
        packed = torch.zeros((pool_n, self.page_bytes), dtype=torch.uint8)
        for j in range(pool_n):
            self._k_view(packed[j]).copy_(kq_p[j].cpu())
            self._v_view(packed[j]).copy_(vq_p[j].cpu())
            self._ks_view(packed[j]).copy_(ks_p[j].cpu())
            self._vs_view(packed[j]).copy_(vs_p[j].cpu())
        for l in range(self.L):
            hr = self.host_rows[l]
            for p in range(n_pages):
                src = (p + l) % pool_n
                hr[p].copy_(packed[src])
                self.k_min[l, :, p, :].copy_(kmin_p[src])
                self.k_max[l, :, p, :].copy_(kmax_p[src])
        self.pos = n_tokens


class SparsePagedDecoder:
    """CUDA-Graphed Qwen3-MoE decoder with SparsePagedKV (128K–256K on 8 GB VRAM) + Periodic Quest Re-Scoring."""

    def __init__(
        self,
        model,
        rt,
        kv: SparsePagedKV,
        use_graph: bool = True,
        rescore_every: int = 4,
        miss_skip_thresh: float = 0.0,
        sub_ratio: float = 0.0,
        zero_sync: bool = False,
        max_admit_per_tok: int = 16,
    ):
        self.model, self.rt, self.kv = model, rt, kv
        cfg = model.config
        self.L, self.H = cfg.num_hidden_layers, cfg.hidden_size
        self.Hq, self.Hk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or self.H // self.Hq
        self.G = self.Hq // self.Hk
        self.layers = list(model.model.layers)
        self.k = self.layers[0].mlp.top_k
        self.E = self.layers[0].mlp.E if hasattr(self.layers[0].mlp, "E") else cfg.num_experts
        self.I = self.layers[0].mlp.I if hasattr(self.layers[0].mlp, "I") else cfg.moe_intermediate_size
        self.dev = model.model.norm.weight.device
        self.dt = model.model.norm.weight.dtype
        self.cuda = self.dev.type == "cuda"
        self.use_graph = use_graph and self.cuda
        self.rescore_every = max(1, int(rescore_every))
        self.miss_skip_thresh = float(miss_skip_thresh)
        self.sub_ratio = float(sub_ratio)
        self.zero_sync = bool(zero_sync)
        self.max_admit_per_tok = int(max_admit_per_tok)
        self.cand_k = min(2 * self.k, self.E) if self.sub_ratio > 0 else self.k
        self.min_keep = max(1, self.k // 2)
        self.norm_topk = bool(getattr(self.layers[0].mlp, "norm_topk", True))
        self.prefetch = bool(rt is not None and getattr(rt, "prefetch", False))

        # Static buffers for CUDA-graphed fast steps
        d = dict(device=self.dev, dtype=self.dt)
        self.ctl = torch.zeros(4, dtype=torch.int64, device=self.dev)  # [token, pos, pid, in_p]
        self.hm = torch.zeros(1, 1, self.H, **d)
        self.xn = torch.zeros(1, 1, self.H, **d)
        self.logits = torch.zeros(1, cfg.vocab_size, **d)
        row_len = 2 * self.cand_k + (self.k if self.prefetch else 0)
        self.row = torch.zeros(1, row_len, dtype=torch.float32, device=self.dev)
        self.row_host = torch.zeros(1, row_len, dtype=torch.float32, pin_memory=self.cuda)
        self.meta_host = torch.zeros(2 * self.k, dtype=torch.float32, pin_memory=self.cuda)
        self.meta_dev = torch.zeros(2 * self.k, dtype=torch.float32, device=self.dev)
        self.slot_table = torch.full((self.L, self.E), -1, dtype=torch.int32, device=self.dev)
        self.slot_table_host = torch.full((self.L, self.E), -1, dtype=torch.int32, pin_memory=self.cuda)
        self.trace_dev = torch.zeros((self.L, self.k), dtype=torch.int32, device=self.dev)
        self.trace_host = torch.zeros((self.L, self.k), dtype=torch.int32, pin_memory=self.cuda)
        self._rot_dummy = torch.zeros((1, 1, self.H), **d)

        if kv.kv_bits == 4:
            from .int8_linear import fold_hadamard_vo

            fold_hadamard_vo(model, kv.H_rot)
            kv.vo_folded = True

        self.graphs, self.full_graph, self._key = None, None, None
        self._active_valid = False
        self._last_hit_rate = 1.0
        self._steps_since_rescore = self.rescore_every  # force rescore on first decode token after prefill!

    def _rotary(self, positions: torch.Tensor):
        return self.model.model.rotary_emb(self._rot_dummy, positions)

    @staticmethod
    def _unpack_linear(mod, dt: torch.dtype):
        if hasattr(mod, "scale"):
            return mod.weight.to(dt) * mod.scale.to(dt).unsqueeze(1), mod.bias
        return mod.weight, mod.bias

    @torch.no_grad()
    def _prefill_attn_chunk(
        self, i: int, at, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, s0: int, m, qkvo=None
    ):
        """Run attention + write_chunk for one [1, T, H] slice of layer `i`."""
        T = h.shape[1]
        Hq, Hk, D, P = self.Hq, self.Hk, self.D, self.kv.P
        xn = self.layers[i].input_layernorm(h)
        if qkvo is not None:
            (wq, bq), (wk, bk), (wv, bv), (wo, bo) = qkvo
            q = at.q_norm(F.linear(xn, wq, bq).view(1, T, Hq, D)).transpose(1, 2)
            k = at.k_norm(F.linear(xn, wk, bk).view(1, T, Hk, D)).transpose(1, 2)
            v = F.linear(xn, wv, bv).view(1, T, Hk, D).transpose(1, 2)
        else:
            q = at.q_norm(at.q_proj(xn).view(1, T, Hq, D)).transpose(1, 2)
            k = at.k_norm(at.k_proj(xn).view(1, T, Hk, D)).transpose(1, 2)
            v = at.v_proj(xn).view(1, T, Hk, D).transpose(1, 2)
        q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
        self.kv.write_chunk(i, k, v, s0)
        scale = getattr(at, "scaling", D**-0.5)
        if s0 == 0:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
            o = o.transpose(1, 2).reshape(1, T, Hq * D)
        else:
            use_i4 = self.kv.kv_bits == 4
            q_att = apply_bdr(q, self.kv.H_rot) if use_i4 else q
            q_rep = q_att[:, :, -min(32, T) :, :]
            n_hp = s0 // P
            hp = self.kv._select_pages(i, q_rep, n_hp)
            hs = self.kv._ensure_pages(i, hp) if hp else []
            ks_list, vs_list = [], []
            if hs:
                # Vectorized bulk gather + dequant of all selected Quest pages in 1 GPU op!
                idx_t = torch.as_tensor(hs, dtype=torch.long, device=self.dev)
                pgs = self.kv.gpu_pool[i].index_select(0, idx_t)
                M = len(hs)
                ks = pgs[:, self.kv.ks_off : self.kv.vs_off].view(torch.float16).view(M, Hk, P)
                vs = pgs[:, self.kv.vs_off : self.kv.page_bytes].view(torch.float16).view(M, Hk, P)
                if use_i4:
                    kp = pgs[:, : self.kv.v_off].view(M, Hk, P, self.kv.kv_dim)
                    vp = pgs[:, self.kv.v_off : self.kv.ks_off].view(M, Hk, P, self.kv.kv_dim)
                    ks_list.append(dequant_kv_int4(kp, ks, self.dt).transpose(0, 1).reshape(Hk, M * P, D))
                    vs_list.append(dequant_kv_int4(vp, vs, self.dt).transpose(0, 1).reshape(Hk, M * P, D))
                else:
                    kq = pgs[:, : self.kv.v_off].view(torch.int8).view(M, Hk, P, D).to(self.dt)
                    vq = pgs[:, self.kv.v_off : self.kv.ks_off].view(torch.int8).view(M, Hk, P, D).to(self.dt)
                    ks_list.append((kq * ks.to(self.dt).unsqueeze(-1)).transpose(0, 1).reshape(Hk, M * P, D))
                    vs_list.append((vq * vs.to(self.dt).unsqueeze(-1)).transpose(0, 1).reshape(Hk, M * P, D))
            rem = s0 % P
            if rem > 0:
                pg0 = self.kv.gpu_rows[i][0]
                if use_i4:
                    ks_list.append(dequant_kv_int4(self.kv._k_view(pg0)[:, :rem], self.kv._ks_view(pg0)[:, :rem], self.dt))
                    vs_list.append(dequant_kv_int4(self.kv._v_view(pg0)[:, :rem], self.kv._vs_view(pg0)[:, :rem], self.dt))
                else:
                    ks_list.append(
                        self.kv._k_view(pg0)[:, :rem].to(self.dt) * self.kv._ks_view(pg0)[:, :rem].to(self.dt).unsqueeze(-1)
                    )
                    vs_list.append(
                        self.kv._v_view(pg0)[:, :rem].to(self.dt) * self.kv._vs_view(pg0)[:, :rem].to(self.dt).unsqueeze(-1)
                    )
            if not ks_list:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
            else:
                G = Hq // Hk
                qc = q_att.contiguous()
                k_cur = apply_bdr(k, self.kv.H_rot) if use_i4 else k
                v_cur = apply_bdr(v, self.kv.H_rot) if (use_i4 and not self.kv.vo_folded) else v
                kp_c = torch.cat(ks_list, dim=1).unsqueeze(0)
                vp_c = torch.cat(vs_list, dim=1).unsqueeze(0)
                kp_e = kp_c.repeat_interleave(G, dim=1) if G > 1 else kp_c
                vp_e = vp_c.repeat_interleave(G, dim=1) if G > 1 else vp_c
                kse = k_cur.repeat_interleave(G, dim=1) if G > 1 else k_cur
                vse = v_cur.repeat_interleave(G, dim=1) if G > 1 else v_cur
                _flash = torch.ops.aten._scaled_dot_product_flash_attention
                op_, lse_p, *_ = _flash(qc, kp_e, vp_e, 0.0, False, False, scale=scale)
                os_, lse_s, *_ = _flash(qc, kse, vse, 0.0, True, False, scale=scale)
                Mx = torch.maximum(lse_p, lse_s)
                wa = torch.exp(lse_p - Mx).unsqueeze(-1)
                wb = torch.exp(lse_s - Mx).unsqueeze(-1)
                o = ((op_.float() * wa + os_.float() * wb) / (wa + wb)).to(q.dtype)
                if use_i4 and not self.kv.vo_folded:
                    o = apply_bdr(o, self.kv.H_rot)
            o = o.transpose(1, 2).reshape(1, T, Hq * D)
        if qkvo is not None:
            return h + F.linear(o, wo, bo)
        return h + at.o_proj(o)

    @torch.no_grad()
    def prefill_layer_first(self, ids: torch.Tensor, start: int = None, chunk: int = 2048):
        """Layer-First Pipelined MoE Prefill (MoE-Lightning ASPLOS 2025 / CGOPipe style).

        Instead of streaming all 14.3 GiB of experts once per chunk (N/chunk full model reloads),
        streams each layer's experts ONCE across the entire sequence with async next-layer PCIe
        prefetch overlapped with compute, and executes grouped Tensor-Core GEMMs per expert.
        Hidden states live in pinned host RAM (0 extra VRAM even at 128K tokens).
        """
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        start = self.kv.pos if start is None else start
        ids = ids.reshape(-1)
        N = ids.numel()
        cache = self.rt.cache
        E, k, H, I = self.E, self.k, self.H, self.I

        # Keep H and X resident on GPU when they fit within ~700 MiB (up to ~90K tokens on 8 GB VRAM!)
        # Eliminates 6,144 CPU fancy-index gathers + Xeon BF16 index_add_ loops (100x faster HBM2e gather/scatter!).
        # Above ~90K tokens, automatically falls back to pinned host RAM (0 extra VRAM).
        hx_bytes = 2 * N * H * 2
        gpu_hx = self.cuda and (hx_bytes <= 700 * 1024 * 1024)
        if gpu_hx:
            H_buf = torch.empty((N, H), dtype=self.dt, device=self.dev)
            X_buf = torch.empty((N, H), dtype=self.dt, device=self.dev)
        else:
            H_buf = torch.empty((N, H), dtype=self.dt, pin_memory=self.cuda)
            X_buf = torch.empty((N, H), dtype=self.dt, pin_memory=self.cuda)
        sel_all = torch.empty((N, k), dtype=torch.int64, device=self.dev if gpu_hx else "cpu")
        rw_all = torch.empty((N, k), dtype=self.dt, device=self.dev if gpu_hx else "cpu")

        # Embed input tokens into H_buf
        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            part = ids[c0:c1].to(self.dev, non_blocking=True)
            emb = self.model.model.embed_tokens(part.view(1, -1))[0]
            H_buf[c0:c1].copy_(emb, non_blocking=not gpu_hx)

        # Precompute rotary cos/sin per chunk once (reused across all 48 layers!)
        rot_chunks = []
        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            pos_ids = torch.arange(start + c0, start + c1, device=self.dev)[None]
            rot_chunks.append(self._rotary(pos_ids))

        # Kick off async prefetch of layer 0's experts while layer 0 attention runs
        can_hold_layer = cache.nslots >= E
        can_prefetch_next = cache.nslots >= 2 * E
        if can_hold_layer:
            cache.prefetch(list(range(E)), [])

        flat_tok_base = torch.arange(N, dtype=torch.int64, device=self.dev if gpu_hx else "cpu").repeat_interleave(k)
        exp_batch = 4 if gpu_hx else (8 if can_hold_layer else max(1, min(8, cache.nslots // 2)))
        tok_subbatch = 8192
        _prof = os.environ.get("WISP_PROF_PHASES") == "1"
        _evs = [] if _prof else None

        for i, L in enumerate(self.layers):
            if _prof:
                _ea = torch.cuda.Event(enable_timing=True); _ea.record()
            at, blk = L.self_attn, L.mlp
            # Dequantize layer i's INT8 attention weights ONCE across all chunks (~18 MiB temp)
            qkvo = (
                self._unpack_linear(at.q_proj, self.dt),
                self._unpack_linear(at.k_proj, self.dt),
                self._unpack_linear(at.v_proj, self.dt),
                self._unpack_linear(at.o_proj, self.dt),
            )
            # ---- Phase A: Chunked Attention + Router (writes directly to SparsePagedKV) ----
            for ci, c0 in enumerate(range(0, N, chunk)):
                c1 = min(N, c0 + chunk)
                T = c1 - c0
                h = H_buf[c0:c1].unsqueeze(0) if gpu_hx else H_buf[c0:c1].to(self.dev, non_blocking=True).unsqueeze(0)
                cos, sin = rot_chunks[ci]
                hm = self._prefill_attn_chunk(i, at, h, cos, sin, start + c0, m, qkvo=qkvo)
                xn2 = L.post_attention_layernorm(hm)
                rw = F.softmax(F.linear(xn2.view(T, H), blk.gate.weight), dim=1, dtype=torch.float32)
                rw, sel = torch.topk(rw, k, dim=-1)
                if blk.norm_topk:
                    rw = rw / rw.sum(dim=-1, keepdim=True)
                if gpu_hx:
                    sel_all[c0:c1].copy_(sel)
                    rw_all[c0:c1].copy_(rw.to(self.dt))
                    H_buf[c0:c1].copy_(hm[0])
                    X_buf[c0:c1].copy_(xn2[0])
                else:
                    sel_all[c0:c1].copy_(sel, non_blocking=True)
                    rw_all[c0:c1].copy_(rw.to(self.dt), non_blocking=True)
                    H_buf[c0:c1].copy_(hm[0], non_blocking=True)
                    X_buf[c0:c1].copy_(xn2[0], non_blocking=True)
            del qkvo
            if not gpu_hx and self.cuda:
                torch.cuda.synchronize()

            if _prof:
                _eb = torch.cuda.Event(enable_timing=True); _eb.record(); _evs.append(("attn_router", _ea, _eb))
            # ---- Phase B: Expert-First Grouped MoE (1x PCIe + 1x dequant per expert!) ----
            flat_e = sel_all.reshape(-1)
            order = torch.argsort(flat_e)
            counts = torch.bincount(flat_e, minlength=E).tolist()
            sorted_tok = flat_tok_base[order]
            sorted_w = rw_all.reshape(-1)[order]

            offsets = [0] * E
            acc = 0
            for e in range(E):
                offsets[e] = acc
                acc += counts[e]
            active = [e for e in range(E) if counts[e] > 0]
            base = i * E
            self.rt.stats["layer_calls"] += 1

            def _run_expert_batch(eb, slots):
                Ws = cache.weights(slots)
                if gpu_hx:
                    for e, W3 in zip(eb, Ws, strict=True):
                        cnt = counts[e]
                        o0 = offsets[e]
                        W_g = W3[0].view(I, H)
                        W_u = W3[1].view(I, H)
                        W_d = W3[2].view(H, I)
                        for t0 in range(0, cnt, tok_subbatch):
                            t1 = min(cnt, t0 + tok_subbatch)
                            tidx = sorted_tok[o0 + t0 : o0 + t1]
                            we = sorted_w[o0 + t0 : o0 + t1]
                            xe = X_buf.index_select(0, tidx)
                            y = F.linear(F.silu(F.linear(xe, W_g)) * F.linear(xe, W_u), W_d) * we.unsqueeze(-1)
                            H_buf.index_add_(0, tidx, y)
                        self.rt.stats["gpu_experts"] += 1
                else:
                    pending = []
                    for e, W3 in zip(eb, Ws, strict=True):
                        cnt = counts[e]
                        o0 = offsets[e]
                        W_g = W3[0].view(I, H)
                        W_u = W3[1].view(I, H)
                        W_d = W3[2].view(H, I)
                        for t0 in range(0, cnt, tok_subbatch):
                            t1 = min(cnt, t0 + tok_subbatch)
                            tidx = sorted_tok[o0 + t0 : o0 + t1]
                            we = sorted_w[o0 + t0 : o0 + t1].to(self.dev, non_blocking=True)
                            xe = X_buf[tidx].to(self.dev, non_blocking=True)
                            y = F.linear(F.silu(F.linear(xe, W_g)) * F.linear(xe, W_u), W_d) * we.unsqueeze(-1)
                            pending.append((tidx, y.to("cpu", non_blocking=True)))
                        self.rt.stats["gpu_experts"] += 1
                    if self.cuda:
                        torch.cuda.synchronize()
                    for tidx, y_cpu in pending:
                        H_buf.index_add_(0, tidx, y_cpu)

            if can_hold_layer:
                # Layer i was prefetched during layer i-1 MoE -> near-100% cache hit!
                slots = cache.ensure([base + e for e in active])
                # Overlap PCIe DMA of layer i+1 with GPU compute of layer i!
                if can_prefetch_next and i + 1 < self.L:
                    nb = (i + 1) * E
                    self.rt.stats["prefetched"] += cache.prefetch([nb + e for e in range(E)], list(slots))
                for b0 in range(0, len(active), exp_batch):
                    _run_expert_batch(active[b0 : b0 + exp_batch], slots[b0 : b0 + exp_batch])
            else:
                for b0 in range(0, len(active), exp_batch):
                    eb = active[b0 : b0 + exp_batch]
                    slots = cache.ensure([base + e for e in eb])
                    _run_expert_batch(eb, slots)

            if _prof:
                _ec = torch.cuda.Event(enable_timing=True); _ec.record(); _evs.append(("moe", _eb, _ec))
        if _prof:
            torch.cuda.synchronize()
            _ta = sum(a.elapsed_time(b) for n, a, b in _evs if n == "attn_router") / 1000
            _tb = sum(a.elapsed_time(b) for n, a, b in _evs if n == "moe") / 1000
            print(f"[wisp-prof] N={N} attn_router={_ta:.2f}s moe={_tb:.2f}s total={_ta+_tb:.2f}s", flush=True)
        last_h = H_buf[-1:].unsqueeze(0) if gpu_hx else H_buf[-1:].to(self.dev).unsqueeze(0)
        logits = self.model.lm_head(self.model.model.norm(last_h)).view(1, -1)
        self.kv.pos = start + N
        self._active_valid = False
        self._steps_since_rescore = self.rescore_every
        return logits

    @torch.no_grad()
    def prefill(self, ids: torch.Tensor, start: int = None, chunk: int = 512, layer_first: bool = True):
        """Prefill writing directly into SparsePagedKV.

        Automatically uses Layer-First Pipelined MoE Prefill when `ids.numel() > chunk`
        (eliminating redundant PCIe reloads of experts across chunks).
        """
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        start = self.kv.pos if start is None else start
        ids = ids.reshape(-1)
        if layer_first and ids.numel() > chunk:
            return self.prefill_layer_first(ids, start=start, chunk=chunk)

        ids = ids.to(self.dev)
        logits = None
        for c0 in range(0, ids.numel(), chunk):
            part = ids[c0 : c0 + chunk]
            T, s0 = part.numel(), start + c0
            h = self.model.model.embed_tokens(part.view(1, T))
            pos_ids = torch.arange(s0, s0 + T, device=self.dev)[None]
            cos, sin = self._rotary(pos_ids)
            for i, L in enumerate(self.layers):
                h = self._prefill_attn_chunk(i, L.self_attn, h, cos, sin, s0, m)
                y = L.mlp(L.post_attention_layernorm(h))
                h = h + (y[0] if isinstance(y, tuple) else y)
            logits = self.model.lm_head(self.model.model.norm(h[:, -1:])).view(1, -1)
        self.kv.pos = start + ids.numel()
        self._active_valid = False
        self._steps_since_rescore = self.rescore_every  # force fresh Quest selection on next decode token
        return logits

    @torch.no_grad()
    def verify_tokens(self, ids: torch.Tensor, start: int = None) -> torch.Tensor:
        """Fast multi-token speculative verification pass (T = 2..8 tokens) -> [T, vocab] logits.

        Amortizes KV page gathering, attention, and MoE expert PCIe/dequant across all T tokens
        in a single pass (SpecMoEOff arXiv:2508.21706 / SuffixDecoding).
        """
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        start = self.kv.pos if start is None else start
        ids = ids.reshape(-1).to(self.dev)
        T = ids.numel()
        h = self.model.model.embed_tokens(ids.view(1, T))
        pos_ids = torch.arange(start, start + T, device=self.dev)[None]
        cos, sin = self._rotary(pos_ids)
        old_thr = self.rt.cpu_threshold
        self.rt.cpu_threshold = max(old_thr, T)
        try:
            for i, L in enumerate(self.layers):
                h = self._prefill_attn_chunk(i, L.self_attn, h, cos, sin, start, m)
                y = L.mlp(L.post_attention_layernorm(h))
                h = h + (y[0] if isinstance(y, tuple) else y)
        finally:
            self.rt.cpu_threshold = old_thr
        # Compute lm_head 1 row at a time so Int8Linear uses zero-materialization Triton int8_gemv (saves 594 MiB!)
        hn = self.model.model.norm(h)[0]
        logits = torch.cat([self.model.lm_head(hn[j : j + 1]) for j in range(T)], dim=0)
        self.kv.pos = start + T
        self._active_valid = False
        self._steps_since_rescore = self.rescore_every
        return logits

    # ---- CUDA-graphed fast path (reuses static kv.active_slots, zero KV host sync!) ----
    def _attn_router_graph(self, i, h):
        L, kv = self.layers[i], self.kv
        at, blk = L.self_attn, L.mlp
        Hq, Hk, D, H, k, ck = self.Hq, self.Hk, self.D, self.H, self.k, self.cand_k
        xn = L.input_layernorm(h)
        if hasattr(at, "qkv_proj"):
            qkv = at.qkv_proj(xn)
            q_raw, k_raw, v_raw = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
            q = at.q_norm(q_raw.view(1, 1, Hq, D)).transpose(1, 2)
            kk = at.k_norm(k_raw.view(1, 1, Hk, D)).transpose(1, 2)
            v = v_raw.view(1, 1, Hk, D).transpose(1, 2).contiguous()
        else:
            q = at.q_norm(at.q_proj(xn).view(1, 1, Hq, D)).transpose(1, 2)
            kk = at.k_norm(at.k_proj(xn).view(1, 1, Hk, D)).transpose(1, 2)
            v = at.v_proj(xn).view(1, 1, Hk, D).transpose(1, 2).contiguous()
        cos, sin = self._rotary(self.ctl[1:2].view(1, 1))
        scale = getattr(at, "scaling", D**-0.5)
        if kv.kv_bits == 4:
            q_in, k_in = rope_bdr_decode(q, kk, cos, sin, kv.H_rot)
            v_in = v if kv.vo_folded else apply_bdr(v, kv.H_rot)
            kv_append_int4(
                k_in, v_in, kv.gpu_pool[i], kv.k_min[i], kv.k_max[i], self.ctl, kv.P, kv.v_off, kv.ks_off, kv.vs_off
            )
            o = paged_gqa_decode_int4(
                q_in,
                kv.gpu_pool[i],
                kv.active_slots[i],
                kv.active_n[i : i + 1],
                self.ctl[3:4],
                scale,
                Hk,
                kv.P,
                kv.v_off,
                kv.ks_off,
                kv.vs_off,
            )
            if not kv.vo_folded:
                o = apply_bdr(o, kv.H_rot)
        else:
            q, kk = rope_decode(q, kk, cos, sin)
            kv_append_int8(
                kk, v, kv.gpu_pool[i], kv.k_min[i], kv.k_max[i], self.ctl, kv.P, kv.v_off, kv.ks_off, kv.vs_off
            )
            o = paged_gqa_decode_int8(
                q,
                kv.gpu_pool[i],
                kv.active_slots[i],
                kv.active_n[i : i + 1],
                self.ctl[3:4],
                scale,
                Hk,
                kv.P,
                kv.v_off,
                kv.ks_off,
                kv.vs_off,
            )
        hm = h + at.o_proj(o.reshape(1, 1, Hq * D))
        xn2 = L.post_attention_layernorm(hm)
        rw = F.softmax(F.linear(xn2.view(1, H), blk.gate.weight), dim=1, dtype=torch.float32)
        rw, sel = torch.topk(rw, ck, dim=-1)
        if blk.norm_topk and ck == k:
            rw = (rw / rw.sum(dim=-1, keepdim=True)).to(xn2.dtype)
        parts = [sel.float(), rw.float()]
        if self.prefetch:
            ng = getattr(blk, "next_gate", None)
            parts.append(
                torch.topk(F.linear(xn2.view(1, H), ng.weight), k, dim=-1).indices.float()
                if ng is not None
                else torch.zeros(1, k, device=self.dev)
            )
        self.hm.copy_(hm)
        self.xn.copy_(xn2)
        self.row.copy_(torch.cat(parts, 1))

    def _moe(self, i):
        from .kernels import moe_decode_q3_fast, moe_decode_q4_fast

        c = self.rt.cache
        fn = moe_decode_q4_fast if c.store.bits == 4 else moe_decode_q3_fast
        y = fn(
            c.gpu, self.meta_dev, self.xn.view(self.H), self.k, c.store.n, self.H, self.layers[i].mlp.I, c.store.group
        )
        return y.view(1, 1, self.H)

    def _seg(self, j):
        if j == 0:
            h = self.model.model.embed_tokens(self.ctl[0:1].view(1, 1))
        else:
            h = self.hm + self._moe(j - 1)
        if j < self.L:
            self._attn_router_graph(j, h)
        else:
            self.logits.copy_(self.model.lm_head(self.model.model.norm(h)).view(1, -1))

    def _prepare_moe(self, i, row):
        rt, cache, k, ck = self.rt, self.rt.cache, self.k, self.cand_k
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
            if self.norm_topk:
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
        st["gpu_experts"] += k
        if self.prefetch and i < self.L - 1:
            nb = (i + 1) * self.E
            pf_off = 2 * ck
            st["prefetched"] += cache.prefetch([nb + int(e) for e in set(row[pf_off : pf_off + k])], prot_slots)

    def _sync_slot_table(self):
        cache = self.rt.cache
        arr = self.slot_table_host.numpy()
        arr.fill(-1)
        E = self.E
        for key, slot in cache.core.key2slot.items():
            arr[key // E, key % E] = slot
        self.slot_table.copy_(self.slot_table_host, non_blocking=True)

    def _full_token_body(self):
        """Zero-Sync single-graph 48-layer SparsePaged decode body: 0 host syncs between layers!"""
        from .kernels import gpu_cam_route

        kv = self.kv
        Hq, Hk, D, H, k = self.Hq, self.Hk, self.D, self.H, self.k
        sub_r = self.sub_ratio if self.sub_ratio > 0.0 else 0.65
        h = self.model.model.embed_tokens(self.ctl[0:1].view(1, 1))
        cos, sin = self._rotary(self.ctl[1:2].view(1, 1))
        eps = getattr(self.layers[0].input_layernorm, "variance_epsilon", 1e-6)
        xn = self.layers[0].input_layernorm(h)
        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            scale = getattr(at, "scaling", D**-0.5)
            if kv.kv_bits == 8 and hasattr(at, "qkv_proj") and self.cuda and hasattr(at.q_norm, "weight"):
                qkv = at.qkv_proj(xn)
                q_eps = getattr(at.q_norm, "variance_epsilon", 1e-6)
                q = fused_qknorm_rope_kv_int8(
                    qkv,
                    at.q_norm.weight,
                    at.k_norm.weight,
                    cos,
                    sin,
                    kv.gpu_pool[i],
                    kv.k_min[i],
                    kv.k_max[i],
                    self.ctl,
                    Hq,
                    Hk,
                    D,
                    kv.P,
                    kv.v_off,
                    kv.ks_off,
                    kv.vs_off,
                    eps=q_eps,
                )
                o = paged_gqa_decode_int8(
                    q,
                    kv.gpu_pool[i],
                    kv.active_slots[i],
                    kv.active_n[i : i + 1],
                    self.ctl[3:4],
                    scale,
                    Hk,
                    kv.P,
                    kv.v_off,
                    kv.ks_off,
                    kv.vs_off,
                )
            else:
                if hasattr(at, "qkv_proj"):
                    qkv = at.qkv_proj(xn)
                    q_raw, k_raw, v_raw = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                    q = at.q_norm(q_raw.view(1, 1, Hq, D)).transpose(1, 2)
                    kk = at.k_norm(k_raw.view(1, 1, Hk, D)).transpose(1, 2)
                    v = v_raw.view(1, 1, Hk, D).transpose(1, 2).contiguous()
                else:
                    q = at.q_norm(at.q_proj(xn).view(1, 1, Hq, D)).transpose(1, 2)
                    kk = at.k_norm(at.k_proj(xn).view(1, 1, Hk, D)).transpose(1, 2)
                    v = at.v_proj(xn).view(1, 1, Hk, D).transpose(1, 2).contiguous()
                if kv.kv_bits == 4:
                    q_in, k_in = rope_bdr_decode(q, kk, cos, sin, kv.H_rot)
                    v_in = v if kv.vo_folded else apply_bdr(v, kv.H_rot)
                    kv_append_int4(
                        k_in, v_in, kv.gpu_pool[i], kv.k_min[i], kv.k_max[i], self.ctl, kv.P, kv.v_off, kv.ks_off, kv.vs_off
                    )
                    o = paged_gqa_decode_int4(
                        q_in,
                        kv.gpu_pool[i],
                        kv.active_slots[i],
                        kv.active_n[i : i + 1],
                        self.ctl[3:4],
                        scale,
                        Hk,
                        kv.P,
                        kv.v_off,
                        kv.ks_off,
                        kv.vs_off,
                    )
                    if not kv.vo_folded:
                        o = apply_bdr(o, kv.H_rot)
                else:
                    q, kk = rope_decode(q, kk, cos, sin)
                    kv_append_int8(
                        kk, v, kv.gpu_pool[i], kv.k_min[i], kv.k_max[i], self.ctl, kv.P, kv.v_off, kv.ks_off, kv.vs_off
                    )
                    o = paged_gqa_decode_int8(
                        q,
                        kv.gpu_pool[i],
                        kv.active_slots[i],
                        kv.active_n[i : i + 1],
                        self.ctl[3:4],
                        scale,
                        Hk,
                        kv.P,
                        kv.v_off,
                        kv.ks_off,
                        kv.vs_off,
                    )
            o_proj_out = at.o_proj(o.reshape(1, 1, Hq * D))
            if self.cuda and hasattr(L.post_attention_layernorm, "weight"):
                hm, xn2 = fused_add_rmsnorm(h, o_proj_out, L.post_attention_layernorm.weight, eps=eps)
            else:
                hm = h + o_proj_out
                xn2 = L.post_attention_layernorm(hm)
            r_logits = F.linear(xn2.view(1, H), blk.gate.weight)
            gpu_cam_route(
                r_logits,
                self.slot_table[i],
                self.meta_dev,
                self.trace_dev[i],
                k,
                norm_topk=blk.norm_topk,
                sub_ratio=sub_r,
                miss_skip=self.miss_skip_thresh,
            )
            self.xn.copy_(xn2)
            moe_out = self._moe(i)
            if i + 1 < self.L and self.cuda and hasattr(self.layers[i + 1].input_layernorm, "weight"):
                h, xn = fused_add_rmsnorm(hm, moe_out, self.layers[i + 1].input_layernorm.weight, eps=eps)
            else:
                h = hm + moe_out
                if i + 1 < self.L:
                    xn = self.layers[i + 1].input_layernorm(h)
        self.logits.copy_(self.model.lm_head(self.model.model.norm(h)).view(1, -1))

    @torch.no_grad()
    def _post_token_refill(self):
        cache = self.rt.cache
        if cache.nslots >= self.L * self.E and len(cache.core.key2slot) >= self.L * self.E:
            self._last_hit_rate = 1.0
            return
        core = cache.core
        self.trace_host.copy_(self.trace_dev)
        tr = self.trace_host.numpy()
        E, L = self.E, self.L
        misses = []
        hit_slots = []
        hits = 0
        for j in range(self.k):
            for i in range(L):
                key = i * E + int(tr[i, j])
                s = core.lookup(key)
                if s is not None:
                    hits += 1
                    hit_slots.append(s)
                else:
                    misses.append(key)
        core.stats["hits"] += hits
        core.stats["misses"] += len(misses)
        core.stats["calls"] += L
        self.rt.stats["layer_calls"] += L
        self.rt.stats["gpu_experts"] += L * self.k
        self._last_hit_rate = hits / max(1, hits + len(misses))
        if misses and self.max_admit_per_tok > 0:
            n_adm = cache.admit_async(misses[: self.max_admit_per_tok], hit_slots)
            if n_adm > 0:
                self._sync_slot_table()

    def _cache_key(self):
        c = self.rt.cache
        return (c.gpu.data_ptr(), c.store.bits, self.prefetch, self.kv.gpu_pool.data_ptr(), self.zero_sync)

    @torch.no_grad()
    def capture(self):
        self.prefetch = bool(getattr(self.rt, "prefetch", False))
        row_len = 2 * self.cand_k + (self.k if self.prefetch else 0)
        if self.row.shape[1] != row_len:
            self.row = torch.zeros(1, row_len, dtype=torch.float32, device=self.dev)
            self.row_host = torch.zeros(1, row_len, dtype=torch.float32, pin_memory=self.cuda)
        self.graphs = None
        self.full_graph = None
        # Save tail slot 0 and last page's k_min/k_max so warm-up never corrupts loaded context
        wp_pid = self.kv.max_pages - 1
        saved_tail = self.kv.gpu_pool[:, 0].clone()
        saved_min = self.kv.k_min[:, :, wp_pid].clone()
        saved_max = self.kv.k_max[:, :, wp_pid].clone()
        saved_n = self.kv.active_n.clone()
        saved_s0 = self.kv.active_slots[:, 0].clone()

        self.kv.active_slots[:, 0] = 0
        self.kv.active_n.fill_(1)
        self.ctl[0] = 0
        self.ctl[1] = wp_pid * self.kv.P
        self.ctl[2] = wp_pid
        self.ctl[3] = 0
        hn = self.meta_host.numpy()
        hn[: self.k] = range(self.k)
        hn[self.k :] = 1.0 / self.k
        self.meta_dev.copy_(self.meta_host)
        if self.zero_sync:
            self._sync_slot_table()
        torch.cuda.synchronize()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                if self.zero_sync:
                    self._full_token_body()
                else:
                    for j in range(self.L + 1):
                        self._seg(j)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Restore state
        self.kv.gpu_pool[:, 0].copy_(saved_tail)
        self.kv.k_min[:, :, wp_pid].copy_(saved_min)
        self.kv.k_max[:, :, wp_pid].copy_(saved_max)
        self.kv.active_n.copy_(saved_n)
        self.kv.active_slots[:, 0].copy_(saved_s0)

        pool = torch.cuda.graph_pool_handle()
        if self.zero_sync:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self._full_token_body()
            self.full_graph, self._key = g, self._cache_key()
        else:
            graphs = []
            for j in range(self.L + 1):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self._seg(j)
                graphs.append(g)
            self.graphs, self._key = graphs, self._cache_key()
        torch.cuda.synchronize()

    @torch.no_grad()
    def _next_rescore(self, token: torch.Tensor, pos: int):
        """Quest re-score step: refreshes kv.active_slots[l] for all layers + runs MoE."""
        pid, in_p = pos // self.kv.P, pos % self.kv.P
        self.ctl[0] = token.reshape(1)[0]
        self.ctl[1] = pos
        self.ctl[2] = pid
        self.ctl[3] = in_p
        cos, sin = self._rotary(self.ctl[1:2].view(1, 1))
        h = self.model.model.embed_tokens(self.ctl[0:1].view(1, 1))
        Hq, Hk, D, H, k, ck = self.Hq, self.Hk, self.D, self.H, self.k, self.cand_k

        for i, L in enumerate(self.layers):
            at, blk = L.self_attn, L.mlp
            xn = L.input_layernorm(h)
            if hasattr(at, "qkv_proj"):
                qkv = at.qkv_proj(xn)
                q_raw, k_raw, v_raw = qkv.split((Hq * D, Hk * D, Hk * D), dim=-1)
                q = at.q_norm(q_raw.view(1, 1, Hq, D)).transpose(1, 2)
                kk = at.k_norm(k_raw.view(1, 1, Hk, D)).transpose(1, 2)
                v = v_raw.view(1, 1, Hk, D).transpose(1, 2).contiguous()
            else:
                q = at.q_norm(at.q_proj(xn).view(1, 1, Hq, D)).transpose(1, 2)
                kk = at.k_norm(at.k_proj(xn).view(1, 1, Hk, D)).transpose(1, 2)
                v = at.v_proj(xn).view(1, 1, Hk, D).transpose(1, 2).contiguous()
            scale = getattr(at, "scaling", D**-0.5)
            if self.kv.kv_bits == 4:
                q, kk = rope_bdr_decode(q, kk, cos, sin, self.kv.H_rot)
                o = self.kv.decode_attn(i, q, kk, v, pos, scale, rotated_qk=True)
            else:
                q, kk = rope_decode(q, kk, cos, sin)
                o = self.kv.decode_attn(i, q, kk, v, pos, scale)
            hm = h + at.o_proj(o.reshape(1, 1, Hq * D))
            xn2 = L.post_attention_layernorm(hm)
            rw = F.softmax(F.linear(xn2.view(1, H), blk.gate.weight), dim=1, dtype=torch.float32)
            rw, sel = torch.topk(rw, ck, dim=-1)
            if blk.norm_topk and ck == k:
                rw = (rw / rw.sum(dim=-1, keepdim=True)).to(xn2.dtype)
            parts = [sel.float(), rw.float()]
            if self.prefetch:
                ng = getattr(blk, "next_gate", None)
                parts.append(
                    torch.topk(F.linear(xn2.view(1, H), ng.weight), k, dim=-1).indices.float()
                    if ng is not None
                    else torch.zeros(1, k, device=self.dev)
                )
            self.xn.copy_(xn2)
            self._prepare_moe(i, torch.cat(parts, 1).cpu()[0].tolist())
            h = hm + self._moe(i)

        self.kv.pos = pos + 1
        self._active_valid = True
        self._last_hit_rate = 1.0
        self._steps_since_rescore = 1
        if self.zero_sync:
            self._sync_slot_table()
        self.logits.copy_(self.model.lm_head(self.model.model.norm(h)).view(1, -1))
        return self.logits

    @torch.no_grad()
    def next(self, token: torch.Tensor):
        """1-token decode: periodic Quest rescore every `rescore_every` tokens, CUDA-graphed fast steps in between!"""
        pos = self.kv.pos
        assert pos < self.kv.max_tokens, "context full"
        pid, in_p = pos // self.kv.P, pos % self.kv.P

        all_pages_fit = pid < (self.kv.max_active - 1)
        low_hit_fallback = self.zero_sync and (self._last_hit_rate < 0.60)
        need_rescore = (
            (not self._active_valid)
            or low_hit_fallback
            or (in_p == 0 and pid > 0)
            or (not all_pages_fit and self._steps_since_rescore >= self.rescore_every)
        )
        if need_rescore or not self.use_graph:
            return self._next_rescore(token, pos)

        if self.zero_sync:
            if self.full_graph is None or self._key != self._cache_key():
                self.capture()
            else:
                self.rt.cache.sync_compute()
            self.ctl[0:1].copy_(token.reshape(1))
            self.ctl[1] = pos
            self.ctl[2] = pid
            self.ctl[3] = in_p
            self.full_graph.replay()
            self._post_token_refill()
        else:
            if self.graphs is None or self._key != self._cache_key():
                self.capture()
            self.ctl[0:1].copy_(token.reshape(1))
            self.ctl[1] = pos
            self.ctl[2] = pid
            self.ctl[3] = in_p
            self.graphs[0].replay()
            for i in range(self.L):
                self.row_host.copy_(self.row)
                self._prepare_moe(i, self.row_host[0].tolist())
                self.graphs[i + 1].replay()

        self.kv.stats["kv_calls"] += self.L
        if in_p + 1 == self.kv.P:
            for i in range(self.L):
                self.kv.flush_tail_page(i, pid)

        self.kv.pos = pos + 1
        self._steps_since_rescore += 1
        return self.logits
