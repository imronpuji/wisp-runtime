"""CUDA-graph decode for 1-token steps (B=1).

Why: after the fused kernels, decode is limited by CPU kernel-launch overhead (~1.1 ms/layer, GPU idle in between).
A layer needs exactly one host decision (which experts to page in), so a token is cut at those 48 sync points and
everything BETWEEN them is recorded once as a CUDA graph and replayed with one launch:

    graph[0]   : embed -> layer0 attention -> router(0)                         -> row
    (host)       read row, cache.ensure(experts), write slots/weights into meta
    graph[i]   : MoE(i-1) kernels -> residual -> layer i attention -> router(i) -> row      (i = 1..L-1)
    graph[L]   : MoE(L-1) kernels -> residual -> final norm -> lm_head          -> logits

Everything a graph reads is a static buffer (static KV cache [1,Hk,Tmax,D], position/token in `ctl`, routing in `meta`),
so nothing in a graph depends on the current length: attention runs over all Tmax slots with a mask (<= pos).
Prefill still uses the normal HF path; its KV is copied into the static buffers with load_kv().

Usage:   dec = GraphDecoder(model, rt, tmax); logits = prefill with HF; dec.load_kv(pk, T);
         then  logits = dec.next(token_tensor)   # repeated
Rebuilds itself if the expert cache is re-created (configure()).  Set use_graph=False to run the same code eagerly.
"""

import torch
import torch.nn.functional as F


def _get_kv(pk, i):
    if hasattr(pk, "layers"):
        l = pk.layers[i]
        return l.keys, l.values
    if hasattr(pk, "key_cache"):
        return pk.key_cache[i], pk.value_cache[i]
    kv = pk[i]
    return kv[0], kv[1]


def _quant_kv(t):
    """Symmetric per-token, per-head INT8 quantization: [1,Hk,T,D] -> (int8 [1,Hk,T,D], fp16 [1,Hk,T])."""
    f = t.float()
    s = (f.abs().amax(dim=-1).clamp_min(1e-5) / 127.0).to(torch.float16)
    q = (f / s.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q, s


class GraphDecoder:
    def __init__(
        self,
        model,
        rt=None,
        tmax=2048,
        use_graph=True,
        kv_bits=16,
        miss_skip_thresh=0.0,
        sub_ratio=0.0,
        min_keep=None,
        zero_sync=False,
        max_admit_per_tok=16,
    ):
        assert kv_bits in (8, 16), f"unsupported kv_bits={kv_bits}"
        self.model, self.rt = model, rt
        self.kv_bits = kv_bits
        self.miss_skip_thresh = float(miss_skip_thresh)
        self.sub_ratio = float(sub_ratio)
        self.zero_sync = bool(zero_sync)
        self.max_admit_per_tok = int(max_admit_per_tok)
        cfg = model.config
        self.L, self.H = cfg.num_hidden_layers, cfg.hidden_size
        self.Hq, self.Hk = cfg.num_attention_heads, cfg.num_key_value_heads
        self.D = getattr(cfg, "head_dim", None) or self.H // self.Hq
        self.G = self.Hq // self.Hk
        self.tmax = (tmax + 63) // 64 * 64
        self.layers = list(model.model.layers)
        assert all(hasattr(l.mlp, "top_k") for l in self.layers), "GraphDecoder needs an all-MoE model"
        self.k = self.layers[0].mlp.top_k
        self.E = self.layers[0].mlp.E if hasattr(self.layers[0].mlp, "E") else cfg.num_experts
        self.cand_k = min(2 * self.k, self.E) if self.sub_ratio > 0 else self.k
        self.min_keep = min_keep if min_keep is not None else max(1, self.k // 2)
        self.norm_topk = bool(getattr(self.layers[0].mlp, "norm_topk", True))
        w = model.model.norm.weight
        self.dev, dt = w.device, w.dtype
        self.cuda = self.dev.type == "cuda"
        self.use_graph = use_graph and self.cuda
        self.dt = dt
        d = dict(device=self.dev, dtype=dt)
        self.kc = self.vc = self.ks = self.vs = None
        self.ctl = torch.zeros(2, dtype=torch.long, device=self.dev)  # [token, position]
        self.pos = 0
        self._alloc(self.tmax)
        self.hm = torch.zeros(1, 1, self.H, **d)  # residual stream after attention
        self.xn = torch.zeros(1, 1, self.H, **d)  # MoE input
        self.prefetch = bool(rt is not None and getattr(rt, "prefetch", False))
        row_len = 2 * self.cand_k + (self.k if self.prefetch else 0)
        self.row = torch.zeros(1, row_len, dtype=torch.float32, device=self.dev)
        self.row_host = torch.zeros(1, row_len, dtype=torch.float32, pin_memory=self.cuda)
        self.logits = torch.zeros(1, cfg.vocab_size, **d)
        self.meta_dev = torch.zeros(2 * self.k, dtype=torch.float32, device=self.dev)
        self.meta_host = torch.zeros(2 * self.k, dtype=torch.float32, pin_memory=self.cuda)
        self.slot_table = torch.full((self.L, self.E), -1, dtype=torch.int32, device=self.dev)
        self.slot_table_host = torch.full((self.L, self.E), -1, dtype=torch.int32, pin_memory=self.cuda)
        self.trace_dev = torch.zeros((self.L, self.k), dtype=torch.int32, device=self.dev)
        self.trace_host = torch.zeros((self.L, self.k), dtype=torch.int32, pin_memory=self.cuda)
        self.graphs, self.full_graph, self._key, self.pos = None, None, None, 0

    def _alloc(self, tmax):
        """(Re)allocate the static KV buffers for `tmax` positions, keeping the first `pos` entries."""
        d = dict(device=self.dev, dtype=self.dt)
        old_k, old_v, old_ks, old_vs, keep = self.kc, self.vc, self.ks, self.vs, min(self.pos, tmax)
        self.kc, self.vc = [], []
        self.ks, self.vs = ([] if self.kv_bits == 8 else None), ([] if self.kv_bits == 8 else None)
        kv_dt = torch.int8 if self.kv_bits == 8 else self.dt
        for i in range(self.L):
            k = torch.zeros(1, self.Hk, tmax, self.D, device=self.dev, dtype=kv_dt)
            v = torch.zeros(1, self.Hk, tmax, self.D, device=self.dev, dtype=kv_dt)
            if old_k is not None and keep:
                k[:, :, :keep].copy_(old_k[i][:, :, :keep])
                v[:, :, :keep].copy_(old_v[i][:, :, :keep])
                old_k[i] = old_v[i] = None  # free layer by layer: peak = old + one layer
            self.kc.append(k)
            self.vc.append(v)
            if self.kv_bits == 8:
                ks = torch.zeros(1, self.Hk, tmax, device=self.dev, dtype=torch.float16)
                vs = torch.zeros(1, self.Hk, tmax, device=self.dev, dtype=torch.float16)
                if old_ks is not None and keep:
                    ks[:, :, :keep].copy_(old_ks[i][:, :, :keep])
                    vs[:, :, :keep].copy_(old_vs[i][:, :, :keep])
                    old_ks[i] = old_vs[i] = None
                self.ks.append(ks)
                self.vs.append(vs)
        self.tmax, self.pos = tmax, keep
        self.ar = torch.arange(tmax, device=self.dev)
        pos = torch.arange(tmax, device=self.dev)[None]
        cos, sin = self.model.model.rotary_emb(torch.zeros(1, 1, self.H, **d), pos)
        self.cos, self.sin = cos[0].contiguous(), sin[0].contiguous()  # [tmax, D]

    def resize(self, tmax):
        """Change the context capacity (graphs are re-captured on the next step)."""
        tmax = (tmax + 63) // 64 * 64
        if tmax == self.tmax:
            return
        self.graphs = None
        self.full_graph = None
        if self.cuda:
            torch.cuda.synchronize()
        self._alloc(tmax)
        if self.cuda:
            torch.cuda.empty_cache()

    @torch.no_grad()
    def prefill(self, ids, start=None, chunk=1024):
        """Run tokens `ids` (LongTensor [T]) at positions start..start+T-1, writing K/V straight into the static
        buffers (no second KV copy), in chunks. KV before `start` is reused. Returns logits [1, V] of the last token."""
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m

        start = self.pos if start is None else start
        ids = ids.reshape(-1).to(self.dev)
        assert start + ids.numel() <= self.tmax, f"context {start + ids.numel()} > capacity {self.tmax}"
        try:
            from torch.nn.attention.bias import causal_lower_right
        except Exception:  # pragma: no cover
            causal_lower_right = None
        Hq, Hk, D, G = self.Hq, self.Hk, self.D, self.G
        logits = None
        for c0 in range(0, ids.numel(), chunk):
            part = ids[c0 : c0 + chunk]
            T, s0 = part.numel(), start + c0
            Lk = s0 + T
            h = self.model.model.embed_tokens(part.view(1, T))
            cos, sin = self.cos[s0:Lk][None], self.sin[s0:Lk][None]
            if causal_lower_right is not None:
                bias = causal_lower_right(T, Lk)
            else:
                bias = torch.arange(Lk, device=self.dev)[None] <= torch.arange(s0, Lk, device=self.dev)[:, None]
            for i, L in enumerate(self.layers):
                at = L.self_attn
                xn = L.input_layernorm(h)
                q = at.q_norm(at.q_proj(xn).view(1, T, Hq, D)).transpose(1, 2)
                k = at.k_norm(at.k_proj(xn).view(1, T, Hk, D)).transpose(1, 2)
                v = at.v_proj(xn).view(1, T, Hk, D).transpose(1, 2)
                q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
                if self.kv_bits == 8:
                    kq, ks = _quant_kv(k)
                    vq, vs = _quant_kv(v)
                    self.kc[i][:, :, s0:Lk].copy_(kq)
                    self.vc[i][:, :, s0:Lk].copy_(vq)
                    self.ks[i][:, :, s0:Lk].copy_(ks)
                    self.vs[i][:, :, s0:Lk].copy_(vs)
                else:
                    self.kc[i][:, :, s0:Lk].copy_(k)
                    self.vc[i][:, :, s0:Lk].copy_(v)
                outs = []
                for g in range(Hk):  # one KV head at a time: no repeat_kv copy of the whole cache
                    if self.kv_bits == 8:
                        kh = self.kc[i][:, g : g + 1, :Lk].to(self.dt) * self.ks[i][:, g : g + 1, :Lk, None].to(self.dt)
                        vh = self.vc[i][:, g : g + 1, :Lk].to(self.dt) * self.vs[i][:, g : g + 1, :Lk, None].to(self.dt)
                    else:
                        kh = self.kc[i][:, g : g + 1, :Lk]
                        vh = self.vc[i][:, g : g + 1, :Lk]
                    kk = kh.expand(1, G, Lk, D).contiguous()
                    vv = vh.expand(1, G, Lk, D).contiguous()
                    outs.append(
                        F.scaled_dot_product_attention(
                            q[:, g * G : (g + 1) * G].contiguous(),
                            kk,
                            vv,
                            attn_mask=bias,
                            scale=getattr(at, "scaling", D**-0.5),
                        )
                    )
                o = torch.cat(outs, 1).transpose(1, 2).reshape(1, T, Hq * D)
                h = h + at.o_proj(o)
                y = L.mlp(L.post_attention_layernorm(h))
                h = h + (y[0] if isinstance(y, tuple) else y)
            logits = self.model.lm_head(self.model.model.norm(h[:, -1:])).view(1, -1)
        self.pos = start + ids.numel()
        if self.zero_sync and self.rt is not None and self.rt.cache is not None:
            self._sync_slot_table()
        return logits

    # ---------------------------------------------------------------- graph body
    def _attn_router(self, i, h):
        L = self.layers[i]
        at, blk = L.self_attn, L.mlp
        Hq, Hk, D, H, G, k = self.Hq, self.Hk, self.D, self.H, self.G, self.k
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
        pos = self.ctl[1:2]
        cos = self.cos.index_select(0, pos).view(1, 1, D)
        sin = self.sin.index_select(0, pos).view(1, 1, D)
        from .kernels import gqa_decode_attn, rope_decode

        q, kk = rope_decode(q, kk, cos, sin)
        scale = getattr(at, "scaling", D**-0.5)
        if self.kv_bits == 8:
            kq, ks = _quant_kv(kk)
            vq, vs = _quant_kv(v)
            self.kc[i].index_copy_(2, pos, kq)
            self.vc[i].index_copy_(2, pos, vq)
            self.ks[i].index_copy_(2, pos, ks)
            self.vs[i].index_copy_(2, pos, vs)
            o = gqa_decode_attn(q, self.kc[i], self.vc[i], pos, scale, self.ks[i], self.vs[i])
        else:
            self.kc[i].index_copy_(2, pos, kk)
            self.vc[i].index_copy_(2, pos, v)
            o = gqa_decode_attn(q, self.kc[i], self.vc[i], pos, scale)
        hm = h + at.o_proj(o.reshape(1, 1, Hq * D))
        xn2 = L.post_attention_layernorm(hm)
        rw = F.softmax(blk.gate(xn2.view(1, H)), dim=1, dtype=torch.float32)
        ck = self.cand_k
        rw, sel = torch.topk(rw, ck, dim=-1)
        if blk.norm_topk and ck == k:
            rw = rw / rw.sum(dim=-1, keepdim=True)
            rw = rw.to(xn2.dtype)  # same rounding as the eager path
        parts = [sel.float(), rw.float()]
        if self.prefetch:
            ng = getattr(blk, "next_gate", None)
            parts.append(
                torch.topk(ng(xn2.view(1, H)), k, dim=-1).indices.float()
                if ng is not None
                else torch.zeros(1, k, device=self.dev)
            )
        self.hm.copy_(hm)
        self.xn.copy_(xn2)
        self.row.copy_(torch.cat(parts, 1))

    def _moe(self, i):
        """MoE of layer i from the static buffers -> [1,1,H]. Overridable for tests."""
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
            self._attn_router(j, h)
        else:
            self.logits.copy_(self.model.lm_head(self.model.model.norm(h)).view(1, -1))

    # ---------------------------------------------------------------- host side of one layer
    def _prepare(self, i, row):
        rt, cache, k, ck = self.rt, self.rt.cache, self.k, self.cand_k
        ex = [int(v) for v in row[:k]]
        wt = list(row[ck : ck + k])
        base = i * self.E
        st = rt.stats
        st["layer_calls"] += 1

        if self.sub_ratio > 0.0 or self.miss_skip_thresh > 0.0:
            # Cache-Aware Miss Substitution (CAM-Sub) and/or Miss-Only Contribution Skipping (CAM-Skip)
            core = cache.core
            raw_sum = sum(wt) or 1.0
            norm_wt = [w / raw_sum for w in wt] if ck > k else wt
            active = [True] * k
            kept = k

            # Candidate resident backups from ranks k..ck-1 (already sorted descending by router prob)
            backups = []
            if self.sub_ratio > 0.0 and ck > k:
                chosen_set = set(ex)
                for idx in range(k, ck):
                    ce = int(row[idx])
                    if ce not in chosen_set and core.lookup(base + ce) is not None:
                        backups.append((ce, row[ck + idx]))

            b_used = [False] * len(backups)
            # Process from lowest-weight expert up to rank 1 (never skip/substitute rank 0!)
            for j in range(k - 1, 0, -1):
                if core.lookup(base + ex[j]) is not None:
                    continue  # cache HIT -> always keep (compute is ~free)
                # Cache MISS: first try substituting a close resident backup
                replaced = False
                if backups:
                    thresh_p = self.sub_ratio * wt[j]
                    for bi, (ce, cp) in enumerate(backups):
                        if not b_used[bi] and cp >= thresh_p:
                            ex[j] = ce
                            wt[j] = cp
                            b_used[bi] = True
                            st["sub_misses"] = st.get("sub_misses", 0) + 1
                            replaced = True
                            break
                if replaced:
                    continue
                # Next try CAM-Skip if contribution is below threshold
                if self.miss_skip_thresh > 0.0 and kept > self.min_keep and norm_wt[j] < self.miss_skip_thresh:
                    active[j] = False
                    wt[j] = 0.0
                    kept -= 1
                    st["skipped_misses"] = st.get("skipped_misses", 0) + 1

            # Renormalize active weights if norm_topk (or if any expert was substituted/skipped)
            if self.norm_topk:
                s_w = sum(w for w, a in zip(wt, active, strict=True) if a)
                if s_w > 0.0:
                    wt = [w / s_w if a else 0.0 for w, a in zip(wt, active, strict=True)]

            act_idx = [j for j in range(k) if active[j]]
            act_keys = [base + ex[j] for j in act_idx]
            act_slots = cache.ensure(act_keys)
            fallback_slot = act_slots[0]
            slots = [fallback_slot] * k
            for pos_a, j in enumerate(act_idx):
                slots[j] = act_slots[pos_a]
            if rt.recorder is not None:
                import numpy as np

                rt.recorder.append((i, np.array([ex])))
            hn = self.meta_host.numpy()
            hn[:k] = slots
            hn[k:] = wt
            self.meta_dev.copy_(self.meta_host, non_blocking=True)
            st["gpu_experts"] += kept
            if self.prefetch and i < self.L - 1:
                nb = (i + 1) * self.E
                pf_off = 2 * ck
                st["prefetched"] += cache.prefetch([nb + int(e) for e in set(row[pf_off : pf_off + k])], list(act_slots))
            return

        if rt.recorder is not None:
            import numpy as np

            rt.recorder.append((i, np.array([ex])))
        slots = cache.ensure([base + e for e in ex])
        hn = self.meta_host.numpy()
        hn[:k] = slots
        hn[k:] = wt
        self.meta_dev.copy_(self.meta_host, non_blocking=True)  # ordered before the next replay on this stream
        st["gpu_experts"] += k
        if self.prefetch and i < self.L - 1:
            nb = (i + 1) * self.E
            st["prefetched"] += cache.prefetch([nb + int(e) for e in set(row[2 * k : 3 * k])], list(slots))

    def _sync_slot_table(self):
        """Sync GPU resident indirection table [L, E] from CPU CacheCore.key2slot (24 KB)."""
        cache = self.rt.cache
        arr = self.slot_table_host.numpy()
        arr.fill(-1)
        E = self.E
        for key, slot in cache.core.key2slot.items():
            arr[key // E, key % E] = slot
        self.slot_table.copy_(self.slot_table_host, non_blocking=True)

    def _full_token_body(self):
        """Zero-Sync single-graph 48-layer decode body: 0 host syncs between layers!"""
        from .kernels import gpu_cam_route, gqa_decode_attn, rope_decode

        h = self.model.model.embed_tokens(self.ctl[0:1].view(1, 1))
        pos = self.ctl[1:2]
        cos = self.cos.index_select(0, pos).view(1, 1, self.D)
        sin = self.sin.index_select(0, pos).view(1, 1, self.D)
        Hq, Hk, D, H, k = self.Hq, self.Hk, self.D, self.H, self.k
        sub_r = self.sub_ratio if self.sub_ratio > 0.0 else 0.65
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
            q, kk = rope_decode(q, kk, cos, sin)
            scale = getattr(at, "scaling", D**-0.5)
            if self.kv_bits == 8:
                kq, ks = _quant_kv(kk)
                vq, vs = _quant_kv(v)
                self.kc[i].index_copy_(2, pos, kq)
                self.vc[i].index_copy_(2, pos, vq)
                self.ks[i].index_copy_(2, pos, ks)
                self.vs[i].index_copy_(2, pos, vs)
                o = gqa_decode_attn(q, self.kc[i], self.vc[i], pos, scale, self.ks[i], self.vs[i])
            else:
                self.kc[i].index_copy_(2, pos, kk)
                self.vc[i].index_copy_(2, pos, v)
                o = gqa_decode_attn(q, self.kc[i], self.vc[i], pos, scale)
            hm = h + at.o_proj(o.reshape(1, 1, Hq * D))
            xn2 = L.post_attention_layernorm(hm)
            r_logits = blk.gate(xn2.view(1, H))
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
            h = hm + self._moe(i)
        self.logits.copy_(self.model.lm_head(self.model.model.norm(h)).view(1, -1))

    @torch.no_grad()
    def _post_token_refill(self):
        """1x/token async cache update + refill for missed experts logged during zero-sync graph."""
        cache = self.rt.cache
        if cache.nslots >= self.L * self.E and len(cache.core.key2slot) >= self.L * self.E:
            return
        core = cache.core
        self.trace_host.copy_(self.trace_dev)
        tr = self.trace_host.numpy()
        E, L = self.E, self.L
        misses = []
        hit_slots = []
        hits = 0
        # Collect hits and rank-prioritized misses across ALL 48 layers (rank 0 first, then rank 1, ...)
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
        if misses and self.max_admit_per_tok > 0:
            # Admit up to max_admit_per_tok missed experts asynchronously on copy_stream
            to_load = misses[: self.max_admit_per_tok]
            n_adm = cache.admit_async(to_load, hit_slots)
            if n_adm > 0:
                self._sync_slot_table()

    # ---------------------------------------------------------------- capture / run
    def _cache_key(self):
        c = self.rt.cache
        return (c.gpu.data_ptr(), c.store.bits, self.prefetch, self.zero_sync)

    @torch.no_grad()
    def capture(self):
        rt, k = self.rt, self.k
        self.prefetch = bool(getattr(rt, "prefetch", False))
        row_len = 2 * self.cand_k + (k if self.prefetch else 0)
        if self.row.shape[1] != row_len:
            self.row = torch.zeros(1, row_len, dtype=torch.float32, device=self.dev)
            self.row_host = torch.zeros(1, row_len, dtype=torch.float32, pin_memory=self.cuda)
        self.graphs = None
        self.full_graph = None
        # the warm-up below really executes the segments, which writes K/V at `ctl[1]`: aim it at the last slot and put
        # whatever was there back, so capturing in the middle of a conversation cannot corrupt the loaded context
        wp = self.tmax - 1
        saved = [(self.kc[i][:, :, wp].clone(), self.vc[i][:, :, wp].clone()) for i in range(self.L)]
        saved_s = (
            [(self.ks[i][:, :, wp].clone(), self.vs[i][:, :, wp].clone()) for i in range(self.L)]
            if self.kv_bits == 8
            else None
        )
        self.ctl[0] = 0
        self.ctl[1] = wp
        hn = self.meta_host.numpy()
        hn[:k] = range(k)
        hn[k:] = 1.0 / k
        self.meta_dev.copy_(self.meta_host)
        if self.zero_sync:
            self._sync_slot_table()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up: compiles the Triton kernels, inits cuBLAS
            for _ in range(2):
                if self.zero_sync:
                    self._full_token_body()
                else:
                    for j in range(self.L + 1):
                        self._seg(j)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for i, (kk, vv) in enumerate(saved):
            self.kc[i][:, :, wp].copy_(kk)
            self.vc[i][:, :, wp].copy_(vv)
        if saved_s is not None:
            for i, (ks, vs) in enumerate(saved_s):
                self.ks[i][:, :, wp].copy_(ks)
                self.vs[i][:, :, wp].copy_(vs)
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

    def _run(self, j):
        if self.graphs is not None:
            self.graphs[j].replay()
        else:
            self._seg(j)

    @torch.no_grad()
    def load_kv(self, pk, T):
        assert T < self.tmax, f"context {T} >= tmax {self.tmax}"
        for i in range(self.L):
            k, v = _get_kv(pk, i)
            if self.kv_bits == 8:
                kq, ks = _quant_kv(k)
                vq, vs = _quant_kv(v)
                self.kc[i][:, :, :T].copy_(kq)
                self.vc[i][:, :, :T].copy_(vq)
                self.ks[i][:, :, :T].copy_(ks)
                self.vs[i][:, :, :T].copy_(vs)
            else:
                self.kc[i][:, :, :T].copy_(k)
                self.vc[i][:, :, :T].copy_(v)
        self.pos = T

    @torch.no_grad()
    def next(self, token):
        """token: LongTensor [1] (or [1,1]) on the device -> logits [1, V] for the following position."""
        assert self.pos < self.tmax, "context full"
        if self.zero_sync:
            if self.use_graph and (self.full_graph is None or self._key != self._cache_key()):
                self.capture()
            elif self.full_graph is not None:
                self.rt.cache.sync_compute()
            self.ctl[0:1].copy_(token.reshape(1))
            self.ctl[1].fill_(self.pos)
            if self.full_graph is not None:
                self.full_graph.replay()
            else:
                self._full_token_body()
            self._post_token_refill()
            self.pos += 1
            return self.logits
        if self.use_graph and (self.graphs is None or self._key != self._cache_key()):
            self.capture()
        self.ctl[0:1].copy_(token.reshape(1))
        self.ctl[1].fill_(self.pos)
        self._run(0)
        for i in range(self.L):
            self.row_host.copy_(self.row)
            self._prepare(i, self.row_host[0].tolist())  # the one sync per layer
            self._run(i + 1)
        self.pos += 1
        return self.logits
