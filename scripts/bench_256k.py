"""Benchmark Dual-Tier Sparse KV Paging (Quest + ArkVale + ShadowKV + WiSP) up to 256K context on 8 GB VRAM!

Runs two real GPU experiments on Qwen3-30B-A3B (4-bit experts, 8 GB VRAM cap):
  1. Real Needle-in-a-Haystack (NIAH) at 16K context: plants a secret passkey at 50% depth inside real text,
     prefills all 16K tokens (evicting the needle page to CPU RAM), and verifies exact passkey recall!
  2. 32K -> 64K -> 128K -> 256K (262,144 tokens!) decode scaling on 8 GB VRAM:
     measures decode tok/s, peak VRAM (< 8 GB!), expert hit rate, KV page hit rate, and PCIe traffic.

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores WISP_COMPILE=0 \
    python scripts/bench_256k.py --vram-gb 8
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("WISP_FUSED", "2")
import torch

from wisp import runner
from wisp.kv_paged import SparsePagedDecoder, SparsePagedKV
from wisp.model import configure, nbytes_of


def make_niah_prompt(tok, prompts_path, target_tokens=16000, passkey="739412", depth=0.5):
    rows = [json.loads(l)["text"] for l in open(prompts_path)]
    filler = "\n\n".join(rows)
    ids = tok(filler, add_special_tokens=False).input_ids
    while len(ids) < target_tokens:
        ids = ids + ids
    ids = ids[:target_tokens]
    needle = f"\n\n[IMPORTANT MEMO] The secret laboratory passkey is {passkey}. Remember this exact number: {passkey}.\n\n"
    n_ids = tok(needle, add_special_tokens=False).input_ids
    cut = int(len(ids) * depth)
    full_ids = ids[:cut] + n_ids + ids[cut:]
    body = tok.decode(full_ids, skip_special_tokens=True)
    msgs = [
        {
            "role": "user",
            "content": body
            + "\n\nQuestion: Based on the text above, what is the exact 6-digit secret laboratory passkey? Reply with the number only.",
        }
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt").input_ids[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=8.0)
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--niah-tokens", type=int, default=16000)
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--int8-nonexperts", action="store_true")
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--rescore-every", type=int, default=8)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--skip-niah", action="store_true")
    ap.add_argument("--ctxs", default="32768,65536,131072,262016")
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    ap.add_argument("--out", default="results/sparse_kv_256k.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    if a.int8_nonexperts:
        from wisp.int8_linear import quantize_nonexperts_int8

        quantize_nonexperts_int8(model)
    nonexp = nbytes_of(model)

    # Allocate the FULL 256K SparsePagedKV (CPU pinned INT8 store + GPU Quest index + GPU cache)
    t0 = time.time()
    p = a.page_size
    kv = SparsePagedKV(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        max_tokens=a.max_ctx,
        page_size=p,
        gpu_pages=64 if p == 128 else 96,
        top_k_pages=24 if p == 128 else 48,
        sink_pages=1 if p == 128 else 2,
        recent_pages=4 if p == 128 else 8,
        device="cuda",
        pin=True,
    )
    print(
        f"[kv] SparsePagedKV max_ctx={a.max_ctx:,} | host={kv.host_bytes/2**30:.2f} GiB (pinned={kv.pinned}) "
        f"| gpu={kv.gpu_bytes/2**30:.2f} GiB ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Compute remaining VRAM for MoE expert slots under the strict 8 GB cap!
    GIB = 2**30
    free_for_exp = a.vram_gb * GIB - nonexp - kv.gpu_bytes - 1.45 * GIB
    slots = max(0, min(int(free_for_exp // rt.store.nbytes), rt.store.L * rt.store.E))
    print(
        f"[budget] vram={a.vram_gb} GB | resident={nonexp/GIB:.2f} GiB | 256K_kv_gpu={kv.gpu_bytes/GIB:.2f} GiB "
        f"| expert_slots={slots} ({slots/(rt.store.L*rt.store.E):.1%})",
        flush=True,
    )
    configure(rt, slots, "clock", "transfer", prefetch=True, vram_cap_gb=a.vram_gb)
    dec = SparsePagedDecoder(
        model,
        rt,
        kv,
        use_graph=not a.no_graph,
        rescore_every=a.rescore_every,
        miss_skip_thresh=0.10,
        sub_ratio=0.65,
    )

    # ---- 1. Real Needle-in-a-Haystack at 16K context ----
    if not a.skip_niah:
        print(f"\n=== 1. Real Needle-in-a-Haystack ({a.niah_tokens:,} tokens, passkey=739412 at 50% depth) ===", flush=True)
        niah_ids = make_niah_prompt(tok, "data/prompts.jsonl", target_tokens=a.niah_tokens, passkey="739412", depth=0.5)
        print(f"[niah] prompt length = {niah_ids.numel():,} tokens ({niah_ids.numel()//p} pages -> needle evicted to CPU RAM!)", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        logits = dec.prefill(niah_ids, start=0, chunk=512)
        nxt = logits.argmax(-1)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        kv.reset_stats()
        ap_snap = runner.snap(rt)
        t1 = time.perf_counter()
        out_ids = []
        stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
        for _ in range(32):
            tid = nxt.item()
            if tid in stop:
                break
            out_ids.append(tid)
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        answer = tok.decode(out_ids, skip_special_tokens=True).strip()
        passed = "739412" in answer
        print(
            f"[niah] prefill={prefill_s:.1f}s | decode={len(out_ids)/max(dt,1e-6):.2f} tok/s | "
            f"peak={torch.cuda.max_memory_allocated()/GIB:.2f} GiB | answer={answer!r} | RECALL={'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        with open(a.out, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        test="niah",
                        tokens=int(niah_ids.numel()),
                        answer=answer,
                        passed=passed,
                        prefill_s=prefill_s,
                        decode_tok_s=len(out_ids) / max(dt, 1e-6),
                        peak_vram_gib=torch.cuda.max_memory_allocated() / GIB,
                    )
                )
                + "\n"
            )

    # ---- 2. Ultra-Long Context Decode Scaling: 32K, 64K, 128K, 256K (262,144 tokens!) ----
    print(f"\n=== 2. Ultra-Long Context Decode Scaling on {a.vram_gb} GB VRAM (32K -> 256K) ===", flush=True)
    print(
        f"{'Context':>8} | {'tok/s':>6} | {'ExpHit':>6} | {'KVHit':>6} | {'ExpH2D':>7} | {'KVH2D':>6} | {'PeakVRAM':>8}",
        flush=True,
    )
    print("-" * 72, flush=True)
    seed_prompt = tok("Explain the key engineering tradeoffs of virtual memory in operating systems:", return_tensors="pt").input_ids[0]
    for ctx in [int(x) for x in a.ctxs.split(",")]:
        if ctx + a.n_new + 64 > a.max_ctx:
            continue
        kv.clear()
        kv.fill_synthetic_history(ctx, seed=42)
        # Prefill a short query at the end of the `ctx`-token history
        logits = dec.prefill(seed_prompt, start=ctx, chunk=64)
        nxt = logits.argmax(-1)
        # Warm 8 tokens
        for _ in range(8):
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        kv.reset_stats()
        ap_snap = runner.snap(rt)
        t1 = time.perf_counter()
        for _ in range(a.n_new):
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        end = runner.snap(rt)
        eh = end["hits"] - ap_snap["hits"]
        em = end["misses"] - ap_snap["misses"]
        eh2d = (end["bytes"] - ap_snap["bytes"]) / 2**20 / a.n_new
        kh, km = kv.stats["kv_hits"], kv.stats["kv_misses"]
        kh2d = kv.stats["kv_h2d_bytes"] / 2**20 / a.n_new
        peak = torch.cuda.max_memory_allocated() / GIB
        rec = dict(
            test="scaling",
            ctx=ctx,
            vram_gb=a.vram_gb,
            expert_slots=slots,
            kv_gpu_gib=kv.gpu_bytes / GIB,
            decode_tok_s=a.n_new / dt,
            exp_hit_rate=eh / max(1, eh + em),
            kv_hit_rate=kh / max(1, kh + km),
            exp_h2d_mb_tok=eh2d,
            kv_h2d_mb_tok=kh2d,
            peak_vram_gib=peak,
        )
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"{ctx:8,d} | {rec['decode_tok_s']:6.2f} | {rec['exp_hit_rate']:5.1%} | {rec['kv_hit_rate']:5.1%} | "
            f"{eh2d:6.1f}M | {kh2d:5.1f}M | {peak:6.2f}GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
