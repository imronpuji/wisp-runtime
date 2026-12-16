"""Long-context (H5) & Elastic Context benchmark on GPU.
Measures decode tok/s, hit rate, and expert slots at 8 GB VRAM across context capacities
(1K, 4K, 8K, 16K, 32K) for bf16 KV (kv_bits=16) vs INT8 KV (kv_bits=8), and tests live elastic resize.

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores \\
    python scripts/bench_longctx.py --bits 4 --vram-gb 8 --kv-bits 16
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
from wisp.budget import plan_slots
from wisp.graphdec import GraphDecoder
from wisp.model import configure, nbytes_of


def make_long_prompt(tok, prompts_path, target_len):
    rows = [json.loads(l)["text"] for l in open(prompts_path)]
    text = "\n\n".join(rows)
    ids = tok(text, return_tensors="pt").input_ids[0]
    while ids.numel() < target_len:
        ids = torch.cat([ids, ids])
    return ids[:target_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=8)
    ap.add_argument("--kv-bits", type=int, default=16)
    ap.add_argument("--ctxs", default="1024,4096,8192,16384,32768")
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    ap.add_argument("--out", default="results/longctx.jsonl")
    ap.add_argument("--test-elastic", action="store_true")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    nonexp = nbytes_of(model)
    max_ctx = max(int(x) for x in a.ctxs.split(","))
    long_ids = make_long_prompt(tok, "data/prompts.jsonl", max_ctx)

    for ctx in [int(x) for x in a.ctxs.split(",")]:
        plan = plan_slots(a.vram_gb, nonexp, rt.store, cfg, ctx, kv_mode="adaptive", kv_bits=a.kv_bits)
        slots = plan["slots"]
        if slots < 2 * cfg.num_experts_per_tok:
            rec = dict(status="oom", bits=a.bits, vram_gb=a.vram_gb, kv_bits=a.kv_bits, ctx=ctx, slots=slots)
            print(f"ctx={ctx:5d} kv_bits={a.kv_bits} -> OOM (slots={slots})", flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            continue

        configure(rt, slots, "lru", "transfer", vram_cap_gb=a.vram_gb)
        dec = GraphDecoder(model, rt, tmax=ctx, kv_bits=a.kv_bits)
        prefill_len = min(ctx - a.n_new - 16, max(256, ctx // 2))
        ids = long_ids[:prefill_len]

        # Prefill directly into static KV buffers (chunked, zero extra KV copy!)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = dec.prefill(ids, start=0, chunk=512)
        nxt = logits.argmax(-1)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0

        # Warm capture + 8 tokens
        for _ in range(8):
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()

        # Timed decode
        ap_snap = runner.snap(rt)
        t1 = time.perf_counter()
        for _ in range(a.n_new):
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        end = runner.snap(rt)
        hits = end["hits"] - ap_snap["hits"]
        misses = end["misses"] - ap_snap["misses"]
        h2d_mb = (end["bytes"] - ap_snap["bytes"]) / 2**20
        rec = dict(
            status="ok",
            bits=a.bits,
            vram_gb=a.vram_gb,
            kv_bits=a.kv_bits,
            ctx=ctx,
            prefill_len=prefill_len,
            slots=slots,
            kv_gib=plan["kv_gib"],
            prefill_s=prefill_s,
            decode_tok_s=a.n_new / dt,
            dec_hit_rate=hits / max(1, hits + misses),
            dec_misses_per_token=misses / a.n_new,
            dec_h2d_mb_per_token=h2d_mb / a.n_new,
            peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"ctx={ctx:5d} (pos={prefill_len:5d}) kv={a.kv_bits:2d}b slots={slots:4d} kv_gib={plan['kv_gib']:.2f} | "
            f"{rec['decode_tok_s']:5.2f} tok/s | hit={rec['dec_hit_rate']:5.1%} | "
            f"h2d={rec['dec_h2d_mb_per_token']:5.1f} MB/tok | prefill={prefill_s:.1f}s | peak={rec['peak_vram_gib']:.2f} GiB",
            flush=True,
        )
        del dec
        torch.cuda.empty_cache()

    if a.test_elastic:
        print("\n--- Elastic context live resize test on GPU (4K -> 8K -> 16K -> 4K) ---", flush=True)
        cap = 4096
        slots = plan_slots(a.vram_gb, nonexp, rt.store, cfg, cap, kv_mode="adaptive", kv_bits=a.kv_bits)["slots"]
        configure(rt, slots, "lru", "transfer", vram_cap_gb=a.vram_gb)
        dec = GraphDecoder(model, rt, tmax=cap, kv_bits=a.kv_bits)
        logits = dec.prefill(long_ids[:1024], start=0, chunk=512)
        nxt = logits.argmax(-1)
        for _ in range(16):
            nxt = dec.next(nxt).argmax(-1)
        for new_cap in (8192, 16384, 4096):
            new_slots = plan_slots(a.vram_gb, nonexp, rt.store, cfg, new_cap, kv_mode="adaptive", kv_bits=a.kv_bits)["slots"]
            t0 = time.perf_counter()
            if new_cap > dec.tmax:
                rt.cache.resize(new_slots)
                dec.resize(new_cap)
            else:
                dec.pos = min(dec.pos, new_cap - 64)
                dec.resize(new_cap)
                rt.cache.resize(new_slots)
            resize_s = time.perf_counter() - t0
            for _ in range(16):
                nxt = dec.next(nxt).argmax(-1)
            torch.cuda.synchronize()
            print(
                f"  resized -> cap={new_cap:5d}, slots={new_slots:4d} in {resize_s:.2f}s | "
                f"pos={dec.pos} | alloc={torch.cuda.memory_allocated()/2**30:.2f} GiB",
                flush=True,
            )


if __name__ == "__main__":
    main()
