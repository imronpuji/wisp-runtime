"""VRAM scaling sweep (e.g. 4, 6, 8, 12, 16 GB) on the CUDA-graph fused path.
Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores \\
    python scripts/bench_vram_sweep.py --bits 4 --vrams 4,6,8,12,16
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


def run_cell(model, cfg, rt, prompts, vram_gb, n_new, ctx=1024, policy="lru", prefetch=False, kv_bits=16):
    plan = plan_slots(
        vram_gb, nbytes_of(model), rt.store, cfg, ctx, kv_mode="adaptive", misc_gib=1.4, kv_bits=kv_bits
    )
    slots = plan["slots"]
    if slots < 2 * cfg.num_experts_per_tok:
        return dict(status="oom", slots=slots, vram_gb=vram_gb)
    configure(rt, slots, policy, "transfer", prefetch=prefetch, vram_cap_gb=vram_gb)
    dec = GraphDecoder(model, rt, tmax=max(ctx, 128 + n_new + 8), kv_bits=kv_bits)
    # warm cache + capture graph using dec.prefill (no duplicate HF KV cache)
    for _, ids in prompts[:2]:
        nxt = dec.prefill(ids[0], start=0).argmax(-1)
        for _ in range(min(n_new, 24)):
            nxt = dec.next(nxt).argmax(-1)
    torch.cuda.reset_peak_memory_stats()
    dc = {}
    t_tot, n_tot = 0.0, 0
    for _, ids in prompts[2:]:
        torch.cuda.synchronize()
        nxt = dec.prefill(ids[0], start=0).argmax(-1)
        torch.cuda.synchronize()
        ap = runner.snap(rt)
        t1 = time.perf_counter()
        for _ in range(n_new - 1):
            nxt = dec.next(nxt).argmax(-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        end = runner.snap(rt)
        for k in end:
            dc[k] = dc.get(k, 0) + end[k] - ap[k]
        t_tot += dt
        n_tot += n_new - 1
    dec_hits = dc["hits"]
    dec_misses = dc["misses"]
    res = dict(
        status="ok",
        bits=rt.store.bits,
        vram_gb=vram_gb,
        ctx=ctx,
        policy=policy,
        prefetch=prefetch,
        kv_bits=kv_bits,
        slots=slots,
        total_experts=rt.store.L * rt.store.E,
        decode_tok_s=n_tot / t_tot,
        dec_hit_rate=dec_hits / max(1, dec_hits + dec_misses),
        dec_misses_per_token=dec_misses / max(1, n_tot),
        dec_h2d_mb_per_token=dc["bytes"] / 2**20 / max(1, n_tot),
        dec_prefetched_per_token=dc.get("prefetched", 0) / max(1, n_tot),
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
        kv_gib=plan["kv_gib"],
        decode_tokens=n_tot,
    )
    del dec
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vrams", default="4,6,8,12,16")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--kv-bits", type=int, default=16)
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    ap.add_argument("--out", default="results/vram_sweep.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    prompts = runner.load_prompts("data/prompts.jsonl", tok, a.n_prompts + 2, 128)
    for v in [float(x) for x in a.vrams.split(",")]:
        try:
            r = run_cell(model, cfg, rt, prompts, v, a.n_new, a.ctx, a.policy, a.prefetch, a.kv_bits)
        except Exception as e:
            r = dict(status="error", vram_gb=v, bits=a.bits, error=f"{type(e).__name__}: {str(e)[:200]}")
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        if r["status"] == "ok":
            print(
                f"bits={r['bits']} vram={v:4.1f}GB slots={r['slots']:4d} ({r['slots']/r['total_experts']:5.1%}) | "
                f"{r['decode_tok_s']:5.2f} tok/s | hit={r['dec_hit_rate']:5.1%} | "
                f"miss/tok={r['dec_misses_per_token']:5.1f} | h2d={r['dec_h2d_mb_per_token']:5.1f} MB/tok | "
                f"peak={r['peak_vram_gib']:.2f} GiB",
                flush=True,
            )
        else:
            print(f"bits={a.bits} vram={v:4.1f}GB -> {r}", flush=True)


if __name__ == "__main__":
    main()
