"""Benchmark INT8 Non-Expert Weights (Attention + lm_head + Embeddings) across 4, 5, 6, and 8 GB VRAM!
Measures VRAM savings, 869-token PPL, and decode tok/s with Clock-3 + Prefetch + CAM-Hybrid.

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores WISP_COMPILE=0 \
    python scripts/bench_int8_nonexperts.py
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("WISP_FUSED", "2")
import torch
import torch.nn.functional as F

from wisp import runner
from wisp.budget import plan_slots
from wisp.graphdec import GraphDecoder
from wisp.int8_linear import quantize_nonexperts_int8
from wisp.model import configure, nbytes_of


@torch.no_grad()
def run_cell(model, cfg, rt, prompts, vram_gb, policy, prefetch, miss_skip, sub_ratio, n_new=64, misc_gib=1.35):
    plan = plan_slots(vram_gb, nbytes_of(model), rt.store, cfg, 1024, kv_mode="adaptive", misc_gib=misc_gib)
    slots = plan["slots"]
    if slots < 2 * cfg.num_experts_per_tok:
        return dict(status="oom", vram_gb=vram_gb, slots=slots)
    configure(rt, slots, policy, "transfer", prefetch=prefetch, vram_cap_gb=vram_gb)
    dec = GraphDecoder(model, rt, tmax=1024, miss_skip_thresh=miss_skip, sub_ratio=sub_ratio)
    for _, ids in prompts[:2]:
        nxt = dec.prefill(ids[0], start=0).argmax(-1)
        for _ in range(24):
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
    hits, misses = dc["hits"], dc["misses"]
    res = dict(
        status="ok",
        vram_gb=vram_gb,
        policy=policy,
        prefetch=prefetch,
        miss_skip=miss_skip,
        sub_ratio=sub_ratio,
        slots=slots,
        decode_tok_s=n_tot / t_tot,
        hit_rate=hits / max(1, hits + misses),
        misses_per_tok=misses / max(1, n_tot),
        h2d_mb_per_tok=dc["bytes"] / 2**20 / max(1, n_tot),
        peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    del dec
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def eval_ppl(model, cfg, rt, ppl_prompts, vram_gb, policy, prefetch, miss_skip, sub_ratio):
    plan = plan_slots(vram_gb, nbytes_of(model), rt.store, cfg, 1024, kv_mode="adaptive", misc_gib=1.35)
    configure(rt, plan["slots"], policy, "transfer", prefetch=prefetch, vram_cap_gb=vram_gb)
    dec = GraphDecoder(model, rt, tmax=1024, miss_skip_thresh=miss_skip, sub_ratio=sub_ratio)
    nll, n_tok = 0.0, 0
    prefix, total = 48, 128
    for _, ids in ppl_prompts:
        if ids.shape[1] < total:
            continue
        ids_g = ids[0].cuda()
        dec.prefill(ids_g[:prefix], start=0)
        for t in range(prefix, total - 1):
            g = dec.next(ids_g[t : t + 1]).float()
            nll += F.cross_entropy(g, ids_g[t + 1 : t + 2]).item()
            n_tok += 1
    del dec
    torch.cuda.empty_cache()
    return math.exp(nll / max(1, n_tok)), n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    ap.add_argument("--out", default="results/int8_nonexperts.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    quantize_nonexperts_int8(model)

    speed_prompts = runner.load_prompts("data/prompts.jsonl", tok, 8, 128)
    ppl_prompts = runner.load_prompts("data/prompts.jsonl", tok, 12, 128)

    # 1. Perplexity check at 8 GB (exact + CAM-Hybrid)
    ppl_exact, ntok = eval_ppl(model, cfg, rt, ppl_prompts, 8.0, "clock", True, 0.0, 0.0)
    ppl_hyb, _ = eval_ppl(model, cfg, rt, ppl_prompts, 8.0, "clock", True, 0.10, 0.65)
    print(f"\n[ppl] INT8 non-experts ({ntok} tok): exact={ppl_exact:.3f}  CAM-Hybrid={ppl_hyb:.3f} (ref BF16=7.546)", flush=True)

    # 2. VRAM scaling: 4, 5, 6, 8 GB!
    cells = [
        ("4GB WSA+pf+hyb", 4.0, "wsa", True, 0.10, 0.65, 1.15),
        ("5GB Clk+pf+hyb", 5.0, "clock", True, 0.10, 0.65, 1.30),
        ("6GB Clk+pf", 6.0, "clock", True, 0.0, 0.0, 1.35),
        ("6GB Clk+pf+hyb", 6.0, "clock", True, 0.10, 0.65, 1.35),
        ("8GB Clk+pf", 8.0, "clock", True, 0.0, 0.0, 1.35),
        ("8GB Clk+pf+hyb", 8.0, "clock", True, 0.10, 0.65, 1.35),
    ]
    print(f"\n{'Config':<16} | {'Slots':>5} | {'tok/s':>6} | {'Hit%':>6} | {'Miss/t':>6} | {'H2D MB':>6} | {'PeakVRAM':>8}", flush=True)
    print("-" * 70, flush=True)
    for name, v, pol, pf, ms, sr, misc in cells:
        try:
            r = run_cell(model, cfg, rt, speed_prompts, v, pol, pf, ms, sr, misc_gib=misc)
        except Exception as e:
            r = dict(status="error", vram_gb=v, error=f"{type(e).__name__}: {str(e)[:150]}")
        r["name"] = name
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        if r["status"] == "ok":
            print(
                f"{name:<16} | {r['slots']:5d} | {r['decode_tok_s']:6.2f} | {r['hit_rate']:5.1%} | "
                f"{r['misses_per_tok']:6.1f} | {r['h2d_mb_per_tok']:6.1f} | {r['peak_vram_gib']:6.2f}GB",
                flush=True,
            )
        else:
            print(f"{name:<16} -> {r}", flush=True)


if __name__ == "__main__":
    main()
