"""Pareto frontier benchmark for Cache-Aware Miss-Only Contribution Skipping (CAM-Skip)
and Cache-Aware Miss Substitution (CAM-Sub) on Qwen3-30B-A3B.

Measures BOTH:
  1. Decode throughput (tok/s), demand hit rate, H2D MB/tok, skipped/substituted misses per token
  2. Teacher-forced perplexity (PPL on real text, same 12 prompts / 869 tokens as ppl_graph.py)

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores \\
    python scripts/bench_cam_pareto.py --bits 4 --vram-gb 6 --policy lru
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
from wisp.model import configure, nbytes_of


@torch.no_grad()
def eval_cell(model, cfg, rt, speed_prompts, ppl_prompts, vram_gb, policy, prefetch, miss_skip, sub_ratio, n_new=64):
    plan = plan_slots(vram_gb, nbytes_of(model), rt.store, cfg, 1024, kv_mode="adaptive", misc_gib=1.4)
    slots = plan["slots"]
    configure(rt, slots, policy, "transfer", prefetch=prefetch, vram_cap_gb=vram_gb)
    dec = GraphDecoder(model, rt, tmax=1024, miss_skip_thresh=miss_skip, sub_ratio=sub_ratio)

    # 1. Warm cache & capture CUDA graphs
    for _, ids in speed_prompts[:2]:
        nxt = dec.prefill(ids[0], start=0).argmax(-1)
        for _ in range(24):
            nxt = dec.next(nxt).argmax(-1)

    # 2. Speed benchmark (6 prompts x 64 tokens)
    dc = {}
    t_tot, n_tot = 0.0, 0
    for _, ids in speed_prompts[2:]:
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

    # 3. Teacher-forced PPL on real text (same protocol as ppl_graph.py: prefix=48, total=128)
    nll = 0.0
    n_tok = 0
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

    tok_s = n_tot / t_tot
    ppl = math.exp(nll / max(1, n_tok))
    hits, misses = dc["hits"], dc["misses"]
    res = dict(
        vram_gb=vram_gb,
        policy=policy,
        prefetch=prefetch,
        miss_skip=miss_skip,
        sub_ratio=sub_ratio,
        slots=slots,
        decode_tok_s=tok_s,
        ppl=ppl,
        nll=nll / max(1, n_tok),
        ppl_tokens=n_tok,
        hit_rate=hits / max(1, hits + misses),
        misses_per_tok=misses / max(1, n_tot),
        h2d_mb_per_tok=dc["bytes"] / 2**20 / max(1, n_tot),
        skipped_per_tok=dc.get("skipped_misses", 0) / max(1, n_tot),
        sub_per_tok=dc.get("sub_misses", 0) / max(1, n_tot),
    )
    del dec
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=6)
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL"))
    ap.add_argument("--out", default="results/cam_pareto.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    speed_prompts = runner.load_prompts("data/prompts.jsonl", tok, 8, 128)
    ppl_prompts = runner.load_prompts("data/prompts.jsonl", tok, 12, 128)

    configs = [
        ("baseline", 0.0, 0.0),
        ("skip=0.06", 0.06, 0.0),
        ("skip=0.08", 0.08, 0.0),
        ("skip=0.10", 0.10, 0.0),
        ("skip=0.12", 0.12, 0.0),
        ("sub=0.85", 0.0, 0.85),
        ("sub=0.70", 0.0, 0.70),
        ("sub=0.50", 0.0, 0.50),
        ("hyb(0.75,0.08)", 0.08, 0.75),
        ("hyb(0.65,0.10)", 0.10, 0.65),
    ]
    print(
        f"\n=== CAM-Skip / CAM-Sub Pareto Frontier (bits={a.bits}, vram={a.vram_gb}GB, policy={a.policy}, prefetch={a.prefetch}) ===",
        flush=True,
    )
    print(
        f"{'Config':<15} | {'tok/s':>6} | {'PPL':>6} | {'Hit%':>6} | {'Miss/t':>6} | {'H2D MB':>6} | {'Skip/t':>6} | {'Sub/t':>6}",
        flush=True,
    )
    print("-" * 78, flush=True)
    for name, ms, sr in configs:
        r = eval_cell(model, cfg, rt, speed_prompts, ppl_prompts, a.vram_gb, a.policy, a.prefetch, ms, sr)
        r["name"] = name
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(
            f"{name:<15} | {r['decode_tok_s']:6.2f} | {r['ppl']:6.3f} | {r['hit_rate']:5.1%} | "
            f"{r['misses_per_tok']:6.1f} | {r['h2d_mb_per_tok']:6.1f} | {r['skipped_per_tok']:6.1f} | {r['sub_per_tok']:6.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
