# Results

All numbers are for Qwen3-30B-A3B, batch size 1, 128-token prompts and 64 generated tokens per prompt (greedy),
unless stated otherwise. Two machines were used, and numbers are only comparable within one machine.

| Machine | GPU | CPU / RAM | PCIe (measured) |
|---|---|---|---|
| A: cloud (Vast.ai) | RTX 3090 24 GB | Ryzen 9 7900 (24 threads), 128 GB | 26.7 GB/s |
| B: university server | A100 MIG slice 3g.20gb, capped to 8 GB | slow shared CPU, 32 GB | ≈24 GB/s |

"VRAM X GB" means the process was limited to X GB with `torch.cuda.set_per_process_memory_fraction`, not a card of
that size.

## Decode speed on machine B (8 GB, 4-bit experts, LRU)

| Step | Decode tok/s | Note |
|---|---|---|
| Paging, dequantize to bf16 then matmul | 7.53 | hit rate 76.5% |
| Fused dequant + GEMV kernels (`WISP_FUSED=1`) | 11.78 | hit rate 77.3% |
| One sync per layer, 2 launches (`WISP_FUSED=2`) | 14.73 | hit rate 76.5% |
| + RMSNorm patch | 16.53 | 14.71 without it (+12%) |
| + one-kernel rotary, GQA decode attention | 18.40 | 16.23 without it (+13%) |
| + CUDA graphs | **22.93** | 17.54 eager on the same prompts (1.31×); repeat run 22.82 vs 17.57 |

About 216 MB of experts cross PCIe per token. A single-layer micro-benchmark (8 experts, one token) took 1.65 ms on
the first path and 0.114 ms with the fused kernel, with 0.5% relative difference in the output.

After the fused kernels the GPU was busy only about 1.5 of every 3.2 seconds of decode; the rest was CPU time spent
launching small kernels (profiled with `profile_cpu.py`). The GPU→CPU syncs themselves cost 0.05 s per 40 tokens.
That is why the later steps target launch overhead rather than PCIe.

### 3-bit experts

Measured before the RMSNorm, attention and CUDA-graph steps: 14.82 tok/s at 8 GB, with an 87.5% hit rate and 88 MB
per token over PCIe (4-bit: 76.5% and 216 MB). Speed is the same as 4-bit because the bottleneck is the CPU, not the
transfer; 3-bit should matter more at smaller VRAM, which has not been measured yet.

### CUDA-graph correctness

Teacher-forced comparison of eager and graph decode (6 prompts × 48 steps, same input tokens for both): top-1 token
equal in 98.3% of steps, graph top-1 inside eager top-5 in 100%, largest logit difference 6.56, lowest cosine
similarity 0.92 (a single step). That step is probably a near-tie in expert selection flipped by bf16 rounding, but
this is not confirmed. A perplexity comparison (`ppl_graph.py`) has not been run yet.

## Quality per expert bit-width (machine B)

Perplexity on 30 windows × 512 tokens; MMLU on 200 questions, zero-shot.

| Experts | PPL English | PPL Indonesian | MMLU | Expert size |
|---|---|---|---|---|
| 4-bit | 12.31 | 7.04 | 79.0% | 2.39 MiB |
| 3-bit | 13.04 | 7.56 | 78.0% | 1.83 MiB |
| 2-bit | 41.77 | 31.79 | 22.0% | 1.27 MiB |

2-bit is broken (MMLU below the 25% of random guessing). MMLU on 200 questions has about ±3 points of noise. There is
no bf16 reference because the bf16 model does not fit in 32 GB of RAM.

## Earlier experiments on machine A (non-fused path)

These ran before the fused kernels existed, so absolute speeds are lower than on the path used today.

**H1, paging vs static placement** (bf16 experts, 22 GB, cache holds 2,039 of 6,144 experts; median of 3 runs):

| Policy | Decode tok/s | Hit rate | vs static |
|---|---|---|---|
| Static (pinned from a profile), misses copied | 11.6 | 62.5% | 1.00× |
| Static, misses computed on the CPU | 10.4 | 59.3% | 0.89× |
| Working-set (frequency-based) | 17.7 | 76.9% | 1.52× |
| LRU | 20.0 | 77.5% | 1.72× |

Plain LRU beat the frequency-based policy, so recency matters more than global popularity. All later runs use LRU.

**H2, does PCIe explain the speed?** Modelling time per token as a fixed compute cost plus misses × expert size /
measured PCIe bandwidth predicted 16 held-out configurations (4 VRAM budgets × 5 bit-widths) with a median error of
0.3% (max 2.7%). A free fit gives an effective bandwidth of 25.8 GB/s, R² = 0.998. Compute and transfer did not overlap.

**H3, quantized experts dequantized on every use** (decode tok/s, LRU):

| VRAM | bf16 | 8-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| 8 GB | 9.1 | 9.9 | 12.3 | 10.0 | 11.9 |
| 12 GB | 12.1 | 11.5 | 13.3 | 10.4 | 12.1 |
| 16 GB | 14.7 | 12.4 | 13.6 | 10.4 | 12.1 |
| 22 GB | 19.9 | 13.2 | 13.6 | 10.5 | 12.1 |

Quantization only helped at 8 GB: dequantizing on every use raised the fixed cost per token from 33 ms (bf16) to
73 ms (4-bit). This is what the fused kernels later removed.

**H3b, dequantize once on arrival** (experts cross PCIe quantized, are stored as bf16 in the cache): small gains,
for example 3-bit at 16 GB 16.5 tok/s (1.12× bf16), because the per-miss overhead (about 0.15 ms) exceeded the
transfer it saved.

**H4, computing misses on the CPU**: not competitive on machine B, whose CPU is about 10× slower than machine A's.

## Not measured yet

- Comparison with vLLM CPU offloading on the same machine.
- 3-bit experts with CUDA graphs across VRAM budgets (4–16 GB).
- gpt-oss-20b adapter on a GPU and fused Triton kernels for it.
- A real 8 GB card instead of a capped larger GPU.

## Continuation experiments (Machine C: A100-SXM4-40GB, 12.3 GB/s PCIe)

Measured on an A100-SXM4-40GB (83 GiB host RAM, PCIe H2D 11.4–12.3 GB/s, PyTorch 2.14, Triton 3.8, Transformers 5.24),
Qwen3-30B-A3B, 4-bit experts, greedy decode, unless noted.

### CUDA-graph perplexity and outlier diagnosis

- **`ppl_graph.py`** (12 prompts, 869 scored tokens, 4-bit, 8 GB):
  - Eager (bf16 KV): mean NLL **2.0208** (PPL **7.545**)
  - CUDA graph (bf16 KV): mean NLL **2.0351** (PPL **7.653**, +0.014 NLL; median cosine **0.99940**)
  - CUDA graph (INT8 KV): mean NLL **2.0598** (PPL **7.844**, +0.025 NLL vs graph bf16; median cosine **0.99865**)
- **`diagnose_graph_outlier.py`** (6 prompts × 48 steps = 288 steps):
  - Top-1 agreement **96.9%**, graph top-1 inside eager top-5 **100.0%**, min cosine **0.91225**.
  - **26/26 (100%)** of steps with cosine `< 0.995` had at least one expert-routing flip; the worst step (`cos=0.912`)
    flipped one expert at layer 7 which cascaded into 22 layers, yet still matched top-1. This confirms the near-tie
    hypothesis above.

### VRAM scaling (5–16 GB), speculative prefetch, and cache policies

Baseline `bench_graph.py` (fixed KV, 8 GB, LRU, no prefetch) on Machine C: **12.15 tok/s** eager → **15.83 tok/s**
CUDA graph (**1.30×**). With adaptive KV (`dec.prefill()`), O(1) LRU / Clock-3, early-exit Triton GQA decode attention,
and cross-layer speculative prefetch (`prefetch=True`):

| VRAM | Slots | Policy | Prefetch | Decode tok/s | Demand hit | H2D MB/tok | Peak VRAM |
|---:|---:|---|---|---:|---:|---:|---:|
| 5 GB | 117 (1.9%) | LRU | off | 9.58 | 0.0% | 918.0 | 3.61 GiB |
| 5 GB | 117 (1.9%) | WSA | off | **11.22** | **15.4%** | 776.8 | 3.61 GiB |
| 6 GB | 546 (8.9%) | LRU | off | 14.99 | 46.8% | 488.6 | 4.62 GiB |
| 6 GB | 546 (8.9%) | Clock-3 | on | **18.67** | **88.3%** | 591.6 | 4.61 GiB |
| 8 GB | 1,402 (22.8%) | LRU | off | 23.21 | 74.9% | 230.3 | 6.62 GiB |
| 8 GB | 1,402 (22.8%) | LRU | on | 28.19 | 94.0% | 284.2 | 6.61 GiB |
| 8 GB | 1,402 (22.8%) | Clock-3 | on | **31.82** | **94.0%** | 264.8 | 6.62 GiB |
| 12 GB | 3,116 (50.7%) | LRU | off | 40.97 | 95.5% | 41.3 | 10.63 GiB |
| 16 GB | 4,829 (78.6%) | LRU | off | 49.57 | 99.7% | 3.1 | 14.64 GiB |

Trace-driven cache policy simulation (`eval_cache_policies.py`, 1,008 decode steps across 16 prompts) explains the 5 GB
result: when `slots < L × k` (384 experts/token), LRU, SLRU, and Clock-3 collapse to **0.0% hit rate** due to cyclic
thrashing across the 48 layers, while frequency-based **WSA** retains **24.2%** hit rate (250 slots). At 600–1,100 slots
Clock-3 edges out LRU (`53.5%` vs `52.1%` at 600 slots); at 1,800+ slots plain LRU wins.

### Long context (H5): INT8 KV cache + early-exit Triton decode attention (8 GB, 4-bit)

Symmetric per-token, per-head INT8 KV (`kv_bits=8`) cuts KV memory by **1.97×**, returning ~700 expert slots at 32K
context. Both paths use the early-exit Triton GQA decode attention kernel (`gqa_decode_attn`) which skips KV positions
`> pos` inside CUDA graphs:

| Context (`pos`) | BF16 KV slots / hit / tok/s | INT8 KV slots / hit / tok/s | Speedup |
|---:|---|---|---:|
| 1,024 (512) | 1,574 / 87.6% / 34.36 | 1,595 / 88.1% / 32.06 | 0.93× |
| 4,096 (2,048) | 1,441 / 85.0% / 28.77 | 1,528 / 88.4% / 29.00 | 1.01× |
| 8,192 (4,096) | 1,264 / 74.8% / 21.27 | 1,438 / 78.0% / 20.80 | 0.98× |
| 16,384 (8,192) | 911 / 59.6% / 14.80 | 1,259 / 72.3% / **16.42** | **1.11×** |
| 32,768 (16,384) | 204 / 0.0% / 7.37 | 900 / **60.0%** / **11.30** | **1.53×** |

Live elastic context resizing (`4K → 8K → 16K → 4K`) was verified on GPU under the 8 GB cap (peak `6.72 GiB`,
`0.36–0.42 s` per resize).

### Vectorized 3-bit Triton kernel

Rewriting `_gate_up_kernel3` and `_down_sum_kernel3` in `wisp/kernels.py` to unpack 8 codes from 3 contiguous bytes
(`BLOCK_R=32` / `8×` smaller register tile) cut single-layer MoE decode latency (`fused_bench.py`) from
**0.176 ms/layer** to **0.077 ms/layer (2.29× faster)**, making 3-bit faster than 4-bit (**0.084 ms/layer**).

### Cache-Aware Miss Skipping & Substitution (CAM-Skip / CAM-Sub / CAM-Hybrid)

Measured with `scripts/bench_cam_pareto.py` (4-bit, CUDA graphs, speed on 6 prompts × 64 tokens + PPL on 12 prompts /
869 tokens). Full tables in [docs/continuation.md](continuation.md):

- **6 GB VRAM (LRU, no prefetch):** baseline **16.39 tok/s** (PPL `7.546`, `47.5%` hit) → `CAM-Hybrid(0.75, 0.08)`
  reaches **21.50 tok/s (+31.2%)** at PPL `7.830` (`63.0%` hit), strictly Pareto-dominating both pure `CAM-Skip`
  (`skip=0.08`: `19.66 tok/s`, PPL `8.186`) and pure `CAM-Sub` (`sub=0.50`: `21.22 tok/s`, PPL `7.902`).
- **8 GB VRAM (Clock-3 + speculative prefetch):** baseline **31.82 tok/s** (PPL `7.546`, `94.0%` hit, `22.8` misses/tok)
  → `CAM-Hybrid(0.65, 0.10)` reaches **35.42 tok/s** (**2.24×** over baseline CUDA-graph `15.83 tok/s`) with **99.1%**
  demand hit rate (`3.5` misses/tok, `214.8 MB/tok` H2D) and PPL **7.463** (no degradation).

### Dual-Tier Sparse KV Paging (32K–256K Context on 8 GB VRAM)

Measured with `scripts/bench_256k.py` (`SparsePagedKV` + `paged_gqa_decode_int8`, 262,144-token pinned INT8 host KV
store `12.19 GiB` + GPU Quest `k_min`/`k_max` index + GPU LRU KV page cache `0.57–0.66 GiB`, leaving `1,293–1,332`
MoE expert slots under an 8 GB VRAM cap):

- **Real Needle-in-a-Haystack (16,071 tokens, passkey `739412` at 50% depth, evicted to CPU RAM):** **PASS** (exact
  recall `'739412'` with `P=64, top_k=48`, peak VRAM `6.96 GiB`).
- **32K → 256K decode scaling (flat `6.56–6.60 GiB` peak VRAM, `98.8–99.9%` expert hit rate):**
  - Eager (`R=1`): `P=128` **6.89 tok/s** (4-bit) / **8.15 tok/s** (3-bit); `P=64` **4.98 tok/s** (4-bit, NIAH PASS).
  - **CUDA-Graphed + Flat 1-DMA KV Pages + Periodic Quest Re-Scoring (`rescore_every = R`, TidalDecode/ArkVale-style, INT8 non-experts, `6.57 GiB` peak):**
    - `P=64, R=8` (4-bit, `1,902` slots, **16K NIAH PASS `'739412'`**): **22.48 tok/s @ 128K**, **22.21 tok/s @ 256K** (**4.46×** vs eager).
    - `P=128, R=16` (4-bit, `1,941` slots): **27.13 tok/s @ 128K**, **27.66 tok/s @ 256K** (`99.8%` ExpHit, `4.3 MB/tok` KV H2D).
    - `P=128, R=16` (3-bit, `2,539` slots): **27.42 tok/s @ 128K**, **28.68 tok/s @ 256K** (`99.9%` ExpHit, `4.3 MB/tok` KV H2D).

### Head-to-head vs `llama.cpp` (≤ 8 GB VRAM, same machine)

Measured `llama.cpp` (`b1-451ada1`, CUDA SM_80, FlashAttention on, `Qwen3-30B-A3B-Q4_K_M.gguf`, `p=128, n=64`) on
Machine C:

- `llama.cpp` classic `-ngl 18` (~6.7 GiB): **24.41 tok/s**
- `llama.cpp` MoE-aware `--n-cpu-moe 48` (1.1 GiB, all experts on CPU): **21.97 tok/s**
- `llama.cpp` MoE-aware `--n-cpu-moe 30` (7.47 GiB, best ≤ 8 GB, `-t 6`): **33.35 tok/s** (`-t 12`: 31.18 ± 12.7)
- WiSP Runtime (Clock-3 + Prefetch, exact routing, 6.62 GiB): **31.82 tok/s**
- WiSP Runtime (Clock-3 + Prefetch + `CAM-Hybrid(0.65, 0.10)`, 6.62 GiB): **35.42 tok/s** (**+6.2%** over best-tuned
  `llama.cpp` ≤ 8 GB, PPL `7.463` vs `7.546`).
- WiSP Runtime + **INT8 Non-Expert Weights** (`2.87 → 1.45 GiB`, +605 slots at 4-bit, `scripts/bench_int8_nonexperts.py`):
  - **4-bit, 8 GB** (`2,033` slots, `6.71 GiB` peak): **38.36 tok/s** (exact, `+15.0%` vs `llama.cpp`, PPL `7.592`) /
    **40.08 tok/s** (`CAM-Hybrid`, `+20.2%` vs `llama.cpp`, `99.5%` hit, `1.9` misses/tok, PPL `7.542`).
  - **4-bit, 4–6 GB**: `4 GB: 19.14` (`2.87 GiB` peak) | `5 GB: 26.91` | `6 GB: 32.11 tok/s`.
  - **3-bit, 4–8 GB** (`11.0 GiB` host RAM, vectorized 3-bit kernel, PPL `8.951` exact / `8.979` hyb):
    - `4 GB` (530 slots, `2.97 GiB` peak): **26.32 tok/s** (`98.2%` hit)
    - `5 GB` (1,006 slots, `3.83 GiB` peak): **35.82 tok/s** (`98.7%` hit — beats 8 GB `llama.cpp`!)
    - `6 GB` (1,538 slots, `4.80 GiB` peak): **38.51 tok/s** (exact) / **40.06 tok/s** (`CAM-Hybrid`, `99.2%` hit)
    - `8 GB` (2,658 slots, `6.81 GiB` peak): **47.77 tok/s** (exact) / **47.86 tok/s** (`CAM-Hybrid`, `99.7%` hit,
      `1.1` misses/tok, `+43.5%` vs `llama.cpp`!)
    - **256K context (`262,016` tokens) on 8 GB** (`2,539` slots = 41.3%, `6.56 GiB` peak): **8.15 tok/s** (`99.6%`
      expert hit, `100%` KV page hit). Full tables in [docs/continuation.md](continuation.md).
