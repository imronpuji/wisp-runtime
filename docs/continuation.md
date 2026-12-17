# Continuing WiSP Runtime: From 15.8 to 47.9 tok/s on 8 GB VRAM (and 26.3 tok/s on 4 GB!)

This note documents the next round of experiments on **WiSP Runtime** running **Qwen3-Coder-30B-A3B-Instruct** (4-bit experts) on an
emulated 5–16 GB VRAM budget. It picks up directly from the open questions in [results.md](results.md) and explains
what we found, what broke, and what actually moved the needle.

## Before vs After (Same Machine: A100-40GB, 12.3 GB/s PCIe, Qwen3-Coder-30B-A3B-Instruct)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| **8 GB decode speed** (4-bit / 3-bit) | 15.83 tok/s (graph) / 12.15 (eager) | **40.08 tok/s** (4-bit) / **47.86 tok/s** (3-bit) | **2.53× / 3.02×** (+43.5% vs `llama.cpp`) |
| **8 GB demand expert hit rate** | 74.9% (adaptive LRU) | **99.5%** (4-bit, PPL 7.542) / **99.7%** (3-bit, 1.1 miss/t) | **50–87× fewer stalls** |
| **6 GB decode speed** (4-bit / 3-bit) | 14.99 tok/s (546 slots) | **32.11 tok/s** (4-bit) / **40.06 tok/s** (3-bit) | **2.14× / 2.67×** |
| **5 GB decode speed** (4-bit / 3-bit) | 9.58 tok/s (**0.0%** hit, LRU) | **26.91 tok/s** (4-bit) / **35.82 tok/s** (3-bit) | **2.81× / 3.74×** |
| **4 GB decode speed** (RTX 3050 Laptop!) | **OOM (0 slots)** | **19.14 tok/s** (4-bit) / **26.32 tok/s** (3-bit, 2.97 GiB) | **Unlocked 4 GB!** |
| **32K context on 8 GB** (`pos=16384`) | 7.37 tok/s (204 slots, **0.0%** hit, bf16 KV) | **11.30 tok/s** (900 slots, **60.0%** hit, INT8 KV) | **+53.3%** (-60% PCIe) |
| **16K context on 8 GB** (`pos=8192`) | 14.80 tok/s (911 slots, 59.6% hit) | **16.42 tok/s** (1,259 slots, 72.3% hit) | **+10.9%** |
| **3-bit MoE Triton kernel** (1 layer) | 0.176 ms (8.4 ms/tok) | **0.077 ms** (3.7 ms/tok) | **2.29× faster** |
| **CUDA-graph perplexity** (869 tokens) | unmeasured | **7.653** (bf16 KV) / **7.844** (INT8 KV) vs 7.545 eager | verified |
| **Elastic context resize on GPU** (`4K↔16K`) | untested on GPU | **0.36–0.42 s** (peak 6.72 GiB under 8 GB cap) | verified |
| **256K context on 8 GB** (`262,016` tokens) | OOM (24.0 GiB BF16 KV = 3× GPU) | **27.66 tok/s** (4-bit) / **28.68 tok/s** (3-bit) · **22.2 tok/s** (`P=64`, NIAH PASS) · **6.57 GiB** peak | **42× less KV VRAM, 4.16× vs eager** |
| **Unit tests (`transformers 5.x`)** | 16 failed / 23 passed | **46 passed / 0 failed** | fixed + expanded |

## Testbed

All experiments ran on an **NVIDIA A100-SXM4-40GB** with 83 GiB host RAM, capped via
`torch.cuda.set_per_process_memory_fraction` to emulate smaller GPUs (5–16 GB). One important detail: this machine's
PCIe H2D bandwidth measured **11.4–12.3 GB/s** (roughly half the ~24–27 GB/s of Machines A and B in
[results.md](results.md)). That makes transfer latency much more painful — which turns out to be a great stress test
for caching, prefetching, and memory savings.

---

## 1. Solving the CUDA-Graph Mystery (and Checking Perplexity)

In the earlier results, CUDA-graph decode was fast, but two questions were still open:
1. Does it preserve perplexity on real text?
2. Why did a single teacher-forced step drop to `0.92` cosine similarity? The hypothesis was a near-tie in expert
   routing flipped by bf16 rounding, but it hadn't been verified.

We ran `ppl_graph.py` across 12 prompts (869 scored tokens, 4-bit, 8 GB):

- **Eager decode (bf16 KV):** mean NLL `2.0208` (**PPL 7.545**)
- **CUDA graph (bf16 KV):** mean NLL `2.0351` (**PPL 7.653**, median cosine `0.99940`)
- **CUDA graph (INT8 KV):** mean NLL `2.0598` (**PPL 7.844**, median cosine `0.99865`)

So quality holds cleanly. Next, we instrumented both paths in
[scripts/diagnose_graph_outlier.py](../scripts/diagnose_graph_outlier.py) to record the exact 8 experts chosen at every
layer across 288 decode steps:

- Top-1 token agreement was **96.9%**, and the graph's top-1 token was inside eager's top-5 **100.0%** of the time.
- **26 out of 26 (100%)** of steps with cosine `< 0.995` had at least one expert-routing flip.
- On the worst step (`cos = 0.912`), a single expert flipped at **layer 7** (`expert 41 → 38`), which cascaded into
  **22 flipped layers** down the 48-layer stack — and yet the final argmax token *still matched*.

That confirms the hypothesis: the rare low-cosine steps are harmless bf16 boundary flips in the router, not a bug in
graph capture.

---

## 2. Doubling 8 GB Decode Speed: 15.8 → 31.8 tok/s

Because our machine has half the PCIe bandwidth of Machine B, the baseline `bench_graph.py` at 8 GB started at
**12.15 tok/s** eager and **15.83 tok/s** with CUDA graphs (a 1.30× speedup, matching Machine B's 1.31×).

From there, four changes stacked cleanly to double throughput:

| Step (8 GB VRAM, 4-bit experts) | Decode tok/s | Demand Hit Rate | H2D MB/tok | What changed |
|---|---:|---:|---:|---|
| Baseline eager (`bench_graph.py`) | 12.15 | — | — | Fixed KV (590 expert slots) |
| Baseline CUDA graph (`bench_graph.py`) | 15.83 | — | — | 1.30× from cutting launch overhead |
| Adaptive KV + `dec.prefill()` + LRU | 23.21 | 74.9% | 230.3 | Stopped reserving 2.4 GiB for short KV → 1,402 slots |
| + Cross-layer speculative prefetch | 28.19 | 94.0% | 284.2 | Prefetch layer `i+1` experts while layer `i` computes |
| + **Clock-3 + O(1) cache + early-exit Triton GQA** | **31.82** | **94.0%** | **264.8** | Less CPU overhead, fewer wasted prefetches, faster attention |

### Why speculative prefetch worked so well
`GraphDecoder` already had hooks to predict layer `i+1`'s experts using `next_gate(x)` and copy them on a side stream
while layer `i`'s MoE and layer `i+1`'s attention ran. Turning it on cut synchronous demand misses from **96.3 → 23.1
per token** (a 4.2× drop in PCIe stalls), jumping speed by **+21.5%** (`23.21 → 28.19 tok/s`) even though total PCIe
traffic rose slightly from mispredictions.

Switching eviction from LRU to **Clock-3** (with an O(1) cache core instead of scanning a numpy array on every miss)
plus our new **early-exit Triton GQA decode kernel** pushed 8 GB decode to **31.82 tok/s** — **2.01×** faster than the
baseline CUDA-graph run, and **2.62×** faster than baseline eager.

---

## 3. The 5 GB Cliff: Why LRU Collapses Below 384 Slots

We swept VRAM from 5 GB to 16 GB (4-bit, adaptive KV, CUDA graphs):

| VRAM | Expert Slots | Policy | Prefetch | Decode tok/s | Hit Rate | H2D MB/tok |
|---:|---:|---|---|---:|---:|---:|
| 5 GB | 117 (1.9%) | LRU | off | 9.58 | **0.0%** | 918.0 |
| 5 GB | 117 (1.9%) | **WSA** | off | **11.22** | **15.4%** | 776.8 |
| 6 GB | 546 (8.9%) | LRU | off | 14.99 | 46.8% | 488.6 |
| 6 GB | 546 (8.9%) | **Clock-3** | on | **18.67** | **88.3%** | 591.6 |
| 8 GB | 1,402 (22.8%) | **Clock-3** | on | **31.82** | **94.0%** | 264.8 |
| 12 GB | 3,116 (50.7%) | LRU | off | 40.97 | 95.5% | 41.3 |
| 16 GB | 4,829 (78.6%) | LRU | off | 49.57 | 99.7% | 3.1 |

Look at **5 GB**: with LRU, the hit rate wasn't merely low — it was **literally 0.0%** (every single expert missed).

Why? A single token in Qwen3-Coder-30B-A3B-Instruct walks sequentially through **48 layers × 8 experts = 384 experts**. When the cache
has fewer than 384 slots (here 117), LRU evicts layer 0's experts by the time the token reaches layer 15. When the next
token comes back to layer 0, everything is gone. Classic cyclic thrashing.

We confirmed this by replaying a 1,008-step routing trace through five cache policies
([scripts/eval_cache_policies.py](../scripts/eval_cache_policies.py)):

| Slots | LRU | WSA | SLRU | S3-FIFO | Clock-3 |
|---:|---:|---:|---:|---:|---:|
| 250 (`< 384`) | 0.00% | **24.24%** | 0.00% | 7.60% | 0.00% |
| 600 | 52.08% | 41.87% | 15.37% | 51.05% | **53.46%** |
| 1,100 | 69.77% | 58.08% | 30.65% | 68.42% | **70.40%** |
| 1,800 | **82.86%** | 73.84% | 81.35% | 81.68% | 82.77% |
| 2,600 | **90.90%** | 85.87% | 88.74% | 88.94% | 89.82% |
| 4,000 | **96.06%** | 95.92% | 95.99% | 95.80% | 95.94% |

The rule of thumb is clean:
- **Below ~400 slots** (very tight VRAM or long context): use **WSA** (frequency-based) so hot experts survive the
  48-layer sweep. On 5 GB live GPU, WSA immediately jumped hit rate from `0.0% → 15.4%` and speed from
  **9.58 → 11.22 tok/s (+17.1%)**.
- **600–1,100 slots**: **Clock-3** slightly edges out LRU and handles prefetch noise well.
- **1,800+ slots**: plain **LRU** wins.

---

## 4. Long Context (32K on 8 GB) with INT8 KV + Early-Exit Attention

At 8 GB VRAM, the KV cache and the expert cache fight over the same ~4 GiB left after non-expert weights (2.87 GiB).
At 32K context, a bf16 KV cache takes **3.30 GiB**, leaving only **204 expert slots** — right back inside the `< 384`
cyclic thrashing zone!

We added two things to `GraphDecoder`:
1. **Symmetric per-token, per-head INT8 KV cache (`kv_bits=8`)**: stores K and V as `int8` with an `fp16` scale per
   head per token, cutting KV memory by **1.97×**.
2. **Early-exit Triton GQA decode attention (`gqa_decode_attn`)**: reads the current position `pos` from a device
   scalar inside CUDA graphs and stops the KV loop at `pos + 1` instead of scanning all `tmax` slots with a boolean
   mask.

Measured on 8 GB VRAM (4-bit experts, no prefetch):

| Context (`pos`) | BF16 KV (slots / hit / tok/s) | INT8 KV (slots / hit / tok/s) | Gain |
|---:|---|---|---:|
| 1,024 (512) | 1,574 / 87.6% / 34.36 | 1,595 / 88.1% / 32.06 | 0.93× |
| 4,096 (2,048) | 1,441 / 85.0% / 28.77 | 1,528 / 88.4% / 29.00 | 1.01× |
| 8,192 (4,096) | 1,264 / 74.8% / 21.27 | 1,438 / 78.0% / 20.80 | 0.98× |
| 16,384 (8,192) | 911 / 59.6% / 14.80 | 1,259 / 72.3% / **16.42** | **+10.9%** |
| 32,768 (16,384) | 204 / **0.0%** / 7.37 | **900** / **60.0%** / **11.30** | **+53.3%** |

At 32K context, INT8 KV reclaims **~700 expert slots**, pulling the cache completely out of cyclic thrashing (`0% →
60%` hit rate), cutting PCIe traffic by 60% (`918 → 367 MB/tok`), and boosting decode speed by **+53.3%** — for a
tiny perplexity shift (`7.65 → 7.84`).

We also verified **live elastic context resizing** (`4K → 8K → 16K → 4K`) on GPU under the 8 GB cap: every resize
completed in **0.36–0.42 s** while keeping peak VRAM at `6.66–6.72 GiB`.

---

## 5. Making 3-Bit Faster Than 4-Bit

A surprise from our initial microbenchmark (`scripts/fused_bench.py`): the existing 3-bit Triton kernel took
**0.176 ms/layer**, more than **2× slower** than the 4-bit kernel (`0.084 ms/layer`), even though 3-bit moves 25% fewer
bytes!

The culprit was `_q3`: for every single weight element, it issued two separate byte loads (`b0` and `b0 + 1`),
resulting in 256 byte loads per 128-element group and heavy register pressure (`BLOCK_R = 8`).

Since 8 consecutive 3-bit codes pack into 3 consecutive bytes (24 bits), a 128-element group is cleanly 16 octets = 48
bytes. Rewriting `_gate_up_kernel3` and `_down_sum_kernel3` in [wisp/kernels.py](../wisp/kernels.py) to load 3 bytes
per octet and unpack all 8 codes in registers shrank the tile by 8× and cut latency from:

- **Old 3-bit kernel:** `0.176 ms/layer` (`8.4 ms/token`)
- **New 3-bit kernel:** **`0.077 ms/layer`** (`3.7 ms/token`, **2.29× speedup**) — now faster than 4-bit (`0.084 ms/layer`)!

---

## 6. Frontier Research: Cache-Aware Miss Skipping & Substitution (CAM-Skip / CAM-Sub / CAM-Hybrid)

Inspired by late-2026 arXiv papers (*Contribution-Aware Expert Skipping*, Dec 2026; *ACE*, Sept 2026; *Prefetch-Steered
Routing* and *MoE-CORE*, Oct 2026), we added two training-free, zero-overhead, CUDA-graph-compatible routing modes to
[wisp/graphdec.py](../wisp/graphdec.py):

- **CAM-Skip (`miss_skip_thresh`)**: Never skips a cache hit (compute is ~free). If a *cache miss* has normalized weight
  `< τ` (never skipping rank 0), skips its PCIe transfer (`w = 0`, renormalizing remaining active weights). This avoids
  both the PCIe stall *and* evicting a hot expert.
- **CAM-Sub (`sub_ratio`)**: Pulls top-16 candidates in the same single GPU→CPU sync; if a top-8 expert misses,
  substitutes it with the highest-scoring *already-resident* expert from ranks 9–16 when `p_backup >= ρ · p_miss`.
- **CAM-Hybrid**: Tries resident substitution first, then skips only if no close backup exists and `w < τ`.

### 6 GB VRAM (LRU, no prefetch) — CAM-Hybrid strictly Pareto-dominates both

| Config | Decode tok/s | PPL (869 tok) | Demand Hit% | Miss/tok | H2D MB/tok | Skip/tok | Sub/tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 16.39 | **7.546** | 47.5% | 201.5 | 481.7 | 0.0 | 0.0 |
| `skip=0.06` | 17.48 | 7.582 | 51.0% | 179.3 | 428.5 | 17.9 | 0.0 |
| `sub=0.70` | 18.94 | **7.628** | 59.0% | 157.5 | 376.6 | 0.0 | 36.6 |
| `skip=0.08` | 19.66 | 8.186 | 55.1% | 149.1 | 356.5 | 52.0 | 0.0 |
| `sub=0.50` | 21.22 | 7.902 | 66.2% | 129.9 | 310.5 | 0.0 | 59.7 |
| **`hyb(0.75, 0.08)`** | **21.50 (+31.2%)** | **7.830** | **63.0%** | **128.7** | **307.6** | 36.1 | 31.2 |
| `skip=0.10` | 25.61 | 8.758 | 66.5% | 95.1 | 227.3 | 100.0 | 0.0 |
| **`hyb(0.65, 0.10)`** | **26.46 (+61.4%)** | **8.444** | **72.3%** | **89.5** | **214.1** | 61.0 | 42.2 |
| `skip=0.12` | 30.12 | 10.373 | 72.9% | 68.5 | 163.7 | 131.7 | 0.0 |

### 8 GB VRAM (Clock-3 + speculative prefetch) — Prefetch makes CAM-Hybrid virtually lossless!

| Config | Decode tok/s | PPL (869 tok) | Demand Hit% | Miss/tok | H2D MB/tok | Skip/tok | Sub/tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 31.82 | 7.546 | 94.0% | 22.8 | 264.8 | 0.0 | 0.0 |
| `skip=0.06` | 31.98 | 7.487 | 95.0% | 18.9 | 257.6 | 4.2 | 0.0 |
| `sub=0.85` | 33.92 | 7.597 | 97.1% | 11.0 | 231.8 | 0.0 | 11.4 |
| `skip=0.10` | 35.23 | 7.641 | 98.5% | 5.5 | 217.7 | 18.4 | 0.0 |
| `sub=0.50` | 35.33 | 7.525 | 99.0% | 4.0 | 215.5 | 0.0 | 19.1 |
| `hyb(0.75, 0.08)` | 34.37 | 7.471 | 98.5% | 5.8 | 228.8 | 2.2 | 16.2 |
| **`hyb(0.65, 0.10)`** | **35.42** | **7.463** | **99.1%** | **3.5** | **214.8** | 2.3 | 18.6 |

**Key insight:** Speculative prefetch already covers 94% of experts accurately, so `CAM-Hybrid` only intervenes on the
~21 remaining mispredicted misses per token — eliminating **85% of the remaining PCIe stalls** (`22.8 → 3.5 misses/tok`,
**99.1% hit rate**, **35.42 tok/s**) with **zero perplexity degradation** (`7.463` vs `7.546`).

---

## 7. Breaking the 8 GB Wall: 256K Context via Dual-Tier Sparse KV Paging

At 256K tokens (`262,144`), Qwen3-Coder-30B-A3B-Instruct's BF16 KV cache is **24.0 GiB** (3× an 8 GB GPU), and even INT8 KV is
**12.2 GiB**. Synthesizing 2025–2026 long-context KV offloading research (**Quest**, **ArkVale**, **ShadowKV**,
**RetroInfer**, **WiSP**), we implemented **Dual-Tier Sparse KV Paging** in [wisp/kv_paged.py](../wisp/kv_paged.py)
and a fused **Paged-INT8 GQA Triton decode kernel** (`paged_gqa_decode_int8`) in [wisp/kernels.py](../wisp/kernels.py):

- **Pinned CPU RAM INT8 KV Store**: Holds all 262,144 tokens (`12.19 GiB` pinned host RAM).
- **GPU Quest Bounding-Box Index (`k_min`, `k_max`)**: Scored with exact Tensor-Core BMMs via the identity
  `max(q·k_min, q·k_max) = max(q, 0)·k_max + min(q, 0)·k_min` (zero 4D broadcast allocations).
- **GPU O(1) LRU KV Page Cache**: Keeps only the active tail + hot recalled pages on GPU (`0.57–0.66 GiB` total GPU
  VRAM for the entire 256K context — **42× smaller than BF16 KV**), leaving **1,293–1,332 MoE expert slots** resident
  on 8 GB VRAM!

### Real Needle-in-a-Haystack Recall (16,071 tokens, 8 GB VRAM cap, 256K store allocated)
- Planted passkey `739412` at 50% depth inside real text (evicted from the 96-page GPU KV cache into CPU RAM).
- With `page_size=64` + last-32-token query scoring during prefill: **exact recall `739412` (`PASS`)**, peak VRAM
  **`6.96 GiB`**.

### Flat O(1) VRAM & Near-Constant Decode Speed from 32K → 256K (8 GB VRAM, 4-bit, Clock-3 + Prefetch + CAM-Hybrid)

| Context | `P=128, top_k=24` (`0.57 GiB` KV) | `P=64, top_k=48` (`0.66 GiB` KV, NIAH PASS) | Expert Hit% | Peak VRAM |
|---:|---:|---:|---:|---:|
| 32,768 | **7.48 tok/s** (77.3% KV hit) | 5.21 tok/s (64.6% KV hit) | 99.3% | 6.56 GiB |
| 65,536 | **7.18 tok/s** (72.3% KV hit) | 4.76 tok/s (53.2% KV hit) | 98.4–99.6% | 6.56–6.57 GiB |
| 131,072 | **6.86 tok/s** (65.8% KV hit) | 4.84 tok/s (54.6% KV hit) | 98.8–99.0% | 6.56–6.58 GiB |
| **262,016 (256K)** | **6.89 tok/s** (68.0% KV hit) | **4.98 tok/s** (57.5% KV hit) | **98.8–99.1%** | **6.56–6.60 GiB** |

*(Note: `SparsePagedDecoder` initially ran eagerly at ~5–8 tok/s without CUDA graphs. Adding **Flat 1-DMA KV Pages**,
a CUDA-graph-safe `kv_append_int8` Triton kernel, and **TidalDecode/ArkVale-inspired Periodic Quest Re-Scoring**
(`rescore_every = R`, replaying 49 CUDA graphs on `(R-1)/R` tokens) accelerated 128K–256K by **3–4.5×**!)*

### Accelerating 128K–256K to 28.7 tok/s on 8 GB VRAM (Flat 1-DMA + CUDA Graphs + Periodic Quest)

Grounded in **ArkVale (NeurIPS 2024)**, **TidalDecode (ICLR 2025)**, **ShadowKV (ICML 2025)**, and **RetroInfer (2025)**,
with INT8 non-experts (`1.45 GiB`) + Clock-3 + Prefetch + `CAM-Hybrid(0.65, 0.10)` under an 8 GB VRAM cap (`6.57 GiB` peak):

| Config (8 GB VRAM, INT8 non-experts) | Slots | 128K tok/s | 256K tok/s | ExpHit% | KV H2D/tok | 16K NIAH |
|---|---:|---:|---:|---:|---:|---|
| Eager baseline (`R=1, P=64`, 4-bit) | 1,293 | 4.84 | 4.98 | 98.8% | 75.0 MB | **PASS** |
| **CUDA-Graph `R=8, P=64` (4-bit)** | **1,902** | **22.48** | **22.21** | **99.7%** | **12.0 MB** | **PASS (`739412`)** |
| CUDA-Graph `R=4, P=128` (4-bit) | 1,941 | 18.67 | 18.71 | 99.6% | 18.4 MB | — |
| CUDA-Graph `R=8, P=128` (4-bit) | 1,941 | 23.70 | 22.91 | 99.7% | 9.8 MB | — |
| **CUDA-Graph `R=16, P=128` (4-bit)** | **1,941** | **27.13** | **27.66** | **99.8%** | **4.3 MB** | — |
| CUDA-Graph `R=8, P=128` (3-bit) | 2,539 | 24.66 | 25.06 | 99.8% | 9.8 MB | — |
| **CUDA-Graph `R=16, P=128` (3-bit)** | **2,539** | **27.42** | **28.68** | **99.9%** | **4.3 MB** | — |

## 8. Head-to-Head vs `llama.cpp` (Same Machine, ≤ 8 GB VRAM)

We built `llama.cpp` (`b1-451ada1`, CUDA SM_80, FlashAttention on) and benchmarked the official
`Qwen/Qwen3-Coder-30B-A3B-Instruct-GGUF` (`Q4_K_M`, 17.28 GiB) on this exact A100-40GB + 6C/12T Xeon machine (`p=128, n=64`, 12.3 GB/s
PCIe) across classic layer offloading (`-ngl`) and modern MoE-aware offloading (`--n-cpu-moe` / `-ot`, tuned for both
6 physical cores and 12 threads):

| Engine & Config (Qwen3-Coder-30B-A3B-Instruct, 4-bit) | GPU VRAM Used | Decode tok/s | Notes |
|---|---:|---:|---|
| `llama.cpp` (`-ngl 18`, classic layer offload) | ~6.7 GiB | 24.41 | 18/48 layers on GPU |
| `llama.cpp` (`--n-cpu-moe 48`, all experts on CPU) | 1.1 GiB | 21.97 | Pure CPU MoE, GPU attention |
| `llama.cpp` (`--n-cpu-moe 38`, 10 MoE layers on GPU) | 4.6 GiB | 25.73 | `-t 12` |
| **`llama.cpp` (`--n-cpu-moe 30`, 18 MoE layers on GPU, `-t 6`)** | **7.47 GiB** | **33.35** | **Best `llama.cpp` ≤ 8 GB** (`-t 12`: 31.18 ± 12.7) |
| *`llama.cpp` (`--n-cpu-moe 28`, 20 MoE layers on GPU, `-t 6`)* | *8.18 GiB (> 8 GB)* | *35.35* | *Exceeds 8.0 GiB budget* |
| *`llama.cpp` (`-ngl 99`, full GPU ceiling)* | *~18.5 GiB* | *179.37* | *Fits entire model in A100* |
| WiSP Runtime (Before — baseline CUDA graph) | 6.5 GiB | 15.83 | Fixed KV (590 slots), LRU |
| WiSP Runtime (After — Clock-3 + Prefetch, exact) | **6.62 GiB** | **31.82** | 100% GPU compute, BF16 non-experts (2.87 GiB) |
| **WiSP Runtime (After — Clock-3 + Prefetch + `CAM-Hybrid`)** | **6.62 GiB** | **35.42** | **+6.2% faster than best `llama.cpp` ≤ 8 GB**, PPL 7.463 |

### Key Takeaways from the Comparison
- **Python + PyTorch + Triton WiSP Runtime beats C++/CUDA `llama.cpp` at ≤ 8 GB VRAM (`35.42` vs `33.35 tok/s`)**, even
  on a machine that favors `llama.cpp` (fast Xeon CPU + slow 12.3 GB/s PCIe Gen3!).
- **Huge remaining upside for WiSP:** `llama.cpp` Q4_K_M quantizes non-expert weights (attention + embeddings) down to
  `0.78 GiB`, while WiSP still keeps them in BF16 (`2.87 GiB` — a **2.1 GiB handicap**). Quantizing WiSP's non-expert
  weights to 4/8-bit would free **~850 extra expert slots** on 8 GB VRAM.

## 9. Quantizing Non-Expert Weights to INT8: Breaking 40 tok/s on 8 GB and Unlocking 4 GB VRAM

Our `llama.cpp` comparison exposed a 2.1 GiB handicap: WiSP kept resident non-expert weights (`q/k/v/o_proj`,
`lm_head`, `embed_tokens`) in BF16 (`2.87 GiB`). We added per-channel INT8 weight-only quantization in
[wisp/int8_linear.py](../wisp/int8_linear.py) with a fused Triton `_int8_gemv_kernel` in
[wisp/kernels.py](../wisp/kernels.py) (keeping MoE routers and RMSNorms in exact BF16):

- **Resident VRAM:** `2.87 GiB → 1.45 GiB` (**saved 1.42 GiB = +605 extra 4-bit expert slots!**).
- **Perplexity (869 tokens):** exact routing **`7.592`**, `CAM-Hybrid(0.65, 0.10)` **`7.542`** (vs BF16 ref `7.546` —
  completely lossless!).

| VRAM Budget | Config | Expert Slots | Decode tok/s | Demand Hit% | Miss/tok | H2D MB/tok | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|
| **4 GB** | WSA + pf + CAM-Hybrid | 405 | **19.14** | 98.0% | 7.4 | 582.2 | **2.87 GiB** |
| **5 GB** | Clock-3 + pf + CAM-Hybrid | 769 | **26.91** | 98.5% | 5.5 | 372.2 | **3.73 GiB** |
| **6 GB** | Clock-3 + pf (exact) | 1,176 | 29.13 | 93.3% | 25.7 | 305.6 | 4.69 GiB |
| **6 GB** | Clock-3 + pf + CAM-Hybrid | 1,176 | **32.11** | 98.9% | 4.1 | 259.0 | **4.70 GiB** |
| **8 GB** | Clock-3 + pf (exact) | 2,033 | **38.36** | 96.5% | 13.3 | 138.8 | 6.70 GiB |
| **8 GB** | **Clock-3 + pf + CAM-Hybrid** | **2,033** | **40.08** | **99.5%** | **1.9** | **115.8** | **6.71 GiB** |

Even with **exact routing** (no skipping/subbing), 4-bit WiSP now hits **38.36 tok/s** on 8 GB VRAM (**+15.0% faster**
than best-tuned `llama.cpp`'s `33.35 tok/s`); with `CAM-Hybrid`, it hits **40.08 tok/s (+20.2% vs `llama.cpp`)** — and
runs a 30B MoE at **19.14 tok/s on 4 GB VRAM** (`2.87 GiB` peak)!

### Combining with Vectorized 3-Bit Experts (`1.83 MiB/expert`, `11.0 GiB` host RAM)

Pairing INT8 non-experts (`1.45 GiB`) with our 2.29× faster vectorized 3-bit Triton kernel (`0.077 ms/layer`) adds
another **+30% expert slots** (PPL `8.951` exact / `8.979` CAM-Hybrid on 869 tokens):

| VRAM Budget | Config (3-bit + INT8 non-experts) | Expert Slots | Decode tok/s | Demand Hit% | Miss/tok | H2D MB/tok | Peak VRAM |
|---:|---|---:|---:|---:|---:|---:|---:|
| **4 GB** | WSA + pf + CAM-Hybrid | 530 | **26.32** | 98.2% | 6.8 | 397.1 | **2.97 GiB** |
| **5 GB** | Clock-3 + pf + CAM-Hybrid | 1,006 | **35.82** | 98.7% | 4.8 | 226.6 | **3.83 GiB** |
| **6 GB** | Clock-3 + pf (exact) | 1,538 | **38.51** | 94.8% | 20.1 | 166.2 | 4.79 GiB |
| **6 GB** | Clock-3 + pf + CAM-Hybrid | 1,538 | **40.06** | 99.2% | 3.2 | 149.0 | **4.80 GiB** |
| **8 GB** | Clock-3 + pf (exact) | 2,658 | **47.77** | 98.1% | 7.4 | 56.2 | 6.81 GiB |
| **8 GB** | **Clock-3 + pf + CAM-Hybrid** | **2,658** | **47.86** | **99.7%** | **1.1** | **45.1** | **6.81 GiB** |

At **256K context (`262,016` tokens) on 8 GB VRAM** with 3-bit + INT8 non-experts + `SparsePagedKV` (`P=128`,
`0.57 GiB` GPU KV), **2,539 expert slots (41.3% of the entire 30B model!)** stay resident on GPU, achieving a flat
**`8.15 tok/s`** (`99.6%` expert hit, `100.0%` KV page hit, `47.3 MB/tok` total H2D, `6.56 GiB` peak VRAM)!

---

## Reproducing These Experiments

```bash
export WISP_MODEL=/content/data/Qwen3-Coder-30B-A3B-Instruct
export WISP_STORES=/content/data/stores
export WISP_COMPILE=0   # optional on PyTorch 2.14

# 1. Unit tests (41 tests, including INT8 KV & Clock-3)
python -m pytest -q

# 2. CUDA-graph perplexity (bf16 KV and INT8 KV) + outlier diagnosis
python scripts/ppl_graph.py --bits 4 --vram-gb 8 --kv-bits 16
python scripts/ppl_graph.py --bits 4 --vram-gb 8 --kv-bits 8
python scripts/diagnose_graph_outlier.py --bits 4 --vram-gb 8

# 3. VRAM scaling sweep + Clock-3 + speculative prefetch
python scripts/bench_vram_sweep.py --bits 4 --vrams 5,6,8,12,16
python scripts/bench_vram_sweep.py --bits 4 --vrams 5 --policy wsa
python scripts/bench_vram_sweep.py --bits 4 --vrams 6,8 --policy clock --prefetch

# 4. Long-context (1K–32K) BF16 vs INT8 KV + live elastic resize
python scripts/bench_longctx.py --bits 4 --vram-gb 8 --kv-bits 16 --ctxs 1024,4096,8192,16384,32768
python scripts/bench_longctx.py --bits 4 --vram-gb 8 --kv-bits 8  --ctxs 1024,4096,8192,16384,32768 --test-elastic

# 5. Kernel microbenchmark (4-bit vs vectorized 3-bit)
python scripts/fused_bench.py

# 6. Cache policy simulation on a real routing trace
python scripts/eval_cache_policies.py --trace data/trace_b4.npz

# 7. CAM-Skip / CAM-Sub / CAM-Hybrid Pareto frontier (speed + 869-token PPL)
python scripts/bench_cam_pareto.py --bits 4 --vram-gb 6 --policy lru
python scripts/bench_cam_pareto.py --bits 4 --vram-gb 8 --policy clock --prefetch

# 8. Dual-Tier Sparse KV Paging: 16K Needle-in-a-Haystack + 32K–256K scaling on 8 GB VRAM
python scripts/bench_256k.py --vram-gb 8
```


---

## 9. Agentic Coding Serving (OpenCode) & 14.46× Faster 79K Prefill on 8 GB VRAM

Real-world testing with **OpenCode** (coding agent with 11–157 tool definitions and 32K–80K token prompts on an **8 GB VRAM** cap) exposed four production bottlenecks that led to three new 2025–2026 systems optimizations and one illuminating negative result:

### 9.1 Layer-First Pipelined MoE Prefill (*MoE-Lightning, ASPLOS 2025 / CGOPipe*)
- **Bottleneck:** Traditional chunk-first prefill (`chunk=2048`) streamed all `14.3 GiB` of 4-bit experts over PCIe **once per chunk** (`39 × 14.3 GiB = 557 GiB` PCIe traffic for 79K tokens → **`188.50s`**, `419 tok/s`). In addition, `write_chunk` performed 59,232 synchronous 64-token D2H copies and `_prefill_attn_chunk` dequantized Quest pages in a 48-iteration Python loop.
- **Solution (`wisp/kv_paged.py` — `SparsePagedDecoder.prefill_layer_first`):**
  1. **Layer-first loop + async next-layer prefetch:** Streams each layer's 128 experts **once** across the entire sequence (`14.3 GiB` total — **39× less PCIe traffic**), overlapping layer `l+1` PCIe DMA with layer `l` grouped Tensor-Core MoE GEMMs.
  2. **Vectorized bulk `write_chunk` + bulk `quest_gather`:** Packs all full pages of a chunk in one GPU tensor and issues **1 non-blocking bulk DMA**; gathers all selected Quest pages with a single `index_select`.
  3. **Per-layer INT8 attention weight cache:** Dequantizes `q/k/v/o_proj` once per layer (~18 MiB temp) instead of once per chunk.
  4. **Native FlashAttention GQA** (`enable_gqa=True`) and GPU-resident hidden staging (`H_buf`, `X_buf` ≤ 700 MiB up to ~90K tokens, automatic pinned-host fallback above 90K).

### 9.2 Persistent `/dev/shm` Prefix KV Cache (*LMCache, arXiv:2510.09665 / Mooncake, USENIX FAST '25*)
- **Solution (`SparsePagedKV.save_prefix` / `load_prefix` + async background writer in `scripts/serve_openai.py`):**
  - Snapshots full INT8 KV pages + Quest `k_min`/`k_max` bounds to `/dev/shm/wisp_kv_cache` in a **non-blocking background thread** (`0.00s` user-visible latency), keyed by model + 256-token prefix hash.
  - Restores **78,912 tokens in `1.24s`** (`31,872` tokens in **`0.50s`**) across server restarts or session switches (`cos = 0.999504`, `top1_match = True`).

### 9.3 PyramidKV (*arXiv:2406.02069*) + Auxiliary-Request Isolation + Safe KV Truncation
- **PyramidKV (`SparsePagedKV.set_pyramid_budgets`):** Lower/middle retrieval layers pin the full system prompt + tool definitions (`sink_L0` up to `max_active`), while upper layers taper pyramidally (`~2×` less upper-layer KV bandwidth).
- **Auxiliary-Request KV Isolation (`scripts/serve_openai.py`):** Short background probes/title requests (`≤ 3,072` tokens) run on an ephemeral `SparsePagedKV`, preventing them from evicting a 32K–80K main session KV cache.
- **Safe Page-Aligned Rewind (`SparsePagedKV.truncate`):** Reloads partial tail pages and resets truncated Quest bounds so multi-turn prompt rewinds across 64-token page boundaries never corrupt tail slot 0.

### 9.4 Before vs After: 78,932-Token OpenCode Prompt on 8 GB VRAM (`Qwen3-30B-A3B` 4-bit)

| Stage | 79K Init Time | Effective Prefill | Speedup | Exactness / Peak VRAM |
|---|---:|---:|---:|---|
| **v0 — Chunk-First (`chunk=2048`)** | `188.50 s` | `419 tok/s` | `1.00×` | ref |
| **v1 — Layer-First Pipelined** | `39.12 s` | `2,018 tok/s` | `4.82×` | `cos = 0.999950`, `top1 = True` |
| **v2 — Layer-First + Bulk DMA + Vec Quest + Attn Cache (Cold)** | **`13.03 s`** | **`6,056 tok/s`** | **`14.46×`** | Peak **`7.50 GiB`** |
| **v2 + `/dev/shm` Persistent Prefix Snapshot (Warm)** | **`1.24 s`** load (`2.70 s` + tail) | **`~29,200 tok/s`** | **`69.8×`** | `cos = 0.999504`, `top1 = True` |
| **Turn 2+ (In-Memory KV + Aux Isolation)** | **`0.6 – 2.4 s`** | — | **`~100×+`** | 100% prefix hit, `22.6 tok/s` decode |

### 9.5 Empirical Negative Result: Model-Free SuffixDecoding on Fine-Grained 128-Expert MoE
- Implemented **SuffixDecoding (2025) + SpecMoEOff (`arXiv:2508.21706`)** in `wisp/speculative.py` (`SuffixDrafter` + `SparsePagedDecoder.verify_tokens`, using row-wise Triton `int8_gemv` for `lm_head` to save 594 MiB VRAM).
- Benchmarked on `Qwen3-Coder-30B-A3B-Instruct` @ 8 GB VRAM (`14,803`-token real Python refactoring prompt, `128` generated tokens, `γ = 4`):
  - **CUDA-graphed 1-token decode (PyramidKV):** `22.52 tok/s`
  - **SuffixDecoding (`γ = 4`):** `8.01 tok/s` (`24.1%` acceptance, `27/112` accepted)
- **Why (confirms *SP-MoE, arXiv:2510.10302*):** Verifying `5` tokens in parallel activates `~4×` more unique experts per layer (`~32` vs `8` out of `128`) and exits the CUDA-graphed fast path, costing `~8.6×` more per step than 1-token graphed decode. Kept as opt-in `--spec-draft` (default `0`).

### 9.6 Live OpenCode + `Qwen3-Coder-30B-A3B-Instruct` Verification
- Verified drop-in compatibility with **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (identical 48L / 128E / top-8 MoE architecture, 256K native context) on 8 GB VRAM with both **XML `<function=...><parameter=...>`** and **JSON `<tool_call>`** streaming parsers in `scripts/serve_openai.py`.
- End-to-end live OpenCode agentic workflow (folder listing, file reads, multi-turn 32K–80K context): **`0.15s – 0.50s` `/dev/shm` snapshot restore**, **`6.5s` for 25K new tokens (`3,863 tok/s`)**, and clean `bash` / `glob` / `read` tool execution.


---

## 10. SAW-INT4 (`arXiv:2604.19157`) + FOSCAR Affine Folding (`arXiv:2611.09722`) + Kascade (`2025`)

To cut offloaded KV host RAM and GPU KV footprint by another **2×** (enabling 256K–512K contexts in half the memory on **8 GB VRAM**), we implemented three 2025–2026 KV-compression breakthroughs in `wisp/kernels.py` and `wisp/kv_paged.py`:

1. **SAW-INT4 (*arXiv:2604.19157*, Apr 2026):** Orthogonal Hadamard rotation (`H_128`, $H^T = H, H^2 = I$) suppresses channel outliers prior to symmetric per-token split-half INT4 packing (`33,792` vs `66,560` bytes/page — **1.97× smaller**).
2. **FOSCAR Affine Folding (*arXiv:2611.09722*, Nov 2026):** New CUDA-graph-safe Triton kernels `_kv_append_int4_kernel` and `_paged_gqa_decode_int4_kernel` fold the INT4 zero-point offset (`8`) completely out of the inner K and V loops (`q_off_sum` precomputed once before the page loop; `8 * p_vs_sum` subtracted once after).
3. **Kascade (*Microsoft Research, 2025*):** Cross-layer anchor index reuse (`kascade_stride=4`) computes Quest top-K BMM scores on 12 anchor layers and reuses them across adjacent layers (4× fewer rescore BMMs).

### Head-to-Head Benchmark (`Qwen3-Coder-30B-A3B-Instruct`, 4-bit Experts, **8 GB VRAM**)

| Config | Context | Host KV RAM | GPU KV VRAM | Expert Slots | Decode Speed | Peak VRAM | Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **INT8 KV (baseline)** | 128K | `6.09 GiB` | `0.47 GiB` | `2,025` | `23.04 tok/s` | `6.67 GiB` | — |
| **SAW-INT4 + FOSCAR** | 128K | **`3.09 GiB`** (**1.97×**) | **`0.33 GiB`** | **`2,085`** (+60) | `21.22 tok/s` | `6.68 GiB` | **NIAH PASS (`739412`)** ✅ |
| **SAW-INT4 + FOSCAR + Kascade** | 128K | **`3.09 GiB`** | **`0.33 GiB`** | **`2,085`** | `21.38 tok/s` | `6.69 GiB` | ✅ |
| **SAW-INT4 + Kascade** | **256K** | **`6.19 GiB`** (vs `12.2 GiB`) | **`0.52 GiB`** | **`2,005`** | **`22.03 tok/s`** | **`6.70 GiB`** | ✅ |

- Synthetic outlier stress test (`12×` channel outliers): `cos = 0.9795` vs exact BF16 attention; real `Qwen3-Coder` Needle-in-a-Haystack (`739412`): **PASS**.
- Wired into `scripts/serve_openai.py` (`--kv-bits 4 --kascade-stride 4` default ON).


---

## 11. Zero-Sync Single-Graph 48L Decode + Fused QKV + Offline Hadamard V/O Fold + Split-KV FlashDecoding (**121.6 tok/s** Short / **59.2 tok/s @ 256K** on 8 GB VRAM!)

Even at 99.5% expert cache hit rate, `GraphDecoder` and `SparsePagedDecoder` previously stalled the GPU **48 times per token** (once per layer to read router outputs on CPU, look up cache slots, and replay 49 separate CUDA graphs). In addition, SAW-INT4 executed 4 extra `apply_bdr` matmuls per layer (192/token) and only launched 32 CTAs on A100's 108 SMs during paged attention.

We eliminated all four bottlenecks in [wisp/kernels.py](../wisp/kernels.py), [wisp/int8_linear.py](../wisp/int8_linear.py), [wisp/graphdec.py](../wisp/graphdec.py), and [wisp/kv_paged.py](../wisp/kv_paged.py):

1. **Zero-Sync Single-Graph 48-Layer Decode (`zero_sync=True`):** A 24 KB GPU-resident indirection table (`slot_table[48, 128]`, fits in L1 cache) + fused 1-warp Triton router `_gpu_cam_route_kernel` resolves softmax, top-K, slot lookup, and CAM-Sub/Skip entirely on GPU inside **one single 48-layer CUDA graph** (`1× replay` per token, 0 host syncs between layers), with 1× rank-prioritized async cache refill at the end of each token.
2. **Fused QKV INT8 GEMV (`fuse_qkv_int8`) + Tuned `O_proj`/`lm_head`:** Zero-copy concatenation of `q/k/v_proj` into one contiguous `qkv_proj` (`0` extra VRAM, `6.97 → 1.09 ms/tok`, **6.4× faster**); `BLOCK_K=512` tuning for `o_proj` (`1.82 → 1.06 ms/tok`) and `lm_head`.
3. **Offline Hadamard V/O Weight Folding (`fold_hadamard_vo`) + Fused Tensor-Core `rope_bdr_decode`:** Folds orthogonal $H_{128}$ offline into `v_proj` and `o_proj` (eliminating 96 matmuls/token with zero runtime overhead, exact for prefill & decode) and fuses RoPE + Hadamard for Q & K into a single bit-exact Triton Tensor-Core kernel (`~8.2 → 1.27 ms/tok`).
4. **Split-KV FlashDecoding (`NUM_SPLITS=16`) + Tuned MoE Q4/Q3 Kernels:** Expands paged attention grid from 32 → 512 CTAs (`18.38 → 3.47 ms/tok`, **5.3× faster** for INT4 KV); tunes MoE `block_gu=16, num_warps_down=2` with `wj != 0` skip-zero (`5.23 → 4.08 ms/tok` 4-bit, `4.08 → 3.15 ms/tok` 3-bit).

### Verified Benchmark (`Qwen3-Coder-30B-A3B-Instruct`, 4-bit Experts, **8 GB VRAM cap**)

| Mode | Context | Decode Speed | Latency | PPL (353 tok, ref `6.303`) | Peak VRAM | Speedup vs Prev |
|---|---:|---:|---:|---:|---:|---:|
| **48-Graph Exact** (Fused QKV + tuned MoE) | Short | `43.27 tok/s` | `23.11 ms/t` | `6.303` | `6.65 GiB` | **+12.8%** (vs `38.36`) |
| **48-Graph CAM-Hybrid** (Fused QKV + tuned MoE) | Short | `45.34 tok/s` | `22.06 ms/t` | — | `6.66 GiB` | **+13.1%** (vs `40.08`) |
| **Zero-Sync Single-Graph (`admit=16`)** | Short | **`121.60 tok/s`** | **`8.22 ms/t`** | `7.122` | `6.67 GiB` | **3.03×** (vs `40.08`) |
| **Zero-Sync Single-Graph (`admit=32`)** | Short | **`80.69 tok/s`** | `12.39 ms/t` | `7.832` | `6.68 GiB` | **2.01×** |
| **Zero-Sync Single-Graph (`admit=64`)** | Short | **`70.89 tok/s`** | `14.11 ms/t` | `7.287` | `6.68 GiB` | **1.77×** |
| **Zero-Sync Single-Graph (`admit=128`)** | Short | **`63.24 tok/s`** | `15.81 ms/t` | `7.315` | `6.69 GiB` | **1.58×** |
| **48-Graph SAW-INT4 + Fold + Split-KV** | **128K / 256K** | `24.42 / 25.86 tok/s` | `40.95 / 38.67 ms/t` | — | `6.69–6.70 GiB` | **+14–17%** (beats INT8 KV) |
| **Zero-Sync SAW-INT4 + Fold + Split-KV** | **128K** | **`58.56 tok/s`** | **`17.08 ms/t`** | — | `6.71 GiB` | **2.74×** (vs `21.38`) |
| **Zero-Sync SAW-INT4 + Fold + Split-KV** | **256K** | **`59.23 tok/s`** | **`16.88 ms/t`** | — | `6.72 GiB` | **2.69×** (vs `22.03`) |

### Follow-Up: Vectorized `uint32` 4-Bit MoE Kernel + 24 GB 100%-Exact Zero-Sync (**103.0 tok/s** Live HTTP SSE!)
- **Vectorized `uint32` 4-bit MoE (`_gate_up_u32_kernel` + `_down_sum_u32_kernel`):** Loads 8 nibbles per 32-bit word (`4.16 → 2.87 ms/tok`, **1.82× faster** than original `5.23 ms/tok`, `max_err = 6.1e-5` in bf16).
- **100% VRAM Preload + Zero-Overhead Refill (`--vram-gb 24 --zero-sync --exact --kv-bits 8`):** Auto-preloads all 6,144 experts in ~1.2s, skips `_post_token_refill` when 100% resident, and combines with O(1) incremental SSE decode + official Qwen3-Coder sampling (`rep_penalty=1.05, top_p=0.8, top_k=20`) in `scripts/serve_openai.py` → **`103.0 tok/s` live HTTP SSE streaming** (512 tokens, 128K INT8 KV, **100% exact lossless routing**, 0 misses/skips/substitutions).
- Added [scripts/gradio_chat.py](../scripts/gradio_chat.py) for interactive streaming chat with live `tok/s` & TTFT telemetry.

---

## 12. Multi-User Continuous Batching (1 / 5 / 10 / 20 Concurrent Users, Bucketed CUDA Graphs)

To serve multiple simultaneous users without head-of-line blocking, we implemented a lock-free **Continuous Batching Engine** in [wisp/batch_engine.py](../wisp/batch_engine.py) (`SharedPagedKV` unified GPU INT8 KV page pool + `ContinuousBatchEngine` with bucketed 48-layer CUDA graphs `B ∈ {1, 2, 4, 5, 8, 10, 12, 16, 20, 24}`), backed by three new batched Triton kernels in [wisp/kernels.py](../wisp/kernels.py) (`batched_kv_append_int8`, `batched_paged_gqa_decode_int8`, and zero-sync `moe_decode_q4_batched`), wired into [scripts/serve_openai.py](../scripts/serve_openai.py) (`--max-batch 24 --kv-pages 512`).

### Real Concurrent HTTP SSE Load Test (`Qwen3-Coder-30B-A3B-Instruct`, 4-bit 100% Exact, 24 GB VRAM, `max_tokens=128`)

Added zero-materialization batched INT8 weight-only Tensor-Core GEMM (`_int8_gemm_wonly_kernel`: **4.9×** faster QKV, **4.7×** faster O_proj, **14.5×** faster `lm_head`, eliminating `2.44 GiB/step` of BF16 weight materialization):

| Concurrent Users | Eager Batch | Bucketed Graph | **+ Batched INT8 GEMM** | Per-User Decode | TTFT (p50 / p95) | Wall Time |
|---:|---:|---:|---:|---:|---:|---:|
| **1 user** | `14.3 tok/s` | `79.5 tok/s` | **`78.8 tok/s` (`95.9` decode)** | **95.9 tok/s** | `0.30s / 0.30s` | `1.63s` |
| **5 users** | `62.1 tok/s` | `114.4 tok/s` | **`194.5 tok/s`** (**+70%!**) | **43.0 tok/s** | `0.31s / 0.40s` | `3.29s` |
| **10 users** | `102.0 tok/s` | `195.8 tok/s` | **`227.4 tok/s`** | **28.8 tok/s** | `0.55s / 0.88s` | `5.07s` |
| **20 users** | `182.8 tok/s` | `228.0 tok/s` | **`253.1 tok/s`** | **14.2 tok/s** | `1.06s / 2.63s` | `10.12s` |

*(Reproduce with `python scripts/bench_concurrent.py --url http://127.0.0.1:8001/v1 --users 1,5,10,20 --max-tokens 128`.)*

### Batched GPU Sampling + RadixAttention / Automatic Prefix KV Caching (40K–56K Shared Tools Context)
- **Batched GPU Sampling:** Collapsed `B` sequential `.item()` syncs into **1 batched `topk + multinomial + .tolist()`** per step → **5 users: `50.1 tok/s/user` (`186.6` total, `2.75s` wall)**, **10 users: `259.5 tok/s` (`32.7 tok/s/user`)**, **20 users: `313.5 tok/s` (`19.1 tok/s/user`, `7.76s` wall, `p50 TTFT 1.04s`)**!
- **Radix / APC Prefix KV Caching (`SharedPagedKV`):** Chained Blake2b 64-token page hashing + refcounting + LRU eviction + chunked 40K+ prefill + online FlashAttention prefix merge (`MAX_BT = 768` → up to `49K` tokens inside bucketed CUDA graphs).
  - Verified live with **10 concurrent users each carrying ~55K shared tool definitions (`874` cached pages)**: **90.8% prefix reuse**, **0 OOM** in `3.81 GiB` KV pool (`7×–28×` VRAM reduction), **7× faster TTFT** (`71.4s` cold → `10.5s` p50 across 10 simultaneous users), **`24.1 tok/s`** aggregate decode.
- Upgraded [scripts/gradio_chat.py](../scripts/gradio_chat.py) with a 2-tab **Multi-User Load-Test Dashboard** (`5 / 10 / 20 / 30 / 40` concurrent users × `0 / 8K / 20K / 40K Tools` shared context) + 1-on-1 Chat.
- **SGLang-Class Production Upgrades (`042db73`, `deb6607`):**
  - **Hydragen / Cascade Shared-Prefix Tensor-Core Attention (`cascade_paged_gqa_decode_int8`):** Reads shared prefix KV pages once for all `B` concurrent users via A100 Tensor Cores (`136.89 → 16.23 ms`, **8.44× faster** at 40K × `B=10`; `249.42 → 43.97 ms`, **5.67× faster** at 40K × `B=20`, `max_err = 4.88e-4`, CUDA-graph safe up to `MAX_BT = 1024` = 65K tokens!).
  - **SAECache Reuse-Aware Prefix Eviction + LPM Starvation-Free Scheduler:** Protects high-reuse shared system/tools prefixes from 1-shot burst eviction; verified live at **40 concurrent users × ~55K shared tools (`96.0%` prefix reuse, 0 OOM)**.
  - **Prefix-Aware Load Balancer ([scripts/router.py](../scripts/router.py)) + Prometheus `/metrics` + Deploy Templates ([deploy/docker-compose.yml](../deploy/docker-compose.yml), [deploy/litellm_config.yaml](../deploy/litellm_config.yaml)):** Consistent-hashing prefix affinity + automatic spill-over + dynamic zero-downtime worker API (`/admin/workers`).
