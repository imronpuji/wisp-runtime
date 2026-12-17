"""Package and upload pre-quantized WiSP 4-bit Qwen4-35B-A3B ExpertStore + Model Card to Hugging Face Hub.

Allows any production server to pull the pre-built 15.9 GiB 4-bit ExpertStore directly from Hugging Face
without re-quantizing all 10,240 experts from FP8/BF16 at startup.

Usage:
  export HF_TOKEN=hf_...
  python3 scripts/export_hf_model.py \
      --repo-id imronpuji/Qwen4-35B-A3B-WiSP-4bit \
      --store-file /content/data/stores/qwen4_store_b4_g128_40x256x1048576.u8 \
      --model-dir /content/data/Qwen4-35B-A3B-FP8
"""

from __future__ import annotations

import argparse
import os
import tempfile

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B-FP8
tags:
  - wisp-runtime
  - moe
  - qwen4
  - 4-bit
  - continuous-batching
  - triton
library_name: wisp-runtime
---

# Qwen4-35B-A3B (WiSP 4-bit Pre-Quantized ExpertStore)

Pre-quantized **4-bit (group=128) WiSP ExpertStore** for `Qwen/Qwen4-35B-A3B-FP8` (57B total parameters: 32B MoE experts + 20B PLE N-gram embeddings + 5B hybrid attention).

## Highlights

- **Single 24 GB GPU ready**: Full 40-user continuous batching in **22.79 GiB VRAM**!
  - All 10,240 MoE experts packed in 4-bit GPU pool (`15.9 GiB`)
  - Per-Layer N-gram Embeddings (PLE, ~20B params) stay in CPU RAM (`0 GiB VRAM`, `<0.1 ms` lookup)
  - 30 Gated DeltaNet layers use slot-pooled conv1d/recurrent states + fused Triton `conv1d_silu_update4_batched`
  - 10 Full Attention (QSA) layers use INT8 `SharedPagedKV` (`1280 pages = 81,920 tokens`)
  - Bucketed Single-Graph 40-Layer CUDA Graphs (`B ∈ {1, 5, 10, 20, 40}`)

## Measured Throughput (NVIDIA A100, Live OpenAI SSE via WiSP Prefix-Aware Router, 22.8 GiB VRAM)

| Scenario | Aggregate Throughput | p50 TTFT | max TTFT | Radix Prefix Reuse | Errors |
|---|---:|---:|---:|---:|---:|
| 1 user @ 18K coding (Native 4-bit MTP + Suffix + `K=4` Graph) | **80.5–105.1 tok/s** | 0.50s | 0.56s | 99%+ | 0 |
| 10 users × 20K Shared Tools (Warm) | **147.9 tok/s** | 1.92s | 1.93s | 97.2% (320 pages) | 0 |
| 20 users × 20K Shared Tools (Warm) | **202.5 tok/s** | 2.71s | 2.72s | 97.2% (320 pages) | 0 |
| 40 users × 20K Shared Tools (Warm) | **250.9 tok/s** | 4.14s | 4.48s | 97.2% (320 pages) | 0 |

### Key Techniques & Papers
- **Native 4-bit MTP + SuffixDecoding Speculative Decoding**: loads `mtp.layers.0.*` (`+0.40 GiB` VRAM) into a 1-layer CUDA Graph + CUDA-graphed `K=4` lossless verifier with bit-exact DeltaNet/PLE rollback (**65.5%** 3-step acceptance, **80.5–105.1 tok/s @ 18K**).
- **Sparse Hybrid Prefix Caching** (`arXiv:2605.05219`): snapshots 30-layer Gated DeltaNet + PLE states (~70 MB CPU RAM, 0 VRAM) alongside `SharedPagedKV` INT8 pages at LCP / `<|im_end|>` boundaries.
- **Hydragen Batched Shared-Prefix Attention** (`arXiv:2402.05099`): `cascade_prefix_attn_int8` + `cascade_paged_gqa_decode_int8` read shared 20K–40K KV pages once for all concurrent users.
- **Zero-Gate Padding Triton Gated DeltaNet** (`fla-core`): exact `g=0, beta=0 -> S_t = S_{t-1}` right-padding enables 1-pass batched variable-length warm suffix prefill (`0.00e+00` output diff) + `0.038 ms/layer` CUDA-graphed decode.
- **Production Ready**: OpenAI Tool Calling (`tools`/`tool_calls`), Bearer API Key auth (`WISP_API_KEY`), Prometheus `/metrics`, Prefix-Aware Router (`scripts/router.py`), and `Dockerfile` + `deploy/docker-compose.qwen4.yml`.

## Quick Start

```bash
git clone https://github.com/imronpuji/wisp-runtime.git && cd wisp-runtime
pip install -e . "transformers>=5.27.1" xgrammar fastapi uvicorn

# Download base config/non-expert weights + pre-quantized 4-bit WiSP ExpertStore
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/Qwen4-35B-A3B-FP8
hf download {repo_id} --local-dir /data/stores

# Serve OpenAI-compatible Continuous Batching API (up to 40 concurrent users)
python3 scripts/serve_qwen4.py \\
  --model /data/Qwen4-35B-A3B-FP8 \\
  --stores /data/stores \\
  --max-batch 40 --kv-pages 1280 --port 8001
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="Target HF repo, e.g. imronpuji/Qwen4-35B-A3B-WiSP-4bit")
    ap.add_argument(
        "--store-file",
        default="/content/data/stores/qwen4_store_b4_g128_40x256x1048576.u8",
        help="Path to the WiSP 4-bit .u8 ExpertStore file",
    )
    ap.add_argument("--model-dir", default="/content/data/Qwen4-35B-A3B-FP8", help="Base model dir (for config/tokenizer)")
    ap.add_argument("--private", action="store_true", help="Create private HF repository")
    ap.add_argument("--dry-run", action="store_true", help="Validate files without uploading")
    a = ap.parse_args()

    if not os.path.exists(a.store_file):
        raise FileNotFoundError(f"Store file not found: {a.store_file}")

    sz_gib = os.path.getsize(a.store_file) / 2**30
    print(f"[hf-export] Store file: {a.store_file} ({sz_gib:.2f} GiB)")
    print(f"[hf-export] Target repo: https://huggingface.co/{a.repo_id} (private={a.private})")

    if a.dry_run:
        print("[hf-export] Dry run complete — ready to upload.")
        return

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=a.repo_id, repo_type="model", private=a.private, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(MODEL_CARD.replace("{repo_id}", a.repo_id))
        readme_path = f.name

    try:
        print("[hf-export] Uploading README.md (Model Card)...", flush=True)
        api.upload_file(path_or_fileobj=readme_path, path_in_repo="README.md", repo_id=a.repo_id, repo_type="model")

        cfg_path = os.path.join(a.model_dir, "config.json")
        if os.path.exists(cfg_path):
            print("[hf-export] Uploading config.json...", flush=True)
            api.upload_file(path_or_fileobj=cfg_path, path_in_repo="config.json", repo_id=a.repo_id, repo_type="model")

        store_name = os.path.basename(a.store_file)
        print(f"[hf-export] Uploading {store_name} ({sz_gib:.2f} GiB)...", flush=True)
        api.upload_file(path_or_fileobj=a.store_file, path_in_repo=store_name, repo_id=a.repo_id, repo_type="model")
        print(f"[hf-export] DONE! https://huggingface.co/{a.repo_id}", flush=True)
    finally:
        os.unlink(readme_path)


if __name__ == "__main__":
    main()
