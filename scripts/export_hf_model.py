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

## Measured Throughput (NVIDIA A100, Live OpenAI SSE)

| Concurrent Users | Aggregate Throughput | p50 TTFT | VRAM | Errors |
|---:|---:|---:|---:|---:|
| 1 user | 46.3 tok/s decode (56.8 tok/s single-graph) | 0.50–1.27s | 22.7 GiB | 0 |
| 5 users | **88.0 tok/s** | 0.79s | 22.7 GiB | 0 |
| 10 users | **125.6 tok/s** | 1.56s | 22.7 GiB | 0 |
| 20 users | **138.2 tok/s** | 2.84s | 22.8 GiB | 0 |
| 40 users | **129.7 tok/s** | 5.42s | 22.8 GiB | 0 |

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
