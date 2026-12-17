FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    WISP_MODEL=/data/Qwen4-35B-A3B-FP8 \
    WISP_STORES=/data/stores \
    WISP_PORT=8001 \
    WISP_MAX_BATCH=40 \
    WISP_KV_PAGES=1280

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY wisp ./wisp
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir "transformers>=5.27.1" "huggingface_hub>=0.27" hf_transfer \
       safetensors fastapi uvicorn xgrammar gradio \
    && pip install --no-cache-dir --no-deps fla-core \
    && pip install --no-cache-dir --no-deps -e .

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${WISP_PORT}/health || exit 1

CMD ["sh", "-c", "python3 scripts/serve_qwen4.py --model ${WISP_MODEL} --stores ${WISP_STORES} --max-batch ${WISP_MAX_BATCH} --kv-pages ${WISP_KV_PAGES} --host 0.0.0.0 --port ${WISP_PORT}"]
