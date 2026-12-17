"""OpenAI-compatible Continuous-Batching streaming SSE server for Qwen4-35B-A3B on WiSP Runtime.

Supports 1..40+ concurrent users via bucketed Single-Graph 40-Layer CUDA Graphs, GPU slot-pooled
Gated DeltaNet conv/recurrent states, and SharedPagedKV INT8 paged attention for QSA layers.

Usage:
  python3 scripts/serve_qwen4.py --model /content/data/Qwen4-35B-A3B-FP8 --stores /content/data/stores --max-batch 40 --kv-pages 1280 --port 8001
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from wisp.qwen4 import load_qwen4_wisp
from wisp.qwen4_batch import Qwen4ContinuousBatchEngine

app = FastAPI(title="WiSP Runtime — Qwen4-35B-A3B Continuous Batching")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE: dict = {
    "engine": None,
    "tok": None,
    "gpu_pool": None,
    "model_id": "wisp-qwen4-35b-a3b",
    "max_seq": 32768,
}

_PREFIX_TOK_LOCK = threading.Lock()
_PREFIX_TOK_CACHE: OrderedDict[str, list[int]] = OrderedDict()
_PREFIX_TOK_MAX = 64


def _tokenize_with_prefix_cache(tok, prompt_text: str) -> list[int]:
    """Single-flight LRU Prefix Tokenizer Cache: 40 concurrent users sharing a 20K–40K system+tools
    prompt tokenize the prefix ONCE and the other 39 reuse it in <0.1 ms!
    """
    e = prompt_text.find("<|im_end|>")
    if e == -1 or e < 512:
        return tok.encode(prompt_text, add_special_tokens=False)
    sys_end = e + len("<|im_end|>")
    sys_text = prompt_text[:sys_end]
    key = hashlib.blake2b(sys_text.encode("utf-8"), digest_size=16).hexdigest()
    with _PREFIX_TOK_LOCK:
        sys_ids = _PREFIX_TOK_CACHE.get(key)
        if sys_ids is not None:
            _PREFIX_TOK_CACHE.move_to_end(key)
        else:
            sys_ids = tok.encode(sys_text, add_special_tokens=False)
            _PREFIX_TOK_CACHE[key] = sys_ids
            if len(_PREFIX_TOK_CACHE) > _PREFIX_TOK_MAX:
                _PREFIX_TOK_CACHE.popitem(last=False)
    suf_ids = tok.encode(prompt_text[sys_end:], add_special_tokens=False)
    return sys_ids + suf_ids


@app.get("/health")
def health():
    eng: Qwen4ContinuousBatchEngine = STATE["engine"]
    st = eng.stats if eng else {}
    tot_p = st.get("prefix_total_prompt_tokens", 0)
    reused_p = st.get("prefix_reused_tokens", 0)
    reuse_pct = round(100.0 * reused_p / tot_p, 1) if tot_p > 0 else 0.0
    return {
        "status": "ok",
        "mode": "qwen4_continuous_batch",
        "model": STATE["model_id"],
        "max_batch": eng.max_batch if eng else 0,
        "active_users": st.get("active", 0),
        "free_kv_pages": st.get("kv_pages_free", 0),
        "total_tokens": st.get("tokens", 0),
        "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "prefix_cached_pages": eng.kv.num_cached_pages() if eng else 0,
        "prefix_reuse_pct": reuse_pct,
        "hybrid_prefix_snaps": len(eng.hybrid_snaps) if eng else 0,
        **st,
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{"id": STATE["model_id"], "object": "model", "owned_by": "wisp-runtime"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages") or []
    max_tokens = int(body.get("max_tokens") or 1024)
    temp = float(body.get("temperature", 0.6))
    top_p = float(body.get("top_p", 0.9))
    top_k = int(body.get("top_k", 20))
    rep_penalty = float(body.get("repetition_penalty", 1.05))
    stream = bool(body.get("stream", False))
    enable_thinking = bool(body.get("enable_thinking", False))

    tok = STATE["tok"]
    eng: Qwen4ContinuousBatchEngine = STATE["engine"]
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    try:
        prompt_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    ids = _tokenize_with_prefix_cache(tok, prompt_text)
    max_prompt = max(128, STATE["max_seq"] - max_tokens - 16)
    if len(ids) > max_prompt:
        ids = ids[-max_prompt:]

    out_q = eng.submit(
        prompt_ids=ids,
        max_new=max_tokens,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        rep_penalty=rep_penalty,
    )

    if stream:

        async def gen_sse():
            seen: list[int] = []
            prev_text = ""
            while True:
                tid = await asyncio.to_thread(out_q.get)
                if tid is None:
                    break
                seen.append(tid)
                cur_text = tok.decode(seen, skip_special_tokens=True)
                delta = cur_text[len(prev_text) :]
                prev_text = cur_text
                if delta:
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": STATE["model_id"],
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            done_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": STATE["model_id"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n"

        return StreamingResponse(gen_sse(), media_type="text/event-stream")

    seen: list[int] = []
    while True:
        tid = await asyncio.to_thread(out_q.get)
        if tid is None:
            break
        seen.append(tid)
    text = tok.decode(seen, skip_special_tokens=True)

    return JSONResponse(
        {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": STATE["model_id"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": len(seen),
                "total_tokens": len(ids) + len(seen),
            },
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("WISP_MODEL", "/content/data/Qwen4-35B-A3B-FP8"))
    ap.add_argument("--stores", default=os.environ.get("WISP_STORES", "/content/data/stores"))
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--max-batch", type=int, default=40)
    ap.add_argument("--kv-pages", type=int, default=1280)
    ap.add_argument("--max-seq", type=int, default=32768)
    ap.add_argument("--warmup", default="1,5,10,20,40", help="Comma-separated CUDA graph buckets to pre-capture")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()

    model, tok, gpu_pool = load_qwen4_wisp(a.model, a.stores, bits=a.bits)
    stop_ids = set()
    eos = model.config.eos_token_id
    if isinstance(eos, list):
        stop_ids.update(int(x) for x in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    engine = Qwen4ContinuousBatchEngine(
        model, tok, stop_ids=stop_ids, max_batch=a.max_batch, kv_pages=a.kv_pages
    )
    if a.warmup.strip():
        sizes = tuple(int(x) for x in a.warmup.split(",") if x.strip())
        engine.warmup_graphs(sizes=sizes)
    engine.start()

    STATE.update({"engine": engine, "tok": tok, "gpu_pool": gpu_pool, "max_seq": a.max_seq})
    print(
        f"[qwen4-api] Continuous Batching Ready on http://{a.host}:{a.port}/v1 "
        f"(max_batch={a.max_batch}, kv_pages={a.kv_pages})",
        flush=True,
    )
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
