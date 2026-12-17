"""OpenAI-compatible streaming SSE server for Qwen4-35B-A3B on WiSP Runtime (50+ tok/s Single-Graph CUDA).

Usage:
  python3 scripts/serve_qwen4.py --model /content/data/Qwen4-35B-A3B-FP8 --stores /content/data/stores --port 8001
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from wisp.qwen4 import WispQwen4GraphDecoder, load_qwen4_wisp

app = FastAPI(title="WiSP Runtime — Qwen4-35B-A3B")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE: dict = {
    "dec": None,
    "tok": None,
    "gpu_pool": None,
    "model_id": "wisp-qwen4-35b-a3b",
    "lock": threading.Lock(),
    "stop_ids": set(),
    "total_tokens": 0,
    "requests": 0,
}


def _sample(logits_1d: torch.Tensor, temp: float, top_p: float, top_k: int, rep_penalty: float, seen: list[int]) -> int:
    lf = logits_1d.float().clone()
    if rep_penalty > 1.0 and seen:
        idx = torch.tensor(seen[-128:], dtype=torch.long, device=lf.device)
        sc = lf.index_select(0, idx)
        sc = torch.where(sc > 0, sc / rep_penalty, sc * rep_penalty)
        lf.index_copy_(0, idx, sc)
    if temp <= 0.0:
        return int(lf.argmax(-1).item())
    lf = lf / temp
    k = min(max(1, top_k), lf.shape[-1])
    top_v, top_i = lf.topk(k, dim=-1)
    probs = torch.softmax(top_v, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        probs = probs.masked_fill((cdf - probs) > top_p, 0.0)
        probs = probs / probs.sum().clamp_min(1e-9)
    return int(top_i[torch.multinomial(probs, 1)].item())


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": "qwen4_single_graph",
        "model": STATE["model_id"],
        "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
        "requests": STATE["requests"],
        "total_tokens": STATE["total_tokens"],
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
    dec: WispQwen4GraphDecoder = STATE["dec"]
    stop_ids = STATE["stop_ids"]
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    try:
        prompt_text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok([prompt_text], return_tensors="pt").input_ids.to(dec.dev)
    if ids.shape[1] > dec.max_seq - max_tokens - 16:
        ids = ids[:, -(dec.max_seq - max_tokens - 16) :]

    if stream:
        def gen_sse():
            with STATE["lock"]:
                logits = dec.prefill(ids)
                seen: list[int] = []
                prev_text = ""
                STATE["requests"] += 1
                for step_i in range(max_tokens):
                    tid = _sample(logits[0], temp, top_p, top_k, rep_penalty, seen)
                    if tid in stop_ids:
                        break
                    seen.append(tid)
                    STATE["total_tokens"] += 1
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
                    if step_i + 1 < max_tokens:
                        logits = dec.step(tid)
                done_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": STATE["model_id"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n"

        return StreamingResponse(gen_sse(), media_type="text/event-stream")

    with STATE["lock"]:
        logits = dec.prefill(ids)
        seen: list[int] = []
        STATE["requests"] += 1
        for step_i in range(max_tokens):
            tid = _sample(logits[0], temp, top_p, top_k, rep_penalty, seen)
            if tid in stop_ids:
                break
            seen.append(tid)
            STATE["total_tokens"] += 1
            if step_i + 1 < max_tokens:
                logits = dec.step(tid)
        text = tok.decode(seen, skip_special_tokens=True)

    return JSONResponse(
        {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": STATE["model_id"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": int(ids.shape[1]), "completion_tokens": len(seen), "total_tokens": int(ids.shape[1]) + len(seen)},
        }
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/content/data/Qwen4-35B-A3B-FP8")
    ap.add_argument("--stores", default="/content/data/stores")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()

    model, tok, gpu_pool = load_qwen4_wisp(a.model, a.stores, bits=a.bits)
    dec = WispQwen4GraphDecoder(model, tok, max_seq=a.max_seq)
    stop_ids = set()
    eos = model.config.eos_token_id
    if isinstance(eos, list):
        stop_ids.update(int(x) for x in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    STATE.update({"dec": dec, "tok": tok, "gpu_pool": gpu_pool, "stop_ids": stop_ids})
    print(f"[qwen4-api] Ready on http://{a.host}:{a.port}/v1 (max_seq={a.max_seq})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
