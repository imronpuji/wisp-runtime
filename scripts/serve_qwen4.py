"""OpenAI-compatible Continuous-Batching streaming SSE server for Qwen4-35B-A3B on WiSP Runtime.

Features:
  - Supports 1..40+ concurrent users via bucketed Single-Graph 40-Layer CUDA Graphs
  - Sparse Hybrid Radix/APC Prefix Caching (arXiv:2605.05219) + Hydragen Batched Warm Suffix Prefill
    (arXiv:2402.05099) + FLA Triton Gated DeltaNet (`chunk_gated_delta_rule` & `fused_recurrent_gated_delta_rule`)
  - Single-Flight LRU Prefix Tokenizer Cache (40 users x 20K-40K tools tokenized once!)
  - OpenAI Tool Calling (`tools` / `tool_calls`, XML & JSON formats, streaming & non-streaming)
  - Optional Bearer API Key Auth (`WISP_API_KEY` or `--api-key`) + Prometheus `/metrics`

Usage:
  python3 scripts/serve_qwen4.py --model /content/data/Qwen4-35B-A3B-FP8 --stores /content/data/stores --max-batch 40 --kv-pages 1280 --port 8001
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from wisp.qwen4 import load_qwen4_wisp
from wisp.qwen4_batch import Qwen4ContinuousBatchEngine
from wisp.qwen4_mtp import WispQwen4MTP

app = FastAPI(title="WiSP Runtime — Qwen4-35B-A3B Production API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE: dict = {
    "engine": None,
    "tok": None,
    "gpu_pool": None,
    "model_id": "wisp-qwen4-35b-a3b",
    "max_seq": 32768,
    "api_key": "",
}

_PREFIX_TOK_LOCK = threading.Lock()
_PREFIX_TOK_CACHE: OrderedDict[str, list[int]] = OrderedDict()
_PREFIX_TOK_MAX = 64

TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>(.*?)</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.DOTALL)


def _parse_xml_param_val(raw: str):
    s = raw.strip()
    if s in ("true", "false", "null"):
        return json.loads(s)
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            pass
    try:
        return int(s) if s.isdigit() or (s.startswith("-") and s[1:].isdigit()) else float(s)
    except Exception:
        return s


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Parse Qwen XML or JSON `<tool_call>` blocks into OpenAI-compatible `tool_calls` list."""
    calls: list[dict] = []
    for m in TOOL_BLOCK_RE.finditer(text):
        body = m.group(1).strip()
        fm = XML_FUNC_RE.search(body)
        if fm:
            name = fm.group(1).strip()
            args = {pm.group(1).strip(): _parse_xml_param_val(pm.group(2)) for pm in XML_PARAM_RE.finditer(fm.group(2))}
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
            continue
        try:
            obj = json.loads(body)
            name = obj.get("name", "")
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            if name:
                calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                )
        except Exception:
            continue
    if not calls:
        for fm in XML_FUNC_RE.finditer(text):
            name = fm.group(1).strip()
            args = {pm.group(1).strip(): _parse_xml_param_val(pm.group(2)) for pm in XML_PARAM_RE.finditer(fm.group(2))}
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
    clean = XML_FUNC_RE.sub("", TOOL_BLOCK_RE.sub("", text)).strip() if calls else text
    return clean, calls


def _check_auth(request: Request):
    key = STATE.get("api_key") or ""
    if not key:
        return
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:].strip(), key):
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key")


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


@app.get("/metrics")
def metrics():
    h = health()
    lines = [
        "# HELP wisp_qwen4_active_users Currently decoding concurrent users",
        "# TYPE wisp_qwen4_active_users gauge",
        f"wisp_qwen4_active_users {h['active_users']}",
        "# HELP wisp_qwen4_requests_total Total completed requests",
        "# TYPE wisp_qwen4_requests_total counter",
        f"wisp_qwen4_requests_total {h.get('requests', 0)}",
        "# HELP wisp_qwen4_tokens_total Total generated tokens",
        "# TYPE wisp_qwen4_tokens_total counter",
        f"wisp_qwen4_tokens_total {h['total_tokens']}",
        "# HELP wisp_qwen4_vram_gib Allocated GPU VRAM in GiB",
        "# TYPE wisp_qwen4_vram_gib gauge",
        f"wisp_qwen4_vram_gib {h['vram_gib']}",
        "# HELP wisp_qwen4_kv_pages_free Free INT8 KV pages",
        "# TYPE wisp_qwen4_kv_pages_free gauge",
        f"wisp_qwen4_kv_pages_free {h['free_kv_pages']}",
        "# HELP wisp_qwen4_prefix_cached_pages Radix/APC cached KV prefix pages",
        "# TYPE wisp_qwen4_prefix_cached_pages gauge",
        f"wisp_qwen4_prefix_cached_pages {h['prefix_cached_pages']}",
        "# HELP wisp_qwen4_prefix_reuse_pct Prompt token reuse percentage",
        "# TYPE wisp_qwen4_prefix_reuse_pct gauge",
        f"wisp_qwen4_prefix_reuse_pct {h['prefix_reuse_pct']}",
    ]
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.get("/v1/models")
def models(request: Request):
    _check_auth(request)
    return {
        "object": "list",
        "data": [{"id": STATE["model_id"], "object": "model", "owned_by": "wisp-runtime"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    _check_auth(request)
    body = await request.json()
    messages = body.get("messages") or []
    tools = body.get("tools") or None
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

    tpl_kwargs: dict = {"tokenize": False, "add_generation_prompt": True}
    if tools:
        tpl_kwargs["tools"] = tools
    try:
        prompt_text = tok.apply_chat_template(messages, enable_thinking=enable_thinking, **tpl_kwargs)
    except TypeError:
        prompt_text = tok.apply_chat_template(messages, **tpl_kwargs)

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
            in_tool = False
            while True:
                tid = await asyncio.to_thread(out_q.get)
                if tid is None:
                    break
                seen.append(tid)
                cur_text = tok.decode(seen, skip_special_tokens=True)
                if tools and ("<tool_call>" in cur_text or "<function=" in cur_text):
                    in_tool = True
                if not in_tool:
                    delta = cur_text[len(prev_text) :]
                    # Hold back partial "<tool_call>" or "<function=" prefix so it never leaks to the UI!
                    if tools and "<" in delta:
                        tail = delta[delta.rfind("<") :]
                        if any(tag.startswith(tail) for tag in ("<tool_call>", "<function=")):
                            delta = delta[: delta.rfind("<")]
                    if delta:
                        prev_text = cur_text[: len(prev_text) + len(delta)]
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": STATE["model_id"],
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            finish_reason = "stop"
            if in_tool:
                full_text = tok.decode(seen, skip_special_tokens=False)
                _, calls = parse_tool_calls(full_text)
                if calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(calls):
                        tc_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": STATE["model_id"],
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"
            done_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": STATE["model_id"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n"

        return StreamingResponse(gen_sse(), media_type="text/event-stream")

    seen: list[int] = []
    while True:
        tid = await asyncio.to_thread(out_q.get)
        if tid is None:
            break
        seen.append(tid)
    raw_text = tok.decode(seen, skip_special_tokens=False)
    clean_text, calls = parse_tool_calls(raw_text) if tools else (tok.decode(seen, skip_special_tokens=True), [])
    if calls:
        clean_text = tok.decode(seen, skip_special_tokens=True)
        clean_text, _ = parse_tool_calls(clean_text)
        msg: dict = {"role": "assistant", "content": clean_text or None, "tool_calls": calls}
        finish_reason = "tool_calls"
    else:
        msg = {"role": "assistant", "content": tok.decode(seen, skip_special_tokens=True)}
        finish_reason = "stop"

    return JSONResponse(
        {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": STATE["model_id"],
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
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
    ap.add_argument("--kv-pages", type=int, default=8192)
    ap.add_argument("--max-seq", type=int, default=409600)
    ap.add_argument("--warmup", default="1,5,10,20,40", help="Comma-separated CUDA graph buckets to pre-capture")
    ap.add_argument("--no-mtp", action="store_true", help="Disable native Qwen4 MTP speculative decoding")
    ap.add_argument("--api-key", default=os.environ.get("WISP_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()

    model, tok, gpu_pool = load_qwen4_wisp(a.model, a.stores, bits=a.bits)
    mtp = None if a.no_mtp else WispQwen4MTP(a.model, model, a.stores)
    stop_ids = set()
    eos = model.config.eos_token_id
    if isinstance(eos, list):
        stop_ids.update(int(x) for x in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    engine = Qwen4ContinuousBatchEngine(
        model, tok, stop_ids=stop_ids, max_batch=a.max_batch, kv_pages=a.kv_pages, mtp=mtp
    )
    if a.warmup.strip():
        sizes = tuple(int(x) for x in a.warmup.split(",") if x.strip())
        engine.warmup_graphs(sizes=sizes)
    engine.start()

    STATE.update({"engine": engine, "tok": tok, "gpu_pool": gpu_pool, "max_seq": a.max_seq, "api_key": a.api_key})
    print(
        f"[qwen4-api] Continuous Batching Ready on http://{a.host}:{a.port}/v1 "
        f"(max_batch={a.max_batch}, kv_pages={a.kv_pages}, auth={'on' if a.api_key else 'off'})",
        flush=True,
    )
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
