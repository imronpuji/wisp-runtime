"""OpenAI-compatible API server for WiSP Runtime (works with OpenCode, Cline, Continue, OpenWebUI, curl).

Supports:
  - GET  /v1/models
  - POST /v1/chat/completions  (stream=True SSE & stream=False, Qwen3 tool calling, prefix KV cache reuse)
  - 128K context on 8 GB VRAM via CUDA-graphed SparsePagedDecoder + INT8 non-experts + Clock-3 + Prefetch + CAM-Hybrid

Usage:
  WISP_MODEL=/content/data/Qwen3-Coder-30B-A3B-Instruct WISP_STORES=/content/data/stores WISP_COMPILE=0 \
    python scripts/serve_openai.py --bits 4 --vram-gb 8 --max-ctx 131072 --port 8001
"""

import argparse
import asyncio
from collections import OrderedDict
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("WISP_FUSED", "2")

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from wisp import runner
from wisp.batch_engine import ContinuousBatchEngine, SharedPagedKV
from wisp.int8_linear import quantize_nonexperts_int8
from wisp.kv_paged import SparsePagedDecoder, SparsePagedKV
from wisp.model import configure, nbytes_of
from wisp.speculative import SuffixDrafter, speculative_step

app = FastAPI(title="WiSP Runtime OpenAI API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

LOCK = threading.Lock()
STATE = {
    "dec": None,
    "kv": None,
    "rt": None,
    "tok": None,
    "stop": set(),
    "model_id": "wisp-qwen3-coder-30b-a3b",
    "max_ctx": 131072,
    "cached_ids": [],
}

TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>(.*?)</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.DOTALL)


def sample(logits, temp, top_p=0.8, top_k=20, rep_penalty=1.05, rep_buf=None, rep_len=0):
    logits_f = logits.float()
    if rep_penalty > 1.0 and rep_buf is not None and rep_len > 0:
        seen = rep_buf[:rep_len]
        scores = logits_f.index_select(-1, seen)
        scores = torch.where(scores > 0, scores / rep_penalty, scores * rep_penalty)
        logits_f.index_copy_(-1, seen, scores)
    if temp <= 0:
        return logits_f.argmax(-1)
    logits_f = logits_f / temp
    k = min(top_k, logits_f.shape[-1])
    top_v, top_i = logits_f.topk(k, dim=-1)
    probs = torch.softmax(top_v, dim=-1)
    if 0.0 < top_p < 1.0:
        cdf = torch.cumsum(probs, dim=-1)
        mask = (cdf - probs) > top_p
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return top_i.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)


def normalize_messages(messages):
    """Normalize OpenAI-format messages (including content arrays & tool_calls) for Qwen3 chat template."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        elif content is None:
            content = ""
        nm = {"role": role, "content": content}
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                tcs.append({"type": "function", "function": {"name": fn.get("name", ""), "arguments": args}})
            nm["tool_calls"] = tcs
        if role == "tool" and m.get("name"):
            nm["name"] = m["name"]
        out.append(nm)
    return out


def _parse_xml_param_val(val: str):
    """Strip single leading/trailing newline from Qwen3-Coder XML parameter and parse JSON literals if valid."""
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    s = val.strip()
    if s in ("true", "false", "null") or (s and s[0] in "[{"):
        try:
            return json.loads(s)
        except Exception:
            pass
    return val


def parse_tool_calls(text: str):
    """Extract Qwen3 JSON OR Qwen3-Coder XML <tool_call>...</tool_call> blocks into OpenAI tool_calls."""
    calls = []
    for m in TOOL_BLOCK_RE.finditer(text):
        body = m.group(1).strip()
        # 1. Qwen3-Coder XML format: <function=name><parameter=k>v</parameter></function>
        fm = XML_FUNC_RE.search(body)
        if fm:
            name = fm.group(1).strip()
            args = {}
            for pm in XML_PARAM_RE.finditer(fm.group(2)):
                args[pm.group(1).strip()] = _parse_xml_param_val(pm.group(2))
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
            continue
        # 2. Qwen3 JSON format: {"name": ..., "arguments": {...}}
        try:
            obj = json.loads(body)
            name = obj.get("name", "")
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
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
        # Tolerant fallback for occasional bare <function=...> blocks emitted without <tool_call> wrapper
        bare = re.search(r"<function=([^\s>]+)>.*?</function>", text, re.DOTALL)
        if bare:
            fm = XML_FUNC_RE.search(bare.group(0))
            args = {}
            for pm in XML_PARAM_RE.finditer(fm.group(2)):
                args[pm.group(1).strip()] = _parse_xml_param_val(pm.group(2))
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fm.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
            text = text[: bare.start()] + text[bare.end() :]
    if not calls:
        # Fallback when <tool_call> was a special token stripped by skip_special_tokens=True
        for fm in XML_FUNC_RE.finditer(text):
            name = fm.group(1).strip()
            args = {}
            for pm in XML_PARAM_RE.finditer(fm.group(2)):
                args[pm.group(1).strip()] = _parse_xml_param_val(pm.group(2))
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
    clean = XML_FUNC_RE.sub("", TOOL_BLOCK_RE.sub("", text)).strip() if calls else text
    return clean, calls


_PREFIX_TOK_LOCK = threading.Lock()
_PREFIX_TOK_CACHE: OrderedDict[str, list[int]] = OrderedDict()
_PREFIX_TOK_MAX = 64


def _tokenize_cached_prefix(tok, sys_text: str) -> list[int]:
    key = hashlib.blake2b(sys_text.encode("utf-8"), digest_size=16).hexdigest()
    with _PREFIX_TOK_LOCK:
        hit = _PREFIX_TOK_CACHE.get(key)
        if hit is not None:
            _PREFIX_TOK_CACHE.move_to_end(key)
            return hit
        # Single-flight under lock: when 40 users arrive simultaneously with the same 40K system+tools
        # prompt, only 1 thread tokenizes it and the other 39 reuse it in <0.1ms!
        sys_ids = tok.encode(sys_text, add_special_tokens=False)
        _PREFIX_TOK_CACHE[key] = sys_ids
        if len(_PREFIX_TOK_CACHE) > _PREFIX_TOK_MAX:
            _PREFIX_TOK_CACHE.popitem(last=False)
        return sys_ids


def build_prompt_ids(messages, tools, max_new):
    tok = STATE["tok"]
    norm = normalize_messages(messages)
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if tools:
        kw["tools"] = tools
    try:
        text = tok.apply_chat_template(norm, **kw)
    except Exception as e:
        print(f"[openai] WARN apply_chat_template with tools failed ({e}); injecting Qwen3 <tools> block", flush=True)
        kw.pop("tools", None)
        if tools:
            tool_block = (
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                + "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                'within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
            )
            if norm and norm[0]["role"] == "system":
                norm[0] = {**norm[0], "content": norm[0]["content"] + tool_block}
            else:
                norm = [{"role": "system", "content": tool_block.strip()}] + norm
        text = tok.apply_chat_template(norm, **kw)
    # Determine how many leading tokens are the system prompt + tool schema block.
    # These MUST always be visible to sparse attention (pinned via kv.sink_pages), otherwise at long
    # context the Quest page selection can evict tool definitions and the model denies having tools.
    prefix_tokens = 0
    if text.startswith("<|im_start|>system"):
        e = text.find("<|im_end|>")
        if e != -1:
            sys_end = e + len("<|im_end|>")
            sys_ids = _tokenize_cached_prefix(tok, text[:sys_end])
            suf_ids = tok.encode(text[sys_end:], add_special_tokens=False)
            prefix_tokens = len(sys_ids)
            ids = sys_ids + suf_ids
        else:
            ids = tok.encode(text, add_special_tokens=False)
    else:
        ids = tok.encode(text, add_special_tokens=False)
    ids = ids[-(STATE["max_ctx"] - max_new - 16) :]
    return ids, prefix_tokens


def _apply_prefix_sink(dec, kv, prefix_tokens, is_aux):
    """PyramidKV (arXiv:2406.02069) + DuoAttention (ICLR 2025) dynamic system+tools pinning."""
    if is_aux:
        return
    base_sink = 2
    # Cap pinned sink pages to 32 (2,048 tokens) so Quest handles the rest without slowing decode
    need = min(32, max(base_sink, (int(prefix_tokens) + kv.P - 1) // kv.P))
    kv.set_pyramid_budgets(sink_pin=need, base_sink=base_sink)
    if kv.sink_pages > base_sink:
        avg_s = sum(kv.layer_sink) / len(kv.layer_sink)
        print(
            f"[openai] PyramidKV PIN system+tools: {prefix_tokens:,} tok -> sink_L0={kv.sink_pages} (avg={avg_s:.1f})",
            flush=True,
        )


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": STATE["model_id"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": "wisp-runtime",
                "context_window": STATE["max_ctx"],
            }
        ],
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text exposition metrics for KEDA / Grafana / Cloud Autoscalers."""
    eng = STATE.get("batch_engine")
    if eng is not None:
        tot_p = max(1, eng.stats["prefix_total_prompt_tokens"])
        reuse_ratio = eng.stats["prefix_reused_tokens"] / tot_p
        util = eng.stats["active"] / max(1, eng.max_batch)
        lines = [
            "# HELP wisp_active_users Current concurrent active users decoding",
            "# TYPE wisp_active_users gauge",
            f"wisp_active_users {eng.stats['active']}",
            "# HELP wisp_max_batch Configured max concurrent batch size",
            "# TYPE wisp_max_batch gauge",
            f"wisp_max_batch {eng.max_batch}",
            "# HELP wisp_batch_utilization Ratio of active_users / max_batch",
            "# TYPE wisp_batch_utilization gauge",
            f"wisp_batch_utilization {util:.4f}",
            "# HELP wisp_free_kv_pages Free GPU INT8 KV pages available",
            "# TYPE wisp_free_kv_pages gauge",
            f"wisp_free_kv_pages {eng.kv.num_free()}",
            "# HELP wisp_prefix_cached_pages Cached Radix/APC prefix KV pages",
            "# TYPE wisp_prefix_cached_pages gauge",
            f"wisp_prefix_cached_pages {eng.kv.num_cached_pages()}",
            "# HELP wisp_prefix_reuse_ratio Fraction of prompt tokens served from prefix cache",
            "# TYPE wisp_prefix_reuse_ratio gauge",
            f"wisp_prefix_reuse_ratio {reuse_ratio:.4f}",
            "# HELP wisp_requests_total Total completed/admitted requests",
            "# TYPE wisp_requests_total counter",
            f"wisp_requests_total {eng.stats['requests']}",
            "# HELP wisp_tokens_total Total generated tokens",
            "# TYPE wisp_tokens_total counter",
            f"wisp_tokens_total {eng.stats['tokens']}",
        ]
        return "\n".join(lines) + "\n"
    kv_pos = STATE["kv"].pos if STATE.get("kv") is not None else 0
    return f"wisp_single_user_kv_pos {kv_pos}\n"


@app.get("/health")
def health():
    eng = STATE.get("batch_engine")
    if eng is not None:
        tot_p = max(1, eng.stats["prefix_total_prompt_tokens"])
        return {
            "status": "ok",
            "mode": "continuous_batch",
            "model": STATE["model_id"],
            "max_batch": eng.max_batch,
            "active_users": eng.stats["active"],
            "free_kv_pages": eng.kv.num_free(),
            "prefix_cached_pages": eng.kv.num_cached_pages(),
            "prefix_reuse_pct": round(eng.stats["prefix_reused_tokens"] / tot_p * 100.0, 1),
            "total_tokens": eng.stats["tokens"],
        }
    return {"status": "ok", "mode": "single_user", "model": STATE["model_id"], "max_ctx": STATE["max_ctx"], "kv_pos": STATE["kv"].pos}


def _make_aux_decoder(max_tokens: int):
    """Create a tiny ephemeral SparsePagedDecoder so short background requests (e.g. OpenCode
    title generation / health probes) do NOT evict a large cached main-session KV prefix."""
    dec_main = STATE["dec"]
    kv_main = STATE["kv"]
    P = kv_main.P
    aligned_max = ((max(256, max_tokens) + P - 1) // P) * P
    aux_kv = SparsePagedKV(
        kv_main.L,
        kv_main.Hk,
        kv_main.D,
        max_tokens=aligned_max,
        page_size=P,
        gpu_pages=max(32, min(64, (aligned_max // P) + 2)),
        top_k_pages=16,
        sink_pages=2,
        recent_pages=8,
        device="cuda",
        pin=False,
        kv_bits=kv_main.kv_bits,
        kascade_stride=kv_main.kascade_stride,
    )
    aux_kv.vo_folded = kv_main.vo_folded
    aux_dec = SparsePagedDecoder(
        dec_main.model,
        dec_main.rt,
        aux_kv,
        use_graph=False,
        rescore_every=dec_main.rescore_every,
        miss_skip_thresh=dec_main.miss_skip_thresh,
        sub_ratio=dec_main.sub_ratio,
    )
    return aux_dec, aux_kv


KV_CACHE_DIR = os.environ.get("WISP_KV_CACHE_DIR", "/dev/shm/wisp_kv_cache")


def _prefix_key(ids) -> str:
    tag = os.path.basename(os.path.normpath(STATE.get("model_dir", "")))
    kvb = STATE["kv"].kv_bits if STATE.get("kv") is not None else 8
    return hashlib.sha256((f"{tag}:kv{kvb}:" + ",".join(map(str, ids[:256]))).encode()).hexdigest()[:16]


def _maybe_restore_snapshot(kv, ids, cur_reuse: int) -> int:
    """LMCache/Mooncake-style persistent prefix KV restore from /dev/shm (<1s for 79K tokens!)."""
    if len(ids) < 4096 or cur_reuse >= 2048:
        return cur_reuse
    base = os.path.join(KV_CACHE_DIR, _prefix_key(ids))
    if not (os.path.exists(base + ".meta") and os.path.exists(base + ".bin")):
        return cur_reuse
    try:
        meta = torch.load(base + ".meta", map_location="cpu", weights_only=False)
        saved_ids = meta["ids"]
        m = 0
        lim = min(len(ids) - 1, len(saved_ids))
        while m < lim and ids[m] == saved_ids[m]:
            m += 1
        snap_reuse = (m // kv.P) * kv.P
        if snap_reuse > cur_reuse + 1024:
            t0 = time.perf_counter()
            restored = kv.load_prefix(base, max_pages=snap_reuse // kv.P)
            STATE["cached_ids"] = restored
            dt = time.perf_counter() - t0
            print(f"[openai] SNAPSHOT HIT: restored {len(restored):,} tok from {KV_CACHE_DIR} in {dt:.2f}s", flush=True)
            return len(restored)
    except Exception as e:
        print(f"[openai] WARN snapshot restore failed: {e}", flush=True)
    return cur_reuse


SNAP_LOCK = threading.Lock()


def _maybe_save_snapshot(kv, ids, prev_reuse: int):
    """Non-blocking background /dev/shm snapshot (LMCache / Mooncake style, 0.00s user latency)."""
    if len(ids) < 4096 or (len(ids) - prev_reuse) < 2048:
        return
    n_full = min(len(ids), kv.pos) // kv.P
    if n_full <= 0:
        return
    base = os.path.join(KV_CACHE_DIR, _prefix_key(ids))
    # Snapshot GPU k_min/k_max immediately (<1 ms), write host_pool to /dev/shm in background!
    k_min_cpu = kv.k_min[:, :, :n_full, :].cpu()
    k_max_cpu = kv.k_max[:, :, :n_full, :].cpu()
    ids_copy = list(ids[: n_full * kv.P])

    def _bg():
        if not SNAP_LOCK.acquire(blocking=False):
            return
        try:
            t0 = time.perf_counter()
            os.makedirs(os.path.dirname(base), exist_ok=True)
            tmp_bin = base + ".bin.tmp"
            tmp_meta = base + ".meta.tmp"
            with open(tmp_bin, "wb") as f:
                for l in range(kv.L):
                    f.write(memoryview(kv.host_pool[l, :n_full].numpy()))
            torch.save(
                {"ids": ids_copy, "n_full": n_full, "P": kv.P, "L": kv.L, "k_min": k_min_cpu, "k_max": k_max_cpu},
                tmp_meta,
            )
            os.replace(tmp_bin, base + ".bin")
            os.replace(tmp_meta, base + ".meta")
            print(
                f"[openai] ASYNC SNAPSHOT SAVED: {n_full * kv.P:,} tok -> {base} ({time.perf_counter()-t0:.2f}s bg)",
                flush=True,
            )
        except Exception as e:
            print(f"[openai] WARN async snapshot save failed: {e}", flush=True)
        finally:
            SNAP_LOCK.release()

    threading.Thread(target=_bg, daemon=True).start()


def _select_session(ids, max_new):
    """Return (dec, kv, reuse, is_aux). Protects large cached KV sessions from short aux probes."""
    dec, kv, cached = STATE["dec"], STATE["kv"], STATE["cached_ids"]
    reuse = 0
    while reuse < min(len(ids), len(cached)) and ids[reuse] == cached[reuse]:
        reuse += 1
    reuse = min(reuse, len(ids) - 1)
    if len(cached) >= 4096 and len(ids) <= 3072 and reuse < 64:
        aux_dec, aux_kv = _make_aux_decoder(len(ids) + max_new + 64)
        return aux_dec, aux_kv, 0, True
    reuse = _maybe_restore_snapshot(kv, ids, reuse)
    if reuse == 0 and kv.pos > 0:
        kv.clear()
    elif reuse < kv.pos:
        # Align rewind to a clean page boundary so tail slot 0 and Quest bounds are 100% exact
        reuse = (reuse // kv.P) * kv.P
        kv.truncate(reuse)
    return dec, kv, reuse, False


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    tools = body.get("tools")
    stream = bool(body.get("stream", False))
    max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    max_new = max(1, min(max_new, 4096))
    temp = float(body.get("temperature", 0.6))
    top_p = float(body.get("top_p", 0.8))
    top_k = int(body.get("top_k", 20))
    rep_penalty = float(body.get("repetition_penalty", 1.05))
    req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model_id = body.get("model") or STATE["model_id"]

    # ---- Multi-User Continuous Batching fast path (lock-free across 1..24+ concurrent users!) ----
    eng = STATE.get("batch_engine")
    if eng is not None:
        tok = STATE["tok"]
        ids, _ = build_prompt_ids(messages, tools, max_new)
        out_q = eng.submit(ids, max_new=max_new, temp=temp, top_p=top_p, top_k=top_k, rep_penalty=rep_penalty)
        if not stream:
            def _drain():
                res = []
                while True:
                    tid = out_q.get()
                    if tid is None:
                        break
                    res.append(tid)
                return res
            out_ids = await asyncio.to_thread(_drain)
            raw = tok.decode(out_ids, skip_special_tokens=True)
            clean, tcs = parse_tool_calls(raw)
            msg = {"role": "assistant", "content": clean if clean else None}
            if tcs:
                msg["tool_calls"] = tcs
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if tcs else ("length" if len(out_ids) >= max_new else "stop"),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(ids) + len(out_ids),
                    },
                }
            )

        async def batch_gen():
            yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})}\n\n"
            out_ids = []
            emitted_idx = 0
            pending_txt = ""
            buffering_tool = False
            while True:
                tid = await asyncio.to_thread(out_q.get)
                if tid is None:
                    break
                out_ids.append(tid)
                if buffering_tool:
                    continue
                anchor = max(0, emitted_idx - 8)
                base_t = tok.decode(out_ids[anchor:emitted_idx], skip_special_tokens=True) if emitted_idx > anchor else ""
                full_t = tok.decode(out_ids[anchor:], skip_special_tokens=True)
                chunk_t = full_t[len(base_t) :] if full_t.startswith(base_t) else tok.decode(out_ids[emitted_idx:], skip_special_tokens=True)
                if chunk_t.endswith("\ufffd"):
                    continue
                emitted_idx = len(out_ids)
                pending_txt += chunk_t
                if "<tool_call>" in pending_txt or "<function=" in pending_txt:
                    buffering_tool = True
                    continue
                safe_end = len(pending_txt)
                for tag_tok in ("<tool_call>", "<function="):
                    for k_i in range(1, min(len(tag_tok), len(pending_txt)) + 1):
                        if tag_tok.startswith(pending_txt[-k_i:]):
                            safe_end = min(safe_end, len(pending_txt) - k_i)
                            break
                if safe_end > 0:
                    delta = pending_txt[:safe_end]
                    pending_txt = pending_txt[safe_end:]
                    yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}]})}\n\n"
            if pending_txt and not buffering_tool:
                yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {'content': pending_txt}, 'finish_reason': None}]})}\n\n"
            raw_full = tok.decode(out_ids, skip_special_tokens=True)
            _, tcs = parse_tool_calls(raw_full)
            if tcs:
                for idx_tc, tc in enumerate(tcs):
                    yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': idx_tc, 'id': tc['id'], 'type': 'function', 'function': tc['function']}]}, 'finish_reason': None}]})}\n\n"
            fr = "tool_calls" if tcs else ("length" if len(out_ids) >= max_new else "stop")
            yield f"data: {json.dumps({'id': req_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': fr}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            batch_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if not stream:
        with LOCK:
            tok, stop = STATE["tok"], STATE["stop"]
            ids, prefix_tokens = build_prompt_ids(messages, tools, max_new)
            dec, kv, reuse, is_aux = _select_session(ids, max_new)
            _apply_prefix_sink(dec, kv, prefix_tokens, is_aux)
            try:
                with torch.no_grad():
                    tag = "non-stream AUX" if is_aux else "non-stream"
                    print(f"[openai] START ({tag}) prompt={len(ids)} new={len(ids)-reuse} reused={reuse}", flush=True)
                    logits = dec.prefill(torch.tensor(ids[reuse:], dtype=torch.long), start=reuse, chunk=2048)
                    out_ids = []
                    rep_buf = torch.empty(128, dtype=torch.long, device=logits.device)
                    rep_n = 0
                    nxt = sample(logits, temp, top_p=top_p, top_k=top_k, rep_penalty=rep_penalty)
                    for step in range(max_new):
                        tid = nxt.item()
                        if tid in stop:
                            break
                        out_ids.append(tid)
                        rep_buf[rep_n % 128] = nxt.reshape(())
                        rep_n += 1
                        if step < max_new - 1:
                            nxt = sample(
                                dec.next(nxt),
                                temp,
                                top_p=top_p,
                                top_k=top_k,
                                rep_penalty=rep_penalty,
                                rep_buf=rep_buf,
                                rep_len=min(rep_n, 128),
                            )
                    torch.cuda.synchronize()
                if not is_aux:
                    STATE["cached_ids"] = ids + out_ids
            finally:
                if is_aux:
                    del dec, kv
                    torch.cuda.empty_cache()
            raw = tok.decode(out_ids, skip_special_tokens=True)
            clean, tcs = parse_tool_calls(raw)
            msg = {"role": "assistant", "content": clean if clean else None}
            if tcs:
                msg["tool_calls"] = tcs
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if tcs else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(ids) + len(out_ids),
                    },
                }
            )

    # ---- Streaming SSE path ----
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            with LOCK:
                tok, stop = STATE["tok"], STATE["stop"]
                ids, prefix_tokens = build_prompt_ids(messages, tools, max_new)
                dec, kv, reuse, is_aux = _select_session(ids, max_new)
                _apply_prefix_sink(dec, kv, prefix_tokens, is_aux)
                t_pre = time.perf_counter()
                tag = "stream AUX" if is_aux else "stream"
                print(
                    f"[openai] START ({tag}) prompt={len(ids)} new={len(ids)-reuse} reused={reuse} req_tools={len(tools or [])}",
                    flush=True,
                )
                try:
                    with torch.no_grad():
                        logits = dec.prefill(torch.tensor(ids[reuse:], dtype=torch.long), start=reuse, chunk=2048)
                        nxt = sample(logits, temp, top_p=top_p, top_k=top_k, rep_penalty=rep_penalty)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        # Initial role chunk
                        q.put(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                            }
                        )
                        out_ids = []
                        rep_buf = torch.empty(128, dtype=torch.long, device=logits.device)
                        rep_n = 0
                        emitted_idx = 0
                        pending_txt = ""
                        shown = ""
                        buffering_tool = False
                        spec_k = int(STATE.get("spec_draft", 4))
                        drafter = SuffixDrafter(max_n=5, min_n=2, max_draft=spec_k) if spec_k > 0 else None
                        if drafter is not None:
                            drafter.reset(ids)
                        n_draft_tot = n_acc_tot = 0
                        while len(out_ids) < max_new:
                            tid = nxt.item()
                            if tid in stop:
                                break
                            if drafter is not None and len(out_ids) < max_new - 1:
                                emitted, nxt, nd, na = speculative_step(dec, drafter, nxt, temp=temp)
                                n_draft_tot += nd
                                n_acc_tot += na
                                hit_stop = False
                                for et in emitted:
                                    if et in stop:
                                        hit_stop = True
                                        break
                                    out_ids.append(et)
                                    if len(out_ids) >= max_new:
                                        hit_stop = True
                                        break
                                if hit_stop:
                                    break
                            else:
                                out_ids.append(tid)
                                rep_buf[rep_n % 128] = nxt.reshape(())
                                rep_n += 1
                                if len(out_ids) < max_new:
                                    nxt = sample(
                                        dec.next(nxt),
                                        temp,
                                        top_p=top_p,
                                        top_k=top_k,
                                        rep_penalty=rep_penalty,
                                        rep_buf=rep_buf,
                                        rep_len=min(rep_n, 128),
                                    )
                            if buffering_tool:
                                continue
                            # O(1) incremental decode (avoids O(N^2) full-sequence decode on long replies)
                            anchor = max(0, emitted_idx - 8)
                            base_t = tok.decode(out_ids[anchor:emitted_idx], skip_special_tokens=True) if emitted_idx > anchor else ""
                            full_t = tok.decode(out_ids[anchor:], skip_special_tokens=True)
                            chunk_t = full_t[len(base_t) :] if full_t.startswith(base_t) else tok.decode(out_ids[emitted_idx:], skip_special_tokens=True)
                            if chunk_t.endswith("\ufffd"):
                                continue
                            emitted_idx = len(out_ids)
                            pending_txt += chunk_t
                            if "<tool_call>" in pending_txt or "<function=" in pending_txt:
                                buffering_tool = True
                                continue
                            # Hold back partial "<tool_call>" or "<function=" prefix if present at the tail
                            safe_end = len(pending_txt)
                            for tag_tok in ("<tool_call>", "<function="):
                                for k in range(1, min(len(tag_tok), len(pending_txt)) + 1):
                                    if tag_tok.startswith(pending_txt[-k:]):
                                        safe_end = min(safe_end, len(pending_txt) - k)
                                        break
                            if safe_end > 0:
                                delta = pending_txt[:safe_end]
                                pending_txt = pending_txt[safe_end:]
                                shown += delta
                                q.put(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                                    }
                                )
                        torch.cuda.synchronize()
                    dt = max(time.perf_counter() - t0, 1e-6)
                    if not is_aux:
                        STATE["cached_ids"] = ids + out_ids
                        _maybe_save_snapshot(kv, ids, reuse)
                finally:
                    if is_aux:
                        del dec, kv
                        torch.cuda.empty_cache()
                raw = tok.decode(out_ids, skip_special_tokens=True)
                clean, tcs = parse_tool_calls(raw)
                if not buffering_tool and len(raw) > len(shown):
                    q.put(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": raw[len(shown) :]}, "finish_reason": None}],
                        }
                    )
                if tcs:
                    for idx, tc in enumerate(tcs):
                        q.put(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"tool_calls": [{"index": idx, **tc}]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                q.put(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tcs else "stop"}],
                        "usage": {
                            "prompt_tokens": len(ids),
                            "completion_tokens": len(out_ids),
                            "total_tokens": len(ids) + len(out_ids),
                        },
                    }
                )
                print(
                    f"[openai] {len(out_ids)} tok @ {len(out_ids)/dt:.1f} tok/s | "
                    f"prefill {len(ids)-reuse} new ({reuse} reused) {t0-t_pre:.1f}s | "
                    f"tools={len(tcs)} | spec={n_acc_tot}/{n_draft_tot}",
                    flush=True,
                )
        except Exception as e:
            traceback.print_exc()
            q.put({"error": {"message": f"{type(e).__name__}: {str(e)[:200]}"}})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            try:
                ev = q.get(timeout=3.0)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if ev is None:
                yield "data: [DONE]\n\n"
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL", "/content/data/Qwen3-Coder-30B-A3B-Instruct"))
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=8.0)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--rescore-every", type=int, default=8)
    ap.add_argument("--kv-bits", type=int, default=4, choices=(4, 8), help="KV cache precision: 4 (SAW-INT4 + FOSCAR) or 8 (INT8)")
    ap.add_argument("--kascade-stride", type=int, default=1, help="Kascade cross-layer anchor reuse stride (1=exact every layer)")
    ap.add_argument("--zero-sync", action=argparse.BooleanOptionalAction, default=False, help="Zero-Sync single-graph 48L decode (opt-in for max speed)")
    ap.add_argument("--exact", action=argparse.BooleanOptionalAction, default=False, help="100% exact MoE routing (disable CAM-Sub/CAM-Skip)")
    ap.add_argument("--max-admit", type=int, default=32, help="Max missed experts admitted async per token in zero-sync mode")
    ap.add_argument("--max-batch", type=int, default=1, help="Max concurrent users (1=single-user 128K mode, >1=Continuous Batching engine)")
    ap.add_argument("--kv-pages", type=int, default=512, help="Shared GPU INT8 KV pages (64 tok/page) for continuous batching mode")
    ap.add_argument("--spec-draft", type=int, default=0, help="Experimental SuffixDecoding max draft tokens (0 disables; default 0 for 128-expert MoE)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model-id", default="wisp-qwen3-coder-30b-a3b")
    a = ap.parse_args()

    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    quantize_nonexperts_int8(model)
    nonexp = nbytes_of(model)
    GIB = 2**30
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}

    if a.max_batch > 1:
        kv_pool = SharedPagedKV(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
            num_pages=a.kv_pages,
            page_size=64,
            device="cuda",
        )
        free_exp = a.vram_gb * GIB - nonexp - kv_pool.gpu_bytes - 1.35 * GIB
        slots = max(0, min(int(free_exp // rt.store.nbytes), rt.store.L * rt.store.E))
        print(
            f"[openai] CONTINUOUS BATCHING | max_batch={a.max_batch} | vram={a.vram_gb}GB | bits={a.bits} | "
            f"kv_pool={a.kv_pages} pages ({a.kv_pages*64:,} tok, {kv_pool.gpu_bytes/GIB:.2f}GiB) | expert_slots={slots}",
            flush=True,
        )
        configure(rt, slots, "clock", "transfer", prefetch=False, vram_cap_gb=a.vram_gb)
        if slots >= rt.store.L * rt.store.E:
            t_pl = time.perf_counter()
            rt.cache.ensure(list(range(rt.store.L * rt.store.E)))
            torch.cuda.synchronize()
            print(f"[openai] preloaded 100% ({slots}) experts into VRAM in {time.perf_counter()-t_pl:.2f}s", flush=True)
        eng = ContinuousBatchEngine(model, rt, tok, kv_pool, stop_ids, max_batch=a.max_batch)
        eng.warmup_graphs((1, 5, 10, 20, 30, 40))
        eng.start()
        STATE["batch_engine"] = eng
        STATE["rt"] = rt
        STATE["tok"] = tok
        STATE["stop"] = stop_ids
        STATE["model_id"] = a.model_id
        STATE["model_dir"] = a.model_dir
        STATE["max_ctx"] = a.kv_pages * 64
        print(f"[openai] Continuous Batching API ready on http://127.0.0.1:{a.port}/v1 (max_batch={a.max_batch})", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
        return

    kv = SparsePagedKV(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        max_tokens=a.max_ctx,
        page_size=64,
        gpu_pages=128,
        top_k_pages=48,
        sink_pages=2,
        recent_pages=8,
        device="cuda",
        pin=True,
        max_active_pages=96,
        kv_bits=a.kv_bits,
        kascade_stride=a.kascade_stride,
    )
    GIB = 2**30
    free_exp = a.vram_gb * GIB - nonexp - kv.gpu_bytes - 1.35 * GIB
    slots = max(0, min(int(free_exp // rt.store.nbytes), rt.store.L * rt.store.E))
    print(
        f"[openai] vram={a.vram_gb}GB | bits={a.bits} | max_ctx={a.max_ctx:,} | "
        f"kv_gpu={kv.gpu_bytes/GIB:.2f}GiB | expert_slots={slots}",
        flush=True,
    )
    configure(rt, slots, "clock", "transfer", prefetch=(not a.zero_sync), vram_cap_gb=a.vram_gb)
    if slots >= rt.store.L * rt.store.E:
        t_pl = time.perf_counter()
        rt.cache.ensure(list(range(rt.store.L * rt.store.E)))
        torch.cuda.synchronize()
        print(
            f"[openai] preloaded 100% ({slots}) experts into VRAM in {time.perf_counter() - t_pl:.2f}s (0 PCIe misses!)",
            flush=True,
        )
    dec = SparsePagedDecoder(
        model,
        rt,
        kv,
        use_graph=True,
        rescore_every=a.rescore_every,
        miss_skip_thresh=0.0 if a.exact else 0.10,
        sub_ratio=0.0 if a.exact else 0.65,
        zero_sync=a.zero_sync,
        max_admit_per_tok=a.max_admit,
    )
    # Warm Triton kernels + capture CUDA graphs once on startup
    dummy = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    nxt = dec.prefill(dummy, start=0).argmax(-1)
    nxt = dec.next(nxt).argmax(-1)
    dec.next(nxt)
    kv.clear()
    torch.cuda.synchronize()

    STATE["dec"] = dec
    STATE["kv"] = kv
    STATE["rt"] = rt
    STATE["tok"] = tok
    STATE["stop"] = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    STATE["model_id"] = a.model_id
    STATE["model_dir"] = a.model_dir
    STATE["max_ctx"] = a.max_ctx
    STATE["spec_draft"] = a.spec_draft
    print(f"[openai] OpenAI API ready on http://127.0.0.1:{a.port}/v1", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
