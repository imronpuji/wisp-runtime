"""Lightweight Gradio Chat UI for WiSP Runtime OpenAI API (Zero-Sync 128K @ 8 GB VRAM).

Usage:
  python scripts/gradio_chat.py --api http://127.0.0.1:8001/v1 --port 7860 --share
"""

import argparse
import json
import time
import urllib.request

import gradio as gr


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def make_chat_fn(api_base: str, model_id: str):
    url = f"{api_base.rstrip('/')}/chat/completions"

    def respond(message, history, max_tokens, temperature, system_prompt):
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        for turn in history or []:
            if isinstance(turn, dict):
                role = turn.get("role", "user")
                text = _extract_text(turn.get("content", ""))
                # Strip previous speed footer if present
                if role == "assistant" and "\n\n---\n*⚡" in text:
                    text = text.split("\n\n---\n*⚡")[0]
                messages.append({"role": role, "content": text})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                if turn[0]:
                    messages.append({"role": "user", "content": _extract_text(turn[0])})
                if turn[1]:
                    messages.append({"role": "assistant", "content": _extract_text(turn[1])})
        messages.append({"role": "user", "content": _extract_text(message)})

        payload = json.dumps(
            {
                "model": model_id,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "stream": True,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        acc = ""
        n_chunks = 0
        t_start = time.perf_counter()
        t_first = None
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    tok_txt = delta.get("content") or ""
                    if tok_txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        n_chunks += 1
                        acc += tok_txt
                        yield acc
        except Exception as e:
            yield f"{acc}\n\n⚠️ Error: {e}"
            return

        t_end = time.perf_counter()
        ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
        gen_dt = max(1e-4, (t_end - t_first) if t_first is not None else (t_end - t_start))
        tps = max(1, n_chunks - 1) / gen_dt if n_chunks > 1 else n_chunks / gen_dt
        yield f"{acc}\n\n---\n*⚡ {tps:.1f} tok/s · {n_chunks} tok · TTFT {ttft:.2f}s (WiSP Zero-Sync 8GB VRAM)*"

    return respond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model-id", default="wisp-qwen3-coder-30b-a3b")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    demo = gr.ChatInterface(
        fn=make_chat_fn(a.api, a.model_id),
        title="⚡ WiSP Runtime — Qwen3-Coder-30B-A3B (8 GB VRAM, Zero-Sync + SAW-INT4 128K)",
        description="Connected to local WiSP OpenAI API server with Zero-Sync Single-Graph 48L Decode, Fused QKV INT8, Offline Hadamard V/O Fold & Split-KV FlashDecoding.",
        additional_inputs=[
            gr.Slider(64, 4096, value=1024, step=64, label="Max Tokens"),
            gr.Slider(0.0, 1.2, value=0.6, step=0.05, label="Temperature"),
            gr.Textbox(
                value="You are Qwen3-Coder running on WiSP Runtime (8 GB VRAM). Be helpful and concise.",
                label="System Prompt",
            ),
        ],
    )
    demo.queue().launch(server_name="0.0.0.0", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
