"""Gradio Chat & Multi-User Concurrent Load-Test UI (1 / 10 / 20 / 30 / 40 Users) for WiSP Runtime.

Usage:
  python scripts/gradio_chat.py --api http://127.0.0.1:8001/v1 --port 7860 --share
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request

import gradio as gr


SAMPLE_PROMPTS = [
    "Buatkan halaman HTML sederhana untuk Kebun Binatang Semarang menggunakan Tailwind CSS.",
    "Write a concise Python implementation of a thread-safe LRU cache with O(1) get and put.",
    "Jelaskan cara kerja MVCC di PostgreSQL dan mengapa VACUUM diperlukan.",
    "Compare TCP congestion control algorithms: Cubic vs BBR in 5 bullet points.",
    "Write a fast binary search function in Rust with unit tests.",
    "Jelaskan perbedaan async/await dan multithreading di Python dengan contoh singkat.",
    "Write a SQL query to find the top 3 highest-paid employees per department.",
    "Describe how CUDA graphs eliminate CPU kernel launch overhead in LLM decoding.",
    "Buatkan bash script untuk monitoring disk usage dan kirim warning jika di atas 80%.",
    "Explain how FlashAttention reduces HBM memory reads during self-attention.",
]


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
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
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
                    tok_txt = (choices[0].get("delta") or {}).get("content") or ""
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
        yield f"{acc}\n\n---\n*⚡ {tps:.1f} tok/s · {n_chunks} tok · TTFT {ttft:.2f}s (WiSP Continuous Batching)*"

    return respond


def _build_shared_tools_context(target_k: int) -> str:
    """Build a realistic shared system prompt + JSON tool schemas (~target_k * 1000 tokens)."""
    if target_k <= 0:
        return ""
    tool_block = (
        '{"name": "tool_%03d", "description": "Execute enterprise workflow operation #%03d against the production '
        'database, code repository, CI pipeline, or Kubernetes cluster with strict schema validation and audit logging.", '
        '"parameters": {"type": "object", "properties": {"workspace": {"type": "string"}, "target_env": {"type": "string", '
        '"enum": ["dev", "staging", "prod"]}, "dry_run": {"type": "boolean"}, "timeout_sec": {"type": "integer"}, '
        '"filters": {"type": "array", "items": {"type": "string"}}}, "required": ["workspace", "target_env"]}}\n'
    )
    # Each block is ~135 tokens -> ~7.3 blocks per 1K tokens
    n_blocks = max(1, int(target_k * 7.3))
    header = (
        "You are Qwen3-Coder Enterprise Assistant. Below are the available tool definitions and workspace policies "
        "(shared across all users via WiSP Radix/APC Prefix KV Cache). Answer the user concisely and accurately.\n\n"
        "<tools>\n"
    )
    body = "".join(tool_block % (i, i) for i in range(n_blocks))
    return header + body + "</tools>"


def make_loadtest_fn(api_base: str, model_id: str):
    url = f"{api_base.rstrip('/')}/chat/completions"
    health_url = f"{api_base.rstrip('/')[:-3] if api_base.rstrip('/').endswith('/v1') else api_base.rstrip('/')}/health"

    def run_loadtest(n_users, ctx_label, max_tokens, temperature, custom_prompt):
        n_users = int(n_users)
        max_tokens = int(max_tokens)
        temperature = float(temperature)
        use_custom = (custom_prompt or "").strip()
        ctx_k = {"0 (Normal)": 0, "8K Tools": 8, "20K Tools": 20, "40K Tools": 40}.get(ctx_label, 0)
        shared_sys = _build_shared_tools_context(ctx_k)

        states = [
            {
                "id": i + 1,
                "status": "⏳ Queued",
                "tokens": 0,
                "ttft": None,
                "tps": 0.0,
                "text": "",
                "done": False,
                "err": None,
            }
            for i in range(n_users)
        ]
        lock = threading.Lock()
        t_wall0 = time.perf_counter()

        def worker(idx: int):
            prompt = use_custom if use_custom else SAMPLE_PROMPTS[idx % len(SAMPLE_PROMPTS)]
            msgs = []
            if shared_sys:
                msgs.append({"role": "system", "content": shared_sys})
            msgs.append({"role": "user", "content": prompt})
            payload = json.dumps(
                {
                    "model": model_id,
                    "messages": msgs,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": True,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            t0 = time.perf_counter()
            tf = None
            n_tok = 0
            acc = []
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    for raw in resp:
                        line = raw.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        ds = line[5:].strip()
                        if ds == "[DONE]":
                            break
                        ch = (json.loads(ds).get("choices") or [])
                        if not ch:
                            continue
                        txt = (ch[0].get("delta") or {}).get("content") or ""
                        if txt:
                            now = time.perf_counter()
                            if tf is None:
                                tf = now
                            n_tok += 1
                            acc.append(txt)
                            gen_dt = max(1e-4, now - tf)
                            tps = max(1, n_tok - 1) / gen_dt if n_tok > 1 else 0.0
                            with lock:
                                st = states[idx]
                                st["status"] = "⚡ Streaming"
                                st["tokens"] = n_tok
                                st["ttft"] = tf - t0
                                st["tps"] = tps
                                st["text"] = "".join(acc)
                now = time.perf_counter()
                gen_dt = max(1e-4, (now - tf) if tf is not None else (now - t0))
                tps = max(1, n_tok - 1) / gen_dt if n_tok > 1 else n_tok / gen_dt
                with lock:
                    st = states[idx]
                    st["status"] = "✅ Done"
                    st["tokens"] = n_tok
                    st["ttft"] = (tf - t0) if tf is not None else (now - t0)
                    st["tps"] = tps
                    st["done"] = True
            except Exception as e:
                with lock:
                    st = states[idx]
                    st["status"] = "❌ Error"
                    st["err"] = str(e)
                    st["done"] = True

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_users)]
        for t in threads:
            t.start()

        def format_snapshot(final: bool = False):
            elapsed = max(1e-4, time.perf_counter() - t_wall0)
            with lock:
                snap = [dict(s) for s in states]
            tot_toks = sum(s["tokens"] for s in snap)
            done_cnt = sum(1 for s in snap if s["done"])
            stream_cnt = sum(1 for s in snap if s["status"].startswith("⚡"))
            agg_tps = tot_toks / elapsed
            tps_list = [s["tps"] for s in snap if s["tps"] > 0]
            med_tps = statistics.median(tps_list) if tps_list else 0.0
            ttfts = sorted(s["ttft"] for s in snap if s["ttft"] is not None)
            p50_ttft = statistics.median(ttfts) if ttfts else 0.0
            p95_ttft = ttfts[int(0.95 * (len(ttfts) - 1))] if ttfts else 0.0

            prefix_info = ""
            try:
                with urllib.request.urlopen(health_url, timeout=2) as hr:
                    hd = json.loads(hr.read())
                    prefix_info = f"`{hd.get('prefix_cached_pages', 0)}` pages (`{hd.get('prefix_reuse_pct', 0)}%` reused)"
            except Exception:
                prefix_info = "-"

            badge = "✅ **SELESAI**" if final else f"⚡ **RUNNING ({done_cnt}/{n_users} done, {stream_cnt} streaming)**"
            summary = (
                f"### {badge}\n\n"
                f"| Metric | Value |\n|---|---|\n"
                f"| **Concurrent Users / Shared Context** | `{n_users}` users · `{ctx_label}` |\n"
                f"| **Aggregate Throughput** | **`{agg_tps:.1f} tok/s`** |\n"
                f"| **Median Speed / User** | **`{med_tps:.1f} tok/s`** |\n"
                f"| **TTFT (p50 / p95)** | `{p50_ttft:.2f}s` / `{p95_ttft:.2f}s` |\n"
                f"| **Radix Prefix KV Cache** | {prefix_info} |\n"
                f"| **Total Tokens / Wall Time** | `{tot_toks:,} tok` in `{elapsed:.2f}s` |\n"
            )
            rows = [
                [
                    f"User #{s['id']}",
                    s["status"],
                    s["tokens"],
                    f"{s['tps']:.1f}" if s["tps"] > 0 else "-",
                    f"{s['ttft']:.2f}s" if s["ttft"] is not None else "-",
                    (s["err"] or s["text"][-120:].replace("\n", " ")),
                ]
                for s in snap
            ]
            return summary, rows

        while any(t.is_alive() for t in threads):
            yield format_snapshot(final=False)
            time.sleep(0.25)
        for t in threads:
            t.join()
        yield format_snapshot(final=True)

    return run_loadtest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model-id", default="wisp-qwen3-coder-30b-a3b")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    with gr.Blocks(title="⚡ WiSP Runtime — Multi-User Continuous Batching") as demo:
        gr.Markdown("# ⚡ WiSP Runtime — Qwen3-Coder-30B-A3B (Continuous Batching up to 40 Users)")
        with gr.Tabs():
            with gr.Tab("🚀 Multi-User Load Test (10 / 20 / 30 / 40 Users)"):
                gr.Markdown("Simulasikan **10, 20, 30, atau 40 user chat bersamaan** secara real-time lewat HTTP SSE streaming.")
                with gr.Row():
                    preset_users = gr.Radio(
                        choices=[5, 10, 20, 30, 40],
                        value=10,
                        label="Jumlah Concurrent Users",
                    )
                    ctx_radio = gr.Radio(
                        choices=["0 (Normal)", "8K Tools", "20K Tools", "40K Tools"],
                        value="0 (Normal)",
                        label="Shared System/Tools Context (Radix Prefix Cache)",
                    )
                with gr.Row():
                    lt_max_tok = gr.Slider(64, 512, value=128, step=32, label="Max Tokens / User")
                    lt_temp = gr.Slider(0.0, 1.0, value=0.6, step=0.1, label="Temperature")
                lt_prompt = gr.Textbox(
                    value="",
                    placeholder="(Opsional) Kosongkan untuk pakai 10 variasi prompt berbeda antar user, atau isi prompt sendiri...",
                    label="Custom Prompt (opsional)",
                )
                run_btn = gr.Button("🚀 Jalankan Load Test Concurrent Users!", variant="primary")
                lt_summary = gr.Markdown("Klik tombol di atas untuk mulai load test.")
                lt_table = gr.Dataframe(
                    headers=["User", "Status", "Tokens", "tok/s", "TTFT", "Live Output Preview"],
                    datatype=["str", "str", "number", "str", "str", "str"],
                    interactive=False,
                )
                run_btn.click(
                    fn=make_loadtest_fn(a.api, a.model_id),
                    inputs=[preset_users, ctx_radio, lt_max_tok, lt_temp, lt_prompt],
                    outputs=[lt_summary, lt_table],
                    concurrency_limit=8,
                )

            with gr.Tab("💬 1-on-1 Interactive Chat"):
                gr.ChatInterface(
                    fn=make_chat_fn(a.api, a.model_id),
                    additional_inputs=[
                        gr.Slider(64, 4096, value=1024, step=64, label="Max Tokens"),
                        gr.Slider(0.0, 1.2, value=0.6, step=0.05, label="Temperature"),
                        gr.Textbox(
                            value="You are Qwen3-Coder running on WiSP Runtime. Be helpful and concise.",
                            label="System Prompt",
                        ),
                    ],
                )

    demo.queue(default_concurrency_limit=64).launch(server_name="0.0.0.0", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
