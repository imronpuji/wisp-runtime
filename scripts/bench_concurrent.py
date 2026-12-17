"""Concurrent multi-user HTTP SSE load tester for WiSP Runtime (1 / 5 / 10 / 20 concurrent users).

Usage:
  python scripts/bench_concurrent.py --url http://127.0.0.1:8001/v1 --users 1,5,10,20 --max-tokens 128
"""

import argparse
import asyncio
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


PROMPTS = [
    "Write a concise Python implementation of a thread-safe LRU cache with O(1) get and put.",
    "Explain how PostgreSQL MVCC works and why VACUUM is necessary.",
    "Build a responsive HTML hero section with Tailwind CSS for a coffee shop.",
    "Compare TCP congestion control algorithms: Cubic vs BBR.",
    "Write a fast binary search function in Rust with unit tests.",
    "Explain the difference between async/await and threads in Python.",
    "Write a SQL query to find the top 3 highest-paid employees per department.",
    "Describe how CUDA graphs eliminate CPU kernel launch overhead.",
    "Write a bash script to monitor disk usage and print warnings above 80%.",
    "Explain how FlashAttention reduces HBM memory reads during attention.",
]


def one_user(url: str, prompt: str, max_tokens: int, model: str):
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    tf = None
    n_tok = 0
    acc = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ch = json.loads(line[5:].strip()).get("choices") or []
            if not ch:
                continue
            txt = (ch[0].get("delta") or {}).get("content") or ""
            if txt:
                if tf is None:
                    tf = time.perf_counter()
                n_tok += 1
                acc.append(txt)
    t1 = time.perf_counter()
    ttft = (tf - t0) if tf is not None else (t1 - t0)
    gen_dt = max(1e-4, (t1 - tf) if tf is not None else (t1 - t0))
    return dict(tokens=n_tok, ttft=ttft, total_dt=t1 - t0, tok_s=max(1, n_tok - 1) / gen_dt, text="".join(acc)[:120])


def run_level(url: str, n_users: int, max_tokens: int, model: str):
    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [
            ex.submit(one_user, url, PROMPTS[i % len(PROMPTS)], max_tokens, model)
            for i in range(n_users)
        ]
        results = [f.result() for f in futs]
    t_wall = time.perf_counter() - t_wall0
    tot_toks = sum(r["tokens"] for r in results)
    agg_tps = tot_toks / max(1e-4, t_wall)
    med_user_tps = statistics.median(r["tok_s"] for r in results)
    p50_ttft = statistics.median(r["ttft"] for r in results)
    p95_ttft = sorted(r["ttft"] for r in results)[int(0.95 * (n_users - 1))]
    print(
        f"Users={n_users:2d} | Total={agg_tps:6.1f} tok/s | Per-User={med_user_tps:5.1f} tok/s | "
        f"TTFT p50={p50_ttft:4.2f}s p95={p95_ttft:4.2f}s | Wall={t_wall:5.2f}s | Toks={tot_toks}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--users", default="1,5,10,20")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--model", default="wisp-qwen3-coder-30b-a3b")
    a = ap.parse_args()

    print(f"=== WiSP Concurrent Load Test ({a.url}, max_tokens={a.max_tokens}) ===", flush=True)
    for u in [int(x) for x in a.users.split(",")]:
        run_level(a.url, u, a.max_tokens, a.model)


if __name__ == "__main__":
    main()
