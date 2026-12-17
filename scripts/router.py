"""WiSP Prefix-Aware Load Balancer & Auto-Scaling Router (SGLang Router / Consistent-Hashing style).

Features:
  - Prefix-Aware Consistent Hashing: hashes system prompt + tool definitions so concurrent users
    sharing a 40K tools context consistently hit the SAME warm GPU worker (maximizing Radix Prefix
    KV Cache hit rate!), with automatic spill-over to the least-loaded worker when busy.
  - Background Health & Load Poller: monitors each worker's /health (active_users, max_batch,
    free_kv_pages, prefix_cached_pages) and automatically routes around unhealthy nodes.
  - Dynamic Worker Pool API (0-downtime autoscaling):
      POST   /admin/workers  {"url": "http://gpu-3:8001"}
      DELETE /admin/workers  {"url": "http://gpu-3:8001"}
  - Aggregated Prometheus /metrics across the entire GPU fleet (ready for KEDA / Grafana).
  - Full OpenAI SSE streaming passthrough (/v1/chat/completions, /v1/models).

Usage:
  python scripts/router.py --workers http://127.0.0.1:8001,http://127.0.0.1:8002 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse


@dataclass
class WorkerState:
    url: str
    healthy: bool = False
    active_users: int = 0
    max_batch: int = 40
    free_kv_pages: int = 0
    prefix_cached_pages: int = 0
    prefix_reuse_pct: float = 0.0
    total_tokens: int = 0
    inflight: int = 0
    last_ok: float = 0.0

    @property
    def load_ratio(self) -> float:
        return (self.active_users + self.inflight) / max(1, self.max_batch)


class PrefixRouterState:
    def __init__(self, worker_urls: list[str], spillover_thresh: float = 0.85):
        self.workers: dict[str, WorkerState] = {
            u.rstrip("/"): WorkerState(url=u.rstrip("/")) for u in worker_urls if u.strip()
        }
        self.spillover_thresh = spillover_thresh
        self.client: httpx.AsyncClient | None = None
        self._poller_task: asyncio.Task | None = None
        self.routed_total = 0
        self.prefix_affinity_hits = 0

    def extract_prefix_key(self, body: dict) -> str:
        """Extract stable prefix fingerprint (system message + tools schema, or first message prefix)."""
        parts = []
        tools = body.get("tools")
        if tools:
            parts.append(json.dumps(tools, sort_keys=True)[:4096])
        msgs = body.get("messages") or []
        for m in msgs:
            role = m.get("role", "")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            if role in ("system", "developer"):
                parts.append(str(content)[:4096])
                break
        if not parts and msgs:
            c0 = msgs[0].get("content", "")
            if isinstance(c0, list):
                c0 = "".join(c.get("text", "") for c in c0 if isinstance(c, dict))
            parts.append(str(c0)[:512])
        raw = "||".join(parts)
        return hashlib.blake2b(raw.encode("utf-8", errors="ignore"), digest_size=8).hexdigest()

    def pick_worker(self, prefix_key: str) -> WorkerState:
        healthy = [w for w in self.workers.values() if w.healthy]
        if not healthy:
            # Fallback to any configured worker if initial health poll hasn't completed yet
            healthy = list(self.workers.values())
        if not healthy:
            raise HTTPException(status_code=503, detail="No WiSP backend workers registered")

        # Consistent hashing: pick highest hash(prefix_key + worker.url) as primary affinity target
        def ring_score(w: WorkerState) -> bytes:
            return hashlib.blake2b(f"{prefix_key}@{w.url}".encode(), digest_size=8).digest()

        primary = max(healthy, key=ring_score)
        self.routed_total += 1
        # Keep prefix locality if primary has capacity; otherwise spill over to least-loaded worker
        if primary.load_ratio < self.spillover_thresh:
            self.prefix_affinity_hits += 1
            return primary
        return min(healthy, key=lambda w: (w.load_ratio, -w.free_kv_pages))

    async def poll_once(self):
        assert self.client is not None
        async def _check(w: WorkerState):
            try:
                r = await self.client.get(f"{w.url}/health", timeout=2.0)
                if r.status_code == 200:
                    d = r.json()
                    w.healthy = True
                    w.active_users = int(d.get("active_users", 0))
                    w.max_batch = int(d.get("max_batch", 1))
                    w.free_kv_pages = int(d.get("free_kv_pages", 0))
                    w.prefix_cached_pages = int(d.get("prefix_cached_pages", 0))
                    w.prefix_reuse_pct = float(d.get("prefix_reuse_pct", 0.0))
                    w.total_tokens = int(d.get("total_tokens", 0))
                    w.last_ok = time.time()
                    return
            except Exception:
                pass
            w.healthy = False

        await asyncio.gather(*(_check(w) for w in list(self.workers.values())))

    async def _poll_loop(self):
        while True:
            await self.poll_once()
            await asyncio.sleep(1.0)


ROUTER: PrefixRouterState | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    assert ROUTER is not None
    ROUTER.client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0), limits=httpx.Limits(max_connections=512))
    await ROUTER.poll_once()
    ROUTER._poller_task = asyncio.create_task(ROUTER._poll_loop())
    yield
    if ROUTER._poller_task:
        ROUTER._poller_task.cancel()
    await ROUTER.client.aclose()


app = FastAPI(title="WiSP Prefix-Aware Load Balancer", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    ws = list(ROUTER.workers.values())
    healthy = [w for w in ws if w.healthy]
    return {
        "status": "ok" if healthy else "degraded",
        "workers_total": len(ws),
        "workers_healthy": len(healthy),
        "total_active_users": sum(w.active_users for w in healthy),
        "total_capacity": sum(w.max_batch for w in healthy),
        "prefix_cached_pages": sum(w.prefix_cached_pages for w in healthy),
        "prefix_reuse_pct": round(sum(w.prefix_reuse_pct for w in healthy) / max(1, len(healthy)), 1),
        "routed_total": ROUTER.routed_total,
        "prefix_affinity_pct": round(ROUTER.prefix_affinity_hits / max(1, ROUTER.routed_total) * 100.0, 1),
        "workers": [
            {
                "url": w.url,
                "healthy": w.healthy,
                "active_users": w.active_users,
                "max_batch": w.max_batch,
                "free_kv_pages": w.free_kv_pages,
                "prefix_cached_pages": w.prefix_cached_pages,
                "inflight": w.inflight,
            }
            for w in ws
        ],
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    ws = [w for w in ROUTER.workers.values() if w.healthy]
    tot_active = sum(w.active_users + w.inflight for w in ws)
    tot_cap = max(1, sum(w.max_batch for w in ws))
    tot_free = sum(w.free_kv_pages for w in ws)
    tot_cached = sum(w.prefix_cached_pages for w in ws)
    lines = [
        "# HELP wisp_cluster_workers_healthy Number of healthy GPU workers",
        "# TYPE wisp_cluster_workers_healthy gauge",
        f"wisp_cluster_workers_healthy {len(ws)}",
        "# HELP wisp_cluster_active_users Total active/inflight users across fleet",
        "# TYPE wisp_cluster_active_users gauge",
        f"wisp_cluster_active_users {tot_active}",
        "# HELP wisp_cluster_utilization Fleet batch utilization (trigger KEDA scale-up > 0.70)",
        "# TYPE wisp_cluster_utilization gauge",
        f"wisp_cluster_utilization {tot_active / tot_cap:.4f}",
        "# HELP wisp_cluster_free_kv_pages Total free KV pages across fleet",
        "# TYPE wisp_cluster_free_kv_pages gauge",
        f"wisp_cluster_free_kv_pages {tot_free}",
        "# HELP wisp_cluster_prefix_cached_pages Total cached prefix KV pages across fleet",
        "# TYPE wisp_cluster_prefix_cached_pages gauge",
        f"wisp_cluster_prefix_cached_pages {tot_cached}",
        "# HELP wisp_router_requests_total Total routed requests",
        "# TYPE wisp_router_requests_total counter",
        f"wisp_router_requests_total {ROUTER.routed_total}",
    ]
    return "\n".join(lines) + "\n"


@app.post("/admin/workers")
async def add_worker(request: Request):
    body = await request.json()
    url = str(body.get("url", "")).rstrip("/")
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Valid http(s) worker URL required")
    if url not in ROUTER.workers:
        ROUTER.workers[url] = WorkerState(url=url)
    await ROUTER.poll_once()
    return {"status": "added", "url": url, "healthy": ROUTER.workers[url].healthy}


@app.delete("/admin/workers")
async def remove_worker(request: Request):
    body = await request.json()
    url = str(body.get("url", "")).rstrip("/")
    removed = ROUTER.workers.pop(url, None)
    return {"status": "removed" if removed else "not_found", "url": url}


@app.get("/v1/models")
async def list_models():
    w = ROUTER.pick_worker("models")
    r = await ROUTER.client.get(f"{w.url}/v1/models")
    return JSONResponse(content=r.json(), status_code=r.status_code)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    prefix_key = ROUTER.extract_prefix_key(body)
    w = ROUTER.pick_worker(prefix_key)
    stream = bool(body.get("stream", False))
    w.inflight += 1

    if not stream:
        try:
            r = await ROUTER.client.post(f"{w.url}/v1/chat/completions", json=body)
            return JSONResponse(
                content=r.json(),
                status_code=r.status_code,
                headers={"X-WiSP-Worker": w.url, "X-WiSP-Prefix-Key": prefix_key},
            )
        finally:
            w.inflight = max(0, w.inflight - 1)

    async def stream_proxy():
        try:
            async with ROUTER.client.stream("POST", f"{w.url}/v1/chat/completions", json=body) as resp:
                async for chunk in resp.aiter_raw():
                    yield chunk
        finally:
            w.inflight = max(0, w.inflight - 1)

    return StreamingResponse(
        stream_proxy(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-WiSP-Worker": w.url,
            "X-WiSP-Prefix-Key": prefix_key,
        },
    )


def main():
    global ROUTER
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", required=True, help="Comma-separated WiSP worker URLs, e.g. http://127.0.0.1:8001,http://127.0.0.1:8002")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--spillover", type=float, default=0.85, help="Spill over to least-loaded worker when primary load_ratio >= spillover")
    a = ap.parse_args()

    urls = [u.strip() for u in a.workers.split(",") if u.strip()]
    ROUTER = PrefixRouterState(urls, spillover_thresh=a.spillover)
    print(f"[router] WiSP Prefix-Aware Load Balancer on http://{a.host}:{a.port}/v1 -> {urls}", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
