"""Interactive Before vs After WiSP Runtime Demo (FastAPI + SSE streaming).
Compare Baseline (Before) vs Clock-3 + Prefetch + CAM-Hybrid (After) on 8 GB VRAM live!

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores WISP_COMPILE=0 \
    python scripts/demo_arena.py --port 8000
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("WISP_FUSED", "2")

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from wisp import runner
from wisp.budget import plan_slots
from wisp.graphdec import GraphDecoder
from wisp.model import configure, nbytes_of

app = FastAPI()
LOCK = threading.Lock()
STATE = {
    "model": None,
    "cfg": None,
    "rt": None,
    "tok": None,
    "nonexp": 0,
    "vram_gb": 8.0,
    "stop": set(),
    "mode": None,
    "dec": None,
    "slots": 0,
}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>WiSP Runtime — Before vs After (8 GB VRAM, 30B MoE)</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#243044; --text:#e6edf3; --muted:#8b9bb4; --before:#f59e0b; --after:#10b981; --accent:#3b82f6; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1180px; margin:0 auto; padding:20px; }
  h1 { margin:0 0 6px; font-size:22px; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; background:#1d283a; color:#93c5fd; font-weight:600; }
  .sub { color:var(--muted); font-size:14px; margin-bottom:16px; }
  .bar { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:16px; }
  textarea { width:100%; background:#0b101a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:14px; resize:vertical; min-height:66px; }
  .controls { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:9px 16px; font-weight:600; cursor:pointer; font-size:14px; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  button.sec { background:#1e293b; color:#cbd5e1; font-weight:500; padding:6px 11px; font-size:12px; }
  button.sec:hover { background:#2a3950; }
  select, input[type=number] { background:#0b101a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:13px; }
  label { font-size:13px; color:var(--muted); display:flex; align-items:center; gap:6px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:860px) { .grid { grid-template-columns:1fr; } }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; display:flex; flex-direction:column; min-height:360px; }
  .panel.before { border-top:3px solid var(--before); }
  .panel.after { border-top:3px solid var(--after); }
  .phead { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:6px; gap:8px; }
  .ptitle { font-weight:700; font-size:15px; }
  .before .ptitle { color:var(--before); }
  .after .ptitle { color:var(--after); }
  .pdesc { font-size:12px; color:var(--muted); margin-bottom:10px; }
  .stats { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-bottom:12px; }
  .stat { background:#0b101a; border:1px solid var(--border); border-radius:8px; padding:7px 9px; }
  .stat .k { font-size:11px; color:var(--muted); }
  .stat .v { font-size:15px; font-weight:700; margin-top:2px; font-variant-numeric:tabular-nums; }
  .out { flex:1; background:#0b101a; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:14px; line-height:1.55; white-space:pre-wrap; overflow-y:auto; max-height:460px; }
  .banner { margin-top:14px; background:#0c241d; border:1px solid #14532d; color:#6ee7b7; border-radius:10px; padding:11px 14px; font-size:14px; font-weight:600; display:none; }
  .status { font-size:12px; color:var(--muted); margin-left:auto; }
</style>
</head>
<body>
<div class="wrap">
  <h1>WiSP Runtime — Before vs After <span class="pill">Qwen3-30B-A3B · 4-bit · 8 GB VRAM cap</span></h1>
  <div class="sub">Live comparison on A100 (12.3 GB/s PCIe, capped to 8 GB VRAM). Watch decode tok/s, cache hit rate, and output quality side-by-side.</div>

  <div class="bar">
    <textarea id="prompt" placeholder="Ask anything...">Explain how Mixture-of-Experts offloading works on an 8 GB GPU in 4 clear bullet points.</textarea>
    <div class="controls">
      <button id="runBtn" onclick="runCompare()">Run Before → After</button>
      <label>Mode
        <select id="mode">
          <option value="both" selected>Before → After (Compare)</option>
          <option value="after">After only (Fastest)</option>
          <option value="before">Before only (Baseline)</option>
        </select>
      </label>
      <label>Max tokens <input id="maxTok" type="number" value="128" min="16" max="512" style="width:74px"/></label>
      <label>Temp <input id="temp" type="number" value="0.0" min="0" max="1.5" step="0.1" style="width:66px"/></label>
      <span class="status" id="status">Ready</span>
    </div>
    <div class="controls" style="margin-top:8px">
      <span style="font-size:12px;color:var(--muted)">Examples:</span>
      <button class="sec" onclick="setEx('Explain how Mixture-of-Experts offloading works on an 8 GB GPU in 4 clear bullet points.')">MoE Offloading</button>
      <button class="sec" onclick="setEx('Write a clean Python function to implement an O(1) LRU cache with a short example.')">Python Code</button>
      <button class="sec" onclick="setEx('Jelaskan secara singkat kenapa model AI besar susah dijalankan di GPU 8 GB dan bagaimana solusi paging expert membantunya.')">Bahasa Indonesia</button>
    </div>
  </div>

  <div class="grid">
    <div class="panel before">
      <div class="phead"><div class="ptitle">BEFORE — Baseline CUDA Graph</div><span id="b_state" style="font-size:12px;color:var(--muted)">Idle</span></div>
      <div class="pdesc">Fixed KV (590 slots) · LRU · No prefetch · Exact top-8 routing</div>
      <div class="stats">
        <div class="stat"><div class="k">Speed</div><div class="v" id="b_tps">—</div></div>
        <div class="stat"><div class="k">Hit Rate</div><div class="v" id="b_hit">—</div></div>
        <div class="stat"><div class="k">H2D / tok</div><div class="v" id="b_h2d">—</div></div>
        <div class="stat"><div class="k">Miss / tok</div><div class="v" id="b_miss">—</div></div>
      </div>
      <div class="out" id="b_out"></div>
    </div>

    <div class="panel after">
      <div class="phead"><div class="ptitle">AFTER — Clock-3 + Prefetch + CAM-Hybrid</div><span id="a_state" style="font-size:12px;color:var(--muted)">Idle</span></div>
      <div class="pdesc">Adaptive KV (1,402 slots) · Clock-3 · Speculative prefetch · CAM-Hybrid(0.65, 0.10) · Early-exit Triton GQA</div>
      <div class="stats">
        <div class="stat"><div class="k">Speed</div><div class="v" id="a_tps">—</div></div>
        <div class="stat"><div class="k">Hit Rate</div><div class="v" id="a_hit">—</div></div>
        <div class="stat"><div class="k">H2D / tok</div><div class="v" id="a_h2d">—</div></div>
        <div class="stat"><div class="k">Miss / tok</div><div class="v" id="a_miss">—</div></div>
      </div>
      <div class="out" id="a_out"></div>
    </div>
  </div>

  <div class="banner" id="banner"></div>
</div>

<script>
function setEx(t){ document.getElementById('prompt').value = t; }
function resetPanel(p){
  document.getElementById(p+'_out').textContent = '';
  document.getElementById(p+'_tps').textContent = '—';
  document.getElementById(p+'_hit').textContent = '—';
  document.getElementById(p+'_h2d').textContent = '—';
  document.getElementById(p+'_miss').textContent = '—';
  document.getElementById(p+'_state').textContent = 'Idle';
}
async function runOne(which, prompt, maxTok, temp){
  const p = which === 'before' ? 'b' : 'a';
  document.getElementById(p+'_state').textContent = 'Preparing GPU & capturing graph...';
  const resp = await fetch('/stream', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({mode: which, prompt, max_new: maxTok, temp})
  });
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '', finalStats = null;
  while(true){
    const {value, done} = await reader.read();
    if(done) break;
    buf += dec.decode(value, {stream:true});
    const parts = buf.split('\n\n');
    buf = parts.pop();
    for(const part of parts){
      if(!part.startsWith('data: ')) continue;
      const ev = JSON.parse(part.slice(6));
      if(ev.type === 'status'){
        document.getElementById(p+'_state').textContent = ev.msg;
      } else if(ev.type === 'tok'){
        document.getElementById(p+'_out').textContent += ev.text;
        document.getElementById(p+'_tps').textContent = ev.tps.toFixed(1) + ' tok/s';
        document.getElementById(p+'_hit').textContent = (ev.hit*100).toFixed(1) + '%';
        document.getElementById(p+'_h2d').textContent = ev.h2d.toFixed(0) + ' MB';
        document.getElementById(p+'_miss').textContent = ev.miss.toFixed(1);
        document.getElementById(p+'_state').textContent = `Generating (${ev.n} tok)...`;
      } else if(ev.type === 'done'){
        finalStats = ev;
        document.getElementById(p+'_tps').textContent = ev.tps.toFixed(2) + ' tok/s';
        document.getElementById(p+'_hit').textContent = (ev.hit*100).toFixed(1) + '%';
        document.getElementById(p+'_h2d').textContent = ev.h2d.toFixed(1) + ' MB';
        document.getElementById(p+'_miss').textContent = ev.miss.toFixed(1);
        let extra = ev.sub !== undefined && (ev.sub > 0 || ev.skip > 0) ? ` · sub ${ev.sub.toFixed(1)}/t · skip ${ev.skip.toFixed(1)}/t` : '';
        document.getElementById(p+'_state').textContent = `Done (${ev.n} tok, ${ev.slots} slots${extra})`;
      }
    }
  }
  return finalStats;
}
async function runCompare(){
  const btn = document.getElementById('runBtn');
  const prompt = document.getElementById('prompt').value.trim();
  if(!prompt) return;
  const mode = document.getElementById('mode').value;
  const maxTok = parseInt(document.getElementById('maxTok').value || '128', 10);
  const temp = parseFloat(document.getElementById('temp').value || '0.0');
  btn.disabled = true;
  document.getElementById('banner').style.display = 'none';
  if(mode === 'both' || mode === 'before') resetPanel('b');
  if(mode === 'both' || mode === 'after') resetPanel('a');
  document.getElementById('status').textContent = 'Running...';
  try {
    let bRes = null, aRes = null;
    if(mode === 'both' || mode === 'before'){
      bRes = await runOne('before', prompt, maxTok, temp);
    }
    if(mode === 'both' || mode === 'after'){
      aRes = await runOne('after', prompt, maxTok, temp);
    }
    if(bRes && aRes && bRes.tps > 0){
      const sp = aRes.tps / bRes.tps;
      const b = document.getElementById('banner');
      b.textContent = `Result: AFTER is ${sp.toFixed(2)}× faster (${bRes.tps.toFixed(2)} → ${aRes.tps.toFixed(2)} tok/s) · Hit rate ${(bRes.hit*100).toFixed(1)}% → ${(aRes.hit*100).toFixed(1)}% · Demand misses ${bRes.miss.toFixed(1)} → ${aRes.miss.toFixed(1)} / tok`;
      b.style.display = 'block';
    }
    document.getElementById('status').textContent = 'Done';
  } catch(e) {
    document.getElementById('status').textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


class Req(BaseModel):
    mode: str = "after"
    prompt: str
    max_new: int = 128
    temp: float = 0.0


def sample(logits, temp, top_k=40):
    if temp <= 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temp, -1)
    top, idx = p.topk(top_k, -1)
    return idx.gather(-1, torch.multinomial(top / top.sum(-1, keepdim=True), 1)).squeeze(-1)


def ensure_mode(mode: str):
    if STATE["mode"] == mode and STATE["dec"] is not None:
        return STATE["dec"], STATE["slots"]
    if STATE["dec"] is not None:
        del STATE["dec"]
        STATE["dec"] = None
        torch.cuda.empty_cache()
    model, cfg, rt, nonexp, vram_gb = STATE["model"], STATE["cfg"], STATE["rt"], STATE["nonexp"], STATE["vram_gb"]
    if mode == "before":
        # Baseline: fixed KV (590 slots), LRU, no prefetch, exact routing
        slots = plan_slots(vram_gb, nonexp, rt.store, cfg, 1024, kv_mode="fixed")["slots"]
        configure(rt, slots, "lru", "transfer", prefetch=False, vram_cap_gb=vram_gb)
        dec = GraphDecoder(model, rt, tmax=2048, use_graph=True)
    else:
        # After: adaptive KV (1,402 slots), Clock-3, speculative prefetch, CAM-Hybrid(0.65, 0.10)
        slots = plan_slots(vram_gb, nonexp, rt.store, cfg, 1024, kv_mode="adaptive", misc_gib=1.4)["slots"]
        configure(rt, slots, "clock", "transfer", prefetch=True, vram_cap_gb=vram_gb)
        dec = GraphDecoder(model, rt, tmax=2048, use_graph=True, miss_skip_thresh=0.10, sub_ratio=0.65)
    # Warm capture once on a tiny 8-token dummy so the first user prompt is instant
    dummy = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    nxt = dec.prefill(dummy, start=0).argmax(-1)
    for _ in range(4):
        nxt = dec.next(nxt).argmax(-1)
    torch.cuda.synchronize()
    STATE["mode"] = mode
    STATE["dec"] = dec
    STATE["slots"] = slots
    return dec, slots


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.post("/stream")
def stream(req: Req):
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            with LOCK:
                q.put({"type": "status", "msg": f"Configuring {req.mode} mode..."})
                dec, slots = ensure_mode(req.mode)
                tok, rt, stop = STATE["tok"], STATE["rt"], STATE["stop"]
                msgs = [{"role": "user", "content": req.prompt}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tok(text).input_ids[-1500:]
                q.put({"type": "status", "msg": f"Prefilling {len(ids)} tokens..."})
                with torch.no_grad():
                    nxt = sample(dec.prefill(torch.tensor(ids, dtype=torch.long), start=0), req.temp)
                    torch.cuda.synchronize()
                    ap = runner.snap(rt)
                    t0 = time.perf_counter()
                    out_ids = []
                    shown = ""
                    n = 0
                    max_new = max(1, min(req.max_new, 512))
                    for step in range(max_new):
                        tid = nxt.item()
                        if tid in stop:
                            break
                        out_ids.append(tid)
                        n += 1
                        s = tok.decode(out_ids, skip_special_tokens=True)
                        delta = ""
                        if not s.endswith("\ufffd"):
                            delta = s[len(shown) :]
                            shown = s
                        if step < max_new - 1:
                            nxt = sample(dec.next(nxt), req.temp)
                        dt = max(time.perf_counter() - t0, 1e-6)
                        cur = runner.snap(rt)
                        hits = cur["hits"] - ap["hits"]
                        misses = cur["misses"] - ap["misses"]
                        h2d = (cur["bytes"] - ap["bytes"]) / 2**20
                        if delta or n % 4 == 0:
                            q.put(
                                {
                                    "type": "tok",
                                    "text": delta,
                                    "n": n,
                                    "tps": n / dt,
                                    "hit": hits / max(1, hits + misses),
                                    "h2d": h2d / max(1, n),
                                    "miss": misses / max(1, n),
                                }
                            )
                    torch.cuda.synchronize()
                    dt = max(time.perf_counter() - t0, 1e-6)
                    end = runner.snap(rt)
                    hits = end["hits"] - ap["hits"]
                    misses = end["misses"] - ap["misses"]
                    h2d = (end["bytes"] - ap["bytes"]) / 2**20
                    skip = (end.get("skipped_misses", 0) - ap.get("skipped_misses", 0)) / max(1, n)
                    sub = (end.get("sub_misses", 0) - ap.get("sub_misses", 0)) / max(1, n)
                    q.put(
                        {
                            "type": "done",
                            "n": n,
                            "tps": n / dt,
                            "hit": hits / max(1, hits + misses),
                            "h2d": h2d / max(1, n),
                            "miss": misses / max(1, n),
                            "skip": skip,
                            "sub": sub,
                            "slots": slots,
                        }
                    )
        except Exception as e:
            traceback.print_exc()
            q.put({"type": "status", "msg": f"Error: {type(e).__name__}: {str(e)[:120]}"})
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen():
        while True:
            ev = q.get()
            if ev is None:
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("WISP_MODEL", "/content/data/Qwen3-30B-A3B"))
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--vram-gb", type=float, default=8.0)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    STATE["model"] = model
    STATE["cfg"] = cfg
    STATE["rt"] = rt
    STATE["tok"] = tok
    STATE["nonexp"] = nbytes_of(model)
    STATE["vram_gb"] = a.vram_gb
    STATE["stop"] = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    # Pre-warm "after" mode so the server is ready immediately
    print("[demo] warming initial CUDA graph ...", flush=True)
    ensure_mode("after")
    print(f"[demo] ready on http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
