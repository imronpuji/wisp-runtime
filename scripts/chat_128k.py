"""Interactive 128K-Context Chat UI on 8 GB VRAM (SparsePagedKV + INT8 Non-Experts + Clock-3 + Prefetch + CAM-Hybrid).

Usage:
  WISP_MODEL=/content/data/Qwen3-30B-A3B WISP_STORES=/content/data/stores WISP_COMPILE=0 \
    python scripts/chat_128k.py --bits 4 --vram-gb 8 --max-ctx 131072 --port 8001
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
from wisp.int8_linear import quantize_nonexperts_int8
from wisp.kv_paged import SparsePagedDecoder, SparsePagedKV
from wisp.model import configure, nbytes_of

app = FastAPI()
LOCK = threading.Lock()
STATE = {
    "dec": None,
    "kv": None,
    "rt": None,
    "tok": None,
    "stop": set(),
    "slots": 0,
    "max_ctx": 131072,
    "bits": 4,
    "cached_ids": [],
    "messages": [],
}

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>WiSP Runtime — 128K Context Chat (8 GB VRAM, 30B MoE)</title>
<style>
  :root { --bg:#0b0f17; --card:#131a26; --border:#243044; --text:#e6edf3; --muted:#8b9bb4; --accent:#10b981; --user:#1d4ed8; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { padding:12px 20px; border-bottom:1px solid var(--border); background:var(--card); display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
  .title { font-weight:700; font-size:16px; display:flex; align-items:center; gap:8px; }
  .pill { font-size:11px; padding:3px 8px; border-radius:999px; background:#0c241d; color:#6ee7b7; border:1px solid #14532d; font-weight:600; }
  .meta { font-size:12px; color:var(--muted); display:flex; gap:14px; align-items:center; flex-wrap:wrap; }
  #chat { flex:1; overflow-y:auto; padding:18px; max-width:920px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .msg { padding:12px 15px; border-radius:12px; line-height:1.58; font-size:14.5px; white-space:pre-wrap; word-wrap:break-word; max-width:88%; }
  .msg.user { align-self:flex-end; background:#1e3a5f; border:1px solid #2b4f81; }
  .msg.bot { align-self:flex-start; background:var(--card); border:1px solid var(--border); width:88%; }
  .mstats { font-size:11.5px; color:var(--muted); margin-top:8px; padding-top:6px; border-top:1px solid #1e293b; font-variant-numeric:tabular-nums; }
  footer { border-top:1px solid var(--border); background:var(--card); padding:12px 18px; }
  .fwrap { max-width:920px; margin:0 auto; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; background:#0b101a; color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:14px; resize:none; min-height:46px; max-height:180px; }
  button { background:var(--accent); color:#042f2e; border:0; border-radius:9px; padding:10px 16px; font-weight:700; cursor:pointer; font-size:14px; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  button.sec { background:#1e293b; color:#cbd5e1; font-weight:600; padding:6px 12px; font-size:12px; }
  input[type=number] { background:#0b101a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 7px; font-size:12px; width:64px; }
</style>
</head>
<body>
<header>
  <div class="title">WiSP Runtime Chat <span class="pill">Qwen3-30B-A3B · 128K Context · 8 GB VRAM</span></div>
  <div class="meta">
    <span id="ctxInfo">Context: 0 / 131,072</span>
    <label>Max new <input id="maxTok" type="number" value="256" min="16" max="2048"/></label>
    <label>Temp <input id="temp" type="number" value="0.7" min="0" max="1.5" step="0.1"/></label>
    <button class="sec" onclick="resetChat()">New Chat</button>
  </div>
</header>

<div id="chat">
  <div class="msg bot">Halo! Saya Qwen3-30B-A3B (4-bit experts + INT8 non-experts + 128K SparsePagedKV) berjalan di limit **8 GB VRAM**. Silakan chat biasa atau tempel teks panjang untuk tes recall!</div>
</div>

<footer>
  <div class="fwrap">
    <textarea id="input" rows="2" placeholder="Ketik pesan... (Enter untuk kirim, Shift+Enter baris baru)"></textarea>
    <button id="sendBtn" onclick="send()">Kirim</button>
  </div>
</footer>

<script>
const chat = document.getElementById('chat');
const inp = document.getElementById('input');
inp.addEventListener('keydown', e => {
  if(e.key === 'Enter' && !e.shiftKey){ e.preventDefault(); send(); }
});

async function resetChat(){
  await fetch('/reset', {method:'POST'});
  chat.innerHTML = '<div class="msg bot">Percakapan di-reset. KV cache 128K sudah dikosongkan — silakan mulai chat baru!</div>';
  document.getElementById('ctxInfo').textContent = 'Context: 0 / 131,072';
}

async function send(){
  const text = inp.value.trim();
  if(!text) return;
  const btn = document.getElementById('sendBtn');
  btn.disabled = true;
  inp.value = '';

  const udiv = document.createElement('div');
  udiv.className = 'msg user';
  udiv.textContent = text;
  chat.appendChild(udiv);

  const bdiv = document.createElement('div');
  bdiv.className = 'msg bot';
  const btxt = document.createElement('div');
  const bstat = document.createElement('div');
  bstat.className = 'mstats';
  bstat.textContent = 'Prefilling...';
  bdiv.appendChild(btxt);
  bdiv.appendChild(bstat);
  chat.appendChild(bdiv);
  chat.scrollTop = chat.scrollHeight;

  try {
    const resp = await fetch('/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        message: text,
        max_new: parseInt(document.getElementById('maxTok').value || '256', 10),
        temp: parseFloat(document.getElementById('temp').value || '0.7')
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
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
          bstat.textContent = ev.msg;
        } else if(ev.type === 'tok'){
          btxt.textContent += ev.text;
          bstat.textContent = `${ev.tps.toFixed(1)} tok/s · ExpHit ${(ev.ehit*100).toFixed(1)}% · KVHit ${(ev.khit*100).toFixed(1)}% · ${ev.n} tok`;
          chat.scrollTop = chat.scrollHeight;
        } else if(ev.type === 'done'){
          bstat.textContent = `${ev.n} tok · ${ev.tps.toFixed(2)} tok/s · prefill ${ev.new_tok} new (${ev.reused} reused) ${ev.prefill_s.toFixed(1)}s · ExpHit ${(ev.ehit*100).toFixed(1)}% · KVHit ${(ev.khit*100).toFixed(1)}%`;
          document.getElementById('ctxInfo').textContent = `Context: ${ev.ctx.toLocaleString()} / ${ev.max_ctx.toLocaleString()}`;
        }
      }
    }
  } catch(e){
    bstat.textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
    inp.focus();
  }
}
</script>
</body>
</html>
"""


class ChatReq(BaseModel):
    message: str
    max_new: int = 256
    temp: float = 0.7


def sample(logits, temp, top_k=40):
    if temp <= 0:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / temp, -1)
    top, idx = p.topk(top_k, -1)
    return idx.gather(-1, torch.multinomial(top / top.sum(-1, keepdim=True), 1)).squeeze(-1)


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML.replace("8 GB VRAM", f"{STATE.get('vram_gb', 8):g} GB VRAM")


@app.post("/reset")
def reset():
    with LOCK:
        STATE["kv"].clear()
        STATE["cached_ids"] = []
        STATE["messages"] = []
    return {"ok": True}


@app.post("/chat")
def chat_ep(req: ChatReq):
    q: queue.Queue = queue.Queue()

    def worker():
        try:
            with LOCK:
                dec, kv, rt, tok, stop = STATE["dec"], STATE["kv"], STATE["rt"], STATE["tok"], STATE["stop"]
                STATE["messages"].append({"role": "user", "content": req.message})
                text = tok.apply_chat_template(
                    STATE["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                max_new = max(1, min(req.max_new, 2048))
                ids = tok(text).input_ids[-(STATE["max_ctx"] - max_new - 16) :]
                cached = STATE["cached_ids"]
                reuse = 0
                while reuse < min(len(ids), len(cached)) and ids[reuse] == cached[reuse]:
                    reuse += 1
                reuse = min(reuse, len(ids) - 1)
                if reuse == 0 and kv.pos > 0:
                    kv.clear()
                new_ids = ids[reuse:]
                q.put({"type": "status", "msg": f"Prefilling {len(new_ids)} new tokens ({reuse} reused)..."})
                with torch.no_grad():
                    t_pre0 = time.perf_counter()
                    logits = dec.prefill(torch.tensor(new_ids, dtype=torch.long), start=reuse, chunk=512)
                    nxt = sample(logits, req.temp)
                    torch.cuda.synchronize()
                    prefill_s = time.perf_counter() - t_pre0

                    kv.reset_stats()
                    ap = runner.snap(rt)
                    t0 = time.perf_counter()
                    out_ids = []
                    shown = ""
                    n = 0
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
                        eh, em = cur["hits"] - ap["hits"], cur["misses"] - ap["misses"]
                        kh, km = kv.stats["kv_hits"], kv.stats["kv_misses"]
                        if delta or n % 4 == 0:
                            q.put(
                                {
                                    "type": "tok",
                                    "text": delta,
                                    "n": n,
                                    "tps": n / dt,
                                    "ehit": eh / max(1, eh + em),
                                    "khit": kh / max(1, kh + km),
                                }
                            )
                    torch.cuda.synchronize()
                    dt = max(time.perf_counter() - t0, 1e-6)
                    end = runner.snap(rt)
                    eh, em = end["hits"] - ap["hits"], end["misses"] - ap["misses"]
                    kh, km = kv.stats["kv_hits"], kv.stats["kv_misses"]
                    reply = tok.decode(out_ids, skip_special_tokens=True)
                    STATE["messages"].append({"role": "assistant", "content": reply})
                    STATE["cached_ids"] = ids + out_ids
                    q.put(
                        {
                            "type": "done",
                            "n": n,
                            "tps": n / dt,
                            "new_tok": len(new_ids),
                            "reused": reuse,
                            "prefill_s": prefill_s,
                            "ehit": eh / max(1, eh + em),
                            "khit": kh / max(1, kh + km),
                            "ctx": kv.pos,
                            "max_ctx": STATE["max_ctx"],
                        }
                    )
        except Exception as e:
            traceback.print_exc()
            q.put({"type": "status", "msg": f"Error: {type(e).__name__}: {str(e)[:140]}"})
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
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()

    model, cfg, rt, tok = runner.setup(a.model_dir, a.bits, cpu_threads=12)
    quantize_nonexperts_int8(model)
    nonexp = nbytes_of(model)
    kv = SparsePagedKV(
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
        max_tokens=a.max_ctx,
        page_size=64,
        gpu_pages=96,
        top_k_pages=48,
        sink_pages=2,
        recent_pages=8,
        device="cuda",
        pin=True,
    )
    GIB = 2**30
    free_exp = a.vram_gb * GIB - nonexp - kv.gpu_bytes - 1.35 * GIB
    slots = max(0, min(int(free_exp // rt.store.nbytes), rt.store.L * rt.store.E))
    print(
        f"[chat128k] vram={a.vram_gb}GB | bits={a.bits} | max_ctx={a.max_ctx:,} | "
        f"kv_gpu={kv.gpu_bytes/GIB:.2f}GiB | expert_slots={slots}",
        flush=True,
    )
    configure(rt, slots, "clock", "transfer", prefetch=True, vram_cap_gb=a.vram_gb)
    dec = SparsePagedDecoder(model, rt, kv, use_graph=True, rescore_every=8, miss_skip_thresh=0.10, sub_ratio=0.65)
    # Warm Triton kernels + capture CUDA graphs once on startup
    dummy = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    nxt = dec.prefill(dummy, start=0).argmax(-1)
    nxt = dec.next(nxt).argmax(-1)  # rescore step
    dec.next(nxt)  # triggers CUDA graph capture!
    kv.clear()
    torch.cuda.synchronize()

    STATE["dec"] = dec
    STATE["kv"] = kv
    STATE["rt"] = rt
    STATE["tok"] = tok
    STATE["stop"] = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    STATE["slots"] = slots
    STATE["max_ctx"] = a.max_ctx
    STATE["bits"] = a.bits
    STATE["vram_gb"] = a.vram_gb
    print(f"[chat128k] ready on http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
