"""Minimal trace review UI (Chapter 10): one trace at a time, hotkeys, failure-mode tags.

Run ``sevals review`` and open http://127.0.0.1:8765. Labels are appended to a
JSONL file (last label per trace wins), so it is safe to stop and resume.
Hotkeys: <- / -> navigate, p = pass, f = fail, d = defer (unsure), 1-9 = toggle
failure-mode tag, n = focus the note box, Esc = leave the note box.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..tracing import Trace


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                labels[d["trace_id"]] = d
    return labels


def _payload(
    traces: list[Trace],
    labels: dict[str, dict[str, Any]],
    modes: list[str],
    reasons: dict[str, str],
    title: str = "",
) -> str:
    items = []
    for t in traces:
        items.append(
            {
                "id": t.id,
                "query": t.query,
                "final": t.final_output,
                "transcript": t.render(),
                "meta": {k: v for k, v in t.metadata.items() if isinstance(v, str | int | float)},
                "reason": reasons.get(t.id, ""),
                "label": labels.get(t.id),
                "tools": [
                    {"name": s.name, "args": s.input.get("arguments", ""), "error": s.error}
                    for s in t.tool_spans()
                ],
            }
        )
    return json.dumps({"traces": items, "modes": modes, "title": title}, ensure_ascii=False)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Trace review</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1d232b}
header{display:flex;gap:16px;align-items:center;padding:10px 20px;background:#1d232b;color:#fff}
header b{font-size:15px} #prog{opacity:.8}
main{display:grid;grid-template-columns:2fr 1fr;gap:16px;padding:16px 20px}
.card{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:14px}
pre{white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;margin:0}
.final{font-size:15px;line-height:1.5;background:#eef6ff;border-radius:6px;padding:10px}
.meta span{display:inline-block;background:#eceff3;border-radius:4px;padding:2px 6px;margin:2px;font-size:12px}
.tag{display:block;margin:4px 0;padding:6px 8px;border:1px solid #ccd2d9;border-radius:6px;cursor:pointer;font-size:13px}
.tag.on{background:#ffe3e3;border-color:#d33}
.verdict button{font-size:15px;padding:8px 14px;margin-right:6px;border-radius:6px;border:1px solid #ccd2d9;cursor:pointer}
.pass.on{background:#d3f9d8;border-color:#2b8a3e}.fail.on{background:#ffe3e3;border-color:#d33}.defer.on{background:#fff3bf}
textarea{width:100%;min-height:70px;font:14px system-ui;box-sizing:border-box}
kbd{background:#eceff3;border-radius:3px;padding:0 4px;font-size:12px}
.err{color:#c92a2a}
</style></head><body>
<header><b>Trace review</b><span id="prog"></span><span id="tid"></span><span id="why"></span></header>
<div id="criterion" style="padding:8px 20px;background:#fff9db;font-size:14px;display:none"></div>
<main>
 <div>
  <div class="card"><div class="meta" id="meta"></div><h3>Final answer</h3><div class="final" id="final"></div></div>
  <div class="card" style="margin-top:12px"><h3>Full trace</h3><pre id="transcript"></pre></div>
 </div>
 <div>
  <div class="card verdict"><h3>Verdict</h3>
   <button class="pass" onclick="setV(true)">Pass <kbd>p</kbd></button>
   <button class="fail" onclick="setV(false)">Fail <kbd>f</kbd></button>
   <button class="defer" onclick="defer()">Defer <kbd>d</kbd></button>
   <h3>First failure (open code) <kbd>n</kbd></h3><textarea id="note" placeholder="short lowercase note on the FIRST thing that went wrong"></textarea>
   <h3>Failure modes <kbd>1-9</kbd></h3><div id="tags"></div>
   <p style="font-size:12px;opacity:.7"><kbd>&larr;</kbd>/<kbd>&rarr;</kbd> navigate &middot; labels save automatically</p>
  </div>
 </div>
</main>
<script>
let D=null,i=0,cur=null;
async function load(){D=await (await fetch('/api/data')).json();
 if(D.title){const c=document.getElementById('criterion');c.textContent='Criterion: '+D.title;c.style.display='block';}i=D.traces.findIndex(t=>!t.label);if(i<0)i=0;show();}
function show(){const t=D.traces[i];cur=t.label?{...t.label}:{trace_id:t.id,acceptable:null,open_code:'',failure_modes:[],deferred:false};
 document.getElementById('prog').textContent=`${i+1} / ${D.traces.length} (${D.traces.filter(x=>x.label).length} labelled)`;
 document.getElementById('tid').textContent=t.id;document.getElementById('why').textContent=t.reason?('queue: '+t.reason):'';
 document.getElementById('final').textContent=t.final;
 let tr=t.transcript;t.tools.filter(x=>x.error).forEach(x=>tr+=`\\n\\n[tool error] ${x.name}: ${x.error}`);
 document.getElementById('transcript').textContent=tr;
 document.getElementById('meta').innerHTML=Object.entries(t.meta).map(([k,v])=>`<span>${k}: ${v}</span>`).join('');
 document.getElementById('note').value=cur.open_code||'';render();}
function render(){document.querySelector('.pass').classList.toggle('on',cur.acceptable===true);
 document.querySelector('.fail').classList.toggle('on',cur.acceptable===false);document.querySelector('.defer').classList.toggle('on',!!cur.deferred);
 document.getElementById('tags').innerHTML=D.modes.map((m,k)=>`<span class="tag ${cur.failure_modes.includes(m)?'on':''}" onclick="tog(${k})">${k+1}. ${m}</span>`).join('');}
async function save(){cur.open_code=document.getElementById('note').value.trim();D.traces[i].label={...cur};
 await fetch('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cur)});render();}
function setV(v){cur.acceptable=v;cur.deferred=false;save();}
function defer(){cur.deferred=true;cur.acceptable=null;save();}
function tog(k){const m=D.modes[k];if(!m)return;cur.failure_modes=cur.failure_modes.includes(m)?cur.failure_modes.filter(x=>x!==m):[...cur.failure_modes,m];save();}
function go(d){save();i=Math.max(0,Math.min(D.traces.length-1,i+d));show();}
document.addEventListener('keydown',e=>{const n=document.getElementById('note');
 if(document.activeElement===n){if(e.key==='Escape'){n.blur();save();}return;}
 if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);else if(e.key==='p')setV(true);else if(e.key==='f')setV(false);
 else if(e.key==='d')defer();else if(e.key==='n'){e.preventDefault();n.focus();}else if(/^[1-9]$/.test(e.key))tog(+e.key-1);});
load();
</script></body></html>"""


def serve(
    traces: list[Trace],
    labels_path: Path,
    modes: list[str],
    reasons: dict[str, str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    title: str = "",
) -> None:
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: str, ctype: str) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/data":
                self._send(
                    200,
                    _payload(traces, load_labels(labels_path), modes, reasons or {}, title),
                    "application/json",
                )
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/label":
                self._send(404, "not found", "text/plain")
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if "trace_id" not in body:
                self._send(400, "trace_id required", "text/plain")
                return
            with labels_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, ensure_ascii=False) + "\n")
            self._send(200, "{}", "application/json")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Review UI on http://{host}:{port}  (Ctrl+C to stop; labels -> {labels_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
