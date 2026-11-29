"""Small web front end (standard library only), for Render or any container host.

    GET  /                 results dashboard (results/report.html)
    GET  /assistant        ask the scheduling assistant in a browser
    GET  /api/ask?q=...    the assistant as JSON
    GET  /api/health       health check (no password)

If APP_PASSWORD is set, every page except /api/health asks for it
(HTTP Basic auth, any user name).

    PORT=8000 python -m opcsim.webapp
"""
from __future__ import annotations

import base64
import hmac
import html
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .assistant import TOOLS, _zh, demo_state, render, route
from .demand import history
from .runtime_model import RuntimeModel

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "results" / "report.html"
MAX_Q = 300

_state = None
_lock = threading.Lock()      # one simulation at a time: the free instance has a single small CPU
_init_lock = threading.Lock()


def state():
    """Build the demo farm state once. The runtime model is trained at start-up (a few seconds)
    rather than unpickled, so it never depends on the scikit-learn version it was saved with."""
    global _state
    with _init_lock:
        if _state is not None:
            return _state
        model = RuntimeModel.fit(history(3000, seed=101))
        # EDF keeps answers fast on a small instance; the MILP look-ahead takes minutes there
        _state = demo_state(model, scheduler=os.environ.get("ASSISTANT_SCHEDULER", "EDF"))
        return _state


def answer(question: str) -> dict:
    tool, args = route(question)
    if tool == "recommend_licenses":
        args.setdefault("n_scenarios", 6)
    t0 = time.perf_counter()
    with _lock:
        out = TOOLS[tool](state(), **args)
    return {"question": question, "tool": tool, "args": args,
            "answer": render(tool, out, _zh(question)), "seconds": round(time.perf_counter() - t0, 2)}


NAV = ('<div style="font:14px -apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:1080px;margin:16px auto 0;'
       'padding:0 20px"><a href="/">Results dashboard</a> · <a href="/assistant">Scheduling assistant</a></div>')

ASSISTANT_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OPC scheduling assistant</title>
<style>body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;max-width:860px;
margin:0 auto;padding:0 20px 40px;line-height:1.5}h1{font-size:22px;margin-top:24px}
form{display:flex;gap:8px;margin:16px 0}input{flex:1;font-size:15px;padding:8px 10px;border:1px solid #ccc;
border-radius:6px}button{font-size:15px;padding:8px 16px;border:0;border-radius:6px;background:#257de0;color:#fff;
cursor:pointer}button:disabled{background:#9cbfe9}pre{background:#f6f6f6;border-radius:8px;padding:14px;
white-space:pre-wrap;font-size:13px;min-height:2em}.ex a{margin-right:14px;font-size:14px}.note{color:#666;
font-size:13px}</style></head><body>__NAV__
<h1>OPC scheduling assistant</h1>
<p class="note">Synthetic farm: the queue on day 20 08:00 of a simulated month, 3,800 licenses, EDF scheduling.
Answers come from Monte Carlo runs of the simulator. The 30-day license look-ahead takes up to a minute.</p>
<form id="f"><input id="q" maxlength="300" placeholder="明天 L28 的 T/O 會不會 delay？" autofocus>
<button id="b">Ask</button></form>
<div class="ex">Try:
<a href="#">明天 L28 的 T/O 會不會 delay？</a><a href="#">目前排程狀態</a>
<a href="#">未來 30 天 License 要加幾顆？</a><a href="#">Will any L22 tape-out be late?</a></div>
<pre id="out"></pre>
<script>
const f=document.getElementById('f'),q=document.getElementById('q'),b=document.getElementById('b'),
out=document.getElementById('out');
async function ask(text){b.disabled=true;out.textContent='Running the simulator…';
 try{const r=await fetch('/api/ask?q='+encodeURIComponent(text));const d=await r.json();
  out.textContent=d.error?('Error: '+d.error):(d.answer+'\\n\\n('+d.tool+', '+d.seconds+' s)');}
 catch(e){out.textContent='Request failed: '+e;} finally{b.disabled=false;}}
f.addEventListener('submit',e=>{e.preventDefault();if(q.value.trim())ask(q.value.trim());});
document.querySelectorAll('.ex a').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();
 q.value=a.textContent;ask(a.textContent);}));
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "opcsim"

    def _authorized(self) -> bool:
        pw = os.environ.get("APP_PASSWORD")
        if not pw:
            return True
        hdr = self.headers.get("Authorization", "")
        if hdr.startswith("Basic "):
            try:
                _, _, given = base64.b64decode(hdr[6:]).decode().partition(":")
            except Exception:
                return False
            return hmac.compare_digest(given, pw)
        return False

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/health":
            return self._json(200, {"ok": True})
        if not self._authorized():
            return self._send(401, b"Password required", "text/plain; charset=utf-8",
                              {"WWW-Authenticate": 'Basic realm="opc-capacity-planner"'})
        if url.path == "/":
            page = REPORT.read_text() if REPORT.exists() else "<p>Run python -m opcsim.report first.</p>"
            page = page.replace("<body>", "<body>" + NAV, 1)
            return self._send(200, page.encode(), "text/html; charset=utf-8")
        if url.path == "/assistant":
            return self._send(200, ASSISTANT_PAGE.replace("__NAV__", NAV).encode(), "text/html; charset=utf-8")
        if url.path == "/api/ask":
            q = (parse_qs(url.query).get("q") or [""])[0].strip()
            if not q:
                return self._json(400, {"error": "missing q"})
            if len(q) > MAX_Q:
                return self._json(400, {"error": f"question longer than {MAX_Q} characters"})
            try:
                return self._json(200, answer(q))
            except Exception as e:  # report, don't crash the server
                return self._json(500, {"error": html.escape(type(e).__name__ + ": " + str(e))})
        return self._send(404, b"Not found", "text/plain; charset=utf-8")

    def log_message(self, fmt, *args):  # one line per request on stdout (Render collects it)
        print("%s %s" % (self.address_string(), fmt % args), flush=True)


def main():
    port = int(os.environ.get("PORT", "8000"))
    threading.Thread(target=state, daemon=True).start()   # warm up while the server starts
    print(f"listening on :{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
