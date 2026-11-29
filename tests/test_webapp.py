import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from opcsim import webapp


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def get(url, pw=None):
    req = urllib.request.Request(url)
    if pw:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"u:{pw}".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_password_protects_pages_but_not_health(server, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "pw")
    assert get(server + "/api/health")[0] == 200
    assert get(server + "/")[0] == 401
    assert get(server + "/", "wrong")[0] == 401
    assert get(server + "/assistant", "pw")[0] == 200


def test_ask_endpoint(server, monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    code, body = get(server + "/api/ask?q=" + urllib.request.quote("目前排程狀態"))
    d = json.loads(body)
    assert code == 200 and d["tool"] == "queue_status" and "T/O" in d["answer"]
    assert get(server + "/api/ask")[0] == 400
