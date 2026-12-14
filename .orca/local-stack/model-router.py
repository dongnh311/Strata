#!/usr/bin/env python3
"""model-router v1.3: one OpenAI/Anthropic endpoint in front of local Strata models.

Supports exclusive single-GPU switching on port 18080 ONLY via explicit POST /v1/load
(Webchat dropdown or manual load call) between:
  - qwen3.8-flash-next-ud-q2_0 (terminal/strata-ud-q2_0-tuned.json)
  - qwen4-35b-a3b-ud-iq4_xs    (terminal/strata-qwen4-35b-a3b-ud-iq4_xs.json)

Normal inference requests (/v1/chat/completions, /v1/messages, etc.) NEVER trigger a
model switch: whichever model is currently loaded on 18080 answers (cold-starting the
default model only if nothing is loaded yet). DeepSeek ("deepseek", "ds41", "dsv41")
still returns 404.
Logs to %LOCALAPPDATA%\\strata-stack\\model-router.log
"""
import http.client
import http.server
import json
import mimetypes
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

HOME = Path(r"D:\GitHub\Strata")
STACK = Path(os.environ.get("LOCALAPPDATA", r"C:\Users\ADMIN\AppData\Local")) / "strata-stack"
SERVE_DIR = HOME / "terminal" / "serve"
if not SERVE_DIR.is_dir():
    SERVE_DIR = HOME / "serve"
WEB_DIR = SERVE_DIR / "web"
LOG = STACK / "model-router.log"
VENV_PY = HOME / ".venv" / "Scripts" / "python.exe"

QWEN38_CFG = HOME / "terminal" / "strata-ud-q2_0-tuned.json"
if not QWEN38_CFG.is_file():
    QWEN38_CFG = HOME / "strata-ud-q2_0-tuned.json"
QWEN4_CFG = HOME / "terminal" / "strata-qwen4-35b-a3b-ud-iq4_xs.json"

QWEN_PORT = 18080
QWEN38_ID = "qwen3.8-flash-next-ud-q2_0"
QWEN4_ID = "qwen4-35b-a3b-ud-iq4_xs"
QWEN_ID = QWEN38_ID  # backwards-compat default
PORT = int(os.environ.get("MODEL_ROUTER_PORT", "8081"))
NO_WINDOW = 0x08000000

MODELS = {
    "qwen38": {
        "id": QWEN38_ID,
        "cfg": QWEN38_CFG,
        "log": STACK / "qwen-serve.log",
    },
    "qwen4": {
        "id": QWEN4_ID,
        "cfg": QWEN4_CFG,
        "log": STACK / "qwen4-serve.log",
    },
}

_lock = threading.Lock()
_switch_lock = threading.Lock()
_active = None               # "qwen38" | "qwen4" | None
_switching = None            # {"phase": ..., "from": ..., "to": ...} while a switch runs
_last_metrics = {}           # port -> last good /metrics JSON (served while switching)
_last_status = {}            # port -> last good /v1/status JSON


def log(msg):
    STACK.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))


def available_keys():
    keys = ["qwen38"]
    if QWEN4_CFG.is_file():
        keys.append("qwen4")
    return keys


def cfg_for(key=None):
    k = key or _active or "qwen38"
    return (MODELS.get(k) or MODELS["qwen38"])["cfg"]


def id_for(key=None):
    k = key or _active or "qwen38"
    return (MODELS.get(k) or MODELS["qwen38"])["id"]


def qwen_key(key=None):
    for cand in ([key] if key else []) + [_active, "qwen38", "qwen4"]:
        if not cand or cand not in MODELS:
            continue
        try:
            k = json.loads(MODELS[cand]["cfg"].read_text(encoding="utf-8")).get("api_key")
            if k:
                return k
        except Exception:
            pass
    return None


def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def fetch_json(port, key, path, method="GET", body=None, timeout=60):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = {"Authorization": "Bearer " + key} if key else {}
    if body is not None:
        h["Content-Type"] = "application/json"
        h["Content-Length"] = str(len(body))
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    return r.status, (json.loads(raw) if raw else {})


def backend_status(port, key=None):
    try:
        code, st = fetch_json(port, key or qwen_key(), "/v1/status", timeout=5)
        return st if code == 200 else None
    except Exception:
        return None


def classify_running_model(model_str):
    m = (model_str or "").lower()
    if "qwen4" in m or "35b-a3b" in m or "iq4_xs" in m:
        return "qwen4"
    if m:
        return "qwen38"
    return None


def detect_active():
    """The router can be restarted while an engine stays up."""
    if not listening(QWEN_PORT):
        return None
    st = backend_status(QWEN_PORT)
    if st and st.get("loaded"):
        cur = ((st.get("models") or {}).get("current")) or st.get("model") or ""
        return classify_running_model(cur) or "qwen38"
    try:
        code, h = fetch_json(QWEN_PORT, None, "/health", timeout=3)
        if code == 200 and h.get("loaded"):
            return classify_running_model(h.get("model")) or "qwen38"
    except Exception:
        pass
    return None


def ready(expected_key=None):
    cur = detect_active()
    if not cur:
        return False
    return True if expected_key is None else (cur == expected_key)


def active_port():
    global _active
    if _active is None:
        _active = detect_active()
    return QWEN_PORT


def current_id():
    st = _last_status.get(QWEN_PORT) or {}
    cur = ((st.get("models") or {}).get("current")) or st.get("model")
    if cur:
        return cur
    return id_for(_active) if _active else None


def known_ids():
    avail = [MODELS[k]["id"] for k in available_keys()]
    for n in ((((_last_status.get(QWEN_PORT) or {}).get("models") or {}).get("available")) or []):
        if isinstance(n, str) and n not in avail:
            avail.append(n)
    return avail


def merged_models(backend=None):
    bm = dict(backend or {})
    avail = [MODELS[k]["id"] for k in available_keys()]
    for n in (bm.get("available") or []):
        if isinstance(n, str) and n not in avail:
            avail.append(n)
    cur = bm.get("current")
    if _active and not cur:
        cur = id_for(_active)
    return {"current": cur, "available": avail,
            "switching": _switching if _switching else bm.get("switching"),
            "last_error": bm.get("last_error")}


def cached_metrics():
    if QWEN_PORT in _last_metrics:
        return json.loads(json.dumps(_last_metrics[QWEN_PORT]))
    return {"live": {"state": "idle"}, "models": {}}


def kill_port(port):
    """Stop whatever listens on `port` (its cmd/python/powershell tree)."""
    ps = (
        "$c=(Get-NetTCPConnection -State Listen -LocalPort %d -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess;"
        "if($c){$p=Get-CimInstance Win32_Process -Filter \"ProcessId=$c\";"
        "while($true){$q=Get-CimInstance Win32_Process -Filter \"ProcessId=$($p.ParentProcessId)\";"
        "if($q -and $q.Name -in 'python.exe','cmd.exe','powershell.exe' -and $q.ProcessId -ne %d){$p=$q}else{break}};"
        "taskkill /PID $p.ProcessId /T /F 2>$null | Out-Null}" % (port, os.getpid())
    )
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                   capture_output=True, timeout=180)
    t0 = time.time()
    while listening(port) and time.time() - t0 < 90:
        time.sleep(1)


def start_model(target):
    entry = MODELS[target]
    out = open(entry["log"], "ab")
    subprocess.Popen([str(VENV_PY), str(SERVE_DIR / "server.py"), "--engine", "strata",
                      "--config", str(entry["cfg"]), "--port", str(QWEN_PORT)],
                     cwd=str(HOME), stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                     creationflags=NO_WINDOW)
    log("started %s (%s) on %d" % (target, entry["id"], QWEN_PORT))


def wait_ready(target, seconds=420):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if ready(target):
            return True
        time.sleep(2)
    return False


def ensure(target=None, restart=False):
    """Make `target` the one loaded model on 18080. Serialized; stops any other model first."""
    global _active
    with _lock:
        cur = detect_active()
        if cur:
            _active = cur
        want = target or _active or "qwen38"
        if want not in MODELS or not MODELS[want]["cfg"].is_file():
            want = "qwen38"
        if cur == want and not restart:
            return True
        if cur is not None:
            log("switching/restarting: stopping %s on %d (for %s)" % (cur, QWEN_PORT, want))
            kill_port(QWEN_PORT)
            _active = None
            _last_metrics.pop(QWEN_PORT, None)
            _last_status.pop(QWEN_PORT, None)
        elif listening(QWEN_PORT):
            log("port %d listens but is not loaded: restarting for %s" % (QWEN_PORT, want))
            kill_port(QWEN_PORT)
        log("starting %s (cold start)" % want)
        start_model(want)
        ok = wait_ready(want)
        if ok:
            _active = want
            log("%s ready (%s)" % (want, MODELS[want]["id"]))
        else:
            log("%s FAILED to become ready" % want)
        return ok


def pick(model_name):
    """Return target key ('qwen38' or 'qwen4'), or None if removed (404)."""
    m = (model_name or "").strip().lower()
    if "deepseek" in m or "ds41" in m or "dsv41" in m:
        return None
    if any(tok in m for tok in ("qwen4", "35b-a3b", "iq4_xs", "q4-lite", "q4_lite")):
        return "qwen4" if QWEN4_CFG.is_file() else "qwen38"
    if any(tok in m for tok in ("qwen3.8", "qwen38", "flash-next", "q2_0", "ornith")):
        return "qwen38"
    return _active or detect_active() or "qwen38"


def do_load(name, restart=False):
    """POST /v1/load in the page: switch to or restart the requested model."""
    global _switching
    try:
        target = pick(name)
        if target is None:
            log("load %s refused: removed from this machine" % name)
            return
        ok = ensure(target, restart=restart)
        log("load %s (%s): %s" % (name, target, "ok" if ok else "FAILED"))
    finally:
        _switching = None


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "model-router/1.3"
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _proxy(self, port, key, body):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "connection", "content-length", "keep-alive")}
            if key:
                headers["Authorization"] = "Bearer " + key
            if body:
                headers["Content-Length"] = str(len(body))
            c.request(self.command, self.path, body=body if body else None, headers=headers)
            r = c.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in ("transfer-encoding", "connection", "content-length", "keep-alive"):
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except Exception as e:
            log("proxy error on %d: %s" % (port, e))
            try:
                self._json(502, {"error": {"type": "router", "message": "backend on %d: %s" % (port, e)}})
            except Exception:
                pass

    def _static(self, path):
        """Serve the UI from the checkout so the page does not change when the active engine does."""
        rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        if rel.startswith("web/"):
            rel = rel[4:]
        base = WEB_DIR.resolve()
        try:
            file = (base / rel).resolve()
            file.relative_to(base)
        except (OSError, ValueError):
            self.send_error(404)
            return
        if not file.is_file():
            self.send_error(404)
            return
        data = file.read_bytes()
        ctype = mimetypes.guess_type(str(file))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache" if rel == "index.html" else "public, max-age=300")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _route(self, body):
        """Forward to whichever model is currently loaded on 18080; NEVER auto-switch per request.

        Rewrites `model` in JSON request bodies to the active engine's model id so clients
        configured with another local model name (e.g. qwen3.8 while qwen4 is loaded) are
        answered directly by whichever model is currently in RAM.
        """
        req_obj = None
        try:
            req_obj = json.loads(body.decode("utf-8", "replace") or "{}")
            name = req_obj.get("model", "") if isinstance(req_obj, dict) else ""
        except Exception:
            name = ""
        if pick(name) is None:
            self._json(404, {"error": {"type": "router", "code": "model_removed",
                                       "message": "%s was removed from this machine (2026-10-29); "
                                                  "use %s" % (name, ", ".join(known_ids()))}})
            return
        cur = detect_active() or _active
        if not cur:
            # Cold start only if nothing is loaded yet on 18080
            if not ensure("qwen38"):
                self._json(503, {"error": {"type": "router",
                                           "message": "no model loaded and default failed to start; see model-router.log"}})
                return
            cur = _active or "qwen38"
        active_id = id_for(cur)
        if isinstance(req_obj, dict) and req_obj.get("model") != active_id:
            req_obj["model"] = active_id
            body = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
        self._proxy(QWEN_PORT, qwen_key(cur), body)

    def do_OPTIONS(self):
        self.send_response(204)
        for h in ("Access-Control-Allow-Origin", "Access-Control-Allow-Headers",
                  "Access-Control-Allow-Methods"):
            self.send_header(h, "*")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html") or path.startswith("/web/"):
            self._static(path)
            return
        if path in ("/health", "/healthz"):
            if _switching or not listening(active_port()):
                self._json(200, {"status": "ok", "service": "strata",
                                 "model": (_switching or {}).get("to") or id_for(_active),
                                 "loaded": False, "images": False, "max_context": 262144,
                                 "router": True, "active": _active})
                return
            self._proxy(QWEN_PORT, qwen_key(), b"")
            return
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": n, "object": "model", "owned_by": "local", "created": 0}
                for n in known_ids()
            ]})
            return
        if path == "/v1/status":
            if _switching:
                st = {"service": "strata", "loaded": True, "model": (_switching or {}).get("to"),
                      "active": _active,
                      "models": {"current": _switching.get("from"), "available": known_ids(),
                                 "switching": _switching, "last_error": None}}
                self._json(200, st)
                return
            if not listening(QWEN_PORT):
                self._json(200, {"service": "model-router", "loaded": False, "active": _active,
                                 "models": {"current": None, "available": known_ids(),
                                            "switching": None, "last_error": None}})
                return
            try:
                code, st = fetch_json(QWEN_PORT, qwen_key(), self.path)
                st["models"] = merged_models(st.get("models"))
                _last_status[QWEN_PORT] = st
                self._json(code, st)
            except Exception as e:
                log("status error on %d: %s" % (QWEN_PORT, e))
                self._json(502, {"error": {"type": "router", "message": str(e)}})
            return
        if path == "/metrics":
            if _switching:
                m = cached_metrics()
                m["models"] = {"current": _switching.get("from"), "available": known_ids(),
                               "switching": _switching, "last_error": None}
                self._json(200, m)
                return
            if not listening(QWEN_PORT):
                self._json(503, {"error": {"type": "router", "message": "no model loaded yet"}})
                return
            try:
                code, m = fetch_json(QWEN_PORT, qwen_key(), self.path)
                m["models"] = merged_models(m.get("models"))
                _last_metrics[QWEN_PORT] = m
                self._json(code, m)
            except Exception as e:
                log("metrics error on %d: %s" % (QWEN_PORT, e))
                self._json(502, {"error": {"type": "router", "message": str(e)}})
            return
        if path == "/mcp":
            if _active is None and not listening(QWEN_PORT):
                self._json(200, {"servers": []})
                return
            self._proxy(QWEN_PORT, qwen_key(), b"")
            return
        port = active_port()
        if not listening(port):
            self._json(503, {"error": {"type": "router", "message": "no model loaded yet: send a request with a model name"}})
            return
        self._proxy(port, qwen_key(), b"")

    def do_POST(self):
        global _switching
        path = self.path.split("?")[0]
        body = self._body()
        if path in ("/v1/load", "/load"):
            try:
                req = json.loads(body.decode("utf-8", "replace") or "{}")
            except Exception:
                req = {}
            name = req.get("model", "")
            restart = bool(req.get("restart"))
            if not name:
                self._json(400, {"error": {"type": "router", "message": "no model name"}})
                return
            with _switch_lock:
                if _switching:
                    self._json(409, {"error": {"type": "router", "message": "a switch is already running"}})
                    return
                target = pick(name)
                to_id = MODELS[target]["id"] if target in MODELS else name
                _switching = {"phase": "switching", "from": current_id() or _active, "to": to_id}
            log("web load -> %s%s" % (name, " (restart)" if restart else ""))
            threading.Thread(target=do_load, args=(name, restart), daemon=True).start()
            self._json(202, {"ok": True, "model": to_id})
            return
        self._route(body)

    def do_PUT(self):
        self._route(self._body())


class ThreadingServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    _active = detect_active()
    log("router v1.3 starting on %d (port %d; active %s; models %s)" % (PORT, QWEN_PORT, _active, ",".join(known_ids())))
    ThreadingServer(("0.0.0.0", PORT), Handler).serve_forever()
