"""A scripted fake of the Ollama HTTP API for wedge / timeout tests (D7).

A real ThreadingHTTPServer on 127.0.0.1, ephemeral port (never 11434), with
the four endpoints the monolith's local-brain paths use:

  GET  /api/tags      the installed models
  GET  /api/ps        the LOADED models (name, model, size_vram)
  POST /api/chat      a reply, after whatever the script says
  POST /api/generate  {"model": m, "keep_alive": 0} unloads m

Scripts (set the attributes, or pass them to the constructor):
  mode            "ok" | "hang" | "slow" | "http400" | "oom"
                  hang: a request that ARRIVES while wedged never answers
                  until the wedge is relieved (or stop()); then it answers.
  slow_s          seconds before a "slow" reply (Ollama sends nothing until
                  the whole reply is ready with stream=False)
  cold_load_s     a request for a model that is not loaded waits this long
                  first, then the model counts as loaded
  recover_after   hang only the first N chat requests (recover-after-N)
  relieve_on_unload   an unload of ``vision_model`` relieves the wedge
                  (memory freed)
  relieve_on_restart  restart() relieves the wedge (a reap that cures it)
  relieve_at      time.monotonic() after which the wedge has lifted on its own
  relieve_after_first_s   the wedge lifts on its own this long after the
                  first chat request arrived
  probe_answers   a 1-token request (options.num_predict == 1) answers even
                  while the wedge holds every real turn (a runner that can
                  still say one word but not a reply)

It records every request as (monotonic time, method, path, body dict) in
``requests``; ``chat_posts()`` / ``unloads()`` filter them. ``restart()``
is what a reap + start does to the real server: everything unloaded. stop()
releases every handler still waiting at once. Nothing leaves the loopback.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "Fine, sir."
OOM_TEXT = ("model requires more system memory (18.2 GiB) than is available "
            "(4.1 GiB)")


class FakeOllama:
    def __init__(self, *, chat_model: str = "brain:test",
                 vision_model: str = "vision:test", loaded=None,
                 mode: str = "ok", slow_s: float = 0.0,
                 cold_load_s: float = 0.0, recover_after=None,
                 relieve_on_unload: bool = False,
                 relieve_on_restart: bool = False, relieve_at=None,
                 relieve_after_first_s=None, probe_answers: bool = False):
        self.chat_model = chat_model
        self.vision_model = vision_model
        self.loaded = set([chat_model] if loaded is None else loaded)
        self.mode = mode
        self.slow_s = float(slow_s)
        self.cold_load_s = float(cold_load_s)
        self.recover_after = recover_after
        self.relieve_on_unload = relieve_on_unload
        self.relieve_on_restart = relieve_on_restart
        self.relieve_at = relieve_at
        self.relieve_after_first_s = relieve_after_first_s
        self.probe_answers = probe_answers
        self.requests: list = []
        self.restarts = 0
        self._lock = threading.Lock()
        self._relieved = threading.Event()
        self._stop = threading.Event()
        self._chat_seen = 0
        self._server = None
        self._thread = None

    # ── lifecycle ──────────────────────────────────────────────────────────
    def start(self) -> "FakeOllama":
        fake = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                pass

            def _send(self, code: int, obj) -> None:
                data = json.dumps(obj).encode("utf-8")
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass          # the client gave up (a read timeout)

            def do_GET(self):
                fake._record("GET", self.path, None)
                if self.path.startswith("/api/tags"):
                    self._send(200, {"models": [
                        {"name": m, "model": m}
                        for m in (fake.chat_model, fake.vision_model)]})
                elif self.path.startswith("/api/ps"):
                    with fake._lock:
                        models = sorted(fake.loaded)
                    self._send(200, {"models": [
                        {"name": m, "model": m, "size_vram": 8 << 30}
                        for m in models]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    body = {}
                fake._record("POST", self.path, body)
                if self.path.startswith("/api/generate"):
                    self._send(200, fake._generate(body))
                elif self.path.startswith("/api/chat"):
                    code, obj = fake._chat(body)
                    self._send(code, obj)
                else:
                    self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="fake-ollama", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._relieved.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    # ── script controls ────────────────────────────────────────────────────
    def relieve(self) -> None:
        self._relieved.set()

    def restart(self) -> None:
        """What _reap_wedged_ollama + _ensure_ollama_running do to the real
        server: every model unloaded; the wedge stays unless the script says
        a restart cures it."""
        with self._lock:
            self.loaded.clear()
            self.restarts += 1
        if self.relieve_on_restart:
            self._relieved.set()

    # ── records ────────────────────────────────────────────────────────────
    def _record(self, method, path, body) -> None:
        with self._lock:
            self.requests.append((time.monotonic(), method, path, body))

    def chat_posts(self, since: float = 0.0) -> list:
        with self._lock:
            return [r for r in self.requests
                    if r[1] == "POST" and r[2].startswith("/api/chat")
                    and r[0] >= since]

    def unloads(self) -> list:
        with self._lock:
            return [r for r in self.requests
                    if r[1] == "POST" and r[2].startswith("/api/generate")
                    and (r[3] or {}).get("keep_alive") in (0, "0", "0s")]

    # ── behaviour ──────────────────────────────────────────────────────────
    def _wedged(self) -> bool:
        if self._relieved.is_set():
            return False
        if self.relieve_at is not None and time.monotonic() >= self.relieve_at:
            return False
        return True

    def _wait_relief(self) -> bool:
        """Hold a hung request until the wedge lifts. False on stop()."""
        while not self._stop.is_set():
            if not self._wedged():
                return True
            self._relieved.wait(0.01)
        return False

    def _generate(self, body: dict) -> dict:
        model = (body or {}).get("model") or ""
        if (body or {}).get("keep_alive") in (0, "0", "0s"):
            with self._lock:
                self.loaded.discard(model)
            if self.relieve_on_unload and model == self.vision_model:
                self._relieved.set()
            return {"model": model, "done": True, "done_reason": "unload"}
        return {"model": model, "response": REPLY, "done": True}

    def _chat(self, body: dict):
        model = (body or {}).get("model") or ""
        with self._lock:
            self._chat_seen += 1
            nth = self._chat_seen
            if nth == 1 and self.relieve_after_first_s is not None:
                self.relieve_at = time.monotonic() + float(
                    self.relieve_after_first_s)
            cold = model not in self.loaded
        mode = self.mode
        if self.probe_answers and mode == "hang" and (
                ((body or {}).get("options") or {}).get("num_predict") == 1):
            mode = "ok"
        if mode == "hang":
            hang = (self.recover_after is None or nth <= int(self.recover_after))
            if hang and self._wedged() and not self._wait_relief():
                return 503, {"error": "stopped"}
        if cold and self.cold_load_s > 0:
            if self._stop.wait(self.cold_load_s):
                return 503, {"error": "stopped"}
        with self._lock:
            self.loaded.add(model)
        if mode == "slow" and self.slow_s > 0:
            if self._stop.wait(self.slow_s):
                return 503, {"error": "stopped"}
        if mode == "http400":
            return 400, {"error": "invalid options"}
        if mode == "oom":
            return 500, {"error": OOM_TEXT}
        return 200, {"model": model, "done": True,
                     "message": {"role": "assistant", "content": REPLY},
                     "prompt_eval_count": 12, "eval_count": 3,
                     "load_duration": 0, "prompt_eval_duration": 1000000,
                     "eval_duration": 1000000, "total_duration": 3000000}
