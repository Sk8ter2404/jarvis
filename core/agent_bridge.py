"""core/agent_bridge.py - the ONE door from an agent job back into JARVIS
(agent mode P3a, security review 11.3.3).

An ``inspect`` job reaches JARVIS only through tools/jarvis_mcp_server.py,
and that server reaches JARVIS only through this loopback bridge:

  POST /call     {"name": <action>, "arg": <str>}   run ONE Tier-R read
  POST /propose  {"name", "args", "why"}            queue a proposal (runs nothing)

Every request carries ``X-Agent-Token``: a random per-job token that exists
only while that job runs (register_job / unregister). The allow-list is
enforced HERE, by JARVIS, not only in the MCP server: the name must be one the
job was registered with, must not match any ACTION_CONFIRM_RULES pattern,
must not be self-terminating and must not be on agent_mode.NEVER_EXPOSED.
Anything else answers 403 and runs nothing. A request with no or a wrong
token answers 401.

The server binds 127.0.0.1 on an ephemeral port (never the dashboard's port,
never 0.0.0.0) and starts on the first inspect job. It is NOT the web
dashboard's /api/action: that route stays as it was; an agent never holds the
dashboard's token, and its WebFetch is denied loopback hosts.

Results are clipped and scrubbed of credential shapes before they go back to
the agent. Stdlib only.
"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

from core import action_risk as _risk

CALL_TIMEOUT_S = 20.0
MAX_BODY = 16_000
MAX_RESULT = 4000


def allowed_name(name: str, registered) -> str:
    """'' when an agent may call ``name``; else why not. Pure."""
    from core import agent_mode as _am
    n = str(name or "").strip().lower()
    if not n:
        return "no action name"
    if n not in set(registered or ()):
        return "not one of this job's read-only tools"
    if _risk.action_confirm_reason(n):
        return "a confirm-gated action"
    if n in _risk.SELF_TERMINATING_ACTIONS:
        return "a self-terminating action"
    if _am.never_exposed(n):
        return "never exposed to an agent"
    return ""


def _scrub(text: str) -> str:
    try:
        from core import phone_ping as _pp
        s, withheld = _pp.scrub(text)
        return "[withheld: it looked like a credential]" if withheld else s
    except Exception:
        return text


class AgentBridge:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict = {}            # token -> (job_id, frozenset(names))
        self._server: Optional[ThreadingHTTPServer] = None
        self._registry: Callable[[], Optional[dict]] = lambda: None
        self._propose: Callable[[str, dict], str] = lambda j, i: "refused"
        self.url = ""

    # ── jobs ──
    def register_job(self, job_id: str, names) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._jobs[token] = (str(job_id), frozenset(str(n).lower() for n in names))
        return token

    def unregister(self, token: str) -> None:
        with self._lock:
            self._jobs.pop(token, None)

    def job_for(self, token: str):
        """(job_id, names) for a live token, else None. Constant-time compare."""
        if not token:
            return None
        with self._lock:
            items = list(self._jobs.items())
        hit = None
        for t, v in items:
            if hmac.compare_digest(t.encode(), str(token).encode()):
                hit = v
        return hit

    # ── the two operations (also called directly by tests) ──
    def call(self, token: str, name: str, arg: str = "") -> tuple:
        job = self.job_for(token)
        if job is None:
            return 401, {"error": "unknown or expired agent token"}
        why = allowed_name(name, job[1])
        if why:
            return 403, {"error": f"refused: {why}", "name": str(name)[:80]}
        reg = self._registry() or {}
        fn = reg.get(str(name).strip().lower())
        if not callable(fn):
            return 404, {"error": "that tool is not available right now"}
        if not isinstance(arg, str) or len(arg) > 500:
            return 400, {"error": "arg must be a short string"}
        box: dict = {}

        def _run():
            try:
                box["r"] = fn(arg)
            except Exception as e:
                box["e"] = type(e).__name__

        t = threading.Thread(target=_run, daemon=True, name="agent-bridge-call")
        t.start()
        t.join(CALL_TIMEOUT_S)
        if t.is_alive():
            return 200, {"ok": False, "result": "the tool is still running; try later"}
        if "e" in box:
            return 200, {"ok": False, "result": f"the tool failed ({box['e']})"}
        r = box.get("r")
        text = r if isinstance(r, str) else ("" if r is None else str(r))
        return 200, {"ok": True, "result": _scrub(text)[:MAX_RESULT]}

    def propose(self, token: str, item) -> tuple:
        job = self.job_for(token)
        if job is None:
            return 401, {"error": "unknown or expired agent token"}
        if not isinstance(item, dict):
            return 400, {"error": "a proposal is an object"}
        verdict = self._propose(job[0], item)
        return 200, {"ok": not verdict.startswith("refused"), "result": verdict,
                     "ran": False}

    # ── the server ──
    def ensure_started(self, registry: Callable[[], Optional[dict]],
                       propose: Callable[[str, dict], str]) -> str:
        with self._lock:
            self._registry = registry
            self._propose = propose
            if self._server is not None:
                return self.url
            bridge = self

            class _H(BaseHTTPRequestHandler):
                def log_message(self, *a):      # quiet
                    return

                def do_GET(self):
                    self._send(405, {"error": "POST only"})

                def do_POST(self):
                    try:
                        n = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        n = -1
                    if n < 0 or n > MAX_BODY:
                        return self._send(413, {"error": "body too large"})
                    try:
                        data = json.loads(self.rfile.read(n) or b"{}")
                    except ValueError:
                        return self._send(400, {"error": "invalid JSON"})
                    if not isinstance(data, dict):
                        return self._send(400, {"error": "body must be an object"})
                    token = self.headers.get("X-Agent-Token", "")
                    if self.path == "/call":
                        code, body = bridge.call(token, data.get("name", ""),
                                                 data.get("arg", "") or "")
                    elif self.path == "/propose":
                        code, body = bridge.propose(token, data)
                    else:
                        code, body = 404, {"error": "no such route"}
                    return self._send(code, body)

                def _send(self, code, body):
                    raw = json.dumps(body).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True,
                             name="agent-bridge").start()
            self._server = srv
            self.url = f"http://127.0.0.1:{srv.server_address[1]}"
            return self.url

    def stop(self) -> None:
        with self._lock:
            srv, self._server = self._server, None
            self.url = ""
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


_BRIDGE: list = [None]


def get_bridge() -> AgentBridge:
    if _BRIDGE[0] is None:
        _BRIDGE[0] = AgentBridge()
    return _BRIDGE[0]
