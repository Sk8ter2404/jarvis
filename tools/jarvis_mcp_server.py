#!/usr/bin/env python3
"""tools/jarvis_mcp_server.py - JARVIS's READ-ONLY tools for an agent job
(agent mode P3a; PLAN.md 2.2 "JARVIS tools for the agent", 11.3.3).

A stdio MCP server (newline-delimited JSON-RPC 2.0) that Claude Code starts
for an ``inspect`` job from the job's --mcp-config file. It offers:

  * the job's Tier-R tools (core/agent_mode.TIER_R: status reads with no LLM
    behind them; --tools on the command line narrows them further), each
    taking one optional string ``arg``;
  * ``propose_action(name, args, why)``: RUNS NOTHING. It queues a proposal
    that JARVIS reads to the owner after the job; it runs only on his yes
    through JARVIS's existing confirm gates.

Every call goes to JARVIS's loopback agent bridge (core/agent_bridge.py) with
the per-job token from JARVIS_AGENT_TOKEN, and JARVIS checks the name again
there. A name outside this job's list is refused here first: no
ACTION_CONFIRM_RULES name can be called through this server (a test pins it).

This file never imports the monolith and never touches the network beyond
127.0.0.1. It is started by Claude Code, not by JARVIS.

    python tools/jarvis_mcp_server.py --bridge http://127.0.0.1:PORT --job ID --tools a,b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Callable, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import agent_mode as _am  # noqa: E402
from core import action_risk as _risk  # noqa: E402

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "jarvis-readonly", "version": "1"}
HTTP_TIMEOUT_S = 25.0


def offered_tools(requested) -> dict:
    """name -> description: the requested names that are Tier-R reads. Never
    a confirm-gated, self-terminating or never-exposed name."""
    pool = dict(_am.TIER_R)
    pool.update(_am.TIER_R_CALENDAR)
    out = {}
    for n in requested or ():
        n = str(n).strip().lower()
        if (n in pool and not _risk.action_confirm_reason(n) and not _am.never_exposed(n)
                and n not in _risk.SELF_TERMINATING_ACTIONS):
            out[n] = pool[n]
    return out


def tool_list(tools: dict) -> list:
    out = [{"name": n, "description": d + " Read-only.",
            "inputSchema": {"type": "object", "properties": {
                "arg": {"type": "string", "description": "optional"}},
                "additionalProperties": False}} for n, d in sorted(tools.items())]
    out.append({
        "name": _am.PROPOSE_TOOL,
        "description": ("Propose ONE JARVIS action for the owner to approve later. "
                        "It runs nothing now. At most 3 per job."),
        "inputSchema": {"type": "object", "properties": {
            "name": {"type": "string"}, "args": {"type": "string"},
            "why": {"type": "string"}}, "required": ["name", "why"],
            "additionalProperties": False}})
    return out


def _default_post(url: str, path: str, token: str, body: dict) -> tuple:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "X-Agent-Token": token}, method="POST")
    try:
        with opener.open(req, timeout=HTTP_TIMEOUT_S) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {"error": str(e)}


class Server:
    def __init__(self, *, bridge: str, token: str, tools: dict,
                 post: Optional[Callable] = None):
        self.bridge = bridge
        self.token = token
        self.tools = tools
        self.post = post or _default_post

    def _text(self, text: str, error: bool = False) -> dict:
        return {"content": [{"type": "text", "text": text}], "isError": error}

    def call_tool(self, name: str, args) -> dict:
        args = args if isinstance(args, dict) else {}
        if name == _am.PROPOSE_TOOL:
            body = {"name": str(args.get("name") or ""), "args": str(args.get("args") or ""),
                    "why": str(args.get("why") or "")}
            try:
                code, out = self.post(self.bridge, "/propose", self.token, body)
            except Exception as e:
                return self._text(f"JARVIS is not reachable ({type(e).__name__}).", True)
            return self._text(str(out.get("result") or out.get("error") or ""), code != 200)
        if name not in self.tools:
            return self._text("Refused: that is not one of this job's read-only tools.", True)
        try:
            code, out = self.post(self.bridge, "/call", self.token,
                                  {"name": name, "arg": str(args.get("arg") or "")})
        except Exception as e:
            return self._text(f"JARVIS is not reachable ({type(e).__name__}).", True)
        if code != 200:
            return self._text(str(out.get("error") or f"HTTP {code}"), True)
        return self._text(str(out.get("result") or ""), not out.get("ok", False))

    def handle(self, msg) -> Optional[dict]:
        """One JSON-RPC message in, the response (or None for a notification)."""
        if not isinstance(msg, dict):
            return {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32600, "message": "invalid request"}}
        mid = msg.get("id")
        method = msg.get("method")
        if mid is None:                       # notification: no reply
            return None
        if method == "initialize":
            res = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                   "serverInfo": SERVER_INFO}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": tool_list(self.tools)}
        elif method == "tools/call":
            p = msg.get("params") or {}
            res = self.call_tool(str(p.get("name") or ""), p.get("arguments"))
        else:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": res}

    def serve(self, stdin=None, stdout=None) -> int:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                out = {"jsonrpc": "2.0", "id": None,
                       "error": {"code": -32700, "message": "parse error"}}
            else:
                out = self.handle(msg)
            if out is not None:
                stdout.write(json.dumps(out) + "\n")
                stdout.flush()
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bridge", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--tools", default="")
    a = ap.parse_args(argv)
    if not a.bridge.startswith("http://127.0.0.1:"):
        print("refused: the bridge must be on 127.0.0.1", file=sys.stderr)
        return 2
    token = os.environ.get("JARVIS_AGENT_TOKEN", "")
    tools = offered_tools(a.tools.split(","))
    return Server(bridge=a.bridge, token=token, tools=tools).serve()


if __name__ == "__main__":
    sys.exit(main())
