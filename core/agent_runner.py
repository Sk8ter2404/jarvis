"""core/agent_runner.py - run ONE headless Claude Code job and watch it
(agent mode P3a, 2026-12-10).

The process half of agent mode (core/agent_mode.py owns the policy: which
flags, which environment, which tools). This module only:

  * starts the command it is given (``argv``, ``env``, ``cwd``) with stdin
    from the null device, stdout/stderr piped, no console window and its own
    process group, so nothing it does reaches JARVIS's console;
  * reads stdout line by line (Claude Code's ``--output-format stream-json``)
    and hands every line to ``on_line`` as a parsed dict, or as
    ``{"type": "_raw", "text": ...}`` when the line is not JSON (malformed
    output never stops the reader);
  * enforces a wall clock (``timeout_s``) and a cancel event, and on either
    one stops ONLY the process tree of the PID it started itself
    (``kill_tree(pid, force)``): a polite tree stop first, then after
    ``grace_s`` a forced one. It never kills anything by NAME: the owner's own
    Claude sessions run the same claude.exe / node.exe binaries, and the
    NO-WATCHDOGS rule applies (security review 11.3.7).

Why no CTRL_BREAK: a child started without a console window has its own
hidden console, and GenerateConsoleCtrlEvent only reaches processes that
share the CALLER's console; a group id it cannot match can land on every
process of JARVIS's own console instead. The tree stop by recorded PID is the
safe equivalent.

``on_line`` may return a string starting with "abort" to stop the job at once
(the billing guard in core/agent_mode uses it when the ``system/init`` event
shows an API key instead of the plan login, or a model event comes before any
init). An abort is FORCED at once, from the reader thread, with no polite
grace period: a polite taskkill is usually ignored by a windowless console
process, and every second counts before the CLI's first model request. Only
the init-time abort can land before that request; a model event arrives
after a request was sent, so the no-init abort only stops further requests.
Timeout and cancel stay polite first, then forced after ``grace_s``.

Stdlib only; every collaborator (popen, kill_tree, clock) is injectable so
the contract is unit-tested against a fake CLI with no real Claude.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

STDERR_TAIL_CHARS = 4000
MAX_LINE_CHARS = 2_000_000          # a single stream line larger than this is cut
POLL_S = 0.05


@dataclass
class RunResult:
    returncode: Optional[int] = None
    pid: Optional[int] = None
    timed_out: bool = False
    cancelled: bool = False
    aborted: str = ""                # why on_line asked to stop ("" = it did not)
    killed: bool = False             # the forced tree stop was needed
    start_error: str = ""            # the process never started
    lines: int = 0
    malformed: int = 0
    stderr_tail: str = ""
    kill_calls: list = field(default_factory=list)   # [(pid, force)] for the log/tests
    elapsed_s: float = 0.0


def _creationflags() -> int:
    flags = 0
    for name in ("CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW"):
        flags |= int(getattr(subprocess, name, 0) or 0)
    return flags


def default_kill_tree(pid: int, force: bool) -> bool:
    """Stop the process tree rooted at ``pid`` - the PID this module started
    and recorded, never a name. Windows: ``taskkill /T /PID <pid>`` (polite),
    ``/T /F`` (forced). Elsewhere: a signal to that PID's own process group.
    Returns True when the stop command ran. Never raises."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            cmd = ["taskkill", "/T", "/PID", str(pid)]
            if force:
                cmd.insert(1, "/F")
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=15,
                           creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0))
            return True
        import signal
        os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)  # type: ignore[attr-defined]
        return True
    except Exception:
        return False


def _parse(line: str):
    s = line.strip()
    if not s:
        return None
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return {"type": "_raw", "text": s[:2000]}


def run_claude(argv: list, *, env: dict, cwd: str,
               on_line: Optional[Callable[[dict], object]] = None,
               timeout_s: float = 600.0,
               cancel_event: Optional[threading.Event] = None,
               grace_s: float = 5.0,
               popen: Callable = subprocess.Popen,
               kill_tree: Callable[[int, bool], bool] = default_kill_tree,
               clock: Callable[[], float] = time.monotonic,
               on_start: Optional[Callable[[int], None]] = None) -> RunResult:
    """Run one job to its end, its timeout, its cancel or an abort. Never
    raises; every outcome is in the RunResult."""
    res = RunResult()
    t0 = clock()
    extra = {} if os.name == "nt" else {"start_new_session": True}   # its own group
    try:
        proc = popen(list(argv), cwd=cwd, env=dict(env),
                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, creationflags=_creationflags(),
                     text=True, encoding="utf-8", errors="replace", bufsize=1, **extra)
    except Exception as e:                       # no CLI, bad cwd, ...
        res.start_error = f"{type(e).__name__}: {e}"[:300]
        return res
    res.pid = getattr(proc, "pid", None)
    if on_start is not None and res.pid:
        try:
            on_start(int(res.pid))
        except Exception:
            pass
    abort_box: list = []
    err_chunks: list = []

    def _kill(pid: int, force: bool) -> None:
        res.kill_calls.append((pid, force))
        try:
            kill_tree(pid, force)
        except Exception:
            pass

    def _read_out():
        try:
            for raw in proc.stdout:
                obj = _parse(raw[:MAX_LINE_CHARS])
                if obj is None:
                    continue
                res.lines += 1
                if obj.get("type") == "_raw":
                    res.malformed += 1
                if on_line is not None:
                    try:
                        verdict = on_line(obj)
                    except Exception:
                        verdict = None
                    if isinstance(verdict, str) and verdict.startswith("abort") and not abort_box:
                        abort_box.append(verdict)
                        # An abort is the billing guard: stop the tree NOW and
                        # FORCED, from this reader thread, before the CLI can
                        # send a model request (a polite taskkill is usually
                        # ignored by a windowless console process).
                        if res.pid:
                            res.killed = True
                            _kill(int(res.pid), True)
        except Exception:
            pass

    def _read_err():
        try:
            for raw in proc.stderr:
                err_chunks.append(raw)
                if sum(len(c) for c in err_chunks) > STDERR_TAIL_CHARS * 4:
                    del err_chunks[: len(err_chunks) // 2]
        except Exception:
            pass

    t_out = threading.Thread(target=_read_out, daemon=True, name="agent-job-out")
    t_err = threading.Thread(target=_read_err, daemon=True, name="agent-job-err")
    t_out.start()
    t_err.start()

    def _stop(reason: str) -> None:
        pid = res.pid
        if not pid:
            return
        if reason == "abort":
            # Already force-stopped by the reader; make sure, then wait.
            if (pid, True) not in res.kill_calls:
                res.killed = True
                _kill(pid, True)
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()           # the Popen handle: this PID only
                except Exception:
                    pass
            return
        _kill(pid, False)
        deadline = clock() + max(0.0, grace_s)
        while clock() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(POLL_S)
        res.killed = True
        _kill(pid, True)
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()               # the Popen handle: this PID only
            except Exception:
                pass

    while True:
        if proc.poll() is not None:
            break
        if abort_box:
            res.aborted = abort_box[0]
            _stop("abort")
            break
        if cancel_event is not None and cancel_event.is_set():
            res.cancelled = True
            _stop("cancel")
            break
        if clock() - t0 >= timeout_s:
            res.timed_out = True
            _stop("timeout")
            break
        time.sleep(POLL_S)
    # The reader may still be draining the last lines of a finished process.
    t_out.join(timeout=5)
    t_err.join(timeout=2)
    for pipe in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
        try:
            if pipe is not None and hasattr(pipe, "close"):
                pipe.close()
        except Exception:
            pass
    if abort_box and not res.aborted:
        res.aborted = abort_box[0]
    try:
        res.returncode = proc.poll()
    except Exception:
        res.returncode = None
    res.stderr_tail = "".join(err_chunks)[-STDERR_TAIL_CHARS:]
    res.elapsed_s = round(clock() - t0, 3)
    return res


if __name__ == "__main__":  # pragma: no cover - manual use goes through tools/claude_job_runner.py
    print("core/agent_runner.py is a library; use tools/claude_job_runner.py", file=sys.stderr)
    sys.exit(2)
