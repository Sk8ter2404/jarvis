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
process, and every millisecond counts before the CLI's first model request:
the Popen handle and the job's Job Object are stopped first (ms), then the
recorded-PID tree stop. Whether even that beats the CLI's first request is
unproven (P3b), so core/agent_mode charges an init-time abort the per-job
brake (round 3). A model event arrives after a request was sent, so the
no-init abort only stops further requests. Timeout and cancel stay polite
first, then forced after ``grace_s``.

Every job's process is also put in a KillOnCloseJob (round 3): JARVIS holds
its handle, so the job's whole tree dies with JARVIS however JARVIS exits.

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


class KillOnCloseJob:
    """A Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE that holds
    ONE job's process tree (round 3, billing): the handle is JARVIS's own and
    is never inherited, so when JARVIS dies in ANY way - _hard_exit's
    TerminateProcess included, which skips atexit - Windows closes it and
    kills the job's whole tree. No job outlives JARVIS unwatched, unmetered
    and uncancellable. ``terminate()`` stops the whole tree at once (no
    taskkill.exe start-up, which took ~0.7 s). Only processes started by
    run_claude are ever in it: never a process found by name. No-op off
    Windows or on any error. Never raises."""

    def __init__(self):
        self.h = None
        self._k32 = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                                    ctypes.c_void_p, wintypes.DWORD)
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
            k32.TerminateJobObject.restype = wintypes.BOOL
            k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
            k32.CloseHandle.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = (wintypes.HANDLE,)

            class _IO(ctypes.Structure):
                _fields_ = [(n, ctypes.c_ulonglong) for n in (
                    "r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]

            class _Basic(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                            ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD),
                            ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t),
                            ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t),
                            ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class _Ext(ctypes.Structure):
                _fields_ = [("Basic", _Basic), ("Io", _IO),
                            ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            info = _Ext()
            info.Basic.LimitFlags = 0x2000          # KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(h, 9, ctypes.byref(info),
                                               ctypes.sizeof(info)):
                k32.CloseHandle(h)
                return
            self.h, self._k32 = h, k32
        except Exception:
            self.h = None

    def assign(self, proc) -> bool:
        """Put ``proc`` (the Popen this module started) in the job. False
        when there is no job or no process handle (a fake popen)."""
        try:
            handle = getattr(proc, "_handle", None)
            if not self.h or handle is None:
                return False
            return bool(self._k32.AssignProcessToJobObject(self.h, int(handle)))
        except Exception:
            return False

    def terminate(self) -> bool:
        try:
            return bool(self.h and self._k32.TerminateJobObject(self.h, 1))
        except Exception:
            return False

    def close(self) -> None:
        """Close the handle: whatever is still in the job dies with it."""
        try:
            if self.h:
                h, self.h = self.h, None
                with _LIVE_LOCK:
                    _LIVE_JOBS.discard(self)
                self._k32.CloseHandle(h)
        except Exception:
            pass


_LIVE_JOBS: set = set()
_LIVE_LOCK = threading.Lock()


def terminate_all_jobs() -> int:
    """Stop every job tree this process started and still holds (its own Job
    Objects only, never a process by name). For JARVIS's exit path, which
    skips atexit. Returns how many. Never raises."""
    n = 0
    try:
        with _LIVE_LOCK:
            live = list(_LIVE_JOBS)
        for j in live:
            if j.terminate():
                n += 1
    except Exception:
        pass
    return n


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
               on_start: Optional[Callable[[int], None]] = None,
               job_object: Optional[Callable[[], object]] = KillOnCloseJob) -> RunResult:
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
    # Round 3: its tree dies with JARVIS (KillOnCloseJob), and an abort lands
    # in milliseconds.
    jobobj = None
    try:
        jobobj = job_object() if job_object is not None else None
        if jobobj is not None and jobobj.assign(proc):
            with _LIVE_LOCK:
                _LIVE_JOBS.add(jobobj)
        elif jobobj is not None:
            jobobj.close()
            jobobj = None
    except Exception:
        jobobj = None
    try:
        return _watch(proc, res, t0, on_line=on_line, timeout_s=timeout_s,
                      cancel_event=cancel_event, grace_s=grace_s, kill_tree=kill_tree,
                      clock=clock, on_start=on_start, jobobj=jobobj)
    finally:
        if jobobj is not None:
            jobobj.close()


def _fast_stop(proc, jobobj) -> None:
    """The abort's first move: TerminateProcess on the Popen handle (this PID
    only, ~2 ms) and the job's own Job Object (its whole tree). Never
    raises."""
    try:
        proc.kill()
    except Exception:
        pass
    try:
        if jobobj is not None:
            jobobj.terminate()
    except Exception:
        pass


def _watch(proc, res: RunResult, t0: float, *, on_line, timeout_s, cancel_event,
           grace_s, kill_tree, clock, on_start, jobobj) -> RunResult:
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
                        # ignored by a windowless console process). Round 3:
                        # the process handle and the Job Object first (ms),
                        # then the recorded-PID tree stop (taskkill.exe takes
                        # ~0.7 s to start) for anything left.
                        if res.pid:
                            res.killed = True
                            _fast_stop(proc, jobobj)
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
