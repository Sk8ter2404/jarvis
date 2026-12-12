"""core/process_priority.py -- JARVIS and the clone voice server run ABOVE
NORMAL CPU priority (2026-12-11).

WHY
---
After every restart both ran at NORMAL priority, so a firmware build, a test
suite or a render starved them: live 16:40-16:41 the clone voice missed its
2.5 s deadline three times in a row and Kokoro spoke for the next five
minutes ("still speaking in the wrong voice"). Windows does NOT pass ABOVE
NORMAL on to a child process (only IDLE / BELOW NORMAL are inherited), so
JARVIS raises itself at boot and raises the clone server by PID when the
client spawns or reuses it (core/clone_voice_client.py), together with the
server's venv launcher parent (a venv's python.exe starts the real
interpreter as its child and waits on it).

RULES
-----
* Only ever by PID: our own, the clone server's (from its /health), and that
  server's parent when it is a Python launcher started before it. Never by
  image name, never another process, never a kill.
* Only RAISES: a process at IDLE / BELOW NORMAL / NORMAL goes to ABOVE
  NORMAL; one already at ABOVE NORMAL, HIGH or REALTIME is left alone.
* Windows only; elsewhere every call answers 'unsupported' (raising a nice
  value needs privileges there).
* PROCESS_ABOVE_NORMAL (core.config, default True) turns it all off.
* Never raises. The OS calls go through one seam (``_api()`` / the ``api=``
  argument) so unit tests never reach a real process.
"""
from __future__ import annotations

import os
from typing import Optional

__all__ = ["ABOVE_NORMAL", "enabled", "raise_pid", "raise_self",
           "raise_clone_server"]

IDLE = 0x40
BELOW_NORMAL = 0x4000
NORMAL = 0x20
ABOVE_NORMAL = 0x8000
HIGH = 0x80
REALTIME = 0x100
_RAISABLE = frozenset({IDLE, BELOW_NORMAL, NORMAL})
# A clone server's parent is raised only when it is one of these (the venv
# launcher): a server started from a shell must not lift the shell.
_LAUNCHER_NAMES = frozenset({"python.exe", "pythonw.exe", "python3.exe",
                             "python", "python3"})


def enabled() -> bool:
    """PROCESS_ABOVE_NORMAL from core.config (default True). Never raises."""
    try:
        from core import config as _c
        return bool(getattr(_c, "PROCESS_ABOVE_NORMAL", True))
    except Exception:
        return True


class _PsutilApi:
    """The real OS seam (Windows, psutil). Every method answers None / False
    on any error."""

    def __init__(self, psutil) -> None:
        self._ps = psutil

    def get_class(self, pid: int) -> Optional[int]:
        try:
            return int(self._ps.Process(int(pid)).nice())
        except Exception:
            return None

    def set_class(self, pid: int, cls: int) -> bool:
        try:
            self._ps.Process(int(pid)).nice(int(cls))
            return True
        except Exception:
            return False

    def parent(self, pid: int) -> Optional[tuple]:
        """(parent pid, parent image name, parent start time, child start
        time) or None."""
        try:
            child = self._ps.Process(int(pid))
            par = child.parent()
            if par is None:
                return None
            return (int(par.pid), str(par.name() or ""),
                    float(par.create_time()), float(child.create_time()))
        except Exception:
            return None


_API_CACHE: list = []


def _api():
    """The OS seam, or None where it is unsupported (not Windows, or no
    psutil). Built once."""
    if _API_CACHE:
        return _API_CACHE[0]
    api = None
    if os.name == "nt":
        try:
            import psutil  # type: ignore
            api = _PsutilApi(psutil)
        except Exception:
            api = None
    _API_CACHE.append(api)
    return api


def raise_pid(pid, *, api=None) -> str:
    """Raise one process to ABOVE NORMAL. 'raised', 'already' (ABOVE NORMAL
    or higher already: left alone), 'failed', 'off' (PROCESS_ABOVE_NORMAL is
    False), 'unsupported' or 'bad pid'. Never raises."""
    try:
        if not enabled():
            return "off"
        try:
            pid = int(pid)
        except Exception:
            return "bad pid"
        if pid <= 0:
            return "bad pid"
        a = api if api is not None else _api()
        if a is None:
            return "unsupported"
        cur = a.get_class(pid)
        if cur is None:
            return "failed"
        if cur not in _RAISABLE:
            return "already"
        if not a.set_class(pid, ABOVE_NORMAL):
            return "failed"
        return "raised" if a.get_class(pid) == ABOVE_NORMAL else "failed"
    except Exception:
        return "failed"


def raise_self(*, api=None, getpid=os.getpid) -> str:
    """This process to ABOVE NORMAL (JARVIS at boot). See raise_pid."""
    try:
        return raise_pid(getpid(), api=api)
    except Exception:
        return "failed"


def raise_clone_server(server_pid, *, api=None) -> dict:
    """The clone voice server (the PID its /health reports) and, when its
    parent is a Python launcher started before it, that launcher, to ABOVE
    NORMAL. {pid: outcome} for each process touched ({} when off,
    unsupported or no pid). Never raises."""
    out: dict = {}
    try:
        if not enabled():
            return out
        a = api if api is not None else _api()
        if a is None:
            return out
        try:
            spid = int(server_pid)
        except Exception:
            return out
        if spid <= 0:
            return out
        out[spid] = raise_pid(spid, api=a)
        info = a.parent(spid)
        if info:
            ppid, name, p_start, c_start = info
            # A pid is reused only after its process is gone: a "parent"
            # that started AFTER the server is someone else.
            if (int(ppid) > 0 and int(ppid) != spid
                    and str(name or "").strip().lower() in _LAUNCHER_NAMES
                    and float(p_start) <= float(c_start)):
                out[int(ppid)] = raise_pid(ppid, api=a)
        return out
    except Exception:
        return out
