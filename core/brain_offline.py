"""The owner's "brain offline" switch (v3.0.40, 2026-12-16).

Ollama loads an unloaded model again on ANY call, so emptying the graphics
card never kept the local brain off it: the next background caller (a
notification being sorted, a learning batch) brought it straight back. The
owner's rule: once the brain is offline it stays offline until he says "wake
up" or starts JARVIS from the startup app.

The switch is one small file, data/brain_offline.json. While it exists every
call that could load a local model asks ``blocked()`` first and is refused:
the owner's own turns, background jobs, vision, the boot warm-up, the idle
re-prime, the wedge probe, the orchestrator and the document embedder. A file,
not a variable: another program can read it, and a self-restart of JARVIS
keeps it (see RESTART_ENV). Nothing here is timed - it never lifts itself.

Who sets and clears it: bobert_companion._brain_power_set (voice, and the tray
inbox commands "brain_offline" / "brain_online"). Stdlib only, thread-safe,
never raises. An unreadable path reads as "not offline", so a disk fault can
not silence JARVIS.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import urllib.request

FLAG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "brain_offline.json")

# Set for the successor of a self-restart while the brain is offline: that
# boot is not the owner clicking the startup app, so it must not wake it.
RESTART_ENV = "JARVIS_KEEP_BRAIN_OFFLINE"

SPOKEN_OFFLINE = ("My brain is offline, sir. Say 'wake up' when you want it "
                  "back.")

_LOG_EVERY_S = 60.0
_lock = threading.Lock()
_logged_at: dict = {}
_held = [0]


class BrainOffline(RuntimeError):
    """Raised by the call sites whose contract is to raise, not return None."""


def is_offline() -> bool:
    try:
        return os.path.exists(FLAG_PATH)
    except Exception:
        return False


def blocked(where: str, caller: str = "") -> bool:
    """True when a call that could load a local model must not run now. Logs
    the refusal (names only), at most once a minute per place and caller."""
    if not is_offline():
        return False
    try:
        key = (str(where), str(caller or ""))
        now = time.monotonic()
        with _lock:
            last = _logged_at.get(key)
            due = last is None or (now - last) >= _LOG_EVERY_S
            if due:
                _logged_at[key] = now
        if due:
            print(f"  [brain-offline] refused: {where} call from "
                  f"{caller or 'untagged'}")
    except Exception:
        pass
    return True


def set_offline(source: str = "") -> bool:
    """Take the brain offline. True when the switch is on afterwards."""
    try:
        folder = os.path.dirname(FLAG_PATH)
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix="brain_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"offline": True, "since": time.time(),
                           "by": str(source or "")[:40]}, fh)
            os.replace(tmp, FLAG_PATH)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        with _lock:
            _held[0] = 0
            _logged_at.clear()
    except Exception as e:
        print(f"  [brain-offline] could not set the switch: "
              f"{type(e).__name__}")
    return is_offline()


def set_online() -> bool:
    """Lift the switch. True when the brain was offline and now is not."""
    if not is_offline():
        return False
    try:
        os.remove(FLAG_PATH)
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"  [brain-offline] could not lift the switch: "
              f"{type(e).__name__}")
    return not is_offline()


def note_held() -> None:
    """One notification was filed unsorted because the brain is offline."""
    with _lock:
        _held[0] += 1


def take_held() -> int:
    with _lock:
        n, _held[0] = _held[0], 0
        return n


# The WHOLE utterance has to be the command (a name and a "please" aside), so
# a sentence that only mentions waking up never flips the switch. "Go offline"
# is not here: it already means standby (STANDBY_TRIGGER_PHRASES).
_PRE = r"^(?:(?:hey|ok|okay|alright)\s+)?(?:jarvis\s+)?(?:please\s+)?"
_POST = r"(?:\s+(?:now|again|please|jarvis|sir))*$"
_ONLINE_RE = re.compile(
    _PRE + r"(?:wake\s+up(?:\s+your\s+brain)?|wake\s+your\s+brain(?:\s+up)?"
    r"|(?:turn|switch|bring|put)\s+your\s+brain\s+(?:back\s+)?(?:on|online|up)"
    r"|turn\s+on\s+your\s+brain|brain\s+(?:back\s+)?(?:on|online)"
    r"|(?:come|go)\s+(?:back\s+)?online)" + _POST)
_OFFLINE_RE = re.compile(
    _PRE + r"(?:(?:take|put|turn|shut|switch)\s+your\s+brain\s+"
    r"(?:offline|off|down)|(?:turn|shut|switch)\s+(?:off|down)\s+your\s+brain"
    r"|brain\s+(?:off|offline)|unload\s+your\s+(?:brain|model))"
    + _POST)


def match_command(text) -> "str | None":
    """"online", "offline" or None for a spoken or typed utterance."""
    try:
        t = re.sub(r"[^a-z' ]+", " ", str(text or "").lower())
        t = " ".join(t.split())
    except Exception:
        return None
    if not t or len(t) > 60:
        return None
    if _ONLINE_RE.match(t):
        return "online"
    if _OFFLINE_RE.match(t):
        return "offline"
    return None


def unload_models(base_url: str, timeout_s: float = 15.0) -> "int | None":
    """Ask the Ollama server ON THIS PC to drop every loaded model. Returns
    how many were asked, None when the server is elsewhere or unreachable.
    ``keep_alive: 0`` with no prompt only ever unloads; it cannot load."""
    try:
        base = str(base_url or "").rstrip("/")
        host = re.sub(r"^https?://", "", base).split("/")[0]
        host = host.rsplit(":", 1)[0].strip("[]").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return None
        with urllib.request.urlopen(base + "/api/ps", timeout=5.0) as r:
            loaded = [m.get("name") for m in
                      (json.loads(r.read().decode("utf-8")).get("models")
                       or [])]
        n = 0
        for name in loaded:
            if not name:
                continue
            req = urllib.request.Request(
                base + "/api/generate",
                data=json.dumps({"model": name, "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                r.read()
            n += 1
        return n
    except Exception as e:
        print(f"  [brain-offline] unload failed: {type(e).__name__}")
        return None
