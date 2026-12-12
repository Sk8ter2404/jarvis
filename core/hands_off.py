"""core/hands_off.py - the hands-off fence for background work (Music Phase A).

WHY THIS EXISTS (2026-12-11)
============================
Live, "play some lofi music" opened a new Chrome window, double-clicked
around it with vision four times (moving the owner's mouse on the left
monitor) and pressed the GLOBAL media key as a last try; "play some jazz"
activated and maximized a player window over his work. The owner's rule:
JARVIS never steals focus, moves the mouse, presses global keys or pops a
window to the front to do background work such as music.

``fence(reason)`` is a re-entrant window held by the THREAD that opened it,
with a deadline (``max_s``, so a forgotten fence can never lock the hands
for good). Thread-scoped on purpose (verifier, 2026-12-11): a process-wide
fence refused, for up to ~15 s per music start, any UI action the owner
asked for on another thread at the same time. The music path runs its
hands-capable calls on its own thread (``_open_url_in_browser(media=True)``
starts no placement thread), so the fence still covers all of them. While
it is up on the calling thread the monolith's hands - ``_ui_safe`` (every ui_* call), ``_focus_window_hwnd``,
``_focus_music_window``, ``_ensure_window_visible_maximized``, the
``_media_key_with_focus`` vision click / global key, ``_streaming_go_
fullscreen``, ``_place_new_browser_window_async`` and the ``win.activate()``
in ``_adopt_media_window`` - ask ``refused(name)`` first; a True answer
means "do nothing" and one ``[hands-off] refused <name>`` line is logged.

Under the test suite's hermetic guard a refused call RAISES
(``HandsOffRefused``), so a test that drives a music action into a hand is
loud instead of silently passing.

Pure stdlib; thread-safe; ``refused`` never raises outside the hermetic run.
"""
from __future__ import annotations

import sys
import threading
import time

DEFAULT_MAX_S = 60.0

_lock = threading.Lock()
# One entry per open fence: (token, reason, deadline (time.monotonic()),
# the ident of the thread that opened it).
_open: list = []          # [(token, reason, deadline, thread_ident)]
_token_seq = [0]


class HandsOffRefused(RuntimeError):
    """A hand (focus / mouse / key / window raise) was asked for while the
    hands-off fence was up, inside a hermetic test run."""


def _hermetic() -> bool:
    try:
        hg = sys.modules.get("tools.hermetic_guard")
        return bool(hg is not None and getattr(hg, "_installed", [False])[0])
    except Exception:
        return False


def _prune(now: float) -> None:
    _open[:] = [f for f in _open if f[2] > now]


def active(now=None, thread=None) -> str:
    """The reason of the newest open (unexpired) fence held by ``thread``
    (default: the calling thread), '' when none."""
    try:
        t = time.monotonic() if now is None else float(now)
        me = threading.get_ident() if thread is None else thread
        with _lock:
            _prune(t)
            for f in reversed(_open):
                if f[3] == me:
                    return f[1]
            return ""
    except Exception:
        return ""


def any_active(now=None) -> str:
    """The reason of the newest open fence on ANY thread, '' when none
    (diagnostics only - ``refused`` reads the calling thread's)."""
    try:
        t = time.monotonic() if now is None else float(now)
        with _lock:
            _prune(t)
            return _open[-1][1] if _open else ""
    except Exception:
        return ""


class fence:
    """``with hands_off.fence("play_music"):`` - no hands until it closes or
    ``max_s`` runs out, whichever is first. Re-entrant: nested fences each
    hold their own deadline."""

    def __init__(self, reason: str = "background", max_s: float = DEFAULT_MAX_S):
        self.reason = str(reason or "background")
        try:
            self.max_s = max(0.1, float(max_s))
        except Exception:
            self.max_s = DEFAULT_MAX_S
        self._token = None

    def __enter__(self):
        with _lock:
            _token_seq[0] += 1
            self._token = _token_seq[0]
            _open.append((self._token, self.reason,
                          time.monotonic() + self.max_s,
                          threading.get_ident()))
        return self

    def __exit__(self, *exc):
        with _lock:
            _open[:] = [f for f in _open if f[0] != self._token]
        return False


def refused(name: str) -> bool:
    """True when the calling thread's fence is up: the caller must NOT
    touch focus, mouse, keys or window z-order for ``name``. Logs one line. Raises
    HandsOffRefused instead under the hermetic test guard."""
    why = active()
    if not why:
        return False
    msg = f"  [hands-off] refused {name} (fence: {why})"
    try:
        print(msg, flush=True)
    except Exception:
        pass
    if _hermetic():
        raise HandsOffRefused(msg.strip())
    return True


def reset() -> None:
    """Drop every fence (tests)."""
    with _lock:
        _open.clear()
