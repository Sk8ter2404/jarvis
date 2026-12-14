"""One "still working on it" line for a slow music / video play (v3.0.38,
brief K).

Live 2026-12-13: a play on a cold Chrome said the early mid-task line
("Lining that up, sir.") at ~2.5 s and then nothing for 30+ s while it
retried - the owner noticed nothing said it was still working. A play still
running PROGRESS_DELAY_S after it started now says ONE short line from a
small pool:

  * at most one per request (a claim latch) AND per owner turn (``arm``'s
    ``turn`` key: a retry or a second play in the same turn says nothing
    more), never after the play returned (finished or failed: ``finish``),
    never for a stale request;
  * never over speech: the caller's ``suppressed()`` (his voice, a line
    already playing, mute / standby / focus / DND / night-owl / game) is
    polled; a busy moment waits for a gap up to WINDOW_S past the delay,
    then the line is dropped (a late "still working" is noise).

The watcher runs on its own daemon thread (``run_watch``), speaking through
the caller's ``speak`` - the monolith passes ``_speak``, the same worker-
thread path its mid-task status line uses. Stdlib only, no monolith import;
the clock and sleep are injectable for tests."""
from __future__ import annotations

import random
import threading
import time
from typing import Callable, Optional

DEFAULT_DELAY_S = 13.0
WINDOW_S = 20.0
POLL_S = 0.5

LINES = (
    "Still working on it, sir.",
    "Still on it, sir - the player is taking its time.",
    "Bear with me, sir, it's still loading.",
    "Nearly there, sir - the page is being slow.",
)


class ProgressLine:
    """The per-process latch: one armed request at a time (music plays run
    one after another on the dispatch thread). Thread-safe."""

    def __init__(self, delay_s: float = DEFAULT_DELAY_S,
                 window_s: float = WINDOW_S,
                 clock: Callable[[], float] = time.monotonic):
        self.delay_s = float(delay_s)
        self.window_s = float(window_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._token = 0
        self._started = 0.0
        self._fired = False
        self._done = True
        self._name = ""
        self._turn = None
        self._said_turn = None

    def arm(self, name: str = "", delay_s: Optional[float] = None,
            turn=None) -> int:
        """A new request starts now; returns its token (any older request's
        watcher goes stale). ``turn`` identifies the owner's turn: once a
        line was said for a turn, a later request of the SAME turn (a retry,
        a second play) is armed already spent - never a second line."""
        with self._lock:
            self._token += 1
            self._started = self._clock()
            self._turn = turn
            self._fired = turn is not None and turn == self._said_turn
            self._done = False
            self._name = str(name or "")
            if delay_s is not None:
                self.delay_s = float(delay_s)
            return self._token

    def finish(self, token: Optional[int] = None) -> None:
        """The request returned (played, failed or raised): no line after
        this. ``token`` None finishes whatever is armed."""
        with self._lock:
            if token is None or token == self._token:
                self._done = True

    def elapsed(self) -> float:
        with self._lock:
            return self._clock() - self._started

    def wait_left(self, token: int) -> float:
        """Seconds until the line is due (0 when due now)."""
        with self._lock:
            if token != self._token:
                return 0.0
            return max(0.0, self._started + self.delay_s - self._clock())

    def expired(self, token: int) -> bool:
        """Nothing more to do for ``token``: stale, finished, already said,
        or past its window."""
        with self._lock:
            return (token != self._token or self._done or self._fired
                    or self._clock() > self._started + self.delay_s
                    + self.window_s)

    def claim(self, token: int) -> bool:
        """True exactly once per request, only while it is running and due."""
        with self._lock:
            now = self._clock()
            if (token != self._token or self._done or self._fired
                    or now < self._started + self.delay_s
                    or now > self._started + self.delay_s + self.window_s):
                return False
            self._fired = True
            self._said_turn = self._turn
            return True

    def fired(self) -> bool:
        with self._lock:
            return self._fired


def run_watch(pl: ProgressLine, token: int, *,
              suppressed: Callable[[], Optional[str]],
              speak: Callable[[str], None],
              sleep: Callable[[float], None] = time.sleep,
              pick: Callable[[tuple], str] = random.choice,
              log: Optional[Callable[[str], None]] = None,
              poll_s: float = POLL_S) -> str:
    """Wait until the line is due, then say it once when nothing suppresses
    it; give up when the request finishes or the window passes. Returns the
    line spoken, or ''. Never raises."""
    held = ""
    try:
        while not pl.expired(token):
            left = pl.wait_left(token)
            if left > 0:
                sleep(min(left, max(poll_s, 0.05)))
                continue
            why = suppressed()
            if why:
                held = str(why)
                sleep(poll_s)
                continue
            if not pl.claim(token):
                return ""
            line = pick(LINES)
            _log(log, f"[music-progress] still running after "
                      f"{pl.elapsed():.0f}s: {line}")
            speak(line)
            return line
        if held:
            _log(log, f"[music-progress] no line: held ({held}) until the "
                      f"play ended or the window passed")
        return ""
    except Exception as e:
        _log(log, f"[music-progress] failed: {type(e).__name__}")
        return ""


def voice_live(samples, threshold: float) -> bool:
    """True when the newest mic samples (float, -1..1) are louder than the
    speech ``threshold`` (RMS): someone is talking near the mic. Pure;
    False on no samples or any error."""
    try:
        if samples is None or len(samples) == 0:
            return False
        total = 0.0
        for v in samples:
            total += float(v) * float(v)
        return (total / len(samples)) ** 0.5 > float(threshold)
    except Exception:
        return False


def _log(log, line) -> None:
    try:
        if log is not None:
            log(line)
    except Exception:
        pass
