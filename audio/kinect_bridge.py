"""
kinect_bridge — lazy, graceful Xbox Kinect v2 client.

WHY THIS MODULE EXISTS
======================
The Kinect v2 (`pykinect2` + the Kinect Runtime) is a heavyweight, Windows-only,
single-consumer sensor. Touching it at import time would (a) drag the comtypes /
ctypes Kinect SDK bindings into every JARVIS boot even on machines with no
sensor, and (b) `pykinect2` 0.1.0 does not even *import* unmodified on
Python 3.14. So this bridge mirrors audio/itunes_bridge.py:

  • NOTHING Kinect-related is imported at module load. Every `import` lives
    inside a function, after the enabled-gate. Importing this bridge from
    anywhere — bobert_companion, the face-tracker skill, a voice action — costs
    only a few function definitions.

  • A single PyKinectRuntime is opened lazily on first use and cached behind a
    threading.Lock (the runtime is NOT safe to open twice — the second open
    fails to bind the sensor). All public accessors share that one runtime.

  • Every public accessor returns a graceful sentinel (None / [] / a "not
    available" dict) and NEVER raises to the caller. A missing sensor, an
    absent dependency, or a mid-stream COM hiccup degrades to "I can't see
    through the Kinect right now, sir" rather than crashing the voice loop.

PYKINECT2 ON PYTHON 3.14
========================
`pykinect2` 0.1.0 assumes an older Python/numpy: it calls `time.clock()`
(removed in 3.12), references `numpy.object` (removed in numpy 1.24+), and has
a couple of `assert sizeof(...)` / `_check_version(...)` lines that abort import
on a mismatched comtypes. Rather than edit the installed package on disk (which
a pip reinstall or a fresh machine would wipe), `import_pykinect2()` reads the
package source, regex-patches the offending lines IN MEMORY, and execs the
patched source into freshly-created modules registered in sys.modules. This
exact loader is proven to import and stream on this machine.

CONFIGURATION
=============
`set_enabled(bool)` mirrors core.config.KINECT_ENABLED into the bridge (the same
pattern as itunes_bridge.set_auto_launch). When disabled — the privacy-conscious
default — `get_runtime()` and every accessor short-circuit to the graceful
sentinel WITHOUT opening the sensor. bobert_companion calls set_enabled at
startup next to the other bridge config hooks.

DROP-IN CAPTURE SHIM
====================
`KinectCapture` exposes `.read() -> (ret, bgr_frame)` and `.release()` with the
same shape cv2.VideoCapture gives, so the monolith's _open_capture() can return
one in place of a cv2.VideoCapture and the rest of _face_tracking_thread keeps
working unchanged.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import threading
import time
from typing import Any, Optional


# ─── the proven pykinect2 in-memory patch-loader ──────────────────────────
# Do NOT edit the installed package on disk — patch the source string and
# exec it into fresh modules. This is the EXACT loader validated live on this
# machine (see module docstring).

def _load_patched(name: str, subs):
    """Import `name` from its real source with the (pattern, replacement)
    regex substitutions in `subs` applied to the source first. Cached via
    sys.modules so a second call returns the already-execed module."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise ImportError(name)
    src = open(spec.origin, encoding="utf-8", errors="replace").read()
    for pat, rep in subs:
        src = re.sub(pat, rep, src, flags=re.M)
    mod = importlib.util.module_from_spec(spec)
    # Insert into sys.modules ONLY after a clean exec. The old code registered the
    # half-built module BEFORE exec, so if exec raised (a patch that left the source
    # un-runnable) the broken module stuck in sys.modules and EVERY later
    # import_pykinect2() returned it via the cache short-circuit above — poisoning
    # the whole bridge after one bad load. Register-after-exec; on failure drop any
    # partial entry and re-raise as ImportError so the next call re-attempts cleanly.
    try:
        exec(compile(src, spec.origin, "exec"), mod.__dict__)
    except Exception as e:
        sys.modules.pop(name, None)
        raise ImportError(f"{name}: patched exec failed: "
                          f"{type(e).__name__}: {e}") from e
    sys.modules[name] = mod
    return mod


def import_pykinect2():
    """Return (PyKinectV2, PyKinectRuntime) modules, patched to import on
    Python 3.14 + modern numpy. Raises ImportError if pykinect2 isn't
    installed. Idempotent (sys.modules caches the patched modules)."""
    # Run the package __init__ (harmless, no Kinect contact) so the two
    # submodules resolve. import_module instead of a bare `import pykinect2`
    # so pyflakes doesn't flag an "unused import".
    importlib.import_module("pykinect2")
    _load_patched("pykinect2.PyKinectV2", [
        (r"^(\s*)assert sizeof\(", r"\1pass  # pk2patch: assert sizeof("),
        (r"^(\s*)(.*_check_version\(.*)$", r"\1pass  # pk2patch: \2"),
    ])
    _load_patched("pykinect2.PyKinectRuntime", [
        (r"time\.clock\(", r"time.perf_counter("),
        (r"numpy\.object\b", r"object"),   # newer numpy removed np.object
    ])
    _install_frame_thread_guard(sys.modules["pykinect2.PyKinectRuntime"])
    _install_colour_stats(sys.modules["pykinect2.PyKinectRuntime"])
    return sys.modules["pykinect2.PyKinectV2"], sys.modules["pykinect2.PyKinectRuntime"]


# ─── a runtime's frame thread stops BEFORE its close releases anything ─────
# (v2.0.180). PyKinectRuntime.close() sets its close event and, in the same
# breath, closes that event's handle, drops the frame readers and closes the
# sensor - while its own frame thread (started with _thread, never joined) may
# be in the middle of handle_color_arrived(). Live 2026-10-04 on v2.0.178:
# "AttributeError: 'NoneType' object has no attribute
# 'GetFrameArrivedEventData'" tracebacks from kinect_frame_thread each time the
# stale-stream reset closed a runtime. Python-level here, but the same race
# also lets that thread wait on a CLOSED (and recyclable) handle and run COM
# calls on a sensor that is being closed under it. The guard - installed on the
# class once, by import_pykinect2 - gives every runtime a "frame thread done"
# Event, and makes close() signal the thread first and wait (bounded) for it to
# leave its loop before the original close() tears anything down.
_FRAME_DONE_ATTR = "_bridge_frame_done"
_FRAME_IDENT_ATTR = "_bridge_frame_ident"
_FRAME_THREAD_STOP_S = 1.0


def _signal_close_event(rt) -> bool:
    """Set the runtime's Win32 close event (wakes its frame thread, which
    breaks out of its loop on it). False when it cannot. NEVER raises."""
    try:
        h = getattr(rt, "_close_event", None)
        if not h:
            return False
        import ctypes
        return bool(ctypes.windll.kernel32.SetEvent(h))
    except Exception:
        return False


def _stop_frame_thread(rt, timeout: Optional[float] = None) -> Optional[bool]:
    """Ask a guarded runtime's frame thread to leave its loop and wait for it
    (bounded). True = stopped (or already stopped), False = still running
    after `timeout` (the close then proceeds as before), None = nothing to
    wait for (unguarded runtime, already closed, or called from the frame
    thread itself). NEVER raises."""
    try:
        done = getattr(rt, _FRAME_DONE_ATTR, None)
        if not isinstance(done, threading.Event):
            return None
        if done.is_set():
            return True
        if getattr(rt, _FRAME_IDENT_ATTR, None) == threading.get_ident():
            return None
        if getattr(rt, "_sensor", None) is None:
            return None             # already closed: nothing left to protect
        if not _signal_close_event(rt):
            return False
        if timeout is None:
            timeout = _FRAME_THREAD_STOP_S
        return bool(done.wait(max(0.0, float(timeout))))
    except Exception:   # pragma: no cover - defensive
        return None


def _note_frame_thread_error(e: BaseException) -> None:
    """One line when a runtime's frame thread ends on an exception (it used
    to die with a bare traceback). NEVER raises."""
    try:
        print(f"  [kinect] a runtime's frame thread stopped on "
              f"{type(e).__name__}: {e}{_ms()}")
    except Exception:   # pragma: no cover - print on a closed stream
        pass


def _install_frame_thread_guard(rt_mod) -> bool:
    """Wrap rt_mod.PyKinectRuntime's __init__, kinect_frame_thread and close
    as described above. Idempotent (a second call is a no-op); returns True
    iff it installed the guard now. NEVER raises."""
    try:
        cls = getattr(rt_mod, "PyKinectRuntime", None)
        if cls is None or not isinstance(cls, type):
            return False
        orig_thread = getattr(cls, "kinect_frame_thread", None)
        orig_close = getattr(cls, "close", None)
        orig_init = getattr(cls, "__init__", None)
        if not (callable(orig_thread) and callable(orig_close)
                and callable(orig_init)):
            return False
        if getattr(orig_thread, "_bridge_guarded", False):
            return False

        def __init__(self, *a, **k):
            # Before the original __init__ starts the frame thread.
            setattr(self, _FRAME_DONE_ATTR, threading.Event())
            orig_init(self, *a, **k)

        def kinect_frame_thread(self):
            done = getattr(self, _FRAME_DONE_ATTR, None)
            try:
                setattr(self, _FRAME_IDENT_ATTR, threading.get_ident())
            except Exception:   # pragma: no cover - defensive
                pass
            try:
                orig_thread(self)
            except Exception as e:
                _note_frame_thread_error(e)
            finally:
                if isinstance(done, threading.Event):
                    done.set()

        def close(self):
            _stop_frame_thread(self)
            return orig_close(self)

        for fn, orig in ((__init__, orig_init),
                         (kinect_frame_thread, orig_thread),
                         (close, orig_close)):
            fn.__wrapped__ = orig
            fn._bridge_guarded = True
        cls.__init__ = __init__
        cls.kinect_frame_thread = kinect_frame_thread
        cls.close = close
        return True
    except Exception:   # pragma: no cover - defensive
        return False


# ─── how fast the colour camera REALLY delivers (v3.0.29) ─────────────────
# WHY: with the Kinect as the only camera the tracker got 15-20 fps live, and
# 11-17 it measured ~12 fps with 270-416 ms gaps. Two causes fit and they
# have opposite fixes: (a) the sensor itself in its low-light 15 fps mode
# (auto exposure; the SDK has getters only, so the fix is light), or (b)
# frames lost in software - pykinect2's single frame thread starved inside
# the monolith (the fix is the out-of-process colour publisher,
# tools/kinect_color_publisher.py). Nothing logged which one it was.
#
# WHAT: the colour handler of every runtime counts the frames it really
# copied, and about once a second reads the frame's RelativeTime and its
# ColorCameraSettings FrameInterval / ExposureTime / Gain - GETTERS ONLY, 3-4
# COM calls a second on the frame thread, never a setter. "skipped" = frames
# the sensor's own clock says it produced between two samples minus the ones
# this handler copied. A 66.7 ms interval = the sensor's low-light mode;
# 33.3 ms with fewer than ~30 delivered = software loss.
# log_colour_stats_if_due() prints one '[kinect] colour 30s: ...' line per
# window; core/handtrack_depth.KinectFeed calls it while the tracker runs and
# the publisher child calls it for its own runtime.
COLOUR_STATS_LOG_S = 30.0          # one log line per this many seconds
COLOUR_SAMPLE_S = 1.0              # COM getter sample period (frame thread)
_COLOUR_STATS_ATTR = "_bridge_colour_stats"
_TICKS_PER_MS = 10000.0            # Kinect TimeSpan = 100 ns ticks


# A window older than this many periods when the next line is due is
# thrown away instead of printed (fixer, v3.0.29 review): it would average
# over idle time while the tracker was away, yet still be labelled 30 s.
COLOUR_STATS_STALE_FACTOR = 2.0


class ColourStats:
    """Per-runtime colour delivery counters. note_frame() runs on the
    runtime's frame thread; snapshot() from anywhere. NEVER raises."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._mu = threading.Lock()
        now = clock()
        self.total = 0
        self.last_frame_at = 0.0
        self._win_start = now
        self._win_frames = 0
        self._win_skipped = 0
        self._next_sample = 0.0
        self._last_rel: Optional[tuple] = None    # (RelativeTime ticks, total)
        self.interval_ms: Optional[float] = None
        self.exposure_ms: Optional[float] = None
        self.gain: Optional[float] = None
        self.samples = 0

    def note_frame(self, frame=None) -> None:
        """One colour frame was copied. With `frame` (the SDK's IColorFrame,
        still acquired) the sensor's clock and settings are sampled at most
        every COLOUR_SAMPLE_S."""
        try:
            now = self._clock()
            with self._mu:
                self.total += 1
                self._win_frames += 1
                self.last_frame_at = now
                due = frame is not None and now >= self._next_sample
                if due:
                    self._next_sample = now + COLOUR_SAMPLE_S
                total = self.total
            if due:
                self._sample(frame, total)
        except Exception:   # pragma: no cover - defensive
            pass

    @staticmethod
    def _get(obj, name):
        try:
            return getattr(obj, name)
        except Exception:
            return None

    def _sample(self, frame, total: int) -> None:
        rel = self._get(frame, "RelativeTime")
        settings = self._get(frame, "ColorCameraSettings")
        interval = exposure = gain = None
        if settings is not None:
            interval = self._get(settings, "FrameInterval")
            exposure = self._get(settings, "ExposureTime")
            gain = self._get(settings, "Gain")
        with self._mu:
            self.samples += 1
            try:
                if interval is not None and float(interval) > 0:
                    self.interval_ms = float(interval) / _TICKS_PER_MS
                if exposure is not None and float(exposure) >= 0:
                    self.exposure_ms = float(exposure) / _TICKS_PER_MS
                if gain is not None:
                    self.gain = float(gain)
            except (TypeError, ValueError):
                pass
            try:
                rel = None if rel is None else int(rel)
            except (TypeError, ValueError):
                rel = None
            if rel is None:
                return
            prev = self._last_rel
            self._last_rel = (rel, total)
            if prev is None or not self.interval_ms:
                return
            d_ms = (rel - prev[0]) / _TICKS_PER_MS
            got = total - prev[1]
            if d_ms <= 0 or got < 0:
                return
            expected = int(round(d_ms / self.interval_ms))
            if expected > got:
                self._win_skipped += expected - got

    def snapshot(self, now: Optional[float] = None, reset: bool = False) -> dict:
        """The current window as a dict; reset=True starts a new window."""
        now = self._clock() if now is None else now
        with self._mu:
            span = max(1e-6, now - self._win_start)
            d = {"window_s": round(span, 1), "delivered": self._win_frames,
                 "fps": round(self._win_frames / span, 1),
                 "skipped": self._win_skipped, "total": self.total,
                 "interval_ms": self.interval_ms,
                 "sensor_fps": (round(1000.0 / self.interval_ms, 1)
                                if self.interval_ms else None),
                 "exposure_ms": self.exposure_ms, "gain": self.gain,
                 "samples": self.samples,
                 "last_frame_age_s": (round(max(0.0, now - self.last_frame_at), 2)
                                      if self.last_frame_at else None)}
            if reset:
                self._win_start = now
                self._win_frames = 0
                self._win_skipped = 0
        return d


def format_colour_stats(d: dict, period_s: float = COLOUR_STATS_LOG_S) -> str:
    """'colour 30s: delivered 29.8 fps, sensor interval 33.3 ms, exposure
    10.0 ms, gain 1.00, skipped 2' (unknown values read '?')."""
    def _n(v, fmt):
        return "?" if v is None else format(v, fmt)
    return (f"colour {period_s:.0f}s: delivered {_n(d.get('fps'), '.1f')} fps "
            f"({d.get('delivered', 0)} frames), sensor interval "
            f"{_n(d.get('interval_ms'), '.1f')} ms, exposure "
            f"{_n(d.get('exposure_ms'), '.1f')} ms, gain {_n(d.get('gain'), '.2f')}, "
            f"skipped {d.get('skipped', 0)}")


def _note_colour_frame(rt, frame=None) -> None:
    """The colour handler copied a frame into `rt`'s buffer. NEVER raises."""
    try:
        st = getattr(rt, _COLOUR_STATS_ATTR, None)
        if st is None:
            st = ColourStats()
            setattr(rt, _COLOUR_STATS_ATTR, st)
        st.note_frame(frame)
    except Exception:   # pragma: no cover - defensive
        pass


def _install_colour_stats(rt_mod) -> bool:
    """Wrap rt_mod.PyKinectRuntime.handle_color_arrived so every runtime counts
    its delivered colour frames (see ColourStats). On pykinect2 0.1.0's handler
    (recognised by the calls it makes) the replacement is that handler line for
    line plus the count and the 1 Hz sample, which needs the still-acquired
    frame; any other build gets a count-only wrapper around its own handler.
    Idempotent; True iff it installed now. NEVER raises."""
    try:
        cls = getattr(rt_mod, "PyKinectRuntime", None)
        if cls is None or not isinstance(cls, type):
            return False
        orig = getattr(cls, "handle_color_arrived", None)
        if not callable(orig) or getattr(orig, "_bridge_colour_stats", False):
            return False
        code = getattr(orig, "__code__", None)
        names = getattr(code, "co_names", ()) or ()
        pk2 = (getattr(orig, "__globals__", {}) or {}).get("PyKinectV2") \
            or sys.modules.get("pykinect2.PyKinectV2")
        bgra = getattr(pk2, "ColorImageFormat_Bgra", None)
        faithful = bgra is not None and all(
            n in names for n in ("GetFrameArrivedEventData", "FrameReference",
                                 "AcquireFrame", "CopyConvertedFrameDataToArray"))

        if faithful:
            def handle_color_arrived(self, handle_index):
                ev = self._color_frame_reader.GetFrameArrivedEventData(
                    self._handles[handle_index])
                ref = ev.FrameReference
                try:
                    frame = ref.AcquireFrame()
                    copied = False
                    try:
                        with self._color_frame_lock:
                            frame.CopyConvertedFrameDataToArray(
                                self._color_frame_data_capacity,
                                self._color_frame_data, bgra)
                            # pykinect2's clock (time.clock patched to this)
                            self._last_color_frame_time = time.perf_counter()
                        copied = True
                    except Exception:
                        pass
                    if copied:
                        _note_colour_frame(self, frame)
                    frame = None
                except Exception:
                    pass
                ref = None
                ev = None
        else:
            def handle_color_arrived(self, handle_index):
                before = getattr(self, "_last_color_frame_time", None)
                result = orig(self, handle_index)
                if getattr(self, "_last_color_frame_time", None) != before:
                    _note_colour_frame(self, None)
                return result

        handle_color_arrived.__wrapped__ = orig
        handle_color_arrived._bridge_colour_stats = True
        handle_color_arrived._bridge_faithful = faithful
        cls.handle_color_arrived = handle_color_arrived
        return True
    except Exception:   # pragma: no cover - defensive
        return False


def colour_stats(rt=None) -> Optional[dict]:
    """The open runtime's colour delivery window (ColourStats.snapshot), or
    None (no runtime, or no frame counted yet). Opens nothing. NEVER raises."""
    try:
        rt = _runtime[0] if rt is None else rt
        st = getattr(rt, _COLOUR_STATS_ATTR, None) if rt is not None else None
        return None if st is None else st.snapshot()
    except Exception:   # pragma: no cover - defensive
        return None


def log_colour_stats_if_due(now: Optional[float] = None, rt=None,
                            period_s: float = COLOUR_STATS_LOG_S,
                            log=print) -> str:
    """Print '[kinect] colour 30s: ...' once the open runtime's window is
    `period_s` old, and start the next window. Returns the line ('' when not
    due). Cheap when not due (one lock, a subtraction). Opens nothing. NEVER
    raises."""
    try:
        rt = _runtime[0] if rt is None else rt
        st = getattr(rt, _COLOUR_STATS_ATTR, None) if rt is not None else None
        if st is None:
            return ""
        now = st._clock() if now is None else now
        age = now - st._win_start
        if age < period_s:
            return ""
        if age > COLOUR_STATS_STALE_FACTOR * period_s:
            # Nobody asked for a line for a long while (the tracker was away,
            # or this is the first call after a start): the window spans the
            # idle time, so its fps and 'skipped' would describe hours, not a
            # 30 s slice, and could point at the wrong fix. Start afresh and
            # say nothing; the next line covers a true period.
            st.snapshot(now, reset=True)
            return ""
        d = st.snapshot(now, reset=True)
        # Label the line with the window it really covers (normally ~30 s).
        line = "  [kinect] " + format_colour_stats(
            d, d.get("window_s") or period_s) + _ms()
        log(line)
        return line
    except Exception:   # pragma: no cover - defensive
        return ""


# ─── configuration hook ───────────────────────────────────────────────────

_ENABLED: bool = False


def set_enabled(enabled: bool) -> None:
    """Mirror core.config.KINECT_ENABLED into the bridge. When False (the
    privacy-conscious default) the sensor is never opened. Called by
    bobert_companion at startup, next to itunes_bridge.set_auto_launch."""
    global _ENABLED
    _ENABLED = bool(enabled)
    if not _ENABLED:
        # Opting out should also tear down a runtime opened by a prior
        # enabled session so the sensor LED goes dark immediately, and stop the
        # always-on body-frame pump (PART B).
        stop_body_pump()
        close()
    else:
        # Opting in starts the always-on body-frame pump (singleton-guarded) so
        # the body stream can't go quiet once warmed (PART B). Safe to call
        # repeatedly — it no-ops when a pump is already running.
        start_body_pump()


def get_enabled() -> bool:
    return _ENABLED


# ─── the process-wide camera open gate (core/camera_gate.py) ──────────────
# The monolith builds ONE CameraGate and hands it here before set_enabled().
# Every PyKinectRuntime() open asks it first, so the Kinect obeys the same
# per-device backoff, boot stagger and USB-storm cool-down as the webcams:
# the sensor sits behind the same chained hubs, and the stale-stream reopen
# below (every BODY_STALE_RESET_SEC while both streams are quiet) was one of
# the openers hammering them during the 2026-09-29 hub-reset storm.
# None (the default, and every unit test of this module) means no gate: the
# bridge behaves exactly as it did before the gate existed.
_open_gate: list = [None]
_GATE_KEY = "kinect"
_GATE_COMPONENT = "kinect-bridge"
# A refused open is remembered until the gate said to ask again, so the 30 Hz
# pump does not re-ask every tick. Monotonic, like the negative cache.
_gate_hold_until = [0.0]
# ...but for at most this long (R11). The gate's answer can be half an hour or
# more (a sensor that dies on every open, a doubled storm cool-down), and the
# owner can lift it early ("use the Kinect again"): asking the gate once a
# minute costs a dict lookup, and the gate - not this cache - still decides
# when the sensor is actually opened.
_GATE_REASK_MAX_S = 60.0
_GATE_ERR_PREFIX = "Kinect open held by the camera gate"
# note_frame is a dict update, but the pump runs at 30 Hz; once a second is
# plenty for a 60 s "sustained healthy" rule.
_gate_frame_noted_at = [0.0]


def _ms() -> str:
    """" @HH:MM:SS.mmm" suffix for sensor open/reset lines (the session log
    stamps whole seconds; ordering an open against a USB hub reset needs the
    millisecond). NEVER raises."""
    try:
        t = time.time()
        return (" @" + time.strftime("%H:%M:%S", time.localtime(t))
                + ".%03d" % (int(t * 1000.0) % 1000))
    except Exception:
        return ""


# ─── the Kinect runtime SERVICE (2026-09-29) ──────────────────────────────
# The Kinect v2 runtime delivers frames through a Windows service,
# "KinectMonitor". On the owner's desk it has been Stopped / Manual since
# 2026-09-04, so every open "succeeded" into a runtime that never streamed and
# the preview logged "color frame was None" 1,253 times in one day. The bridge
# now asks the Service Control Manager (read-only: SC_MANAGER_CONNECT +
# SERVICE_QUERY_STATUS) before opening; when the service is stopped it says so
# ONCE and does not touch the sensor until the service runs again. It NEVER
# starts the service itself - that is the owner's call (no watchdogs).
_KINECT_SERVICE_NAME = "KinectMonitor"
_SERVICE_RECHECK_S = 60.0
_SERVICE_DOWN_PREFIX = "the Kinect runtime service"
_service_down = [False]
_service_said = [False]


def _query_kinect_service_state() -> Optional[str]:
    """'running' / 'stopped' / 'pending' / 'missing', or None when it cannot
    be asked (not Windows, no advapi32, access error). Read-only. NEVER
    raises."""
    try:
        import ctypes
        from ctypes import wintypes
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
    except Exception:
        return None
    try:
        class _SS(ctypes.Structure):
            _fields_ = [(n, wintypes.DWORD) for n in (
                "type", "state", "controls", "exit", "svc_exit", "check",
                "wait")]
        adv.OpenSCManagerW.restype = ctypes.c_void_p
        adv.OpenSCManagerW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p,
                                       wintypes.DWORD]
        adv.OpenServiceW.restype = ctypes.c_void_p
        adv.OpenServiceW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p,
                                     wintypes.DWORD]
        adv.QueryServiceStatus.argtypes = [ctypes.c_void_p,
                                           ctypes.POINTER(_SS)]
        adv.CloseServiceHandle.argtypes = [ctypes.c_void_p]
        scm = adv.OpenSCManagerW(None, None, 0x0001)        # CONNECT
        if not scm:
            return None
        try:
            svc = adv.OpenServiceW(scm, _KINECT_SERVICE_NAME, 0x0004)  # QUERY
            if not svc:
                return "missing" if ctypes.get_last_error() == 1060 else None
            try:
                st = _SS()
                if not adv.QueryServiceStatus(svc, ctypes.byref(st)):
                    return None
                return {1: "stopped", 4: "running"}.get(int(st.state),
                                                          "pending")
            finally:
                adv.CloseServiceHandle(svc)
        finally:
            adv.CloseServiceHandle(scm)
    except Exception:
        return None


def service_down() -> bool:
    """True while the bridge knows the Kinect runtime service is stopped (so
    callers can stay quiet instead of logging every missing frame)."""
    return bool(_service_down[0])


def gate_held() -> bool:
    """True while the camera gate's refusal of a Kinect open still stands and
    no runtime is open - the OTHER "deliberately closed" state, next to
    service_down() (2026-10-01: the preview logged "color frame was None"
    every 10 s through each 30-60 min dies-on-open hold, 365 lines in one
    session; the [camera-gate] lines already say why). An open runtime that
    has gone stale is NOT held: its missing frames are real signal. NEVER
    raises."""
    try:
        return _runtime[0] is None and _gate_held_error() is not None
    except Exception:
        return False


def _service_blocks_open() -> Optional[str]:
    """The error to return instead of opening, or None to go ahead. Logs the
    stopped state ONCE, and its end once. NEVER raises."""
    try:
        state = _query_kinect_service_state()
    except Exception:
        state = None
    if state == "stopped":
        _service_down[0] = True
        if not _service_said[0]:
            _service_said[0] = True
            print(f"  [kinect] {_SERVICE_DOWN_PREFIX} '{_KINECT_SERVICE_NAME}' "
                  f"is STOPPED, so the sensor cannot deliver any frames. JARVIS "
                  f"is not opening the Kinect and will not start the service "
                  f"itself; it re-checks quietly every "
                  f"{_SERVICE_RECHECK_S:.0f}s.{_ms()}")
        return (f"{_SERVICE_DOWN_PREFIX} '{_KINECT_SERVICE_NAME}' is not "
                f"running (Stopped) - no Kinect frames until it is started")
    if _service_down[0]:
        _service_down[0] = False
        _service_said[0] = False
        print(f"  [kinect] {_SERVICE_DOWN_PREFIX} '{_KINECT_SERVICE_NAME}' is "
              f"{state or 'no longer reported stopped'} - opening the sensor "
              f"again.{_ms()}")
    return None


def set_open_gate(gate) -> None:
    """Install (or, with None, remove) the camera open gate. NEVER raises."""
    _open_gate[0] = gate
    _gate_hold_until[0] = 0.0


def _gate_call(method: str, *args, **kwargs):
    """Call ``method`` on the installed gate; None when there is no gate or it
    raised. The gate never raises by contract - this is belt and braces."""
    g = _open_gate[0]
    if g is None:
        return None
    try:
        return getattr(g, method)(*args, **kwargs)
    except Exception:
        return None


def _gate_note_frame() -> None:
    """Tell the gate the sensor is delivering (throttled to 1/s)."""
    if _open_gate[0] is None:
        return
    now = time.monotonic()
    if (now - _gate_frame_noted_at[0]) < 1.0:
        return
    _gate_frame_noted_at[0] = now
    _gate_call("note_frame", _GATE_KEY)


def _gate_held_error() -> Optional[str]:
    """The remembered refusal while it still stands, else None."""
    if _gate_hold_until[0] and time.monotonic() < _gate_hold_until[0]:
        err = _open_error[0]
        if err and err.startswith(_GATE_ERR_PREFIX):
            return err
    return None


# ─── joint-name map (PyKinectV2.JointType_* indices → friendly names) ─────
# Hard-coded so get_bodies() can return readable joint keys without importing
# PyKinectV2 just to read its constants. Index order matches the SDK enum
# (verified against the installed PyKinectV2.py).
_JOINT_NAMES = (
    "spine_base", "spine_mid", "neck", "head",
    "shoulder_left", "elbow_left", "wrist_left", "hand_left",
    "shoulder_right", "elbow_right", "wrist_right", "hand_right",
    "hip_left", "knee_left", "ankle_left", "foot_left",
    "hip_right", "knee_right", "ankle_right", "foot_right",
    "spine_shoulder", "hand_tip_left", "thumb_left",
    "hand_tip_right", "thumb_right",
)
_JOINT_COUNT = len(_JOINT_NAMES)   # 25


# ─── hand-state map (PyKinectV2.HandState_* indices → friendly names) ──────
# The Kinect v2 reports a discrete OPEN/CLOSED/LASSO grip per hand alongside the
# skeleton (body.hand_right_state / hand_left_state — verified against the
# installed PyKinectRuntime, which sets these ints on each KinectBody). Mapped
# to lowercase strings here so callers (the air-mouse skill) read "open" /
# "closed" without importing PyKinectV2 just for its enum. Index order matches
# the SDK enum: 0 Unknown, 1 NotTracked, 2 Open, 3 Closed, 4 Lasso. We collapse
# NotTracked → "unknown" since both mean "no reliable grip this frame".
_HAND_STATE_NAMES = {
    0: "unknown",   # HandState_Unknown
    1: "unknown",   # HandState_NotTracked (no usable grip → treat as unknown)
    2: "open",      # HandState_Open
    3: "closed",    # HandState_Closed
    4: "lasso",     # HandState_Lasso (two-finger "pointer"; not used by v1)
}


def _hand_state_name(raw: Any) -> str:
    """Map a raw Kinect hand-state int to a friendly lowercase name. Anything
    unexpected (None, out-of-range, non-int) degrades to "unknown" — this is a
    pure helper that, like the rest of the bridge, never raises."""
    try:
        return _HAND_STATE_NAMES.get(int(raw), "unknown")
    except (TypeError, ValueError):
        return "unknown"


# ─── singleton runtime (cached behind a lock) ─────────────────────────────
# Module-list wrapping so the lock-guarded mutators can reassign without a
# `global`. _runtime[0] is the live PyKinectRuntime (or None). _negative_until
# briefly caches an "unavailable" verdict so available() doesn't re-probe the
# SDK on every call when there's no sensor.
_lock = threading.RLock()
_runtime: list[Any] = [None]
_open_error: list[Optional[str]] = [None]
_negative_until = [0.0]            # monotonic; available() negative-cache expiry
# Shortened from 30s: the sensor re-arrival latency (the owner plugging the Kinect
# back in / a prior holder releasing it) should be felt within a few seconds, not
# blocked for half a minute. clear_negative_cache() lets a caller bypass it
# outright when it knows the sensor just (re)appeared.
_NEGATIVE_CACHE_SEC = 5.0
# A just-hard-killed prior instance can still hold the sensor when we reopen;
# PyKinectRuntime() then returns a live object that never streams a frame.
# Verify real frames arrive and retry so a restart can't latch a dead runtime.
_OPEN_STREAM_RETRIES = 4
_OPEN_STREAM_RETRY_SEC = 1.5
# Longer negative cache specifically for a WEDGED sensor (opened but streamed
# no frames through the full retry gauntlet — e.g. held by KStudioHostService
# or a USB-stalled stack). The full gauntlet costs tens of seconds; live
# 2026-07-10 it ran on the VOICE loop for camera_status/air_mouse_on and
# tripped the main-loop watchdog THREE times (~60-70s stalls each). Once it
# has failed completely, fail FAST for this long before trying again.
# clear_negative_cache() still bypasses it (device-refresh / replug paths).
_WEDGED_CACHE_SEC = 90.0
# Guards the UNLOCKED open/verify/retry work so two callers don't both pound the
# (single-consumer) sensor with concurrent PyKinectRuntime() opens. The publish of
# the winning runtime still happens under _lock; this only serialises the slow
# verify so the loser waits for the winner instead of racing it (M2).
#
# reset_if_body_stale HOLDS IT TOO, from dropping a dead runtime until that
# runtime is closed (2026-10-02). Every PyKinectRuntime binds the ONE
# process-wide sensor (GetDefaultKinectSensor) and its close() calls
# IKinectSensor::Close() on it, which is NOT reference-counted: measured
# 2026-10-02 16:34 (scratchpad kinect_lab/shared_close_probe.py), two runtimes
# held the same sensor pointer and closing the first stopped the second's
# colour, body and depth frames at once (30/30/30 frames in the second before,
# 0/0/0 in the 2 s after). The reset used to null the cell, release its lock,
# talk to the camera gate and only THEN close the old handle - so a 30 Hz
# poller could open a fresh runtime in between and have it killed by our own
# close, a JARVIS-made "stream died on open".
_open_attempt_lock = threading.Lock()
# What a caller is told while reset_if_body_stale holds the open lock. NOT a
# failed open: it earns no negative-cache cooldown (see _publish_open_failure),
# so the reopen follows the moment the old handle is closed. Carries the
# "open already in progress" marker so the dashboard's Kinect tile reads it as
# an open in flight, not a failure (tools/web_interface._KINECT_OPEN_IN_PROGRESS).
_RESET_IN_PROGRESS = ("Kinect open already in progress - the stale-stream "
                      "reset is closing the old runtime")
# True only while reset_if_body_stale holds the open lock. A flag of its own,
# not the shared error cell: a torn-down runtime must still read exactly as it
# did (open False, no recorded error) once the reset is over - the
# dashboard's not_open_no_error rung depends on it.
_reset_in_progress = [False]
# Failed opens that TOUCHED the sensor (its constructor raised, or the stream
# verify gauntlet got no frames) used to be silent - only the negative cache
# remembered them, so a log could not tell "nothing opened it" from "an open
# failed" (2026-10-02 diagnosis). Logged once per distinct reason per
# _OPEN_FAIL_SAY_AGAIN_S.
_OPEN_FAIL_SAY_AGAIN_S = 600.0
_open_fail_said: dict = {}         # reason -> monotonic when it was logged


# ─── PER-BODY FIELDS THE BRIDGE USED TO THROW AWAY (2026-09-04 capability audit)
# The installed PyKinectRuntime's KinectBody carries MORE than joints + grip, and
# _parse_body_frame read only `is_tracked`, `tracking_id`, `joints` and
# `hand_*_state`. Verified present on this build by reading the installed source
# (site-packages/pykinect2/PyKinectRuntime.py, class KinectBody): it also sets
# `hand_left_confidence`, `hand_right_confidence`, `clipped_edges`, `lean`,
# `lean_tracking_state`, `is_restricted` and `engaged` on every tracked body.
#
# The two that matter here:
#
#  * hand_*_confidence (TrackingConfidence_Low=0 / _High=1). The v2 grip
#    classifier publishes its OWN confidence precisely because a low-confidence
#    open/closed call is close to a coin flip. The bridge reported the grip at
#    face value, so a low-confidence "closed" reached the air-mouse's click /
#    fist-latch path indistinguishable from a high-confidence one — a direct
#    candidate for the owner's "it false-fires when I'm still". Surfaced as a
#    field (NOT silently gated: see HAND_CONFIDENCE_GATE below) so consumers can
#    weigh it and so the rate can finally be MEASURED on this desk.
#
#  * clipped_edges (FrameEdge_Right=1 / _Left=2 / _Top=4 / _Bottom=8). The SDK
#    telling us the body is running off the edge of the frustum. This is the
#    honest explanation for a whole class of "tracking is unreliable" that no
#    software fix can cure — a joint outside the FOV is GUESSED, not measured.
#    The owner sits ~0.6-0.9 m from the sensor (measured from the live session
#    log: "about 2 feet back" / "about 3 feet out"), which is at/below the v2
#    body-tracking envelope, so clipping is expected to be common. Surfacing it
#    lets JARVIS say "you're too close, sir" instead of silently degrading.
_FRAME_EDGE_BITS = (("right", 1), ("left", 2), ("top", 4), ("bottom", 8))

# When True, a grip the SDK flags LOW-confidence is reported as "unknown" (the
# sentinel every consumer already handles as "no reliable grip this frame")
# rather than as open/closed. Left OFF by default: the live low-confidence RATE
# on this desk has never been measured, and if it is high this would silently
# stop clicks working. Flip it only with a measured before/after — get_bodies()
# now carries hand_*_conf so that measurement is a log-parse away.
HAND_CONFIDENCE_GATE = False


def _hand_confidence_name(raw: Any) -> str:
    """Map a raw Kinect TrackingConfidence int to "low"/"high", or "unknown"
    when the attribute is absent (an older build / a test fake) or unusable.
    Pure; never raises."""
    try:
        if raw is None:
            return "unknown"
        v = int(raw)
    except (TypeError, ValueError):
        return "unknown"
    if v == 0:
        return "low"
    if v == 1:
        return "high"
    return "unknown"


def _grip_with_confidence(raw_state: Any, conf: str) -> str:
    """The friendly grip name for a raw HandState int, collapsed to "unknown"
    when the SDK flagged the classification LOW-confidence *and*
    HAND_CONFIDENCE_GATE is on. With the gate off (the default) this is exactly
    _hand_state_name, so behaviour is unchanged until the rate is measured.
    Pure; never raises."""
    name = _hand_state_name(raw_state)
    if HAND_CONFIDENCE_GATE and conf == "low" and name in ("open", "closed", "lasso"):
        return "unknown"
    return name


def _clipped_edges(raw: Any) -> dict:
    """Decode a Kinect `clipped_edges` bitfield into
    {"right": bool, "left": bool, "top": bool, "bottom": bool, "any": bool}.
    All False (and any=False) when the attribute is absent or unusable, so a
    build/fake without it degrades to "not clipped" rather than raising."""
    out = {name: False for name, _bit in _FRAME_EDGE_BITS}
    out["any"] = False
    try:
        if raw is None:
            return out
        v = int(raw)
    except (TypeError, ValueError):
        return out
    for name, bit in _FRAME_EDGE_BITS:
        out[name] = bool(v & bit)
    out["any"] = any(out[name] for name, _b in _FRAME_EDGE_BITS)
    return out


def _joint_state_counts(joints: dict) -> dict:
    """Tracking-state census for one parsed joint dict:
    {"tracked": n, "inferred": n, "not_tracked": n, "total": n}.

    This is the number the 2026-09-04 telemetry audit had to infer indirectly.
    Parsing 33 live session logs (219,000+ air-mouse telemetry lines) showed the
    controlling HAND joint failing the fully-tracked floor on 12-58% of frames in
    which the BODY itself was tracked (36.6% in the 2026-09-04 session, 47.4%
    across the 68,649-sample 2026-08-08 session) — the gate cannot even be
    computed on those frames, which is what "one-hand tracking feels unreliable"
    actually is. Exposing the census per body makes that measurable directly
    instead of by inference. Pure; never raises."""
    out = {"tracked": 0, "inferred": 0, "not_tracked": 0, "total": 0}
    try:
        for j in (joints or {}).values():
            out["total"] += 1
            try:
                st = int(j[3])
            except (TypeError, ValueError, IndexError):
                st = 0
            if st >= 2:
                out["tracked"] += 1
            elif st == 1:
                out["inferred"] += 1
            else:
                out["not_tracked"] += 1
    except Exception:   # pragma: no cover - defensive: malformed joints dict
        pass
    return out


def clear_negative_cache() -> None:
    """Forget any cached 'sensor unavailable' verdict so the very next available()/
    get_runtime() re-probes the SDK immediately instead of waiting out the negative
    cache. Call this when the sensor is known to have just (re)appeared. NEVER
    raises."""
    _negative_until[0] = 0.0
    _open_error[0] = None


def _frame_source_flags(pk2):
    """Color | Body | Depth | Infrared — the full set the bridge streams."""
    return (pk2.FrameSourceTypes_Color | pk2.FrameSourceTypes_Body
            | pk2.FrameSourceTypes_Depth | pk2.FrameSourceTypes_Infrared)


def _runtime_streams(rt, timeout_sec: float = 2.5,
                     require_color: bool = True) -> bool:
    """True if a freshly-opened runtime delivers the required frame(s) within
    timeout_sec. A sensor still held by a releasing prior instance opens but never
    streams — catch that so we retry instead of caching a dead runtime.

    require_color (the preview-keep-alive fix): when True we require a COLOR frame
    specifically (the preview is color-backed), so a reopen that yields BODY-but-no-
    COLOR is REJECTED and retried rather than cached as "good" — which is exactly
    how the old reopen left color cold (it accepted body-only) and the skeleton
    stayed dark while gestures worked. We still also accept color when body lags, so
    a color-live runtime always passes. require_color=False keeps the old
    color-OR-body behaviour for callers that don't need the preview."""
    end = time.monotonic() + timeout_sec
    saw_body = False
    while time.monotonic() < end:
        try:
            if rt.has_new_color_frame():
                return True
            # Track body so a no-color (require_color False) caller still passes.
            if rt.has_new_body_frame():
                saw_body = True
                if not require_color:
                    return True
        except Exception:
            return False
        time.sleep(0.05)
    # Timed out without a color frame. Only honour a body-only stream when the
    # caller didn't require color (require_color True → reject so the open retries).
    return saw_body and not require_color


# ─── NEVER CLOSE A RUNTIME UNDER A READER (v2.0.180) ─────────────────────
# Every bridge read of a runtime (get_color_bgr, get_depth, get_infrared_gray,
# the body read, the coordinate-mapper calls) runs inside _reading(rt), and
# _safe_close_runtime - the ONE way the bridge releases a runtime (close(),
# the stale-stream reset, a lost open race, a failed verify) - first waits
# (bounded) until no reader is inside it. A reader also refuses a runtime
# that is no longer the published one: once a reset or close has dropped it
# from _runtime[0], nothing starts a new read on it. With the installed
# pykinect2 the getters already copy under the runtime's own frame lock, so
# today this guards COM calls (the mapper) and the close/read interleaving;
# _owned_frame makes the copy a bridge guarantee rather than a property of
# one pykinect2 build.
_inflight_cv = threading.Condition(threading.Lock())
_inflight: dict = {}               # id(runtime) -> readers inside it now
_CLOSE_DRAIN_S = 1.0
_FRAME_LOCK_WAIT_S = 0.5


class _reading:
    """``with _reading(rt) as live:`` - `live` is False (and the body must
    not touch rt) when rt is no longer the published runtime."""
    __slots__ = ("rt", "ok")

    def __init__(self, rt):
        self.rt = rt
        self.ok = False

    def __enter__(self) -> bool:
        with _inflight_cv:
            if self.rt is None or _runtime[0] is not self.rt:
                return False
            k = id(self.rt)
            _inflight[k] = _inflight.get(k, 0) + 1
            self.ok = True
        return True

    def __exit__(self, *_exc) -> bool:
        if self.ok:
            self.ok = False
            with _inflight_cv:
                k = id(self.rt)
                n = _inflight.get(k, 0) - 1
                if n <= 0:
                    _inflight.pop(k, None)
                    _inflight_cv.notify_all()
                else:
                    _inflight[k] = n
        return False


def _drain_readers(rt, timeout: Optional[float] = None) -> bool:
    """Wait (bounded, _CLOSE_DRAIN_S by default) until no reader is inside
    `rt`. True = none left, False = timed out (logged; the close then
    proceeds as it always did). NEVER raises."""
    try:
        if timeout is None:
            timeout = _CLOSE_DRAIN_S
        k = id(rt)
        end = time.monotonic() + max(0.0, float(timeout))
        with _inflight_cv:
            while _inflight.get(k, 0) > 0:
                left = end - time.monotonic()
                if left <= 0:
                    print(f"  [kinect] closing a runtime with "
                          f"{_inflight.get(k, 0)} reader(s) still inside it "
                          f"after {timeout:.1f}s{_ms()}")
                    return False
                _inflight_cv.wait(left)
        return True
    except Exception:   # pragma: no cover - defensive
        return False


def _owns_memory(arr) -> bool:
    """True when numpy array `arr` (or the array it views) owns its buffer -
    numpy memory, not a runtime's ctypes buffer. NEVER raises."""
    try:
        import numpy as np
        b = arr
        for _ in range(64):
            base = getattr(b, "base", None)
            if base is None:
                return bool(b.flags.owndata)
            if not isinstance(base, np.ndarray):
                return False
            b = base
        return False
    except Exception:
        return False


def _owned_frame(rt, flat, lock_attr: str):
    """`flat` as memory the runtime can neither free nor overwrite: as-is
    when it already owns its buffer (pykinect2 0.1.0's getters numpy.copy
    under the runtime's frame lock), else copied HERE under that same frame
    lock (bounded wait). None when it cannot be copied. NEVER raises."""
    if flat is None:
        return None
    try:
        import numpy as np
        if isinstance(flat, np.ndarray) and _owns_memory(flat):
            return flat
        lock = getattr(rt, lock_attr, None)
        acquire = getattr(lock, "acquire", None)
        if callable(acquire):
            if not acquire(True, _FRAME_LOCK_WAIT_S):
                return None
            try:
                return np.array(flat, copy=True)
            finally:
                lock.release()
        return np.array(flat, copy=True)
    except Exception:
        return None


def _safe_close_runtime(rt) -> None:
    """THE way the bridge releases a runtime: wait for readers inside it to
    leave, then close it (the guarded close stops its frame thread first -
    see _install_frame_thread_guard). NEVER raises."""
    if rt is None:
        return
    _drain_readers(rt)
    try:
        close = getattr(rt, "close", None)
        if callable(close):
            close()
    except Exception:  # pragma: no cover - defensive: older builds lack close()
        pass


def _publish_runtime(rt) -> Any:
    """Adopt `rt` as the shared runtime under _lock, or — if another caller already
    published one while we were verifying (the race a second accessor loses) — close
    OUR loser and return the established winner. Returns the live runtime that is now
    in _runtime[0]. Seeds both staleness clocks + starts the body pump on a genuine
    fresh open (M1). NEVER raises."""
    with _lock:
        if _runtime[0] is not None and _runtime[0] is not rt:
            winner = _runtime[0]
            adopt_loser = True
        else:
            _runtime[0] = rt
            _open_error[0] = None
            # Seed BOTH staleness clocks so the freshly-verified runtime gets a full
            # window to stream before any stale-reset could fire (the verify already
            # confirmed a color frame, so color is live right now).
            now0 = time.monotonic()
            _last_body_frame_at[0] = now0
            _last_color_frame_at[0] = now0
            # Seed the per-stream seen-cells from THIS runtime's current frame
            # times: a reopened instance must neither register a spurious "new
            # frame" off its just-verified first frames nor be masked by the dead
            # instance's older perf_counter stamps (perf_counter is process-wide,
            # so cross-instance comparisons are meaningless).
            _last_depth_frame_at[0] = now0
            _clear_link_watch()
            for _attr, _cell in (("_last_color_frame_time", _color_time_seen),
                                 ("_last_body_frame_time", _body_time_seen),
                                 ("_last_depth_frame_time", _depth_time_seen)):
                try:
                    _cell[0] = float(getattr(rt, _attr, 0.0) or 0.0)
                except (TypeError, ValueError):
                    _cell[0] = 0.0
            winner = rt
            adopt_loser = False
    if adopt_loser:
        # A peer won the race; release our redundant handle so the sensor isn't
        # held twice. Outside the lock — close() can block on a half-dead handle.
        _safe_close_runtime(rt)
    else:
        # The bridge is now STREAMING the sensor: tell the camera gate, so no
        # other in-process opener (the self-diagnostic's Media Foundation scan
        # reaches the Kinect as MSMF index 0) takes a second handle on it.
        _gate_call("hold", _GATE_KEY, _GATE_COMPONENT)
        # Fresh open → make sure the always-on body pump is running so the body pipe
        # is kept warm (it only flows while something reads it). start_body_pump is
        # singleton-guarded + no-ops when disabled, so this is safe to call here as
        # well as from set_enabled(True) (M1).
        _ensure_pump_alive()
    return winner


def _open_runtime_locked():
    """Open (or return the cached) PyKinectRuntime. Returns (runtime, None) or
    (None, reason).

    Despite the name (kept for call-site stability) this NO LONGER does its slow
    work under _lock (M2): the old version held _lock across up to 2.5 s of stream
    verification × 4 attempts × 1.5 s sleeps (~16 s worst case), blocking EVERY
    accessor and the voice loop on a single hiccup. Now the verify/retry/sleep runs
    UNLOCKED (serialised only against other openers by _open_attempt_lock) and we
    re-acquire _lock just to publish the winning runtime — so a concurrent
    get_presence()/get_bodies() that finds _runtime[0] already set never waits on
    the opener at all."""
    # Fast path: already open. A plain read of the single-cell list is atomic under
    # the GIL, so this common case needs no lock.
    rt0 = _runtime[0]
    if rt0 is not None:
        return rt0, None
    if not _ENABLED:
        return None, ("Kinect is disabled — set KINECT_ENABLED = True to "
                      "enable (it's off by default for privacy).")
    # Serialise the slow open so two callers don't both hammer the single-consumer
    # sensor with concurrent opens. Whoever loses the lock re-checks the cache on
    # entry and rides the winner's published runtime.
    #
    # BOUNDED ACQUIRE (2026-07-14 audit). This was a plain `with
    # _open_attempt_lock:`. The locked body runs a retry gauntlet —
    # _OPEN_STREAM_RETRIES (4) attempts, each a 2.5 s stream-verify plus a 1.5 s
    # sleep — so a WEDGED sensor holds the lock for up to ~16 s. The always-on
    # 30 Hz body pump calls get_runtime() and enters that gauntlet; when the
    # owner then says "camera status" the VOICE THREAD's get_runtime() blocked on
    # this acquire for the rest of the gauntlet, because the negative cache that
    # would fast-fail it isn't published until the FIRST failed open completes.
    # A second caller now fails fast instead: the pump will publish the runtime
    # (or the negative verdict) shortly, and the next call rides it.
    got = _open_attempt_lock.acquire(timeout=0.5)
    if not got:
        rt0 = _runtime[0]
        if rt0 is not None:
            return rt0, None
        if _reset_in_progress[0]:
            return None, _RESET_IN_PROGRESS
        return None, (_open_error[0] or "Kinect open already in progress")
    try:
        rt0 = _runtime[0]
        if rt0 is not None:
            return rt0, None
        try:
            pk2, rt_mod = import_pykinect2()
        except ImportError:
            return None, "pykinect2 not installed — pip install pykinect2"
        except Exception as e:   # pragma: no cover - patch-loader compile/exec failure
            return None, f"pykinect2 failed to load: {type(e).__name__}: {e}"
        # THE RUNTIME SERVICE: a stopped KinectMonitor means no frames can ever
        # arrive, so do not open (and do not count a failure) - see
        # _service_blocks_open. Said once; re-checked every _SERVICE_RECHECK_S.
        _svc_err = _service_blocks_open()
        if _svc_err:
            return None, _svc_err
        # THE CAMERA OPEN GATE, asked only now: past the cached-runtime fast
        # path, past the enabled check, holding the open-attempt lock and with
        # the SDK importable - i.e. only when a PyKinectRuntime() is really
        # about to touch the sensor. A refusal is remembered until the gate's
        # wait_s so the 30 Hz pump does not re-ask every tick.
        if _open_gate[0] is not None:
            d = _gate_call("begin", _GATE_KEY, _GATE_COMPONENT)
            if d is not None and not d.allowed:
                _ask_in = min(max(0.5, float(d.wait_s)), _GATE_REASK_MAX_S)
                _gate_hold_until[0] = time.monotonic() + _ask_in
                return None, (f"{_GATE_ERR_PREFIX} ({d.reason}: {d.detail}); "
                              f"asking again in {_ask_in:.0f}s")
        opened = False
        try:
            last = None
            for _attempt in range(_OPEN_STREAM_RETRIES):
                try:
                    rt = rt_mod.PyKinectRuntime(_frame_source_flags(pk2))
                except Exception as e:
                    return None, f"could not open Kinect sensor: {type(e).__name__}: {e}"
                if _runtime_streams(rt):
                    winner = _publish_runtime(rt)
                    opened = winner is not None
                    # EVERY open says so (v3.0.29): a first-try open used to
                    # write nothing, so a session log could not show when the
                    # sensor came up, or how often it was reopened.
                    if _attempt:
                        print(f"  [kinect] sensor live after {_attempt + 1} open attempts{_ms()}")
                    else:
                        print(f"  [kinect] sensor live (first open attempt){_ms()}")
                    return winner, None
                last = "opened but no frames streaming"
                _safe_close_runtime(rt)
                time.sleep(_OPEN_STREAM_RETRY_SEC)
            return None, (f"Kinect opened but streamed no frames after "
                          f"{_OPEN_STREAM_RETRIES} attempts ({last}); sensor may be "
                          f"held by another process")
        finally:
            if _open_gate[0] is not None:
                _gate_call("end", _GATE_KEY, _GATE_COMPONENT, opened)
    finally:
        _open_attempt_lock.release()


def get_runtime() -> tuple[Any, Optional[str]]:
    """Return (PyKinectRuntime, None) with Color|Body|Depth|Infrared open, or
    (None, reason) if disabled / unavailable. Never raises.

    No longer wraps the open in _lock: _open_runtime_locked() now does its own fine-
    grained locking (a brief publish under _lock, the slow verify under a separate
    open-attempt lock) so this accessor no longer blocks every other caller for the
    whole open (M2).

    NEGATIVE-CACHED (2026-07-10): available() already failed fast after a bad
    open, but get_runtime() — what the ACTION handlers call — re-ran the full
    open/verify/retry gauntlet on every call. With a wedged sensor (held by
    KStudioHostService / USB-stalled: opens but never streams) that put tens of
    seconds on the VOICE loop per kinect-touching action and tripped the
    main-loop watchdog repeatedly. Now a completed-but-failed open is remembered
    for _WEDGED_CACHE_SEC and callers get the honest failure instantly."""
    rt0 = _runtime[0]
    if rt0 is not None:
        return rt0, None
    held = _gate_held_error()
    if held:
        return None, held
    now = time.monotonic()
    if now < _negative_until[0] and _open_error[0]:
        return None, _open_error[0]
    rt, err = _open_runtime_locked()
    if rt is None and err:
        _publish_open_failure(err)
    return rt, err


def _publish_open_failure(err: str) -> None:
    """Record a failed open into the SHARED negative-cache cells, picking the
    right cooldown. Both get_runtime() and available() go through here so the
    cooldown policy can't diverge between them.

    This existed inline in get_runtime() only; available() had its own copy that
    ALWAYS wrote the short _NEGATIVE_CACHE_SEC — so on a WEDGED sensor (opens but
    streams no frames) an available() call (fired ~30 Hz by the air-mouse /
    two-hand pollers, and on the voice thread by kinect_status / who_is_here /
    air_mouse_on) would overwrite get_runtime()'s intended 90 s wedged cooldown
    with 5 s, re-arming the ~16 s open gauntlet every few seconds and letting it
    land back on the voice loop. Disabled-by-config is cheap to re-check, so it
    earns no cooldown; only a real failed open (import/open error, or the
    expensive wedged no-frames verify) does. 2026-07-14 bug-hunt."""
    if err.startswith(_RESET_IN_PROGRESS):
        # Not a failure: the stale-stream reset is closing the old handle
        # (it holds the open lock for that). Nothing is latched and nothing
        # cooled down - the next ask reopens at once.
        return
    _open_error[0] = err
    if "disabled" in err:
        return
    if err.startswith(_GATE_ERR_PREFIX):
        # The gate already said when to ask again (_gate_hold_until). Laying
        # the 5 s negative cache over a 2 s stagger would only delay the
        # sensor for no reason.
        return
    if err.startswith(_SERVICE_DOWN_PREFIX):
        # The runtime service is stopped: nothing changes until someone starts
        # it, so re-check at the service cadence, not every 5 s.
        _negative_until[0] = time.monotonic() + _SERVICE_RECHECK_S
        return
    cool = _WEDGED_CACHE_SEC if "no frames" in err else _NEGATIVE_CACHE_SEC
    _negative_until[0] = time.monotonic() + cool
    if err.startswith(_SENSOR_OPEN_FAILURES):
        _say_open_failure(err, cool)


# The two failures that mean an open REALLY touched the sensor (see the
# returns in _open_runtime_locked). Import / disabled / gate / service / "in
# progress" never reached it.
_SENSOR_OPEN_FAILURES = ("could not open Kinect sensor", "Kinect opened but")


def _say_open_failure(err: str, cool: float) -> None:
    """Log a failed sensor open once per reason per _OPEN_FAIL_SAY_AGAIN_S.
    NEVER raises."""
    try:
        now = time.monotonic()
        said = _open_fail_said.get(err)
        if said is not None and 0.0 <= now - said < _OPEN_FAIL_SAY_AGAIN_S:
            return
        _open_fail_said[err] = now
        print(f"  [kinect] open failed: {err} - not retrying for "
              f"{cool:.0f}s{_ms()}")
    except Exception:   # pragma: no cover - defensive: print on a closed stream
        pass


def available() -> tuple[bool, str]:
    """(True, "") if pykinect2 is importable AND a sensor opens; else
    (False, reason). The negative verdict is cached briefly so callers (the
    presence poller, kinect_status) don't re-probe the SDK every call when no
    sensor is attached. A positive result is NOT cached here — the live
    runtime in _runtime[0] is the cache."""
    if _runtime[0] is not None:
        # Sensor is open. Make sure the body pump that keeps the body pipe warm is
        # actually alive — if its thread died, restart it so we don't sit on an open
        # runtime whose body stream silently quiesced with nothing reading it (H2).
        _ensure_pump_alive()
        return True, ""
    held = _gate_held_error()
    if held:
        return False, held
    now = time.monotonic()
    if now < _negative_until[0] and _open_error[0]:
        return False, _open_error[0]
    rt, err = _open_runtime_locked()
    if rt is not None:
        return True, ""
    # Shared cooldown policy — a wedged (no-frames) open earns the long
    # _WEDGED_CACHE_SEC here too, so an available() call can't stomp the 90 s
    # cooldown get_runtime() set down to 5 s. 2026-07-14 bug-hunt.
    _publish_open_failure(err or "Kinect unavailable")
    if err and err.startswith(_RESET_IN_PROGRESS):
        return False, err               # told, never latched (see above)
    return False, _open_error[0]


# ─── frame accessors ──────────────────────────────────────────────────────
# Each grabs the latest frame if the sensor has one new, reshapes it, and
# returns a numpy array (or None). numpy/cv2 are imported lazily inside the
# functions so module import stays dependency-free on a sensorless / CI host.

# BRIDGE-DERIVED FRESHNESS (2026-07-21 audit: "staleness/self-heal is a no-op").
# The installed pykinect2 build assigns `_last_color_frame_access` /
# `_last_body_frame_access` as bare LOCALS inside its get_last_* methods (no
# `self.`), so has_new_color_frame()/has_new_body_frame() — which compare the
# advancing `self._last_*_frame_time` against the never-updated __init__ access
# stamp — are permanently True once ONE frame of that stream has ever arrived.
# Everything the bridge built on those flags (the `had_new` color stamp, the
# body `pending` gate, both staleness clocks, and thus reset_if_body_stale) was
# therefore a no-op on a wedged/unplugged sensor: frozen frames served forever,
# presence asserting a departed person, no self-heal reopen. The
# `_last_*_frame_time` attrs ARE trustworthy — handle_*_arrived() advances them
# only on real frame arrival — so the bridge now tracks its own last-consumed
# frame time per stream and derives "a genuinely new frame is pending" from the
# time ADVANCING past that stamp. On runtimes without the timestamp attrs (test
# fakes / foreign builds) the helper degrades to the has_new_* flag, keeping
# clear-on-read builds working unchanged.
_color_time_seen = [0.0]           # last _last_color_frame_time this bridge served
_body_time_seen = [0.0]            # last _last_body_frame_time this bridge consumed
# DEPTH was the LAST stream still trusting the installed build's broken
# has_new_depth_frame() (2026-09-04 audit): the 2026-07-21 fix converted color
# and body to bridge-derived freshness and left get_depth() on the sticky flag,
# so a wedged/unplugged sensor kept re-serving the SAME frozen depth buffer
# forever and kinect_status kept reporting "depth" as a live stream. Same cell
# pattern, same helper — the stream now reports its own honest freshness.
_depth_time_seen = [0.0]           # last _last_depth_frame_time this bridge served
_last_depth_frame_at = [0.0]       # monotonic of the last DELIVERED depth frame


def _frame_time_advanced(rt, time_attr: str, flag_attr: str,
                         cell: list) -> tuple[bool, Optional[float]]:
    """(advanced, t) for one stream: `advanced` is True iff a GENUINELY new
    frame is pending — the runtime's `time_attr` (e.g. _last_color_frame_time)
    has advanced past `cell[0]`, the last value this bridge consumed. `t` is the
    runtime's current frame time so the CALLER can stamp `cell[0] = t` when it
    actually serves/consumes the frame (None when the attr is absent/unusable,
    in which case the verdict came from the `flag_attr` readiness flag fallback
    and there is nothing to stamp). NEVER raises."""
    try:
        t = getattr(rt, time_attr, None)
        if t is not None:
            try:
                t = float(t)
            except (TypeError, ValueError):
                t = None
        if t is None:
            # No usable timestamp on this build → trust the readiness flag
            # (correct on clear-on-read builds and the test fakes).
            flag = getattr(rt, flag_attr, None)
            return (bool(flag()) if callable(flag) else False), None
        return (t > cell[0]), t
    except Exception:   # pragma: no cover - defensive: odd runtime attr
        return False, None


def get_color_bgr(require_new: bool = True):
    """Latest color frame as a (1080, 1920, 3) BGR uint8 ndarray, or None.

    The Kinect delivers a flat uint8 of length 8294400 = 1920*1080*4 in BGRA
    order; we reshape to (1080,1920,4) and drop the alpha → BGR (what cv2
    expects).

    require_new=True (default) returns None when no frame has arrived since the
    last call — right for one-shot callers (ask_vision, get_color_png). The
    KinectCapture shim passes require_new=False so a poll faster than the
    sensor's ~30 fps still yields the most recent frame instead of a spurious
    read-failure (the monolith's face-track loop treats None as a dropped
    frame and escalates to a webcam-reopen)."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    try:
        import numpy as np
        # Capture whether a genuinely NEW color frame is pending BEFORE we read the
        # buffer (H1). get_last_color_frame() re-serves the SAME buffer for a
        # require_new=False peek even when nothing new arrived, so stamping the color
        # clock on every byte-returning call (as the old code did) kept
        # _last_color_frame_at fresh forever — including on the ~30 Hz pump's
        # require_new=False prime — so "color is stale" could NEVER become true on a
        # fully-dead sensor and the both-plane stale-reset never fired. Stamp ONLY
        # when had_new; still SERVE the re-served buffer for require_new=False peeks.
        # `had_new` is BRIDGE-DERIVED from _last_color_frame_time advancing (see
        # _frame_time_advanced): the installed build's has_new_color_frame() is
        # permanently True after the first frame ever, which silently defeated
        # this whole gate (2026-07-21 audit).
        # Inside _reading (v2.0.180): no close/reset releases rt while we
        # read it, and a runtime a reset already dropped is not read at all.
        # _owned_frame: the frame leaves here as OUR memory, never a view of
        # the runtime's buffer.
        with _reading(rt) as live:
            if not live:
                return None
            had_new, ct = _frame_time_advanced(
                rt, "_last_color_frame_time", "has_new_color_frame",
                _color_time_seen)
            if require_new and not had_new:
                return None
            flat = _owned_frame(rt, rt.get_last_color_frame(),
                                "_color_frame_lock")
        if flat is None:
            return None
        arr = np.asarray(flat, dtype=np.uint8)
        if arr.size != 1920 * 1080 * 4:
            return None
        bgra = arr.reshape((1080, 1920, 4))
        # Stamp the COLOR staleness clock ONLY on a real new frame (the preview-keep-
        # alive fix): a re-served stale buffer must NOT count as the color stream
        # being live, or the both-plane stale-reset can never fire (H1). Also stamp
        # the seen-cell in BOTH require_new modes (the ~30 Hz pump prime is the
        # usual warmer) so a frozen frame time reads as consumed exactly once.
        if had_new:
            if ct is not None:
                _color_time_seen[0] = ct
            note_color_frame_seen()
        return bgra[:, :, :3]   # BGRA → BGR (drop alpha)
    except Exception:   # pragma: no cover - defensive: mid-stream frame glitch
        return None


def _small_bgra_from_runtime(rt, width: int, height: int):
    """The runtime's latest colour frame resized to width x height, still BGRA,
    as OUR memory. Zero-copy on pykinect2 0.1.0: a numpy view of the runtime's
    own colour buffer (_color_frame_data) is read by cv2.resize while the
    runtime's colour lock is held (bounded wait), so the 8.3 MB frame is never
    copied and the SDK's frame thread is never handed a half-read buffer. Any
    other build (and the test fakes): its getter's copy, then the resize.
    None when there is no frame or the lock could not be had. Caller holds
    _reading(rt). NEVER raises."""
    try:
        import numpy as np
        import cv2
        n = 1920 * 1080 * 4
        data = getattr(rt, "_color_frame_data", None)
        cap = getattr(getattr(rt, "_color_frame_data_capacity", None), "value", None)
        lock = getattr(rt, "_color_frame_lock", None)
        if (data is not None and cap == n and callable(getattr(lock, "acquire", None))
                and not isinstance(data, np.ndarray)):
            if not lock.acquire(True, _FRAME_LOCK_WAIT_S):
                return None
            try:
                view = np.ctypeslib.as_array(data, shape=(n,)).reshape((1080, 1920, 4))
                small = cv2.resize(view, (int(width), int(height)),
                                   interpolation=cv2.INTER_AREA)
                del view
            finally:
                lock.release()
            return small
        flat = _owned_frame(rt, rt.get_last_color_frame(), "_color_frame_lock")
        if flat is None:
            return None
        arr = np.asarray(flat, dtype=np.uint8)
        if arr.size != n:
            return None
        return cv2.resize(arr.reshape((1080, 1920, 4)), (int(width), int(height)),
                          interpolation=cv2.INTER_AREA)
    except Exception:   # pragma: no cover - defensive: mid-stream glitch / no cv2
        return None


def color_small_from_runtime(rt, width: int = 640, height: int = 360,
                             mirror: bool = True):
    """`rt`'s latest colour frame as a small BGR array (resize, then convert,
    then flip when `mirror`), or None. NO freshness bookkeeping and no
    published-runtime check: for a caller that owns `rt` itself (the
    out-of-process colour publisher, tools/kinect_color_publisher.py).
    In-process readers use get_color_small. NEVER raises."""
    try:
        import cv2
        small = _small_bgra_from_runtime(rt, width, height)
        if small is None:
            return None
        bgr = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
        return cv2.flip(bgr, 1) if mirror else bgr
    except Exception:   # pragma: no cover - defensive
        return None


def get_color_small(width: int = 640, height: int = 360, mirror: bool = True,
                    require_new: bool = False):
    """The latest colour frame as a small (height, width, 3) BGR uint8 array,
    or None (v3.0.29, the hand tracker's feed). Same freshness bookkeeping as
    get_color_bgr (stamps the colour clock and the seen-cell only on a genuinely
    new frame; require_new as there), but resize-before-convert: the resize runs
    on the 1080p BGRA buffer itself (zero-copy, see _small_bgra_from_runtime),
    then only the small frame is converted to BGR and flipped. Measured on the
    desktop: 9.6 ms (8.3 MB copy + mirror copy) -> about 1.1 ms a frame.

    mirror=True flips it left-right: the SDK's colour image is MIRRORED, so
    True returns the sensor's TRUE orientation (what the hand tracker's
    segment carries, core/handtrack_depth.KINECT_COLOR_MIRRORED). NEVER
    raises."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    try:
        import cv2
        with _reading(rt) as live:
            if not live:
                return None
            had_new, ct = _frame_time_advanced(
                rt, "_last_color_frame_time", "has_new_color_frame",
                _color_time_seen)
            if require_new and not had_new:
                return None
            small = _small_bgra_from_runtime(rt, width, height)
        if small is None:
            return None
        if had_new:
            if ct is not None:
                _color_time_seen[0] = ct
            note_color_frame_seen()
        bgr = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)
        return cv2.flip(bgr, 1) if mirror else bgr
    except Exception:   # pragma: no cover - defensive: mid-stream frame glitch
        return None


def frame_clock(stream: str) -> Optional[float]:
    """The runtime's own arrival clock for "color" or "depth" (the value
    ``_frame_time_advanced`` compares), or None. A pure attribute read: it
    opens nothing, consumes no frame and takes no lock, so a poller can ask "is
    this a NEW frame?" before paying for the 8 MB copy (core/handtrack_depth,
    2026-10-15). NEVER raises."""
    if stream not in ("color", "depth"):
        return None
    try:
        rt = _runtime[0]
        if rt is None:
            return None
        v = getattr(rt, f"_last_{stream}_frame_time", None)
        return None if v is None else float(v)
    except Exception:   # pragma: no cover - defensive: odd runtime attr
        return None


def get_color_png():
    """Latest color frame encoded as PNG bytes (for ask_vision), or None."""
    bgr = get_color_bgr()
    if bgr is None:
        return None
    try:
        import cv2
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            return None
        return bytes(buf.tobytes())
    except Exception:   # pragma: no cover - defensive: cv2 encode failure
        return None


def get_infrared_gray():
    """Latest infrared frame as an 8-bit (424, 512) grayscale ndarray for
    night-vision, or None. IR arrives as 512*424 uint16; we normalise to
    uint8 so it's directly viewable / encodable.

    NB: the installed pykinect2 0.1.0 build does NOT actually wire up the
    infrared stream — its __init__ never subscribes an IR reader and
    handle_infrared_arrived() is a stub, so there is no get_last_infrared_frame
    getter and no IR buffer to read. This therefore returns None on this build
    (verified live). The accessor is kept (and reads via getattr) so it starts
    working automatically if a fuller pykinect2 build that exposes IR is later
    installed — color, depth, and body all work today."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    try:
        import numpy as np
        # Probe BOTH the readiness check AND the getter defensively (M4): this build
        # lacks get_last_infrared_frame entirely, and a build that wires one but not
        # the other would have made the old code (which probed only the getter but
        # called has_new_infrared_frame directly) AttributeError into the broad
        # except — indistinguishable from "no frame". Bail cleanly if EITHER is
        # missing so a partial IR build degrades to None rather than a swallowed
        # raise.
        getter = getattr(rt, "get_last_infrared_frame", None)
        has_new = getattr(rt, "has_new_infrared_frame", None)
        if not callable(getter) or not callable(has_new):
            return None
        with _reading(rt) as live:      # see get_color_bgr (v2.0.180)
            if not live:
                return None
            if not has_new():
                return None
            flat = _owned_frame(rt, getter(), "_infrared_frame_lock")
        if flat is None:
            return None
        arr = np.asarray(flat, dtype=np.uint16)
        if arr.size != 512 * 424:
            return None
        frame = arr.reshape((424, 512))
        # Normalise the 16-bit IR to 8-bit. A fixed >>8 crushes the contrast
        # (IR rarely uses the top byte), so scale by the actual max.
        peak = int(frame.max())
        if peak <= 0:
            return frame.astype(np.uint8)
        scaled = (frame.astype(np.float32) * (255.0 / peak))
        return scaled.clip(0, 255).astype(np.uint8)
    except Exception:   # pragma: no cover - defensive: mid-stream frame glitch
        return None


def get_depth(require_new: bool = False):
    """Latest depth frame as a (424, 512) uint16 ndarray of MILLIMETRES, or None.

    0 is the sensor's "no return" sentinel (too near, too far, specular, shadowed)
    and MUST be excluded before any arithmetic — every depth consumer in this
    module masks it.

    require_new=False (the default) serves the most recent buffer, which is what
    a poller faster than the sensor's 30 Hz wants; require_new=True returns None
    unless a GENUINELY new frame has arrived since the bridge last served one.

    FRESHNESS (2026-09-04 audit — the last stale duplicate of the 2026-07-21 fix):
    this used to gate on `rt.has_new_depth_frame()`. On the INSTALLED pykinect2
    build that flag is permanently True once one depth frame has ever arrived —
    `get_last_depth_frame()` assigns `_last_color_frame_access` as a bare LOCAL
    (no `self.`, and note it stamps the COLOR name, a second bug in the same
    line), so the access stamp the flag compares against never advances. Color
    and body were converted to bridge-derived freshness in July; depth was
    missed, so a dead sensor kept re-serving one frozen 512x424 buffer and
    skills/kinect_vision.kinect_status kept announcing "depth" as a live stream.
    Depth now uses the same _frame_time_advanced helper and stamps its own
    delivery clock, so get_stream_health() can tell the truth about it."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    try:
        import numpy as np
        with _reading(rt) as live:      # see get_color_bgr (v2.0.180)
            if not live:
                return None
            had_new, dt = _frame_time_advanced(
                rt, "_last_depth_frame_time", "has_new_depth_frame",
                _depth_time_seen)
            if require_new and not had_new:
                return None
            flat = _owned_frame(rt, rt.get_last_depth_frame(),
                                "_depth_frame_lock")
        if flat is None:
            return None
        arr = np.asarray(flat, dtype=np.uint16)
        if arr.size != 512 * 424:
            return None
        # Stamp ONLY on a real new frame (mirrors get_color_bgr): a re-served
        # frozen buffer must never read as "the depth stream is alive".
        if had_new:
            if dt is not None:
                _depth_time_seen[0] = dt
            _last_depth_frame_at[0] = time.monotonic()
        return arr.reshape((424, 512))
    except Exception:   # pragma: no cover - defensive: mid-stream frame glitch
        return None


def get_stream_health() -> dict:
    """Honest per-stream liveness for the diagnostics / voice layer. NEVER raises.

        {"open": bool,                  # a runtime is currently published
         "color_pending": bool,         # the SDK has a NEW frame we have not served
         "body_pending":  bool,
         "depth_pending": bool,
         "color_age_s": float | None,   # since the bridge last SERVED a new frame
         "body_age_s":  float | None,
         "depth_age_s": float | None,
         "infrared": "unsupported",     # always: see get_infrared_gray()
         "enabled": bool,               # KINECT_ENABLED as mirrored by set_enabled
         "open_error": str | None,      # last failed-open reason, None when healthy
         "cooldown_s": float,           # seconds left on the negative cache (0 = none)
         "pump_alive": bool,            # the always-on body pump thread is running
         "ts": <monotonic>}

    TWO DIFFERENT QUESTIONS, and conflating them is how the old probe lied:

      *_pending is POLL-INDEPENDENT PROOF the stream is arriving right now. It
      reads the runtime's own arrival timestamp (`_last_<stream>_frame_time`,
      advanced ONLY by handle_*_arrived) against the last value this bridge
      served. Non-consuming: it does not read or clear a frame, so it never
      steals the body frame from the pump.

      *_age_s is how long since the BRIDGE last handed a genuinely new frame to
      a caller — which for DEPTH only advances when something actually calls
      get_depth() (nothing polls depth on a schedule; body has the 30 Hz pump
      and color is primed by it). A large depth age therefore means "nobody
      asked recently", NOT necessarily "the sensor is dead". Use *_pending for
      liveness, *_age_s for "how fresh is what I would get back".

    WHY THIS EXISTS: skills/kinect_vision.kinect_status probes liveness by
    calling each accessor and checking for a non-None return. On this pykinect2
    build a frozen buffer returns bytes forever (the sticky has_new_* flags),
    so that probe reported "color, depth" on a sensor that had stopped
    streaming — the exact class of lie the 2026-07-21 audit found for color and
    body and missed for depth. None for an age means no frame of that stream
    has been served since this runtime was published.

    WHY THE FOUR NON-STREAM KEYS (2026-09-04). ``open == False`` with every
    *_pending False and every *_age_s None is the SAME reading for four
    completely different situations - Kinect switched off, pykinect2 missing,
    the sensor object refusing to construct, and "opened but streamed no
    frames" (the plugged-in-but-unpowered / held-by-another-process case). The
    only symbol that separates them is ``_open_error[0]``, which had no public
    accessor at all, so a caller either guessed or reached into a private cell.
    ``cooldown_s`` is a SECOND, independent fingerprint of the wedged case (only
    a no-frames open earns _WEDGED_CACHE_SEC; import/ctor failures get the short
    _NEGATIVE_CACHE_SEC and disabled earns none), and ``pump_alive`` separates a
    hardware fault from "our own worker thread died". All four are pure cell
    reads - no lock, no I/O, no open attempt - so a UI poll can ask this
    question safely; calling available()/get_runtime() instead would drag the
    caller into the ~16 s open gauntlet that tripped the main-loop watchdog on
    2026-07-10.

    ``open_error`` is None both when the sensor is HEALTHY and when nothing has
    tried to open it yet. A caller that needs to tell those apart must also read
    ``open``: (open False, open_error None) means NOT YET PROBED, not "failed".
    """
    now = time.monotonic()
    out = {"open": _runtime[0] is not None,
           "color_pending": False, "body_pending": False, "depth_pending": False,
           "color_age_s": None, "body_age_s": None, "depth_age_s": None,
           "infrared": "unsupported", "ts": now}
    # The four discriminators, in their OWN try block: an odd runtime object in
    # the per-stream loop below must never cost us the failure REASON, which is
    # the single field that tells "no sensor" apart from "sensor there, no
    # frames". None of these touches the runtime at all.
    try:
        out["enabled"] = bool(_ENABLED)
        out["open_error"] = _open_error[0]
        out["cooldown_s"] = round(max(0.0, _negative_until[0] - now), 2)
        out["pump_alive"] = _pump_is_alive()
    except Exception:   # pragma: no cover - defensive: cells swapped by a test
        out.setdefault("enabled", False)
        out.setdefault("open_error", None)
        out.setdefault("cooldown_s", 0.0)
        out.setdefault("pump_alive", False)
    rt = _runtime[0]
    try:
        for key, cell, seen, time_attr, flag_attr in (
                ("color", _last_color_frame_at, _color_time_seen,
                 "_last_color_frame_time", "has_new_color_frame"),
                ("body", _last_body_frame_at, _body_time_seen,
                 "_last_body_frame_time", "has_new_body_frame"),
                ("depth", _last_depth_frame_at, _depth_time_seen,
                 "_last_depth_frame_time", "has_new_depth_frame")):
            at = float(cell[0] or 0.0)
            if at > 0.0:
                out[f"{key}_age_s"] = round(max(0.0, now - at), 2)
            if rt is not None:
                advanced, _t = _frame_time_advanced(rt, time_attr, flag_attr, seen)
                out[f"{key}_pending"] = bool(advanced)
    except Exception:   # pragma: no cover - defensive: odd runtime / clock cell
        return out
    return out


# ─── body / skeleton tracking ─────────────────────────────────────────────
# SHARED BODY-FRAME CACHE (see get_bodies()): the body PUMP is the single reader
# of the sensor's single-consumer body frame; it parses bodies ONCE per frame
# into _body_cache with a monotonic stamp in _body_cache_at, and every consumer
# reads the cache (no per-frame competition). _body_cache is None until the first
# successful read; [] is a valid cached "no bodies tracked" value (distinct from
# None = never populated). BODY_CACHE_FRESH_SEC bounds how old a cache entry may
# be and still be served before a consumer falls back to a direct read.
BODY_CACHE_FRESH_SEC = 0.30        # serve cache stamped within this window
# The pump-alive raw-cache fallback (in _read_and_cache_bodies) exists to bridge
# the ~33 ms one-tick race with the pump, NOT to keep serving a body the pump
# dropped seconds ago when it stalls (GC / CUDA contention — all documented on
# this box). Bound that peek by age so a stalled-but-alive pump degrades to "no
# one present" instead of a departed-person phantom. Modest so it still absorbs
# the intended one-tick race; deliberately NOT BODY_STALE_RESET_SEC (4 s, far too
# loose for a presence/grip signal). (2026-07-15 ghost audit — CONFIRMED vector)
_RAW_CACHE_FALLBACK_MAX_SEC = 0.5
_body_cache: list[Any] = [None]    # last parsed bodies (None=cold, []=none tracked)
_body_cache_at = [0.0]             # monotonic stamp of the last cache populate
_body_cache_lock = threading.Lock()


def _store_bodies_cache(bodies: list, now: Optional[float] = None) -> None:
    """Publish a freshly-parsed body list to the shared cache with a monotonic
    stamp. Holds a tiny lock so a consumer reading the two cells never sees a
    torn (bodies, stamp) pair. NEVER raises."""
    ts = time.monotonic() if now is None else now
    with _body_cache_lock:
        _body_cache[0] = bodies
        _body_cache_at[0] = ts


def _get_cached_bodies(now: Optional[float] = None) -> Optional[list]:
    """Return the cached bodies if they were stamped within BODY_CACHE_FRESH_SEC,
    else None (cold or stale → the caller does a one-shot read). Returns a SHALLOW
    COPY of the list so a consumer can't mutate the shared cache; the per-body
    dicts are read-only by contract. NEVER raises."""
    n = time.monotonic() if now is None else now
    with _body_cache_lock:
        bodies = _body_cache[0]
        ts = _body_cache_at[0]
    if bodies is None:
        return None
    if (n - ts) > BODY_CACHE_FRESH_SEC:
        return None
    return list(bodies)


def _read_and_cache_bodies(consume: bool = True) -> list[dict]:
    """The body-frame reader. NEVER raises.

    consume=True (the PUMP only): when a new body frame is pending, read it ONCE
    (which CLEARS has_new_body_frame), parse it, publish to the shared cache, and
    stamp the staleness clock; return the freshly-parsed bodies. This is the SOLE
    path that actually consumes the sensor's single-consumer body frame.

    consume=False (get_bodies()'s cold/stale FALLBACK): a non-pump consumer must NOT
    steal the body frame from the pump + the other consumers (H3). The body frame is
    single-consumer — get_last_body_frame() clears the new-frame flag — so a
    consumer that consumed it here would blank the pump and every other poller that
    tick. So when consume=False: if the PUMP is alive, NEVER clear the flag — serve
    the cache (even marginally stale: the pump will refresh it within ~33 ms) and
    leave the pending frame for the pump. Only when NO pump is alive (a lone consumer
    with nothing else reading) does consume=False fall through to a real read, so a
    pump-less caller still isn't left blind.

    When no NEW frame is pending either way, return the last cached bodies if still
    fresh (so a direct caller racing the pump still gets data), else []."""
    rt, _ = get_runtime()
    if rt is None:
        return []
    try:
        # BRIDGE-DERIVED pending (2026-07-21 audit): the installed build's
        # has_new_body_frame() is permanently True after the first frame ever
        # (bare-local access-stamp bug), which made this gate re-parse the frozen
        # _body_frame_bodies and re-stamp the staleness clock forever on a wedged
        # sensor. Derive "a new frame is pending" from _last_body_frame_time
        # advancing past what we last consumed; degrade to the flag on builds
        # without the timestamp attr (see _frame_time_advanced).
        pending, bt = _frame_time_advanced(
            rt, "_last_body_frame_time", "has_new_body_frame", _body_time_seen)
        if not pending:
            # No new frame to consume this tick — serve a still-fresh cache so two
            # readers in the same frame don't see []; else nothing to report.
            fresh = _get_cached_bodies()
            return fresh if fresh is not None else []
        if not consume and _pump_is_alive():
            # A new frame IS pending but we're a non-consuming fallback and the pump
            # is alive: do NOT steal the frame. Serve the cache if we have anything
            # at all (even past the freshness window — the pump refreshes it next
            # tick); only fall to [] when the cache is genuinely cold. We deliberately
            # peek the raw cache cell here (not _get_cached_bodies, which drops a
            # stale entry) so a consumer racing one tick ahead of the pump still gets
            # the last bodies instead of a spurious [].
            with _body_cache_lock:
                cached = _body_cache[0]
                ts = _body_cache_at[0]
            # AGE-BOUND the raw peek: fine to serve the last bodies for the one-tick
            # race, but a stalled pump must not keep asserting a departed person for
            # seconds. Past the cap, report "no bodies" rather than a phantom.
            if cached is not None and (time.monotonic() - ts) <= _RAW_CACHE_FALLBACK_MAX_SEC:
                return list(cached)
            return []
        # We ARE going to consume the frame (the pump, or a pump-less lone consumer).
        # Stamp the seen-cell ONLY on this consume path (the H3 non-consuming
        # fallback above leaves the frame — and the cell — pending for the pump)
        # and the staleness clock (PART B) so an actively-read, healthy stream
        # never trips the stale-reset, then take the single frame (clears the flag).
        if bt is not None:
            _body_time_seen[0] = bt
        note_body_frame_seen()
        with _reading(rt) as live:      # see get_color_bgr (v2.0.180)
            frame = rt.get_last_body_frame() if live else None
        if not live:
            # A reset/close dropped this runtime: no frame, and nothing fed
            # to the shared stabiliser (a fake "no body" would release a drag).
            return []
    except Exception:   # pragma: no cover - defensive: mid-stream readiness/getter glitch
        return []
    bodies = _parse_body_frame(frame)
    # KINECT_GHOST_FILTER_ENABLED (default OFF = this returns bodies as is):
    # drop bodies that cannot be a person in the room, before any consumer
    # sees the frame. See filter_ghost_bodies.
    bodies = filter_ghost_bodies(bodies)
    # Cache it AND advance the shared hand stabiliser exactly once for this
    # real frame (get_tracked_frame) - see publish_body_frame.
    publish_body_frame(bodies)
    return bodies


def _joint_distance(joints: dict) -> Optional[float]:
    """Best available z-distance for a body, in metres, or None. Prefers a
    FULLY-TRACKED (state>=2, finite, non-zero-fill) core joint and only accepts a
    plausible human range (0.5-4.5 m).

    GHOST FIX (2026-07-15): the old version returned any joint's z as long as
    `z > 0`, so an Inferred head at z=0.25 m — or an edge-noise blob at z=7 m —
    became a real distance and sorted the phantom as the NEAREST body ahead of the
    real user. Gating on _joint_reliable + the Kinect v2 body range denies that.
    Falls back down the preference list, so a real person with an inferred head
    still ranges off a tracked spine."""
    for name in ("head", "spine_shoulder", "spine_mid", "spine_base", "neck"):
        j = joints.get(name)
        if _joint_reliable(j):
            z = float(j[2])
            if 0.5 <= z <= 4.5:
                return z
    return None


# ─── arm-extension / forward-reach geometry (the air-mouse engage signal) ───
# The NEW air-mouse engages on a deliberate REACH — an arm extended OUT toward
# the sensor — not on a hand merely raised. Two independent cues describe that
# reach, both read off the SAME tracked skeleton the rest of the stack uses:
#
#   • FORWARD-DEPTH: the hand pushed forward of the torso in DEPTH. Kinect z
#     increases AWAY from the sensor, so a hand reaching toward the sensor has a
#     SMALLER z than the body. forward_reach = body_z - hand_z (positive when the
#     hand is in front of the body); the body reference is the spine_mid / spine_
#     shoulder, falling back to the same-side shoulder.
#   • ARM-STRAIGHTNESS: the shoulder→hand straight-line 3D distance as a fraction
#     of the arm's full length (shoulder→elbow + elbow→hand). A relaxed/bent arm
#     folds the forearm back so the straight-line distance is well short of the
#     summed bone length; a straightened reach makes them nearly equal (ratio →
#     1). Using the RATIO (not an absolute metre distance) makes it body-size
#     independent — it works for a long or short arm without per-user calibration.
#
# Both are returned per hand so the air-mouse controller can apply its own
# engage/disengage hysteresis on whichever cue(s) it wants and pick the more-
# extended arm to drive the cursor. This helper is PURE (joint dict in, numbers
# out) and NEVER raises — a missing/untracked joint degrades that field to None.

def _dist3(a, b) -> Optional[float]:
    """Euclidean 3D distance between two (x, y, z, ...) joint tuples, or None if
    either is missing / too short. Pure; never raises."""
    try:
        if not a or not b or len(a) < 3 or len(b) < 3:
            return None
        dx = float(a[0]) - float(b[0])
        dy = float(a[1]) - float(b[1])
        dz = float(a[2]) - float(b[2])
        return (dx * dx + dy * dy + dz * dz) ** 0.5
    except (TypeError, ValueError):
        return None


def _body_scale_m(joints: dict) -> Optional[float]:
    """A BODY-SIZE reference distance in metres for normalising the forward reach
    into a dimensionless, POSITION-INDEPENDENT ratio (the fix for "engage depended
    on how far the owner sat / where the chair was").

    Prefer the SHOULDER WIDTH (3D distance shoulder_left↔shoulder_right) — the most
    stable horizontal body span and the one least affected by raising an arm — and
    fall back to the TORSO HEIGHT (spine_base→spine_shoulder) when a shoulder is
    untracked. Both scale with the SAME body, so forward_reach_m / body_scale is a
    fraction of the owner's own frame: a relaxed hand sits near 0, a full reach near
    ~1+, INDEPENDENT of the absolute metres (which shrink as the owner sits back).
    Returns metres, or None when neither span is usable. Pure; never raises."""
    try:
        sl = joints.get("shoulder_left")
        sr = joints.get("shoulder_right")
        width = _dist3(sl, sr)
        if width is not None and width > 0.10:   # a plausible shoulder span (m)
            return width
        base = joints.get("spine_base")
        top = joints.get("spine_shoulder") or joints.get("spine_mid")
        torso = _dist3(base, top)
        if torso is not None and torso > 0.10:
            return torso
    except (TypeError, ValueError, KeyError):
        return None
    return None


def arm_extension(joints: dict, side: str) -> dict:
    """Describe how EXTENDED one arm (`side` ∈ {"left","right"}) is, for the
    air-mouse engage gate. NOTE (2026-08-20): that gate is HEIGHT-based —
    `lift_m`, hand above the shoulder line. The reach fields below
    (forward_reach_m / reach_ratio / straightness) were the original
    reach-to-engage signal and are now DEMOTED to non-gating
    (skills/kinect_air_mouse.py ships AIR_MOUSE_EXTEND_*_ENGAGE = 0.0, so a
    forward-reaching arm can neither engage nor hold the gate); they are still
    computed and still surfaced for tuning, calibration and diagnostics.
    Reads the shoulder / elbow / hand joints of
    that side plus a torso depth reference off `joints` (the get_bodies() shape).
    NEVER raises — any missing joint leaves its field None. Shape:

        {"side": str,
         "hand": (x, y, z, state) | None,     # the controlling hand joint
         "forward_reach_m": float | None,     # body_z - hand_z (>0 = reaching)
         "reach_ratio": float | None,         # forward_reach_m / body_scale (0..~1+)
         "body_scale_m": float | None,        # shoulder width (or torso height) (m)
         "straightness": float | None,        # 0..~1; chord / summed-bone length
         "shoulder_hand_m": float | None,     # straight-line shoulder→hand (m)
         "arm_len_m": float | None,           # shoulder→elbow + elbow→hand (m)
         "shoulder_ref_y": float | None,      # shoulder-line Y reference (camera-up)
         "lift_m": float | None,              # hand_y - shoulder_ref_y (>0 = raised)
         "lift_ref": "hand"|"wrist"|None}     # which joint lift_m was measured from

    forward_reach_m is POSITIVE when the hand is pushed toward the sensor (in
    front of the torso). reach_ratio NORMALISES that absolute reach by a body-size
    span (shoulder width, fallback torso height) so it is POSITION-INDEPENDENT —
    invariant to how far the owner sits / where the chair is.

    lift_m is the HEIGHT of the hand above the shoulder line (hand_y minus a
    shoulder reference Y; Kinect camera-space y increases UPWARD). It is POSITIVE
    when the hand is raised AT/ABOVE the shoulder, NEGATIVE (≈ -0.3..-0.5 m) when a
    hand rests at desk/waist level. This is the air-mouse's PRIMARY engage gate
    (RAISE-HIGH to engage): body-relative, so it is invariant to rotation, chair
    position, and distance — a hand resting on the desk sits far below the shoulder
    so it never engages, while a hand raised to point at the screen sits at/above
    shoulder level so it does. The shoulder reference is spine_shoulder (the centre
    of the shoulder line, most stable) with the same-side shoulder as the fallback.

    straightness ≈ 1 when the arm is straightened out, and drops toward ~0.5-0.7
    when the elbow is bent and the hand pulled back; forward_reach_m / reach_ratio
    are retained as weak SECONDARY cues only (the height gate is primary).

    TRACKING-STATE FLOOR: lift_m (the PRIMARY gate) is computed ONLY from FULLY
    TRACKED (TrackingState >= 2) joints with real finite non-zero-fill coords — the
    shoulder reference, plus the hand OR, when the hand joint is not reliable, the
    same-side WRIST (`lift_ref` says which; see the block on that fallback below).
    With neither usable it stays None and the gate fails safe (is_extended treats
    None as NOT extended). The floor itself is NOT loosened — the wrist must clear
    exactly the same bar the hand had to. The demoted
    forward/straightness cues are NOT floored this way (they can't engage on their
    own), so they may still populate off inferred joints for the debug log."""
    out = {"side": side, "hand": None, "forward_reach_m": None,
           "reach_ratio": None, "body_scale_m": None,
           "straightness": None, "shoulder_hand_m": None, "arm_len_m": None,
           "shoulder_ref_y": None, "lift_m": None, "lift_ref": None}
    try:
        shoulder = joints.get(f"shoulder_{side}")
        elbow = joints.get(f"elbow_{side}")
        hand = joints.get(f"hand_{side}") or joints.get(f"wrist_{side}")
        out["hand"] = hand
        # HEIGHT / LIFT (the PRIMARY gate): hand Y vs a shoulder-line Y reference.
        # Kinect camera-space y increases UPWARD, so lift_m > 0 means the hand is
        # at/above the shoulder (raised to point), and a hand resting on the desk
        # sits well below the shoulder (lift_m strongly negative).
        # TRACKING-STATE FLOOR (item 9): the lift gate is the air-mouse's PRIMARY
        # engage signal, so it must rest on RELIABLY-TRACKED joints only. Require
        # BOTH the controlling hand AND the shoulder reference to be fully TRACKED
        # (state >= 2) with real, non-zero-fill, finite coords before computing
        # lift_m; otherwise leave it None. An Inferred (1) or NotTracked (0,
        # zero-filled) joint is the SDK's guess and would fabricate a bogus "raised"
        # lift from noise — engaging the cursor off a hand the sensor can't actually
        # see. is_extended() already fails safe on lift_m is None (→ NOT extended),
        # so leaving it None here simply declines to engage rather than guessing.
        # Prefer spine_shoulder (the shoulder-line centre, steadiest + unaffected by
        # raising either arm); fall back to the same-side shoulder only if IT is
        # reliably tracked. Kinect camera-space y increases UPWARD.
        shoulder_ref = joints.get("spine_shoulder")
        if not _joint_reliable(shoulder_ref):
            shoulder_ref = shoulder if _joint_reliable(shoulder) else None
        # WRIST FALLBACK for the HEIGHT reference (2026-09-04). The HAND joint is
        # the least reliable joint in the v2 skeleton — it is the smallest, the
        # most distal, the first to motion-blur and the first to leave the frustum
        # of a user sitting ~0.6-0.9 m out (this desk). MEASURED over 33 live
        # session logs / 219,000+ air-mouse telemetry lines: on 12-58% of frames in
        # which the BODY was tracked (36.6% on 2026-09-04, 47.4% across the
        # 68,649-line 2026-08-08 session) the controlling hand joint failed the
        # fully-tracked floor, so lift_m came back None, is_extended() read False,
        # and the cursor dropped out mid-gesture. That IS the owner's "one-hand
        # tracking feels unreliable".
        #
        # The WRIST is one joint proximal, physically larger, better constrained by
        # the forearm, and stays TRACKED through most of those frames. For a HEIGHT
        # measurement it is a legitimate stand-in: wrist_y trails hand_y by roughly
        # a hand length (~0.04-0.08 m) when the arm is raised, so a wrist-derived
        # lift reads slightly LOW — i.e. it fails SAFE in both directions (harder to
        # engage, and the disengage bar is the lower of the two). We do NOT
        # compensate that bias: a fixed offset would be a guess that varies with
        # wrist pose. `lift_ref` names which joint produced lift_m so a consumer
        # that cares can weigh it.
        #
        # DELIBERATELY NARROW: out["hand"] is NOT re-pointed at the wrist. The
        # air-mouse maps the CURSOR from ext.hand and gates CLICKS on
        # joint_well_tracked(ext.hand) (skills/kinect_air_mouse._grip_if_tracked,
        # FILTER 4). Substituting a joint ~7 cm away there would teleport the
        # cursor and would let an inferred-hand frame press a button — the owner's
        # OTHER complaint. Only the height reference falls back.
        #
        # (This also revives a fallback that has never once fired: the original
        # `joints.get(f"hand_{side}") or joints.get(f"wrist_{side}")` is dead code,
        # because _parse_body_frame populates ALL 25 joint names unconditionally,
        # so the hand key is never absent — only ever present-and-untracked.)
        lift_j = hand if _joint_reliable(hand) else None
        lift_ref = "hand" if lift_j is not None else None
        if lift_j is None:
            wrist = joints.get(f"wrist_{side}")
            if _joint_reliable(wrist):
                lift_j = wrist
                lift_ref = "wrist"
        out["lift_ref"] = lift_ref
        if shoulder_ref is not None and lift_j is not None:
            out["shoulder_ref_y"] = float(shoulder_ref[1])
            out["lift_m"] = float(lift_j[1]) - float(shoulder_ref[1])
        # FORWARD-DEPTH (weak secondary cue): hand z vs a torso depth reference
        # (spine first, then the same-side shoulder). Positive = hand in front.
        body_ref = None
        for name in ("spine_mid", "spine_shoulder", "spine_base"):
            j = joints.get(name)
            if j and len(j) >= 3 and float(j[2]) > 0:
                body_ref = j
                break
        if body_ref is None and shoulder and len(shoulder) >= 3:
            body_ref = shoulder
        if (body_ref is not None and hand and len(hand) >= 3
                and float(hand[2]) > 0 and float(body_ref[2]) > 0):
            out["forward_reach_m"] = float(body_ref[2]) - float(hand[2])
        # BODY-RELATIVE REACH RATIO (POSITION-INDEPENDENT): normalise the forward
        # reach by a body-size span so the engage/disengage gate is invariant to
        # the owner's distance from the sensor. shoulder width preferred, torso
        # height fallback (see _body_scale_m).
        scale = _body_scale_m(joints)
        out["body_scale_m"] = scale
        if (out["forward_reach_m"] is not None and scale is not None
                and scale > 1e-3):
            out["reach_ratio"] = out["forward_reach_m"] / scale
        # ARM-STRAIGHTNESS: shoulder→hand chord / (shoulder→elbow + elbow→hand).
        chord = _dist3(shoulder, hand)
        upper = _dist3(shoulder, elbow)
        fore = _dist3(elbow, hand)
        out["shoulder_hand_m"] = chord
        if upper is not None and fore is not None:
            arm_len = upper + fore
            out["arm_len_m"] = arm_len
            if chord is not None and arm_len > 1e-3:
                # Cap at 1.0: a near-straight arm can read marginally over 1 from
                # joint noise; clamp so the ratio is a clean 0..1 straightness.
                out["straightness"] = min(1.0, chord / arm_len)
        return out
    except (TypeError, ValueError, KeyError):
        return out


def _body_is_facing(joints: dict) -> Optional[bool]:
    """Rough 'is this body facing the sensor' heuristic, or None if we can't
    tell. We don't have HD-face orientation in scope, so approximate: the head
    is present AND sits above the spine (upright torso) AND both shoulders are
    roughly equidistant in z (chest toward the camera rather than side-on).

    FAIL-TO-NONE CONTRACT (2026-07-21 audit — the last un-migrated copy of the
    2026-07-15 ghost-audit joint-reliability gate): every joint read is gated on
    _joint_reliable, mirroring _joint_distance / _body_facing_yaw. A NotTracked
    zero-fill (0,0,0) head or shoulder used to fabricate a confident WRONG False
    (`0.0 > spine.y` reads as slumped; `|0.0 - z|` reads as side-on), which
    demoted the real owner to the worst facing_rank in the gesture owner-pick
    and misreported get_presence()['facing']. When the head/spine references
    aren't reliably tracked we return None (unknown) — never a guess; the
    downstream any()-aggregation and facing_rank sort already handle None. The
    shoulder z-gap term is used only when BOTH shoulders are reliable,
    otherwise the verdict falls back to upright-only."""
    head = joints.get("head")
    spine = joints.get("spine_shoulder")
    if not _joint_reliable(spine):
        # Reliability-aware fallback: a present-but-unreliable spine_shoulder
        # must not block fall-through to a reliable spine_mid.
        spine = joints.get("spine_mid")
    if not _joint_reliable(head) or not _joint_reliable(spine):
        return None
    # Kinect camera-space y increases UPWARD, so an upright person has
    # head.y > spine.y.
    upright = head[1] > spine[1]
    sl = joints.get("shoulder_left")
    sr = joints.get("shoulder_right")
    if _joint_reliable(sl) and _joint_reliable(sr):
        # Side-on bodies show a big z-gap between the two shoulders; facing
        # bodies show both shoulders at a similar depth.
        shoulder_facing = abs(float(sl[2]) - float(sr[2])) < 0.30
        return bool(upright and shoulder_facing)
    return bool(upright)


def _tracked(j) -> bool:
    """True when a joint tuple (x, y, z, tracking_state) is at least INFERRED.
    Kinect TrackingState: 0 = NotTracked, 1 = Inferred, 2 = Tracked. We accept
    >= 1 here (a position the SDK is willing to report) and let callers that
    need a firmer fix demand state >= 2 themselves."""
    return j is not None and len(j) >= 4 and int(j[3]) >= 1


# A joint is RELIABLE for the gating geometry (the air-mouse lift gate) only when
# its TrackingState is fully TRACKED (>= 2). Inferred (1) joints are the SDK's
# best GUESS for an occluded joint and read as noisy/zero-filled positions — using
# them for the engage gate let an inferred or NotTracked-zero-filled hand fabricate
# a "raised" lift and engage the cursor. Mirrors kinect_pointing._joint_ok /
# MIN_TRACKING_STATE = 2. Also rejects the SDK's NotTracked zero-fill (x==y==z==0.0)
# and any non-finite coordinate, both of which read as a spurious position.
_MIN_RELIABLE_TRACKING_STATE = 2


def _joint_reliable(j) -> bool:
    """True when a (x, y, z, tracking_state) joint is FULLY TRACKED (state >= 2)
    AND carries a real, finite, non-zero-fill position. False for a missing /
    too-short tuple, an Inferred/NotTracked joint, the NotTracked zero-fill
    (x==y==z==0.0), or any NaN/Inf coordinate. Pure; never raises."""
    try:
        if not j or len(j) < 4:
            return False
        if int(j[3]) < _MIN_RELIABLE_TRACKING_STATE:
            return False
        x, y, z = float(j[0]), float(j[1]), float(j[2])
        # NotTracked frames zero-fill the position; treat an exact (0,0,0) as
        # untracked rather than a hand sitting precisely on the sensor origin.
        if x == 0.0 and y == 0.0 and z == 0.0:
            return False
        # Reject non-finite coords (NaN/Inf) that would poison the lift arithmetic.
        if not (x == x and y == y and z == z):   # NaN != itself
            return False
        if x in (float("inf"), float("-inf")) or y in (float("inf"), float("-inf")) \
                or z in (float("inf"), float("-inf")):
            return False
        return True
    except (TypeError, ValueError):
        return False


# ─── ghost-skeleton rejection (real body vs. inferred/zero-fill phantom) ────
# The Kinect v2 runtime marks a body slot is_tracked=True for reflections,
# furniture, a coat rack, edge-of-frame noise, or a person who JUST left frame,
# filling that skeleton with Inferred(1)/NotTracked(0, zero-filled) joints. That
# "ghost skeleton" (the owner's report: "sees ghost skeletons when arms aren't
# present") then inflates get_presence count, can be picked as the nearest body,
# and draws a phantom stick-figure on the HUD. A REAL person facing the sensor
# shows ~15-25 FULLY-TRACKED (state>=2) joints; a phantom shows 0-3. Requiring a
# modest floor of reliable joints INCLUDING a reliable core (spine/neck/head)
# drops the phantom at the SINGLE parse point every consumer reads, while a
# legitimately-occluded real person (legs under a desk → inferred) still clears
# it. HONEST LIMIT (per the 2026-07-15 adversarial audit): this does NOT stop a
# true mirror/TV reflection — its joints track cleanly at state 2 — which would
# need a separate spatial/depth-plane heuristic, not a joint-reliability check.
_MIN_REAL_TRACKED_JOINTS = 6
_REAL_CORE_JOINTS = ("spine_shoulder", "spine_mid", "spine_base", "neck", "head")


def _body_is_real(joints: dict) -> bool:
    """True when a parsed joint dict looks like a genuine tracked person — at
    least _MIN_REAL_TRACKED_JOINTS fully-tracked joints AND a fully-tracked core
    joint — rather than an inferred/zero-fill ghost. Pure; never raises (an
    unusable dict reads as NOT real, failing safe toward "no phantom")."""
    try:
        if not joints:
            return False
        reliable = 0
        for j in joints.values():
            if _joint_reliable(j):
                reliable += 1
        if reliable < _MIN_REAL_TRACKED_JOINTS:
            return False
        return any(_joint_reliable(joints.get(n)) for n in _REAL_CORE_JOINTS)
    except Exception:   # pragma: no cover - defensive: malformed joints dict
        return False


def _body_facing_yaw(joints: dict) -> Optional[float]:
    """Estimate the body's facing YAW in degrees from skeleton JOINT POSITIONS,
    or None when the joints needed aren't tracked.

    WHY POSITIONAL (not the Face API): this pykinect2 build exposes NO Kinect v2
    Face API — there is no IFaceFrameSource / IHighDefinitionFaceFrameSource, no
    FaceFrameFeatures_RotationOrientation, and PyKinectRuntime wires no face
    reader (verified live: those symbols are absent). So we recover facing from
    the geometry the body stream DOES give us reliably: the shoulder line.

    GEOMETRY: in Kinect camera space x points to the sensor's right, z points
    away from the sensor (depth, metres), y points up. The vector from the LEFT
    shoulder to the RIGHT shoulder lies along the chest. When the user squarely
    faces the sensor that vector runs along +x at constant depth (dz≈0). When
    they rotate to look at a side monitor, the shoulder they turn toward moves
    closer in z, so dz grows. The facing direction is the shoulder line rotated
    -90° about the vertical, which works out to:

        yaw = atan2(dz_LR, dx_LR)      # dx = xR - xL, dz = zR - zL

    yielding 0° when squarely facing the sensor, NEGATIVE when the user turns to
    THEIR right / the sensor's left (a left-hand monitor), POSITIVE when they
    turn to THEIR left / the sensor's right (a right-hand monitor). (Sign chosen
    so it matches a real desk: turning toward a monitor on your left reads
    negative.) A secondary cue — the head's x-offset from the shoulder midpoint —
    nudges the estimate the same direction when shoulders are nearly square but
    the head has already turned, and is averaged in when both shoulders and head
    are well tracked.

    ACCURACY (be honest): this is BODY/shoulder facing, not eyeball gaze. It's a
    coarse signal — roughly ±10-15° once smoothed, and only meaningful while the
    torso actually turns with the head (which is the normal multi-monitor case:
    you swivel your chair / torso toward the screen you work on). A pure
    eyes-only flick with a locked torso will NOT register. It is plenty to tell a
    hard left monitor from a centre from a hard right one; it is NOT a substitute
    for an HD-face gaze vector. Calibration (skills/face_tracker) maps the
    observed yaw band per monitor so the absolute offset of a given desk doesn't
    matter."""
    import math
    sl = joints.get("shoulder_left")
    sr = joints.get("shoulder_right")
    yaw_shoulder: Optional[float] = None
    # _joint_reliable (state>=2, finite, non-zero-fill), NOT _tracked (accepts
    # Inferred state 1): an inferred/occluded shoulder gives a bogus yaw that flows
    # through get_presence().head_yaw_deg → the gaze-monitor picker, naming the
    # wrong screen off a guess. Reliable-only → yaw stays None and the picker keeps
    # the prior monitor rather than swinging on noise. (2026-07-15 ghost audit)
    if _joint_reliable(sl) and _joint_reliable(sr):
        dx = float(sr[0]) - float(sl[0])
        dz = float(sr[2]) - float(sl[2])
        # Degenerate (both shoulders coincident / vertical) → no shoulder yaw.
        if abs(dx) > 1e-4 or abs(dz) > 1e-4:
            yaw_shoulder = math.degrees(math.atan2(dz, dx))

    # Secondary cue: head displaced from the shoulder midpoint along x. Turning
    # to look at a monitor on the sensor's RIGHT shifts the head toward +x of the
    # shoulder centre (→ positive), toward the sensor's LEFT shifts it -x (→
    # negative) — the SAME sign convention as the shoulder term, so the two
    # average cleanly. Scaled to a gentle degrees nudge; only used when we have
    # both a head and a shoulder span to normalise against.
    yaw_head: Optional[float] = None
    head = joints.get("head")
    if _joint_reliable(head) and _joint_reliable(sl) and _joint_reliable(sr):
        mid_x = (float(sl[0]) + float(sr[0])) / 2.0
        span = abs(float(sr[0]) - float(sl[0]))
        if span > 0.05:   # a plausible shoulder width in metres
            # offset in [-1, 1]-ish of half-span; map to ±~35° of head turn.
            offset = (float(head[0]) - mid_x) / (span / 2.0)
            offset = max(-1.5, min(1.5, offset))
            yaw_head = offset * 35.0

    vals = [v for v in (yaw_shoulder, yaw_head) if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _parse_body_frame(frame) -> list[dict]:
    """Parse ONE raw PyKinectRuntime body frame into the public list-of-dicts
    shape get_bodies() returns. Pure (no sensor / runtime contact) so the PUMP
    can call it once per frame to populate the shared cache and a unit test can
    feed it a fabricated frame. NEVER raises — a malformed frame degrades to [].

    Each emitted entry:
        {"id": int,
         "joints": {name: (x, y, z, tracking_state), ...},  # metres
         "head": (x, y, z) | None,
         "distance_m": float | None,    # head/spine z
         "facing": bool | None,
         "facing_yaw_deg": float | None,   # 0=square, -=sensor-left, +=sensor-right
         "hand_right": "open"|"closed"|"lasso"|"unknown",
         "hand_left":  "open"|"closed"|"lasso"|"unknown",
         "hand_right_conf": "low"|"high"|"unknown",   # SDK grip confidence
         "hand_left_conf":  "low"|"high"|"unknown",
         "clipped": {"right","left","top","bottom","any" -> bool},  # FrameEdges
         "joint_states": {"tracked","inferred","not_tracked","total" -> int}}

    The last three are NEW (2026-09-04 capability audit) — fields the installed
    KinectBody has always published and this parser used to drop on the floor.
    They are ADDITIVE: every pre-existing key keeps its exact meaning, so no
    consumer changes behaviour by their presence."""
    try:
        # NB: frame.bodies on real hardware is a length-6 numpy ndarray
        # (dtype=object) — NEVER apply bool()/`not` to it or numpy raises
        # ValueError("truth value of an array ... is ambiguous"), which the
        # broad except below would swallow, returning [] on every frame and
        # silently killing the entire body-data plane (gestures, presence,
        # head-yaw, hand-states, point/guard). len()/`is None` are safe for
        # both the ndarray and the list test-fakes; the len() is wrapped so a
        # non-sized bodies attr degrades to [] instead of raising.
        bodies = getattr(frame, "bodies", None) if frame is not None else None
        if bodies is None:
            return []
        try:
            if len(bodies) == 0:
                return []
        except TypeError:   # pragma: no cover - non-sized bodies attr (shouldn't happen)
            return []
        out: list[dict] = []
        for i, body in enumerate(bodies):
            if not getattr(body, "is_tracked", False):
                continue
            joints_raw = getattr(body, "joints", None)
            joints: dict[str, tuple] = {}
            if joints_raw is not None:
                for idx in range(_JOINT_COUNT):
                    try:
                        j = joints_raw[idx]
                        pos = j.Position
                        joints[_JOINT_NAMES[idx]] = (
                            float(pos.x), float(pos.y), float(pos.z),
                            int(getattr(j, "TrackingState", 0)),
                        )
                    except Exception:   # pragma: no cover - per-joint read glitch
                        continue
            # GHOST-SKELETON GATE: drop an is_tracked slot that lacks real tracked
            # structure (an inferred/zero-fill phantom — reflection, furniture, a
            # just-departed person) so it never reaches presence/count, the
            # nearest-body pick, gestures, the gaze yaw, or the HUD overlay. This is
            # the SINGLE parse point every consumer reads, so one gate cleans them
            # all. (2026-07-15 ghost-skeleton audit)
            if not _body_is_real(joints):
                continue
            head = joints.get("head")
            conf_right = _hand_confidence_name(
                getattr(body, "hand_right_confidence", None))
            conf_left = _hand_confidence_name(
                getattr(body, "hand_left_confidence", None))
            clipped = _clipped_edges(getattr(body, "clipped_edges", None))
            out.append({
                # Prefer the Kinect's stable per-person tracking_id (set from
                # body.TrackingId for every tracked body; PyKinectRuntime.py:406)
                # so a body keeps the same 'id' as the person migrates between
                # the fixed 6 slots. Fall back to the enumerate slot index for
                # the list-based test fakes that carry no tracking_id, and guard
                # the falsy default (-1/0/None) so it also degrades to the slot.
                "id": int(getattr(body, "tracking_id", i) or i),
                "joints": joints,
                "head": (head[0], head[1], head[2]) if head else None,
                "distance_m": _joint_distance(joints),
                "facing": _body_is_facing(joints),
                "facing_yaw_deg": _body_facing_yaw(joints),
                # getattr so an older build lacking these attrs degrades to
                # "unknown" rather than KeyError-ing the whole body out.
                "hand_right": _grip_with_confidence(
                    getattr(body, "hand_right_state", None), conf_right),
                "hand_left": _grip_with_confidence(
                    getattr(body, "hand_left_state", None), conf_left),
                # NEW (2026-09-04): fields this build publishes and the bridge
                # used to discard. See the capability-audit block above.
                "hand_right_conf": conf_right,   # "low" | "high" | "unknown"
                "hand_left_conf": conf_left,
                "clipped": clipped,              # right/left/top/bottom/any bools
                "joint_states": _joint_state_counts(joints),
            })
        return out
    except Exception:   # pragma: no cover - defensive: mid-stream body-frame glitch
        return []


def get_bodies() -> list[dict]:
    """Tracked bodies as a list of dicts (shape per _parse_body_frame). Empty
    list if none tracked or the sensor is unavailable.

    SHARED-CACHE CONTRACT (the fix for gesture/air-mouse starvation)
    ================================================================
    The Kinect v2 body frame is SINGLE-CONSUMER: get_last_body_frame() clears the
    has_new_body_frame() flag, so the FIRST reader each frame consumes it and
    every other reader that tick sees no new frame. With several pollers competing
    (skeleton renderer, the body pump, the ~18 Hz gesture poller, the ~30 Hz
    air-mouse poller) whoever read first won the frame and the rest got [] — the
    pollers starved and gestures/air-mouse never fired.

    The cure: the always-on body PUMP (_read_and_cache_bodies, ~30 Hz) is now the
    SOLE reader of the sensor frame. It parses the bodies ONCE and stores them in
    a module cache with a monotonic timestamp. EVERY consumer (this accessor, and
    thus get_hand_states/get_presence/get_head_yaw and the skeleton overlay) reads
    that shared cache with NO competition — many calls between two sensor frames
    all return the SAME parsed bodies instead of a spurious [].

    Returns the cached bodies when FRESH (cache stamped < BODY_CACHE_FRESH_SEC
    ago). When the cache is stale or empty (no pump running yet, or the pump just
    reset a stale runtime) it falls back to a ONE-SHOT direct read so a lone
    caller with no pump — or the very first call right after enable — still works.
    NEVER raises; a missing sensor / down runtime returns []."""
    cached = _get_cached_bodies()
    if cached is not None:
        return cached
    # Cache cold/stale. If the pump SHOULD be running but its thread died, this is
    # also where we notice (a consumer asking with a cold cache) — restart it so the
    # body pipe self-heals instead of staying permanently blind (H2).
    _ensure_pump_alive()
    # Do a single NON-CONSUMING fallback read so a lone consumer (or the first tick
    # before the pump warms) isn't left blind — but never steal the frame from the
    # pump (H3): with a live pump this serves the cache and leaves the pending frame
    # for the pump; only a genuinely pump-less caller reads the sensor directly.
    return _read_and_cache_bodies(consume=False)


# ─── SHARED HAND STABILISER (2026-10-04, "hand tracking is unstable") ──────
# Every consumer used to re-derive body / hand / raised / grip per POLL from one
# raw frame, so they disagreed and a single noisy frame flipped state (two-hand
# mode engaged 51 times in 28 min, 48 of them gone within the second). Now the
# body frame that publish_body_frame() caches is ALSO fed, exactly once, to one
# audio.kinect_stabilizer.HandStabilizer, and every consumer reads the snapshot
# it returns through get_tracked_frame(). One owner body, one sticky active hand,
# one two-hand verdict, one confident grip per hand - computed on REAL frames
# with real frame times, so a consumer that polls twice per frame cannot count a
# frame twice. The stabiliser borrows the bridge's arm_extension and
# _joint_reliable so the geometry and the Tracked-joint rule keep one home.
_tracker: list[Any] = [None]          # the HandStabilizer (lazy)
_tracked_frame: list[Any] = [None]    # the last published snapshot dict
_tracked_lock = threading.Lock()
_body_seq = [0]                       # increments once per published body frame
# (up, down) lift margins pushed by the air-mouse (its live _reach_thresholds:
# the owner's calibration, else core.config KINECT_LIFT_*), so the shared raised
# gate and the air-mouse engage gate always use the same lines. None = use
# core.config directly.
_lift_margin_override: list[Any] = [None]
# A stabiliser that could not be BUILT (import / constructor error): when the
# last attempt failed (monotonic) and why. The pump retries at most once per
# _TRACKER_RETRY_SEC instead of on every frame, and says so ONCE per failure
# streak - the air-mouse and two-hand mode stay OFF meanwhile (fail closed).
_tracker_failed_at: list[Any] = [None]
_tracker_error: list[Any] = [None]
_TRACKER_RETRY_SEC = 30.0


def _stabilizer_module():
    try:
        from audio import kinect_stabilizer as _ks
    except ImportError:   # pragma: no cover - bridge loaded outside the package
        import kinect_stabilizer as _ks
    return _ks


def set_lift_margins(up_margin, down_margin) -> None:
    """Pin the shared stabiliser's raise margins (metres of lift; DOWN < UP).
    Called every air-mouse poll with its live thresholds. A bad pair is
    ignored. NEVER raises."""
    try:
        u, d = float(up_margin), float(down_margin)
        if u == u and d == d and d < u:
            _lift_margin_override[0] = (u, d)
    except (TypeError, ValueError):
        pass


def _live_stabilizer_params() -> dict:
    """core.config's stabiliser tunables, with the pushed lift margins on top."""
    p = _stabilizer_module().load_params()
    ov = _lift_margin_override[0]
    if ov is not None:
        p["KINECT_LIFT_UP_MARGIN"], p["KINECT_LIFT_DOWN_MARGIN"] = ov
    return p


def new_stabilizer(params_fn=None):
    """A HandStabilizer wired to this bridge's canonical geometry. Used by the
    pump (via publish_body_frame) and by the offline replay harness, so a replay
    runs exactly the live wiring. NEVER raises: returns None if the module can't
    load or construct (the error is kept in _tracker_error). get_tracked_frame
    then stays None, and the consumers that need it FAIL CLOSED - the air-mouse
    and two-hand mode read "not tracked" (no cursor, no clicks); gestures and
    point-to-control fall back to the raw bodies."""
    try:
        return _stabilizer_module().HandStabilizer(
            arm_extension_fn=arm_extension,
            joint_reliable_fn=_joint_reliable,
            params_fn=params_fn or _live_stabilizer_params)
    except Exception as e:
        _tracker_error[0] = f"{type(e).__name__}: {e}"
        return None


def tracking_error() -> Optional[str]:
    """Why the shared hand stabiliser could not be built (None = it is fine or
    has not been needed yet). NEVER raises."""
    return _tracker_error[0]


def publish_body_frame(bodies: list, now: Optional[float] = None) -> None:
    """Publish ONE freshly-parsed body frame: store it in the shared body cache
    (get_bodies) and advance the shared hand stabiliser once (get_tracked_frame).
    The pump is the only caller in production; the replay harness drives it the
    same way. NEVER raises - a stabiliser failure must not break the body pipe."""
    ts = time.monotonic() if now is None else float(now)
    _store_bodies_cache(bodies, ts)
    try:
        with _tracked_lock:
            if _tracker[0] is None:
                failed = _tracker_failed_at[0]
                if failed is not None and 0.0 <= ts - failed < _TRACKER_RETRY_SEC:
                    return          # failed recently: don't rebuild every frame
                _tracker[0] = new_stabilizer()
                if _tracker[0] is None:
                    if failed is None:
                        print("  [kinect] hand stabiliser UNAVAILABLE ("
                              f"{_tracker_error[0]}) - the air-mouse and two-hand "
                              f"mode stay OFF; retrying every {_TRACKER_RETRY_SEC:.0f} s",
                              flush=True)
                    _tracker_failed_at[0] = ts
                    return
                if failed is not None:
                    print("  [kinect] hand stabiliser recovered", flush=True)
                _tracker_failed_at[0] = None
                _tracker_error[0] = None
            tr = _tracker[0]
            _body_seq[0] += 1
            _tracked_frame[0] = tr.process(bodies, ts, seq=_body_seq[0])
    except Exception:   # pragma: no cover - process() already never raises
        pass


def get_tracked_frame(now: Optional[float] = None) -> Optional[dict]:
    """The latest shared stabiliser snapshot (see audio/kinect_stabilizer), or
    None before the first frame / after the pump stopped / while the stabiliser
    can't be built (tracking_error). A shallow copy with two extra keys: ``age``
    (seconds since that frame) and ``stale`` (True once the age passes
    KINECT_SNAPSHOT_STALE_SEC - no new frame for that long, e.g. the pump
    starved, so consumers must treat the owner as not tracked; a SHORTER stall
    holds, so a drag survives it). Shape:

        {"seq", "t", "age", "stale", "fps", "owner_id", "owner" (the raw body
         dict), "fresh", "tracked", "active" ("left"|"right"|None, SDK side),
         "two_hand" (bool), "hands": {"left"|"right": {"pos", "source",
         "measured", "lost_s", "lift", "lift_measured", "raised", "grip",
         "grip_vote", "palm", "state", "conf", "joint_tracked", "ext"}}}

    Sides are the SDK's labels; a consumer that mirrors (the air-mouse) swaps
    them itself. NEVER raises."""
    snap = _tracked_frame[0]
    if snap is None:
        return None
    try:
        n = time.monotonic() if now is None else float(now)
        out = dict(snap)
        age = max(0.0, n - float(snap.get("t", 0.0)))
        out["age"] = age
        stale_after = 0.60
        tr = _tracker[0]
        if tr is not None:
            stale_after = float(tr.params.get("KINECT_SNAPSHOT_STALE_SEC",
                                              stale_after))
        out["stale"] = age > stale_after
        return out
    except Exception:   # pragma: no cover - defensive
        return None


def reset_tracking() -> None:
    """Forget the stabiliser state and the last snapshot (pump stop / tests /
    replay). NEVER raises."""
    with _tracked_lock:
        _tracker[0] = None
        _tracked_frame[0] = None
        _lift_margin_override[0] = None
        _tracker_failed_at[0] = None
        _tracker_error[0] = None


def get_color_space_mapper():
    """Return a callable ``mapper(x, y, z) -> (px, py) | None`` that projects a
    CAMERA-SPACE metre point to a COLOR-SPACE pixel on the 1920×1080 frame, or
    None when the Kinect is off / absent. NEVER raises.

    This is the seam PART A's skeleton overlay uses: audio/kinect_skeleton's
    pure projector is handed this callable and maps every tracked joint with it
    (so the projector itself stays pykinect2-free + unit-testable). All the
    pykinect2 contact lives HERE.

    WHY THE PER-POINT MAPPER (not PyKinectRuntime.body_joints_to_color_space):
    that convenience method allocates ``numpy.ndarray(..., dtype=numpy.object)``
    and ``numpy.object`` was REMOVED in numpy 1.24+, so it raises on this
    machine's modern numpy — the same breakage class the bridge's patch-loader
    fixes elsewhere. We instead build a ``CameraSpacePoint`` per call and invoke
    the runtime's ``_mapper.MapCameraPointToColorSpace`` directly (the ICoordina-
    teMapper COM method), which returns a ``ColorSpacePoint`` with float .x/.y.

    Returns None if the runtime, its ``_mapper``, or the PyKinectV2 module
    aren't available, so the caller cleanly skips the overlay and shows the
    plain frame instead."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    mapper = getattr(rt, "_mapper", None)
    map_fn = getattr(mapper, "MapCameraPointToColorSpace", None) if mapper else None
    if not callable(map_fn):
        return None
    # PyKinectV2 carries the CameraSpacePoint ctypes Structure we must pass by
    # value. import_pykinect2 is idempotent (sys.modules-cached) and does no
    # sensor contact, so this is cheap; bail gracefully if it can't load.
    try:
        pk2, _rt_mod = import_pykinect2()
    except Exception:   # pragma: no cover - loader already proven at open time
        return None
    csp_type = (getattr(pk2, "CameraSpacePoint", None)
                or getattr(pk2, "_CameraSpacePoint", None))
    if csp_type is None:
        return None

    def _mapper(x: float, y: float, z: float):
        try:
            pt = csp_type()
            pt.x = float(x)
            pt.y = float(y)
            pt.z = float(z)
            # A mapper kept past a reset/close never calls into the dropped
            # runtime's COM mapper, and a close waits for a call in flight
            # (v2.0.180, see _reading).
            with _reading(rt) as live:
                if not live:
                    return None
                cs = map_fn(pt)
            return (float(cs.x), float(cs.y))
        except Exception:   # pragma: no cover - per-joint COM/marshalling glitch
            return None

    return _mapper


def get_depth_space_mapper():
    """Return a callable ``mapper(x, y, z) -> (px, py) | None`` projecting a
    CAMERA-SPACE metre point onto the 512x424 DEPTH frame, or None when the
    Kinect is off / absent. NEVER raises.

    The depth twin of get_color_space_mapper(), and the primitive the whole
    depth plane was missing: without it the depth frame get_depth() returns is
    an orphan raster that cannot be related to a single skeleton joint. Uses
    ICoordinateMapper::MapCameraPointToDepthSpace (present on this build --
    verified in the installed PyKinectV2.py COMMETHOD table) directly, for the
    same reason get_color_space_mapper avoids the runtime's convenience
    wrappers: those allocate ``numpy.object``, removed in numpy 1.24+.

    The SDK returns -inf / NaN for a camera point that does not project into
    the depth frustum; those are filtered to None here so callers never index
    an array with a garbage coordinate."""
    rt, _ = get_runtime()
    if rt is None:
        return None
    mapper = getattr(rt, "_mapper", None)
    map_fn = getattr(mapper, "MapCameraPointToDepthSpace", None) if mapper else None
    if not callable(map_fn):
        return None
    try:
        pk2, _rt_mod = import_pykinect2()
    except Exception:   # pragma: no cover - loader already proven at open time
        return None
    csp_type = (getattr(pk2, "CameraSpacePoint", None)
                or getattr(pk2, "_CameraSpacePoint", None))
    if csp_type is None:
        return None

    def _mapper(x: float, y: float, z: float):
        try:
            pt = csp_type()
            pt.x = float(x)
            pt.y = float(y)
            pt.z = float(z)
            with _reading(rt) as live:  # see get_color_space_mapper
                if not live:
                    return None
                ds = map_fn(pt)
            px, py = float(ds.x), float(ds.y)
            # Reject the SDK's out-of-frustum sentinels (-inf) and any NaN.
            if px != px or py != py:
                return None
            if px in (float("inf"), float("-inf")) or py in (float("inf"),
                                                             float("-inf")):
                return None
            return (px, py)
        except Exception:   # pragma: no cover - per-point COM/marshalling glitch
            return None

    return _mapper


# --- DEPTH-SPACE BODY CORROBORATION (the open mirror/TV-reflection defect) ----
# THE DEFECT (open since the 2026-07-15 ghost audit, recorded on _body_is_real):
# the joint-reliability gate drops inferred/zero-fill phantoms but "does NOT stop
# a true mirror/TV reflection - its joints track cleanly; needs a spatial/depth
# heuristic". This is that heuristic's data layer.
#
# BE HONEST ABOUT THE PHYSICS FIRST. A plane mirror is not a defect in the
# sensor - it is a correct measurement of a virtual scene. The Kinect reports the
# FOLDED PATH LENGTH (sensor -> mirror -> subject), so the reflection sits at
# exactly the distance, and subtends exactly the angular size, of a real person
# standing at the mirrored position. Size-vs-distance, depth-vs-joint, bone
# lengths, motion smoothness and joint tracking states are ALL self-consistent.
# There is therefore NO single-frame, single-body geometric test that can be
# certain. Anybody who claims otherwise has not done the geometry.
#
# WHAT *IS* ASYMMETRIC, and what these two tests measure:
#
#  1. CORROBORATION (agree_frac) - "is there actually mass where the skeleton
#     says?" Project each fully-tracked joint into depth space and compare the
#     depth reading against the joint's own z. A real person (or a reflection of
#     one) agrees; a skeleton hallucinated onto furniture, a coat rack, or the
#     residue of someone who just left frame does NOT. This is _body_is_real's
#     joint-state gate rebuilt on independent evidence - a body can fake
#     TrackingState, it cannot fake the depth raster.
#
#  2. SURROUND (surround_nearer_frac) - "is this body OCCLUDING its
#     surroundings, or is it FRAMED by nearer geometry?" A real person standing
#     in a room occludes whatever is behind them, so the ring of depth just
#     outside their silhouette reads FARTHER than they do. A virtual image lives
#     inside a physical aperture - a mirror in its frame, a TV in its bezel, a
#     picture, a doorway - and every reflected pixel is at the folded path
#     length while the aperture's edge is the real wall at its true, MUCH NEARER
#     distance. So a large fraction of the surrounding ring reads NEARER than
#     the body. That asymmetry does not disappear with mirror geometry, because
#     the frame is a real object and the image is not.
#
# KNOWN FALSE POSITIVE, stated up front: a real person standing IN a doorway, or
# leaning past a nearby wall edge / monitor / door jamb, is also framed by nearer
# geometry. That is why nothing below is wired into _parse_body_frame and no body
# is dropped: these functions SCORE, they do not gate. The thresholds are seeded
# from geometry, NOT calibrated - this box's sensor was held by the live JARVIS
# throughout this work, so no reflection has been measured through them yet.
# tools/kinect_depth_probe.py collects the data needed to set them.
DEPTH_JOINT_TOL_NEAR_M = 0.35   # depth may read this much NEARER than a joint
DEPTH_JOINT_TOL_FAR_M = 0.12    # ...and only this much FARTHER (joints sit inside)
DEPTH_SURROUND_MARGIN_M = 0.30  # a ring sample counts as "nearer" beyond this
DEPTH_SURROUND_SUSPECT_FRAC = 0.60   # ring this nearer-dominated -> "suspect"
DEPTH_AGREE_GHOST_FRAC = 0.35   # corroboration below this -> "uncorroborated"
DEPTH_MIN_SAMPLES = 6           # fewer valid samples than this -> "unknown"
DEPTH_COPLANAR_TOL_M = 0.06     # a ring sample this close to the body's z is "same"
DEPTH_W, DEPTH_H = 512, 424


def _depth_mm_at(depth, px: float, py: float) -> Optional[int]:
    """Depth in MILLIMETRES at a depth-space pixel, or None when the pixel is
    outside the 512x424 frame or reads the sensor's 0 "no return" sentinel
    (too near / too far / specular / IR-shadowed). Indexes with [row][col] so a
    numpy (424, 512) frame and a list-of-lists test fixture both work. Pure;
    never raises."""
    try:
        x = int(px)
        y = int(py)
        if x < 0 or y < 0 or x >= DEPTH_W or y >= DEPTH_H:
            return None
        v = int(depth[y][x])
        return v if v > 0 else None
    except Exception:   # pragma: no cover - defensive: odd array / index type
        return None


def depth_corroborate(body: dict, depth, mapper) -> dict:
    """Score ONE parsed body (a get_bodies() entry) against a DEPTH frame.
    PURE -- `depth` and `mapper` are injected, so this is unit-testable with a
    synthetic raster and no sensor. NEVER raises. Shape:

        {"verdict": "real"|"suspect"|"uncorroborated"|"unknown",
         "reason": str,
         "body_z_m": float | None,       # the reference depth used
         "joint_samples": int,           # joints with a valid depth reading
         "joint_agree": int,             # ...that matched the joint's own z
         "agree_frac": float | None,
         "surround_samples": int,        # valid ring samples around the body
         "surround_nearer": int,         # ...reading NEARER than the body
         "surround_nearer_frac": float | None}

    Verdicts:
      "unknown"        -- too little valid depth to judge (fewer than
                         DEPTH_MIN_SAMPLES joint readings). NOT a rejection.
      "uncorroborated" -- the depth raster does not show mass where the skeleton
                         claims it (agree_frac < DEPTH_AGREE_GHOST_FRAC).
      "suspect"        -- corroborated, but framed by nearer geometry
                         (surround_nearer_frac >= DEPTH_SURROUND_SUSPECT_FRAC):
                         consistent with a mirror / screen / doorway aperture.
                         Also consistent with a real person in a doorway -- see
                         the KNOWN FALSE POSITIVE note above.
      "real"           -- corroborated and occluding its surroundings.

    Live, nothing acts on this verdict: it is scoring, not gating. The ghost
    filter (KINECT_GHOST_FILTER_ENABLED, default OFF) is the one opt-in reader
    that drops a body on it - see filter_ghost_bodies."""
    out = {"verdict": "unknown", "reason": "", "body_z_m": None,
           "joint_samples": 0, "joint_agree": 0, "agree_frac": None,
           "surround_samples": 0, "surround_nearer": 0,
           "surround_nearer_frac": None,
           "surround_same": 0, "surround_same_frac": None}
    try:
        if not body or depth is None or not callable(mapper):
            out["reason"] = "no body / depth frame / mapper"
            return out
        joints = body.get("joints") or {}
        pts = []          # (px, py, z_m) for every reliably-tracked joint
        for j in joints.values():
            if not _joint_reliable(j):
                continue
            m = mapper(float(j[0]), float(j[1]), float(j[2]))
            if m is None:
                continue
            pts.append((m[0], m[1], float(j[2])))
        if not pts:
            out["reason"] = "no reliable joint projected into depth space"
            return out

        # 1. corroboration
        agree = 0
        samples = 0
        for px, py, z in pts:
            mm = _depth_mm_at(depth, px, py)
            if mm is None:
                continue
            samples += 1
            d = mm / 1000.0
            if (z - DEPTH_JOINT_TOL_NEAR_M) <= d <= (z + DEPTH_JOINT_TOL_FAR_M):
                agree += 1
        out["joint_samples"] = samples
        out["joint_agree"] = agree
        if samples < DEPTH_MIN_SAMPLES:
            out["reason"] = "only %d valid depth samples on the skeleton" % samples
            return out
        frac = agree / float(samples)
        out["agree_frac"] = round(frac, 3)

        # Reference depth: the body's own distance when we have it, else the
        # median of the projected joint depths.
        z_ref = body.get("distance_m")
        if not isinstance(z_ref, (int, float)) or z_ref <= 0:
            zs = sorted(z for _px, _py, z in pts)
            z_ref = zs[len(zs) // 2]
        out["body_z_m"] = round(float(z_ref), 3)

        if frac < DEPTH_AGREE_GHOST_FRAC:
            out["verdict"] = "uncorroborated"
            out["reason"] = ("depth agrees with only %d/%d tracked joints - no "
                             "mass where the skeleton claims" % (agree, samples))
            return out

        # 2. surround
        xs = [px for px, _py, _z in pts]
        ys = [py for _px, py, _z in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        pad = max(8.0, 0.25 * max(x1 - x0, y1 - y0))
        rx0, rx1 = x0 - pad, x1 + pad
        ry0, ry1 = y0 - pad, y1 + pad
        step = max(4.0, (rx1 - rx0 + ry1 - ry0) / 32.0)
        ring = []
        cx = rx0
        while cx <= rx1:
            ring.append((cx, ry0))
            ring.append((cx, ry1))
            cx += step
        cy = ry0
        while cy <= ry1:
            ring.append((rx0, cy))
            ring.append((rx1, cy))
            cy += step
        near_cut = float(z_ref) - DEPTH_SURROUND_MARGIN_M
        s_total = 0
        s_near = 0
        s_same = 0
        for px, py in ring:
            mm = _depth_mm_at(depth, px, py)
            if mm is None:
                continue
            s_total += 1
            if (mm / 1000.0) < near_cut:
                s_near += 1
            elif abs(mm / 1000.0 - float(z_ref)) <= DEPTH_COPLANAR_TOL_M:
                s_same += 1
        out["surround_samples"] = s_total
        out["surround_nearer"] = s_near
        # Additive (2026-10-28): ring samples at the body's OWN depth. A body
        # whose surroundings sit at its depth is not standing in front of
        # anything - it is part of a surface (a flat depth blob: a picture, a
        # screen, a wall). The verdict below ignores it; the default-off ghost
        # filter (filter_ghost_bodies) reads it.
        out["surround_same"] = s_same
        if s_total:
            out["surround_same_frac"] = round(s_same / float(s_total), 3)
        if s_total < DEPTH_MIN_SAMPLES:
            out["verdict"] = "real"
            out["reason"] = ("corroborated (%d/%d joints); surround unreadable "
                             "(%d valid samples)" % (agree, samples, s_total))
            return out
        nfrac = s_near / float(s_total)
        out["surround_nearer_frac"] = round(nfrac, 3)
        if nfrac >= DEPTH_SURROUND_SUSPECT_FRAC:
            out["verdict"] = "suspect"
            out["reason"] = ("%d/%d of the surrounding depth ring is NEARER than "
                             "the body - framed by nearer geometry (mirror / "
                             "screen / doorway aperture)" % (s_near, s_total))
            return out
        out["verdict"] = "real"
        out["reason"] = ("corroborated (%d/%d joints) and occluding its "
                         "surroundings (%d/%d ring nearer)"
                         % (agree, samples, s_near, s_total))
        return out
    except Exception:   # pragma: no cover - defensive: malformed body / raster
        out["reason"] = "depth corroboration failed"
        return out


def depth_check_bodies(bodies: Optional[list] = None) -> list[dict]:
    """Convenience: grab ONE depth frame + ONE depth-space mapper and run
    depth_corroborate() over `bodies` (default: the current get_bodies()).
    Returns a list of ``{"id": ..., **report}`` dicts - empty when the sensor is
    off, no body is tracked, or no depth frame is available. NEVER raises.

    This is the sensor-touching wrapper; depth_corroborate() itself stays pure
    so the heuristic is testable without hardware. Reading depth here does NOT
    steal anything from the body pump: on this pykinect2 build
    get_last_depth_frame() copies the current buffer and clears no flag."""
    try:
        if bodies is None:
            bodies = get_bodies()
        if not bodies:
            return []
        depth = get_depth()
        if depth is None:
            return []
        mapper = get_depth_space_mapper()
        if mapper is None:
            return []
        out = []
        for b in bodies:
            rep = depth_corroborate(b, depth, mapper)
            rep["id"] = b.get("id")
            out.append(rep)
        return out
    except Exception:   # pragma: no cover - defensive: accessors already swallow
        return []


# --- OPT-IN GHOST-BODY FILTER (KINECT_GHOST_FILTER_ENABLED, default OFF) -------
# The owner's report: the Kinect "sees ghost skeletons". _body_is_real (always
# on, at the parse point) already drops inferred / zero-fill phantoms; what gets
# past it is a body whose joints track cleanly but cannot be a person standing
# in the room. This filter, run once per body frame on the pump before the frame
# is published (so presence, the nearest-body pick, gestures, the stabiliser and
# the HUD all see the same list), drops a body when:
#   1. limbs  - too many of its measured bones have a length no adult has
#               (GHOST_BONES): a skeleton fitted onto furniture or noise;
#   2. flat   - its tracked joints all sit at one depth (z span under
#               GHOST_FLAT_Z_SPAN_M): a body painted onto a surface;
#   3. depth  - (rechecked per body every KINECT_GHOST_DEPTH_RECHECK_SEC, 0 = no
#               depth check) depth_corroborate says "uncorroborated" (no mass
#               where the joints are), "suspect" (framed by NEARER geometry: a
#               mirror or a TV screen's reflection), or its surround sits at its
#               own depth (surround_same_frac >= DEPTH_SURROUND_FLAT_FRAC: a flat
#               depth blob - a picture or a screen, not a person in front of
#               anything).
# An "unknown" depth verdict (too little depth) never drops a body.
# KNOWN FALSE POSITIVES, which is why it is OFF until tested live: a real person
# standing IN a doorway or framed by a nearer monitor edge reads "suspect"; one
# flat against a wall can read coplanar. The thresholds are seeded from adult
# anatomy and geometry, not calibrated on this sensor.
GHOST_BONES = (
    # (joint a, joint b, min m, max m) - generous adult ranges; hands, thumbs,
    # tips and feet are left out (the SDK's noisiest joints).
    ("head", "neck", 0.05, 0.35),
    ("neck", "spine_shoulder", 0.02, 0.25),
    ("spine_shoulder", "spine_mid", 0.10, 0.50),
    ("spine_mid", "spine_base", 0.08, 0.45),
    ("spine_shoulder", "shoulder_left", 0.08, 0.35),
    ("spine_shoulder", "shoulder_right", 0.08, 0.35),
    ("shoulder_left", "elbow_left", 0.15, 0.45),
    ("shoulder_right", "elbow_right", 0.15, 0.45),
    ("elbow_left", "wrist_left", 0.12, 0.40),
    ("elbow_right", "wrist_right", 0.12, 0.40),
    ("spine_base", "hip_left", 0.03, 0.25),
    ("spine_base", "hip_right", 0.03, 0.25),
    ("hip_left", "knee_left", 0.20, 0.65),
    ("hip_right", "knee_right", 0.20, 0.65),
    ("knee_left", "ankle_left", 0.20, 0.60),
    ("knee_right", "ankle_right", 0.20, 0.60),
)
GHOST_MIN_BONES = 3            # fewer measured bones than this: no limb verdict
GHOST_BAD_BONES_MIN = 2        # at least this many bad bones...
GHOST_BAD_BONE_FRAC = 0.34     # ...AND at least this share of the measured ones
GHOST_FLAT_MIN_JOINTS = 8      # need this many tracked joints for a flat verdict
GHOST_FLAT_Z_SPAN_M = 0.03     # every tracked joint within this depth band = flat
DEPTH_SURROUND_FLAT_FRAC = 0.85  # this share of the ring at the body's own depth
GHOST_DEPTH_REJECT = ("uncorroborated", "suspect")

_ghost_lock = threading.Lock()
_ghost_depth_seen: dict = {}       # body id -> (monotonic checked-at, reason|"")
_ghost_dropped_ids: set = set()    # ids already announced as dropped
_ghost_last: dict = {"checked": 0, "dropped": 0, "reasons": []}
# The newest depth frame the filter itself received as GENUINELY new, and when.
GHOST_DEPTH_MAX_AGE_SEC = 0.5
_ghost_depth_frame: list = [None, 0.0]     # [ndarray|None, monotonic received-at]


def _ghost_cfg(name: str, default):
    """A core.config value read live (user_settings.json applies there), coerced
    to the default's type; a bad value keeps the default. Never raises."""
    try:
        from core import config as _c
        v = getattr(_c, name, default)
        if isinstance(default, bool):
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on", "y")
            return bool(v)
        if isinstance(default, float):
            f = float(v)
            return f if f == f and f not in (float("inf"), float("-inf")) \
                else default
        return v
    except Exception:
        return default


def _ghost_fresh_depth(max_age: float = GHOST_DEPTH_MAX_AGE_SEC):
    """The depth frame the ghost filter may judge a body against, or None.

    get_depth() with require_new=False keeps serving one frozen buffer after the
    depth stream dies, so judging live bodies against it would drop the real
    user ("uncorroborated") on every recheck. Only a frame that arrived new
    (get_depth(require_new=True)) or was received that way within ``max_age``
    seconds is used; otherwise the verdict is "no depth" (unknown, never
    remembered, never a drop). Never raises."""
    try:
        now = time.monotonic()
        d = get_depth(require_new=True)
        if d is not None:
            with _ghost_lock:
                _ghost_depth_frame[0], _ghost_depth_frame[1] = d, now
            return d
        with _ghost_lock:
            held, at = _ghost_depth_frame
        if held is not None and 0.0 <= now - at <= max_age:
            return held
    except Exception:   # pragma: no cover - defensive
        pass
    return None


def ghost_filter_enabled() -> bool:
    """KINECT_GHOST_FILTER_ENABLED (core.config, default False)."""
    return bool(_ghost_cfg("KINECT_GHOST_FILTER_ENABLED", False))


def body_limb_report(joints: dict) -> dict:
    """Score a parsed joint dict's bone lengths against GHOST_BONES. Only bones
    whose BOTH ends are fully tracked are measured. Pure; never raises.
    {"measured": int, "bad": int, "bad_bones": [(a, b, length_m), ...]}"""
    out = {"measured": 0, "bad": 0, "bad_bones": []}
    try:
        for a, b, lo, hi in GHOST_BONES:
            ja, jb = (joints or {}).get(a), (joints or {}).get(b)
            if not (_joint_reliable(ja) and _joint_reliable(jb)):
                continue
            d = _dist3(ja, jb)
            if d is None:
                continue
            out["measured"] += 1
            if not (lo <= d <= hi):
                out["bad"] += 1
                out["bad_bones"].append((a, b, round(float(d), 3)))
    except Exception:   # pragma: no cover - defensive: malformed joints
        pass
    return out


def body_plausibility(body: dict, depth_report: Optional[dict] = None) -> dict:
    """Is this parsed body (a get_bodies() entry) a person in the room? PURE -
    the depth evidence, when there is any, comes in as a depth_corroborate()
    report. Never raises; an unusable body reads as plausible (this filter only
    ever drops on positive evidence).
    {"ok": bool, "reason": str, "limbs": body_limb_report(...),
     "z_span_m": float | None, "depth_verdict": str | None}"""
    out = {"ok": True, "reason": "", "limbs": None, "z_span_m": None,
           "depth_verdict": None}
    try:
        joints = (body or {}).get("joints") or {}
        limbs = body_limb_report(joints)
        out["limbs"] = limbs
        if (limbs["measured"] >= GHOST_MIN_BONES
                and limbs["bad"] >= GHOST_BAD_BONES_MIN
                and limbs["bad"] >= GHOST_BAD_BONE_FRAC * limbs["measured"]):
            out["ok"] = False
            out["reason"] = ("impossible limb lengths (%d of %d bones)"
                             % (limbs["bad"], limbs["measured"]))
            return out
        zs = [float(j[2]) for j in joints.values() if _joint_reliable(j)]
        if zs:
            out["z_span_m"] = round(max(zs) - min(zs), 3)
        if (len(zs) >= GHOST_FLAT_MIN_JOINTS
                and (max(zs) - min(zs)) < GHOST_FLAT_Z_SPAN_M):
            out["ok"] = False
            out["reason"] = ("flat: %d tracked joints within %.0f mm of depth"
                             % (len(zs), (max(zs) - min(zs)) * 1000.0))
            return out
        if isinstance(depth_report, dict):
            verdict = depth_report.get("verdict")
            out["depth_verdict"] = verdict
            if verdict in GHOST_DEPTH_REJECT:
                out["ok"] = False
                out["reason"] = "depth %s" % verdict
                return out
            same = depth_report.get("surround_same_frac")
            if (verdict == "real" and isinstance(same, (int, float))
                    and same >= DEPTH_SURROUND_FLAT_FRAC):
                out["ok"] = False
                out["reason"] = ("flat depth blob: the surround sits at the "
                                 "body's own depth")
                return out
    except Exception:   # pragma: no cover - defensive: malformed body
        out["ok"], out["reason"] = True, ""
    return out


def filter_ghost_bodies(bodies: list, now: Optional[float] = None,
                        depth_fn=None, mapper_fn=None) -> list:
    """The pump's opt-in ghost filter (see the block comment above). With
    KINECT_GHOST_FILTER_ENABLED off this returns ``bodies`` itself, untouched -
    the live path is exactly as before. On, it returns the bodies that pass
    body_plausibility; the depth evidence is read at most once per call, and
    for each body at most every KINECT_GHOST_DEPTH_RECHECK_SEC (its last depth
    verdict is reused in between). Prints one line when a body is first dropped.
    NEVER raises: any failure returns ``bodies`` unfiltered."""
    if not bodies or not ghost_filter_enabled():
        return bodies
    try:
        ts = time.monotonic() if now is None else float(now)
        recheck = float(_ghost_cfg("KINECT_GHOST_DEPTH_RECHECK_SEC", 1.0))
        depth_fn = depth_fn or _ghost_fresh_depth
        mapper_fn = mapper_fn or get_depth_space_mapper
        keep: list = []
        reasons: list = []
        frame_depth: list = []       # [(depth, mapper)] once read this call
        ids = set()
        for b in bodies:
            bid = b.get("id")
            ids.add(bid)
            rep = body_plausibility(b)
            if rep["ok"] and recheck > 0:
                with _ghost_lock:
                    seen = _ghost_depth_seen.get(bid)
                if seen is not None and 0.0 <= ts - seen[0] < recheck:
                    depth_reason = seen[1]
                else:
                    if not frame_depth:
                        d = depth_fn()
                        m = mapper_fn() if d is not None else None
                        frame_depth.append((d, m))
                    d, m = frame_depth[0]
                    depth_reason = ""
                    if d is not None and m is not None:
                        drep = body_plausibility(
                            b, depth_report=depth_corroborate(b, d, m))
                        depth_reason = "" if drep["ok"] else drep["reason"]
                        # Only a real depth read is remembered: with no
                        # frame yet, the next call tries again.
                        with _ghost_lock:
                            _ghost_depth_seen[bid] = (ts, depth_reason)
                if depth_reason:
                    rep = {"ok": False, "reason": depth_reason}
            if rep["ok"]:
                keep.append(b)
                continue
            reasons.append(rep["reason"])
            with _ghost_lock:
                first = bid not in _ghost_dropped_ids
                _ghost_dropped_ids.add(bid)
            if first:
                print("  [kinect] ghost filter dropped a body - "
                      f"{rep['reason']}", flush=True)
        with _ghost_lock:
            for gone in [k for k in _ghost_depth_seen if k not in ids]:
                _ghost_depth_seen.pop(gone, None)
            _ghost_dropped_ids.intersection_update(ids)
            _ghost_last.update(checked=len(bodies),
                               dropped=len(bodies) - len(keep),
                               reasons=reasons)
        return keep
    except Exception:   # pragma: no cover - defensive: never break the body pipe
        return bodies


def ghost_filter_status() -> dict:
    """The last filtered frame: {"enabled", "checked", "dropped", "reasons"}.
    For diagnostics and tests. Never raises."""
    with _ghost_lock:
        out = dict(_ghost_last)
        out["reasons"] = list(_ghost_last.get("reasons") or ())
    out["enabled"] = ghost_filter_enabled()
    return out


def reset_ghost_filter() -> None:
    """Forget every per-body depth verdict and dropped id (tests, a reset)."""
    with _ghost_lock:
        _ghost_depth_seen.clear()
        _ghost_dropped_ids.clear()
        _ghost_last.update(checked=0, dropped=0, reasons=[])
        _ghost_depth_frame[0], _ghost_depth_frame[1] = None, 0.0


def _nearest_body(bodies: list[dict]) -> Optional[dict]:
    """The closest tracked body (smallest positive distance_m), or the first
    body when no distance is known, or None for an empty list. The user at the
    desk is the nearest body, so head-yaw/gaze keys off this one."""
    if not bodies:
        return None
    ranked = sorted(
        bodies,
        key=lambda b: (b.get("distance_m")
                       if isinstance(b.get("distance_m"), (int, float))
                       and b.get("distance_m") > 0 else float("inf")))
    return ranked[0]


def get_hand_states() -> dict:
    """Discrete hand grip for the NEAREST tracked body — the safe accessor the
    air-mouse skill reads. NEVER raises; mirrors the joint accessors' graceful-
    sentinel contract. Shape:
        {"right": "open"|"closed"|"lasso"|"unknown",
         "left":  "open"|"closed"|"lasso"|"unknown",
         "tracked": bool,           # was any body in view this call
         "ts": <monotonic>}
    With no sensor / no body in view, returns both hands "unknown" and
    tracked=False (so a missing Kinect degrades to "I can't see your hand" rather
    than a crash). "Nearest" reuses the same distance_m ranking get_presence and
    the gesture/pointing skills use (the shared _nearest_body helper), so the
    air-mouse follows the same body the rest of JARVIS is tracking."""
    base = {"right": "unknown", "left": "unknown",
            "tracked": False, "ts": time.monotonic()}
    try:
        bodies = get_bodies()
    except Exception:   # pragma: no cover - get_bodies already swallows; belt-and-braces
        return base
    nearest = _nearest_body(bodies)
    if nearest is None:
        return base
    return {
        "right": nearest.get("hand_right", "unknown"),
        "left": nearest.get("hand_left", "unknown"),
        "tracked": True,
        "ts": time.monotonic(),
    }


def get_presence() -> dict:
    """Cheap room-presence summary. NEVER raises — any failure degrades to
    'no one present'. Shape:
        {"present": bool, "count": int, "nearest_m": float | None,
         "facing": bool | None, "head_yaw_deg": float | None,
         "ts": <monotonic>}
    `facing` is True if ANY tracked body looks like it's facing the sensor.
    `head_yaw_deg` is the NEAREST body's facing yaw in degrees (the person at
    the desk) — 0≈square to the sensor, negative=turned toward the sensor's
    left, positive=toward the sensor's right; None when it can't be estimated.
    Computed here (off the same body list the count uses) so the gaze poller
    gets yaw without a second body-frame fetch."""
    base = {"present": False, "count": 0, "nearest_m": None,
            "facing": None, "head_yaw_deg": None, "ts": time.monotonic()}
    try:
        bodies = get_bodies()
    except Exception:   # pragma: no cover - get_bodies already swallows; belt-and-braces
        return base
    if not bodies:
        return base
    distances = [b["distance_m"] for b in bodies if b.get("distance_m")]
    facings = [b["facing"] for b in bodies if b.get("facing") is not None]
    nearest = _nearest_body(bodies)
    yaw = nearest.get("facing_yaw_deg") if nearest else None
    return {
        "present": True,
        "count": len(bodies),
        "nearest_m": round(min(distances), 2) if distances else None,
        "facing": (any(facings) if facings else None),
        "head_yaw_deg": (round(float(yaw), 1) if isinstance(yaw, (int, float))
                         else None),
        "ts": time.monotonic(),
    }


def get_head_yaw() -> Optional[float]:
    """The NEAREST tracked body's facing YAW in degrees, or None when there's no
    body / the joints needed aren't tracked / the Kinect is disabled or absent.
    NEVER raises — the canonical "head direction" accessor the gaze layer reads.

    Convention: ~0° squarely facing the sensor, NEGATIVE when the user has
    turned toward the sensor's LEFT (a left-hand monitor), POSITIVE toward the
    sensor's RIGHT (a right-hand monitor). This is BODY/shoulder-derived facing
    (see _body_facing_yaw for the geometry + honest accuracy notes), NOT an
    HD-face gaze vector — the Kinect v2 Face API is not available on this
    pykinect2 build."""
    try:
        bodies = get_bodies()
    except Exception:   # pragma: no cover - get_bodies already swallows
        return None
    nearest = _nearest_body(bodies)
    if nearest is None:
        return None
    yaw = nearest.get("facing_yaw_deg")
    return float(yaw) if isinstance(yaw, (int, float)) else None


# ─── PART B: stale-runtime guard + always-on body-frame pump ────────────────
# TWO BUGS this pump cures:
#   (1) The runtime streams briefly at boot then the BODY frame stream goes QUIET
#       for minutes while the owner waves: the Kinect body pipe only flows while
#       something READS it, so once reads stop landing has_new_body_frame() stays
#       False forever and every body consumer goes dead though the sensor is fine.
#   (2) The body frame is SINGLE-CONSUMER: get_last_body_frame() clears the
#       new-frame flag, so when several pollers compete (skeleton renderer, this
#       pump, the ~18 Hz gesture poller, the ~30 Hz air-mouse poller) the FIRST
#       reader each frame consumes it and the rest get [] — the pollers starve
#       and gestures/air-mouse never fire even with body data clearly flowing.
#
# THE FIX (shared cache + two layers):
#   1. The ALWAYS-ON pump (started when KINECT_ENABLED) is now the SOLE reader of
#      the sensor frame. Each tick it reads at most one pending frame, parses the
#      bodies ONCE, and publishes them to the shared _body_cache with a monotonic
#      stamp. Run at ~30 Hz so the cache is at most ~33 ms stale — fresh enough
#      for the 30 Hz air-mouse. EVERY consumer (get_bodies + the accessors on it,
#      the skeleton overlay) reads that cache with NO competition, so many reads
#      between two sensor frames all return the SAME bodies (never a spurious []).
#      Singleton-guarded (never two) with a stop event; opens the runtime itself
#      so the cache warms even before any consumer calls in.
#   2. A STALENESS reset: whenever a real new body frame is observed we stamp a
#      monotonic timestamp; if the runtime is open yet no new body frame has
#      arrived for > BODY_STALE_RESET_SEC, reset _runtime[0]=None so the next
#      get_runtime() RE-OPENS the sensor (re-binding a live stream). On builds
#      whose open path verifies streaming before caching, that reopen also
#      retries until frames actually arrive. The pump drives this check, and
#      _read_and_cache_bodies() stamps freshness so a healthy stream never trips it.
BODY_PUMP_INTERVAL_SEC = 1.0 / 30.0   # ~30 Hz: cache ≤~33 ms stale (feeds air-mouse)
BODY_STALE_RESET_SEC = 4.0         # no new body frame for this long → reset+reopen
_last_body_frame_at = [0.0]        # monotonic of the last OBSERVED new body frame
# Color is a FIRST-CLASS stream for the reset decision (the fix for "the skeleton
# preview stopped after a while / on standing up"): a body-only dropout (the owner
# leaving the frustum) must NOT tear down a runtime whose COLOR is still flowing,
# or the preview (which is backed by color) goes dark while gestures keep working.
# get_color_bgr stamps this whenever it delivers a real frame; the stale-reset only
# fires when BOTH body AND color are quiet.
_last_color_frame_at = [0.0]       # monotonic of the last DELIVERED color frame
_body_pump_thread: list[Any] = [None]
_body_pump_stop = threading.Event()
_body_pump_lock = threading.Lock()

# ─── REAL frame loss, and whether the sensor left the bus (2026-10-02) ────
# THE MEASUREMENTS (scratchpad kinect_lab/, 2026-10-02, counting frames only):
# on the owner's desk the Kinect v2 drops off USB (Kernel-PnP 1010 "surprise
# removed ... missing on the bus") about 7.5 s after ANY process switches the
# sensor on - colour+depth+body, colour only, or Open() with no reader at all -
# on a direct Intel root port as well as behind the onboard hub; not while
# it stays closed (35 s control: 0 drops), though ONE more drop can follow a
# close by ~12-13 s (17:50:01 on 10-02, 13.3 s after the lab's last close,
# nothing open in-process). It is back ~2 s later and, while the runtime
# stays open, streams ~6 s and drops again every ~12 s. So the "dies on open" verdict was
# REAL frame loss - but the bridge could not SAY so: its reset line only knew
# that its own two clocks were stale, it told the gate the drop began when it
# NOTICED (4 s late, so a stream that ran 6.3 s was logged as "died within
# 10.3 s"), and nothing in the log separated "the device dropped off USB" from
# "frames stopped while it stayed connected". A standalone test that counted
# has_new_*_frame() polls (permanently True on this pykinect2 build) then
# "streamed for 60 s" through five bus drops and sent the diagnosis back into
# JARVIS.
#
# Now the reset needs the runtime's OWN arrival stamps (_last_*_frame_time,
# advanced only by handle_*_arrived) to agree that no colour or body frame
# arrived for BODY_STALE_RESET_SEC, reports the drop from the last real frame,
# and says what the SDK saw: IKinectSensor::IsAvailable went False within
# ~20 ms of each PnP removal and True again ~2 s later (16:36:12.811 removal ->
# False at .832; 16:36:25.117 -> .132), so it is sampled while a stream is
# quiet. It is the SDK's evidence, not Windows': once (17:49:34.9, 0.6 s
# after a reopen that came 1.7 s after the device re-enumerated) it read
# False for ~2.4 s with NO PnP removal - frames then resumed inside the 4 s
# window, so nothing was reset. Every reset measured so far matched a removal.
_LINK_QUIET_SEC = 0.3              # sample the sensor once frames have been quiet this long
_LINK_SAMPLE_SEC = 0.25            # ...at most this often (a COM property read)
_LINK_MIN_SAMPLES = 3              # this many "available" reads = it stayed connected
_link_lost_at = [0.0]              # monotonic: first "unavailable" read of this stall
_link_samples = [0]                # sensor reads taken during this stall
_link_sampled_at = [0.0]           # monotonic of the last read
_lag_said_for: list[Any] = [None]  # id() of the runtime whose "bookkeeping lag" line was logged
# A runtime stamp more than this far AHEAD of pykinect2's clock is on another
# clock (a foreign build stamping time.time(), a fake), so it cannot vouch for
# a live stream. Trusting it would veto EVERY stale reset - a dead sensor
# never reopened - which is the masking this check must never do.
_STAMP_FUTURE_TOL_SEC = 1.0


def _perf_now() -> float:
    """pykinect2's clock (its time.clock is patched to perf_counter), so a
    runtime's _last_*_frame_time can be aged. A function so tests can pin it."""
    return time.perf_counter()


def _runtime_frame_age(rt, attr: str, perf_now: float) -> Optional[float]:
    """Seconds since ``rt``'s own frame thread last stamped ``attr`` (e.g.
    _last_color_frame_time), or None when the runtime carries no usable stamp
    (a test fake, a foreign build, a stamp from the future - see
    _STAMP_FUTURE_TOL_SEC) - the caller then has only the bridge's own clocks
    to go on. NEVER raises."""
    try:
        t = getattr(rt, attr, None)
        if t is None or isinstance(t, bool):
            return None
        t = float(t)
        if t != t:
            return None
        age = perf_now - t
        if age < -_STAMP_FUTURE_TOL_SEC:
            return None
        return age
    except Exception:
        return None


def _sensor_available(rt) -> Optional[bool]:
    """The SDK's own answer to "is the sensor connected": IKinectSensor's
    IsAvailable on the runtime's sensor. None when it cannot be asked (a
    closed runtime has no _sensor, a fake has none, the read raised). NEVER
    raises."""
    try:
        sensor = getattr(rt, "_sensor", None)
        if sensor is None:
            return None
        v = sensor.IsAvailable
        return v if isinstance(v, bool) else bool(v)
    except Exception:
        return None


def _clear_link_watch() -> None:
    """A real frame arrived, or a runtime was published or dropped: the next
    stall starts with no evidence."""
    _link_lost_at[0] = 0.0
    _link_samples[0] = 0
    _link_sampled_at[0] = 0.0


def _watch_sensor_link(now: Optional[float] = None) -> None:
    """While the open runtime's frames have been quiet for _LINK_QUIET_SEC,
    ask the sensor whether it is still connected (at most every
    _LINK_SAMPLE_SEC) and remember the first "no" of this stall, so the
    stale reset can say whether the device dropped off USB. Never called
    while frames flow, so a healthy stream costs nothing. Under _lock: close()
    cannot release the sensor mid-read. NEVER raises."""
    try:
        if _runtime[0] is None:
            return
        now = time.monotonic() if now is None else now
        last = max(_last_body_frame_at[0], _last_color_frame_at[0])
        if last <= 0.0 or (now - last) < _LINK_QUIET_SEC:
            return
        if _link_sampled_at[0] and (now - _link_sampled_at[0]) < _LINK_SAMPLE_SEC:
            return
        with _lock:
            rt = _runtime[0]
            if rt is None:
                return
            _link_sampled_at[0] = now
            avail = _sensor_available(rt)
            if avail is None:
                return
            _link_samples[0] += 1
            if avail is False and not _link_lost_at[0]:
                _link_lost_at[0] = now
    except Exception:   # pragma: no cover - defensive: odd cells / runtime
        pass


def _pump_is_alive() -> bool:
    """True iff the body pump thread exists and is running. A cheap read used by
    the non-consuming fallback (H3) to decide whether a consumer may read the
    sensor directly (no pump → yes) or must leave the frame for the pump (pump
    alive → serve the cache). NEVER raises."""
    t = _body_pump_thread[0]
    try:
        return t is not None and t.is_alive()
    except Exception:   # pragma: no cover - defensive: odd thread object
        return False


def _ensure_pump_alive() -> bool:
    """Restart the always-on body pump if it SHOULD be running (KINECT enabled) but
    its thread is dead or missing — the self-heal for "the pump thread died and
    nothing restarted it, so the sensor went permanently blind" (H2). reset_if_body_
    stale + the reopen run ONLY from the pump, so a dead pump means no stale-reset
    ever fires again; this is called from get_bodies()'s cold/stale fallback,
    available(), and reset_if_body_stale's re-seed so any of those notices + revives
    it. start_body_pump() is singleton-guarded (no-ops when a pump is already alive
    or when disabled), so this is safe to call freely. Returns True iff it (re)started
    a pump. NEVER raises."""
    if not _ENABLED:
        return False
    if _pump_is_alive():
        return False
    try:
        return start_body_pump()
    except Exception:   # pragma: no cover - defensive: start already guards
        return False


def note_body_frame_seen(now: Optional[float] = None) -> None:
    """Stamp the time a fresh body frame was observed (the staleness clock).
    Called by get_bodies() on a real frame AND by the pump, so a healthy stream
    keeps the clock current and never trips the stale-reset."""
    _last_body_frame_at[0] = time.monotonic() if now is None else now
    if _link_samples[0] or _link_lost_at[0]:
        _clear_link_watch()             # the stall (if any) is over
    _gate_note_frame()


def note_color_frame_seen(now: Optional[float] = None) -> None:
    """Stamp the time a real color frame was delivered (the COLOR staleness clock).
    Called by get_color_bgr on every frame it returns AND by the color-priming pump
    tick, so a healthy color stream keeps this current and the stale-reset can tell
    "body quiet but color live" (a body dropout) from "the whole runtime is dead"."""
    _last_color_frame_at[0] = time.monotonic() if now is None else now
    if _link_samples[0] or _link_lost_at[0]:
        _clear_link_watch()             # the stall (if any) is over
    _gate_note_frame()


def _color_frame_is_stale(now: Optional[float] = None) -> bool:
    """True iff the runtime is OPEN but no color frame has been delivered for longer
    than BODY_STALE_RESET_SEC. Mirrors _body_frame_is_stale for the color stream so
    the reset can require BOTH planes to be quiet. False when no runtime is open or
    no color frame has yet been seen (the open path seeds the window)."""
    if _runtime[0] is None:
        return False
    last = _last_color_frame_at[0]
    if last <= 0.0:
        return False
    now = time.monotonic() if now is None else now
    return (now - last) > BODY_STALE_RESET_SEC


def _prime_color_frame() -> None:
    """Pull the latest color frame (require_new=False) so the COLOR buffer stays
    WARM independent of the face-track read — the durability net for the preview.
    With this, color survives even if the face loop pauses, and a freshly-reopened
    runtime gets color re-primed immediately instead of staying cold (which is what
    made get_color_bgr(require_new=False) keep returning None after a reset). Cheap:
    a buffer copy when a frame exists, a no-op when not. NEVER raises.

    CLOCK-ONLY (v3.0.29): the frame this read copied was thrown away - 30
    discarded 8.3 MB copies a second, each under the SDK's colour lock, beside
    the frame thread that needs that lock to deliver the next frame. All the
    prime ever kept was its bookkeeping: stamp the colour staleness clock and
    the seen-cell when a genuinely new frame had arrived. The SDK's frame
    thread fills the buffer whether or not anyone reads it, so that
    bookkeeping is now done from the runtime's own arrival clock
    (_last_color_frame_time, a float attribute) without touching the pixels.
    A runtime without that clock (a test fake, a foreign build) keeps the old
    read, whose freshness then comes from its readiness flag."""
    try:
        rt = _runtime[0]
        if rt is None or getattr(rt, "_last_color_frame_time", None) is None:
            get_color_bgr(require_new=False)
            return
        with _reading(rt) as live:
            if not live:
                return
            had_new, ct = _frame_time_advanced(
                rt, "_last_color_frame_time", "has_new_color_frame",
                _color_time_seen)
        if had_new:
            if ct is not None:
                _color_time_seen[0] = ct
            note_color_frame_seen()
    except Exception:   # pragma: no cover - get_color_bgr already swallows
        pass


def _body_frame_is_stale(now: Optional[float] = None) -> bool:
    """True iff the runtime is OPEN but no new body frame has been observed for
    longer than BODY_STALE_RESET_SEC. Pure (clock + the two module cells) so it
    is unit-testable. False when no runtime is open (nothing to reset) or when a
    frame has never yet been seen on a freshly-opened runtime within the window
    (the timestamp is seeded at open time by reset_stale_runtime's callers /
    available())."""
    if _runtime[0] is None:
        return False
    last = _last_body_frame_at[0]
    if last <= 0.0:
        return False
    now = time.monotonic() if now is None else now
    return (now - last) > BODY_STALE_RESET_SEC


def reset_if_body_stale(now: Optional[float] = None) -> bool:
    """If BOTH the body AND the color streams have gone stale, drop the cached
    runtime so the NEXT get_runtime() RE-OPENS the sensor (re-binding a live
    stream; on a stream-verifying open path it also retries until frames arrive).
    Returns True iff it performed a reset. Holds the same _lock the open/close path
    uses so it can't race a concurrent reopen. NEVER raises.

    COLOR IS NOW PART OF THE DECISION (the preview-keep-alive fix). The old code
    reset on a BODY-only signal, which tore down the whole shared runtime — and the
    color reader thread with it — whenever the tracked body briefly left the frustum
    (e.g. the owner standing up + sitting back down). Gestures recovered (the body
    pump re-primed body) but the preview's color often did not, so the skeleton
    froze then went dark. Requiring BOTH planes quiet means a body dropout whose
    color is still flowing NO LONGER kills the runtime, so the preview keeps
    rendering; a genuinely dead sensor (no body AND no color) still resets.

    ONLY ON REAL FRAME LOSS (2026-10-02). The bridge's two clocks say when it
    last CONSUMED a frame; the runtime's own _last_*_frame_time stamps say when
    one last ARRIVED. A reset - and the camera gate's "dies on open" verdict it
    feeds - now needs both to agree. A runtime whose colour or body frames are
    still arriving is left alone (logged once: that is a bookkeeping fault in
    the bridge, not a dying sensor). Fakes and builds without the stamps fall
    back to the bridge's clocks alone, as before.

    THE OLD HANDLE IS CLOSED BEFORE ANYTHING CAN REOPEN (2026-10-02): the whole
    drop -> tell the gate -> close runs under _open_attempt_lock, because
    closing the old runtime closes the ONE shared sensor (see the lock's
    comment). A caller that asks meanwhile is told _RESET_IN_PROGRESS (no
    cooldown) or simply waits for the lock, then opens a sensor that is really
    closed.

    THE GATE IS TOLD THE TRUTH: the drop began at the last real frame (not
    BODY_STALE_RESET_SEC later, when the bridge noticed), and whether the SDK
    reported the sensor DISCONNECTED during the stall (see _watch_sensor_link)
    - so its verdict says "drops off USB" only when the device really did."""
    # Cheap lock-free pre-check: the pump calls this ~30 times a second.
    if not (_body_frame_is_stale(now) and _color_frame_is_stale(now)):
        return False
    if not _open_attempt_lock.acquire(timeout=0.5):
        # An open is in flight (so there is no published runtime to reset);
        # the next tick looks again.
        return False
    try:
        with _lock:
            body_stale = _body_frame_is_stale(now)
            color_stale = _color_frame_is_stale(now)
            if not (body_stale and color_stale):
                return False
            rt = _runtime[0]
            stamp = time.monotonic() if now is None else now
            # REAL frame loss: the runtime's own arrival stamps must agree.
            perf_now = _perf_now()
            ages = [a for a in (
                _runtime_frame_age(rt, "_last_color_frame_time", perf_now),
                _runtime_frame_age(rt, "_last_body_frame_time", perf_now))
                if a is not None]
            if ages and min(ages) <= BODY_STALE_RESET_SEC:
                if _lag_said_for[0] != id(rt):
                    _lag_said_for[0] = id(rt)
                    print(f"  [kinect] the bridge's frame clocks are stale but "
                          f"the sensor is still delivering (newest frame "
                          f"{max(0.0, min(ages)):.1f}s ago) - NOT resetting it; "
                          f"that is a bridge bookkeeping fault, not a dying "
                          f"sensor{_ms()}")
                return False
            # How long the stream has really been silent: since the bridge
            # last consumed a REAL frame (the pump reads within ~33 ms of an
            # arrival; measured to track the runtime's stamps within 0.07 s).
            last_seen = max(_last_body_frame_at[0], _last_color_frame_at[0])
            quiet_s = max(0.0, stamp - last_seen)
            lost_at = _link_lost_at[0]
            if lost_at:
                off_bus: Optional[bool] = True
                lost_after = max(0.0, lost_at - last_seen)
            elif _link_samples[0] >= _LINK_MIN_SAMPLES:
                off_bus, lost_after = False, 0.0
            else:
                off_bus, lost_after = None, 0.0
            _clear_link_watch()
            _runtime[0] = None
            # Re-seed BOTH clocks so the freshly-reopened runtime gets a full window to
            # start streaming before it could be judged stale again.
            _last_body_frame_at[0] = stamp
            _last_color_frame_at[0] = stamp
            # Zero the per-stream seen-cells: the dead instance's frame-time stamps
            # must not carry over to the reopened one (_publish_runtime re-seeds them
            # from the fresh instance on the next successful open).
            _color_time_seen[0] = 0.0
            _body_time_seen[0] = 0.0
            _depth_time_seen[0] = 0.0
            _last_depth_frame_at[0] = stamp
            # Anyone who asks while the old handle closes is told so - and is
            # neither latched nor put on a cooldown (_publish_open_failure).
            _reset_in_progress[0] = True
            cause = f"no colour or body frame for {quiet_s:.1f}s"
            if off_bus is True:
                seen = (f"; the sensor dropped off USB - the Kinect runtime "
                        f"reported it disconnected (first seen "
                        f"{lost_after:.1f}s after its last frame)")
            elif off_bus is False:
                seen = ("; the sensor stayed connected - the Kinect runtime "
                        "never reported it unavailable")
            else:
                seen = ""
            print("  [kinect] body AND color streams stale > "
                  f"{BODY_STALE_RESET_SEC:.0f}s - resetting runtime to reopen a live "
                  f"stream ({cause}{seen}){_ms()}")
        # A sensor that WAS streaming just went quiet on both planes: that is a
        # device DROP to the camera gate (one input to the USB-storm breaker), and
        # the reopen the pump is about to try is a RECOVERY, which spends a backoff
        # rung - so a sensor that keeps dying is reopened at 30/60/120/300/600 s,
        # not every BODY_STALE_RESET_SEC. A sensor that dies within seconds of
        # EVERY open (R11; measured 2026-10-02: it drops off USB ~7.5 s after it
        # is switched on, whatever reads it) is then put on the gate's slow
        # dies-on-open retry (30 min, then hourly) and the owner is told once.
        # Outside _lock: the gate may log.
        _gate_call("unhold", _GATE_KEY, _GATE_COMPONENT)
        _gate_note_drop(quiet_s, cause, off_bus)
        # Release the old handle BEFORE the open lock: its close() closes the
        # one shared sensor, so nothing may have opened a new runtime on it
        # yet. _safe_close_runtime (v2.0.180) waits for readers still inside
        # it and - guarded build - for its frame thread to stop first.
        _safe_close_runtime(rt)
    finally:
        _reset_in_progress[0] = False
        _open_attempt_lock.release()
    # The reopen is driven by the pump; if the pump thread has died, the reset we
    # just performed would never be followed by a reopen and the sensor would stay
    # dark. Make sure the pump is alive so the next tick reopens the live stream (L2).
    _ensure_pump_alive()
    return True


def _gate_note_drop(quiet_s: float, cause: str,
                    off_bus: Optional[bool]) -> None:
    """Report the stale-stream drop to the camera gate: when it began (seconds
    before now - the gate keeps its own clock), what was seen, and whether the
    SDK said the sensor left the bus. A gate without those keywords still gets
    the drop. NEVER raises."""
    g = _open_gate[0]
    if g is None:
        return
    try:
        g.note_drop(_GATE_KEY, _GATE_COMPONENT, onset_ago=float(quiet_s),
                    cause=cause, off_bus=off_bus)
        return
    except TypeError:
        pass
    except Exception:
        return
    _gate_call("note_drop", _GATE_KEY, _GATE_COMPONENT)


def _pump_tick() -> None:
    """One body-pump tick — the SOLE reader of the single-consumer body frame.
    Reads any pending frame ONCE via _read_and_cache_bodies(), which parses the
    bodies, publishes them to the shared cache, and stamps freshness; then resets
    the runtime if the stream has gone stale. Every consumer (get_bodies and the
    accessors built on it, the skeleton overlay) then reads that shared cache with
    NO per-frame competition — the cure for the gesture/air-mouse starvation.

    Because the pump now OWNS the read, it also OPENS the runtime when KINECT is
    enabled (via get_runtime() inside _read_and_cache_bodies) so the cache stays
    warm even when no consumer has called in yet. NEVER raises — a glitch just
    skips this tick. Factored out of the loop so it is unit-testable without a
    thread."""
    if not _ENABLED:
        return
    try:
        # Sole frame read → parse → publish to the shared cache (+ stamp the
        # staleness clock when a real frame arrived). This also lazily opens the
        # runtime when enabled, so the body pipe is kept warm with no consumer.
        _read_and_cache_bodies()
    except Exception:   # pragma: no cover - defensive: _read_and_cache_bodies already swallows
        pass
    # Keep the COLOR buffer warm too (preview-keep-alive fix): pull the latest
    # color frame so it stays primed independent of the face-track read, and so a
    # reopened runtime gets color re-primed immediately rather than staying cold
    # (which is what made get_color_bgr(require_new=False) keep returning None).
    _prime_color_frame()
    # While the stream is quiet, ask the SDK whether the sensor is still
    # connected, so a reset can say "it dropped off USB" only when it did.
    _watch_sensor_link()
    # Layer 2: reset a runtime ONLY when BOTH body AND color have gone quiet (a
    # body-only dropout whose color is fine must not tear down the preview).
    try:
        reset_if_body_stale()
    except Exception:   # pragma: no cover - reset already swallows
        pass


# PER-LOOP stop Event (M3). The old design shared one module-level Event that a
# new start_body_pump() CLEARED — so a fast set_enabled(False)→(True) could clear
# the stop before the OLD loop noticed it, leaving two pumps fighting over the
# single-consumer body frame. Each loop now closes over its OWN Event and also
# checks its thread identity, so a superseded loop exits promptly even if a newer
# start re-cleared the shared event. _body_pump_stop_current holds the live loop's
# Event so stop_body_pump() can signal exactly the running one; _body_pump_token
# holds its unique identity for the supersede check.
_body_pump_stop_current: list[Any] = [None]
_body_pump_token: list[Any] = [None]


def _body_pump_loop(stop: "threading.Event", token: object) -> None:  # pragma: no cover - non-terminating daemon; _pump_tick is unit-tested directly
    """Always-on daemon: tick the body pump until told to exit. `stop` is THIS
    loop's own Event (not the shared one) and `token` is this loop's unique
    identity; the loop exits when its own stop is set, the shared stop is set, the
    bridge is disabled, OR it has been SUPERSEDED (a newer start installed a
    different token in _body_pump_token) — the identity check that guarantees a fast
    disable→enable can't leave two pumps fighting the single-consumer body frame
    (M3). Cheap — a few getattr + a readiness poll per tick."""
    while not stop.is_set() and not _body_pump_stop.is_set():
        # Superseded by a newer pump, or disabled → stand down so only the current
        # pump reads the single-consumer body frame.
        if _body_pump_token[0] is not token or not _ENABLED:
            return
        try:
            _pump_tick()
        except Exception:
            pass
        stop.wait(BODY_PUMP_INTERVAL_SEC)


def start_body_pump() -> bool:
    """Start the always-on body-frame pump (singleton — never two). Called from
    set_enabled(True). Returns True iff it started a NEW thread; False if one was
    already running or the bridge is disabled. The thread self-exits when its own
    stop Event is set (close/disable) or it is superseded, and is a daemon so it
    never blocks shutdown."""
    with _body_pump_lock:
        if not _ENABLED:
            return False
        t = _body_pump_thread[0]
        if t is not None and getattr(t, "is_alive", lambda: False)():
            return False
        # Fresh PER-LOOP stop Event + identity token so a prior loop (whose Event we
        # do NOT clear, and whose token we now supersede) stands down — the M3 fix.
        # Clear the shared event too (legacy callers / belt-and-braces) without
        # disturbing the old loop, which keys off its own Event + the token check.
        stop = threading.Event()
        token = object()
        _body_pump_stop_current[0] = stop
        _body_pump_token[0] = token
        _body_pump_stop.clear()
        # Seed BOTH freshness clocks so a just-enabled pump gives the streams a
        # full window to come up before the stale-reset could fire.
        now0 = time.monotonic()
        _last_body_frame_at[0] = now0
        _last_color_frame_at[0] = now0
        t = threading.Thread(target=_body_pump_loop, name="kinect-body-pump",
                             args=(stop, token), daemon=True)
        _body_pump_thread[0] = t
        t.start()
        return True


def stop_body_pump() -> None:
    """Signal the body-frame pump to exit. Idempotent + safe when none ran.
    Called from close()/set_enabled(False). Also drops the shared body cache so a
    closed/disabled sensor reports [] immediately rather than serving a stale body
    list for up to BODY_CACHE_FRESH_SEC after the stream is gone."""
    # Signal BOTH the shared event (legacy) AND the live loop's own Event (M3) so
    # the currently-running pump exits even though each loop now keys off its own.
    _body_pump_stop.set()
    cur = _body_pump_stop_current[0]
    if cur is not None:
        try:
            cur.set()
        except Exception:   # pragma: no cover - defensive: odd event object
            pass
    with _body_pump_lock:
        _body_pump_thread[0] = None
        _body_pump_stop_current[0] = None
        _body_pump_token[0] = None
    # Invalidate the cache: with no pump reading, a lingering entry must not be
    # served. None (not []) so get_bodies() treats it as cold → one-shot read.
    with _body_cache_lock:
        _body_cache[0] = None
        _body_cache_at[0] = 0.0
    # Same for the shared hand stabiliser: no pump, no fresh frames, no snapshot
    # (a reopened sensor starts clean instead of resuming a stale hand state).
    reset_tracking()


# ─── lifecycle ────────────────────────────────────────────────────────────

def close(final: bool = False) -> None:
    """Release the runtime. Safe to call repeatedly (idempotent) and safe
    when no runtime was ever opened. Also signals the body-frame pump to stop
    (PART B) so a closed sensor has no pump ticking against a dead runtime.

    final=True makes the close STICK: it clears _ENABLED first so nothing can
    re-open the sensor behind us. Without it, close() was RESURRECTABLE — the
    body pump ticks at 30 Hz, so a tick already past its stop-check calls
    get_runtime(), finds _runtime[0] None but _ENABLED still True, opens a
    FRESH PyKinectRuntime, and _publish_runtime even starts a NEW pump thread.
    On the exit path that means a thread is holding a live Kinect driver handle
    microseconds before TerminateProcess — precisely the "driver-parked thread
    can't be reaped" corpse class v2.0.57 exists to prevent (and a plausible
    cause of the sensor staying wedged across restarts). 2026-07-14 audit."""
    global _ENABLED
    if final:
        _ENABLED = False
    stop_body_pump()
    _gate_call("unhold", _GATE_KEY, _GATE_COMPONENT)
    with _lock:
        rt = _runtime[0]
        _runtime[0] = None
        _clear_link_watch()
        if rt is None:
            return
        # PyKinectRuntime exposes .close() in recent builds; older ones rely on
        # __del__. _safe_close_runtime (v2.0.180): readers out first, then the
        # (guarded) close, swallowing anything.
        _safe_close_runtime(rt)


# ─── drop-in cv2.VideoCapture shim ────────────────────────────────────────

class KinectCapture:
    """A cv2.VideoCapture work-alike backed by the Kinect color stream, so the
    monolith's _open_capture() can hand the face-tracking loop a Kinect source
    without any other change: `.read()` returns (ret, bgr_frame) and
    `.release()` is a no-op-safe teardown.

    The underlying runtime is the shared singleton (opening a Kinect twice
    fails), so .release() does NOT close it — other consumers (presence poller,
    voice actions) may still need it. Call kinect_bridge.close() to actually
    release the sensor."""

    def __init__(self):
        # Touch the runtime so a misconfigured / disabled Kinect surfaces at
        # open time the way cv2.VideoCapture(idx).isOpened() would.
        rt, err = get_runtime()
        self._opened = rt is not None
        self._open_error = err

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        """Return (ret, frame) like cv2.VideoCapture.read(): (True, bgr) with
        the most recent color frame, or (False, None) only when the sensor is
        genuinely unavailable. require_new=False so a poll faster than the
        sensor's frame rate returns the last frame rather than a false
        read-failure that would make the face-track loop reopen a webcam."""
        frame = get_color_bgr(require_new=False)
        if frame is None:
            return False, None
        return True, frame

    def set(self, *_a, **_k) -> bool:
        # cv2 callers set FRAME_WIDTH/HEIGHT/BUFFERSIZE; the Kinect resolution
        # is fixed, so accept and ignore (matches cv2 returning False for an
        # unsupported prop without raising).
        return False

    def get(self, prop):
        # Report the fixed Kinect color geometry for the two props the
        # face-track open path reads back (CAP_PROP_FRAME_WIDTH=3, HEIGHT=4).
        if prop == 3:
            return 1920.0
        if prop == 4:
            return 1080.0
        return 0.0

    def release(self) -> None:
        # Do NOT close the shared singleton here (see class docstring).
        self._opened = False
