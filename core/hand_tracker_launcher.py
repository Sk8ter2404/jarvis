"""Starts, watches and stops the hand tracker service (tools/hand_tracker_service.py).

The service runs in its OWN venv (MediaPipe + websockets + OpenCV 5, none of
which belong in JARVIS's environment), so JARVIS only ever sees a child
process, a heartbeat file and a websocket on 127.0.0.1.

  * start()  spawns ``HAND_TRACK_PYTHON tools/hand_tracker_service.py ...`` as
             a hidden, windowless child (same recipe as the clone voice
             server) and starts the keeper thread. Prerequisites are checked
             first and an honest reason is returned when one is missing (venv
             python, the service script, the .task model). Idempotent.
  * keeper   once a second: touches data/.handtrack_jarvis_alive (the service
             exits when this stops, and when JARVIS's pid is gone), and
             restarts a service that died - at most MAX_RESTARTS times in
             RESTART_WINDOW_S, then it gives up with one log line.
  * stop()   asks the child to exit by removing its lifeline (it also gets a
             terminate after a short grace) and removes the heartbeat files.
             Hand tracking off means NOTHING runs and no frames are copied.
  * Kinect pump (2026-11-17): start() / stop() also start / stop
             core.handtrack_depth's Kinect pump, the thread that hands the
             tracker Kinect colour frames at the sensor's rate (it stands still
             unless the Kinect is the selected camera and the tracker is alive).
  * Kinect colour publisher (v3.0.29, HAND_TRACK_KINECT_PUBLISHER, default
             OFF): start() / the keeper / stop() also run
             tools/kinect_color_publisher.py (KinectPublisherProc) while the
             Kinect is the tracker's camera - a child that writes the colour
             frames itself, on the tracker's lifeline file.
  * --camera / --det-conf / --presence-conf / --track-conf (2026-11-17): the
             camera kind the tracker starts with (its size / score limits;
             each frame's header can still say otherwise) and MediaPipe's three
             confidences from HAND_TRACK_DET_CONF / _PRESENCE_CONF /
             _TRACKING_CONF.
  * v3.0.29 (keep the tracker alive through stalls, keep its stats):
             --stale-s from HAND_TRACK_STALE_S (120; was the service's fixed
             15 s, so any 15 s JARVIS stall killed the tracker and lost the
             hand), also given to the colour publisher; each start keeps the
             previous run's log as hand_tracker.log.prev instead of wiping it;
             the keeper copies the tracker's "stats 30s" and "exiting:" lines
             into JARVIS's own log as "[hand-track] tracker: ..."; and a keeper
             pass more than KEEPER_LATE_S late says so ("keeper ran Ns late":
             JARVIS itself stalled).

Never raises into callers. Stdlib only. Tests: tests/test_hand_tracker_launcher.py
(fake Popen, fake clock; no real subprocess).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Callable, Optional

from core import handtrack_frames as _frames

MAX_RESTARTS = 3
RESTART_WINDOW_S = 600.0
KEEPER_PERIOD_S = 1.0
STOP_GRACE_S = 3.0
# v3.0.29: a keeper pass this much later than KEEPER_PERIOD_S is logged.
KEEPER_LATE_S = 5.0
# HAND_TRACK_STALE_S is clamped to this range (a bad value = the default).
STALE_DEFAULT_S = 120.0
STALE_MIN_S, STALE_MAX_S = 5.0, 3600.0
# The tracker log lines the keeper copies into JARVIS's log (v3.0.29): its
# 30 s rate summary and its exit reason. Matched after the "[hand-tracker] "
# prefix the service prints (tools/hand_tracker_service.log).
RELAY_PREFIXES = ("stats ", "exiting:")
RELAY_READ_MAX = 64 * 1024        # read at most this much of the log per pass
_STRIP_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONEXECUTABLE",
              "__PYVENV_LAUNCHER__")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVICE_SCRIPT = os.path.join(_ROOT, "tools", "hand_tracker_service.py")
LOG_PATH = os.path.join(_ROOT, "data", "logs", "hand_tracker.log")


def _cfg(name: str, default):
    try:
        from core import config
        return getattr(config, name, default)
    except Exception:
        return default


CAMERA_KINDS = ("webcam", "kinect")
CONF_DEFAULT = 0.5
CONF_MIN, CONF_MAX = 0.05, 0.95


def build_argv(python: str, script: str, model: str, port: int,
               jarvis_pid: int, alive: str, jarvis_alive: str,
               camera: str = "", det_conf=None, presence_conf=None,
               track_conf=None, stale_s=None):
    """The service's command line (a list: no shell). ``camera`` (one of
    CAMERA_KINDS), the three confidences and ``stale_s`` (--stale-s) are only
    passed when given."""
    argv = [python, "-u", script, "--host", "127.0.0.1", "--port", str(int(port)),
            "--model", model, "--alive", alive, "--jarvis-pid", str(int(jarvis_pid)),
            "--jarvis-alive", jarvis_alive]
    if camera in CAMERA_KINDS:
        argv += ["--camera", camera]
    for flag, val in (("--det-conf", det_conf), ("--presence-conf", presence_conf),
                      ("--track-conf", track_conf)):
        if val is not None:
            argv += [flag, f"{float(val):.2f}"]
    if stale_s is not None:
        argv += ["--stale-s", f"{float(stale_s):g}"]
    return argv


def camera_kind() -> str:
    """"kinect" when the tracker's frames will come from the Kinect
    (HAND_TRACK_CAMERA, or a Kinect hologram that is up), else "webcam".
    Live 11-17: the desktop runs HAND_TRACK_CAMERA = "kinect", whose wide view
    makes hands ~0.065 of the frame height at 1.2 m - under the webcam-tuned
    0.075 floor, so palm_hold / pinch_hold almost never fired. Never raises."""
    try:
        from core import handtrack_depth
        setting = str(_cfg("HAND_TRACK_CAMERA", "primary") or "primary")
        eff = handtrack_depth.effective_camera_setting(setting)
        return "kinect" if handtrack_depth.is_kinect_setting(eff) else "webcam"
    except Exception:
        return "webcam"


def stale_value() -> float:
    """HAND_TRACK_STALE_S in seconds, clamped to STALE_MIN_S..STALE_MAX_S; a
    bad value falls back to STALE_DEFAULT_S. Never raises."""
    try:
        v = float(_cfg("HAND_TRACK_STALE_S", STALE_DEFAULT_S))
    except Exception:
        return STALE_DEFAULT_S
    if v != v:                                       # NaN
        return STALE_DEFAULT_S
    return min(STALE_MAX_S, max(STALE_MIN_S, v))


def relay_line(raw: str) -> str:
    """The session-log copy of one tracker log line, or "" when it is not one
    worth copying (RELAY_PREFIXES, after the service's "[hand-tracker] ")."""
    line = str(raw or "").strip()
    tag = "[hand-tracker] "
    if not line.startswith(tag):
        return ""
    body = line[len(tag):]
    if not body.startswith(RELAY_PREFIXES):
        return ""
    return "  [hand-track] tracker: " + body


def conf_value(name: str) -> float:
    """A MediaPipe confidence setting, clamped to CONF_MIN..CONF_MAX; a bad
    value falls back to CONF_DEFAULT (0.5, MediaPipe's own default)."""
    try:
        v = float(_cfg(name, CONF_DEFAULT))
    except Exception:
        return CONF_DEFAULT
    if v != v:                                       # NaN
        return CONF_DEFAULT
    return min(CONF_MAX, max(CONF_MIN, v))


class _DepthPumpHook:
    """core.handtrack_depth's Kinect pump, imported when first used (the
    module-level LAUNCHER's default; tests pass their own or none)."""

    @staticmethod
    def start() -> bool:
        try:
            from core import handtrack_depth
            return bool(handtrack_depth.start_pump())
        except Exception:
            return False

    @staticmethod
    def stop() -> bool:
        try:
            from core import handtrack_depth
            return bool(handtrack_depth.stop_pump())
        except Exception:
            return False


# ── the out-of-process Kinect colour publisher (v3.0.29) ─────────────────
# tools/kinect_color_publisher.py: a child on JARVIS's own Python that opens a
# colour-only Kinect runtime and writes the tracker's frame segment itself
# (core/handtrack_depth.KinectFeed then publishes only the depth). Started
# next to the tracker ONLY when HAND_TRACK_KINECT_PUBLISHER is on (default
# OFF) and the tracker's camera is the Kinect; it lives on the same lifeline
# file as the tracker (it exits when the launcher removes it, or when JARVIS's
# pid is gone), and the keeper restarts it at most PUBLISHER_MAX_RESTARTS
# times in RESTART_WINDOW_S.
PUBLISHER_SCRIPT = os.path.join(_ROOT, "tools", "kinect_color_publisher.py")
PUBLISHER_LOG_PATH = os.path.join(_ROOT, "data", "logs", "kinect_color_publisher.log")
PUBLISHER_MAX_RESTARTS = 3


def build_publisher_argv(python: str, script: str, jarvis_pid: int,
                         jarvis_alive: str, heartbeat: str,
                         tracker_alive: str, stale_s=None) -> list:
    """The publisher's command line (a list: no shell). ``stale_s``
    (--stale-s, the same lifeline limit as the tracker's) only when given."""
    argv = [python, "-u", script, "--jarvis-pid", str(int(jarvis_pid)),
            "--jarvis-alive", jarvis_alive, "--heartbeat", heartbeat,
            "--tracker-alive", tracker_alive]
    if stale_s is not None:
        argv += ["--stale-s", f"{float(stale_s):g}"]
    return argv


def publisher_python() -> str:
    """HAND_TRACK_KINECT_PUBLISHER_PYTHON, or JARVIS's own interpreter (the
    one with pykinect2 + numpy + cv2). Never raises."""
    try:
        import sys
        py = str(_cfg("HAND_TRACK_KINECT_PUBLISHER_PYTHON", "") or "").strip()
        return py or str(sys.executable or "")
    except Exception:
        return ""


def publisher_wanted() -> bool:
    """HAND_TRACK_KINECT_PUBLISHER on, the Kinect enabled and the tracker's
    camera is the Kinect. Never raises."""
    try:
        return (bool(_cfg("HAND_TRACK_KINECT_PUBLISHER", False))
                and bool(_cfg("KINECT_ENABLED", False))
                and camera_kind() == "kinect")
    except Exception:
        return False


def _heartbeat_path() -> str:
    try:
        from core import handtrack_depth
        return handtrack_depth.publisher_heartbeat_path()
    except Exception:
        return os.path.join(_ROOT, "data", ".handtrack_kinect_pub")


class KinectPublisherProc:
    """Starts / restarts / stops the colour publisher child. Injectable like
    the launcher (fake Popen, fake clock) so tests never start a process."""

    def __init__(self, *, popen: Optional[Callable] = None,
                 clock: Callable[[], float] = time.monotonic,
                 pid: Optional[int] = None, log: Callable[[str], None] = print,
                 exists: Callable[[str], bool] = os.path.isfile,
                 alive_file: Optional[str] = None,
                 jarvis_file: Optional[str] = None,
                 heartbeat_file: Optional[str] = None,
                 log_path: Optional[str] = None,
                 wanted: Optional[Callable[[], bool]] = None,
                 python: Optional[Callable[[], str]] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._popen = popen
        self._clock = clock
        self._pid = pid if pid is not None else os.getpid()
        self._log = log
        self._exists = exists
        self._alive_file = alive_file or _frames.alive_path()
        self._jarvis_file = jarvis_file or _frames.jarvis_alive_path()
        self._heartbeat_file = heartbeat_file or _heartbeat_path()
        self._log_path = log_path or PUBLISHER_LOG_PATH
        self._wanted_fn = wanted or publisher_wanted
        self._python_fn = python or publisher_python
        self._sleep = sleep
        self._mu = threading.RLock()
        self._proc = None
        self._restarts: list = []
        self._gave_up = False
        self._last_error = ""
        self.argv = None

    def wanted(self) -> bool:
        try:
            return bool(self._wanted_fn())
        except Exception:
            return False

    def running(self) -> bool:
        with self._mu:
            p = self._proc
        try:
            return p is not None and p.poll() is None
        except Exception:
            return False

    def start(self) -> bool:
        """Start the child when wanted and not running. True when it runs
        after this call. Never raises."""
        try:
            with self._mu:
                if not self.wanted():
                    self._stop_unwanted()
                    return False
                self._gave_up = False
                if self.running():
                    return True
                return self._spawn()
        except Exception as e:
            self._last_error = f"{type(e).__name__}: {e}"
            return False

    def tick(self) -> None:
        """Keeper pass: restart a child that died (bounded). Never raises."""
        try:
            with self._mu:
                if self._proc is not None and not self.wanted():
                    self._stop_unwanted()
                    return
                if self._proc is None or self._gave_up or self.running():
                    return
                now = self._clock()
                self._restarts = [t for t in self._restarts if now - t < RESTART_WINDOW_S]
                code = None
                try:
                    code = self._proc.poll()
                except Exception:
                    pass
                if len(self._restarts) >= PUBLISHER_MAX_RESTARTS:
                    self._gave_up = True
                    self._last_error = "the Kinect colour publisher kept stopping"
                    self._log(f"  [hand-track] the Kinect colour publisher stopped "
                              f"{PUBLISHER_MAX_RESTARTS} times in "
                              f"{int(RESTART_WINDOW_S // 60)} min - JARVIS feeds the "
                              "tracker itself until hand tracking is switched on again")
                    return
                self._restarts.append(now)
                self._log(f"  [hand-track] the Kinect colour publisher exited "
                          f"(code {code}); restarting")
                self._spawn()
        except Exception as e:   # pragma: no cover - defensive
            self._last_error = f"{type(e).__name__}: {e}"

    def _stop_unwanted(self) -> None:
        """Stop a child that is no longer wanted (v3.0.29 review): the
        setting was switched off, the Kinect was disabled, or the tracker's
        camera is no longer the Kinect (a webcam, or a Kinect hologram that
        closed). The child reads no settings and exits only with JARVIS's
        lifeline, which the tracker still needs, so it is terminated at once:
        otherwise it kept writing Kinect colour next to JARVIS's own writer
        (now without the lock) or next to the webcam pump, and kept the
        sensor open after KINECT_ENABLED went off. It is started again with
        hand tracking. Never raises."""
        try:
            if self._proc is None:
                return
            if self.running():
                self._log("  [hand-track] the Kinect colour publisher is no "
                          "longer wanted - stopping it")
            self.stop(grace_s=0.0)
        except Exception as e:   # pragma: no cover - defensive
            self._last_error = f"{type(e).__name__}: {e}"

    def stop(self, grace_s: float = STOP_GRACE_S) -> None:
        """Stop the child: the launcher has already removed the lifeline it
        watches (it then closes its runtime and exits by itself); terminate
        only if it lingers past `grace_s`. Never raises."""
        with self._mu:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            deadline = self._clock() + max(0.0, float(grace_s))
            while proc.poll() is None and self._clock() < deadline:
                self._sleep(0.05)
            if proc.poll() is None:
                proc.terminate()
        except Exception:
            pass
        try:
            os.remove(self._heartbeat_file)
        except OSError:
            pass
        self._log("  [hand-track] Kinect colour publisher stopped")

    def _spawn(self) -> bool:
        py = self._python_fn()
        if not py or not self._exists(py):
            self._last_error = "no Python for the Kinect colour publisher"
            self._log("  [hand-track] Kinect colour publisher not started: "
                      + self._last_error)
            return False
        if not self._exists(PUBLISHER_SCRIPT):
            self._last_error = "the Kinect colour publisher script is missing"
            self._log("  [hand-track] Kinect colour publisher not started: "
                      + self._last_error)
            return False
        argv = build_publisher_argv(py, PUBLISHER_SCRIPT, self._pid,
                                    self._jarvis_file, self._heartbeat_file,
                                    self._alive_file, stale_s=stale_value())
        self.argv = argv
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        kw = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT,
              "close_fds": True, "env": env, "cwd": _ROOT}
        if os.name == "nt":
            kw["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        logf = None
        try:
            try:
                os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
                try:                      # keep the previous run's log
                    os.replace(self._log_path, self._log_path + ".prev")
                except OSError:
                    pass
                logf = open(self._log_path, "wb")
                kw["stdout"] = logf
            except OSError:
                kw["stdout"] = subprocess.DEVNULL
            popen = self._popen or subprocess.Popen
            self._proc = popen(argv, **kw)
            self._log("  [hand-track] Kinect colour publisher started (pid "
                      f"{getattr(self._proc, 'pid', '?')}); log: "
                      "data/logs/kinect_color_publisher.log")
            return True
        except Exception as e:
            self._proc = None
            self._last_error = f"{type(e).__name__}: {e}"
            self._log("  [hand-track] could not start the Kinect colour publisher: "
                      + self._last_error)
            return False
        finally:
            if logf is not None:
                try:
                    logf.close()
                except Exception:
                    pass

    def status(self) -> dict:
        return {"wanted": self.wanted(), "running": self.running(),
                "gave_up": self._gave_up, "restarts": len(self._restarts),
                "last_error": self._last_error}


class HandTrackerLauncher:
    def __init__(self, *, popen: Optional[Callable] = None,
                 clock: Callable[[], float] = time.monotonic,
                 pid: Optional[int] = None, log: Callable[[str], None] = print,
                 exists: Callable[[str], bool] = os.path.isfile,
                 alive_file: Optional[str] = None,
                 jarvis_file: Optional[str] = None,
                 log_path: Optional[str] = None,
                 start_keeper: bool = True,
                 kinect_pump=None,
                 kinect_publisher=None):
        self._popen = popen
        # start() / stop() objects for the Kinect pump (None = no pump: tests).
        self._kinect_pump = kinect_pump
        # start() / tick() / stop() for the colour publisher child (v3.0.29;
        # None = none: tests). It only ever starts when publisher_wanted().
        self._kinect_publisher = kinect_publisher
        self._clock = clock
        self._pid = pid if pid is not None else os.getpid()
        self._log = log
        self._exists = exists
        self._alive_file = alive_file or _frames.alive_path()
        self._jarvis_file = jarvis_file or _frames.jarvis_alive_path()
        self._start_keeper = start_keeper
        self._log_path = log_path or LOG_PATH
        self._mu = threading.RLock()
        self._proc = None
        self._wanted = False
        self._restarts: list = []
        self._gave_up = False
        self._last_error = ""
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._argv = None
        self._started_at = 0.0
        self._last_tick: Optional[float] = None   # keeper-late check (v3.0.29)
        self._relay_pos = 0                       # bytes of the tracker log relayed
        self._relay_tail = b""                    # an unfinished last line

    # ── prerequisites ───────────────────────────────────────────────────
    def prerequisites(self) -> str:
        """'' when the service can be started, else why not (one sentence)."""
        py = str(_cfg("HAND_TRACK_PYTHON", ""))
        model = str(_cfg("HAND_TRACK_MODEL", ""))
        if not py or not self._exists(py):
            return ("the hand tracker's Python environment isn't installed "
                    "(HAND_TRACK_PYTHON)")
        if not self._exists(SERVICE_SCRIPT):
            return "the hand tracker script is missing"
        if not model or not self._exists(model):
            return "the hand model file isn't downloaded (HAND_TRACK_MODEL)"
        return ""

    # ── lifecycle ───────────────────────────────────────────────────────
    def start(self) -> tuple:
        """(ok, message). Starts the service unless it is already running."""
        with self._mu:
            self._wanted = True
            self._gave_up = False
            self._last_tick = None
            if self.running():
                self._pump_start()
                self._publisher_call("start")
                return True, "already running"
            why = self.prerequisites()
            if why:
                self._wanted = False
                self._last_error = why
                return False, why
            self._touch_lifeline()
            ok, msg = self._spawn()
            if not ok:
                self._wanted = False
                return False, msg
            self._ensure_keeper()
            self._pump_start()
            self._publisher_call("start")
            return True, "started"

    def stop(self) -> None:
        with self._mu:
            self._wanted = False
            proc = self._proc
            self._proc = None
        self._pump_stop()
        # Removing the lifeline makes the service exit by itself (it also
        # watches our pid); terminate only if it lingers.
        self._remove(self._jarvis_file)
        if proc is not None:
            try:
                deadline = self._clock() + STOP_GRACE_S
                while proc.poll() is None and self._clock() < deadline:
                    time.sleep(0.05)
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        # The colour publisher watched the same lifeline, so it is already on
        # its way out; this waits for it (terminate only if it lingers).
        self._publisher_call("stop")
        self._remove(self._alive_file)
        self._log("  [hand-track] stopped")

    def running(self) -> bool:
        with self._mu:
            p = self._proc
        try:
            return p is not None and p.poll() is None
        except Exception:
            return False

    def wanted(self) -> bool:
        return self._wanted

    def gave_up(self) -> bool:
        return self._gave_up

    def last_error(self) -> str:
        return self._last_error

    # ── internals ───────────────────────────────────────────────────────
    def _pump_start(self) -> None:
        if self._kinect_pump is not None:
            try:
                self._kinect_pump.start()
            except Exception:
                pass

    def _pump_stop(self) -> None:
        if self._kinect_pump is not None:
            try:
                self._kinect_pump.stop()
            except Exception:
                pass

    def _publisher_call(self, name: str) -> None:
        pub = self._kinect_publisher
        if pub is not None:
            try:
                getattr(pub, name)()
            except Exception:
                pass

    def publisher_status(self) -> Optional[dict]:
        """The colour publisher's status, or None when there is none."""
        pub = self._kinect_publisher
        try:
            return None if pub is None else pub.status()
        except Exception:
            return None

    def _touch_lifeline(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._jarvis_file) or ".", exist_ok=True)
            with open(self._jarvis_file, "w", encoding="utf-8") as f:
                f.write(str(int(time.time())))
        except OSError:
            pass

    @staticmethod
    def _remove(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    def _spawn(self) -> tuple:
        argv = build_argv(str(_cfg("HAND_TRACK_PYTHON", "")), SERVICE_SCRIPT,
                          str(_cfg("HAND_TRACK_MODEL", "")),
                          int(_cfg("HAND_TRACK_PORT", 8793)), self._pid,
                          self._alive_file, self._jarvis_file,
                          camera=camera_kind(),
                          det_conf=conf_value("HAND_TRACK_DET_CONF"),
                          presence_conf=conf_value("HAND_TRACK_PRESENCE_CONF"),
                          track_conf=conf_value("HAND_TRACK_TRACKING_CONF"),
                          stale_s=stale_value())
        self._argv = argv
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_ENV}
        kw = {"stdin": subprocess.DEVNULL, "stderr": subprocess.STDOUT,
              "close_fds": True, "env": env, "cwd": _ROOT}
        if os.name == "nt":
            # Hidden console (not DETACHED_PROCESS: that makes the child
            # allocate a VISIBLE one) - zero windows.
            kw["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                   | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        logf = None
        try:
            try:
                os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
                # v3.0.29: keep the previous run's log (every start used to
                # wipe it, so a crash's log was gone by the restart).
                try:
                    os.replace(self._log_path, self._log_path + ".prev")
                except OSError:
                    pass
                logf = open(self._log_path, "wb")
                kw["stdout"] = logf
            except OSError:
                kw["stdout"] = subprocess.DEVNULL
            self._relay_pos, self._relay_tail = 0, b""
            popen = self._popen or subprocess.Popen
            self._proc = popen(argv, **kw)
            self._started_at = self._clock()
            self._log("  [hand-track] tracker started (pid "
                      f"{getattr(self._proc, 'pid', '?')}); log: data/logs/hand_tracker.log")
            return True, "started"
        except Exception as e:
            self._proc = None
            self._last_error = f"{type(e).__name__}: {e}"
            self._log(f"  [hand-track] could not start the tracker: {self._last_error}")
            return False, f"it would not start ({type(e).__name__})"
        finally:
            if logf is not None:
                try:
                    logf.close()
                except Exception:
                    pass

    def _ensure_keeper(self) -> None:
        if not self._start_keeper:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._keep, name="hand-track-keeper",
                                        daemon=True)
        self._thread.start()

    def _keep(self) -> None:
        while not self._stop_evt.wait(KEEPER_PERIOD_S):
            if not self.tick():
                return

    def tick(self) -> bool:
        """One keeper pass. False once tracking is no longer wanted."""
        with self._mu:
            if not self._wanted:
                return False
            self._touch_lifeline()
            self._note_keeper_lateness()
            self._relay_tracker_log()
            self._publisher_call("tick")
            if self.running():
                return True
            if self._gave_up:
                return True
            now = self._clock()
            self._restarts = [t for t in self._restarts if now - t < RESTART_WINDOW_S]
            code = None
            try:
                code = self._proc.poll() if self._proc is not None else None
            except Exception:
                pass
            if len(self._restarts) >= MAX_RESTARTS:
                self._gave_up = True
                self._last_error = "the tracker kept stopping"
                self._log(f"  [hand-track] the tracker stopped {MAX_RESTARTS} times in "
                          f"{int(RESTART_WINDOW_S // 60)} min - giving up until "
                          "hand tracking is switched on again")
                # ...and the colour publisher with it (v3.0.29 review): it
                # watches the lifeline, which the keeper still touches, so it
                # held a Kinect colour runtime open for a tracker that was
                # gone. start() brings both back. No grace: the lifeline is
                # still fresh, so it would not leave by itself.
                pub = self._kinect_publisher
                if pub is not None:
                    try:
                        try:
                            pub.stop(grace_s=0.0)
                        except TypeError:       # a stop() without grace_s
                            pub.stop()
                    except Exception:
                        pass
                return True
            self._restarts.append(now)
            self._log(f"  [hand-track] the tracker exited (code {code}); restarting")
            self._spawn()
            return True

    def _note_keeper_lateness(self) -> None:
        """'[hand-track] keeper ran Ns late' when this pass came more than
        KEEPER_LATE_S after KEEPER_PERIOD_S: JARVIS itself stalled (the
        lifeline went untouched that long). Never raises."""
        try:
            now = self._clock()
            last, self._last_tick = self._last_tick, now
            if last is None:
                return
            late = (now - last) - KEEPER_PERIOD_S
            if late > KEEPER_LATE_S:
                self._log(f"  [hand-track] keeper ran {late:.0f}s late")
        except Exception:
            pass

    def _relay_tracker_log(self) -> None:
        """Copy the tracker log's new "stats" / "exiting:" lines into JARVIS's
        log (relay_line). Reads only what was added since the last pass, at
        most RELAY_READ_MAX bytes (a burst beyond that skips to the newest).
        Never raises."""
        try:
            try:
                size = os.path.getsize(self._log_path)
            except OSError:
                return
            if size < self._relay_pos:                 # a new (rotated) log
                self._relay_pos, self._relay_tail = 0, b""
            if size == self._relay_pos:
                return
            start = self._relay_pos
            if size - start > RELAY_READ_MAX:
                start, self._relay_tail = size - RELAY_READ_MAX, b""
            with open(self._log_path, "rb") as f:
                f.seek(start)
                chunk = f.read(size - start)
            self._relay_pos = start + len(chunk)
            data = self._relay_tail + chunk
            lines = data.split(b"\n")
            self._relay_tail = lines.pop()[-4096:]    # unfinished last line
            for raw in lines:
                out = relay_line(raw.decode("utf-8", "replace"))
                if out:
                    self._log(out)
        except Exception:
            pass

    # ── status ──────────────────────────────────────────────────────────
    def heartbeat(self) -> Optional[dict]:
        """The service's last status line (its heartbeat file) with ``age_s``,
        or None when it is not writing one."""
        age = _frames.file_age_s(self._alive_file)
        if age is None:
            return None
        try:
            with open(self._alive_file, "r", encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                d = {}
        except Exception:
            d = {}
        d["age_s"] = age
        return d


LAUNCHER = HandTrackerLauncher(kinect_pump=_DepthPumpHook(),
                               kinect_publisher=KinectPublisherProc())
