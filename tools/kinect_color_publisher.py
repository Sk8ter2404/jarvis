"""Out-of-process Kinect colour publisher for the hand tracker (v3.0.29).

WHY
---
With HAND_TRACK_CAMERA = "kinect" the tracker's frames come from JARVIS's own
Kinect runtime: pykinect2 has ONE frame thread, and inside the monolith (500+
threads, one GIL) it is starved. 11-17 the tracker measured ~12 fps with
270-416 ms gaps against a 30 fps sensor. This child process has nothing else
to do: it opens a COLOUR-ONLY runtime of its own (the Kinect service serves
several clients) and writes every frame, 640x360 BGR in the sensor's true
orientation, straight into the tracker's existing frame segment
(core/handtrack_frames.py, ``jarvis_handtrack_frame``, SOURCE_KINECT).

ONE WRITER
----------
It writes a heartbeat file (data/.handtrack_kinect_pub, JSON, once a second)
saying whether it published a frame in the last second. JARVIS's Kinect feed
(core/handtrack_depth.KinectFeed) skips its own colour publish while that is
true and keeps publishing the depth plane, so the segment has one writer at a
time. If the child stops publishing (sensor gone, child dead), the heartbeat
says so or goes stale within ~2 s and JARVIS's own feed takes over again.
Around such a handover both may publish for a second or two; the seqlock alone
does not cover two writers, so each colour copy (the child's and, while the
setting is on, JARVIS's) is taken under a cross-process file lock
(core/handtrack_frames.CrossProcessWriterLock) and continues the segment's
own seq: a frame is skipped, never torn, and seq never repeats.

LIFECYCLE
---------
Started and stopped by core/hand_tracker_launcher.py next to the tracker, and
only when HAND_TRACK_KINECT_PUBLISHER is on (default OFF) and the Kinect is the
tracker's camera. It exits by itself, closing its runtime and removing its
heartbeat, when JARVIS goes away: the --jarvis-pid process is gone, or the
--jarvis-alive lifeline (the launcher touches it every second, and removes it
when hand tracking stops) is removed or stops being touched for --stale-s.
It never starts the Kinect service, never opens a window, never touches a
webcam and never writes the depth segment.

Runs on JARVIS's own Python (pykinect2, numpy, cv2). Logs to stdout (the
launcher points it at data/logs/kinect_color_publisher.log), including the
bridge's '[kinect] colour 30s: ...' delivery line for this runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from typing import Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import handtrack_depth as _depth    # noqa: E402  (stdlib-only at load)
from core import handtrack_frames as _frames  # noqa: E402  (stdlib-only at load)

OUT_W, OUT_H = _depth.PUB_W, _depth.PUB_H
POLL_S = 0.004                 # colour clock poll (sensor: 33.3 ms per frame)
HEARTBEAT_S = 1.0
OPEN_VERIFY_S = 3.0            # a fresh runtime must deliver a frame this fast
OPEN_RETRY_S = 5.0             # wait this long before reopening...
# ...doubling for every open in a row that brought no frame (an open that
# raised, or a runtime that never delivered), up to this cap (fixer, v3.0.29
# review). A sensor off the USB bus with its service still running used to be
# reopened every ~8 s for as long as the tracker ran, beside JARVIS's own
# bridge reopening it: a second client churning the device through exactly
# the outages the USB-storm breaker exists for. Reset by the first frame.
OPEN_RETRY_MAX_S = 60.0
STREAM_LOST_S = 4.0            # no new colour frame this long: close + reopen
DEFAULT_STALE_S = 15.0
DEFAULT_GRACE_S = 30.0


def log(msg: str) -> None:
    print(f"[kinect-pub] {msg}", flush=True)


class SegmentWriter(_frames.HandTrackFrames):
    """The segment writer, minus the unlink on close: JARVIS's own writer and
    the tracker share this segment, and the child leaving must not remove its
    name (on Windows unlink is a no-op anyway; elsewhere it would orphan
    them). Every copy is taken under the cross-process writer lock (JARVIS's
    feed takes it too while HAND_TRACK_KINECT_PUBLISHER is on), so a handover
    can never interleave two writers inside the seqlock."""

    def __init__(self, *a, writer_lock=None, **kw):
        super().__init__(*a, **kw)
        self.writer_lock = (writer_lock if writer_lock is not None
                            else _frames.CrossProcessWriterLock())

    def close(self) -> None:
        view, shm = self._view, self._shm
        self._view = None
        self._view_wh = (0, 0)
        self._shm = None
        del view
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


def _pid_alive(pid: int) -> bool:
    try:
        from core import parent_watch
        return bool(parent_watch.parent_is_alive(pid))
    except Exception:
        return True


def _file_age(path: str) -> Optional[float]:
    return _frames.file_age_s(path) if path else None


class _BridgeRuntime:
    """Opens / reads / closes a colour-only runtime through the bridge's
    patch loader (audio/kinect_bridge.import_pykinect2: the Python 3.14
    patches, the frame-thread guard and the colour delivery counters)."""

    def __init__(self):
        from audio import kinect_bridge
        self.kb = kinect_bridge

    def service_stopped(self) -> bool:
        try:
            return self.kb._query_kinect_service_state() in ("stopped", "missing")
        except Exception:
            return False

    def open(self):
        pk2, rt_mod = self.kb.import_pykinect2()
        return rt_mod.PyKinectRuntime(pk2.FrameSourceTypes_Color)

    def clock(self, rt) -> Optional[float]:
        try:
            v = getattr(rt, "_last_color_frame_time", None)
            return None if v is None else float(v)
        except Exception:
            return None

    def frame(self, rt):
        return self.kb.color_small_from_runtime(rt, OUT_W, OUT_H, mirror=True)

    def log_stats(self, rt) -> None:
        self.kb.log_colour_stats_if_due(rt=rt)

    def close(self, rt) -> None:
        try:
            rt.close()
        except Exception:
            pass


class Publisher:
    """The loop. Collaborators are injectable so tests never touch a Kinect:
      runtime   object with service_stopped / open / clock / frame /
                log_stats / close (default _BridgeRuntime)
      writer    HandTrackFrames-like publish(frame, source) / status() / close()
    """

    def __init__(self, args, runtime=None, writer=None,
                 clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time,
                 pid_alive: Callable[[int], bool] = _pid_alive,
                 file_age: Callable[[str], Optional[float]] = _file_age,
                 sleep: Optional[Callable[[float], None]] = None):
        self.args = args
        self._runtime = runtime
        self.writer = writer if writer is not None else SegmentWriter(
            alive_file=args.tracker_alive or None, shm_name=args.shm_name)
        self._clock = clock
        self._wall = wall
        self._pid_alive = pid_alive
        self._file_age = file_age
        self.stop = threading.Event()
        self._sleep = sleep or self.stop.wait
        self.rt = None
        self._next_open = 0.0
        self._last_clk: Optional[float] = None
        self._opened_at = 0.0
        self._last_frame_at = 0.0
        self._last_pub_at = 0.0
        self._next_beat = 0.0
        self._started = clock()
        self._started_wall = wall()
        self._jarvis_seen = False
        self._last_exit_check = -1e9
        self._service_said = False
        self.frames = 0
        self.published = 0
        self.opens = 0
        self.fail_streak = 0           # opens in a row that brought no frame
        self._win_start = self._started
        self._win_pub = 0
        self._fps = 0.0

    # -- the runtime ---------------------------------------------------
    def _rt_api(self):
        if self._runtime is None:
            self._runtime = _BridgeRuntime()
        return self._runtime

    def retry_delay(self) -> float:
        """The wait before the next open: OPEN_RETRY_S, doubled per open in a
        row that brought no frame, capped at OPEN_RETRY_MAX_S."""
        n = max(0, self.fail_streak - 1)
        return min(OPEN_RETRY_MAX_S, OPEN_RETRY_S * (2 ** min(n, 16)))

    def _failed_open(self, now: float) -> None:
        self.fail_streak += 1
        self._next_open = now + self.retry_delay()
        if self.fail_streak >= 2:
            log(f"no colour from the sensor on {self.fail_streak} opens in a "
                f"row - next try in {self.retry_delay():.0f}s")

    def _open(self, now: float) -> None:
        api = self._rt_api()
        self._next_open = now + self.retry_delay()
        if api.service_stopped():
            if not self._service_said:
                self._service_said = True
                log("the Kinect runtime service is not running - not opening "
                    "the sensor (it is never started from here)")
            return
        self._service_said = False
        try:
            rt = api.open()
        except Exception as e:
            log(f"could not open the Kinect: {type(e).__name__}: {e}")
            self._failed_open(now)
            return
        self.rt = rt
        self.opens += 1
        self._opened_at = now
        self._last_clk = api.clock(rt)
        self._last_frame_at = 0.0
        log(f"colour-only runtime open (open #{self.opens})")

    def _close(self, why: str = "") -> None:
        rt, self.rt = self.rt, None
        if rt is not None:
            self._rt_api().close(rt)
            log("runtime closed" + (f" ({why})" if why else ""))

    def _step_frame(self, now: float) -> bool:
        """Publish the runtime's newest colour frame if it is new. True when a
        frame was written."""
        api = self._rt_api()
        rt = self.rt
        clk = api.clock(rt)
        if clk is None or clk == self._last_clk:
            last = self._last_frame_at or self._opened_at
            limit = STREAM_LOST_S if self._last_frame_at else OPEN_VERIFY_S
            if now - last > limit:
                delivered = bool(self._last_frame_at)
                self._close(f"no colour frame for {now - last:.1f}s")
                if delivered:
                    # It streamed, then went quiet: one plain retry first.
                    self.fail_streak = 0
                self._failed_open(now)
            return False
        self._last_clk = clk
        self._last_frame_at = now
        self.fail_streak = 0
        self.frames += 1
        frame = api.frame(rt)
        if frame is None:
            return False
        if not self.writer.publish(frame, source=_frames.SOURCE_KINECT):
            return False
        self.published += 1
        self._win_pub += 1
        self._last_pub_at = now
        return True

    # -- JARVIS ---------------------------------------------------------
    def jarvis_gone(self, now: float) -> Optional[str]:
        if now - self._last_exit_check < 0.5:
            return None
        self._last_exit_check = now
        a = self.args
        if a.jarvis_pid and not self._pid_alive(a.jarvis_pid):
            return f"JARVIS (pid {a.jarvis_pid}) is gone"
        if a.jarvis_alive:
            age = self._file_age(a.jarvis_alive)
            if age is None:
                if self._jarvis_seen:
                    return "JARVIS removed its lifeline (hand tracking off)"
                if now - self._started > a.grace_s:
                    return "JARVIS lifeline never appeared"
            elif age > a.stale_s:
                return f"JARVIS lifeline stale ({age:.0f} s)"
            else:
                self._jarvis_seen = True
        return None

    # -- the heartbeat ----------------------------------------------------
    def status(self, now: float) -> dict:
        span = now - self._win_start
        if span >= 5.0:
            self._fps = self._win_pub / span
            self._win_start, self._win_pub = now, 0
        publishing = (self._last_pub_at > 0
                      and now - self._last_pub_at <= _depth.PUBLISHER_PUB_FRESH_S)
        try:
            seq = int(self.writer.status().get("seq", 0))
        except Exception:
            seq = 0
        return {"pid": os.getpid(), "t": round(self._wall(), 3),
                "publishing": bool(publishing), "open": self.rt is not None,
                "frames": self.frames, "published": self.published,
                "fps": round(self._fps, 1), "seq": seq, "opens": self.opens,
                "width": OUT_W, "height": OUT_H,
                "up_s": round(self._wall() - self._started_wall, 1)}

    def beat(self, now: float) -> None:
        path = self.args.heartbeat
        if not path:
            return
        tmp = path + ".tmp"
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.status(now), f)
            os.replace(tmp, path)
        except OSError:
            pass                          # a reader had it open: next second

    def remove_heartbeat(self) -> None:
        for p in (self.args.heartbeat, (self.args.heartbeat or "") + ".tmp"):
            if p:
                try:
                    os.remove(p)
                except OSError:
                    pass

    # -- the loop -------------------------------------------------------
    def tick(self, now: float) -> Optional[str]:
        """One pass. Returns why to exit, else None."""
        why = self.jarvis_gone(now)
        if why:
            return why
        if self.rt is None and now >= self._next_open:
            self._open(now)
        if self.rt is not None:
            self._step_frame(now)
            try:
                self._rt_api().log_stats(self.rt)
            except Exception:
                pass
        if now >= self._next_beat:
            self._next_beat = now + HEARTBEAT_S
            self.beat(now)
        return None

    def run(self) -> int:
        log(f"started (pid {os.getpid()}); {OUT_W}x{OUT_H} into "
            f"{self.args.shm_name}")
        why = "stopped"
        try:
            while not self.stop.is_set():
                got = self.tick(self._clock())
                if got:
                    why = got
                    break
                self._sleep(POLL_S)
        except KeyboardInterrupt:
            why = "interrupted"
        except Exception as e:
            why = f"crashed: {type(e).__name__}: {e}"
        finally:
            self._close()
            try:
                self.writer.close()
            except Exception:
                pass
            self.remove_heartbeat()
            log(f"exiting: {why}")
        return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="JARVIS Kinect colour publisher")
    p.add_argument("--shm-name", default=_frames.SHM_NAME)
    p.add_argument("--heartbeat", default=_depth.publisher_heartbeat_path())
    p.add_argument("--tracker-alive", default="",
                   help="the tracker's heartbeat file (default: data/.handtrack_alive)")
    p.add_argument("--jarvis-pid", type=int, default=0)
    p.add_argument("--jarvis-alive", default="")
    p.add_argument("--stale-s", type=float, default=DEFAULT_STALE_S)
    p.add_argument("--grace-s", type=float, default=DEFAULT_GRACE_S)
    return p.parse_args(argv)


def main(argv=None) -> int:
    pub = Publisher(parse_args(argv))
    try:
        import signal

        def _on_signal(*_a):
            pub.stop.set()
        for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _on_signal)
                except (OSError, ValueError):
                    pass
    except Exception:
        pass
    return pub.run()


if __name__ == "__main__":
    sys.exit(main())
