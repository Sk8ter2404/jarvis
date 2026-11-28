"""tools/kinect_color_publisher.py - the out-of-process Kinect colour publisher
(v3.0.29) and its launcher wiring in core/hand_tracker_launcher.py. FAKES ONLY:
a fake runtime API, a fake segment writer, a fake clock, a fake Popen. No
Kinect, no pykinect2, no camera, no subprocess, no real shared memory.

Covers: open -> publish only NEW colour frames (SOURCE_KINECT) -> heartbeat;
reopen when the stream goes quiet; a stopped Kinect service is never opened;
every way JARVIS can go away ends the loop with the runtime closed and the
heartbeat removed; the writer never unlinks the shared segment; the launcher
starts it only when HAND_TRACK_KINECT_PUBLISHER is on (default OFF) with the
Kinect selected, restarts it a bounded number of times and stops it with the
tracker.
"""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402
from core import hand_tracker_launcher as htl  # noqa: E402
from core import handtrack_frames as hf  # noqa: E402
from tools import kinect_color_publisher as kcp  # noqa: E402


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeRuntimeApi:
    def __init__(self):
        self.stopped = False
        self.opened = []
        self.closed = []
        self.fail_open = False
        self.attempts = 0
        self.clk = 1.0
        self.frame_obj = object()
        self.stats = 0

    def service_stopped(self):
        return self.stopped

    def open(self):
        self.attempts += 1
        if self.fail_open:
            raise OSError("no sensor")
        rt = types.SimpleNamespace(n=len(self.opened))
        self.opened.append(rt)
        return rt

    def clock(self, rt):
        return self.clk

    def frame(self, rt):
        return self.frame_obj

    def log_stats(self, rt):
        self.stats += 1

    def close(self, rt):
        self.closed.append(rt)


class FakeWriter:
    def __init__(self):
        self.published = []
        self.accept = True
        self.closed = 0

    def publish(self, frame, source=None):
        if not self.accept:
            return False
        self.published.append((frame, source))
        return True

    def status(self):
        return {"seq": len(self.published)}

    def close(self):
        self.closed += 1


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        self.hb = os.path.join(d, ".handtrack_kinect_pub")
        self.life = os.path.join(d, ".handtrack_jarvis_alive")
        self.ages = {self.life: 0.5}
        self.alive = {777: True}
        self.clock = Clock()
        self.api = FakeRuntimeApi()
        self.wr = FakeWriter()
        args = kcp.parse_args(["--heartbeat", self.hb, "--jarvis-pid", "777",
                               "--jarvis-alive", self.life])
        self.pub = kcp.Publisher(args, runtime=self.api, writer=self.wr,
                                 clock=self.clock, wall=lambda: 5000.0,
                                 pid_alive=lambda pid: self.alive.get(pid, False),
                                 file_age=lambda p: self.ages.get(p),
                                 sleep=lambda s: None)

    def heartbeat(self):
        with open(self.hb, encoding="utf-8") as f:
            return json.load(f)

    def test_opens_publishes_new_frames_only_and_beats(self):
        self.assertIsNone(self.pub.tick(self.clock()))
        self.assertEqual(len(self.api.opened), 1)
        self.assertEqual(self.wr.published, [])          # clock seeded at open: not new
        self.clock.t += 0.033
        self.api.clk = 2.0
        self.pub.tick(self.clock())
        self.assertEqual(self.wr.published, [(self.api.frame_obj, hf.SOURCE_KINECT)])
        self.clock.t += 0.004
        self.pub.tick(self.clock())                      # same clock: nothing
        self.assertEqual(len(self.wr.published), 1)
        self.clock.t += 1.0
        self.api.clk = 3.0
        self.pub.tick(self.clock())
        hb = self.heartbeat()
        self.assertTrue(hb["publishing"])
        self.assertTrue(hb["open"])
        self.assertEqual(hb["published"], 2)
        self.assertEqual((hb["width"], hb["height"]), (640, 360))
        self.assertGreater(self.api.stats, 0)            # the colour 30s line is driven

    def test_heartbeat_says_not_publishing_when_the_tracker_is_away(self):
        self.wr.accept = False
        self.pub.tick(self.clock())
        self.clock.t += 1.0
        self.api.clk = 2.0
        self.pub.tick(self.clock())
        self.assertFalse(self.heartbeat()["publishing"])

    def test_a_quiet_stream_is_closed_and_reopened(self):
        self.pub.tick(self.clock())
        self.clock.t += 0.03
        self.api.clk = 2.0
        self.pub.tick(self.clock())                      # one real frame
        self.clock.t += kcp.STREAM_LOST_S + 0.1
        self.pub.tick(self.clock())
        self.assertEqual(len(self.api.closed), 1)
        self.assertIsNone(self.pub.rt)
        self.clock.t += kcp.OPEN_RETRY_S
        self.pub.tick(self.clock())
        self.assertEqual(len(self.api.opened), 2)

    def test_a_runtime_that_never_streams_is_dropped_after_the_verify_window(self):
        self.pub.tick(self.clock())
        self.clock.t += kcp.OPEN_VERIFY_S + 0.1
        self.pub.tick(self.clock())
        self.assertEqual(len(self.api.closed), 1)

    def test_a_failed_open_is_retried_later_not_every_tick(self):
        self.api.fail_open = True
        self.pub.tick(self.clock())
        self.clock.t += 1.0
        self.pub.tick(self.clock())
        self.assertIsNone(self.pub.rt)
        self.api.fail_open = False
        self.clock.t += kcp.OPEN_RETRY_S
        self.pub.tick(self.clock())
        self.assertIsNotNone(self.pub.rt)

    def _opens_at(self, step=1.0, until=400.0):
        """Tick every ``step`` s for ``until`` s; the clock times of opens."""
        times = []
        t_end = self.clock.t + until
        while self.clock.t < t_end:
            n = self.api.attempts
            self.ages[self.life] = 0.5
            self.pub.tick(self.clock())
            if self.api.attempts > n:
                times.append(self.clock.t)
            self.clock.t += step
        return times

    def test_a_dead_sensor_is_reopened_with_a_growing_backoff(self):
        """Fixer (safety review): a runtime that never delivers used to be
        closed and reopened every ~8 s for as long as the tracker ran."""
        with mock.patch.object(kcp, "log"):
            times = self._opens_at()
        gaps = [round(b - a) for a, b in zip(times, times[1:])]
        # verify window (3 s) + 5, 10, 20, 40, then the 60 s cap.
        self.assertEqual(gaps[:5], [9, 14, 24, 44, 64], gaps)
        self.assertTrue(all(g <= kcp.OPEN_VERIFY_S + kcp.OPEN_RETRY_MAX_S + 1
                            for g in gaps), gaps)
        self.assertLessEqual(len(times), 10, "no ~8 s churn")

    def test_failed_opens_back_off_too(self):
        self.api.fail_open = True
        with mock.patch.object(kcp, "log"):
            times = self._opens_at(until=200.0)
        gaps = [round(b - a) for a, b in zip(times, times[1:])]
        self.assertEqual(gaps[:4], [5, 10, 20, 40], gaps)

    def test_the_first_frame_resets_the_backoff(self):
        with mock.patch.object(kcp, "log"):
            self._opens_at(until=60.0)          # a few dead opens
        self.assertGreaterEqual(self.pub.fail_streak, 2)
        while self.pub.rt is None:              # wait for the next open
            self.clock.t += 1.0
            self.pub.tick(self.clock())
        self.clock.t += 0.03
        self.api.clk = 99.0
        self.pub.tick(self.clock())             # a frame
        self.assertEqual(self.pub.fail_streak, 0)
        self.assertEqual(self.pub.retry_delay(), kcp.OPEN_RETRY_S)

    def test_a_stream_that_went_quiet_retries_at_the_base_delay(self):
        self.pub.tick(self.clock())
        self.clock.t += 0.03
        self.api.clk = 2.0
        self.pub.tick(self.clock())
        self.pub.fail_streak = 4                # stale streak from before
        self.clock.t += kcp.STREAM_LOST_S + 0.1
        self.pub.tick(self.clock())
        self.assertIsNone(self.pub.rt)
        self.assertEqual(self.pub.fail_streak, 1)
        self.assertEqual(self.pub.retry_delay(), kcp.OPEN_RETRY_S)

    def test_a_stopped_kinect_service_is_never_opened(self):
        self.api.stopped = True
        self.pub.tick(self.clock())
        self.clock.t += kcp.OPEN_RETRY_S
        self.pub.tick(self.clock())
        self.assertEqual(self.api.opened, [])

    def test_jarvis_going_away_ends_it(self):
        self.pub.tick(self.clock())                      # lifeline seen
        self.ages.pop(self.life)
        self.clock.t += 1.0
        self.assertIn("removed its lifeline", self.pub.tick(self.clock()))
        self.ages[self.life] = 99.0
        self.pub._last_exit_check = -1e9
        self.assertIn("stale", self.pub.tick(self.clock()))
        self.ages[self.life] = 0.1
        self.alive[777] = False
        self.pub._last_exit_check = -1e9
        self.assertIn("is gone", self.pub.tick(self.clock()))

    def test_a_lifeline_that_never_appears_ends_it_after_the_grace(self):
        self.ages.clear()
        self.assertIsNone(self.pub.tick(self.clock()))
        self.clock.t += kcp.DEFAULT_GRACE_S + 1
        self.assertIn("never appeared", self.pub.tick(self.clock()))

    def test_run_shuts_down_cleanly(self):
        self.pub.tick(self.clock())
        self.assertTrue(os.path.exists(self.hb))
        self.ages.pop(self.life)
        self.clock.t += 1.0
        with mock.patch("builtins.print") as pr:
            self.assertEqual(self.pub.run(), 0)
        self.assertEqual(len(self.api.closed), 1)        # runtime closed
        self.assertEqual(self.wr.closed, 1)
        self.assertFalse(os.path.exists(self.hb))        # heartbeat removed
        out = " ".join(str(c.args[0]) for c in pr.call_args_list if c.args)
        self.assertIn("exiting: JARVIS removed its lifeline", out)

    def test_the_segment_writer_never_unlinks(self):
        class Shm:
            def __init__(self, name, size):
                self.buf = memoryview(bytearray(size))
                self.closed = self.unlinked = False

            def close(self):
                self.closed = True

            def unlink(self):
                self.unlinked = True
        w = kcp.SegmentWriter(shm_factory=Shm, shm_name="jv_pub_test",
                              alive_file=os.path.join(self.dir.name, "nope"))
        w._open()
        shm = w._shm
        w.close()
        self.assertTrue(shm.closed)
        self.assertFalse(shm.unlinked)
        self.assertIsNone(w._shm)

    def test_the_tool_only_imports_stdlib_and_core_at_load(self):
        with open(kcp.__file__, encoding="utf-8") as f:
            src = f.read()
        head = src.split("\nclass ", 1)[0]
        for line in head.splitlines():
            if line.startswith(("import ", "from ")):
                mod = line.split()[1]
                self.assertTrue(mod in ("__future__", "argparse", "json", "os", "sys",
                                        "threading", "time", "typing", "core"), line)


class FakeProc:
    def __init__(self, argv, **kw):
        self.argv, self.kw = argv, kw
        self.pid = 5151
        self.code = None
        self.terminated = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated = True
        self.code = 1


class PublisherProcTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        self.hb = os.path.join(d, ".handtrack_kinect_pub")
        self.procs = []
        self.logs = []
        self.want = [True]
        self.clock = Clock()
        self.exist = {"jpy", htl.PUBLISHER_SCRIPT}

        def popen(argv, **kw):
            p = FakeProc(argv, **kw)
            self.procs.append(p)
            return p
        self.pp = htl.KinectPublisherProc(
            popen=popen, clock=self.clock, pid=777, log=self.logs.append,
            exists=lambda p: p in self.exist,
            alive_file=os.path.join(d, ".handtrack_alive"),
            jarvis_file=os.path.join(d, ".handtrack_jarvis_alive"),
            heartbeat_file=self.hb, log_path=os.path.join(d, "pub.log"),
            wanted=lambda: self.want[0], python=lambda: "jpy",
            sleep=lambda s: setattr(self.clock, "t", self.clock.t + s))

    def test_not_wanted_starts_nothing(self):
        self.want[0] = False
        self.assertFalse(self.pp.start())
        self.pp.tick()
        self.assertEqual(self.procs, [])

    def test_command_line_and_hidden_window(self):
        self.assertTrue(self.pp.start())
        argv = self.procs[0].argv
        self.assertEqual(argv[:3], ["jpy", "-u", htl.PUBLISHER_SCRIPT])
        self.assertEqual(argv[argv.index("--jarvis-pid") + 1], "777")
        self.assertEqual(argv[argv.index("--heartbeat") + 1], self.hb)
        self.assertTrue(argv[argv.index("--jarvis-alive") + 1].endswith(".handtrack_jarvis_alive"))
        self.assertTrue(argv[argv.index("--tracker-alive") + 1].endswith(".handtrack_alive"))
        kw = self.procs[0].kw
        self.assertNotIn("shell", kw)
        # The CI simulation keeps os.name 'nt' but removes the flag (the
        # launcher then passes 0), the same guard test_hand_tracker_launcher
        # uses.
        import subprocess
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            self.assertTrue(kw["creationflags"] & subprocess.CREATE_NO_WINDOW)
        self.assertTrue(self.pp.start())                         # idempotent
        self.assertEqual(len(self.procs), 1)

    def test_missing_python_or_script_is_said_not_raised(self):
        self.exist.discard("jpy")
        self.assertFalse(self.pp.start())
        self.assertIn("no Python", self.pp.status()["last_error"])
        self.exist.add("jpy")
        self.exist.discard(htl.PUBLISHER_SCRIPT)
        self.assertFalse(self.pp.start())
        self.assertEqual(self.procs, [])

    def test_restarts_are_bounded(self):
        self.pp.start()
        for _ in range(htl.PUBLISHER_MAX_RESTARTS):
            self.procs[-1].code = 1
            self.pp.tick()
        self.assertEqual(len(self.procs), 1 + htl.PUBLISHER_MAX_RESTARTS)
        self.procs[-1].code = 1
        self.pp.tick()
        self.assertEqual(len(self.procs), 1 + htl.PUBLISHER_MAX_RESTARTS)
        self.assertTrue(self.pp.status()["gave_up"])
        self.pp.start()                                          # switched on again
        self.assertEqual(len(self.procs), 2 + htl.PUBLISHER_MAX_RESTARTS)

    def test_stop_terminates_only_a_lingerer_and_removes_the_heartbeat(self):
        self.pp.start()
        with open(self.hb, "w") as f:
            f.write("{}")
        self.pp.stop(grace_s=0.2)
        self.assertTrue(self.procs[0].terminated)
        self.assertFalse(os.path.exists(self.hb))
        self.assertFalse(self.pp.running())
        self.pp.start()
        self.procs[1].code = 0                                   # left by itself
        self.pp.stop(grace_s=0.2)
        self.assertFalse(self.procs[1].terminated)

    def test_a_child_no_longer_wanted_is_stopped_by_the_keeper(self):
        """v3.0.29 review: the child reads no settings and exits only with
        JARVIS's lifeline, so the keeper stops it when the setting goes off,
        the Kinect is disabled or the tracker's camera stops being the Kinect
        (otherwise two colour writers, one of them unlocked)."""
        self.assertTrue(self.pp.start())
        with open(self.hb, "w") as f:
            f.write("{}")
        self.want[0] = False
        t0 = self.clock.t
        self.pp.tick()
        self.assertTrue(self.procs[0].terminated)
        self.assertFalse(self.pp.running())
        self.assertFalse(os.path.exists(self.hb))
        self.assertEqual(self.clock.t, t0, "the keeper waited out a grace")
        self.pp.tick()                                           # stays stopped
        self.assertEqual(len(self.procs), 1)
        self.want[0] = True
        self.assertTrue(self.pp.start())                         # back with tracking
        self.assertEqual(len(self.procs), 2)

    def test_start_when_no_longer_wanted_stops_the_child(self):
        self.assertTrue(self.pp.start())
        self.want[0] = False
        self.assertFalse(self.pp.start())
        self.assertTrue(self.procs[0].terminated)
        self.assertFalse(self.pp.running())

    def test_the_previous_log_is_kept(self):
        log = os.path.join(self.dir.name, "pub.log")
        with open(log, "w") as f:
            f.write("old run")
        self.pp.start()
        with open(log + ".prev") as f:
            self.assertEqual(f.read(), "old run")


class PublisherWantedTests(unittest.TestCase):
    def test_default_off(self):
        self.assertIs(config.HAND_TRACK_KINECT_PUBLISHER, False)
        self.assertEqual(config.HAND_TRACK_KINECT_PUBLISHER_PYTHON, "")

    def test_needs_the_setting_the_kinect_and_the_kinect_camera(self):
        cases = [((True, True, "kinect"), True), ((False, True, "kinect"), False),
                 ((True, False, "kinect"), False), ((True, True, "primary"), False)]
        for (on, kin, cam), want in cases:
            with mock.patch.multiple(config, HAND_TRACK_KINECT_PUBLISHER=on,
                                     KINECT_ENABLED=kin, HAND_TRACK_CAMERA=cam), \
                 mock.patch("core.handtrack_depth.holo_session", return_value=False):
                self.assertEqual(htl.publisher_wanted(), want, (on, kin, cam))

    def test_python_defaults_to_jarvis_own(self):
        with mock.patch.object(config, "HAND_TRACK_KINECT_PUBLISHER_PYTHON", ""):
            self.assertEqual(htl.publisher_python(), sys.executable)
        with mock.patch.object(config, "HAND_TRACK_KINECT_PUBLISHER_PYTHON", " x.exe "):
            self.assertEqual(htl.publisher_python(), "x.exe")


class FakePublisherHook:
    def __init__(self):
        self.calls = []

    def start(self):
        self.calls.append("start")

    def tick(self):
        self.calls.append("tick")

    def stop(self):
        self.calls.append("stop")

    def status(self):
        return {"running": True}


class LauncherWiringTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        p = mock.patch.multiple(config, HAND_TRACK_PYTHON="py",
                                HAND_TRACK_MODEL="model", HAND_TRACK_PORT=8793)
        p.start()
        self.addCleanup(p.stop)
        self.procs = []

        def popen(argv, **kw):
            pr = FakeProc(argv, **kw)
            self.procs.append(pr)
            return pr
        self.hook = FakePublisherHook()
        self.la = htl.HandTrackerLauncher(
            popen=popen, clock=lambda: 0.0, pid=777, log=lambda s: None,
            exists=lambda p: p in {"py", "model", htl.SERVICE_SCRIPT},
            alive_file=os.path.join(d, ".a"), jarvis_file=os.path.join(d, ".j"),
            log_path=os.path.join(d, "ht.log"), start_keeper=False,
            kinect_publisher=self.hook)

    def test_the_publisher_lives_and_dies_with_the_tracker(self):
        self.assertEqual(self.la.start(), (True, "started"))
        self.assertEqual(self.hook.calls, ["start"])
        self.la.tick()
        self.assertEqual(self.hook.calls, ["start", "tick"])
        self.procs[0].code = 0
        self.la.stop()
        self.assertEqual(self.hook.calls[-1], "stop")
        self.assertEqual(self.la.publisher_status(), {"running": True})

    def test_no_publisher_when_the_tracker_cannot_start(self):
        with mock.patch.object(config, "HAND_TRACK_PYTHON", "missing"):
            self.assertFalse(self.la.start()[0])
        self.assertEqual(self.hook.calls, [])

    def test_a_broken_publisher_never_breaks_the_launcher(self):
        class Boom:
            def __getattr__(self, name):
                def f():
                    raise RuntimeError(name)
                return f
        self.la._kinect_publisher = Boom()
        self.assertTrue(self.la.start()[0])
        self.assertTrue(self.la.tick())
        self.procs[0].code = 0
        self.la.stop()
        self.assertIsNone(self.la.publisher_status())

    def test_giving_up_on_the_tracker_stops_the_publisher(self):
        """v3.0.29 review: after MAX_RESTARTS the keeper still touches the
        lifeline, so the publisher would hold a Kinect colour runtime open
        for a tracker that is gone. Giving up stops it; start() restarts it."""
        self.assertEqual(self.la.start(), (True, "started"))
        n = 0
        while not self.la.gave_up() and n < 20:
            self.procs[-1].code = 1
            self.la.tick()
            n += 1
        self.assertTrue(self.la.gave_up())
        self.assertEqual(self.hook.calls[-1], "stop")
        self.assertEqual(self.hook.calls.count("stop"), 1)
        self.la.tick()                                           # gave up: no new stop
        self.assertEqual(self.hook.calls.count("stop"), 1)
        self.la.start()
        self.assertEqual(self.hook.calls[-1], "start")

    def test_giving_up_stops_the_real_publisher_child_at_once(self):
        d = self.dir.name
        kids, clock = [], Clock()

        def popen(argv, **kw):
            p = FakeProc(argv, **kw)
            kids.append(p)
            return p
        pub = htl.KinectPublisherProc(
            popen=popen, clock=clock, pid=777, log=lambda s: None,
            exists=lambda p: True, alive_file=os.path.join(d, ".a2"),
            jarvis_file=os.path.join(d, ".j2"),
            heartbeat_file=os.path.join(d, ".hb2"),
            log_path=os.path.join(d, "pub2.log"), wanted=lambda: True,
            python=lambda: "jpy",
            sleep=lambda s: setattr(clock, "t", clock.t + s))
        self.la._kinect_publisher = pub
        self.assertTrue(self.la.start()[0])
        self.assertTrue(pub.running())
        t0 = clock.t
        n = 0
        while not self.la.gave_up() and n < 20:
            self.procs[-1].code = 1
            self.la.tick()
            n += 1
        self.assertTrue(self.la.gave_up())
        self.assertFalse(pub.running())
        self.assertTrue(kids[0].terminated)
        self.assertEqual(clock.t, t0, "the keeper waited out a grace")

    def test_the_module_launcher_has_the_real_publisher(self):
        self.assertIsInstance(htl.LAUNCHER._kinect_publisher, htl.KinectPublisherProc)


if __name__ == "__main__":
    unittest.main()
