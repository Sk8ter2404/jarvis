"""v3.0.29: keep the hand tracker alive through stalls and keep its stats
(core/hand_tracker_launcher.py, tools/hand_tracker_service.py).

  * HAND_TRACK_STALE_S (120) is passed as --stale-s to the tracker and to the
    Kinect colour publisher; the service's own default is 120 too (was 15, so
    any 15 s JARVIS stall ended the tracker).
  * every tracker start keeps the previous log as hand_tracker.log.prev.
  * the keeper copies the tracker's "stats" / "exiting:" lines into JARVIS's
    log, each once, and says "[hand-track] keeper ran Ns late" past 5 s.

FAKE Popen and a fake clock: no subprocess, no camera, no Kinect.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402
from core import hand_tracker_launcher as htl  # noqa: E402
from tools import hand_tracker_service as svc  # noqa: E402
from tests.test_hand_tracker_launcher import FakeProc  # noqa: E402

STATS = ("[hand-tracker] stats 30s: input 18.4 fps (552 frames, max gap 140 ms), "
         "hands in 62%, mean luma 111 (low-light boost 0%), camera kinect")


class _Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        self.log_path = os.path.join(d, "hand_tracker.log")
        self.procs, self.logs = [], []
        self.clock = [1000.0]
        p = mock.patch.multiple(config, HAND_TRACK_PYTHON="py", HAND_TRACK_MODEL="model",
                                HAND_TRACK_PORT=8793, HAND_TRACK_STALE_S=120.0)
        p.start()
        self.addCleanup(p.stop)

        def popen(argv, **kw):
            pr = FakeProc(argv, **kw)
            self.procs.append(pr)
            return pr

        self.la = htl.HandTrackerLauncher(
            popen=popen, clock=lambda: self.clock[0], pid=777,
            log=self.logs.append, exists=lambda p: p in {"py", "model", htl.SERVICE_SCRIPT},
            alive_file=os.path.join(d, ".handtrack_alive"),
            jarvis_file=os.path.join(d, ".handtrack_jarvis_alive"),
            log_path=self.log_path, start_keeper=False)

    def write(self, text, mode="ab"):
        with open(self.log_path, mode) as f:
            f.write(text.encode("utf-8"))

    def tick(self, dt=1.0):
        self.clock[0] += dt
        return self.la.tick()

    def relayed(self):
        return [m for m in self.logs if m.startswith("  [hand-track] tracker: ")]


# ── --stale-s ─────────────────────────────────────────────────────────────
class StaleTests(_Base):
    def test_default_is_120(self):
        with open(os.path.join(_ROOT, "core", "config.py"), encoding="utf-8") as f:
            self.assertRegex(f.read(), r"(?m)^HAND_TRACK_STALE_S = 120\.0\s*$")
        self.assertEqual(htl.STALE_DEFAULT_S, 120.0)

    def test_stale_value_clamps_and_falls_back(self):
        for v, want in ((120.0, 120.0), (30, 30.0), (1, 5.0), (1e9, 3600.0),
                        ("abc", 120.0), (float("nan"), 120.0), (None, 120.0)):
            with mock.patch.object(config, "HAND_TRACK_STALE_S", v):
                self.assertEqual(htl.stale_value(), want, v)

    def test_the_tracker_gets_it(self):
        self.assertTrue(self.la.start()[0])
        argv = self.procs[0].argv
        self.assertEqual(argv[argv.index("--stale-s") + 1], "120")
        with mock.patch.object(config, "HAND_TRACK_STALE_S", 45.5):
            self.procs[0].code = 1
            self.tick()
        argv = self.procs[1].argv
        self.assertEqual(argv[argv.index("--stale-s") + 1], "45.5")

    def test_build_argv_leaves_it_out_when_not_given(self):
        argv = htl.build_argv("py", "s", "m", 1, 2, "a", "j")
        self.assertNotIn("--stale-s", argv)
        argv = htl.build_argv("py", "s", "m", 1, 2, "a", "j", stale_s=120.0)
        self.assertEqual(argv[-2:], ["--stale-s", "120"])

    def test_the_service_parses_it_and_defaults_to_120(self):
        self.assertEqual(svc.parse_args([]).stale_s, 120.0)
        self.assertEqual(svc.parse_args(["--stale-s", "45"]).stale_s, 45.0)

    def test_the_colour_publisher_gets_it_too(self):
        d = self.dir.name
        procs = []
        pp = htl.KinectPublisherProc(
            popen=lambda argv, **kw: procs.append(FakeProc(argv, **kw)) or procs[-1],
            clock=lambda: self.clock[0], pid=777, log=lambda s: None,
            exists=lambda p: p in {"jpy", htl.PUBLISHER_SCRIPT},
            alive_file=os.path.join(d, ".handtrack_alive"),
            jarvis_file=os.path.join(d, ".handtrack_jarvis_alive"),
            heartbeat_file=os.path.join(d, ".handtrack_kinect_pub"),
            log_path=os.path.join(d, "pub.log"),
            wanted=lambda: True, python=lambda: "jpy", sleep=lambda s: None)
        self.assertTrue(pp.start())
        argv = procs[0].argv
        self.assertEqual(argv[argv.index("--stale-s") + 1], "120")
        self.assertNotIn("--stale-s", htl.build_publisher_argv("p", "s", 1, "j", "h", "t"))


# ── the log kept as .prev ─────────────────────────────────────────────────
class LogRotationTests(_Base):
    def test_previous_run_is_kept(self):
        self.write("run zero\n", "wb")
        self.la.start()
        with open(self.log_path + ".prev", "rb") as f:
            self.assertEqual(f.read(), b"run zero\n")
        with open(self.log_path, "rb") as f:
            self.assertEqual(f.read(), b"")                  # a fresh log
        self.write("run one: crashed\n")
        self.procs[0].code = 1
        self.tick()                                          # the keeper restarts it
        self.assertEqual(len(self.procs), 2)
        with open(self.log_path + ".prev", "rb") as f:
            self.assertEqual(f.read(), b"run one: crashed\n")

    def test_no_previous_log_is_fine(self):
        self.assertTrue(self.la.start()[0])
        self.assertFalse(os.path.exists(self.log_path + ".prev"))
        self.assertTrue(os.path.exists(self.log_path))


# ── stats relay ───────────────────────────────────────────────────────────
class RelayTests(_Base):
    def test_relay_line(self):
        self.assertEqual(htl.relay_line(STATS + "\r\n"),
                         "  [hand-track] tracker: " + STATS[len("[hand-tracker] "):])
        self.assertTrue(htl.relay_line("[hand-tracker] exiting: JARVIS heartbeat "
                                       "stale (16 s)").endswith("stale (16 s)"))
        for junk in ("[hand-tracker] gesture pinch_hold Right [0.5, 0.4]",
                     "[hand-tracker] camera now kinect: trigger limits ...",
                     "stats 30s: no prefix", "Traceback (most recent call last):", "", None):
            self.assertEqual(htl.relay_line(junk), "", junk)

    def test_stats_and_exit_lines_reach_the_session_log_once(self):
        self.la.start()
        self.write("[hand-tracker] listening on ws://127.0.0.1:8793\n"
                   + STATS + "\n[hand-tracker] gesture pinch_hold Right [0.5, 0.4]\n")
        self.tick()
        self.assertEqual(len(self.relayed()), 1)
        self.assertIn("input 18.4 fps", self.relayed()[0])
        self.tick()
        self.assertEqual(len(self.relayed()), 1)             # never twice
        self.write("[hand-tracker] exiting: JARVIS heartbeat stale (130 s)\n")
        self.tick()
        self.assertIn("exiting: JARVIS heartbeat stale", self.relayed()[-1])

    def test_a_half_written_line_waits_for_its_end(self):
        self.la.start()
        self.write(STATS[:40])
        self.tick()
        self.assertEqual(self.relayed(), [])
        self.write(STATS[40:] + "\n")
        self.tick()
        self.assertEqual(len(self.relayed()), 1)
        self.assertIn("camera kinect", self.relayed()[0])

    def test_a_restart_reads_the_new_log_from_the_top(self):
        self.la.start()
        self.write("x" * 500 + "\n" + STATS + "\n")
        self.tick()
        self.procs[0].code = 1
        self.tick()                                          # restart: rotated
        self.write(STATS.replace("18.4", "29.9") + "\n")
        self.tick()
        self.assertEqual(len(self.relayed()), 2)
        self.assertIn("29.9 fps", self.relayed()[-1])

    def test_a_burst_reads_only_the_newest_part(self):
        self.la.start()
        self.write((STATS + "\n") * 2000)                    # ~330 KB at once
        self.tick()
        n = len(self.relayed())
        self.assertGreater(n, 0)
        self.assertLessEqual(n, htl.RELAY_READ_MAX // len(STATS) + 1)

    def test_no_log_file_never_raises(self):
        self.la.start()
        os.remove(self.log_path)
        self.assertTrue(self.tick())
        self.assertEqual(self.relayed(), [])


# ── keeper ran late ───────────────────────────────────────────────────────
class KeeperLateTests(_Base):
    def late(self):
        return [m for m in self.logs if "keeper ran" in m]

    def test_on_time_passes_say_nothing(self):
        self.la.start()
        for _ in range(5):
            self.tick(1.0)
        self.tick(1.0 + htl.KEEPER_LATE_S)                   # exactly at the limit
        self.assertEqual(self.late(), [])

    def test_a_late_pass_is_logged(self):
        self.la.start()
        self.tick(1.0)
        self.tick(9.0)
        self.assertEqual(self.late(), ["  [hand-track] keeper ran 8s late"])
        self.tick(1.0)
        self.assertEqual(len(self.late()), 1)

    def test_a_new_start_does_not_count_the_gap(self):
        self.la.start()
        self.tick(1.0)
        self.procs[0].code = 0
        self.la.stop()
        self.clock[0] += 300.0
        self.la.start()
        self.tick(1.0)
        self.assertEqual(self.late(), [])


if __name__ == "__main__":
    unittest.main()
