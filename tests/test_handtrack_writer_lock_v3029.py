"""v3.0.29 fixer: one colour-segment writer at a time ACROSS PROCESSES.

The seqlock in core/handtrack_frames protects a reader from one writer. With
the out-of-process Kinect colour publisher (default OFF) JARVIS's feed and the
child both wrote the segment around a handover, and two writers inside one
seqlock can hand the tracker a torn frame; their seq counters were
independent, so values could collide. Now every writer that may share the
segment takes a non-blocking OS file lock for the copy (skipping the frame
when the other one holds it) and continues the segment's own seq.
No camera, no Kinect; a fake segment and temp lock files.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import numpy as np
    import cv2
except Exception:                                    # pragma: no cover
    np = cv2 = None

from core import handtrack_frames as hf  # noqa: E402
from core import handtrack_depth as hd  # noqa: E402


class LockTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "w.lock")

    def tearDown(self):
        self.dir.cleanup()

    def test_two_holders_exclude_each_other(self):
        a = hf.CrossProcessWriterLock(self.path)
        b = hf.CrossProcessWriterLock(self.path)
        try:
            self.assertTrue(a.try_acquire())
            self.assertFalse(b.try_acquire())
            self.assertEqual(b.contended, 1)
            a.release()
            self.assertTrue(b.try_acquire())
            self.assertFalse(a.try_acquire())
            b.release()
        finally:
            a.close()
            b.close()

    def test_release_and_close_never_raise(self):
        a = hf.CrossProcessWriterLock(self.path)
        a.release()                      # never held
        a.close()
        a.close()

    def test_a_lock_held_by_another_process_is_refused(self):
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]);"
                "from core import handtrack_frames as hf;"
                "lk = hf.CrossProcessWriterLock(sys.argv[2]);"
                "assert lk.try_acquire(); print('held', flush=True);"
                "sys.stdin.readline(); lk.close()")
        # Every handle explicit, stderr to DEVNULL: an INHERITED stderr made
        # Popen raise OSError [WinError 50] (DuplicateHandle) when the runner
        # itself ran in the background with its output redirected (round 1).
        try:
            p = subprocess.Popen([sys.executable, "-c", code, _ROOT, self.path],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            self.skipTest(f"cannot start a helper process here "
                          f"({type(e).__name__}: {e})")
        mine = hf.CrossProcessWriterLock(self.path)
        try:
            self.assertEqual(p.stdout.readline().strip(), "held")
            self.assertFalse(mine.try_acquire(), "another process holds it")
            p.stdin.write("\n")
            p.stdin.flush()
            p.wait(10)
            deadline = time.monotonic() + 5.0
            got = False
            while time.monotonic() < deadline and not got:
                got = mine.try_acquire()
                if not got:
                    time.sleep(0.05)
            self.assertTrue(got, "the lock is free once the other writer left")
        finally:
            mine.close()
            if p.poll() is None:
                p.kill()
            for s in (p.stdin, p.stdout):
                try:
                    s.close()
                except Exception:
                    pass


class HelperProcessTests(unittest.TestCase):
    """The cross-process test above must not ERROR in a background runner
    whose own handles cannot be inherited (round 1: OSError [WinError 50]
    from DuplicateHandle with stderr inherited)."""

    def _run_it(self, popen):
        res = unittest.TestResult()
        with mock.patch.object(subprocess, "Popen", popen):
            LockTests("test_a_lock_held_by_another_process_is_refused").run(res)
        return res

    def test_no_handle_is_inherited(self):
        seen = {}

        def popen(*a, **kw):
            seen.update(kw)
            raise OSError(50, "The request is not supported")
        self._run_it(popen)
        for name in ("stdin", "stdout", "stderr"):
            self.assertIn(name, seen, f"{name} must be explicit")
        self.assertEqual(seen["stderr"], subprocess.DEVNULL)

    def test_a_helper_that_cannot_start_skips_instead_of_erroring(self):
        res = self._run_it(mock.Mock(side_effect=OSError(50, "not supported")))
        self.assertEqual(res.errors, [])
        self.assertEqual(res.failures, [])
        self.assertEqual(len(res.skipped), 1)
        self.assertIn("helper process", res.skipped[0][1])


class _Shm:
    """One fake segment both writers attach to."""
    def __init__(self):
        self.buf = memoryview(bytearray(hf.TOTAL_SIZE))

    def close(self):
        pass

    def unlink(self):
        pass


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@unittest.skipIf(np is None or cv2 is None, "needs numpy + cv2")
class SharedSegmentTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.alive = os.path.join(self.dir.name, ".handtrack_alive")
        with open(self.alive, "w") as f:
            f.write("{}")
        self.lockfile = os.path.join(self.dir.name, "w.lock")
        self.shm = _Shm()
        self.clock = _Clock()
        self.writers = []

    def tearDown(self):
        for w in self.writers:
            if w.writer_lock is not None:
                w.writer_lock.close()
        self.dir.cleanup()

    def _writer(self, locked=True):
        w = hf.HandTrackFrames(clock=self.clock, wall=time.time,
                               alive_file=self.alive,
                               shm_factory=lambda n, s: self.shm)
        if locked:
            w.set_writer_lock(hf.CrossProcessWriterLock(self.lockfile))
        self.writers.append(w)
        return w

    @staticmethod
    def _frame(v):
        f = np.zeros((360, 640, 3), np.uint8)
        f[:, :, 0] = v
        return f

    def _step(self):
        self.clock.t += 1.0

    def _seq(self):
        return hf.unpack_header(self.shm.buf)["seq"]

    def test_the_other_writer_holding_the_lock_skips_the_frame(self):
        a, b = self._writer(), self._writer()
        self.assertTrue(a.publish(self._frame(10)))
        seq = self._seq()
        self.assertTrue(b.writer_lock.try_acquire())      # B is mid-copy
        self._step()
        self.assertFalse(a.publish(self._frame(20)))
        self.assertEqual(a.lock_skips, 1)
        self.assertEqual(self._seq(), seq, "nothing written while B held it")
        hdr = hf.unpack_header(self.shm.buf)
        self.assertEqual(hdr["seq_begin"], hdr["seq"], "no half-announced frame")
        b.writer_lock.release()
        self._step()
        self.assertTrue(a.publish(self._frame(30)))

    def test_seq_continues_across_writers_and_never_repeats(self):
        a, b = self._writer(), self._writer()
        for _ in range(3):
            self._step()
            self.assertTrue(a.publish(self._frame(10)))
        self.assertEqual(self._seq(), 3)
        self._step()
        self.assertTrue(b.publish(self._frame(20)))
        self.assertEqual(self._seq(), 4, "B continued the segment's seq")
        self._step()
        self.assertTrue(a.publish(self._frame(30)))
        self.assertEqual(self._seq(), 5)

    def test_a_second_writer_attaching_leaves_the_pending_frame_alone(self):
        """v3.0.29 review: B's first publish opens the segment, and that open
        used to rewrite the header outside the lock (ts 0, 640x480, no
        source). A read in that window got A's 640x360 Kinect frame as a
        640x480 frame with a black band and no timestamp."""
        a, b = self._writer(), self._writer()
        self.assertTrue(a.publish(self._frame(10)))
        before = hf.unpack_header(self.shm.buf)
        b._open()                                   # attach, no publish yet
        after = hf.unpack_header(self.shm.buf)
        self.assertEqual(after, before)
        got = hf.read_frame(self.shm.buf, 0)
        self.assertIsNotNone(got)
        self.assertEqual(got[0], before["seq"])
        self.assertEqual(got[2].shape, (360, 640, 3))
        self.assertEqual(hf.frame_source(self.shm.buf), "webcam")
        self._step()
        self.assertTrue(b.publish(self._frame(20)))
        self.assertEqual(self._seq(), before["seq"] + 1)

    def test_a_fresh_segment_still_gets_a_header(self):
        w = self._writer(locked=False)
        w._open()
        hdr = hf.unpack_header(self.shm.buf)
        self.assertIsNotNone(hdr)
        self.assertEqual((hdr["seq"], hdr["seq_begin"]), (0, 0))

    def test_a_lone_writer_without_a_lock_is_unchanged(self):
        w = self._writer(locked=False)
        self.assertIsNone(w.writer_lock)
        self.assertTrue(w.publish(self._frame(10)))
        self.assertEqual(self._seq(), 1)
        self.assertFalse(os.path.exists(self.lockfile))

    def test_the_child_segment_writer_always_locks(self):
        from tools import kinect_color_publisher as kcp
        lk = hf.CrossProcessWriterLock(self.lockfile)
        w = kcp.SegmentWriter(alive_file=self.alive,
                              shm_factory=lambda n, s: self.shm, writer_lock=lk)
        self.writers.append(w)
        self.assertIs(w.writer_lock, lk)
        self.assertIsInstance(kcp.SegmentWriter(alive_file=self.alive).writer_lock,
                              hf.CrossProcessWriterLock)


class _FakeWriter:
    def __init__(self):
        self.writer_lock = None
        self.sets = []

    def set_writer_lock(self, lk):
        self.sets.append(lk)
        if self.writer_lock is not None and lk is None:
            self.writer_lock.close()
        self.writer_lock = lk


class FeedSyncsTheLockTests(unittest.TestCase):
    def test_on_takes_the_lock_off_drops_it(self):
        on = [True]
        feed = hd.KinectFeed(publisher_on=lambda: on[0])
        wr = _FakeWriter()
        feed._sync_writer_lock(wr)
        self.assertIsInstance(wr.writer_lock, hf.CrossProcessWriterLock)
        feed._sync_writer_lock(wr)
        self.assertEqual(len(wr.sets), 1, "set once, not per frame")
        on[0] = False
        feed._sync_writer_lock(wr)
        self.assertIsNone(wr.writer_lock)

    def test_off_by_default_never_sets_a_lock(self):
        feed = hd.KinectFeed(publisher_on=lambda: False)
        wr = _FakeWriter()
        feed._sync_writer_lock(wr)
        self.assertEqual(wr.sets, [])

    def test_a_writer_without_the_hook_is_left_alone(self):
        feed = hd.KinectFeed(publisher_on=lambda: True)
        feed._sync_writer_lock(object())        # never raises

    def test_a_lock_someone_else_set_is_not_dropped(self):
        feed = hd.KinectFeed(publisher_on=lambda: False)
        wr = _FakeWriter()
        wr.writer_lock = object()
        feed._sync_writer_lock(wr)
        self.assertEqual(wr.sets, [])


if __name__ == "__main__":
    unittest.main()
