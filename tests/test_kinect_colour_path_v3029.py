"""audio/kinect_bridge - the v3.0.29 Kinect colour path. FAKES ONLY: no Kinect,
no pykinect2, no camera.

  * P1  every runtime counts the colour frames its handler really copied and
        samples the sensor's FrameInterval / ExposureTime / Gain (getters
        only) about once a second; '[kinect] colour 30s: ...' is printed per
        window; '[kinect] sensor live' is printed on EVERY open (a first-try
        open used to log nothing).
  * P4a get_color_small: resize-before-convert, zero-copy on pykinect2 0.1.0's
        ctypes buffer (read under the runtime's colour lock), the same
        freshness bookkeeping as get_color_bgr, the same pixels as the old
        copy -> flip -> resize path.
  * P4b the body pump's colour prime is clock-only: no 8.3 MB copy, same
        staleness bookkeeping; the legacy read stays for runtimes without
        the clock (fakes / foreign builds).

    python tools/run_tests.py test_kinect_colour_path_v3029
"""
from __future__ import annotations

import ctypes
import threading
import types
import unittest
from unittest import mock

try:
    import numpy as np
except Exception:                                    # pragma: no cover
    np = None
try:
    import cv2
except Exception:                                    # pragma: no cover
    cv2 = None

from audio import kinect_bridge as kb
from tests.test_kinect_bridge import (_BridgeBase, _FakeRuntime,
                                      _RealisticFlagsRuntime, _patch_loader)

_N = 1920 * 1080 * 4
_TICK = 10000          # 100 ns ticks per ms


class _Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class _Settings:
    def __init__(self, interval_ms=33.3333, exposure_ms=10.0, gain=1.0):
        self.FrameInterval = int(round(interval_ms * _TICK))
        self.ExposureTime = int(round(exposure_ms * _TICK))
        self.Gain = gain


class _Frame:
    """An acquired IColorFrame stand-in: the getters the sampler reads, and
    the copy the handler makes."""

    def __init__(self, rel_ms=0.0, settings=None, fill=None, fail_copy=False):
        self.RelativeTime = int(round(rel_ms * _TICK))
        self.ColorCameraSettings = settings or _Settings()
        self.fill = fill
        self.fail_copy = fail_copy
        self.copied = 0

    def CopyConvertedFrameDataToArray(self, capacity, data, fmt):
        if self.fail_copy:
            raise OSError("COM copy failed")
        self.copied += 1
        if self.fill is not None:
            ctypes.memset(data, self.fill, 16)


# ── P1: ColourStats math ──────────────────────────────────────────────────
class ColourStatsTests(unittest.TestCase):
    def test_counts_and_samples_at_most_once_a_second(self):
        clock = _Clock()
        st = kb.ColourStats(clock=clock)
        f0 = _Frame(rel_ms=0.0)
        st.note_frame(f0)                         # sample #1
        self.assertEqual(st.samples, 1)
        for _ in range(5):
            clock.t += 0.1
            st.note_frame(_Frame(rel_ms=999.0))   # not due: not sampled
        self.assertEqual(st.samples, 1)
        self.assertEqual(st.total, 6)
        self.assertAlmostEqual(st.interval_ms, 33.3333, places=3)
        self.assertAlmostEqual(st.exposure_ms, 10.0)
        self.assertEqual(st.gain, 1.0)

    def test_skipped_is_the_sensor_clock_minus_the_copies(self):
        clock = _Clock()
        st = kb.ColourStats(clock=clock)
        st.note_frame(_Frame(rel_ms=0.0))         # sample at sensor t=0
        for _ in range(10):                       # 10 copies in between
            clock.t += 0.05
            st.note_frame(None)
        clock.t = 101.0
        st.note_frame(_Frame(rel_ms=1000.0))      # 1 s of sensor time = 30 frames
        d = st.snapshot(clock.t)
        self.assertEqual(d["skipped"], 30 - 11)
        self.assertEqual(d["delivered"], 12)
        self.assertAlmostEqual(d["sensor_fps"], 30.0, places=1)

    def test_low_light_mode_shows_as_a_667_ms_interval_with_no_skips(self):
        clock = _Clock()
        st = kb.ColourStats(clock=clock)
        for i in range(31):                       # 15 fps for 2 s
            st.note_frame(_Frame(rel_ms=i * 66.667, settings=_Settings(66.667, 30.0, 4.0)))
            clock.t += 1.0 / 15
        d = st.snapshot()
        self.assertAlmostEqual(d["interval_ms"], 66.667, places=2)
        self.assertEqual(d["skipped"], 0)
        self.assertAlmostEqual(d["fps"], 15.0, delta=0.6)

    def test_a_getter_that_raises_is_unknown_not_a_crash(self):
        class _Bad:
            @property
            def RelativeTime(self):
                raise OSError("COM")

            @property
            def ColorCameraSettings(self):
                raise OSError("COM")
        st = kb.ColourStats(clock=_Clock())
        st.note_frame(_Bad())
        self.assertEqual(st.total, 1)
        self.assertIsNone(st.interval_ms)
        line = kb.format_colour_stats(st.snapshot())
        self.assertIn("sensor interval ? ms", line)

    def test_snapshot_reset_starts_a_new_window(self):
        clock = _Clock()
        st = kb.ColourStats(clock=clock)
        st.note_frame(None)
        clock.t += 30.0
        d = st.snapshot(reset=True)
        self.assertEqual(d["delivered"], 1)
        self.assertEqual(st.snapshot()["delivered"], 0)
        self.assertEqual(st.total, 1)

    def test_the_line_format(self):
        line = kb.format_colour_stats(
            {"fps": 29.8, "delivered": 894, "interval_ms": 33.333,
             "exposure_ms": 10.0, "gain": 1.0, "skipped": 2}, 30.0)
        self.assertEqual(line, "colour 30s: delivered 29.8 fps (894 frames), sensor "
                               "interval 33.3 ms, exposure 10.0 ms, gain 1.00, skipped 2")


class LogColourStatsTests(unittest.TestCase):
    def test_logs_once_per_window_and_opens_nothing(self):
        clock = _Clock()
        rt = types.SimpleNamespace()
        st = kb.ColourStats(clock=clock)
        setattr(rt, kb._COLOUR_STATS_ATTR, st)
        st.note_frame(None)
        lines = []
        with mock.patch.object(kb, "get_runtime", side_effect=AssertionError("opened")):
            self.assertEqual(kb.log_colour_stats_if_due(rt=rt, log=lines.append), "")
            clock.t += 30.0
            got = kb.log_colour_stats_if_due(rt=rt, log=lines.append)
            self.assertEqual(kb.log_colour_stats_if_due(rt=rt, log=lines.append), "")
        self.assertEqual(len(lines), 1)
        self.assertTrue(got.startswith("  [kinect] colour 30s: delivered"))
        self.assertIn("skipped 0", got)

    def _rt(self, clock):
        rt = types.SimpleNamespace()
        st = kb.ColourStats(clock=clock)
        setattr(rt, kb._COLOUR_STATS_ATTR, st)
        return rt, st

    def test_a_window_spanning_idle_time_is_dropped_not_printed(self):
        """Fixer: the line is only driven while the tracker is alive. The
        first call after hours away must not print an hours-long average
        labelled '30s'; it starts a fresh window instead."""
        clock = _Clock()
        rt, st = self._rt(clock)
        for _ in range(100):
            st.note_frame(None)
        clock.t += 3 * 3600.0
        lines = []
        self.assertEqual(kb.log_colour_stats_if_due(rt=rt, log=lines.append), "")
        self.assertEqual(lines, [])
        self.assertEqual(st.snapshot()["delivered"], 0, "a fresh window")
        for _ in range(900):
            st.note_frame(None)
        clock.t += 30.0
        got = kb.log_colour_stats_if_due(rt=rt, log=lines.append)
        self.assertTrue(got.startswith("  [kinect] colour 30s: delivered 30.0 fps"))
        self.assertEqual(len(lines), 1)

    def test_the_label_names_the_real_window(self):
        clock = _Clock()
        rt, st = self._rt(clock)
        for _ in range(450):
            st.note_frame(None)
        clock.t += 45.0           # late, but under the 2x discard limit
        got = kb.log_colour_stats_if_due(rt=rt, log=lambda _l: None)
        self.assertTrue(got.startswith("  [kinect] colour 45s: delivered 10.0 fps"),
                        got)

    def test_no_runtime_or_no_stats_is_silent(self):
        with mock.patch.object(kb, "_runtime", [None]):
            self.assertEqual(kb.log_colour_stats_if_due(log=self.fail), "")
            self.assertIsNone(kb.colour_stats())
        with mock.patch.object(kb, "_runtime", [types.SimpleNamespace()]):
            self.assertEqual(kb.log_colour_stats_if_due(log=self.fail), "")

    def test_colour_stats_reads_the_published_runtime(self):
        rt = types.SimpleNamespace()
        kb._note_colour_frame(rt, None)
        with mock.patch.object(kb, "_runtime", [rt]):
            self.assertEqual(kb.colour_stats()["total"], 1)


# ── P1: the handler wrapper ───────────────────────────────────────────────
_PK_SRC = '''
class PyKinectRuntime:
    def __init__(self, reader, frame):
        self._color_frame_reader = reader
        self._handles = [0, 11]
        self._color_frame_lock = lock_factory()
        self._color_frame_data_capacity = 16
        self._color_frame_data = buf
        self._last_color_frame_time = 0.0
        self._frame = frame

    def handle_color_arrived(self, handle_index):
        colorFrameEventData = self._color_frame_reader.GetFrameArrivedEventData(self._handles[handle_index])
        colorFrameRef = colorFrameEventData.FrameReference
        try:
            colorFrame = colorFrameRef.AcquireFrame()
            try:
                with self._color_frame_lock:
                    colorFrame.CopyConvertedFrameDataToArray(self._color_frame_data_capacity, self._color_frame_data, PyKinectV2.ColorImageFormat_Bgra)
                    self._last_color_frame_time = time.perf_counter()
            except:
                pass
            colorFrame = None
        except:
            pass
        colorFrameRef = None
        colorFrameEventData = None
'''


def _pk_module():
    """A runtime module whose handle_color_arrived is pykinect2 0.1.0's, line
    for line (with its own PyKinectV2 global), on fakes."""
    import time as _time
    ns = {"PyKinectV2": types.SimpleNamespace(ColorImageFormat_Bgra=87),
          "time": _time, "lock_factory": threading.Lock,
          "buf": (ctypes.c_ubyte * 16)()}
    exec(compile(_PK_SRC, "<fake pykinect2>", "exec"), ns)
    mod = types.ModuleType("pykinect2.PyKinectRuntime")
    mod.PyKinectRuntime = ns["PyKinectRuntime"]
    return mod, ns


def _reader_for(frame, seen):
    ref = types.SimpleNamespace(AcquireFrame=lambda: frame)
    ev = types.SimpleNamespace(FrameReference=ref)

    def get(h):
        seen.append(h)
        return ev
    return types.SimpleNamespace(GetFrameArrivedEventData=get)


class HandlerWrapperTests(unittest.TestCase):
    def test_faithful_replacement_copies_stamps_counts_and_samples(self):
        mod, ns = _pk_module()
        self.assertTrue(kb._install_colour_stats(mod))
        self.assertFalse(kb._install_colour_stats(mod))          # idempotent
        h = mod.PyKinectRuntime.handle_color_arrived
        self.assertTrue(h._bridge_faithful)
        frame = _Frame(rel_ms=5.0, settings=_Settings(33.333, 8.0, 2.0), fill=9)
        seen = []
        rt = mod.PyKinectRuntime(_reader_for(frame, seen), frame)
        rt.handle_color_arrived(1)
        self.assertEqual(seen, [11])                              # self._handles[1]
        self.assertEqual(frame.copied, 1)
        self.assertEqual(ns["buf"][0], 9)                         # the copy landed
        self.assertGreater(rt._last_color_frame_time, 0.0)        # stamped
        st = rt._bridge_colour_stats
        self.assertEqual(st.total, 1)
        self.assertAlmostEqual(st.exposure_ms, 8.0)
        self.assertEqual(st.gain, 2.0)
        self.assertFalse(rt._color_frame_lock.locked())

    def test_a_failed_copy_is_not_counted_and_never_raises(self):
        mod, _ns = _pk_module()
        kb._install_colour_stats(mod)
        frame = _Frame(fail_copy=True)
        rt = mod.PyKinectRuntime(_reader_for(frame, []), frame)
        rt.handle_color_arrived(1)
        self.assertEqual(rt._last_color_frame_time, 0.0)
        self.assertIsNone(getattr(rt, "_bridge_colour_stats", None))

    def test_an_acquire_failure_is_swallowed_like_the_original(self):
        mod, _ns = _pk_module()
        kb._install_colour_stats(mod)

        def boom():
            raise OSError("E_PENDING")
        ev = types.SimpleNamespace(FrameReference=types.SimpleNamespace(AcquireFrame=boom))
        reader = types.SimpleNamespace(GetFrameArrivedEventData=lambda h: ev)
        rt = mod.PyKinectRuntime(reader, None)
        rt.handle_color_arrived(1)                                # must not raise
        self.assertEqual(rt._last_color_frame_time, 0.0)

    def test_an_unknown_handler_gets_a_count_only_wrapper(self):
        calls = []

        class PyKinectRuntime:
            def __init__(self):
                self._last_color_frame_time = 0.0

            def handle_color_arrived(self, handle_index):
                calls.append(handle_index)
                if handle_index:
                    self._last_color_frame_time += 1.0
                return "orig"
        mod = types.ModuleType("x")
        mod.PyKinectRuntime = PyKinectRuntime
        self.assertTrue(kb._install_colour_stats(mod))
        self.assertFalse(PyKinectRuntime.handle_color_arrived._bridge_faithful)
        rt = PyKinectRuntime()
        self.assertEqual(rt.handle_color_arrived(0), "orig")      # no new frame
        self.assertIsNone(getattr(rt, "_bridge_colour_stats", None))
        rt.handle_color_arrived(1)
        self.assertEqual(rt._bridge_colour_stats.total, 1)
        self.assertEqual(calls, [0, 1])

    def test_no_handler_no_install(self):
        mod = types.ModuleType("x")
        mod.PyKinectRuntime = type("PyKinectRuntime", (), {})
        self.assertFalse(kb._install_colour_stats(mod))
        self.assertFalse(kb._install_colour_stats(types.ModuleType("y")))

    def test_import_pykinect2_installs_it(self):
        mod, _ns = _pk_module()
        pk2 = types.ModuleType("pykinect2.PyKinectV2")
        with mock.patch.object(kb.importlib, "import_module", return_value=None), \
             mock.patch.object(kb, "_load_patched", return_value=None), \
             mock.patch.object(kb, "_install_frame_thread_guard", return_value=False), \
             mock.patch.dict(kb.sys.modules, {"pykinect2.PyKinectV2": pk2,
                                              "pykinect2.PyKinectRuntime": mod}):
            kb.import_pykinect2()
        self.assertTrue(mod.PyKinectRuntime.handle_color_arrived._bridge_colour_stats)

    def test_the_real_pykinect2_handler_is_recognised_when_installed(self):
        # On the owner's machine the installed 0.1.0 source must take the
        # faithful path (the sample needs the acquired frame). CI: skipped.
        import importlib.util
        try:
            spec = importlib.util.find_spec("pykinect2")
        except Exception:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            self.skipTest("pykinect2 not installed")
        import os
        path = os.path.join(list(spec.submodule_search_locations)[0], "PyKinectRuntime.py")
        src = open(path, encoding="utf-8", errors="replace").read()
        i = src.index("def handle_color_arrived")
        j = src.index("def handle_depth_arrived")
        for name in ("GetFrameArrivedEventData", "FrameReference", "AcquireFrame",
                     "CopyConvertedFrameDataToArray", "ColorImageFormat_Bgra",
                     "_last_color_frame_time"):
            self.assertIn(name, src[i:j])


# ── P1: '[kinect] sensor live' on every open ──────────────────────────────
class SensorLiveLineTests(_BridgeBase):
    def test_a_first_try_open_says_sensor_live(self):
        rt = _FakeRuntime()
        _patch_loader(self, rt)
        with mock.patch("builtins.print") as pr:
            got, err = kb.get_runtime()
        self.assertIs(got, rt)
        lines = [str(c.args[0]) for c in pr.call_args_list if c.args]
        self.assertTrue(any("[kinect] sensor live (first open attempt)" in s
                            for s in lines), lines)

    def test_a_retried_open_keeps_its_old_line(self):
        rt = _FakeRuntime()
        _patch_loader(self, rt)
        verdicts = iter([False, True])
        with mock.patch.object(kb, "_runtime_streams", lambda *a, **k: next(verdicts)), \
             mock.patch.object(kb.time, "sleep", lambda s: None), \
             mock.patch("builtins.print") as pr:
            kb.get_runtime()
        lines = " ".join(str(c.args[0]) for c in pr.call_args_list if c.args)
        self.assertIn("sensor live after 2 open attempts", lines)
        self.assertNotIn("first open attempt", lines)


# ── P4a: get_color_small ──────────────────────────────────────────────────
class _CtypesRuntime(_RealisticFlagsRuntime):
    """pykinect2 0.1.0's colour buffer layout: a ctypes POINTER(c_ubyte) the
    frame thread copies into, its capacity as a c_uint, the colour lock."""

    def __init__(self):
        super().__init__()
        self._raw = (ctypes.c_ubyte * _N)()
        self._color_frame_data = ctypes.cast(self._raw, ctypes.POINTER(ctypes.c_ubyte))
        self._color_frame_data_capacity = ctypes.c_uint(_N)
        self._color_frame_lock = _CountingLock()
        self.getter_calls = 0

    def paint(self, bgra):
        ctypes.memmove(self._raw, np.ascontiguousarray(bgra).ctypes.data, _N)
        self._last_color_frame_time += 1.0

    def get_last_color_frame(self):
        self.getter_calls += 1
        return np.ctypeslib.as_array(self._raw).copy()


class _CountingLock:
    def __init__(self):
        self._l = threading.Lock()
        self.acquired = 0
        self.refuse = False

    def acquire(self, blocking=True, timeout=-1):
        if self.refuse:
            return False
        ok = self._l.acquire(blocking, timeout)
        self.acquired += ok
        return ok

    def release(self):
        self._l.release()

    def locked(self):
        return self._l.locked()


def _test_picture():
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, size=(1080, 1920, 4), dtype=np.uint8)


@unittest.skipIf(np is None or cv2 is None, "needs numpy + cv2")
class GetColorSmallTests(_BridgeBase):
    def _old_path(self, bgra):
        """What the feed published before v3.0.29: BGR, mirror copy, then the
        writer's INTER_AREA resize to 640x360."""
        flipped = bgra[:, :, :3][:, ::-1].copy()
        return cv2.resize(flipped, (640, 360), interpolation=cv2.INTER_AREA)

    def test_zero_copy_path_matches_the_old_pixels(self):
        rt = _CtypesRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        pic = _test_picture()
        rt.paint(pic)
        small = kb.get_color_small(640, 360, mirror=True)
        self.assertEqual(small.shape, (360, 640, 3))
        self.assertEqual(small.dtype, np.uint8)
        diff = np.abs(small.astype(int) - self._old_path(pic).astype(int))
        self.assertLessEqual(int(diff.max()), 1)                  # rounding only
        self.assertEqual(rt.getter_calls, 0)                      # no 8.3 MB copy
        self.assertEqual(rt._color_frame_lock.acquired, 1)        # read under the lock
        self.assertFalse(rt._color_frame_lock.locked())
        self.assertFalse(np.shares_memory(small, np.ctypeslib.as_array(rt._raw)))

    def test_mirror_false_is_the_sdk_orientation(self):
        rt = _CtypesRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        pic = _test_picture()
        rt.paint(pic)
        a = kb.get_color_small(640, 360, mirror=False)
        b = kb.get_color_small(640, 360, mirror=True)
        self.assertTrue(np.array_equal(a[:, ::-1], b))

    def test_freshness_bookkeeping_matches_get_color_bgr(self):
        rt = _CtypesRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        rt.paint(_test_picture())
        kb._last_color_frame_at[0] = 5.0
        self.assertIsNotNone(kb.get_color_small(require_new=True))
        self.assertGreater(kb._last_color_frame_at[0], 5.0)       # stamped: new frame
        self.assertEqual(kb._color_time_seen[0], rt._last_color_frame_time)
        self.assertIsNone(kb.get_color_small(require_new=True))   # nothing new
        kb._last_color_frame_at[0] = 5.0
        self.assertIsNotNone(kb.get_color_small(require_new=False))   # re-served
        self.assertEqual(kb._last_color_frame_at[0], 5.0)         # ...not re-stamped

    def test_a_busy_lock_is_none_not_a_wait_forever(self):
        rt = _CtypesRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        rt.paint(_test_picture())
        rt._color_frame_lock.refuse = True
        self.assertIsNone(kb.get_color_small())

    def test_fake_runtime_uses_the_getter_copy(self):
        flat = np.zeros(_N, dtype=np.uint8)
        flat[0::4] = 200                                          # blue
        rt = _FakeRuntime(color=flat)
        _patch_loader(self, rt)
        small = kb.get_color_small(320, 180, mirror=False)
        self.assertEqual(small.shape, (180, 320, 3))
        self.assertEqual(int(small[0, 0, 0]), 200)
        self.assertEqual(int(small[0, 0, 2]), 0)

    def test_no_runtime_is_none(self):
        kb._ENABLED = False
        self.assertIsNone(kb.get_color_small())

    def test_color_small_from_runtime_needs_no_published_runtime(self):
        rt = _CtypesRuntime()                                     # never published
        rt.paint(_test_picture())
        before = kb._color_time_seen[0]
        small = kb.color_small_from_runtime(rt, 640, 360, mirror=True)
        self.assertEqual(small.shape, (360, 640, 3))
        self.assertEqual(kb._color_time_seen[0], before)          # no bookkeeping


def _asymmetric_picture():
    """A 1080p BGRA frame that is NOT left-right symmetric: black, with a
    bright red block in the top-left quarter of the SDK's (mirrored) image.
    In the sensor's TRUE orientation the block is top-RIGHT."""
    pic = np.zeros((1080, 1920, 4), dtype=np.uint8)
    pic[:, :, 3] = 255
    pic[0:540, 0:960, 2] = 250                                    # red, BGRA
    return pic


def _red_side(bgr):
    """'left' / 'right': which half of a small BGR frame holds the red block."""
    red = bgr[:, :, 2].astype(int)
    w = red.shape[1]
    left, right = int(red[:, : w // 2].sum()), int(red[:, w // 2:].sum())
    if left > 0 and right == 0:
        return "left"
    if right > 0 and left == 0:
        return "right"
    return f"both/neither (left {left}, right {right})"


@unittest.skipIf(np is None or cv2 is None, "needs numpy + cv2")
class PublisherOrientationTests(_BridgeBase):
    """v3.0.29 review (F2): the out-of-process publisher's frames must have
    the in-process feed's orientation. Nothing compared pixels on that path:
    color_small_from_runtime ignoring `mirror`, or _BridgeRuntime.frame
    passing mirror=False, or KINECT_COLOR_MIRRORED changing without the child,
    each left the suite green while the tracker got left-right reversed
    frames (hand coordinates and handedness flipped)."""

    def _published_runtime(self):
        rt = _CtypesRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        rt.paint(_asymmetric_picture())
        return rt

    def test_color_small_from_runtime_mirror_flag_flips_the_pixels(self):
        rt = _CtypesRuntime()                                     # never published
        rt.paint(_asymmetric_picture())
        sdk = kb.color_small_from_runtime(rt, 640, 360, mirror=False)
        true = kb.color_small_from_runtime(rt, 640, 360, mirror=True)
        self.assertEqual(_red_side(sdk), "left", "mirror=False is not the SDK image")
        self.assertEqual(_red_side(true), "right",
                         "mirror=True is not the sensor's true orientation")
        self.assertTrue(np.array_equal(sdk[:, ::-1], true))

    def test_color_small_from_runtime_matches_get_color_small(self):
        rt = self._published_runtime()
        for mirror in (True, False):
            with self.subTest(mirror=mirror):
                self.assertTrue(np.array_equal(
                    kb.color_small_from_runtime(rt, 640, 360, mirror=mirror),
                    kb.get_color_small(640, 360, mirror=mirror)))

    def test_bridge_runtime_frame_has_the_in_process_feeds_orientation(self):
        """The child's real runtime adapter (no fake runtime API): opened
        through the bridge's loader, read through _BridgeRuntime.frame, and
        compared with what the in-process feed publishes
        (core/handtrack_depth: get_color_small(PUB_W, PUB_H,
        mirror=KINECT_COLOR_MIRRORED))."""
        from core import handtrack_depth as depth
        from tools import kinect_color_publisher as kcp
        rt = self._published_runtime()
        adapter = kcp._BridgeRuntime()
        self.assertIs(adapter.open(), rt)                         # via the loader
        child = adapter.frame(rt)
        feed = kb.get_color_small(depth.PUB_W, depth.PUB_H,
                                  mirror=depth.KINECT_COLOR_MIRRORED)
        self.assertEqual(child.shape, (depth.PUB_H, depth.PUB_W, 3))
        self.assertTrue(np.array_equal(child, feed),
                        "the publisher's frames are not oriented like the "
                        "in-process feed's")
        # And both are the sensor's TRUE orientation, like a webcam's.
        self.assertEqual(_red_side(child), "right")


# ── P4b: the clock-only prime ─────────────────────────────────────────────
class ClockOnlyPrimeTests(_BridgeBase):
    def test_prime_never_copies_a_frame_from_a_clocked_runtime(self):
        rt = _RealisticFlagsRuntime()
        _patch_loader(self, rt)
        kb.get_runtime()
        rt.deliver_color_frame(object())
        with mock.patch.object(rt, "get_last_color_frame",
                               side_effect=AssertionError("8.3 MB copy")), \
             mock.patch.object(kb, "get_color_bgr",
                               side_effect=AssertionError("get_color_bgr")):
            kb._last_color_frame_at[0] = 1.0
            kb._prime_color_frame()
            self.assertGreater(kb._last_color_frame_at[0], 1.0)   # new frame: stamped
            self.assertEqual(kb._color_time_seen[0], rt._last_color_frame_time)
            kb._last_color_frame_at[0] = 1.0
            kb._prime_color_frame()                               # nothing new
            self.assertEqual(kb._last_color_frame_at[0], 1.0)

    def test_prime_skips_a_runtime_that_is_no_longer_published(self):
        rt = _RealisticFlagsRuntime()
        rt.deliver_color_frame(object())
        with mock.patch.object(kb, "_runtime", [rt]), \
             mock.patch.object(kb, "_reading") as reading:
            reading.return_value.__enter__.return_value = False
            reading.return_value.__exit__.return_value = False
            kb._last_color_frame_at[0] = 1.0
            kb._prime_color_frame()
        self.assertEqual(kb._last_color_frame_at[0], 1.0)

    def test_prime_keeps_the_legacy_read_without_a_clock(self):
        flat = np.zeros(_N, dtype=np.uint8) if np is not None else None
        if flat is None:
            self.skipTest("needs numpy")
        rt = _FakeRuntime(color=flat)
        _patch_loader(self, rt)
        kb.get_runtime()
        with mock.patch.object(kb, "get_color_bgr", wraps=kb.get_color_bgr) as g:
            kb._prime_color_frame()
        g.assert_called_once_with(require_new=False)

    def test_prime_with_no_runtime_still_asks_through_get_color_bgr(self):
        with mock.patch.object(kb, "_runtime", [None]), \
             mock.patch.object(kb, "get_color_bgr", return_value=None) as g:
            kb._prime_color_frame()
        g.assert_called_once_with(require_new=False)


if __name__ == "__main__":
    unittest.main()
