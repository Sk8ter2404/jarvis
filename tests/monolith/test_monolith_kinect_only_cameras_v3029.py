"""v3.0.29: a Kinect-only CAMERAS is a first-class configuration.

The owner made the Kinect the main camera with ONE unnamed
{"type": "kinect"} CAMERAS entry. Four things in the monolith still treated
that slot as a webcam:

  * the boot probes (_preflight_cameras, probe_cameras_and_update_config)
    stream-probed its bare index - the Kinect's own Media Foundation
    interface, which fails every read - then, with the Kinect as the only
    entry, swept MSMF 0..11 and rewrote CAMERAS with "Probed webcam"
    entries. CAMERA_PROBE_ENABLED had to be switched off;
  * an entry WITHOUT "index" was a KeyError in probe_cameras_and_update_config
    (and in the face-track poller, see tests/skills/
    test_face_tracker_kinect_slot_v3029.py) - boot crashed;
  * when the Kinect could not open, the slot fell back to opening that same
    MF interface under the bridge's own "kinect" gate key, so the failed
    fallback scored against the bridge's reopen;
  * the producer wrote the Kinect's 1080p frame into the LEFT webcam's tile.

Plus the P8 fixes on the same paths: a queued (never-reached-the-driver) open
is a gate CANCEL, not a failure, and the DirectShow software-camera
enumeration runs on a bounded worker with a one-minute memory.

Nothing here opens a camera or the Kinect: _probe_camera_index, the bounded
opener and the Kinect bridge's KinectCapture are fakes.
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from tests._monolith_harness import (MonolithGlobalsTestCase, requires_monolith,
                                     load_monolith)
from tests.monolith import test_monolith_camera_preview_keepalive as _ka

# The live desktop entry: no "name", and (the boot crash) no "index" either.
_KINECT_NO_INDEX = {"type": "kinect", "label": "Kinect (under the middle monitor)",
                    "primary": True, "look_x": 0.5, "look_y": 0.5}


def _cams(*entries):
    return [dict(e) for e in entries]


class _FakeKinectCapture:
    """KinectCapture stand-in: opened with one frame, or not opened."""

    def __init__(self, frame=None, opened=True):
        self._frame = frame
        self._opened = opened
        self._open_error = None if opened else "sensor not streaming"
        self.reads = 0

    def isOpened(self):
        return self._opened

    def get(self, prop):
        return 1920.0

    def read(self):
        self.reads += 1
        if self._frame is None:
            return False, None
        return True, self._frame

    def release(self):
        pass


@requires_monolith
class KinectSlotHelpersTests(MonolithGlobalsTestCase):

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def test_a_kinect_slot_is_on_or_off_with_the_kinect(self):
        bc = self.bc
        cams = _cams({"index": 3, "type": "kinect", "label": "K"},
                     {"index": 0, "label": "Webcam"})
        with mock.patch.object(bc, "CAMERAS", cams):
            with mock.patch.object(bc, "KINECT_ENABLED", True, create=True):
                self.assertEqual(bc._camera_kinect_slot(3), "on")
                self.assertIsNone(bc._camera_kinect_slot(0))
                self.assertIsNone(bc._camera_kinect_slot(9))
            with mock.patch.object(bc, "KINECT_ENABLED", False, create=True):
                self.assertEqual(bc._camera_kinect_slot(3), "off")

    def test_ensure_camera_entries_fills_the_missing_index(self):
        bc = self.bc
        cams = _cams(_KINECT_NO_INDEX)
        with mock.patch.object(bc, "CAMERAS", cams):
            bc._ensure_camera_entries("test")
            self.assertEqual(cams[0]["index"], 0)
            self.assertEqual(cams[0]["label"], _KINECT_NO_INDEX["label"])
            self.assertIs(bc.CAMERAS, cams, "must be fixed in place")

    def test_ensure_camera_entries_fills_a_missing_label(self):
        """Fixer: an entry with an index but no label made no note and was
        left unfixed; the producer reads cam["label"] directly."""
        bc = self.bc
        cams = _cams({"type": "kinect", "index": 0})
        with mock.patch.object(bc, "CAMERAS", cams):
            bc._ensure_camera_entries("test")
            self.assertIs(bc.CAMERAS, cams, "must be fixed in place")
            self.assertEqual(cams[0]["label"], "Kinect")
            self.assertEqual(cams[0]["look_x"], 0.5)
            self.assertIs(cams[0]["primary"], False)

    def test_a_named_kinect_slot_is_never_a_side_tile_webcam(self):
        bc = self.bc
        cams = _cams(dict(_KINECT_NO_INDEX, index=0, name="kinect v2"),
                     {"index": 1, "name": "usb 2.0 camera",
                      "label": "Right webcam", "look_x": 0.85})
        with mock.patch.object(bc, "CAMERAS", cams):
            self.assertEqual(bc._kinect_preview_webcam_names(),
                             {"right": "usb 2.0 camera"})
            self.assertEqual(bc._percam_side(cams[0]), "kinect")

    def test_camera_health_tolerates_an_entry_without_index(self):
        bc = self.bc
        with mock.patch.object(bc, "CAMERAS", [dict(_KINECT_NO_INDEX), "junk"]):
            bc.get_camera_health()        # must not raise


@requires_monolith
class KinectAwareBootProbeTests(MonolithGlobalsTestCase):

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def _probe_spy(self, verdict=False):
        calls = []

        def _probe(i, *a, **k):
            calls.append(i)
            return verdict
        return calls, _probe

    def test_kinect_only_without_index_boots_keeps_and_never_probes(self):
        bc = self.bc
        cams = _cams(_KINECT_NO_INDEX)
        calls, probe = self._probe_spy()
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", True, create=True), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe), \
             mock.patch.object(bc, "camera_users_now", return_value=None), \
             mock.patch.object(bc, "find_camera_locking_processes",
                               return_value=[]):
            working, failed = bc.probe_cameras_and_update_config()
            after = [dict(c) for c in bc.CAMERAS]
        self.assertEqual(calls, [], "a Kinect slot was stream-probed")
        self.assertEqual((working, failed), ([0], []))
        self.assertEqual(len(after), 1)
        self.assertEqual(after[0]["type"], "kinect")
        self.assertNotIn("Probed webcam", after[0]["label"])
        self.assertTrue(after[0]["primary"])

    def test_preflight_keeps_the_kinect_slot_without_a_probe_or_retry(self):
        bc = self.bc
        cams = _cams(_KINECT_NO_INDEX)
        calls, probe = self._probe_spy()
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", True, create=True), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe), \
             mock.patch.object(bc.time, "sleep") as slept:
            bc._preflight_cameras(timeout_sec=0.05)
            after = list(bc.CAMERAS)
        self.assertEqual(calls, [])
        slept.assert_not_called()       # no retry pass for the Kinect
        self.assertEqual(len(after), 1)

    def test_preflight_retry_skips_a_switched_off_kinect_slot(self):
        """Fixer (tests review, mutation M15): with KINECT_ENABLED off the
        slot fails its first pass, so only the retry filter keeps the retry
        pass from probing the Kinect's own MF index. The slot is dropped like
        any other failed unnamed entry, and the webcam is still probed."""
        bc = self.bc
        cams = _cams({"type": "kinect", "index": 4, "label": "Kinect"},
                     {"index": 0, "label": "Webcam", "primary": True})
        calls, probe = self._probe_spy(verdict=True)
        with mock.patch.object(bc, "CAMERAS", cams),              mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True),              mock.patch.object(bc, "KINECT_ENABLED", False, create=True),              mock.patch.object(bc, "_camera_boot_presence", return_value=None),              mock.patch.object(bc, "_camera_rescued_by_name", return_value=False),              mock.patch.object(bc, "_probe_camera_index", side_effect=probe),              mock.patch.object(bc.time, "sleep"):
            bc._preflight_cameras(timeout_sec=0.05)
            after = [c["index"] for c in bc.CAMERAS]
        self.assertNotIn(4, calls, "the retry pass probed the Kinect slot")
        self.assertIn(0, calls)
        self.assertEqual(after, [0], "the switched-off Kinect slot is dropped")

    def test_a_kinect_slot_beside_a_webcam_never_probes_the_kinect(self):
        bc = self.bc
        cams = _cams({"index": 0, "name": "usb 2.0 camera",
                      "label": "Right webcam", "look_x": 0.85},
                     dict(_KINECT_NO_INDEX, index=0))   # shares index 0
        calls, probe = self._probe_spy(verdict=True)
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", True, create=True), \
             mock.patch.object(bc, "_camera_boot_presence", return_value=None), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe):
            working, failed = bc.probe_cameras_and_update_config()
            after = {c.get("type", "webcam"): c["index"] for c in bc.CAMERAS}
        # The Kinect moved off the webcam's index and was never probed.
        self.assertEqual(after, {"webcam": 0, "kinect": 1})
        self.assertEqual(calls, [0])
        self.assertEqual(sorted(working), [0, 1])
        self.assertEqual(failed, [])

    def test_the_kinect_switched_off_is_not_probed_either(self):
        bc = self.bc
        cams = _cams({"index": 4, "type": "kinect", "label": "Kinect"},
                     {"index": 0, "label": "Webcam", "primary": True})
        calls, probe = self._probe_spy(verdict=True)
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", False, create=True), \
             mock.patch.object(bc, "_camera_boot_presence", return_value=None), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe):
            working, failed = bc.probe_cameras_and_update_config()
            left = [c["index"] for c in bc.CAMERAS]
        self.assertNotIn(4, calls)
        self.assertEqual(working, [0])
        self.assertEqual(failed, [4])
        self.assertEqual(left, [0], "an unnamed dead Kinect slot is dropped")

    def test_a_switched_off_lone_kinect_does_not_hide_the_webcam_at_0(self):
        """v3.0.29 review: CAMERAS = [an index-less Kinect] is normalized to
        index 0. With KINECT_ENABLED off that slot is never probed, so the
        fallback sweep must still try index 0 - a laptop's webcam is there."""
        bc = self.bc
        cams = _cams(_KINECT_NO_INDEX)
        calls = []

        def probe(i, *a, **k):
            calls.append(i)
            return i == 0
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", False, create=True), \
             mock.patch.object(bc, "_camera_boot_presence", return_value=None), \
             mock.patch.object(bc, "_camera_rescued_by_name", return_value=False), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe), \
             mock.patch.object(bc, "camera_users_now", return_value=None), \
             mock.patch.object(bc, "find_camera_locking_processes",
                               return_value=[]):
            working, failed = bc.probe_cameras_and_update_config()
            after = [dict(c) for c in bc.CAMERAS]
        self.assertIn(0, calls, "the sweep skipped index 0")
        self.assertEqual(sorted(calls), list(range(bc.CAMERA_PROBE_MAX)))
        self.assertEqual(working, [0])
        self.assertEqual([c["index"] for c in after], [0])
        self.assertIn("Probed webcam", after[0]["label"])

    def test_the_sweep_still_skips_a_webcam_step_1_probed(self):
        bc = self.bc
        cams = _cams({"index": 3, "label": "Webcam", "primary": True})
        calls, probe = self._probe_spy(verdict=False)
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", False, create=True), \
             mock.patch.object(bc, "_camera_boot_presence", return_value=None), \
             mock.patch.object(bc, "_camera_rescued_by_name", return_value=False), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe), \
             mock.patch.object(bc, "camera_users_now", return_value=None), \
             mock.patch.object(bc, "find_camera_locking_processes",
                               return_value=[]):
            bc.probe_cameras_and_update_config()
        self.assertEqual(calls.count(3), 1, calls)    # Step 1 only

    def test_a_webcam_entry_still_gets_the_real_probe(self):
        bc = self.bc
        cams = _cams({"index": 1, "label": "Webcam", "primary": True})
        calls, probe = self._probe_spy(verdict=True)
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "CAMERA_PROBE_ENABLED", True), \
             mock.patch.object(bc, "KINECT_ENABLED", True, create=True), \
             mock.patch.object(bc, "_camera_boot_presence", return_value=None), \
             mock.patch.object(bc, "_probe_camera_index", side_effect=probe):
            working, _ = bc.probe_cameras_and_update_config()
        self.assertEqual(calls, [1])
        self.assertEqual(working, [1])


@requires_monolith
class KinectSlotProducerTests(MonolithGlobalsTestCase):
    """The REAL producer body, one iteration (the keep-alive suite's shape)."""

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def setUp(self):
        import numpy as np
        self.frame = np.full((36, 64, 3), 90, dtype=np.uint8)
        bc = self.bc
        bc._face_track_stop.clear()
        bc._face_track_pause.clear()
        bc._face_track_camera_off.clear()
        bc._standby_mode[0] = False

    def _run(self, cams, kinect_cap, gate, bounded=None, percam=None):
        bc = self.bc
        bounded = bounded or mock.Mock(return_value=None)
        percam = percam or mock.Mock(return_value=True)
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "_camera_gate", gate), \
             mock.patch.object(bc, "_face_track_stop", _ka._OneShotStop()), \
             mock.patch.object(bc._kinect_bridge, "KinectCapture",
                               return_value=kinect_cap), \
             mock.patch.object(bc, "_dshow_name_to_index", return_value=None), \
             mock.patch.object(bc, "_open_capture_bounded", bounded), \
             mock.patch.object(bc, "_hud_camera_preview_enabled", return_value=True), \
             mock.patch.object(bc, "_hud_kinect_preview_write", return_value=False), \
             mock.patch.object(bc, "_hud_camera_preview_write", return_value=True), \
             mock.patch.object(bc, "_hud_percam_preview_write", percam), \
             mock.patch.object(bc, "_detect_face", return_value=None), \
             mock.patch.object(bc, "send"):
            bc._face_tracking_thread_body()
        return bounded, percam

    def _gate(self):
        gate = self.bc._make_camera_gate()
        gate.stagger_s = 0.0
        return gate

    def test_a_failed_kinect_has_no_webcam_fallback(self):
        gate = self._gate()
        kc = _FakeKinectCapture(opened=False)
        bounded, _ = self._run(_cams(_KINECT_NO_INDEX), kc, gate)
        bounded.assert_not_called()     # the MF interface was never opened
        snap = gate.snapshot()["devices"].get("kinect") or {}
        self.assertEqual(snap.get("fails", 0), 0, snap)
        self.assertEqual(snap.get("opens", 0), 0, snap)

    def test_a_kinect_frame_never_lands_in_a_webcam_tile(self):
        kc = _FakeKinectCapture(frame=self.frame)
        percam = mock.Mock(return_value=True)
        self._run(_cams(_KINECT_NO_INDEX), kc, self._gate(), percam=percam)
        self.assertGreater(kc.reads, 0, "setup wrong: the Kinect was not read")
        percam.assert_not_called()

    def test_a_webcam_frame_still_gets_its_tile(self):
        cap = _ka._LoopCap(self.frame)
        percam = mock.Mock(return_value=True)
        cams = _cams({"index": 0, "label": "Right webcam", "primary": True,
                      "look_x": 0.85, "look_y": 0.5})
        self._run(cams, _FakeKinectCapture(opened=False), self._gate(),
                  bounded=mock.Mock(return_value=cap), percam=percam)
        self.assertIn("right", [c.args[0] for c in percam.call_args_list])

    def test_a_queued_open_is_cancelled_not_counted(self):
        gate = self._gate()

        def _bounded(idx, opener, *a, **k):
            out = k.get("outcome")
            if isinstance(out, dict):
                out["queued"] = True
            return None
        cams = _cams({"index": 0, "label": "Right webcam", "primary": True})
        self._run(cams, _FakeKinectCapture(opened=False), gate,
                  bounded=mock.Mock(side_effect=_bounded))
        dev = gate.snapshot()["devices"].get("cfg:0") or {}
        self.assertEqual(dev.get("fails", 0), 0, dev)
        self.assertEqual(dev.get("in_flight", ""), "", dev)
        self.assertEqual(dev.get("level", 0), 0, dev)

    def test_a_real_failed_open_is_still_counted(self):
        gate = self._gate()
        cams = _cams({"index": 0, "label": "Right webcam", "primary": True})
        self._run(cams, _FakeKinectCapture(opened=False), gate,
                  bounded=mock.Mock(return_value=None))
        dev = gate.snapshot()["devices"].get("cfg:0") or {}
        self.assertEqual(dev.get("fails", 0), 1, dev)


@requires_monolith
class BoundedOpenQueuedOutcomeTests(MonolithGlobalsTestCase):

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def test_a_worker_queued_behind_the_lock_reports_queued(self):
        bc = self.bc
        held = threading.Event()
        release = threading.Event()

        def _holder():
            with bc._camera_io_lock:
                held.set()
                release.wait(5.0)
        th = threading.Thread(target=_holder, daemon=True)
        th.start()
        self.assertTrue(held.wait(2.0))

        def _opener():
            with bc._camera_io_lock:
                return None
        out = {}
        try:
            got = bc._open_capture_bounded(5, _opener, label="queued test",
                                           timeout=0.2, outcome=out)
        finally:
            release.set()
            th.join(5.0)
        self.assertIsNone(got)
        self.assertTrue(out.get("queued"), out)

    def test_a_queued_worker_never_opens_late(self):
        """Fixer (review): a queued-and-abandoned attempt has its gate
        reservation cancelled, so its worker must NOT go on to open the
        device when the lock frees - a pile of them was a burst of
        untracked opens. It takes the lock, sees 'skip' and leaves."""
        bc = self.bc
        held = threading.Event()
        release = threading.Event()
        ran = {"n": 0}

        def _holder():
            with bc._camera_io_lock:
                held.set()
                release.wait(5.0)
        th = threading.Thread(target=_holder, daemon=True)
        th.start()
        self.assertTrue(held.wait(2.0))

        def _opener():
            with bc._camera_io_lock:
                ran["n"] += 1
                return object()
        outs = []
        try:
            for _ in range(3):          # three retries behind one long holder
                out = {}
                self.assertIsNone(bc._open_capture_bounded(
                    6, _opener, label="pile test", timeout=0.15, outcome=out))
                outs.append(out.get("queued"))
        finally:
            release.set()
            th.join(5.0)
        self.assertEqual(outs, [True, True, True])
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and any(
                t.name == "cam-open-6" and t.is_alive()
                for t in threading.enumerate()):
            time.sleep(0.05)
        self.assertEqual(ran["n"], 0, "no queued worker may open late")
        self.assertFalse(any(t.name == "cam-open-6" and t.is_alive()
                             for t in threading.enumerate()),
                         "the skipped workers must all have left")

    def test_a_worker_inside_the_opener_is_not_queued(self):
        """It holds the lock (entered) when abandoned: not queued, whatever
        owner the joiner sampled - the strike path stays as it was."""
        bc = self.bc
        inside = threading.Event()
        go = threading.Event()

        def _opener():
            with bc._camera_io_lock:
                inside.set()
                go.wait(5.0)
                return None
        out = {}
        try:
            with mock.patch.object(bc, "_camera_note_sick_cycle"):
                got = bc._open_capture_bounded(7, _opener, label="inside",
                                               timeout=0.3, outcome=out)
        finally:
            go.set()
        self.assertTrue(inside.is_set())
        self.assertIsNone(got)
        self.assertFalse(out.get("queued"), out)

    def test_a_finished_open_is_not_queued(self):
        out = {}
        sentinel = object()
        got = self.bc._open_capture_bounded(5, lambda: sentinel,
                                            label="quick", timeout=2.0,
                                            outcome=out)
        self.assertIs(got, sentinel)
        self.assertFalse(out.get("queued"), out)

    def test_outcome_is_optional(self):
        self.assertIsNone(self.bc._open_capture_bounded(
            5, lambda: None, label="plain", timeout=2.0))


@requires_monolith
class SoftwareCameraEnumerationTests(MonolithGlobalsTestCase):

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def setUp(self):
        self.bc._dshow_software_camera_names_reset()
        self.addCleanup(self.bc._dshow_software_camera_names_reset)

    def test_a_good_answer_is_remembered_for_a_minute(self):
        bc = self.bc
        raw = mock.Mock(return_value=("OBS Virtual Camera",))
        with mock.patch.object(bc, "_dshow_software_camera_names_raw", raw):
            a = bc._dshow_software_camera_names()
            b = bc._dshow_software_camera_names()
        self.assertEqual(a, ("OBS Virtual Camera",))
        self.assertEqual(b, a)
        self.assertEqual(raw.call_count, 1)

    def test_an_expired_answer_is_asked_again(self):
        bc = self.bc
        raw = mock.Mock(side_effect=[("A",), ("A", "B")])
        with mock.patch.object(bc, "_dshow_software_camera_names_raw", raw):
            self.assertEqual(bc._dshow_software_camera_names(), ("A",))
            with bc._dshow_soft_enum_lock:
                bc._dshow_soft_enum_state["at"] -= bc._DSHOW_SOFT_ENUM_CACHE_S + 1
            self.assertEqual(bc._dshow_software_camera_names(), ("A", "B"))
        self.assertEqual(raw.call_count, 2)

    def test_a_stuck_enumeration_costs_one_short_wait_then_none(self):
        bc = self.bc
        gate = threading.Event()
        calls = []

        def _stuck():
            calls.append(1)
            gate.wait(5.0)
            return ("late",)
        try:
            with mock.patch.object(bc, "_dshow_software_camera_names_raw", _stuck), \
                 mock.patch.object(bc, "_DSHOW_SOFT_ENUM_JOIN_S", 0.2):
                t0 = time.monotonic()
                self.assertIsNone(bc._dshow_software_camera_names())
                first = time.monotonic() - t0
                t1 = time.monotonic()
                self.assertIsNone(bc._dshow_software_camera_names())
                second = time.monotonic() - t1
        finally:
            gate.set()
        self.assertLess(first, 2.0)
        self.assertLess(second, 0.15, "a second caller waited on the stuck worker")
        self.assertEqual(len(calls), 1, "a second worker was started")

    def test_a_late_answer_hands_back_the_last_good_list(self):
        bc = self.bc
        with mock.patch.object(bc, "_dshow_software_camera_names_raw",
                               return_value=("A",)):
            self.assertEqual(bc._dshow_software_camera_names(), ("A",))
        with bc._dshow_soft_enum_lock:
            bc._dshow_soft_enum_state["at"] -= bc._DSHOW_SOFT_ENUM_CACHE_S + 1
        gate = threading.Event()
        try:
            with mock.patch.object(bc, "_dshow_software_camera_names_raw",
                                   side_effect=lambda: gate.wait(5.0) and ("B",)), \
                 mock.patch.object(bc, "_DSHOW_SOFT_ENUM_JOIN_S", 0.1):
                self.assertEqual(bc._dshow_software_camera_names(), ("A",))
        finally:
            gate.set()

    def test_a_failed_answer_is_none_even_with_a_remembered_list(self):
        """The fingerprint-degraded alarm must still see a broken pygrabber."""
        bc = self.bc
        with mock.patch.object(bc, "_dshow_software_camera_names_raw",
                               return_value=("A",)):
            bc._dshow_software_camera_names()
        with bc._dshow_soft_enum_lock:
            bc._dshow_soft_enum_state["at"] -= bc._DSHOW_SOFT_ENUM_CACHE_S + 1
        with mock.patch.object(bc, "_dshow_software_camera_names_raw",
                               return_value=None):
            self.assertIsNone(bc._dshow_software_camera_names())

    def test_it_runs_off_the_calling_thread(self):
        bc = self.bc
        seen = []

        def _raw():
            seen.append(threading.current_thread().name)
            return ()
        with mock.patch.object(bc, "_dshow_software_camera_names_raw", _raw):
            self.assertEqual(bc._dshow_software_camera_names(), ())
        self.assertEqual(seen, ["dshow-soft-enum"])


if __name__ == "__main__":
    unittest.main()
