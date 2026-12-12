"""The HUD camera tile must tell the truth when the preview is switched off.

THE BUG (2026-12-11, LIVE.md BUG [ui] medium). The HUD camera tile read
CAMERA OFF while the Kinect colour camera delivered ~26 fps to the hand
tracker. The HUD's ONLY camera signal was the freshness of the preview JPEG,
and the live rig runs HUD_CAMERA_PREVIEW=False (turned off because the
1920x1080 resize + JPEG encode on the face loop slowed the tracker). With the
flag off the JPEG is never written, so "preview disabled" read as "camera off".

THE FIX. The face loop publishes a frame-free heartbeat into hud_state.json
(camera_live_at / camera_kind / camera_preview) via _hud_camera_heartbeat,
and the HUD labels its placeholder "KINECT ON / PREVIEW OFF" from it.

COST (what these tests pin, and the argument for why it is cheap):
  * per face-loop pass: one dict lookup + one float compare (the throttle);
  * I/O: at most ONE atomic write of the ~2 KB hud_state.json per
    _HUD_CAM_HEARTBEAT_GAP (1 s). The mic-level path already writes that file
    at ~10 Hz, so this adds roughly 10% to an existing write;
  * it runs on the face-loop thread, never on the Kinect / tracker pump;
  * ZERO image work: no resize, no JPEG encode, no preview file - proven below
    by counting cv2.imencode / the downscale / the preview writer at 0 calls -
    versus the old preview's 1080p INTER_AREA resize + q70 encode + file write
    at up to ~6.7 Hz;
  * micro-bound: 10,000 throttled calls finish well under 0.5 s.

NOTHING HERE OPENS A REAL CAMERA OR WRITES hud_state.json: _write_hud_state
and _open_capture_bounded are patched (same fixtures as
test_monolith_camera_preview_keepalive.py).
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

from tests._monolith_harness import (MonolithGlobalsTestCase, requires_monolith,
                                     load_monolith)
from tests.monolith.test_monolith_camera_preview_keepalive import (_LoopCap,
                                                                   _OneShotStop)

_KEYS = {"camera_live_at", "camera_kind", "camera_preview"}


@requires_monolith
class HudCameraHeartbeatHelperTests(MonolithGlobalsTestCase):

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def setUp(self):
        st = self.bc._hud_cam_heartbeat_state
        st.update({"at": 0.0, "live": False, "kind": ""})
        p = mock.patch.object(self.bc, "_write_hud_state")
        self.w = p.start()
        self.addCleanup(p.stop)

    def test_live_writes_are_throttled_to_the_gap(self):
        bc = self.bc
        self.assertEqual(bc._HUD_CAM_HEARTBEAT_GAP, 1.0)
        for i in range(101):                      # 0.0 .. 10.0 s, 0.1 s steps
            bc._hud_camera_heartbeat(i / 10.0, True, "kinect")
        self.assertGreaterEqual(self.w.call_count, 10)
        self.assertLessEqual(self.w.call_count, 11)
        for c in self.w.call_args_list:
            self.assertEqual(set(c.kwargs), _KEYS,
                             "the heartbeat must carry liveness only - no image")
            self.assertEqual(c.kwargs["camera_kind"], "kinect")
            self.assertGreater(c.kwargs["camera_live_at"], -1)

    def test_kind_change_writes_at_once(self):
        bc = self.bc
        self.assertTrue(bc._hud_camera_heartbeat(5.0, True, "camera"))
        self.assertFalse(bc._hud_camera_heartbeat(5.1, True, "camera"))
        self.assertTrue(bc._hud_camera_heartbeat(5.2, True, "kinect"))
        self.assertEqual(self.w.call_args.kwargs["camera_kind"], "kinect")

    def test_off_writes_only_on_the_live_to_off_edge(self):
        bc = self.bc
        self.assertFalse(bc._hud_camera_heartbeat(1.0, False),
                         "off on a fresh state must not write")
        self.assertEqual(self.w.call_count, 0)
        bc._hud_camera_heartbeat(2.0, True, "kinect")
        self.assertTrue(bc._hud_camera_heartbeat(2.1, False))
        self.assertEqual(self.w.call_args.kwargs["camera_live_at"], 0.0)
        self.assertEqual(self.w.call_args.kwargs["camera_kind"], "")
        n = self.w.call_count
        for t in (2.2, 3.0, 9.0):
            self.assertFalse(bc._hud_camera_heartbeat(t, False))
        self.assertEqual(self.w.call_count, n)
        # ...and back on writes immediately, not after a gap.
        self.assertTrue(bc._hud_camera_heartbeat(9.1, True, "kinect"))

    def test_camera_preview_flag_follows_the_live_setting(self):
        bc = self.bc
        with mock.patch.object(bc, "_hud_camera_preview_enabled",
                               return_value=False):
            bc._hud_camera_heartbeat(1.0, True, "kinect")
        self.assertIs(self.w.call_args.kwargs["camera_preview"], False)

    def test_never_raises_when_the_state_write_fails(self):
        bc = self.bc
        self.w.side_effect = OSError("disk gone")
        self.assertFalse(bc._hud_camera_heartbeat(1.0, True, "kinect"))
        # The failed write did not record "live", so the next pass retries.
        self.assertFalse(bc._hud_cam_heartbeat_state["live"])
        self.w.side_effect = None
        self.assertTrue(bc._hud_camera_heartbeat(1.1, True, "kinect"))

    def test_kind_predicate_matches_the_pump_rule(self):
        bc = self.bc
        self.assertEqual(bc._hud_camera_kind({"type": "kinect", "index": 0}),
                         "kinect")
        self.assertEqual(bc._hud_camera_kind({"type": "Kinect"}), "kinect")
        with mock.patch.object(bc, "KINECT_AS_CAMERA", True):
            self.assertEqual(bc._hud_camera_kind({"index": 0}), "kinect")
            self.assertEqual(bc._hud_camera_kind({"index": 0, "name": "cam"}),
                             "camera")
        with mock.patch.object(bc, "KINECT_AS_CAMERA", False):
            self.assertEqual(bc._hud_camera_kind({"index": 0}), "camera")
        self.assertEqual(bc._hud_camera_kind(None), "camera")

    def test_throttled_path_is_cheap(self):
        bc = self.bc
        t0 = time.perf_counter()
        for i in range(10_000):
            bc._hud_camera_heartbeat(100.0 + i * 1e-4, True, "kinect")
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"10k heartbeat calls took {elapsed:.3f}s")
        self.assertLessEqual(self.w.call_count, 2)


@requires_monolith
class HudCameraHeartbeatLoopTests(MonolithGlobalsTestCase):
    """Drive the REAL face loop for one iteration with HUD_CAMERA_PREVIEW off
    (the live rig's setting) and check what reached the HUD."""

    @classmethod
    def setUpClass(cls):
        cls.bc = load_monolith()

    def setUp(self):
        import numpy as np
        bc = self.bc
        self.frame = np.full((8, 8, 3), 90, dtype=np.uint8)   # not black
        self.tmp = tempfile.mkdtemp(prefix="jarvis_hud_cam_hb_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.preview = os.path.join(self.tmp, ".hud_camera_preview.jpg")
        for p in (mock.patch.object(bc, "_HUD_CAM_PREVIEW_FILE", self.preview),
                  mock.patch.object(bc, "_hud_percam_preview_file",
                                    lambda key: os.path.join(
                                        self.tmp, f".hud_camera_preview_{key}.jpg"))):
            p.start()
            self.addCleanup(p.stop)
        for ev in (bc._face_track_stop, bc._face_track_pause,
                   bc._face_track_camera_off):
            ev.clear()
            self.addCleanup(ev.clear)
        bc._standby_mode[0] = False
        self.addCleanup(bc._standby_mode.__setitem__, 0, False)
        bc._hud_cam_heartbeat_state.update({"at": 0.0, "live": False, "kind": ""})
        self.webcam = [{"index": 0, "label": "Right webcam",
                        "name": "synthcam right", "primary": True,
                        "look_x": 0.5, "look_y": 0.5}]
        self.kinect = [{"index": 0, "label": "Kinect", "type": "kinect",
                        "primary": True, "look_x": 0.5, "look_y": 0.5}]

    def _one_iteration(self, cams):
        bc = self.bc
        gate = bc._make_camera_gate()
        gate.stagger_s = 0.0
        hud = mock.Mock()
        real_imencode = bc.cv2.imencode
        imencode = mock.Mock(side_effect=real_imencode)
        downscale = mock.Mock(side_effect=bc._hud_camera_preview_downscale)
        writer = mock.Mock(side_effect=bc._hud_camera_preview_write)
        kinect_preview = mock.Mock(return_value=False)
        t_before = time.time()
        with mock.patch.object(bc, "CAMERAS", cams), \
             mock.patch.object(bc, "_camera_gate", gate), \
             mock.patch.object(bc, "_face_track_stop", _OneShotStop()), \
             mock.patch.object(bc, "_dshow_name_to_index", return_value=0), \
             mock.patch.object(bc, "_open_capture_bounded",
                               side_effect=lambda idx, *a, **k:
                               _LoopCap(self.frame)), \
             mock.patch.object(bc, "_hud_camera_preview_enabled",
                               return_value=False), \
             mock.patch.object(bc, "_hud_kinect_preview_write", kinect_preview), \
             mock.patch.object(bc, "_hud_camera_preview_write", writer), \
             mock.patch.object(bc, "_hud_camera_preview_downscale", downscale), \
             mock.patch.object(bc.cv2, "imencode", imencode), \
             mock.patch.object(bc, "_release_side_tile_webcams_if_open"), \
             mock.patch.object(bc, "_detect_face", return_value=None), \
             mock.patch.object(bc, "_write_hud_state", hud), \
             mock.patch.object(bc._kinect_bridge, "KinectCapture",
                               side_effect=lambda *a, **k:
                               _LoopCap(self.frame)), \
             mock.patch.object(bc, "send"):
            bc._face_tracking_thread_body()
        cost = {"imencode": imencode.call_count,
                "downscale": downscale.call_count,
                "preview_write": writer.call_count,
                "kinect_preview": kinect_preview.call_count}
        cam_calls = [c.kwargs for c in hud.call_args_list
                     if "camera_live_at" in c.kwargs]
        return cam_calls, cost, t_before

    def test_preview_off_still_publishes_a_live_heartbeat_with_zero_image_work(self):
        calls, cost, t_before = self._one_iteration(self.webcam)
        live = [c for c in calls if c["camera_live_at"] > 0]
        self.assertEqual(len(live), 1,
                         "a running camera with the preview off published no "
                         "heartbeat - the HUD tile reads CAMERA OFF (the bug)")
        self.assertGreaterEqual(live[0]["camera_live_at"], t_before - 1.0)
        self.assertLessEqual(live[0]["camera_live_at"], time.time() + 1.0)
        self.assertEqual(live[0]["camera_kind"], "camera")
        self.assertIs(live[0]["camera_preview"], False)
        # THE COST PROOF: no frame was resized, encoded or written.
        self.assertEqual(cost, {"imencode": 0, "downscale": 0,
                                "preview_write": 0, "kinect_preview": 0})
        self.assertFalse(os.path.exists(self.preview),
                         "HUD_CAMERA_PREVIEW=False must still mean no JPEG")

    def test_kinect_slot_publishes_kinect_kind(self):
        calls, cost, _t = self._one_iteration(self.kinect)
        live = [c for c in calls if c["camera_live_at"] > 0]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["camera_kind"], "kinect")
        self.assertEqual(cost["imencode"], 0)

    def test_standby_publishes_no_live_heartbeat(self):
        self.bc._standby_mode[0] = True
        calls, _cost, _t = self._one_iteration(self.webcam)
        self.assertFalse([c for c in calls if c["camera_live_at"] > 0],
                         "standby (camera_off) must not claim the camera is on")

    def test_standby_after_live_turns_the_tile_off(self):
        self.bc._hud_cam_heartbeat_state.update(
            {"at": time.time(), "live": True, "kind": "kinect"})
        self.bc._standby_mode[0] = True
        calls, _cost, _t = self._one_iteration(self.webcam)
        self.assertEqual([c["camera_live_at"] for c in calls], [0.0])


if __name__ == "__main__":   # pragma: no cover
    unittest.main()
