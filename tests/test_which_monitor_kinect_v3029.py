"""v3.0.29 fixer: 'which monitor am I looking at' skips a Kinect CAMERAS slot.

core/camera_tiles.percam_side answers "kinect" for a {"type": "kinect"}
slot. core/actions._act_which_monitor compared the whole set of sides seen,
so a webcam plus the Kinect ({"left", "kinect"}) fell to the "both sides"
branch (and a vision call) instead of LEFT. The Kinect sits under the middle
monitor and sees him whichever monitor he faces, so it is left out; with
only the Kinect seeing him the answer says so plainly. Fakes only: no
camera, no monolith, no vision call.
"""
from __future__ import annotations

import sys
import threading
import types
import unittest
from unittest import mock

import core.actions as A
from core import camera_tiles as ct

_KINECT = {"type": "kinect", "index": 0, "label": "Kinect (under the middle monitor)",
           "primary": True, "look_x": 0.5, "look_y": 0.5}
_LEFT = {"index": 2, "label": "Left webcam", "look_x": 0.2}
_RIGHT = {"index": 1, "label": "Right webcam", "look_x": 0.85}


class WhichMonitorSkipsTheKinectTests(unittest.TestCase):

    def _ask(self, cams, visible):
        bc = mock.Mock()
        bc._percam_side = ct.percam_side
        bc._camera_state_lock = threading.Lock()
        bc._camera_last_seen = {c["index"]: (9e18 if c["index"] in visible else 0.0)
                                for c in cams}
        bc._camera_latest_frame = {}
        bc.ask_vision = mock.Mock(side_effect=AssertionError("no vision call"))
        with mock.patch.object(A, "_bc", return_value=bc), \
             mock.patch.object(A, "_kinect_gaze_which_monitor", return_value=None), \
             mock.patch("core.config.CAMERAS", cams), \
             mock.patch("core.config.MONITORS", ["left", "middle", "right", "top"]), \
             mock.patch.dict(sys.modules, {"cv2": types.SimpleNamespace()}):
            return A._act_which_monitor("")

    def test_a_webcam_plus_the_kinect_is_still_left(self):
        out = self._ask([dict(_KINECT), dict(_LEFT)], visible={0, 2})
        self.assertIn("facing LEFT monitor", out)

    def test_a_right_webcam_plus_the_kinect_is_still_right(self):
        out = self._ask([dict(_KINECT), dict(_RIGHT)], visible={0, 1})
        self.assertIn("facing RIGHT monitor", out)

    def test_only_the_kinect_says_it_cannot_tell(self):
        out = self._ask([dict(_KINECT)], visible={0})
        self.assertIn("Kinect sees you", out)
        self.assertNotIn("LEFT", out)
        self.assertNotIn("RIGHT", out)

    def test_nobody_seen_is_unchanged(self):
        out = self._ask([dict(_KINECT), dict(_LEFT)], visible=set())
        self.assertIn("not visible to any camera", out)

    def test_an_entry_without_index_never_raises(self):
        cams = [{"type": "kinect", "label": "K"}, dict(_LEFT)]
        out = self._ask_raw(cams)
        self.assertIn("facing LEFT monitor", out)

    def _ask_raw(self, cams):
        bc = mock.Mock()
        bc._percam_side = ct.percam_side
        bc._camera_state_lock = threading.Lock()
        bc._camera_last_seen = {2: 9e18}
        bc._camera_latest_frame = {}
        with mock.patch.object(A, "_bc", return_value=bc), \
             mock.patch.object(A, "_kinect_gaze_which_monitor", return_value=None), \
             mock.patch("core.config.CAMERAS", cams), \
             mock.patch("core.config.MONITORS", ["left", "right"]), \
             mock.patch.dict(sys.modules, {"cv2": types.SimpleNamespace()}):
            return A._act_which_monitor("")


if __name__ == "__main__":
    unittest.main()
