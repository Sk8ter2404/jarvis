"""v3.0.29: the face-track poller with the Kinect as the face camera.

Two faults on a Kinect-only CAMERAS:
  * a Kinect entry saved without "index" was a KeyError in _classify_sides on
    every poll tick;
  * the side rule called the Kinect slot ("Kinect (under the middle
    monitor)", look_x 0.5) "left", so whenever Kinect gaze had no body in view
    the webcam fallback reported the LEFT monitor for every face it saw.

Now a Kinect slot is never a side: its face still counts as "the user is
visible", and the fallback monitor is "not known" (None), never "left" and
never "away". A fake bobert_companion is used, as in test_face_tracker.py.
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated
from tests.skills import test_face_tracker as _ft

_KINECT = {"type": "kinect", "label": "Kinect (under the middle monitor)",
           "primary": True, "look_x": 0.5, "look_y": 0.5}


def setUpModule():
    _ft.setUpModule()


def tearDownModule():
    _ft.tearDownModule()


class KinectSlotSidesTests(unittest.TestCase):

    def setUp(self):
        self.mod, _ = load_skill_isolated("face_tracker")
        self.mod._pending_monitor.clear()
        self.mod._state.update({
            "current_monitor": None, "current_sides": None,
            "last_sample_at": 0.0, "monitor_since": 0.0,
            "face_visible": False, "last_face_at": 0.0, "first_face_at": 0.0,
        })

    def _bc(self, cameras, seen):
        bc = _ft._fake_bc(cameras=cameras, last_seen=seen)
        # The real side rule, as the monolith delegates it.
        from core import camera_tiles
        bc._percam_side = camera_tiles.percam_side
        return bc

    def test_a_kinect_entry_without_index_does_not_raise(self):
        bc = self._bc([dict(_KINECT)], {0: time.time()})
        sides, side_map = self.mod._classify_sides(bc)
        self.assertEqual(sides, frozenset())
        self.assertEqual(side_map, {})

    def test_a_kinect_face_is_not_the_left_monitor(self):
        bc = self._bc([dict(_KINECT, index=0)], {0: time.time()})
        sides, side_map = self.mod._classify_sides(bc)
        self.assertEqual(sides, frozenset())
        self.assertEqual(side_map, {0: self.mod.KINECT_SLOT})
        self.assertTrue(self.mod._kinect_slot_face_fresh(bc, side_map))

    def test_webcams_beside_the_kinect_keep_their_sides(self):
        now = time.time()
        bc = self._bc([dict(_KINECT, index=1),
                       {"index": 0, "label": "Right webcam", "look_x": 0.85}],
                      {0: now, 1: now})
        sides, side_map = self.mod._classify_sides(bc)
        self.assertEqual(sides, frozenset({"right"}))
        self.assertEqual(side_map[1], self.mod.KINECT_SLOT)

    def test_a_stale_kinect_face_is_not_fresh(self):
        bc = self._bc([dict(_KINECT, index=0)],
                      {0: time.time() - self.mod.FACE_FRESH_SECONDS - 5})
        _, side_map = self.mod._classify_sides(bc)
        self.assertFalse(self.mod._kinect_slot_face_fresh(bc, side_map))
        self.assertFalse(self.mod._kinect_slot_face_fresh(bc, {}))
        self.assertFalse(self.mod._kinect_slot_face_fresh(None, None))

    def test_junk_entries_are_skipped(self):
        bc = self._bc(["junk", {"label": "no index"},
                       {"index": 2, "look_x": 0.9}], {})
        _, side_map = self.mod._classify_sides(bc)
        self.assertEqual(side_map, {2: "right"})

    def test_the_poller_says_visible_and_monitor_not_known(self):
        bc = self._bc([dict(_KINECT, index=0)], {0: time.time()})
        bc._camera_state_lock = threading.Lock()
        with mock.patch.object(self.mod, "_read_kinect_presence",
                               return_value=None), \
             mock.patch.object(self.mod, "_apply_greet_new_people"), \
             mock.patch.object(self.mod, "_kinect_gaze_monitor",
                               return_value=None):
            for _ in range(self.mod.HYSTERESIS_SAMPLES):
                self.mod._poll_once(bc)
        self.assertTrue(self.mod._state["face_visible"])
        self.assertIsNone(self.mod._state["current_monitor"])
        self.assertNotIn("left", self.mod._pending_monitor)
        self.assertNotIn("away", self.mod._pending_monitor)

    def test_nobody_seen_is_still_away(self):
        bc = self._bc([dict(_KINECT, index=0)], {})
        with mock.patch.object(self.mod, "_read_kinect_presence",
                               return_value=None), \
             mock.patch.object(self.mod, "_apply_greet_new_people"), \
             mock.patch.object(self.mod, "_kinect_gaze_monitor",
                               return_value=None):
            for _ in range(self.mod.HYSTERESIS_SAMPLES):
                self.mod._poll_once(bc)
        self.assertFalse(self.mod._state["face_visible"])
        self.assertEqual(self.mod._state["current_monitor"], "away")


if __name__ == "__main__":
    unittest.main()
