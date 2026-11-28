"""v3.0.29: the self-diagnostic webcam probe on a Kinect-as-camera rig.

With the Kinect as the face camera (one {"type": "kinect"} CAMERAS slot) the
probe used to skip the slot entirely and then scan Media Foundation 0, 1, 2:
index 0 is the Kinect's own MF interface (refused by the gate while the
bridge streams, failing every read when it does not), and indices that are
not on the device list at all were opened anyway - each failed open counting
toward a false USB storm that then refused the Kinect bridge's own reopens.

Now:
  * a Kinect slot whose colour frames are fresh is VERIFIED BY TELEMETRY (the
    producer reads it, exactly like a fresh webcam), opening nothing;
  * the scan covers only the indices the device list has, and never opens a
    "kinect" key or an unlistable "msmf-index:N" key;
  * a rig whose only listed camera is the Kinect reports UNVERIFIED, not
    "no webcam found".

The monolith is the producer-ownership suite's _FakeBC plus the two accessors
the scan reads (camera_gate_key_for_scan, _camera_backend.msmf_device_names).
No camera is opened: _open_probe_capture is a recording fake.
"""
from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated
from tests.skills import test_self_diagnostic_producer_ownership as _po

_KINECT_NAME = "Kinect V2 Video Sensor"
_KINECT_SLOT = {"index": 0, "type": "kinect",
                "label": "Kinect (under the middle monitor)",
                "primary": True, "look_x": 0.5, "look_y": 0.5}


def _bc(names, *, kinect_age=None, cameras=None, key_fn=None):
    """A fake monolith whose Media Foundation list is ``names`` (None = the
    enumeration is unavailable) and whose Kinect slot last delivered a frame
    ``kinect_age`` seconds ago (None = never)."""
    cams = [dict(_KINECT_SLOT)] if cameras is None else cameras
    ages = {}
    for c in cams:
        if str(c.get("type") or "") == "kinect":
            ages[c["index"]] = kinect_age
    bc = _po._FakeBC(cameras=cams, frame_ages=ages)
    bc._camera_backend = types.SimpleNamespace(
        msmf_device_names=lambda now=None, force=False: (
            None if names is None else tuple(names)))

    def _key(idx, backend):
        if backend != "msmf":
            return f"dshow:{idx}"
        if names is None or not (0 <= int(idx) < len(names)):
            return f"msmf-index:{idx}"
        full = str(names[int(idx)]).lower()
        return "kinect" if "kinect" in full else "msmf:" + full
    bc.camera_gate_key_for_scan = key_fn or _key
    return bc


class KinectSlotSelfDiagnosticTests(unittest.TestCase):

    def setUp(self):
        self.mod, _ = load_skill_isolated("self_diagnostic", register=False)
        p = mock.patch.dict(sys.modules, {"cv2": _po._stub_cv2()})
        p.start()
        self.addCleanup(p.stop)
        self.backend = "msmf"
        p2 = mock.patch("core.camera_backend.configured_backend",
                        side_effect=lambda: self.backend)
        p2.start()
        self.addCleanup(p2.stop)
        p3 = mock.patch("core.camera_backend.msmf_index_for_name",
                        side_effect=lambda n, now=None:
                        _po._MSMF_FOR_NAME.get((n or "").strip().lower()))
        p3.start()
        self.addCleanup(p3.stop)
        for name, val in (("_windows_camera_pnp_devices", None),
                          ("_windows_camera_hardware_count", None),
                          ("_camera_lock_suspects", [])):
            p = mock.patch.object(self.mod, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def _install(self, bc):
        p = mock.patch.dict(sys.modules, {"bobert_companion": bc})
        p.start()
        self.addCleanup(p.stop)

    def _run(self, answers=()):
        opened = []

        def fake_open(idx, backend, require_frame=0.0):
            opened.append(idx)
            return _po._Cap() if idx in answers else None
        with mock.patch.object(self.mod, "_open_probe_capture", fake_open):
            res = self.mod._probe_webcam()
        return res, opened

    # ── verified by telemetry ───────────────────────────────────────────
    def test_fresh_kinect_colour_frames_pass_with_no_device_io(self):
        self._install(_bc([_KINECT_NAME], kinect_age=0.4))
        res, opened = self._run(answers=(0, 1, 2))
        self.assertTrue(res["ok"], res.get("error"))
        self.assertTrue(res["tested"])
        self.assertEqual(opened, [])
        d = res["details"]
        self.assertIn("Kinect", d["verified_via"])
        self.assertIs(d["device_opened"], False)
        self.assertIsNone(d["index"])
        self.assertEqual(d["config_index"], 0)

    def test_the_ten_second_rule_applies_to_the_kinect_too(self):
        self._install(_bc([_KINECT_NAME],
                          kinect_age=self.mod._PRODUCER_FRAME_FRESH_S + 5))
        res, opened = self._run()
        self.assertNotIn("verified_via", res["details"])

    # ── the Kinect-only rig with a quiet Kinect ─────────────────────────
    def test_kinect_only_and_stale_is_unverified_and_opens_nothing(self):
        self._install(_bc([_KINECT_NAME], kinect_age=120.0))
        res, opened = self._run(answers=(0,))
        self.assertEqual(opened, [], "the scan opened the Kinect's MF interface")
        self.assertFalse(res["ok"])
        self.assertFalse(res["tested"], res)
        d = res["details"]
        self.assertEqual(d["unverified_short_cause"],
                         self.mod._UNVERIFIED_SHORT_CAUSES["camera_kinect"])
        self.assertEqual(d["not_scanned"], {"0": "the Kinect (its bridge owns it)"})
        self.assertEqual(d["scan_indices"], [0])

    def test_a_kinect_that_never_delivered_is_unverified_too(self):
        self._install(_bc([_KINECT_NAME], kinect_age=None))
        res, opened = self._run()
        self.assertEqual(opened, [])
        self.assertFalse(res["tested"], res)

    # ── the scan follows the device list ────────────────────────────────
    def test_the_scan_opens_only_listed_non_kinect_indices(self):
        """The plugged-in, unowned webcam beside the Kinect: MF index 1."""
        self._install(_bc([_KINECT_NAME, "USB 2.0 Camera"], kinect_age=120.0))
        res, opened = self._run(answers=(1,))
        self.assertEqual(opened, [1])
        self.assertEqual(res["details"]["scan_indices"], [0, 1])
        self.assertEqual(res["details"]["index"], 1)
        self.assertTrue(res["ok"], res.get("error"))

    def test_an_index_off_the_list_is_never_opened(self):
        # The list has one webcam; index 2 used to be opened anyway.
        self._install(_bc(["USB 2.0 Camera"], kinect_age=None,
                          cameras=[]))
        res, opened = self._run()
        self.assertEqual(opened, [0])
        self.assertEqual(res["details"]["scan_indices"], [0])

    def test_an_empty_device_list_scans_nothing(self):
        self._install(_bc([], kinect_age=None, cameras=[]))
        res, opened = self._run(answers=(0, 1, 2))
        self.assertEqual(opened, [])
        self.assertEqual(res["details"]["scan_indices"], [])
        self.assertEqual(res["details"]["scan_note"],
                         "Media Foundation lists no camera")

    def test_an_unlistable_msmf_index_key_is_skipped(self):
        """A key the monolith could not name ("msmf-index:N") is not opened,
        whatever the scan list says."""
        names = ["USB 2.0 Camera", "Other Cam"]

        def _key(idx, backend):
            return "msmf:usb 2.0 camera" if idx == 0 else f"msmf-index:{idx}"
        self._install(_bc(names, cameras=[], key_fn=_key))
        res, opened = self._run()
        self.assertEqual(opened, [0])
        self.assertEqual(res["details"]["not_scanned"],
                         {"1": "not on the device list"})

    def test_no_device_list_keeps_the_legacy_scan(self):
        self._install(_bc(None, cameras=[],
                          key_fn=lambda idx, backend: f"msmf:synth-{idx}"))
        res, opened = self._run()
        self.assertEqual(opened, [0, 1, 2])
        self.assertEqual(res["details"]["scan_note"],
                         "Media Foundation device list unavailable")

    def test_no_device_list_with_real_keys_is_unverified_not_a_failure(self):
        """Fixer (safety review): with the list unavailable the REAL
        camera_gate_key_for_scan answers "msmf-index:N" for every index, so
        all three are skipped. That tested nothing; it used to come back as
        ok=False, tested=True, open_failed "... driver issue" - a false
        repair task for working webcams. Now UNVERIFIED, opening nothing."""
        self._install(_bc(None, cameras=[]))      # the default, real-shaped keys
        res, opened = self._run(answers=(0, 1, 2))
        self.assertEqual(opened, [], "nothing may be opened on a guess")
        self.assertFalse(res["ok"])
        self.assertFalse(res["tested"], res)
        d = res["details"]
        self.assertNotEqual(d.get("failure_mode"), "open_failed")
        self.assertEqual(d["unverified_short_cause"],
                         self.mod._UNVERIFIED_SHORT_CAUSES["camera_list"])
        self.assertEqual(d["scan_note"], "Media Foundation device list unavailable")
        self.assertEqual(set(d["not_scanned"]), {"0", "1", "2"})

    def test_the_list_flipping_between_the_scan_and_the_keys_is_unverified(self):
        """Round 2: _scan_indices read a list (two names, scan_note '') but the
        key function's read of the same TTL-cached list came back None, so
        every index got an "msmf-index:N" key. Nothing was tested: UNVERIFIED,
        never ok=False open_failed ("driver issue")."""
        self._install(_bc(["USB 2.0 Camera", "Other Cam"], cameras=[],
                          key_fn=lambda idx, backend: f"msmf-index:{idx}"))
        res, opened = self._run(answers=(0, 1))
        self.assertEqual(opened, [], "nothing may be opened on a guess")
        self.assertFalse(res["ok"])
        self.assertFalse(res["tested"], res)
        d = res["details"]
        self.assertNotIn("scan_note", d)              # the scan HAD a list
        self.assertEqual(d["scan_indices"], [0, 1])
        self.assertNotEqual(d.get("failure_mode"), "open_failed")
        self.assertNotIn("driver", str(res.get("error") or "").lower())
        self.assertEqual(d["unverified_short_cause"],
                         self.mod._UNVERIFIED_SHORT_CAUSES["camera_list"])

    def test_a_listed_rig_with_one_unnamed_index_still_scans_the_rest(self):
        """The UNVERIFIED rung is only for 'nothing could be named'."""
        names = ["USB 2.0 Camera", "Other Cam"]

        def _key(idx, backend):
            return "msmf:usb 2.0 camera" if idx == 0 else f"msmf-index:{idx}"
        self._install(_bc(names, cameras=[], key_fn=_key))
        res, opened = self._run(answers=())
        self.assertEqual(opened, [0])
        self.assertTrue(res["tested"], res)       # index 0 really was tried

    def test_only_unnamed_left(self):
        f = self.mod._only_unnamed_left
        on = self.mod._NOT_ON_LIST
        self.assertTrue(f((0, 1, 2), {0: on, 1: on, 2: on}))
        self.assertFalse(f((0, 1), {0: on}))
        self.assertFalse(f((0,), {0: "the Kinect (its bridge owns it)"}))
        self.assertFalse(f((), {}))

    def test_the_list_short_cause_is_marker_free_words(self):
        cause = self.mod._UNVERIFIED_SHORT_CAUSES["camera_list"]
        self.assertNotIn("'", cause)
        self.assertNotRegex(cause, r"\d")

    def test_directshow_keeps_the_legacy_scan_but_never_the_kinect(self):
        self.backend = "dshow"

        def _key(idx, backend):
            return "kinect" if idx == 1 else f"dshow:{idx}"
        self._install(_bc([_KINECT_NAME, "x", "y", "z"], cameras=[],
                          key_fn=_key))
        res, opened = self._run()
        self.assertEqual(opened, [0, 2])
        self.assertEqual(res["details"]["scan_indices"], [0, 1, 2])

    def test_a_long_device_list_is_capped(self):
        names = [f"Cam {i}" for i in range(20)]
        self._install(_bc(names, cameras=[]))
        res, opened = self._run()
        self.assertEqual(len(opened), self.mod._SCAN_MAX)

    # ── pure helpers ────────────────────────────────────────────────────
    def test_scan_indices_without_a_monolith_is_legacy(self):
        p = mock.patch.dict(sys.modules)
        p.start()
        self.addCleanup(p.stop)
        sys.modules.pop("bobert_companion", None)
        self.assertEqual(self.mod._scan_indices("msmf"),
                         ((0, 1, 2), "Media Foundation device list unavailable"))
        self.assertEqual(self.mod._scan_indices("dshow"), ((0, 1, 2), ""))

    def test_the_kinect_short_cause_is_marker_free_words(self):
        cause = self.mod._UNVERIFIED_SHORT_CAUSES["camera_kinect"]
        self.assertNotIn("'", cause)
        self.assertNotRegex(cause, r"\d")

    def test_only_the_kinect_left(self):
        f = self.mod._only_the_kinect_left
        self.assertTrue(f((0,), {0: "the Kinect (its bridge owns it)"}))
        self.assertTrue(f((0, 1), {0: "the Kinect (its bridge owns it)",
                                   1: "not on the device list"}))
        self.assertFalse(f((0, 1), {0: "the Kinect (its bridge owns it)"}))
        self.assertFalse(f((), {}))
        self.assertFalse(f((0,), {0: "not on the device list"}))


if __name__ == "__main__":
    unittest.main()
