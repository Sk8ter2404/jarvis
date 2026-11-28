"""v3.0.29: the hand mouse follows the camera, and two new engage knobs.

  * HAND_MOUSE_MIN_SCORE / HAND_MOUSE_MIN_HAND_SIZE default to None = the
    CAMERA's limits (tools/handtrack_gestures.CAMERA_LIMITS): webcam 0.80 /
    0.10 (the old defaults, unchanged), Kinect 0.70 / 0.06. The camera comes
    from each "hands" message's new "camera" key (tools/hand_tracker_service
    hands_message), before that from Params.from_config(camera=...), which the
    skill fills from core/hand_tracker_launcher.camera_kind().
  * A saved float for those None-default keys reaches the runtime as a float
    (the int|None loader rung used to turn 0.70 into 0).
  * HAND_MOUSE_SIDE ("any" | "Right" | "Left") limits who may ENGAGE.
  * HAND_MOUSE_ENGAGE_HOLD_S is Params.engage_pinch_s (0.30 = as before).

FAKES ONLY: FakeMouse / FakeWin from the existing hand-mouse tests; no real
cursor, window, camera or tracker.
"""
import json
import os
import re
import sys
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402
from core import hand_mouse as hm  # noqa: E402
from core import hand_two_hand as h2  # noqa: E402
from tools import handtrack_gestures as hg  # noqa: E402
from tools import hand_tracker_service as svc  # noqa: E402
from tests.test_hand_mouse import FakeMouse, hand, ht  # noqa: E402
from tests.test_hand_two_hand import FakeWin  # noqa: E402

_SRC = os.path.join(_ROOT, "core", "config.py")


def unset(name, default=None):
    """A config getter with nothing saved (every key at its shipped default)."""
    return getattr(config, name, default) if name not in (
        "HAND_MOUSE_MIN_SCORE", "HAND_MOUSE_MIN_HAND_SIZE") else None


def getter(**vals):
    return lambda n, d=None: vals.get(n, d)


def _apply(data: dict) -> None:
    m = mock.mock_open(read_data=json.dumps(data))
    with mock.patch("core.config.os.path.exists", return_value=True), \
         mock.patch("core.config.open", m, create=True), \
         mock.patch("core.config._migrate_stale_default_overrides", lambda *a: None):
        config._apply_user_settings()


def khand(size=None, **kw):
    """hand() with an explicit tracker "size" (hand size / frame height)."""
    h = hand(**kw)
    if size is not None:
        h["size"] = size
    return h


def kmsg(*hands, camera=None):
    m = {"type": "hands", "hands": list(hands)}
    if camera:
        m["camera"] = camera
    return m


# ── config ────────────────────────────────────────────────────────────────
class ConfigTests(unittest.TestCase):
    KEYS = ("HAND_MOUSE_MIN_SCORE", "HAND_MOUSE_MIN_HAND_SIZE", "HAND_MOUSE_SIDE",
            "HAND_MOUSE_ENGAGE_HOLD_S")

    def setUp(self):
        orig = {k: getattr(config, k) for k in self.KEYS}
        self.addCleanup(lambda: [setattr(config, k, v) for k, v in orig.items()])

    def test_shipped_defaults(self):
        self.assertIsNone(config.HAND_MOUSE_MIN_SCORE)
        self.assertIsNone(config.HAND_MOUSE_MIN_HAND_SIZE)
        self.assertEqual(config.HAND_MOUSE_SIDE, "any")
        self.assertEqual(config.HAND_MOUSE_ENGAGE_HOLD_S, 0.30)
        self.assertEqual(config.HAND_MOUSE_ENGAGE_HOLD_S, hm.Params().engage_pinch_s)

    def test_defined_before_the_boot_loader_call(self):
        with open(_SRC, encoding="utf-8") as f:
            src = f.read()
        call = re.search(r"^_apply_user_settings\(\)\s*$", src, re.M).start()
        for key in self.KEYS + ("HAND_TRACK_STALE_S", "_FLOAT_OR_NONE_KEYS"):
            m = re.search(rf"^{key}\s*=", src, re.M)
            self.assertIsNotNone(m, key)
            self.assertLess(m.start(), call, key)

    def test_a_saved_float_limit_stays_a_float(self):
        # The live desktop saves 0.06 / 0.70; the int|None rung made them 0.
        _apply({"HAND_MOUSE_MIN_SCORE": 0.70, "HAND_MOUSE_MIN_HAND_SIZE": 0.06})
        self.assertEqual(config.HAND_MOUSE_MIN_SCORE, 0.70)
        self.assertEqual(config.HAND_MOUSE_MIN_HAND_SIZE, 0.06)
        self.assertIsInstance(config.HAND_MOUSE_MIN_SCORE, float)
        p = hm.Params.from_config(lambda n, d=None: getattr(config, n, d))
        self.assertEqual((p.min_score_on, p.min_size_on), (0.70, 0.06))
        self.assertFalse(p.auto_score or p.auto_size)

    def test_null_blank_and_junk(self):
        config.HAND_MOUSE_MIN_SCORE = 0.9
        _apply({"HAND_MOUSE_MIN_SCORE": None})
        self.assertIsNone(config.HAND_MOUSE_MIN_SCORE)
        config.HAND_MOUSE_MIN_HAND_SIZE = 0.08
        _apply({"HAND_MOUSE_MIN_HAND_SIZE": "  "})
        self.assertIsNone(config.HAND_MOUSE_MIN_HAND_SIZE)
        _apply({"HAND_MOUSE_MIN_SCORE": "abc", "HAND_MOUSE_MIN_HAND_SIZE": True})
        self.assertIsNone(config.HAND_MOUSE_MIN_SCORE)       # junk: left alone
        self.assertIsNone(config.HAND_MOUSE_MIN_HAND_SIZE)   # a bool is no limit
        _apply({"HAND_MOUSE_MIN_SCORE": "0.75"})
        self.assertEqual(config.HAND_MOUSE_MIN_SCORE, 0.75)

    def test_side_and_hold_apply(self):
        _apply({"HAND_MOUSE_SIDE": "Right", "HAND_MOUSE_ENGAGE_HOLD_S": 0.5})
        self.assertEqual(config.HAND_MOUSE_SIDE, "Right")
        self.assertEqual(config.HAND_MOUSE_ENGAGE_HOLD_S, 0.5)

    def test_settings_window_no_longer_says_applies_at_once(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "jarvis_settings_window_v3029_hm",
            os.path.join(_ROOT, "tools", "settings_window.py"))
        sw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sw)
        help_text = sw.SCHEMA["HAND_TRACK_CAMERA"]["help"]
        self.assertNotIn("Applies at once", help_text)
        self.assertIn("next start", help_text)

    def test_int_none_knobs_unchanged(self):
        orig = config.MICROPHONE_INDEX
        self.addCleanup(setattr, config, "MICROPHONE_INDEX", orig)
        config.MICROPHONE_INDEX = None
        _apply({"MICROPHONE_INDEX": 2.0})
        self.assertEqual(config.MICROPHONE_INDEX, 2)
        self.assertIsInstance(config.MICROPHONE_INDEX, int)


# ── the limits table ──────────────────────────────────────────────────────
class LimitsTests(unittest.TestCase):
    def test_same_table_as_the_gesture_engine(self):
        for kind in ("webcam", "kinect", "something", ""):
            self.assertEqual(hm.camera_limits(kind), hg.camera_limits(kind))

    def test_fallback_copy_matches(self):
        self.assertEqual(hm._FALLBACK_LIMITS, hg.CAMERA_LIMITS)
        with mock.patch.dict(sys.modules, {"tools.handtrack_gestures": None}):
            self.assertEqual(hm.camera_limits("kinect"), hg.CAMERA_LIMITS["kinect"])
            self.assertEqual(hm.camera_limits("x"), hg.CAMERA_LIMITS["webcam"])

    def test_unset_on_a_webcam_is_exactly_the_old_defaults(self):
        p = hm.Params.from_config(unset, camera="webcam")
        d = hm.Params()
        self.assertTrue(p.auto_score and p.auto_size)
        self.assertEqual((p.min_score_on, p.min_score_off, p.min_size_on, p.min_size_off),
                         (d.min_score_on, d.min_score_off, d.min_size_on, d.min_size_off))
        self.assertEqual(p.engage_pinch_s, d.engage_pinch_s)
        self.assertEqual(p.side, "")
        # no camera given = the webcam
        q = hm.Params.from_config(unset)
        self.assertEqual((q.camera, q.min_size_on), ("webcam", 0.10))

    def test_unset_on_the_kinect(self):
        p = hm.Params.from_config(unset, camera="kinect")
        self.assertEqual((p.min_score_on, p.min_score_off, p.min_size_on, p.min_size_off),
                         (0.70, 0.55, 0.06, 0.045))
        self.assertEqual(p.camera, "kinect")

    def test_a_set_limit_wins_for_every_camera(self):
        p = hm.Params.from_config(getter(HAND_MOUSE_MIN_SCORE=0.9,
                                         HAND_MOUSE_MIN_HAND_SIZE=0.08), camera="kinect")
        self.assertEqual((p.min_score_on, p.min_size_on), (0.9, 0.08))
        self.assertAlmostEqual(p.min_size_off, 0.06)          # 3/4, as before
        self.assertFalse(p.use_camera("webcam"))
        self.assertEqual((p.min_score_on, p.min_size_on), (0.9, 0.08))

    def test_one_set_one_unset(self):
        p = hm.Params.from_config(getter(HAND_MOUSE_MIN_HAND_SIZE=0.05), camera="webcam")
        self.assertEqual((p.min_score_on, p.min_size_on), (0.80, 0.05))
        self.assertTrue(p.use_camera("kinect"))
        self.assertEqual((p.min_score_on, p.min_size_on), (0.70, 0.05))

    def test_use_camera_reports_changes_only(self):
        p = hm.Params.from_config(unset, camera="webcam")
        self.assertFalse(p.use_camera("webcam"))
        self.assertFalse(p.use_camera(""))
        self.assertFalse(p.use_camera(None))
        self.assertTrue(p.use_camera("KINECT"))
        self.assertFalse(p.use_camera("kinect"))
        self.assertTrue(p.use_camera("usb thing"))             # = the webcam
        self.assertEqual(p.camera, "webcam")
        self.assertIn("kinect", hm.Params.from_config(unset, camera="kinect").limits_text())

    def test_a_plain_params_never_follows(self):
        p = hm.Params()
        self.assertFalse(p.use_camera("kinect"))
        self.assertEqual((p.min_score_on, p.min_size_on), (0.80, 0.10))


# ── the state machine follows the camera each message names ──────────────
class Rig:
    def __init__(self, params, fps=15.0):
        self.out = FakeMouse()
        self.logs = []
        self.m = hm.HandMouse(self.out, params=params, log=self.logs.append)
        self.m.set_enabled(True)
        self.fps, self.t = fps, 1000.0

    def run(self, secs, camera=None, **kw):
        for _ in range(max(1, round(secs * self.fps))):
            self.t += 1.0 / self.fps
            self.m.on_hands(kmsg(khand(**kw), camera=camera), self.t)

    def hold(self, side="Right"):
        return self.m.on_gesture({"type": "gesture", "name": "pinch_hold",
                                  "side": side, "pos": [0.5, 0.45]}, self.t)


class CameraFollowTests(unittest.TestCase):
    # A Kinect hand at desk distance: ~0.07 of the frame height, score 0.75.
    KHAND = dict(state="pinch", size=0.07, score=0.75)

    def test_a_kinect_sized_hand_engages_on_kinect_frames(self):
        r = Rig(hm.Params.from_config(unset, camera="webcam"))
        r.run(0.65, camera="kinect", **self.KHAND)
        self.assertEqual(r.hold(), "engaged")
        self.assertEqual(r.m.p.camera, "kinect")
        self.assertEqual(sum("limits now for the kinect" in s for s in r.logs), 1)

    def test_the_same_hand_is_refused_on_webcam_frames(self):
        r = Rig(hm.Params.from_config(unset, camera="kinect"))
        r.run(0.65, camera="webcam", **self.KHAND)
        self.assertIn("too small", r.hold())

    def test_no_camera_key_keeps_the_starting_camera(self):
        r = Rig(hm.Params.from_config(unset, camera="kinect"))
        r.run(0.65, **self.KHAND)                     # an older tracker: no key
        self.assertEqual(r.hold(), "engaged")
        self.assertEqual(r.logs[:1], ["engaged (Right hand) - release the pinch, then move"])

    def test_set_limits_ignore_the_camera(self):
        r = Rig(hm.Params.from_config(getter(HAND_MOUSE_MIN_SCORE=0.80,
                                             HAND_MOUSE_MIN_HAND_SIZE=0.10)))
        r.run(0.65, camera="kinect", **self.KHAND)
        self.assertIn("too small", r.hold())
        self.assertFalse(any("limits now" in s for s in r.logs))

    def test_a_phantom_hand_is_still_refused_on_the_kinect(self):
        r = Rig(hm.Params.from_config(unset, camera="kinect"))
        r.run(0.65, camera="kinect", state="pinch", size=0.03, score=0.99)
        self.assertIn("too small", r.hold())

    def test_two_hand_grab_follows_the_camera_too(self):
        t = [100.0]
        g = h2.TwoHandGrab(FakeWin(lambda: t[0]),
                           params=hm.Params.from_config(unset, camera="webcam"),
                           log=lambda s: None)
        g.on_hands(kmsg(hand(side="Left", state="fist", pt=(0.4, 0.45), hid=1),
                        camera="kinect"), t[0])
        self.assertEqual((g.p.camera, g.p.min_size_off), ("kinect", 0.045))
        g.on_hands(kmsg(camera="webcam"), t[0] + 0.1)
        self.assertEqual((g.p.camera, g.p.min_size_off), ("webcam", 0.075))


# ── HAND_MOUSE_SIDE / HAND_MOUSE_ENGAGE_HOLD_S ────────────────────────────
class SideAndHoldTests(unittest.TestCase):
    def test_side_setting_parse(self):
        for v, want in (("any", ""), ("Right", "Right"), ("right", "Right"),
                        (" LEFT ", "Left"), ("both", ""), (None, ""), (3, "")):
            self.assertEqual(hm.side_setting(v), want, v)
        self.assertEqual(hm.Params.from_config(getter(HAND_MOUSE_SIDE="right")).side,
                         "Right")

    def test_right_only_refuses_the_left_hand(self):
        p = hm.Params.from_config(getter(HAND_MOUSE_SIDE="Right"))
        r = Rig(p)
        r.run(0.65, side="Left", state="pinch")
        self.assertEqual(r.hold("Left"), "ignored: not the right hand")
        self.assertEqual(r.m.phase, hm.IDLE)
        r2 = Rig(hm.Params.from_config(getter(HAND_MOUSE_SIDE="Right")))
        r2.run(0.65, side="Right", state="pinch")
        self.assertEqual(r2.hold("Right"), "engaged")

    def test_any_takes_either_hand(self):
        r = Rig(hm.Params.from_config(getter(HAND_MOUSE_SIDE="any")))
        r.run(0.65, side="Left", state="pinch")
        self.assertEqual(r.hold("Left"), "engaged")

    def test_engage_hold(self):
        self.assertEqual(hm.Params.from_config(getter()).engage_pinch_s, 0.30)
        slow = Rig(hm.Params.from_config(getter(HAND_MOUSE_ENGAGE_HOLD_S=1.0)))
        slow.run(0.65, state="pinch")
        self.assertEqual(slow.hold(), "ignored: pinch not held long enough")
        slow.run(0.5, state="pinch")
        self.assertEqual(slow.hold(), "engaged")
        quick = Rig(hm.Params.from_config(getter(HAND_MOUSE_ENGAGE_HOLD_S=0.0)))
        quick.run(0.45, state="pinch")                 # settled, pinch confirmed
        self.assertEqual(quick.hold(), "engaged")
        bad = hm.Params.from_config(getter(HAND_MOUSE_ENGAGE_HOLD_S=-1))
        self.assertEqual(bad.engage_pinch_s, 0.30)


# ── wiring: the skill and the tracker ─────────────────────────────────────
class WiringTests(unittest.TestCase):
    def setUp(self):
        ht.set_mouse_output_factory(FakeMouse)          # NEVER the real Windows layer
        self.addCleanup(ht.set_mouse_output_factory, None)

    def test_the_skill_starts_on_the_launchers_camera(self):
        from core import hand_tracker_launcher as htl
        with mock.patch.object(htl, "camera_kind", lambda: "kinect"), \
                mock.patch.object(config, "HAND_MOUSE_MIN_SCORE", None), \
                mock.patch.object(config, "HAND_MOUSE_MIN_HAND_SIZE", None):
            m = ht._get_mouse()
        self.assertIsNotNone(m)
        self.assertEqual((m.p.camera, m.p.min_size_on, m.p.min_score_on),
                         ("kinect", 0.06, 0.70))

    def test_camera_kind_failure_means_webcam(self):
        from core import hand_tracker_launcher as htl

        def boom():
            raise RuntimeError("x")
        with mock.patch.object(htl, "camera_kind", boom):
            self.assertEqual(ht._camera_kind(), "webcam")

    def test_the_hands_message_names_its_camera(self):
        m = svc.hands_message(1, 2, 640, 360, [], camera="kinect")
        self.assertEqual(m["camera"], "kinect")
        self.assertNotIn("camera", svc.hands_message(1, 2, 640, 360, []))
        # "type" stays the first key: the skill's listener matches the text
        # prefix '{"type":"hands"' before parsing.
        self.assertTrue(json.dumps(m, separators=(",", ":")).startswith('{"type":"hands"'))

    def test_both_service_call_sites_pass_the_camera(self):
        with open(os.path.join(_ROOT, "tools", "hand_tracker_service.py"),
                  encoding="utf-8") as f:
            src = f.read()
        body = src[src.index("def hands_message("):]
        body = body[len("def hands_message("):]
        starts = [m.start() for m in re.finditer(r"hands_message\(", body)]
        self.assertGreaterEqual(len(starts), 2)
        for i in starts:
            self.assertIn("camera=self.camera", body[i:i + 160])


if __name__ == "__main__":
    unittest.main()
