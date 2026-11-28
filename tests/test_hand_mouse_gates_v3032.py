"""v3.0.32 hand-mouse INTENT GATES (core/hand_mouse.py G1-G6, the click arm,
T6 logging; core/config.py HAND_MOUSE_* gate keys).

Why: live on the Kinect (2026-11-27/28) the hand mouse engaged 44 times, ~35 of
them a hand resting on the REAL mouse (a still "pinch" at desk height), held
that "pinch" 3-48 s, scrolled within 1.5 s of engaging from a curled hand, and
never once let go for "you moved the mouse".

FAKES ONLY: every test drives a fake MouseOutput; the real cursor is never
touched. ClockMouse models GetLastInputInfo: its idle_s() counts from the
latest input of ANY kind - our own moves / clicks / wheel included, exactly as
Windows does - and injected_idle_s() from our own latest one.
"""
import os
import re
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402
from core import hand_mouse as hm  # noqa: E402
from tests.test_hand_mouse import FakeMouse, hand  # noqa: E402

LIVE_BOX = [0.25, 0.40, 0.75, 0.98]      # a generic Kinect-style box (desk band 0.72)


class ClockMouse(FakeMouse):
    """FakeMouse with an input clock: every injection is input at the rig's
    time; real() is a real key / click between two frames."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.last_input = -1e9           # any input, ours included (GetLastInputInfo)
        self.last_ours = None            # our own latest injection

    def _ours(self):
        self.last_input = self.last_ours = self.clock()

    def move(self, x, y):
        super().move(x, y)
        self._ours()

    def button(self, down):
        super().button(down)
        self._ours()

    def wheel(self, delta):
        super().wheel(delta)
        self._ours()

    def real(self, after=0.03):
        """A real key or click ``after`` s past the latest frame."""
        self.last_input = self.clock() + after

    def idle_s(self):
        return max(0.0, self.clock() - self.last_input)

    def injected_idle_s(self):
        return None if self.last_ours is None else max(0.0, self.clock() - self.last_ours)

    @property
    def wheels(self):
        return [e[1] for e in self.events if e[0] == "wheel"]


def gated(camera="webcam", **vals):
    """Params with every key unset (= the SHIPPED gates) except ``vals``."""
    return hm.Params.from_config(lambda k, d=None: vals.get(k), camera=camera)


class GRig:
    def __init__(self, params=None, fps=15.0, camera=None):
        self.t = 1000.0
        self.out = ClockMouse(lambda: self.t)
        self.logs = []
        self.cues = []
        self.m = hm.HandMouse(self.out, params=params or gated(),
                              cue=lambda k, r: self.cues.append((k, r)),
                              log=self.logs.append)
        self.m.set_enabled(True)
        self.fps = fps
        self.camera = camera

    def frame(self, **kw):
        self.t += 1.0 / self.fps
        msg = {"type": "hands", "hands": [hand(**kw)]}
        if self.camera:
            msg["camera"] = self.camera
        self.m.on_hands(msg, self.t)

    def run(self, secs, **kw):
        for _ in range(max(1, round(secs * self.fps))):
            self.frame(**kw)

    def run_until(self, cond, secs, **kw):
        for _ in range(max(1, round(secs * self.fps))):
            self.frame(**kw)
            if cond():
                return True
        return False

    def hold(self, side="Right", pt=(0.5, 0.45)):
        return self.m.on_gesture({"type": "gesture", "name": "pinch_hold",
                                  "side": side, "pos": list(pt), "value": 0.6}, self.t)

    def engage(self, pt=(0.5, 0.45), follow=0.25):
        self.run(0.65, state="pinch", pt=pt)
        r = self.hold(pt=pt)
        assert r == "engaged", r
        self.run(0.3, state="pinch", pt=pt)
        self.run(follow, state="unknown", pt=pt)
        assert self.m.phase == hm.ENGAGED, self.m.status()

    def gates(self):
        return [s for s in self.logs if s.startswith("gate:")]

    def to_scroll(self, pt=(0.5, 0.45)):
        """Engaged, followed past the scroll arm, then a still fist: SCROLL."""
        self.engage(pt=pt, follow=1.6)
        ok = self.run_until(lambda: self.m.sub == hm.SCROLL, 1.0, state="fist", pt=pt)
        assert ok, (self.m.status(), self.gates())


# ── config + Params ──────────────────────────────────────────────────────
class GateConfigTests(unittest.TestCase):
    def test_config_defaults_are_the_shipped_values(self):
        for key, attr, shipped in hm.GATE_KEYS:
            with self.subTest(key=key):
                self.assertTrue(hasattr(config, key), key)
                self.assertEqual(getattr(config, key), shipped)
                self.assertIs(type(getattr(config, key)), type(shipped))

    def test_a_plain_params_keeps_every_gate_off(self):
        p = hm.Params()
        self.assertFalse(p.yield_every_frame)
        self.assertEqual((p.real_input_pause_s, p.real_input_letgo_s), (0.0, 0))
        self.assertEqual(p.engage_release_max_s, 0.0)
        self.assertEqual(p.desk_band, "off")
        self.assertEqual((p.scroll_arm_s, p.scroll_still_hs, p.scroll_edge,
                          p.scroll_quiet_s), (0.0, 0.0, 0.0, 0.0))
        self.assertFalse(p.scroll_not_from_pinch)
        self.assertEqual(p.scroll_hold_s, 0.20)
        self.assertIsNone(p.input_quiet_kinect_s)
        self.assertEqual((p.engage_retry_s, p.click_arm_s), (0.0, 0.0))
        self.assertFalse(p.episode_log)

    def test_from_config_unset_means_shipped(self):
        p = gated()
        for key, attr, shipped in hm.GATE_KEYS:
            self.assertEqual(getattr(p, attr), shipped, key)
        q = hm.Params.from_config(lambda k, d=None: getattr(config, k, d))
        self.assertEqual(q.engage_release_max_s, 1.5)
        self.assertEqual(q.desk_band, "log")

    def test_from_config_values_and_junk(self):
        p = gated(HAND_MOUSE_DESK_BAND=" ON ", HAND_MOUSE_ENGAGE_MAX_Y=0.7,
                  HAND_MOUSE_CLICK_ARM_S=0.0, HAND_MOUSE_YIELD_EVERY_FRAME=False,
                  HAND_MOUSE_REAL_INPUT_LETGO_S=0, HAND_MOUSE_SCROLL_HOLD_S="0.3")
        self.assertEqual(p.desk_band, "on")
        self.assertEqual(p.engage_max_y, 0.7)
        self.assertEqual(p.click_arm_s, 0.0)
        self.assertFalse(p.yield_every_frame)
        self.assertEqual(p.real_input_letgo_s, 0)
        self.assertEqual(p.scroll_hold_s, 0.3)
        bad = gated(HAND_MOUSE_DESK_BAND="maybe", HAND_MOUSE_ENGAGE_MAX_Y=1.5,
                    HAND_MOUSE_CLICK_ARM_S=-1, HAND_MOUSE_REAL_INPUT_LETGO_S=True,
                    HAND_MOUSE_SCROLL_ARM_S="abc", HAND_MOUSE_EPISODE_LOG="no")
        self.assertEqual(bad.desk_band, "log")
        self.assertIsNone(bad.engage_max_y)
        self.assertEqual(bad.click_arm_s, 0.5)
        self.assertEqual(bad.real_input_letgo_s, 3)
        self.assertEqual(bad.scroll_arm_s, 1.5)
        self.assertFalse(bad.episode_log)

    def test_saved_settings_load_with_their_types(self):
        import json
        from unittest import mock
        keys = ("HAND_MOUSE_ENGAGE_MAX_Y", "HAND_MOUSE_DESK_BAND",
                "HAND_MOUSE_REAL_INPUT_LETGO_S", "HAND_MOUSE_SCROLL_NOT_FROM_PINCH")
        orig = {k: getattr(config, k) for k in keys}
        self.addCleanup(lambda: [setattr(config, k, v) for k, v in orig.items()])
        data = {"HAND_MOUSE_ENGAGE_MAX_Y": 0.7, "HAND_MOUSE_DESK_BAND": "on",
                "HAND_MOUSE_REAL_INPUT_LETGO_S": 4, "HAND_MOUSE_SCROLL_NOT_FROM_PINCH": "false"}
        m = mock.mock_open(read_data=json.dumps(data))
        with mock.patch("core.config.os.path.exists", return_value=True), \
             mock.patch("core.config.open", m, create=True), \
             mock.patch("core.config._migrate_stale_default_overrides", lambda *a: None):
            config._apply_user_settings()
        self.assertEqual(config.HAND_MOUSE_ENGAGE_MAX_Y, 0.7)
        self.assertIsInstance(config.HAND_MOUSE_ENGAGE_MAX_Y, float)
        self.assertEqual(config.HAND_MOUSE_DESK_BAND, "on")
        self.assertEqual(config.HAND_MOUSE_REAL_INPUT_LETGO_S, 4)
        self.assertIs(config.HAND_MOUSE_SCROLL_NOT_FROM_PINCH, False)
        p = hm.Params.from_config(lambda k, d=None: getattr(config, k, d))
        self.assertEqual((p.engage_max_y, p.desk_band, p.real_input_letgo_s),
                         (0.7, "on", 4))

    def test_defined_before_the_boot_loader_call(self):
        with open(os.path.join(_ROOT, "core", "config.py"), encoding="utf-8") as f:
            src = f.read()
        call = re.search(r"^_apply_user_settings\(\)\s*$", src, re.M).start()
        for key, _a, _s in hm.GATE_KEYS:
            m = re.search(rf"^{key}\s*=", src, re.M)
            self.assertIsNotNone(m, key)
            self.assertLess(m.start(), call, key)
            self.assertIn(key, src[:m.start()], f"{key} is documented above its default")

    def test_documented_in_features(self):
        with open(os.path.join(_ROOT, "FEATURES.md"), encoding="utf-8") as f:
            doc = f.read()
        for key, _a, _s in hm.GATE_KEYS:
            self.assertIn(f"`{key}`", doc, key)

    def test_band_and_quiet_per_camera(self):
        k = gated(camera="kinect", HAND_MOUSE_BOX=LIVE_BOX)
        self.assertAlmostEqual(k.band_max_y(), 0.40 + 0.55 * 0.58)
        self.assertEqual(k.quiet_s(), 2.5)
        w = gated(camera="webcam", HAND_MOUSE_BOX=LIVE_BOX)
        self.assertIsNone(w.band_max_y())
        self.assertEqual(w.quiet_s(), 1.0)
        self.assertEqual(gated(camera="webcam", HAND_MOUSE_ENGAGE_MAX_Y=0.6).band_max_y(), 0.6)
        # an explicitly longer general quiet window still wins on the Kinect
        self.assertEqual(gated(camera="kinect", HAND_MOUSE_INPUT_QUIET_S=3.0).quiet_s(), 3.0)


# ── G2: a grip is not a gesture ──────────────────────────────────────────
class GripTests(unittest.TestCase):
    def test_a_1_6s_held_pinch_never_moves_the_cursor(self):
        r = GRig()
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(1.6, state="pinch")
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertIn("engage cancelled", r.m.last_reason)
        self.assertEqual(r.out.moves, [])
        self.assertEqual(r.out.buttons, [])
        self.assertEqual(r.m.status()["grips_cancelled"], 1)
        self.assertTrue(any("engage cancelled" in g for g in r.gates()), r.gates())
        # the same pinch, still held, cannot engage again
        r.run(1.0, state="pinch")
        self.assertEqual(r.hold(), "ignored: the cancelled pinch is still held")
        self.assertEqual(r.out.moves, [])
        # once it ends, a NEW pinch hold engages
        r.run(0.3, state="unknown")
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")

    def test_a_normal_release_still_follows(self):
        r = GRig()
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(1.0, state="pinch")
        r.run(0.3, state="unknown", pt=(0.6, 0.5))
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertTrue(r.out.moves)

    def test_off_in_a_plain_params(self):
        r = GRig(params=hm.Params())
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(3.0, state="pinch")
        self.assertEqual(r.m.phase, hm.ENGAGING)


# ── G1: the real mouse / keyboard while engaged ─────────────────────────
class RealMouseTests(unittest.TestCase):
    def test_moving_the_mouse_while_engaging_lets_go(self):
        r = GRig()
        r.out.pos = (700, 400)
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(0.3, state="pinch")
        self.assertEqual(r.m.phase, hm.ENGAGING)
        r.out.override = (760, 400)                  # +60 px by hand
        r.frame(state="pinch")
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "you moved the mouse")
        self.assertEqual(r.out.moves, [])
        self.assertEqual(r.m.status()["real_yields"], 1)

    def test_moving_the_mouse_while_scrolling_lets_go(self):
        r = GRig()
        r.to_scroll()
        pos = r.out.pos
        r.out.override = (pos[0] + 60, pos[1])
        n = len(r.out.wheels)
        r.run(0.5, state="fist", pt=(0.5, 0.6))
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "you moved the mouse")
        self.assertEqual(len(r.out.wheels), n)          # not one more wheel step

    def test_moving_the_mouse_with_the_hand_clamped_at_the_edge_lets_go(self):
        for params, lets_go in ((gated(), True), (hm.Params(), False)):
            r = GRig(params=params)
            r.engage()
            r.run(1.0, state="unknown", pt=(0.97, 0.45))  # clamped to the right edge
            x, y = r.out.pos
            self.assertGreaterEqual(x, 1919 - 8)      # pinned at the edge (dead zone)
            r.out.override = (x - 60, y)
            r.run(0.5, state="unknown", pt=(0.97, 0.45))
            self.assertEqual(r.m.phase == hm.IDLE, lets_go, params)

    def test_tick_checks_between_frames(self):
        r = GRig()
        r.engage()
        pos = r.out.pos
        r.out.override = (pos[0], pos[1] + 60)
        r.m.tick(r.t + 0.02)
        self.assertEqual(r.m.last_reason, "you moved the mouse")

    def test_a_small_nudge_is_not_a_yield(self):
        r = GRig()
        r.engage()
        pos = r.out.pos
        r.out.override = (pos[0] + 30, pos[1])
        r.run(0.3, state="unknown")
        self.assertEqual(r.m.phase, hm.ENGAGED)

    def test_our_own_moves_and_wheel_never_count_as_real_input(self):
        r = GRig()
        r.engage()
        for i in range(60):                          # 4 s of brisk following
            r.frame(state="unknown", pt=(0.3 + 0.006 * i, 0.45))
        self.assertEqual(r.m.phase, hm.ENGAGED)
        r.run(0.3, state="unknown", pt=(0.66, 0.45))
        ok = r.run_until(lambda: r.m.sub == hm.SCROLL, 1.0, state="fist", pt=(0.66, 0.45))
        self.assertTrue(ok, r.gates())
        for i in range(45):                          # 3 s of wheel every frame
            r.frame(state="fist", pt=(0.66, 0.45 + 0.005 * i))
        self.assertEqual(r.m.sub, hm.SCROLL)
        self.assertGreater(len(r.out.wheels), 10)
        self.assertFalse([g for g in r.gates() if "real input" in g], r.gates())

    def test_a_real_key_pauses_air_clicks_but_does_not_let_go(self):
        r = GRig()
        r.engage(follow=0.8)
        r.out.real()
        r.run(0.2, state="unknown")
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertTrue(any("paused" in g for g in r.gates()), r.gates())
        r.run(0.2, state="pinch")                    # a quick tap inside the pause
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, [])
        self.assertTrue(any("no click" in g for g in r.gates()), r.gates())
        r.run(0.8, state="unknown")                  # the pause has run out
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, ["down", "up"])

    def test_a_real_key_during_a_pinch_cancels_the_click(self):
        r = GRig()
        r.engage(follow=0.8)
        r.run(0.2, state="pinch")
        self.assertEqual(r.m.sub, hm.PENDING)
        r.out.real()
        r.run(0.6, state="pinch")                    # past the drag hold: no press either
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, [])

    def test_a_real_key_ends_a_scroll(self):
        r = GRig()
        r.to_scroll()
        r.out.real()
        r.frame(state="fist")
        self.assertEqual((r.m.phase, r.m.sub), (hm.ENGAGED, hm.FREE))
        n = len(r.out.wheels)
        r.run(1.0, state="fist", pt=(0.5, 0.6))       # still the same fist: no new scroll
        self.assertEqual(len(r.out.wheels), n)

    def test_real_input_that_keeps_up_lets_go(self):
        r = GRig()
        r.engage()
        for _ in range(2):
            r.out.real()
            r.run(1.0, state="unknown")
        self.assertEqual(r.m.phase, hm.ENGAGED)       # 2 seconds of it: still engaged
        r.out.real()
        r.run(0.2, state="unknown")
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "you are using the keyboard or mouse")

    def _burst(self, r, secs):
        """A real key (typing, or a key held with autorepeat) before every frame."""
        for _ in range(max(1, round(secs * r.fps))):
            r.out.real(after=0.5 / r.fps)
            r.frame(state="unknown")

    def test_a_short_burst_never_lets_go_wherever_it_starts(self):
        # v3.0.32 fix: the seconds used to be floored from the engage time, so a
        # ~1.1 s burst that straddled two second edges filled 3 of them and let
        # go. Whatever phase of the second it starts in, 1.5 s only pauses.
        for k in range(0, 25, 3):
            with self.subTest(start_frames=k):
                r = GRig(fps=25.0)
                r.engage()
                r.run(k / r.fps, state="unknown")
                self._burst(r, 1.5)
                self.assertEqual(r.m.phase, hm.ENGAGED, r.gates())
                self.assertTrue(any("paused" in g for g in r.gates()), r.gates())

    def test_a_quick_flurry_of_keys_does_not_let_go(self):
        r = GRig()
        r.engage()
        self._burst(r, 0.3)                          # 5 keys within 0.3 s
        self.assertEqual(r.m.phase, hm.ENGAGED, r.gates())

    def test_continuous_input_lets_go_after_2s(self):
        r = GRig(fps=25.0)
        r.engage()
        self._burst(r, 1.8)
        self.assertEqual(r.m.phase, hm.ENGAGED, r.gates())
        self._burst(r, 0.4)                          # ~2.2 s of it in all
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "you are using the keyboard or mouse")

    def _held_off_by_the_quiet_window(self, r):
        """Right after a let-go a new pinch hold is refused by the hand
        mouse's OWN quiet window (1 s on a webcam), then the retry engages."""
        t_letgo = r.t
        # GetLastInputInfo shows nothing recent (e.g. the cursor was moved by
        # something that is not input): only the quiet window holds it off.
        r.out.last_input = r.t - 10.0
        r.run(0.65, state="pinch")
        self.assertLess(r.t - t_letgo, 1.0)
        self.assertEqual(r.hold(), hm.HandMouse.QUIET_REFUSAL)
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertTrue(r.run_until(lambda: r.m.phase != hm.IDLE, 0.6, state="pinch"))
        self.assertGreaterEqual(r.t - t_letgo, 1.0)

    def test_no_engage_right_after_you_moved_the_mouse(self):
        r = GRig()
        r.engage()
        pos = r.out.pos
        r.out.override = (pos[0] + 60, pos[1])
        r.frame(state="unknown")
        self.assertEqual(r.m.last_reason, "you moved the mouse")
        self._held_off_by_the_quiet_window(r)

    def test_no_engage_right_after_the_real_input_let_go(self):
        r = GRig()
        r.engage()
        for _ in range(4):
            r.out.real()
            if r.run_until(lambda: r.m.phase == hm.IDLE, 1.0, state="unknown"):
                break
        self.assertEqual(r.m.last_reason, "you are using the keyboard or mouse")
        self._held_off_by_the_quiet_window(r)

    def test_keys_one_second_apart_let_go_at_the_third(self):
        # exact 1 s steps (frame times summed in floats) stay in their own second
        for fps in (10.0, 15.0, 20.0, 25.0, 30.0, 40.0):
            with self.subTest(fps=fps):
                r = GRig(fps=fps)
                r.engage()
                for _ in range(2):
                    r.out.real(after=0.5 / fps)
                    r.run(1.0, state="unknown")
                self.assertEqual(r.m.phase, hm.ENGAGED)
                r.out.real(after=0.5 / fps)
                r.frame(state="unknown")
                self.assertEqual(r.m.last_reason, "you are using the keyboard or mouse")

    def test_old_real_input_drops_out_of_the_window(self):
        # G1b counts real input only in the last real_input_window_s (5 s):
        # isolated keys 3 s apart over a long engagement never let go (each
        # key ages out before a third second can join it)...
        r = GRig()
        r.engage()
        for _ in range(5):
            r.out.real()
            r.run(3.0, state="unknown")
            self.assertEqual(r.m.phase, hm.ENGAGED, r.gates())
            self.assertLessEqual(len(r.m._real_marks), 2)
        self.assertFalse([g for g in r.gates() if "let go" in g], r.gates())
        # ...and the window is the configured one: keys 2 s apart (0 / 2 / 4 s)
        # let go on a 5 s window, not on a 3 s one
        for window, lets_go in ((5.0, True), (3.0, False)):
            with self.subTest(window=window):
                r = GRig(params=gated(HAND_MOUSE_REAL_INPUT_WINDOW_S=window))
                r.engage()
                for _ in range(2):
                    r.out.real()
                    r.run(2.0, state="unknown")
                r.out.real()
                r.run(0.2, state="unknown")
                self.assertEqual(r.m.phase == hm.IDLE, lets_go, r.gates())

    def test_a_re_engage_forgets_the_real_input_that_let_go(self):
        # _reset_run clears the real-input marks on every engage: one key
        # right after a re-engage that followed a real-input let-go only
        # pauses (the old marks are still inside the 5 s window)
        r = GRig()
        r.engage()
        t_first = r.t
        for _ in range(4):
            r.out.real()
            if r.run_until(lambda: r.m.phase == hm.IDLE, 1.0, state="unknown"):
                break
        self.assertEqual(r.m.last_reason, "you are using the keyboard or mouse")
        self._held_off_by_the_quiet_window(r)
        r.run(0.3, state="pinch")
        r.run(0.25, state="unknown")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.status())
        self.assertEqual(len(r.m._real_marks), 0)
        r.out.real()
        r.run(0.3, state="unknown")
        self.assertLess(r.t - t_first, 5.0)          # the old marks would still count
        self.assertEqual(r.m.phase, hm.ENGAGED, r.gates())
        self.assertEqual(len(r.m._real_marks), 1)
        self.assertTrue(any("paused" in g for g in r.gates()), r.gates())

    def test_a_pinch_held_past_the_pause_never_presses(self):
        # the pinch a real key landed in is SPENT: it never clicks or drags,
        # even once the pause has run out (also with a pause under one frame)
        for pause in (1.0, 0.05):
            with self.subTest(pause=pause):
                r = GRig(params=gated(HAND_MOUSE_REAL_INPUT_PAUSE_S=pause))
                r.engage(follow=0.8)
                r.run(0.2, state="pinch")
                self.assertEqual(r.m.sub, hm.PENDING)
                r.out.real()
                r.run(1.5, state="pinch")            # the pause has run out
                self.assertEqual(r.out.buttons, [])
                self.assertFalse(r.m.button_down())
                r.run(0.3, state="unknown")
                self.assertEqual(r.out.buttons, [])
                self.assertEqual(r.m.phase, hm.ENGAGED)

    def test_windows_mouse_stamps_its_own_input(self):
        # No OS call: WindowsMouse built without __init__, its ctypes handles faked.
        from types import SimpleNamespace
        from unittest import mock
        ticks = [5000]
        w = object.__new__(hm.WindowsMouse)
        w._ct = SimpleNamespace(windll=SimpleNamespace(
            kernel32=SimpleNamespace(GetTickCount=lambda: ticks[0])))
        w._user32 = mock.Mock()
        w._send = mock.Mock()
        w._inj_tick = None
        self.assertIsNone(w.injected_idle_s())
        w.move(10, 20)
        w._user32.SetCursorPos.assert_called_once_with(10, 20)
        ticks[0] = 5250
        self.assertAlmostEqual(w.injected_idle_s(), 0.25)
        w.button(True)
        self.assertEqual(w._send.call_args[0][0], hm.WindowsMouse._LEFTDOWN)
        self.assertEqual(w.injected_idle_s(), 0.0)
        ticks[0] = 5300
        w.button(False)
        self.assertEqual(w.injected_idle_s(), 0.0)
        ticks[0] = 5400
        self.assertAlmostEqual(w.injected_idle_s(), 0.1)
        w.wheel(-120)
        self.assertEqual(w._send.call_args[0], (hm.WindowsMouse._WHEEL, (-120) & 0xFFFFFFFF))
        self.assertEqual(w.injected_idle_s(), 0.0)
        # GetTickCount wraps at 2**32 ms (~49.7 days)
        w._inj_tick = 0xFFFFFF00
        ticks[0] = 0x100
        self.assertAlmostEqual(w.injected_idle_s(), 0.512)

    def test_input_before_the_engage_does_not_count(self):
        r = GRig()
        r.out.last_input = r.t - 3.0
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(0.3, state="pinch")                    # ENGAGING: nothing injected yet
        self.assertFalse([g for g in r.gates() if "real input" in g], r.gates())
        r.run(0.8, state="unknown")
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, ["down", "up"])


# ── G3: the desk band ────────────────────────────────────────────────────
class DeskBandTests(unittest.TestCase):
    def rig(self, **vals):
        return GRig(params=gated(camera="kinect", HAND_MOUSE_BOX=LIVE_BOX, **vals),
                    camera="kinect")

    def test_log_only_by_default(self):
        r = self.rig()
        r.run(0.65, state="pinch", pt=(0.67, 0.85))
        self.assertEqual(r.hold(pt=(0.67, 0.85)), "engaged")
        self.assertIn("gate: would refuse engage (desk band y 0.85 > 0.72; log only)", r.logs)

    def test_on_refuses_a_desk_height_pinch(self):
        r = self.rig(HAND_MOUSE_DESK_BAND="on")
        r.run(0.65, state="pinch", pt=(0.67, 0.85))
        self.assertEqual(r.hold(pt=(0.67, 0.85)), "ignored: hand at desk height")
        self.assertIn("gate: refused engage (desk band y 0.85 > 0.72)", r.logs)
        self.assertEqual(r.m.phase, hm.IDLE)
        r2 = self.rig(HAND_MOUSE_DESK_BAND="on")
        r2.run(0.65, state="pinch", pt=(0.5, 0.60))
        self.assertEqual(r2.hold(pt=(0.5, 0.60)), "engaged")

    def test_off_and_a_webcam_have_no_band(self):
        r = self.rig(HAND_MOUSE_DESK_BAND="off")
        r.run(0.65, state="pinch", pt=(0.67, 0.85))
        self.assertEqual(r.hold(pt=(0.67, 0.85)), "engaged")
        self.assertFalse(r.gates())
        w = GRig(params=gated(camera="webcam", HAND_MOUSE_BOX=LIVE_BOX,
                              HAND_MOUSE_DESK_BAND="on"))
        w.run(0.65, state="pinch", pt=(0.67, 0.85))
        self.assertEqual(w.hold(pt=(0.67, 0.85)), "engaged")

    def test_following_may_still_use_the_whole_box(self):
        r = self.rig(HAND_MOUSE_DESK_BAND="on")
        r.engage(pt=(0.5, 0.60))
        r.run(2.0, state="unknown", pt=(0.5, 0.995))   # below the box bottom (0.98)
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertGreaterEqual(r.out.pos[1], 1079 - 8)   # the screen's bottom row (dead zone)

    def test_no_scroll_start_at_desk_height_when_on(self):
        for band, scrolls in (("on", False), ("log", True)):
            r = self.rig(HAND_MOUSE_DESK_BAND=band)
            r.engage(pt=(0.5, 0.60), follow=1.6)
            r.run(0.3, state="unknown", pt=(0.5, 0.85))
            ok = r.run_until(lambda: r.m.sub == hm.SCROLL, 1.0, state="fist", pt=(0.5, 0.85))
            self.assertEqual(ok, scrolls, (band, r.gates()))
            self.assertTrue(any("desk band" in g for g in r.gates()), r.gates())


# ── G4: scroll only from a deliberate, settled fist ─────────────────────
class ScrollGuardTests(unittest.TestCase):
    def test_a_pinch_turning_into_a_fist_never_scrolls(self):
        r = GRig()
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")
        r.run(0.3, state="pinch")
        r.run(3.0, state="fist")                     # straight from the pinch, held long
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertNotEqual(r.m.sub, hm.SCROLL)
        self.assertEqual(r.out.wheels, [])
        self.assertEqual(r.m.scrolls, 0)
        self.assertTrue(any("straight from a pinch" in g for g in r.gates()), r.gates())
        r.run(0.3, state="unknown")                  # the hand opens once: re-armed
        self.assertTrue(r.run_until(lambda: r.m.sub == hm.SCROLL, 1.0, state="fist"))

    def test_the_pinch_to_fist_guard_can_be_turned_off(self):
        r = GRig(params=gated(HAND_MOUSE_SCROLL_NOT_FROM_PINCH=False))
        r.run(0.65, state="pinch")
        r.hold()
        r.run(0.3, state="pinch")
        r.run(3.0, state="fist")
        self.assertEqual(r.m.scrolls, 1)

    def test_no_scroll_in_the_first_1_5s(self):
        r = GRig()
        r.engage(follow=0.3)
        t_follow = r.m._follow_t
        ok = r.run_until(lambda: r.m.sub == hm.SCROLL, 3.0, state="fist")
        self.assertTrue(ok)
        self.assertGreaterEqual(r.t - t_follow, 1.5)
        self.assertTrue(any("arm 1.5s" in g for g in r.gates()), r.gates())

    def test_a_moving_fist_does_not_start_a_scroll(self):
        r = GRig()
        r.engage(follow=1.6)
        for i in range(30):                          # ~0.45 hand sizes per 0.4 s
            r.frame(state="fist", pt=(0.5, 0.40 + 0.012 * i))
        self.assertEqual(r.m.scrolls, 0)
        self.assertTrue(r.run_until(lambda: r.m.sub == hm.SCROLL, 1.0, state="fist",
                                    pt=(0.5, 0.76)))

    def test_the_hold_is_0_4s(self):
        r = GRig()
        r.engage(follow=1.6)
        r.run(0.3, state="fist")
        self.assertEqual(r.m.scrolls, 0)
        r.run(0.2, state="fist")
        self.assertEqual(r.m.scrolls, 1)

    def test_no_scroll_at_the_frame_edge(self):
        r = GRig()
        r.engage(follow=1.6)
        r.run(2.0, state="fist", pt=(0.5, 0.95))
        self.assertEqual(r.m.scrolls, 0)
        self.assertTrue(any("frame edge" in g for g in r.gates()), r.gates())

    def test_no_scroll_at_the_left_or_right_frame_edge(self):
        for x in (0.95, 0.04):
            with self.subTest(x=x):
                r = GRig()
                r.engage(follow=1.6)
                r.run(0.3, state="unknown", pt=(x, 0.5))
                r.run(2.0, state="fist", pt=(x, 0.5))
                self.assertEqual(r.m.scrolls, 0)
                self.assertTrue(any("frame edge x" in g for g in r.gates()), r.gates())
        r = GRig()                                   # the same fist off the edge scrolls
        r.engage(follow=1.6)
        r.run(0.3, state="unknown", pt=(0.85, 0.5))
        self.assertTrue(r.run_until(lambda: r.m.sub == hm.SCROLL, 2.0, state="fist",
                                    pt=(0.85, 0.5)))

    def test_no_scroll_right_after_real_input(self):
        r = GRig()
        r.engage(follow=1.6)
        r.out.real()
        r.run(0.3, state="unknown")
        r.run(1.0, state="fist")                     # 1.3 s after the key
        self.assertEqual(r.m.scrolls, 0)
        self.assertTrue(r.run_until(lambda: r.m.sub == hm.SCROLL, 1.5, state="fist"))


# ── G6: the Kinect quiet window and the retry of a refused pinch ────────
class RetryTests(unittest.TestCase):
    def test_a_pinch_held_through_the_quiet_window_engages_at_2_5s(self):
        r = GRig(params=gated(camera="kinect"), camera="kinect")
        r.run(0.5, state="unknown")
        r.out.last_input = r.t + 10 / r.fps - 2.0     # idle 2.0 s at the pinch hold (10 frames on)
        r.run(0.65, state="pinch")
        self.assertAlmostEqual(r.out.idle_s(), 2.0, places=6)
        self.assertEqual(r.hold(), "ignored: you are using the keyboard or mouse")
        self.assertTrue(any("refused engage (real input" in g for g in r.gates()))
        ok = r.run_until(lambda: r.m.phase != hm.IDLE, 0.6, state="pinch")
        self.assertTrue(ok)
        self.assertGreaterEqual(r.out.idle_s(), 2.5)
        self.assertLess(r.out.idle_s(), 2.5 + 1.0 / r.fps + 1e-9)
        self.assertTrue(any("engaged on a retry" in s for s in r.logs))

    def test_the_webcam_keeps_its_1s_quiet_window(self):
        r = GRig()
        r.run(0.5, state="unknown")
        r.out.last_input = r.t + 10 / r.fps - 1.2
        r.run(0.65, state="pinch")
        self.assertEqual(r.hold(), "engaged")

    def test_a_band_refusal_is_retried_when_the_hand_rises(self):
        r = GRig(params=gated(camera="kinect", HAND_MOUSE_BOX=LIVE_BOX,
                              HAND_MOUSE_DESK_BAND="on"), camera="kinect")
        r.run(0.65, state="pinch", pt=(0.6, 0.85))
        self.assertEqual(r.hold(pt=(0.6, 0.85)), "ignored: hand at desk height")
        r.run(0.3, state="pinch", pt=(0.6, 0.85))
        self.assertEqual(r.m.phase, hm.IDLE)
        ok = r.run_until(lambda: r.m.phase != hm.IDLE, 0.5, state="pinch", pt=(0.6, 0.62))
        self.assertTrue(ok)

    def test_a_pinch_that_ended_is_not_retried(self):
        r = GRig(params=gated(camera="kinect"), camera="kinect")
        r.out.last_input = r.t + 10 / r.fps - 1.5     # the window opens 1.0 s after the hold
        r.run(0.65, state="pinch")
        self.assertTrue(r.hold().startswith("ignored"))
        r.run(0.3, state="unknown")
        r.run(1.0, state="pinch")                    # a new pinch, no new pinch hold yet
        self.assertEqual(r.m.phase, hm.IDLE)

    def test_the_retry_gives_up_after_1_5s(self):
        r = GRig(params=gated(camera="kinect"), camera="kinect")
        r.out.last_input = r.t + 10 / r.fps + 0.5          # input keeps the window shut...
        r.run(0.65, state="pinch")
        self.assertTrue(r.hold().startswith("ignored"))
        r.run(1.6, state="pinch")
        r.out.last_input = -1e9                      # ...until after the retry window
        r.run(1.0, state="pinch")
        self.assertEqual(r.m.phase, hm.IDLE)

    def test_retry_off(self):
        r = GRig(params=gated(camera="kinect", HAND_MOUSE_ENGAGE_RETRY_S=0),
                 camera="kinect")
        r.out.last_input = r.t + 10 / r.fps - 2.0
        r.run(0.65, state="pinch")
        self.assertTrue(r.hold().startswith("ignored"))
        r.run(1.0, state="pinch")
        self.assertEqual(r.m.phase, hm.IDLE)


# ── the click arm ────────────────────────────────────────────────────────
class ClickArmTests(unittest.TestCase):
    def test_no_click_in_the_first_0_5s(self):
        r = GRig()
        r.engage(follow=0.2)
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, [])
        self.assertTrue(any("no click (following for" in g for g in r.gates()), r.gates())
        r.run(0.3, state="unknown")
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, ["down", "up"])

    def test_a_pinch_begun_in_the_arm_never_drags(self):
        r = GRig()
        r.engage(follow=0.2)
        r.run(1.5, state="pinch", pt=(0.5, 0.45))
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, [])
        self.assertFalse(r.m.button_down())

    def test_off_in_a_plain_params(self):
        r = GRig(params=hm.Params())
        r.engage(follow=0.2)
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        self.assertEqual(r.out.buttons, ["down", "up"])


# ── T6: numbers-only lines ───────────────────────────────────────────────
class EpisodeLogTests(unittest.TestCase):
    def test_engage_click_and_episode_lines(self):
        r = GRig()
        r.engage(follow=0.8)
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        r.m.disengage("test over", r.t)
        eng = [s for s in r.logs if s.startswith("engage: ")]
        self.assertEqual(len(eng), 1)
        self.assertRegex(eng[0], r"^engage: Right pinch x 0\.50 y 0\.45 size 0\.160 "
                                 r"score 0\.90 idle \S+$")
        self.assertTrue(any(re.match(r"^injected click at \d+,\d+$", s) for s in r.logs), r.logs)
        ep = [s for s in r.logs if s.startswith("episode: ")]
        self.assertEqual(len(ep), 1)
        self.assertRegex(ep[0], r"^episode: engage Right x 0\.50 y 0\.45 size 0\.160 "
                                r"score 0\.90; \d+\.\ds engaged, follow \d+\.\ds, clicks 1, "
                                r"drags 0, scroll starts 0, wheel 0, travel \d+px; "
                                r"exit: test over$")
        # the old lines are still there, word for word
        self.assertIn("engaged (Right hand) - release the pinch, then move", r.logs)
        self.assertIn("following your pinch point", r.logs)
        self.assertIn("disengaged: test over", r.logs)

    def test_drag_and_scroll_lines(self):
        r = GRig()
        r.engage(follow=0.8)
        r.run(0.6, state="pinch", pt=(0.5, 0.45))
        r.run(0.3, state="pinch", pt=(0.55, 0.45))
        r.run(0.3, state="unknown", pt=(0.55, 0.45))
        self.assertTrue(any(s.startswith("injected press at ") for s in r.logs))
        self.assertTrue(any(s.startswith("injected release at ") for s in r.logs))
        r.run(1.0, state="unknown", pt=(0.55, 0.45))
        r.run_until(lambda: r.m.sub == hm.SCROLL, 1.0, state="fist", pt=(0.55, 0.45))
        r.run(0.6, state="fist", pt=(0.55, 0.6))
        r.run(0.3, state="unknown", pt=(0.55, 0.6))
        self.assertTrue(any(re.match(r"^scroll ended: wheel -?\d+ in \d+ steps over \d+\.\ds$", s)
                            for s in r.logs), r.logs)
        r.m.disengage("test over", r.t)
        ep = [s for s in r.logs if s.startswith("episode: ")][0]
        self.assertIn("drags 1, scroll starts 1", ep)

    def test_gate_lines_are_numbers_only(self):
        r = GRig(params=gated(camera="kinect", HAND_MOUSE_BOX=LIVE_BOX,
                              HAND_MOUSE_DESK_BAND="on"), camera="kinect")
        r.run(0.65, state="pinch", pt=(0.6, 0.85))
        r.hold(pt=(0.6, 0.85))
        for g in r.gates():
            # fixed words and numbers only: no names, paths or hosts
            self.assertRegex(g, r"^gate: [a-z ()<>;:.,'0-9/_-]+$")

    def test_no_new_lines_in_a_plain_params(self):
        r = GRig(params=hm.Params())
        r.engage(follow=0.8)
        r.run(0.2, state="pinch")
        r.run(0.3, state="unknown")
        r.m.disengage("test over", r.t)
        self.assertEqual(r.logs, ["engaged (Right hand) - release the pinch, then move",
                                  "following your pinch point", "disengaged: test over"])


if __name__ == "__main__":
    unittest.main()
