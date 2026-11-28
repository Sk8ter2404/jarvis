"""v3.0.32 hand-mouse MULTI-MONITOR REACH (core/hand_mouse.py REACH_KEYS:
HAND_MOUSE_MONITOR span / cursor / primary, HAND_MOUSE_START_AT_CURSOR,
HAND_MOUSE_OFFSET_BLEED, HAND_MOUSE_SCALE_DEADZONE; MouseOutput.monitors(); the
WindowsMouse per-monitor DPI context).

Why: live (2026-11-28) every engage teleported the cursor onto the primary and
kept it there; spanning the whole virtual desktop by hand-setting
HAND_MOUSE_SCREEN_RECT would self-disengage in the gaps between monitors
(Windows moves a cursor set into a gap onto the nearest monitor, and the yield
read that as "you moved the mouse"). Owner (2026-11-28): span every monitor by
default.

FAKES ONLY: the layouts below are generic synthetic ones (no real rig), and
WinLikeMouse snaps a cursor set into a gap onto the nearest monitor, the way
Windows does, so a test sees what the OS would do. The real cursor is never
touched; WindowsMouse is only built without __init__ with faked OS handles.
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402
from core import hand_mouse as hm  # noqa: E402
from tests.test_hand_mouse import FakeMouse, hand  # noqa: E402
from tests.test_hand_mouse_gates_v3032 import ClockMouse  # noqa: E402
from tests.test_config_v3029_kinect_keys import _apply  # noqa: E402

# Generic synthetic layouts (left, top, width, height); each has gaps.
TWO = [(0, 0, 1920, 1080), (1920, 120, 1280, 1024)]          # gaps above / below the second
THREE = [(0, 0, 1920, 1080), (-1920, 0, 1920, 1080),         # one above the primary,
         (0, -1080, 1920, 1080)]                             # a gap top-left
FOUR = [(0, 0, 1600, 900), (1600, 0, 1600, 900),            # a row of three and one
        (-1600, 0, 1600, 900), (300, -900, 1600, 900)]       # above the centre, off-centre
BELOW = [(0, 0, 1920, 1080), (-1280, 1080, 1280, 1024)]      # one below-left
LAYOUTS = {"two": TWO, "three": THREE, "four": FOUR, "below": BELOW}


def on_a_monitor(x, y, mons):
    """Independent check (not hm.nearest_on): (x, y) is a pixel of a monitor."""
    return any(l <= x < l + w and t <= y < t + h for l, t, w, h in mons)


def os_snap(x, y, mons):
    """What Windows does with a cursor set into a gap: the nearest pixel on a
    monitor (written here independently of hm.nearest_on)."""
    best = None
    for l, t, w, h in mons:
        cx, cy = min(max(x, l), l + w - 1), min(max(y, t), t + h - 1)
        d = (cx - x) ** 2 + (cy - y) ** 2
        if best is None or d < best[0]:
            best = (d, cx, cy)
    return (best[1], best[2]) if best else (x, y)


class WinLikeMouse(ClockMouse):
    """A ClockMouse on a monitor layout: monitors() reports it (unless
    ``report`` is False), and move() snaps a point in a gap onto the nearest
    monitor like Windows. ``snaps`` counts the moves Windows had to fix."""

    def __init__(self, clock, mons, report=True):
        super().__init__(clock)
        self.mons = list(mons)
        self.report = report
        self.snaps = 0
        self.mon_calls = 0
        self.pos = (self.mons[0][0] + 400, self.mons[0][1] + 300)

    def monitors(self):
        self.mon_calls += 1
        return list(self.mons) if self.report else None

    def move(self, x, y):
        sx, sy = os_snap(x, y, self.mons)
        if (sx, sy) != (x, y):
            self.snaps += 1
        super().move(sx, sy)

    def screen_rect(self):
        return next(m for m in self.mons if m[:2] == (0, 0))

    def unplug(self, i):
        """A monitor goes away: Windows moves a cursor on it to the nearest one."""
        self.mons.pop(i)
        self.pos = os_snap(self.pos[0], self.pos[1], self.mons)


def reach(**vals):
    """Params with every key unset (= SHIPPED gates and reach) except ``vals``."""
    return hm.Params.from_config(lambda k, d=None: vals.get(k), camera="webcam")


class MRig:
    def __init__(self, mons=FOUR, params=None, fps=15.0, cursor=None, report=True,
                 out=None):
        self.t = 1000.0
        self.out = out or WinLikeMouse(lambda: self.t, mons, report=report)
        if cursor is not None:
            self.out.pos = cursor
        self.logs = []
        self.m = hm.HandMouse(self.out, params=params or reach(), log=self.logs.append)
        self.m.set_enabled(True)
        self.fps = fps

    def frame(self, **kw):
        self.t += 1.0 / self.fps
        self.m.on_hands({"type": "hands", "hands": [hand(**kw)]}, self.t)

    def run(self, secs, **kw):
        for _ in range(max(1, round(secs * self.fps))):
            self.frame(**kw)

    def engage(self, pt=(0.5, 0.45)):
        self.run(0.65, state="pinch", pt=pt)
        r = self.m.on_gesture({"type": "gesture", "name": "pinch_hold", "side": "Right",
                               "pos": list(pt), "value": 0.6}, self.t)
        assert r == "engaged", r
        self.run(0.3, state="pinch", pt=pt)
        for _ in range(10):                            # until following starts
            self.frame(state="unknown", pt=pt)
            if self.m.phase == hm.ENGAGED:
                break
        assert self.m.phase == hm.ENGAGED, self.m.status()

    def glide(self, a, b, step=0.008):
        """Move the hand from a to b in small steps (the owner's path gate
        keeps following it)."""
        n = max(1, int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / step))
        for i in range(1, n + 1):
            f = i / n
            self.frame(state="unknown", pt=(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
        return b

    def sweep(self, start=(0.5, 0.45), lo=0.12, hi=0.88, rows=9):
        """Raster the hand over the whole box and past its edges (the default
        box is 0.20-0.80 x 0.15-0.75), so it also maps into every gap."""
        at = start
        ys = [lo + (hi - lo) * i / (rows - 1) for i in range(rows)]
        for i, y in enumerate(ys):
            row = [(lo, y), (hi, y)] if i % 2 == 0 else [(hi, y), (lo, y)]
            for p in row:
                at = self.glide(at, p)
        return at

    def yields(self):
        return [s for s in self.logs if "you moved the mouse" in s]


# ── config + Params ──────────────────────────────────────────────────────
class ReachConfigTests(unittest.TestCase):
    def test_config_defaults_are_the_shipped_values(self):
        self.assertEqual([k[0] for k in hm.REACH_KEYS],
                         ["HAND_MOUSE_MONITOR", "HAND_MOUSE_START_AT_CURSOR",
                          "HAND_MOUSE_OFFSET_BLEED", "HAND_MOUSE_SCALE_DEADZONE"])
        for key, attr, shipped in hm.REACH_KEYS:
            with self.subTest(key=key):
                self.assertEqual(getattr(config, key), shipped)
                self.assertIs(type(getattr(config, key)), type(shipped))
        self.assertEqual(config.HAND_MOUSE_MONITOR, "span")      # owner, 2026-11-28
        self.assertIsNone(config.HAND_MOUSE_SCREEN_RECT)

    def test_a_plain_params_is_the_old_primary_mapping(self):
        p = hm.Params()
        self.assertEqual(p.monitor, "primary")
        self.assertFalse(p.start_at_cursor)
        self.assertFalse(p.scale_deadzone)
        self.assertIsNone(p.screen_rect)

    def test_from_config_unset_means_span(self):
        p = reach()
        self.assertEqual((p.monitor, p.start_at_cursor, p.offset_bleed, p.scale_deadzone),
                         ("span", True, 0.5, True))
        q = hm.Params.from_config(lambda k, d=None: getattr(config, k, d))
        self.assertEqual(q.monitor, "span")
        self.assertIsNone(q.screen_rect)

    def test_from_config_values_and_junk(self):
        p = reach(HAND_MOUSE_MONITOR=" Cursor ", HAND_MOUSE_START_AT_CURSOR=False,
                  HAND_MOUSE_OFFSET_BLEED=0.25, HAND_MOUSE_SCALE_DEADZONE="no")
        self.assertEqual((p.monitor, p.start_at_cursor, p.offset_bleed, p.scale_deadzone),
                         ("cursor", False, 0.25, False))
        self.assertEqual(reach(HAND_MOUSE_MONITOR="primary").monitor, "primary")
        bad = reach(HAND_MOUSE_MONITOR="left", HAND_MOUSE_OFFSET_BLEED=-1)
        self.assertEqual((bad.monitor, bad.offset_bleed), ("span", 0.5))
        self.assertEqual(reach(HAND_MOUSE_OFFSET_BLEED=3).offset_bleed, 1.0)  # capped

    def test_screen_rect_span_word_means_span(self):
        p = reach(HAND_MOUSE_SCREEN_RECT=" SPAN ", HAND_MOUSE_MONITOR="primary")
        self.assertIsNone(p.screen_rect)
        self.assertEqual(p.monitor, "span")
        q = reach(HAND_MOUSE_SCREEN_RECT="elsewhere")
        self.assertIsNone(q.screen_rect)

    def test_saved_values_load(self):
        keys = ("HAND_MOUSE_SCREEN_RECT", "HAND_MOUSE_MONITOR", "HAND_MOUSE_OFFSET_BLEED",
                "HAND_MOUSE_START_AT_CURSOR")
        old = {k: getattr(config, k) for k in keys}
        try:
            _apply({"HAND_MOUSE_SCREEN_RECT": " Span", "HAND_MOUSE_MONITOR": "cursor",
                    "HAND_MOUSE_OFFSET_BLEED": 0.3, "HAND_MOUSE_START_AT_CURSOR": False})
            self.assertEqual(config.HAND_MOUSE_SCREEN_RECT, "span")
            self.assertEqual(config.HAND_MOUSE_MONITOR, "cursor")
            self.assertEqual(config.HAND_MOUSE_OFFSET_BLEED, 0.3)
            self.assertIs(config.HAND_MOUSE_START_AT_CURSOR, False)
            p = hm.Params.from_config(lambda k, d=None: getattr(config, k, d))
            self.assertEqual((p.screen_rect, p.monitor), (None, "span"))  # the word wins
            config.HAND_MOUSE_SCREEN_RECT = None
            _apply({"HAND_MOUSE_SCREEN_RECT": "left"})
            self.assertIsNone(config.HAND_MOUSE_SCREEN_RECT)          # other words dropped
            _apply({"HAND_MOUSE_SCREEN_RECT": [0, 0, 800, 600]})
            self.assertEqual(config.HAND_MOUSE_SCREEN_RECT, [0, 0, 800, 600])
        finally:
            for k, v in old.items():
                setattr(config, k, v)


# ── geometry helpers ─────────────────────────────────────────────────────
class GeometryTests(unittest.TestCase):
    def test_nearest_on_matches_the_os_snap(self):
        for name, mons in LAYOUTS.items():
            l, t, w, h = hm.bounding_rect(mons)
            for i in range(-2, 23):
                for j in range(-2, 23):
                    x, y = l + w * i / 20.0, t + h * j / 20.0
                    with self.subTest(layout=name, x=x, y=y):
                        got = hm.nearest_on(x, y, mons)
                        self.assertTrue(on_a_monitor(round(got[0]), round(got[1]), mons))
                        self.assertEqual(got, os_snap(x, y, mons))

    def test_bounding_rect_and_clip(self):
        self.assertEqual(hm.bounding_rect(FOUR), (-1600, -900, 4800, 1800))
        self.assertEqual(hm.bounding_rect(BELOW), (-1280, 0, 3200, 2104))
        self.assertIsNone(hm.bounding_rect([]))
        self.assertEqual(hm.clip_rects((0, 0, 2000, 900), FOUR),
                         [(0, 0, 1600, 900), (1600, 0, 400, 900)])
        self.assertEqual(hm.monitor_near(-10, -10, THREE), (-1920, 0, 1920, 1080))


# ── span: the default ────────────────────────────────────────────────────
class SpanTests(unittest.TestCase):
    def test_span_maps_the_box_to_every_monitor(self):
        r = MRig(FOUR)
        r.engage()
        self.assertEqual(r.m._rect, (-1600, -900, 4800, 1800))
        self.assertEqual(r.m._gain, (3.0, 2.0))
        self.assertTrue(any(s.startswith("reach: span over 4 monitor(s), box -> -1600,-900 "
                                         "4800x1800") for s in r.logs), r.logs)

    def test_every_follow_frame_lands_on_a_real_monitor(self):
        for name, mons in LAYOUTS.items():
            with self.subTest(layout=name):
                r = MRig(mons)
                r.engage()
                n0 = len(r.out.moves)
                r.sweep()
                moves = r.out.moves[n0:]
                self.assertGreater(len(moves), 100)
                off = [mv for mv in moves if not on_a_monitor(mv[0], mv[1], mons)]
                self.assertEqual(off, [])
                self.assertEqual(r.out.snaps, 0)          # Windows never had to fix one
                self.assertEqual(r.yields(), [])
                self.assertEqual(r.m.phase, hm.ENGAGED)
                # and every monitor was reached
                for m in mons:
                    self.assertTrue(any(on_a_monitor(x, y, [m]) for x, y in moves), m)

    def test_a_hand_held_in_a_gap_never_yields(self):
        # THREE's gap is top-left: the hand at the box's top-left corner
        r = MRig(THREE)
        r.engage()
        at = r.sweep(rows=3)                          # the start offset is used up
        at = r.glide(at, (0.21, 0.16))
        r.run(3.0, state="unknown", pt=at)
        fx, fy = r.m._filt                            # where the hand points...
        raw = (fx + r.m._offset[0] + r.m._seed[0], fy + r.m._offset[1] + r.m._seed[1])
        self.assertFalse(on_a_monitor(raw[0], raw[1], THREE), raw)   # ...is in the gap
        self.assertEqual(r.yields(), [])
        self.assertEqual(r.m.phase, hm.ENGAGED)
        x, y = r.out.pos
        self.assertTrue(on_a_monitor(x, y, THREE))
        self.assertEqual(r.out.snaps, 0)

    def test_without_the_monitor_list_a_gap_does_yield(self):
        # contrast: the same area set by hand on an output that reports no
        # monitors (no hole clamp) -> Windows snaps it -> "you moved the mouse"
        rect = list(hm.bounding_rect(THREE))
        r = MRig(THREE, params=reach(HAND_MOUSE_SCREEN_RECT=rect), report=False)
        r.engage()
        at = r.sweep(rows=3)
        r.glide(at, (0.21, 0.16))
        r.run(1.0, state="unknown", pt=(0.21, 0.16))
        self.assertGreater(r.out.snaps, 0)
        self.assertTrue(r.yields())

    def test_first_placement_starts_at_the_engage_cursor(self):
        for name, mons in LAYOUTS.items():
            for m in mons:
                for pt in ((0.3, 0.3), (0.5, 0.45), (0.7, 0.7)):
                    cur = (m[0] + m[2] // 3, m[1] + m[3] // 2)
                    with self.subTest(layout=name, monitor=m, pt=pt):
                        r = MRig(mons, cursor=cur)
                        r.engage(pt=pt)
                        first = r.out.moves[0]
                        self.assertLessEqual(abs(first[0] - cur[0]) + abs(first[1] - cur[1]), 8)
                        self.assertTrue(any(s.endswith(f"starting at the cursor {cur[0]},{cur[1]}")
                                            for s in r.logs))

    def test_the_old_start_teleports(self):
        # contrast: HAND_MOUSE_START_AT_CURSOR False = the first move jumps to
        # where the hand points (the box centre = the span's centre)
        r = MRig(FOUR, params=reach(HAND_MOUSE_START_AT_CURSOR=False), cursor=(-1200, 400))
        r.engage(pt=(0.5, 0.45))
        x, y = r.out.moves[0]
        self.assertGreater(abs(x - (-1200)), 1000)
        self.assertTrue(any(s.endswith("starting where the hand points") for s in r.logs))

    def test_the_whole_desktop_stays_reachable_from_any_start(self):
        # engaged at the far left with the hand pointing far right: the start
        # offset bleeds off as the hand moves, and pushing past the edge uses it up
        for cur in ((-1590, 450), (3190, 450), (1000, -890)):
            with self.subTest(cursor=cur):
                r = MRig(FOUR, cursor=cur)
                r.engage(pt=(0.75, 0.45))
                at = r.sweep(start=(0.75, 0.45), rows=5)
                for corner, want in (((0.10, 0.45), (-1600, None)), ((0.90, 0.45), (3199, None)),
                                     ((0.5, 0.08), (None, -900))):
                    at = r.glide(at, corner)
                    r.run(0.5, state="unknown", pt=at)
                    x, y = r.out.pos
                    if want[0] is not None:
                        self.assertLessEqual(abs(x - want[0]), 30, (corner, r.out.pos))
                    if want[1] is not None:
                        self.assertLessEqual(abs(y - want[1]), 30, (corner, r.out.pos))
                self.assertEqual(r.m._seed, (0.0, 0.0))
                self.assertEqual(r.yields(), [])

    def test_bleed_keeps_the_cursor_moving_with_the_hand(self):
        # while the start offset is there, the cursor moves the hand's way at
        # 0.5-1.5x the hand's own mapped step, never against it
        r = MRig(FOUR, cursor=(-1500, 450))
        r.engage(pt=(0.6, 0.45))
        prev = r.out.pos
        x = 0.6
        for _ in range(40):
            x -= 0.004                                 # the hand moves left
            r.frame(state="unknown", pt=(x, 0.45))
            self.assertLessEqual(r.out.pos[0], prev[0])
            prev = r.out.pos
        self.assertLess(r.out.pos[0], -1500)
        self.assertNotEqual(r.m._seed[0], 0.0)

    def test_a_still_hand_does_not_drift_or_jitter(self):
        # tracking noise on a still hand: the span's 3x gain would let it pass
        # the 8 px dead zone; in one-monitor units it does not
        noise = [0.0, 0.0030, -0.0025, 0.0022, -0.0032, 0.0028, -0.0020, 0.0030]

        def still(scale):
            r = MRig(FOUR, params=reach(HAND_MOUSE_SCALE_DEADZONE=scale), cursor=(1700, 300))
            r.engage(pt=(0.5, 0.45))
            n0, seed = len(r.out.moves), r.m._seed
            for i in range(150):                       # 10 s at 15 fps
                e = noise[i % len(noise)]
                r.frame(state="unknown", pt=(0.5 + e, 0.45 - e * 0.7))
            return r, len(r.out.moves) - n0, seed
        r, n, seed = still(True)
        self.assertEqual(n, 0)
        self.assertEqual(r.out.pos, (1700, 300))
        self.assertEqual(r.m._seed, seed)            # nothing bled: no drift
        _, n_off, _ = still(False)
        self.assertGreater(n_off, 5)                 # contrast: unscaled, it jitters

    def test_jitter_past_the_dead_zone_never_bleeds_the_start(self):
        # noise big enough to step the cursor now and then must not count as
        # travel: the start offset stays, so the cursor does not creep away
        noise = [0.0, 0.0060, -0.0050, 0.0045, -0.0065, 0.0055, -0.0040, 0.0060]
        r = MRig(FOUR, cursor=(1700, 300))
        r.engage(pt=(0.5, 0.45))
        n0, seed = len(r.out.moves), r.m._seed
        for i in range(150):
            e = noise[i % len(noise)]
            r.frame(state="unknown", pt=(0.5 + e, 0.45 - e * 0.7))
        self.assertGreater(len(r.out.moves) - n0, 0)   # it did pass the dead zone
        self.assertEqual(r.m._seed, seed)
        x, y = r.out.pos
        self.assertLessEqual(abs(x - 1700) + abs(y - 300), 12)

    def test_dead_zone_is_in_one_monitor_units(self):
        r = MRig(FOUR)
        r.engage()
        self.assertEqual((r.m._fx.beta, r.m._fy.beta),
                         (r.m.p.beta / 3.0, r.m.p.beta / 2.0))
        one = MRig(FOUR, params=reach(HAND_MOUSE_MONITOR="cursor"))
        one.engage()
        self.assertEqual(one.m._gain, (1.0, 1.0))
        self.assertEqual(one.m._fx.beta, one.m.p.beta)
        # a set area smaller than the monitor never shrinks the dead zone
        small = MRig(FOUR, params=reach(HAND_MOUSE_SCREEN_RECT=[0, 0, 800, 450]),
                     cursor=(400, 200))
        small.engage()
        self.assertEqual(small.m._gain, (1.0, 1.0))

    def test_monitors_are_read_at_each_engage(self):
        r = MRig(FOUR)
        r.engage()
        r.m.disengage("test", r.t)
        r.out.mons = list(TWO)
        r.out.pos = (100, 100)
        r.run(1.5, state="unknown")                    # past the quiet window
        r.engage()
        self.assertEqual(r.m._rect, hm.bounding_rect(TWO))

    def test_a_monitor_unplugged_mid_use_is_not_you_moved_the_mouse(self):
        r = MRig(FOUR, cursor=(-800, 450))            # on the left monitor
        r.engage(pt=(0.5, 0.45))
        r.run(0.3, state="unknown", pt=(0.5, 0.45))
        r.out.unplug(2)                               # the left one goes away
        r.run(0.5, state="unknown", pt=(0.5, 0.45))
        self.assertEqual(r.yields(), [])
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertTrue(any("the monitors changed while engaged (3 now)" in s for s in r.logs))
        n0 = len(r.out.moves)
        r.sweep(rows=3)
        self.assertEqual([mv for mv in r.out.moves[n0:] if not on_a_monitor(*mv, r.out.mons)], [])

    def test_a_monitor_change_does_not_hide_the_real_mouse(self):
        # the list changed, but the cursor is far from where Windows would
        # have put it: that is the real mouse
        r = MRig(FOUR, cursor=(-800, 450))
        r.engage(pt=(0.5, 0.45))
        r.run(0.3, state="unknown", pt=(0.5, 0.45))
        r.out.unplug(2)
        r.out.pos = (2500, 300)                       # moved by hand to the right monitor
        r.run(0.3, state="unknown", pt=(0.5, 0.45))
        self.assertEqual(r.m.last_reason, "you moved the mouse")

    def test_a_drag_keeps_the_cursor_where_it_is(self):
        # with the start offset still there, pressing, dragging and releasing
        # must carry on from the cursor, never jump by the offset
        r = MRig(FOUR, params=reach(HAND_MOUSE_CLICK_ARM_S=0), cursor=(-1200, 450))
        r.engage(pt=(0.6, 0.45))
        r.run(0.4, state="unknown", pt=(0.6, 0.45))
        self.assertNotEqual(r.m._seed, (0.0, 0.0))
        n0 = len(r.out.moves)
        start = r.out.pos
        r.run(0.7, state="pinch", pt=(0.6, 0.45))      # held: the button goes down
        self.assertEqual(r.out.buttons, ["down"])
        at = r.glide((0.6, 0.45), (0.62, 0.45), step=0.004)
        r.run(0.5, state="unknown", pt=at)             # released
        self.assertEqual(r.out.buttons, ["down", "up"])
        r.run(0.5, state="unknown", pt=at)
        path = [start] + r.out.moves[n0:]
        steps = [abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(path, path[1:])]
        self.assertLessEqual(max(steps or [0]), 60, path)   # no jump by the offset
        self.assertLess(r.out.pos[0], 0)              # still on the left monitor

    def test_pushing_past_the_edge_uses_the_start_offset_up(self):
        # like a real mouse against the screen edge: once pinned there, the
        # cursor comes back as soon as the hand does
        r = MRig(FOUR, cursor=(-1500, 450))
        r.engage(pt=(0.5, 0.45))
        at = r.glide((0.5, 0.45), (0.25, 0.45))
        r.run(0.3, state="unknown", pt=at)
        self.assertEqual(r.out.pos[0], -1600)          # pinned at the left edge
        at = r.glide(at, (0.32, 0.45))
        r.run(0.3, state="unknown", pt=at)
        self.assertGreater(r.out.pos[0], -1450)

    def test_a_click_right_after_an_unplug_stays_on_a_monitor(self):
        # the click lands where the cursor WAS a moment ago; if that spot was
        # on the monitor that just went away it is put on a remaining one
        r = MRig(FOUR, params=reach(HAND_MOUSE_CLICK_ARM_S=0), cursor=(-800, 450))
        r.engage(pt=(0.5, 0.45))
        at = r.glide((0.5, 0.45), (0.52, 0.45), step=0.002)  # moving on the left monitor
        self.assertLess(r.out.pos[0], 0)
        r.out.unplug(2)                                # Windows puts it on the primary
        r.frame(state="unknown", pt=at)
        self.assertTrue(any("the monitors changed" in s for s in r.logs))
        self.assertTrue([h for h in r.m._hist if h[1] < 0])   # the click spot is still there
        n0 = len(r.out.moves)
        r.run(0.2, state="pinch", pt=at)               # a quick tap
        r.run(0.3, state="unknown", pt=at)
        self.assertEqual(r.yields(), [])
        self.assertTrue(r.out.moves[n0:])              # the click spot was placed...
        self.assertEqual([mv for mv in r.out.moves[n0:] if not on_a_monitor(*mv, r.out.mons)], [])
        self.assertEqual(r.out.snaps, 0)               # ...on a monitor that is still there
        self.assertEqual(r.out.buttons, ["down", "up"])

    def test_the_real_mouse_still_lets_go(self):
        r = MRig(FOUR)
        r.engage()
        r.run(0.5, state="unknown")
        x, y = r.out.pos
        r.out.override = (x + 60, y)
        r.run(0.3, state="unknown")
        self.assertEqual(r.m.last_reason, "you moved the mouse")


# ── cursor: the monitor under the cursor ─────────────────────────────────
class CursorModeTests(unittest.TestCase):
    def test_engaging_on_each_monitor_keeps_every_frame_on_it(self):
        for name, mons in LAYOUTS.items():
            for m in mons:
                with self.subTest(layout=name, monitor=m):
                    r = MRig(mons, params=reach(HAND_MOUSE_MONITOR="cursor"),
                             cursor=(m[0] + m[2] // 2, m[1] + m[3] // 2))
                    r.engage()
                    r.sweep(rows=5)
                    self.assertTrue(r.out.moves)
                    self.assertEqual([mv for mv in r.out.moves if not on_a_monitor(*mv, [m])], [])
                    self.assertEqual(r.yields(), [])


# ── primary: exactly v3.0.29 ─────────────────────────────────────────────
class PrimaryTests(unittest.TestCase):
    def session(self, params, out_kind):
        r = MRig(FOUR, params=params, cursor=(-1200, 400), report=out_kind == "mons")
        r.engage(pt=(0.5, 0.45))
        r.sweep(rows=4)
        r.run(0.2, state="pinch", pt=(0.88, 0.12))
        r.run(0.3, state="unknown", pt=(0.88, 0.12))
        return r

    def test_primary_is_the_old_mapping(self):
        for params in (hm.Params(), reach(HAND_MOUSE_MONITOR="primary")):
            with self.subTest(params=params.monitor):
                a = self.session(params, "mons")
                b = self.session(params, "plain")
                self.assertEqual(a.out.events, b.out.events)  # the monitor list changes nothing
                self.assertEqual(a.out.mon_calls, 0)        # ...and is never even read
                self.assertFalse([s for s in a.logs if s.startswith("reach:")])
                # the first move jumps to where the hand points on the primary
                # (the v3.0.29 mapping: l + u * (w - 1)), not to the cursor
                x0, y0, x1, y1 = a.m.p.box
                u, v = (0.5 - x0) / (x1 - x0), (0.45 - y0) / (y1 - y0)
                self.assertEqual(a.out.moves[0], (int(round(u * 1599)), int(round(v * 899))))
                self.assertTrue(all(on_a_monitor(x, y, [FOUR[0]]) for x, y in a.out.moves))

    def test_primary_from_config_has_no_edge_snap(self):
        # "primary" built FROM CONFIG keeps SCALE_DEADZONE's shipped True, yet
        # the legacy path ignores it: no filter snap at the box edges and no
        # pin, so at the edges it is the same session as with the key off and
        # as a plain Params() (= v3.0.29's mapping)
        runs = {}
        for name, params in (("on", reach(HAND_MOUSE_MONITOR="primary")),
                             ("off", reach(HAND_MOUSE_MONITOR="primary",
                                           HAND_MOUSE_SCALE_DEADZONE=False)),
                             ("plain", hm.Params())):
            with self.subTest(params=name):
                r = MRig(FOUR, params=params, cursor=(800, 450))
                self.assertIs(r.m.p.scale_deadzone, name == "on")
                r.engage(pt=(0.5, 0.45))
                self.assertTrue(r.m._legacy)
                filt, stops = [], []
                at = (0.5, 0.45)
                for target in ((0.9, 0.45), (0.5, 0.9), (0.1, 0.45), (0.5, 0.08)):
                    at = r.glide(at, target)
                    r.frame(state="unknown", pt=at)
                    filt.append(r.m._filt)
                    r.run(0.3, state="unknown", pt=at)
                    stops.append(r.out.pos)
                runs[name] = (list(r.out.events), filt)
                # the filter is still on its way to each edge (no snap)...
                self.assertLess(filt[0][0], 1599 - 1e-6)
                self.assertLess(filt[1][1], 899 - 1e-6)
                self.assertGreater(filt[2][0], 1e-6)
                self.assertGreater(filt[3][1], 1e-6)
                # ...and a straight push stops a dead zone short of the edge
                self.assertEqual(stops[0][0], 1599 - 8)
                self.assertTrue(all(on_a_monitor(x, y, [FOUR[0]]) for x, y in r.out.moves))
                self.assertEqual(r.yields(), [])
        self.assertEqual(runs["on"], runs["off"])
        self.assertEqual(runs["on"], runs["plain"])

    def test_plain_params_on_a_plain_fake_never_calls_monitors(self):
        out = FakeMouse()
        out.monitors = mock.Mock(side_effect=AssertionError("read"))
        m = hm.HandMouse(out, log=lambda s: None)
        m.set_enabled(True)
        t = 1000.0
        for _ in range(10):
            t += 0.066
            m.on_hands({"type": "hands", "hands": [hand(state="pinch")]}, t)
        self.assertEqual(m.on_gesture({"type": "gesture", "name": "pinch_hold",
                                       "side": "Right", "pos": [0.5, 0.45]}, t), "engaged")
        out.monitors.assert_not_called()


# ── an explicit rect still wins ──────────────────────────────────────────
class ExplicitRectTests(unittest.TestCase):
    def test_a_set_rect_still_wins_and_is_hole_safe(self):
        rect = [-1600, 0, 4800, 900]                  # the bottom row of FOUR
        r = MRig(FOUR, params=reach(HAND_MOUSE_SCREEN_RECT=rect), cursor=(2000, 300))
        r.engage()
        self.assertEqual(r.m._rect, tuple(rect))
        self.assertEqual(r.out.moves[0], (2000, 300))  # no teleport here either
        r.sweep()
        self.assertTrue(all(-1600 <= x < 3200 and 0 <= y < 900 for x, y in r.out.moves))
        self.assertTrue(any(x < -1500 for x, _ in r.out.moves))
        self.assertTrue(any(x > 3100 for x, _ in r.out.moves))
        self.assertTrue(any(s.startswith("reach: a set rect") for s in r.logs))

    def test_a_set_rect_on_a_plain_fake_is_the_old_behaviour(self):
        r = MRig(THREE, params=hm.Params(screen_rect=(-1920, 0, 1920, 1080)), report=False)
        r.engage(pt=(0.2, 0.15))
        self.assertLessEqual(r.out.pos[0], -1900)
        self.assertLessEqual(r.out.pos[1], 20)


# ── WindowsMouse: the per-monitor DPI context around every cursor call ───
class DpiContextTests(unittest.TestCase):
    def win(self):
        """WindowsMouse without __init__: faked OS handles, no OS call."""
        w = object.__new__(hm.WindowsMouse)
        state = {"ctx": "unaware", "calls": []}

        def dpi(ctx):
            prev = state["ctx"]
            state["ctx"] = "pmv2" if ctx == hm.WindowsMouse._DPI_PMV2 else ctx
            state["calls"].append(ctx)
            return prev

        def inside(name, ret):
            def f(*a):
                state["calls"].append((name, state["ctx"]))
                return ret
            return f
        w._dpi_fn = dpi
        w._user32 = SimpleNamespace(SetCursorPos=inside("SetCursorPos", 1),
                                    GetCursorPos=inside("GetCursorPos", 1),
                                    GetSystemMetrics=inside("GetSystemMetrics", 1280))
        w._ct = SimpleNamespace(byref=lambda o: o,
                                windll=SimpleNamespace(kernel32=SimpleNamespace(
                                    GetTickCount=lambda: 5)))
        w._pt = lambda: SimpleNamespace(x=3, y=4)
        w._inj_tick = None
        w._enum_monitors = inside("EnumDisplayMonitors", [(0, 0, 1280, 1280)])
        return w, state

    def test_every_cursor_call_runs_per_monitor_aware(self):
        self.assertEqual(hm.WindowsMouse._DPI_PMV2, -4)   # PER_MONITOR_AWARE_V2
        w, st = self.win()
        w.move(10, 20)
        self.assertEqual(w.position(), (3, 4))
        self.assertEqual(w.screen_rect(), (0, 0, 1280, 1280))
        self.assertEqual(w.monitors(), [(0, 0, 1280, 1280)])
        os_calls = [c for c in st["calls"] if isinstance(c, tuple)]
        self.assertEqual([c[0] for c in os_calls],
                         ["SetCursorPos", "GetCursorPos", "GetSystemMetrics",
                          "GetSystemMetrics", "EnumDisplayMonitors"])
        self.assertEqual({c[1] for c in os_calls}, {"pmv2"})
        self.assertEqual(st["ctx"], "unaware")         # restored after each one
        self.assertEqual(st["calls"].count(hm.WindowsMouse._DPI_PMV2), 4)
        self.assertEqual(st["calls"].count("unaware"), 4)

    def test_no_dpi_call_still_works(self):
        w, st = self.win()
        w._dpi_fn = None
        w.move(1, 2)
        self.assertEqual(st["calls"], [("SetCursorPos", "unaware")])

    def test_a_failed_switch_is_not_restored_to_nothing(self):
        w, st = self.win()
        w._dpi_fn = mock.Mock(return_value=None)       # the call failed (returns NULL)
        w.move(1, 2)
        w._dpi_fn.assert_called_once_with(hm.WindowsMouse._DPI_PMV2)

    def test_monitors_never_raises(self):
        w, _ = self.win()
        w._enum_monitors = mock.Mock(side_effect=OSError("no"))
        self.assertIsNone(w.monitors())
        self.assertIsNone(hm.MouseOutput().monitors())


# ── reach after drags, scrolls and edges (v3.0.32 verifier fixes) ───────
def on_mon_span(moves, m):
    """(min x, min y, max x, max y) of the moves on monitor m, or None."""
    on = [(x, y) for x, y in moves if on_a_monitor(x, y, [m])]
    if not on:
        return None
    return (min(p[0] for p in on), min(p[1] for p in on),
            max(p[0] for p in on), max(p[1] for p in on))


class ReachAfterReanchorTests(unittest.TestCase):
    def test_a_drag_started_in_a_gap_keeps_the_monitor_above_reachable(self):
        # the hand points into the gap top-left of the monitor above, the
        # cursor sits clamped on the side monitor's top edge, a drag starts
        # there (grab a title bar, pull the window up): the gap's depth must
        # not become a lasting offset (it hid ~94% of the monitor above)
        for name, top in (("four", FOUR[3]), ("three", THREE[2])):
            with self.subTest(layout=name):
                mons = LAYOUTS[name]
                r = MRig(mons, params=reach(HAND_MOUSE_CLICK_ARM_S=0), cursor=(800, 450))
                r.engage(pt=(0.5, 0.45))
                at = r.sweep(rows=5)
                at = r.glide(at, (0.22, 0.17))
                r.run(0.5, state="unknown", pt=at)
                fx, fy = r.m._filt
                raw = (fx + r.m._offset[0] + r.m._seed[0], fy + r.m._offset[1] + r.m._seed[1])
                self.assertFalse(on_a_monitor(raw[0], raw[1], mons), raw)   # in the gap
                start = r.out.pos
                n0 = len(r.out.moves)
                r.run(0.8, state="pinch", pt=at)       # held: a drag
                r.run(0.4, state="unknown", pt=at)     # released
                self.assertEqual(r.out.buttons, ["down", "up"])
                path = [start] + r.out.moves[n0:]
                steps = [abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in zip(path, path[1:])]
                self.assertLessEqual(max(steps or [0]), 60, path)   # no jump
                # only the dead-zone lag is left over, never the gap
                left = (r.m._offset[0] + r.m._seed[0], r.m._offset[1] + r.m._seed[1])
                self.assertLessEqual(abs(left[0]) + abs(left[1]), 60, left)
                n1 = len(r.out.moves)
                at = r.sweep(start=at, rows=9)
                at = r.glide(at, (0.5, 0.08))          # up past the box top
                r.run(0.5, state="unknown", pt=at)
                got = on_mon_span(r.out.moves[n1:], top)
                self.assertIsNotNone(got)
                self.assertEqual(got[1], top[1])        # its top row, exactly
                self.assertGreaterEqual(got[3], top[1] + top[3] - 200)   # and most of it
                self.assertEqual(r.yields(), [])
                self.assertEqual(r.m.phase, hm.ENGAGED)

    def test_a_scroll_leaves_the_bottom_row_reachable(self):
        # a fist moved down while scrolling, then opened: the cursor stays,
        # and that difference must fade, not hide the taskbar until let go
        r = MRig(FOUR, cursor=(800, 450))
        r.engage(pt=(0.5, 0.45))
        at = r.sweep(rows=5)
        at = r.glide(at, (0.5, 0.45))
        r.run(2.0, state="unknown", pt=at)
        r.run(0.8, state="fist", pt=at)
        self.assertEqual(r.m.sub, hm.SCROLL)
        y = 0.45
        for _ in range(30):
            y += 0.004
            r.frame(state="fist", pt=(0.5, y))
        for _ in range(10):                        # opened: the scroll ends
            r.frame(state="unknown", pt=(0.5, y))
            if r.m.sub != hm.SCROLL:
                break
        self.assertEqual(r.m.scrolls, 1)
        self.assertNotEqual(r.m.sub, hm.SCROLL)
        held = r.out.pos
        self.assertLess(r.m._seed[1], -200)         # the difference, as a fading offset
        self.assertEqual(r.m._offset, (0.0, 0.0))
        r.run(0.5, state="unknown", pt=(0.5, y))   # the hand still: no jump
        self.assertLessEqual(abs(r.out.pos[0] - held[0]) + abs(r.out.pos[1] - held[1]), 4)
        n0 = len(r.out.moves)
        at = r.sweep(start=(0.5, y), rows=9)
        at = r.glide(at, (0.5, 0.95))
        r.run(1.0, state="unknown", pt=at)
        self.assertEqual(max(p[1] for p in r.out.moves[n0:]), 899)   # the bottom row
        self.assertEqual(r.yields(), [])

    def test_primary_keeps_its_old_scroll_offset(self):
        # contrast / byte-identity: "primary" still re-anchors into a fixed offset
        r = MRig(FOUR, params=hm.Params(scroll_enabled=True), cursor=(800, 450))
        r.engage(pt=(0.5, 0.45))
        r.run(2.0, state="unknown", pt=(0.5, 0.45))
        r.run(0.8, state="fist", pt=(0.5, 0.45))
        y = 0.45
        for _ in range(30):
            y += 0.004
            r.frame(state="fist", pt=(0.5, y))
        r.run(0.5, state="unknown", pt=(0.5, y))
        self.assertEqual(r.m.scrolls, 1)
        self.assertLess(r.m._offset[1], -100)
        self.assertEqual(r.m._seed, (0.0, 0.0))


class EdgePinTests(unittest.TestCase):
    def pushed(self, target, params=None, secs=0.5):
        r = MRig(FOUR, params=params, cursor=(800, 450))
        r.engage(pt=(0.5, 0.45))
        at = r.sweep(rows=5)
        at = r.glide(at, (0.5, 0.45))
        r.run(0.5, state="unknown", pt=at)
        self.assertEqual(r.m._seed, (0.0, 0.0))
        at = r.glide(at, target)
        r.run(secs, state="unknown", pt=at)
        return r

    def test_a_hand_past_the_box_edge_is_on_the_edge_at_once(self):
        # within 0.5 s, not after the filter's 1.4-1.7 s crawl
        for target, axis, edge in (((0.9, 0.45), 0, 3199), ((0.1, 0.45), 0, -1600),
                                   ((0.5, 0.9), 1, 899), ((0.5, 0.08), 1, -900)):
            with self.subTest(target=target):
                r = self.pushed(target)
                self.assertEqual(r.out.pos[axis], edge)
                self.assertEqual(r.yields(), [])

    def test_monitor_edges_beside_a_gap_are_pinned(self):
        # straight up into the gap above the left monitor: its top row; straight
        # right inside the monitor above: its last column (no 16 / 24 px band)
        r = MRig(FOUR, cursor=(800, 450))
        r.engage(pt=(0.5, 0.45))
        at = r.sweep(rows=5)
        at = r.glide(at, (0.25, 0.6))
        r.run(0.4, state="unknown", pt=at)
        at = r.glide(at, (0.25, 0.20), step=0.004)
        r.run(1.0, state="unknown", pt=at)
        self.assertEqual(r.out.pos[1], 0)
        self.assertLess(r.out.pos[0], 0)
        at = r.glide(at, (0.5, 0.25))
        r.run(0.4, state="unknown", pt=at)
        at = r.glide(at, (0.70, 0.25), step=0.004)
        r.run(1.0, state="unknown", pt=at)
        self.assertEqual(r.out.pos[0], FOUR[3][0] + FOUR[3][2] - 1)
        self.assertLess(r.out.pos[1], 0)
        self.assertEqual(r.yields(), [])
        self.assertEqual(r.out.snaps, 0)

    def test_the_filter_itself_restarts_on_the_edge(self):
        # not just one frame's output put on the edge: the One Euro filter is
        # reseeded there (no speed memory), so when the hand comes back inside
        # the cursor carries on from the edge, not from where the filter lagged
        l, t, w, h = (-1600, -900, 4800, 1800)
        x0, y0, x1, y1 = (0.20, 0.15, 0.80, 0.75)
        for axis, inside, past, back in ((0, (0.79, 0.45), (0.83, 0.45), (0.79, 0.45)),
                                         (1, (0.5, 0.74), (0.5, 0.78), (0.5, 0.74))):
            with self.subTest(axis=axis):
                r = MRig(FOUR, cursor=(800, 450))
                r.engage(pt=(0.5, 0.45))
                at = r.sweep(rows=5)
                at = r.glide(at, (0.5, 0.45))
                r.run(0.5, state="unknown", pt=at)
                self.assertEqual((r.m._rect, r.m.p.box), ((l, t, w, h), (x0, y0, x1, y1)))
                r.glide(at, inside, step=0.03)                # fast: the filter lags
                f = (r.m._fx, r.m._fy)[axis]
                edge = (l + w - 1, t + h - 1)[axis]
                self.assertLess(f._x, edge - 40)
                self.assertGreater(abs(f._dx), 100)
                r.frame(state="unknown", pt=past)            # one frame past the edge
                t_past = r.t
                self.assertEqual((f._x, f._dx, f._t), (float(edge), 0.0, t_past))
                self.assertEqual(r.out.pos[axis], edge)
                r.frame(state="unknown", pt=back)            # back inside
                fresh = hm.OneEuro(f.min_cutoff, f.beta, f.d_cutoff)
                fresh.seed(float(edge), t_past)
                raw = (l + (back[0] - x0) / (x1 - x0) * (w - 1),
                       t + (back[1] - y0) / (y1 - y0) * (h - 1))[axis]
                self.assertAlmostEqual(r.m._filt[axis], fresh(raw, r.t), places=6)
                self.assertGreater(r.out.pos[axis], raw - 1)
                self.assertEqual(r.yields(), [])

    def test_a_target_just_past_a_monitor_edge_is_pinned(self):
        # the gap pin fires for a target only a few px into a gap (not just a
        # deep one): the cursor goes onto the monitor's edge row / column
        # instead of stopping a (scaled) dead zone short of it
        l, t, w, h = (-1600, -900, 4800, 1800)
        x0, y0, x1, y1 = (0.20, 0.15, 0.80, 0.75)

        def pt_for(X, Y):
            return (x0 + (x1 - x0) * (X - l) / (w - 1), y0 + (y1 - y0) * (Y - t) / (h - 1))

        for past in (1, 3):
            with self.subTest(past=past):
                r = MRig(FOUR, cursor=(800, 450))
                r.engage(pt=(0.5, 0.45))
                at = r.sweep(rows=5)
                self.assertEqual(r.m._rect, (l, t, w, h))
                # above the left monitor (its top row is y 0; a gap above it)
                at = r.glide(at, pt_for(-800, 60))
                r.run(1.0, state="unknown", pt=at)
                at = r.glide(at, pt_for(-800, 18), step=0.002)
                r.run(1.0, state="unknown", pt=at)
                self.assertGreater(r.out.pos[1], 16)         # parked a dead zone below
                at = r.glide(at, pt_for(-800, -past), step=0.002)
                r.run(1.0, state="unknown", pt=at)
                self.assertEqual(r.m._seed, (0.0, 0.0))
                self.assertAlmostEqual(r.m._filt[1], -past, delta=0.1)   # in the gap
                self.assertEqual(r.out.pos[1], 0)
                # right of the monitor above (its last column; a gap beside it)
                right = FOUR[3][0] + FOUR[3][2] - 1
                at = r.glide(at, pt_for(1700, -450))
                r.run(1.0, state="unknown", pt=at)
                at = r.glide(at, pt_for(right - 14, -450), step=0.002)
                r.run(1.0, state="unknown", pt=at)
                self.assertLess(r.out.pos[0], right - 24)
                at = r.glide(at, pt_for(right + past, -450), step=0.002)
                r.run(1.0, state="unknown", pt=at)
                self.assertAlmostEqual(r.m._filt[0], right + past, delta=0.1)
                self.assertEqual(r.out.pos[0], right)
                self.assertEqual(r.yields(), [])
                self.assertEqual(r.out.snaps, 0)

    def test_unscaled_keeps_the_old_edge_behaviour(self):
        # HAND_MOUSE_SCALE_DEADZONE false: no pin, no filter snap (contrast)
        r = self.pushed((0.9, 0.45), params=reach(HAND_MOUSE_SCALE_DEADZONE=False), secs=0.3)
        self.assertLess(r.out.pos[0], 3199)
        self.assertLess(r.m._filt[0], 3199 - 1e-6)     # the filter still on its way


class StartOffsetEdgeTests(unittest.TestCase):
    def test_start_offsets_on_every_side_are_used_up_at_the_edge(self):
        # no bleed: only pushing past the edge may use the start offset up,
        # on each side and both axes
        for cur, pt, target, axis, edge in (
                ((3150, 450), (0.3, 0.45), (0.9, 0.45), 0, 3199),     # offset right
                ((-1580, 450), (0.7, 0.45), (0.1, 0.45), 0, -1600),   # offset left
                ((800, 880), (0.5, 0.25), (0.5, 0.9), 1, 899),        # offset down
                ((1000, -880), (0.5, 0.65), (0.5, 0.08), 1, -900)):   # offset up
            with self.subTest(cursor=cur):
                r = MRig(FOUR, params=reach(HAND_MOUSE_OFFSET_BLEED=0), cursor=cur)
                r.engage(pt=pt)
                self.assertGreater(abs(r.m._seed[axis]), 500)
                at = r.glide(pt, target)
                r.run(0.5, state="unknown", pt=at)
                self.assertEqual(r.m._seed[axis], 0.0)
                self.assertEqual(r.out.pos[axis], edge)
                self.assertEqual(r.yields(), [])

    def test_the_start_offset_bleeds_on_y_alone(self):
        r = MRig(FOUR, cursor=(800, 850))
        r.engage(pt=(0.5, 0.3))
        sx0, sy0 = r.m._seed
        self.assertGreater(sy0, 1000)
        at = r.glide((0.5, 0.3), (0.5, 0.2), step=0.004)    # up and back, x still
        at = r.glide(at, (0.5, 0.3), step=0.004)
        r.run(0.3, state="unknown", pt=at)
        sx1, sy1 = r.m._seed
        self.assertEqual(sx1, sx0)
        self.assertLess(sy1, sy0 - 150)
        self.assertGreater(sy1, 0)


class GainAndUnplugTests(unittest.TestCase):
    def test_gain_is_the_monitor_under_the_cursor(self):
        # mixed sizes: the reference is the monitor the cursor is on, not the primary
        span = hm.bounding_rect(TWO)
        for cur, mon in (((900, 500), TWO[0]), ((2400, 600), TWO[1])):
            with self.subTest(cursor=cur):
                r = MRig(TWO, cursor=cur)
                r.engage()
                self.assertEqual(r.m._gain, (span[2] / mon[2], span[3] / mon[3]))

    def test_a_real_move_near_the_snap_point_still_yields(self):
        # a monitor goes away AND the real mouse moved 50 px from where Windows
        # would have put the cursor: the fresh list does not explain that
        r = MRig(FOUR, cursor=(-800, 450))
        r.engage(pt=(0.5, 0.45))
        r.run(0.3, state="unknown", pt=(0.5, 0.45))
        r.out.unplug(2)
        x, y = r.out.pos
        self.assertEqual((x, y), (0, 450))              # where Windows put it
        r.out.pos = (x + 50, y)
        r.run(0.3, state="unknown", pt=(0.5, 0.45))
        self.assertEqual(r.m.last_reason, "you moved the mouse")

    def test_an_unplug_before_the_first_move_is_not_a_yield(self):
        r = MRig(FOUR, cursor=(-800, 450))
        pt = (0.5, 0.45)
        r.run(0.65, state="pinch", pt=pt)
        self.assertEqual(r.m.on_gesture({"type": "gesture", "name": "pinch_hold",
                                         "side": "Right", "pos": list(pt), "value": 0.6},
                                        r.t), "engaged")
        self.assertEqual(r.out.moves, [])
        r.out.unplug(2)                                 # before the cursor ever moved
        r.run(0.3, state="pinch", pt=pt)
        for _ in range(10):
            r.frame(state="unknown", pt=pt)
            if r.m.phase == hm.ENGAGED:
                break
        r.run(0.5, state="unknown", pt=pt)
        self.assertEqual(r.yields(), [])
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertTrue(any("the monitors changed while engaged (3 now)" in s for s in r.logs))
        self.assertTrue(r.out.moves)
        x, y = r.out.moves[0]
        self.assertLessEqual(abs(x - 0) + abs(y - 450), 8)   # starts where Windows put it


if __name__ == "__main__":
    unittest.main()
