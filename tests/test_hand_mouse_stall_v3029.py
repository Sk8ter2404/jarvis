"""v3.0.29 fixer: the hand mouse lets go across a JARVIS stall.

HAND_TRACK_STALE_S went from 15 s to 120 s, so the tracker now outlives a
JARVIS stall. When the listener resumes it reads the queued "hands" frames in
a burst, and HandMouse stamped each with the time it was processed: a hand
near its old spot was re-adopted, the cursor replayed stale motion and a
pinch in the backlog could click (or a held drag button stayed down through
the stall). Now:
  * a frame whose "t" is older than stale_frame_s (1.0 s) is dropped, the
    hand state cleared, and an engaged mouse disengaged (any held button
    released). "t" is the frame header's timestamp_ms, a WALL-clock stamp
    (core/handtrack_frames.py writes int(time.time() * 1000)) the tracker
    relays unchanged, so the age is measured on the wall clock too;
  * a gap with no frames at all longer than hand_gone_s disengages before the
    next frame can move or click (an older tracker that sends no "t");
  * the two-hand grab is stopped on a backlog frame;
  * drops are counted and logged at most once a minute, only when the count
    moved.

Round 2: round 1 measured the age against time.monotonic(), so against the
real wall-clock stamp every age came out negative and NOTHING was ever
dropped; its tests faked both sides on one monotonic scale and stayed green.
These fake the WALL clock (_wall_ms) and stamp "t" exactly the way
HandTrackFrames does, int(wall * 1000); RealClockTests use no fake at all.
Fakes only: no tracker, no cursor.
"""
from __future__ import annotations

import inspect
import os
import sys
import time
import unittest
from unittest import mock

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from core import hand_mouse as hm  # noqa: E402
from core import handtrack_frames as htf  # noqa: E402
from tests.test_hand_mouse import Rig, hand, msg  # noqa: E402

_WALL = [1_795_000_000.0]      # the fake wall clock, seconds since 1970


def _stamp(wall_s: float) -> int:
    """A frame's "t" exactly as HandTrackFrames.publish writes it."""
    return int(wall_s * 1000)


def _stamped(wall_s, *hands):
    m = msg(*hands)
    m["t"] = _stamp(wall_s)
    return m


class _Base(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(hm, "_wall_ms", side_effect=lambda: _WALL[0] * 1000.0)
        p.start()
        self.addCleanup(p.stop)
        _WALL[0] = 1_795_000_000.0


class StampClockTests(unittest.TestCase):
    """The producer and the consumer use the same clock."""

    def test_the_frame_writer_stamps_with_the_wall_clock(self):
        wall = inspect.signature(htf.HandTrackFrames.__init__).parameters["wall"]
        self.assertIs(wall.default, time.time)
        src = inspect.getsource(htf.HandTrackFrames._publish)
        self.assertIn("int(self._wall() * 1000)", src)

    def test_the_age_reads_the_wall_clock(self):
        with mock.patch.object(hm.time, "time", return_value=1_795_000_123.25):
            self.assertEqual(hm._wall_ms(), 1_795_000_123_250.0)

    def test_the_tracker_relays_the_stamp_and_stamps_idle_with_wall_time(self):
        try:
            from tools import hand_tracker_service as svc
        except Exception as e:          # pragma: no cover - CI has it
            self.skipTest(f"tracker module not importable: {e}")
        self.assertEqual(svc.hands_message(1234, 7, 640, 360, [])["t"], 1234)
        tracker = next(c for c in vars(svc).values()
                       if isinstance(c, type) and hasattr(c, "_idle"))
        self.assertIn("hands_message(int(time.time() * 1000)",
                      inspect.getsource(tracker._idle))

    def test_one_limit_for_the_mouse_and_the_skill(self):
        self.assertEqual(hm.Params().stale_frame_s, hm.STALE_FRAME_S)
        self.assertEqual(inspect.signature(hm.hands_msg_is_stale)
                         .parameters["limit_s"].default, hm.STALE_FRAME_S)
        # A clear margin over the live frame gaps (max 341 ms at 12.7 fps).
        self.assertGreaterEqual(hm.STALE_FRAME_S, 1.0)


class RealClockTests(unittest.TestCase):
    """No fake clock: a stamp written the HandTrackFrames way, now."""

    def test_a_frame_stamped_two_seconds_ago_is_stale(self):
        t = _stamp(time.time() - 2.0)
        age = hm.hands_msg_age_s({"type": "hands", "t": t})
        self.assertIsNotNone(age, "a real wall-clock stamp must get an age")
        self.assertGreater(age, 1.5)
        self.assertTrue(hm.hands_msg_is_stale({"type": "hands", "t": t}))

    def test_a_frame_stamped_now_is_fresh(self):
        t = _stamp(time.time())
        self.assertLess(hm.hands_msg_age_s({"type": "hands", "t": t}), 0.5)
        self.assertFalse(hm.hands_msg_is_stale({"type": "hands", "t": t}))


class MessageAgeTests(_Base):
    def test_age_from_the_tracker_stamp(self):
        now = _WALL[0]
        self.assertAlmostEqual(hm.hands_msg_age_s({"t": _stamp(now - 0.25)}), 0.25,
                               places=3)
        self.assertFalse(hm.hands_msg_is_stale({"t": _stamp(now - 0.25)}))
        self.assertTrue(hm.hands_msg_is_stale({"t": _stamp(now - 30.0)}))

    def test_frames_up_to_600ms_old_are_never_dropped(self):
        """Normal latency at 12.7 fps (frame gaps to ~340 ms, a busy box)."""
        for ms in range(0, 601, 10):
            m = _stamped(_WALL[0] - ms / 1000.0, hand(state="unknown"))
            self.assertFalse(hm.hands_msg_is_stale(m), f"{ms} ms old")
        r = Rig()
        r.engage()
        for i in range(40):
            _WALL[0] += 0.079                  # ~12.7 fps
            r.t += 0.079
            lag = (i % 7) * 0.1                # 0 .. 600 ms behind
            r.m.on_hands(_stamped(_WALL[0] - lag,
                                  hand(state="unknown", pt=(0.5 + 0.005 * i, 0.45))),
                         r.t)
        self.assertEqual(r.m.stale_dropped, 0)
        self.assertEqual(r.m.phase, hm.ENGAGED)

    def test_no_stamp_or_another_clock_is_fresh(self):
        self.assertIsNone(hm.hands_msg_age_s({}))
        self.assertIsNone(hm.hands_msg_age_s({"t": None}))
        self.assertIsNone(hm.hands_msg_age_s({"t": True}))
        self.assertIsNone(hm.hands_msg_age_s({"t": "junk"}))
        self.assertIsNone(hm.hands_msg_age_s({"t": float("nan")}))
        self.assertIsNone(hm.hands_msg_age_s("not a dict"))
        # A stamp on a different clock scale (monotonic ms since boot, as an
        # older writer might send): ~1.8e12 ms "old", far past the sane max.
        self.assertIsNone(hm.hands_msg_age_s({"t": 5_000_000.0}))
        self.assertFalse(hm.hands_msg_is_stale({"t": 5_000_000.0}))
        # The wall clock stepped back: a stamp from the "future" is fresh.
        self.assertIsNone(hm.hands_msg_age_s({"t": _stamp(_WALL[0] + 5.0)}))

    def test_only_hands_messages_are_judged(self):
        old = _stamp(_WALL[0] - 30.0)
        self.assertIsNone(hm.hands_msg_age_s({"type": "gesture", "t": old}))
        self.assertIsNotNone(hm.hands_msg_age_s({"type": "hands", "t": old}))

    def test_the_idle_message_is_fresh(self):
        """The tracker's "no hands" message, stamped when it is sent."""
        idle = {"type": "hands", "t": _stamp(_WALL[0] - 0.01), "seq": 0,
                "w": 640, "h": 360, "hands": []}
        self.assertFalse(hm.hands_msg_is_stale(idle))
        r = Rig()
        r.engage()
        r.t += 0.05
        r.m.on_hands(idle, r.t)
        self.assertEqual(r.m.stale_dropped, 0)


class StallTests(_Base):
    def _engaged(self):
        r = Rig()
        r.engage()
        return r

    def test_a_30s_stall_then_a_burst_disengages_and_never_clicks(self):
        r = self._engaged()
        moves_before = len(r.out.moves)
        # Frames queued during a 30 s stall: a quick pinch (a click) and
        # motion, all stamped 30 s ago, processed now in a burst.
        stalled_at = _WALL[0]
        _WALL[0] += 30.0
        r.t += 30.0
        for i, state in enumerate(["pinch", "pinch", "unknown", "unknown"]):
            r.t += 0.002
            r.m.on_hands(_stamped(stalled_at + i * 0.066,
                                  hand(state=state, pt=(0.6 + 0.01 * i, 0.5))),
                         r.t)
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertIn("late", r.m.last_reason)
        self.assertEqual(r.out.buttons, [], "a backlog pinch must never click")
        self.assertEqual(len(r.out.moves), moves_before,
                         "a backlog frame must never move the cursor")
        self.assertEqual(r.m.stale_dropped, 4)
        self.assertEqual(r.m.status()["stale_dropped"], 4)
        self.assertIn(("disengage", r.m.last_reason), r.cues)

    def test_a_held_drag_button_is_released(self):
        r = self._engaged()
        r.run(0.6, state="pinch")             # a pinch held past drag_hold_s
        self.assertEqual(r.out.buttons, ["down"], r.m.status())
        _WALL[0] += 20.0
        r.t += 20.0
        r.m.on_hands(_stamped(_WALL[0] - 20.0, hand(state="pinch")), r.t)
        self.assertEqual(r.out.buttons, ["down", "up"])
        self.assertEqual(r.m.phase, hm.IDLE)

    def test_a_gap_without_any_stamp_disengages_before_the_frame_acts(self):
        """An older tracker (no "t"): the frame-gap rule catches the stall."""
        r = self._engaged()
        r.t += 30.0
        r.m.on_hands(msg(hand(state="pinch")), r.t)
        r.t += 1 / 15
        r.m.on_hands(msg(hand(state="unknown")), r.t)
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertIn("no hand frames for 30", r.m.last_reason)
        self.assertEqual(r.out.buttons, [])

    def test_a_pinch_hold_in_the_backlog_does_not_engage(self):
        r = Rig()
        stalled_at = _WALL[0]
        _WALL[0] += 10.0
        for i in range(12):
            r.t += 0.002
            r.m.on_hands(_stamped(stalled_at + i * 0.066, hand(state="pinch")), r.t)
        self.assertTrue(r.hold_event().startswith("ignored"))
        self.assertEqual(r.m.phase, hm.IDLE)

    def test_fresh_frames_still_drive_the_cursor(self):
        r = self._engaged()
        before = len(r.out.moves)
        for i in range(10):
            _WALL[0] += 0.066
            r.t += 0.066
            r.m.on_hands(_stamped(_WALL[0] - 0.040,
                                  hand(state="unknown", pt=(0.5 + 0.02 * i, 0.45))),
                         r.t)
        self.assertEqual(r.m.phase, hm.ENGAGED)
        self.assertGreater(len(r.out.moves), before)
        self.assertEqual(r.m.stale_dropped, 0)

    def test_a_normal_hand_gone_gap_is_unchanged(self):
        """Under hand_gone_s between frames: still engaged."""
        r = self._engaged()
        r.t += 0.8
        r.m.on_hands(msg(hand(state="unknown")), r.t)
        self.assertEqual(r.m.phase, hm.ENGAGED)


class StaleLogTests(_Base):
    def test_drops_are_logged_once_a_minute_and_only_when_they_moved(self):
        lines = []
        r = Rig()
        r.m._log = lines.append
        stale = lambda: _stamped(_WALL[0] - 5.0, hand())    # noqa: E731
        for _ in range(3):
            r.t += 0.01
            r.m.on_hands(stale(), r.t)
        notes = [s for s in lines if s.startswith("dropped")]
        self.assertEqual(len(notes), 1, lines)              # the first one, at once
        self.assertIn("dropped 1 late hand frame", notes[0])
        r.t += 30.0
        r.m.tick(r.t)
        self.assertEqual(len([s for s in lines if s.startswith("dropped")]), 1)
        r.t += 31.0                                         # a minute after the note
        r.m.tick(r.t)
        notes = [s for s in lines if s.startswith("dropped")]
        self.assertEqual(len(notes), 2, lines)
        self.assertIn("dropped 2 late hand frame", notes[1])
        self.assertIn("3 since start", notes[1])
        r.t += 120.0                                        # nothing new: quiet
        r.m.tick(r.t)
        r.m.on_hands(_stamped(_WALL[0], hand()), r.t)
        self.assertEqual(len([s for s in lines if s.startswith("dropped")]), 2)


class SkillDropsTheTwoHandGrabTests(_Base):
    def test_a_backlog_frame_stops_the_two_hand_grab_and_skips_it(self):
        from tests._skill_harness import load_skill_isolated
        mod, _ = load_skill_isolated("hand_tracking", register=False)
        grab = mock.Mock()
        with mock.patch.object(mod, "_two_hand_enabled", return_value=True), \
             mock.patch.object(mod, "_get_two_hand", return_value=grab), \
             mock.patch.object(mod, "_two_hand", [grab]), \
             mock.patch.object(mod, "_mouse", [None]), \
             mock.patch.object(mod, "_publish_reticle"):
            mod._mouse_hands(_stamped(_WALL[0] - 30.0, hand()))
            grab.stop.assert_called_once()
            grab.on_hands.assert_not_called()
            # 600 ms late is normal latency, never a backlog.
            mod._mouse_hands(_stamped(_WALL[0] - 0.6, hand()))
            grab.on_hands.assert_called_once()


if __name__ == "__main__":
    unittest.main()
