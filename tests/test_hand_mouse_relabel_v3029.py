"""v3.0.29 round 2: the air mouse let go of a hand still in view (Kinect as main camera).

The tracker relays MediaPipe's Left/Right label per frame, and the label flips:
in the desktop's Kinect log of 2026-11-27, 31 of 253 pinches / fists (12%)
ended under the other label than they started. The tracker keeps such a hand
on the same track id, but the hand mouse keyed the engaged owner by label
alone, so a flip emptied the owner's side and hand_gone_s later it let go
("the hand left the view") with the hand still there.

And at the Kinect's 12.7 fps the longest frame gap (277-341 ms per 30 s) was
past track_gap_s (0.30 s): each such gap rebuilt the owner's hand from scratch,
and the rebuilt hand had to pass the ENTRY score / size again and be back near
where it vanished - a middling score or a quick move lost it.

Now a hand the tracker keeps on the same id (seen within id_keep_s) keeps its
hand-mouse track, under either label. Round 3: while ENGAGED the owner is
followed by its path (HandMouse._note_engaged, the gate_* Params; see
tests/test_hand_mouse_trajectory_v3029.py), so a hand where the owner's hand
could be IS the owner's whatever its label or id, and a hand outside that gate
never is. Fakes only: no tracker, no cursor.
"""
from __future__ import annotations

import os
import sys
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from core import hand_mouse as hm  # noqa: E402
from tools import handtrack_gestures as hg  # noqa: E402
from tests.test_hand_mouse import Rig, hand, msg  # noqa: E402

FPS = 12.7                          # the Kinect feed, live 2026-11-27


def _rig():
    r = Rig(fps=FPS)
    lines = []
    r.m._log = lines.append
    r.lines = lines
    r.engage()                      # the Right hand, tracker id 0
    return r


def _feed(r, secs, *hands_fn):
    """Frames for ``secs``; each hands_fn(i) -> a hand dict (or None)."""
    for i in range(max(1, round(secs * FPS))):
        r.t += 1.0 / FPS
        hs = [h for h in (fn(i) for fn in hands_fn) if h is not None]
        r.m.on_hands(msg(*hs), r.t)


class LimitTests(unittest.TestCase):
    def test_id_keep_is_inside_the_trackers_own_drop_window(self):
        p = hm.Params()
        # Under the tracker's TRACK_DROP_S: an id it re-issued to a NEW hand
        # is never taken for the old one.
        self.assertLess(p.id_keep_s, hg.TRACK_DROP_S)
        # Over the longest live frame gap on the Kinect (341 ms).
        self.assertGreaterEqual(p.id_keep_s, 0.35)


class RelabelTests(unittest.TestCase):
    def test_a_label_flip_does_not_let_go(self):
        r = _rig()
        moves = len(r.out.moves)
        # The same hand (id 0), now called Left, moving: 2 s, twice hand_gone_s.
        _feed(r, 2.0, lambda i: hand(side="Left", hid=0, state="unknown",
                                     pt=(0.5 + 0.004 * i, 0.45)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves), moves, "the cursor keeps following")
        self.assertEqual(r.m.side, "Left")
        self.assertGreater(r.m.status()["relabels"], 0)
        notes = [s for s in r.lines if s.startswith("still following")]
        self.assertEqual(len(notes), 1, r.lines)
        # ...and back: still the same hand.
        _feed(r, 1.5, lambda i: hand(side="Right", hid=0, state="unknown"))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Right")

    def test_a_flip_mid_drag_keeps_the_button_down(self):
        r = _rig()
        _feed(r, 0.7, lambda i: hand(side="Right", hid=0, state="pinch"))
        self.assertEqual(r.out.buttons, ["down"], r.m.status())
        _feed(r, 1.5, lambda i: hand(side="Left", hid=0, state="pinch",
                                     pt=(0.5 + 0.004 * i, 0.45)))
        self.assertEqual(r.out.buttons, ["down"], "a relabel must not drop the drag")
        self.assertEqual(r.m.sub, hm.DRAG)

    def test_both_labels_swapping_follows_the_owner(self):
        """Two hands, both relabelled at once: the cursor stays on the owner."""
        r = Rig(fps=FPS)
        r.m._log = lambda s: None
        other = lambda side: (lambda i: hand(side=side, hid=1, state="unknown",  # noqa: E731
                                             pt=(0.2, 0.6)))
        _feed(r, 0.65, lambda i: hand(side="Right", hid=0, state="pinch"),
              other("Left"))
        self.assertEqual(r.hold_event(), "engaged")
        _feed(r, 0.3, lambda i: hand(side="Right", hid=0, state="pinch"), other("Left"))
        _feed(r, 0.3, lambda i: hand(side="Right", hid=0, state="unknown"), other("Left"))
        self.assertEqual(r.m.phase, hm.ENGAGED)
        _feed(r, 2.0, lambda i: hand(side="Left", hid=0, state="unknown",
                                     pt=(0.5 + 0.004 * i, 0.45)),
              other("Right"))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Left")
        # The cursor went right with the owner, never to the other hand (x 0.2).
        xs = [x for x, _y in r.out.moves[-10:]]
        self.assertEqual(xs, sorted(xs))

    # Round 3 changed these two ON PURPOSE. They used to put the other hand
    # exactly where the owner's still hand vanished and expect it ignored for
    # its new id / its stale id; the path rule calls a hand on the owner's
    # spot the owner (the label and id are only hints). What must hold is
    # that a hand OFF the owner's path (2.5 hand sizes away, past a still
    # hand's gate) is never adopted, steers nothing and clicks nothing.
    def test_another_hand_on_the_other_label_is_not_adopted(self):
        r = _rig()
        moves = len(r.out.moves)
        # The owner (id 0) is gone; a hand with ANOTHER id shows up as Left,
        # pinching, 2.5 hand sizes away (the hand is 0.16 of the 480 px
        # frame height, so 0.3 of the 640 px width is 2.5 hand sizes).
        _feed(r, 1.5, lambda i: hand(side="Left", hid=1, pt=(0.8, 0.45),
                                     state="pinch" if i % 6 < 3 else "unknown"))
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "the hand left the view")
        self.assertEqual(len(r.out.moves), moves)
        self.assertEqual(r.out.buttons, [])

    def test_the_same_id_after_a_long_absence_is_a_new_hand(self):
        """Past id_keep_s the tracker may have given the id to someone else:
        the id no longer grants the owner's start slack, so a still owner's
        gate stays ~1.5 hand sizes and a hand 2.5 away is not the owner."""
        r = _rig()
        moves = len(r.out.moves)
        r.t += 0.6                                   # > id_keep_s, < hand_gone_s
        _feed(r, 1.5, lambda i: hand(side="Left", hid=0, pt=(0.8, 0.45),
                                     state="unknown"))
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(len(r.out.moves), moves)

    def test_two_hands_with_one_id_turn_the_id_rule_off(self):
        r = _rig()
        _feed(r, 1.5, lambda i: hand(side="Left", hid=0, state="unknown", pt=(0.3, 0.45)),
              lambda i: hand(side="Right", hid=0, state="unknown", pt=(0.5, 0.45)))
        self.assertEqual(r.m.side, "Right")
        self.assertEqual(r.m.phase, hm.ENGAGED)


class OwnerIdStealTests(unittest.TestCase):
    """Round-2 verifier: the tracker gives a stale track's id to ANY hand
    within match cost 4.0 (about 2.5 hand sizes under another label). The
    owner's hand missed for one frame as his other hand comes into view
    nearby: that hand inherits the owner's id. The owner's track must not
    follow the id there - the cursor would jump to the other hand and the
    owner's real hand, back with a new id, would be ignored. Kinect geometry:
    a 640x360 frame, the live limits (0.70 / 0.06), owner's hand ~0.085."""

    W, H = 640, 360

    def _msg(self, *hands):
        return {"type": "hands", "w": self.W, "h": self.H, "hands": list(hands)}

    def _feed(self, r, n, *hands_fn):
        for i in range(n):
            r.t += 1.0 / FPS
            r.m.on_hands(self._msg(*[h for h in (fn(i) for fn in hands_fn)
                                     if h is not None]), r.t)

    def _engaged(self, at=(0.60, 0.70)):
        p = hm.Params(box=(0.25, 0.40, 0.75, 0.98), min_score_on=0.70,
                      min_score_off=0.525, min_size_on=0.06, min_size_off=0.045)
        r = Rig(fps=FPS, params=p)
        r.lines = []
        r.m._log = r.lines.append
        own = lambda st: (lambda i: hand(side="Right", hid=0, state=st,  # noqa: E731
                                         pt=at, size=0.08))
        self._feed(r, round(0.65 * FPS), own("pinch"))
        self.assertEqual(r.hold_event(), "engaged")
        self._feed(r, round(0.3 * FPS), own("pinch"))
        self._feed(r, round(0.4 * FPS), own("unknown"))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.status())
        self.assertGreater(hm.hand_size(hand(pt=at, size=0.08), self.W, self.H),
                           p.min_size_on)
        return r

    def test_the_other_hand_taking_the_owners_id_does_not_take_the_cursor(self):
        r = self._engaged()
        x0 = r.out.pos[0]
        self._feed(r, 1, lambda i: None)                       # owner missed
        other = lambda i: hand(side="Left", hid=0, state="unknown",  # noqa: E731
                               pt=(0.51, 0.70), size=0.08)
        self._feed(r, 1, other)                                # inherits id 0
        owner = lambda i: hand(side="Right", hid=1, state="unknown",  # noqa: E731
                               pt=(0.60, 0.70), size=0.08)
        self._feed(r, 15, owner, other)                        # owner back, id 1
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Right", "the cursor stays on the owner's hand")
        self.assertIs(r.m._owner, r.m._tracks["Right"], "the real hand is re-adopted")
        self.assertEqual(r.m.status()["relabels"], 0)
        # 0.09 of the frame = ~350 px of cursor at this box: no jump at all.
        xs = [x for x, _y in r.out.moves]
        self.assertTrue(all(abs(x - x0) <= 30 for x in xs[-16:]), (x0, xs[-16:]))
        self.assertFalse([s for s in r.lines if s.startswith("still following")])

    def test_the_other_hand_1_25_hand_sizes_away_does_not_take_the_cursor(self):
        """Past the tracker's own near-flip radius (SIDE_FLIP_NEAR_HS = 1.0),
        inside v3.0.28's old reacquire radius (1.5): the round-3 sim's x 0.53
        case. The owner's gate admits it only as an unconfirmed jump, which
        the owner's own hand reappearing reverts."""
        r = self._engaged()
        hs_px = hm.hand_size(hand(pt=(0.6, 0.7), size=0.08), self.W, self.H) * self.H
        ox = 0.60 - 1.25 * hs_px / self.W
        x0 = r.out.pos[0]
        self._feed(r, 1, lambda i: None)
        other = lambda i: hand(side="Left", hid=0, state="unknown",  # noqa: E731
                               pt=(ox, 0.70), size=0.08)
        self._feed(r, 1, other)
        owner = lambda i: hand(side="Right", hid=1, state="unknown",  # noqa: E731
                               pt=(0.60, 0.70), size=0.08)
        self._feed(r, 15, owner, other)
        self.assertEqual(r.m.side, "Right")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        xs = [x for x, _y in r.out.moves]
        self.assertTrue(all(abs(x - x0) <= 30 for x in xs[-16:]), (x0, xs[-16:]))

    def test_a_flip_whose_first_frame_has_a_dipped_score_is_still_followed(self):
        """MediaPipe's score is its Left-vs-Right confidence: it dips on the
        very frames the label flips. A first flipped frame under the
        staying-usable score must not strand the owner's track on the old
        label for the rest of the flip."""
        r = self._engaged()
        dipped = r.m.p.min_score_off - 0.05
        self._feed(r, round(2.0 * FPS), lambda i: hand(
            side="Left", hid=0, state="unknown", pt=(0.60 + 0.002 * i, 0.70),
            size=0.08, score=dipped if i < 2 else 0.85))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Left")

    def test_a_flip_after_a_dipped_stretch_on_the_move_is_still_followed(self):
        """The position reference is the track's last SIGHTING: the owner's
        hand moved ~2 hand sizes while its score sat under the staying-usable
        limit (where the cursor's own reference stops updating), then flipped
        label where it now is."""
        r = self._engaged()
        dipped = r.m.p.min_score_off - 0.05
        self._feed(r, 10, lambda i: hand(side="Right", hid=0, state="unknown",
                                         pt=(0.60 + 0.01 * (i + 1), 0.70),
                                         size=0.08, score=dipped))
        self._feed(r, round(1.5 * FPS), lambda i: hand(
            side="Left", hid=0, state="unknown", pt=(0.70, 0.70), size=0.08))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Left")

    def test_the_still_hand_gate_is_the_trackers_near_flip_radius(self):
        """Round 3: relabel_hs (a fixed 1.0 hand sizes from the last sighting)
        became the owner's gate; a still hand's gate is the same radius."""
        p = hm.Params()
        self.assertLessEqual(p.gate_base_hs, hg.SIDE_FLIP_NEAR_HS)
        self.assertGreater(p.gate_base_hs, 0.5)  # a flip on the spot, with jitter

    def test_a_flip_on_the_spot_after_a_missed_frame_is_still_followed(self):
        """The genuine case: the same hand, relabelled where it was."""
        r = self._engaged()
        self._feed(r, 1, lambda i: None)
        self._feed(r, round(2.0 * FPS), lambda i: hand(
            side="Left", hid=0, state="unknown", pt=(0.60 + 0.002 * i, 0.70),
            size=0.08))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Left")
        self.assertGreater(r.m.status()["relabels"], 0)

    def test_a_phantom_with_the_owners_id_does_not_empty_the_owners_side(self):
        """A tiny phantom (the tracker's "size" under the staying-usable size,
        like a laptop webcam's 0.03 "Left" of 2026-11-06) that inherits the owner's
        id under the other label, right where the owner's hand was, is not
        followed; the owner's real hand (new id) is re-adopted."""
        r = self._engaged()
        phantom = lambda i: dict(hand(side="Left", hid=0, state="unknown",  # noqa: E731
                                      pt=(0.61, 0.70), size=0.08), size=0.03)
        self.assertLess(hm.hand_size(phantom(0), self.W, self.H), r.m.p.min_size_off)
        self._feed(r, 1, lambda i: None)
        self._feed(r, 1, phantom)
        owner = lambda i: hand(side="Right", hid=1, state="unknown",  # noqa: E731
                               pt=(0.60, 0.70), size=0.08)
        self._feed(r, round(2.0 * FPS), owner, phantom)
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Right")


class FrameGapTests(unittest.TestCase):
    """A long frame gap must not lose the hand: the same id within id_keep_s
    grants the owner's full start / turn slack, and the gated owner needs only
    the STAYING limits."""

    def test_a_340ms_gap_with_a_middling_score_keeps_the_hand(self):
        r = _rig()
        # Score 0.65: under the 0.80 entry limit, over the 0.60 exit one -
        # a usable hand that is already tracked.
        _feed(r, 0.5, lambda i: hand(side="Right", hid=0, state="unknown", score=0.65))
        self.assertEqual(r.m.phase, hm.ENGAGED)
        r.t += 0.34 - 1.0 / FPS                      # the live Kinect's longest gap
        _feed(r, 1.5, lambda i: hand(side="Right", hid=0, state="unknown", score=0.65,
                                     pt=(0.5 + 0.004 * i, 0.45)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)

    def test_a_340ms_gap_with_a_fast_move_keeps_the_hand(self):
        r = _rig()
        r.t += 0.34 - 1.0 / FPS
        # The hand moved ~2.2 hand sizes during the gap (a quick cursor move).
        _feed(r, 1.5, lambda i: hand(side="Right", hid=0, state="unknown",
                                     pt=(0.85, 0.45)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)

    def test_without_an_id_the_old_gap_rule_stands(self):
        """An older tracker (no id): past track_gap_s it is a new track."""
        r = Rig(fps=FPS)
        r.m._log = lambda s: None
        r.frame(state="unknown", hid=None)
        st = r.m._tracks["Right"]
        r.t += 0.34
        r.frame(state="unknown", hid=None)
        self.assertIsNot(r.m._tracks["Right"], st)


class GoneDetailTests(unittest.TestCase):
    """The let-go log line says what the latest frame held, so a live check
    can tell a lost hand from one under the limits (or relabelled)."""

    def test_a_hand_under_the_score_limit_is_named_in_the_log(self):
        r = _rig()
        _feed(r, 1.5, lambda i: hand(side="Right", hid=0, state="unknown", score=0.5))
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "the hand left the view")
        line = [s for s in r.lines if s.startswith("disengaged")][-1]
        self.assertIn("was the right hand", line)
        self.assertIn("Right (yours) id 0 score 0.50", line)
        self.assertIn("under the limits", line)

    def test_no_hand_at_all_says_so(self):
        r = _rig()
        for _ in range(20):
            r.empty()
        r.m.tick(r.t)
        line = [s for s in r.lines if s.startswith("disengaged")][-1]
        self.assertIn("latest frame: no hand", line)


if __name__ == "__main__":
    unittest.main()
