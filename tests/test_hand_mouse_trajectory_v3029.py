"""v3.0.29 round 3: the engaged owner is followed by its PATH, not its label.

Live on the Kinect (2026-11-27) MediaPipe's Left/Right label flipped on ~12%
of gestures with the same physical hand, its "score" (the Left-vs-Right
confidence) dipped exactly on the flipped frames, hands were in only 18-67% of
frames, and the tracker's _match hands a stale track's id to ANY hand within
match cost 4.0, so the other hand can inherit the owner's id while the owner
is missed. core/hand_mouse.HandMouse._note_engaged therefore follows the
owner's hand with a small predictor and a motion gate (Params gate_* /
pred_*): a hand continues the owner only inside its gate, a hand that plainly
continues another hand's path is never the owner, and a jump (accepted only
thanks to the miss-time slack) moves nothing until it is confirmed.

Kinect geometry: a 640x360 frame, the live limits (score 0.70 / 0.525, size
0.06 / 0.045), the live box, the owner's hand ~0.086 of the frame height.
Fakes only: no tracker, no cursor, no camera.
"""
from __future__ import annotations

import math
import os
import random
import sys
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from core import hand_mouse as hm  # noqa: E402
from tools import handtrack_gestures as hg  # noqa: E402
from tests.test_hand_mouse import Rig, hand  # noqa: E402

W, H = 640, 360
FPS = 12.7                          # the Kinect feed, live 2026-11-27
SIZE = 0.08                         # hand() builder size -> ~0.086 hand size here
HS = hm.hand_size(hand(size=SIZE), W, H)      # one hand size, frame-height units
HS_X = HS * H / W                   # ...in frame-width units


def _params():
    return hm.Params(box=(0.25, 0.40, 0.75, 0.98), min_score_on=0.70,
                     min_score_off=0.525, min_size_on=0.06, min_size_off=0.045)


def _msg(*hands):
    return {"type": "hands", "w": W, "h": H, "hands": [h for h in hands if h is not None]}


def _h(side="Right", hid=0, pt=(0.6, 0.7), state="unknown", score=0.9):
    return hand(side=side, hid=hid, state=state, pt=pt, size=SIZE, score=score)


class _Base(unittest.TestCase):
    def _feed(self, r, n, *fns):
        """``n`` frames; each fn(i) -> a hand dict or None (not in this frame)."""
        for i in range(n):
            r.t += 1.0 / r.fps
            r.m.on_hands(_msg(*(fn(i) for fn in fns)), r.t)

    def _engaged(self, at=(0.6, 0.7), fps=FPS):
        r = Rig(fps=fps, params=_params())
        r.lines = []
        r.m._log = r.lines.append
        self._feed(r, round(0.65 * fps), lambda i: _h(pt=at, state="pinch"))
        self.assertEqual(r.hold_event(), "engaged")
        self._feed(r, round(0.3 * fps), lambda i: _h(pt=at, state="pinch"))
        self._feed(r, round(0.4 * fps), lambda i: _h(pt=at))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.status())
        return r

    @staticmethod
    def _moved_px(r, since, ref):
        """The largest cursor distance from ``ref`` over moves[since:]."""
        return max([abs(x - ref[0]) + abs(y - ref[1])
                    for x, y in r.out.moves[since:]] or [0])


class GateLimitTests(unittest.TestCase):
    def test_the_gate_matches_the_trackers_own_radii(self):
        p = hm.Params()
        # A still hand's gate is the tracker's own "a label flip on a hand
        # that has not moved" radius; past it the tracker's id is a guess.
        self.assertLessEqual(p.gate_base_hs, hg.SIDE_FLIP_NEAR_HS)
        self.assertGreater(p.gate_base_hs, 0.5)        # a flip on the spot, with jitter
        # The miss-time slack grows at least until the tracker drops a track.
        self.assertGreaterEqual(p.gate_slack_horizon_s, hg.TRACK_DROP_S)
        self.assertLessEqual(p.gate_amax_still_hs, p.gate_amax_hs)
        self.assertGreaterEqual(p.jump_slack_confirms, 2)


class MovingFlipTests(_Base):
    def test_moving_through_a_missed_frame_then_relabelled_stays_engaged(self):
        """The owner's hand keeps moving (0.6 hand sizes a frame) through a
        missed frame and comes back ~1.2 hand sizes on, relabelled, with the
        SAME tracker id: it is the owner (round 2 required it within 1.0 hand
        size of the last sighting and declined it)."""
        r = self._engaged(at=(0.35, 0.7))
        xs = [0.35 + 0.6 * HS_X * (k + 1) for k in range(6)]
        self._feed(r, 6, lambda i: _h(pt=(xs[i], 0.7)))
        n, cx = len(r.out.moves), r.out.pos[0]
        self._feed(r, 1, lambda i: None)                       # missed
        x1 = xs[-1] + 1.2 * HS_X
        self._feed(r, round(2.0 * FPS), lambda i: _h(
            side="Left", pt=(x1 + 0.1 * HS_X * i, 0.7)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertEqual(r.m.side, "Left")
        self.assertGreater(r.m.status()["relabels"], 0)
        self.assertGreater(len(r.out.moves), n, "the cursor keeps following")
        self.assertGreater(r.out.pos[0], cx)


class StealTests(_Base):
    """The owner's still hand is missed 1-2 frames as the other hand, pinching,
    comes into view 1.25-2.0 hand sizes away (with the owner's id, or its
    own): first alone, then side by side with the owner's hand. No cursor
    jump, no button, the owner keeps the cursor. (v3.0.28 gave the cursor to
    a same-label thief in all 12 such sim cases, and clicked when it pinched.)"""

    def _case(self, thief_side, thief_dx, miss, thief_id):
        r = self._engaged()
        pos0, btn0, mv0 = r.out.pos, len(r.out.buttons), len(r.out.moves)
        own_id = 1 if thief_id == 0 else 0
        tx = 0.6 + thief_dx * HS_X
        thief = lambda i: _h(side=thief_side, hid=thief_id, pt=(tx, 0.7),  # noqa: E731
                             state="pinch" if i % 4 < 2 else "unknown")
        self._feed(r, miss, lambda i: None)
        self._feed(r, 1, thief)
        self._feed(r, 15, lambda i: _h(side="Right", hid=own_id), thief)
        return r, pos0, btn0, mv0

    def _check(self, thief_side, sign):
        for miss in (1, 2):
            for d in (1.25, 2.0):
                for thief_id in (0, 1):
                    with self.subTest(miss=miss, hand_sizes=d, thief_id=thief_id):
                        r, pos0, btn0, mv0 = self._case(thief_side, sign * d, miss, thief_id)
                        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30)
                        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                        st = r.m._tracks.get(r.m.side)
                        self.assertIs(st, r.m._owner)
                        self.assertAlmostEqual(st.pos[0], 0.6, places=3)

    def test_a_thief_on_the_other_label_neither_moves_nor_clicks(self):
        self._check("Left", -1)

    def test_a_thief_on_the_same_label_neither_moves_nor_clicks(self):
        # Both "Right": with the two side by side hands_by_side splits them by
        # x, so here the OWNER's hand is relabelled "Left" too.
        self._check("Right", +1)

    def test_a_thief_alone_right_by_the_owners_spot_after_a_miss(self):
        """Round-3 verify: the owner is missed 1-3 frames and the other hand,
        pinching, turns up ALONE 0.5-0.9 hand sizes from the owner's spot -
        inside the still-hand gate, so it used to be trusted at once, and when
        the owner came back it became "the other hand" for good (20 of 20
        sim runs clicked). The first sighting after a missed frame now waits
        for the next frame, which shows the owner back on its own path."""
        for side, sign in (("Left", -1), ("Right", +1)):
            for miss in (1, 2, 3):
                for d in (0.5, 0.7, 0.9):
                    for thief_id in (0, 1):
                        with self.subTest(side=side, miss=miss, hand_sizes=d,
                                          thief_id=thief_id):
                            r, pos0, btn0, mv0 = self._case(side, sign * d, miss, thief_id)
                            self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                            self.assertLessEqual(self._moved_px(r, mv0, pos0), 30)
                            self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                            st = r.m._tracks.get(r.m.side)
                            self.assertIs(st, r.m._owner)
                            self.assertAlmostEqual(st.pos[0], 0.6, places=3)


class JumpTests(_Base):
    def test_a_still_hand_jump_needs_two_confirmations(self):
        """A still owner, missed 3 frames, reappears 1.6 hand sizes away on its
        own id: the gate allows it (the id grants the start slack) but only
        the slack does, so it moves nothing for jump_slack_confirms more
        sightings."""
        r = self._engaged()
        self._feed(r, 3, lambda i: None)
        n = len(r.out.moves)
        far = lambda i: _h(pt=(0.6 + 1.6 * HS_X, 0.7))       # noqa: E731
        self._feed(r, 2, far)
        self.assertEqual(len(r.out.moves), n, "an unconfirmed jump moves nothing")
        self.assertEqual(r.m.status()["jumps"], 0)
        self._feed(r, 1, far)
        self.assertGreater(len(r.out.moves), n, "confirmed: the cursor follows")
        self.assertEqual(r.m.status()["jumps"], 1)
        self.assertTrue([s for s in r.lines if s.startswith("followed your hand")])
        self.assertEqual(r.m.phase, hm.ENGAGED)

    def test_a_jump_is_reverted_when_the_owners_hand_reappears(self):
        """The other hand inherits the owner's id 1.5 hand sizes away while
        the owner is missed (a jump, unconfirmed); next frame the owner's hand
        is back where it was: the jump was the other hand."""
        r = self._engaged()
        pos0, mv0 = r.out.pos, len(r.out.moves)
        thief = lambda i: _h(side="Left", hid=0, pt=(0.6 - 1.5 * HS_X, 0.7),  # noqa: E731
                             state="pinch")
        self._feed(r, 1, lambda i: None)
        self._feed(r, 1, thief)
        self._feed(r, 10, lambda i: _h(side="Right", hid=1), thief)
        self.assertEqual(r.m.status()["reverts"], 1)
        self.assertTrue([s for s in r.lines if s.startswith("kept your hand")])
        self.assertEqual(r.m.side, "Right")
        self.assertIs(r.m._tracks["Right"], r.m._owner)
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30)
        self.assertEqual(r.out.buttons, [])


    def test_a_sighting_awaiting_confirmation_keeps_its_id_slack(self):
        """The owner is missed 2 frames and comes back on its spot - the first
        sighting after a miss, so it waits for the next frame - then a 300 ms
        frame gap, and it is 1.8 hand sizes on, still on its tracker id. The
        start slack for "the tracker kept it on the id" counts from that
        sighting (the path's latest), not from the last TRUSTED one: without
        it a still hand's gate never reaches 1.8 and the hand is lost."""
        r = self._engaged()
        self._feed(r, 2, lambda i: None)
        self._feed(r, 1, lambda i: _h(hid=0))
        r.t += 0.30                              # a frame gap
        n = len(r.out.moves)
        self._feed(r, round(1.5 * FPS), lambda i: _h(hid=0, pt=(0.6 + 1.8 * HS_X, 0.7)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves), n)

    def test_the_jumps_own_hand_back_on_the_old_path_is_not_a_revert(self):
        """Round-3 verify: a still owner is missed 2 frames, ONE hand (on the
        owner's id) appears 1.5 hand sizes away - an unconfirmed jump - and
        then the same hand, still the only one, is 2 hand sizes on the OTHER
        side of the owner's spot. That is no evidence of another hand: no
        revert, no "someone else's" log, and as a still-hand slack jump on
        the old path it moves nothing until confirmed."""
        r = self._engaged()
        self._feed(r, 2, lambda i: None)
        self._feed(r, 1, lambda i: _h(hid=0, pt=(0.6 + 1.5 * HS_X, 0.7)))
        self.assertIsNotNone(r.m._path_alt)
        n = len(r.out.moves)
        back = lambda i: _h(hid=0, pt=(0.6 - 2.0 * HS_X, 0.7))     # noqa: E731
        self._feed(r, 1, back)
        self.assertEqual(r.m.status()["reverts"], 0)
        self.assertEqual(len(r.out.moves), n, "an unconfirmed jump moves nothing")
        self.assertFalse([s for s in r.lines if s.startswith("kept your hand")])
        self._feed(r, 3, back)
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves), n, "confirmed: the cursor follows")


class TwoHandTests(_Base):
    def test_crossing_a_resting_pinching_hand_never_clicks_it(self):
        """The owner sweeps past the other hand resting 1.2 hand sizes below
        its path, pinching now and then. At the crossing the tracker swaps
        their labels AND ids, and misses the owner on the closest frame."""
        r = self._engaged(at=(0.35, 0.7))
        oy = 0.7 + 1.2 * HS                              # 1.2 hand sizes below
        n = round(2.0 * FPS)
        xs = [0.35 + 0.30 * k / n for k in range(n)]
        closest = min(range(n), key=lambda k: abs(xs[k] - 0.5))

        def near(k):
            return abs(xs[k] - 0.5) < 1.5 * HS_X

        def owner(k):
            if k == closest:
                return None
            return _h(side="Left" if near(k) else "Right", hid=1 if near(k) else 0,
                      pt=(xs[k], 0.7))

        def other(k):
            return _h(side="Right" if near(k) else "Left", hid=0 if near(k) else 1,
                      pt=(0.5, oy), state="pinch" if k % 10 < 4 else "unknown")

        mv0 = len(r.out.moves)
        self._feed(r, round(0.6 * FPS), lambda i: _h(pt=(0.35, 0.7)), other)
        self._feed(r, n, owner, other)
        self.assertEqual(r.out.buttons, [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        ys = [y for _x, y in r.out.moves[mv0:]]
        y_other = 1079 * (oy - 0.40) / 0.58
        self.assertTrue(all(abs(y - y_other) > 60 for y in ys), "the cursor went to the other hand")
        xs_c = [x for x, _y in r.out.moves[mv0:]]
        self.assertEqual(xs_c, sorted(xs_c), "the cursor follows the owner's sweep")

    def test_two_hands_moving_together_keep_their_identity(self):
        """Both hands move side by side 1.5 hand sizes apart; each label flips
        on its own ~15% of frames, the owner is missed ~25% of frames and the
        other hand pinches. The cursor stays on the owner's row and never
        clicks."""
        rnd = random.Random(7)
        r = self._engaged(at=(0.40, 0.62))
        dy = 1.5 * HS
        n = round(4.0 * FPS)
        plan = [(rnd.random() < 0.15, rnd.random() < 0.15, rnd.random() < 0.25)
                for _ in range(n)]

        def x(k):
            return 0.40 + 0.20 * math.sin(k / n * 2 * math.pi)

        def owner(k):
            flip, _f2, missed = plan[k]
            if missed:
                return None
            return _h(side="Left" if flip else "Right", hid=0, pt=(x(k), 0.62))

        def other(k):
            _f1, flip, _m = plan[k]
            return _h(side="Right" if flip else "Left", hid=1,
                      pt=(x(k) + 0.5 * HS_X, 0.62 + dy),
                      state="pinch" if k % 12 < 5 else "unknown")

        mv0 = len(r.out.moves)
        self._feed(r, round(0.5 * FPS), lambda i: _h(pt=(0.40, 0.62)),
                   lambda i: _h(side="Left", hid=1, pt=(0.40 + 0.5 * HS_X, 0.62 + dy)))
        self._feed(r, n, owner, other)
        self.assertEqual(r.out.buttons, [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        y_owner = 1079 * (0.62 - 0.40) / 0.58
        ys = [y for _x, y in r.out.moves[mv0:]]
        self.assertGreater(len(ys), 10)
        self.assertTrue(all(abs(y - y_owner) < 60 for y in ys), (round(y_owner), ys))


class KeepLimitTests(_Base):
    def test_after_a_dipped_score_the_owner_needs_only_the_staying_limits(self):
        """A flip-frame score dip under the staying limit, then a middling
        score (over the staying 0.525, under the entry 0.70): the gated owner
        keeps driving; it never has to re-pass the entry score."""
        r = self._engaged()
        self._feed(r, 2, lambda i: _h(score=0.45))
        n = len(r.out.moves)
        self._feed(r, round(1.5 * FPS), lambda i: _h(
            pt=(0.6 + 0.004 * i, 0.7), score=0.62))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves), n)


class FrameRateTests(_Base):
    def test_30_fps_with_flips_dips_and_misses_keeps_the_hand(self):
        """The future Kinect publisher's 30 fps: 10 s of motion with 12% label
        flips (score 0.55-0.65 on those frames) plus one flip that lasts
        1.6 s (longer than hand_gone_s, as live), 30% missed frames and two
        300 ms gaps; the tracker keeps the hand on id 0."""
        rnd = random.Random(3)
        fps = 30.0
        r = self._engaged(fps=fps)
        n0 = len(r.out.moves)
        for k in range(int(10 * fps)):
            r.t += 1.0 / fps
            if k in (90, 200):
                r.t += 0.3
            if rnd.random() < 0.30:
                r.m.on_hands(_msg(), r.t)
                continue
            flip = rnd.random() < 0.12 or 120 <= k < 168
            pt = (0.5 + 0.15 * math.sin(k / 40.0), 0.7 + 0.08 * math.cos(k / 55.0))
            r.m.on_hands(_msg(_h(side="Left" if flip else "Right", pt=pt,
                                 score=rnd.uniform(0.55, 0.65) if flip else 0.9)), r.t)
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves) - n0, 100)


class LetGoTests(_Base):
    def test_the_owner_leaving_lets_go_with_the_other_hand_still_in_view(self):
        """The other hand rests 1.3 hand sizes from the owner, pinching, seen
        side by side with it. The owner's hand leaves: let go within ~1.6 s
        (hand_gone_s 1.0 + a frame), and the other hand never clicks - even
        though a still owner's gate reaches it after ~0.35 s missed."""
        r = self._engaged()
        other = lambda i: _h(side="Left", hid=1, pt=(0.6 - 1.3 * HS_X, 0.7),  # noqa: E731
                             state="pinch" if i % 8 < 3 else "unknown")
        self._feed(r, round(1.0 * FPS), lambda i: _h(), other)
        t_left = r.t
        btn0 = len(r.out.buttons)
        for i in range(round(3.0 * FPS)):
            r.t += 1.0 / FPS
            r.m.on_hands(_msg(other(i)), r.t)
            r.m.tick(r.t)
            if r.m.phase == hm.IDLE:
                break
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertLessEqual(r.t - t_left, 1.6)
        self.assertEqual(r.m.last_reason, "the hand left the view")
        self.assertEqual(r.out.buttons[btn0:], [])
        line = [s for s in r.lines if s.startswith("disengaged")][-1]
        self.assertIn("your hand's gate", line)

    def _leave_with_other(self, r, other, n_before=round(1.0 * FPS)):
        """Owner and the other hand side by side, then only ``other(t)``
        (seconds since the owner left) with tick() as the listener runs it.
        Returns (seconds to let go, or None, and the button count before)."""
        self._feed(r, n_before, lambda i: _h(), lambda i: other(-1.0))
        t_left, btn0 = r.t, len(r.out.buttons)
        for i in range(round(3.0 * FPS)):
            r.t += 1.0 / FPS
            r.m.on_hands(_msg(other(r.t - t_left)), r.t)
            r.m.tick(r.t)
            if r.m.phase == hm.IDLE:
                return r.t - t_left, btn0
        return None, btn0

    def test_a_proven_other_walking_onto_the_owners_spot_is_not_adopted(self):
        """Round-3 verify: the owner leaves; the other hand, seen side by side
        with it, then walks onto the owner's last spot. Past the tracker's
        track-drop time the owner's path is only a remembered spot, so a hand
        that the other hand's live path also explains is not the owner's: it
        lets go within ~1.6 s and never clicks."""
        r = self._engaged()
        x0 = 0.6 - 2.5 * HS_X

        def other(t):
            if t < 0.45:
                x = x0
            else:
                x = min(0.6, x0 + (0.6 - x0) * (t - 0.45) / 0.25)
            return _h(side="Left", hid=1, pt=(x, 0.7),
                      state="pinch" if int(t * FPS) % 8 < 3 else "unknown")
        took, btn0 = self._leave_with_other(r, other)
        self.assertIsNotNone(took, "it never let go")
        self.assertLessEqual(took, 1.6)
        self.assertEqual(r.out.buttons[btn0:], [])

    def test_a_hand_back_on_its_spot_keeps_the_mouse_alive(self):
        """A still owner missed for ~0.87 s comes back on its own spot - the
        first sighting after a miss, so it steers / clicks only after the
        next frame - and the next frame is missed again. The hand-gone clock
        counted the sighting: still engaged, and the hand drives again."""
        r = self._engaged()
        self._feed(r, 11, lambda i: None)
        self._feed(r, 1, lambda i: _h())
        self._feed(r, 1, lambda i: None)
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        n = len(r.out.moves)
        self._feed(r, 4, lambda i: _h(pt=(0.6 + 0.01 * (i + 1), 0.7)))
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertGreater(len(r.out.moves), n)

    def test_a_frame_gap_past_hand_gone_does_not_re_adopt(self):
        """Round-3 verify: the owner is missed ~0.85 s, then a 300 ms frame
        gap straddles hand_gone_s and the first frame after it holds a hand,
        pinching, right on the owner's spot. Live, tick() runs only on a 1 s
        socket timeout, so that frame is what decides: it is the first
        sighting after a miss, not a trusted one, and it is past the limit,
        so it lets go there - no re-adoption, no click."""
        r = self._engaged()
        t_seen = r.t
        self._feed(r, 11, lambda i: None)
        btn0, n = len(r.out.buttons), len(r.out.moves)
        r.t += 0.30                              # a frame gap
        self._feed(r, 1, lambda i: _h(hid=0, state="pinch"))
        self.assertGreaterEqual(r.t - t_seen, r.m.p.hand_gone_s)
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertEqual(r.m.last_reason, "the hand left the view")
        self.assertEqual(len(r.out.moves), n)
        self.assertEqual(r.out.buttons[btn0:], [])

    def test_a_small_phantom_on_a_real_hands_track_is_never_the_owner(self):
        """Round-3 verify: the tracker's "size" is a per-track average, so a
        phantom (0.03 of the frame) that inherits the owner's track id reads
        ~0.05 - over the 0.045 staying limit - for several frames. The owner
        leaves and such a phantom sits on its spot, pinching: judged by its
        own landmarks it is not a real hand, so it lets go and never clicks."""
        r = self._engaged()

        def phantom(i):
            h = _h(hid=0, state="pinch" if i % 6 < 3 else "unknown")
            cx, cy = 0.6, 0.7
            h["lm"] = [[cx + (x - cx) * 0.35, cy + (y - cy) * 0.35, z] for x, y, z in h["lm"]]
            h["size"] = 0.05
            return h
        self.assertLess(hm.hand_size({"lm": phantom(0)["lm"]}, W, H), 0.035)
        btn0, t_left = len(r.out.buttons), r.t
        self._feed(r, 1, lambda i: None)
        for i in range(round(3.0 * FPS)):
            r.t += 1.0 / FPS
            r.m.on_hands(_msg(phantom(i)), r.t)
            r.m.tick(r.t)
            if r.m.phase == hm.IDLE:
                break
        self.assertEqual(r.m.phase, hm.IDLE)
        self.assertLessEqual(r.t - t_left, 1.6)
        self.assertEqual(r.out.buttons[btn0:], [])


class OpenIdentityTests(_Base):
    """v3.0.29 round 5 (HandMouse._note_engaged rules 4-6). Round-4 recheck:
    the owner missed a few frames, then the ONLY hand in view was either the
    owner right by a resting proven other hand (the other hand's track took
    it, was dragged onto the owner, and the next two-hand frame swapped the
    two for good: 20 of 20 sim runs clicked with the other hand) or a thief
    right by the owner's spot for 2-3 frames (its second sighting confirmed
    it as the owner: 20 of 20 clicked). v3.0.28: 0-14 of 20."""

    PAIRS = (("Right", "Left"), ("Right", "Right"))     # (owner, other) labels

    def _beside_a_resting_other(self, owner_side, other_side):
        """Engaged; the owner moves 2.6 hand sizes right of a resting other
        hand (proven: seen side by side with it for 2 s)."""
        qx = 0.40
        ox = qx + 2.6 * HS_X
        r = self._engaged(at=(ox, 0.7))
        self._feed(r, round(2.0 * FPS),
                   lambda i: _h(side=owner_side, hid=0, pt=(
                       ox + 0.4 * HS_X * math.sin(2 * math.pi * i / FPS), 0.7)),
                   lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7)))
        self.assertTrue(any(t.proven for t in r.m._others))
        return r, qx

    def test_the_owner_back_alone_by_a_resting_other_hand_keeps_the_cursor(self):
        """The owner is missed 1-4 frames (only the other hand in view),
        then is the only hand, 0.5-0.9 hand sizes from the resting other
        hand, then both are in view and the other hand pinches. No button,
        and the owner keeps the cursor: moving the other hand moves nothing."""
        for owner_side, other_side in self.PAIRS:
            for miss in (1, 2, 4):
                for d in (0.5, 0.7, 0.9):
                    with self.subTest(labels=(owner_side, other_side), miss=miss,
                                      hand_sizes=d):
                        r, qx = self._beside_a_resting_other(owner_side, other_side)
                        tx = qx + d * HS_X * math.cos(0.3)
                        ty = 0.7 + d * HS * math.sin(0.3)
                        btn0 = len(r.out.buttons)
                        other = lambda i, q=qx, s=other_side: _h(  # noqa: E731
                            side=s, hid=1, pt=(q, 0.7),
                            state="pinch" if i % 6 < 4 else "unknown")
                        self._feed(r, miss, lambda i, q=qx, s=other_side: _h(
                            side=s, hid=1, pt=(q, 0.7)))
                        self._feed(r, 1, lambda i: _h(side=owner_side, hid=0, pt=(tx, ty)))
                        self._feed(r, 20, lambda i: _h(side=owner_side, hid=0, pt=(tx, ty)),
                                   other)
                        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
                        self.assertAlmostEqual(r.m._owner.pos[0], tx, places=3)
                        pos0, mv0 = r.out.pos, len(r.out.moves)
                        self._feed(r, 6, lambda i: _h(side=owner_side, hid=0, pt=(tx, ty)),
                                   lambda i, q=qx, s=other_side: _h(
                                       side=s, hid=1, pt=(q - 0.008 * (i + 1), 0.7)))
                        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                                             "the cursor follows the other hand")

    def _thief_alone(self, k, d, alone, pinch=lambda i: i % 6 < 4):
        """Engaged, still owner at (0.6, 0.7) alone; missed ``k`` frames; then
        a pinching thief ``d`` hand sizes away is the only hand for ``alone``
        frames, then both are in view."""
        r = self._engaged()
        btn0 = len(r.out.buttons)
        tx, ty = 0.6 + d * HS_X * math.cos(2.0), 0.7 + d * HS * math.sin(2.0)
        thief = lambda i: _h(side="Left", hid=1, pt=(tx, ty),  # noqa: E731
                             state="pinch" if pinch(i) else "unknown")
        self._feed(r, k, lambda i: None)
        self._feed(r, alone, thief)
        self._feed(r, 16, lambda i: _h(side="Right", hid=0), lambda i: thief(i + alone))
        return r, btn0, tx, ty

    def test_a_thief_alone_for_two_or_three_frames_is_reverted(self):
        """A still owner is missed 1-3 frames; a pinching thief 0.5-0.9 hand
        sizes away is the only hand for 2-3 frames (its second sighting
        confirms it), then the owner is back beside it: the confirmed return
        was the thief's. No button, no lasting swap."""
        for k in (1, 2, 3):
            for d in (0.5, 0.7, 0.9):
                for alone in (2, 3):
                    with self.subTest(miss=k, hand_sizes=d, alone=alone):
                        r, btn0, tx, ty = self._thief_alone(k, d, alone)
                        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
                        self.assertAlmostEqual(r.m._owner.pos[0], 0.6, places=3)
                        self.assertGreaterEqual(r.m.status()["reverts"], 1)
                        pos0, mv0 = r.out.pos, len(r.out.moves)
                        self._feed(r, 6, lambda i: _h(side="Right", hid=0),
                                   lambda i: _h(side="Left", hid=1, pt=(tx + 0.008 * (i + 1), ty)))
                        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                                             "the cursor follows the thief")

    def test_a_thief_alone_by_a_missed_moving_owner_is_reverted(self):
        """The stop / carry-on alternatives rank the owner's MAIN path only.
        The owner moves (1 hand size/s, or 3), is missed 3 frames, and a
        pinching thief turns up alone half a hand size ahead of it (the
        slow owner) or behind it, near where it was last seen (the fast
        one), for 2-3 frames; then both are in view. The pre-jump and
        pre-miss hypotheses are ranked by their own prediction, so the
        return is still found to be the thief's: no button, no lasting
        swap (with those alternatives on every path: 24 of 24 clicked)."""
        for speed, rel, alones in ((1.0, 0.0, (3,)), (3.0, math.pi, (2, 3))):
            for heading in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                for alone in alones:
                    for tid, tside in ((1, "Left"), (0, "Right")):
                        with self.subTest(speed=speed, heading=heading, alone=alone,
                                          thief=(tid, tside)):
                            self._thief_by_a_moving_owner(speed, heading, rel, alone,
                                                          tid, tside)

    def _thief_by_a_moving_owner(self, speed, heading, rel, alone, tid, tside):
        r = self._engaged()
        x, y = 0.6, 0.7
        vx = speed * HS_X / FPS * math.cos(heading)
        vy = speed * HS / FPS * math.sin(heading)
        for _ in range(13):
            x, y = x + vx, y + vy
            self._feed(r, 1, lambda i, x=x, y=y: _h(pt=(x, y)))
        btn0 = len(r.out.buttons)
        for _ in range(3):                  # missed, slowing down
            vx, vy = 0.8 * vx, 0.8 * vy
            x, y = x + vx, y + vy
            self._feed(r, 1, lambda i: None)
        a = heading + rel
        tx, ty = x + 0.5 * HS_X * math.cos(a), y + 0.5 * HS * math.sin(a)
        for k in range(16):
            vx, vy = 0.8 * vx, 0.8 * vy
            x, y = x + vx, y + vy
            thief = lambda i, k=k: _h(side=tside, hid=tid, pt=(tx, ty),  # noqa: E731
                                      state="pinch" if k % 6 < 4 else "unknown")
            if k < alone:
                self._feed(r, 1, thief)
            else:
                self._feed(r, 1, lambda i, x=x, y=y: _h(pt=(x, y)), thief)
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], x, places=3)
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: _h(pt=(x, y)),
                   lambda i: _h(side=tside, hid=tid, pt=(tx + 0.008 * (i + 1), ty)))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30, "the cursor follows the thief")

    def test_a_pinch_begun_on_a_reverted_return_never_clicks(self):
        """One hand only (nothing holds a pinch back): a thief is the only
        hand for 5 frames after the owner's miss and its pinch starts; then
        the owner is back beside it. The revert drops that pinch without a
        click (it does not 'release' into one) and restores the owner's own
        hand state."""
        for d in (0.5, 0.9):
            with self.subTest(hand_sizes=d):
                r, btn0, _tx, _ty = self._thief_alone(2, d, 5, pinch=lambda i: True)
                self.assertGreaterEqual(r.m.status()["reverts"], 1)
                self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                self.assertEqual(r.m.sub, hm.FREE)
                self.assertNotEqual(r.m._owner.state, "pinch")
                self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)

    def test_no_new_pinch_starts_while_the_owner_is_unresolved(self):
        """Another hand was seen with the owner (so it is about), then both
        are missed; a thief turns up alone by the owner's spot, pinching,
        for 5 frames (0.39 s). Its return is confirmed by its 2nd sighting
        and its pinch by its 4th, but the owner's identity is still open, so
        no pinch starts (HandMouse.RETURN_HOLD_S); then the owner is back
        beside it: reverted, no click, and the owner keeps the cursor. A
        drag the owner already holds is not cut by the same kind of miss."""
        r = self._engaged()
        self._feed(r, round(1.0 * FPS), lambda i: _h(),
                   lambda i: _h(side="Left", hid=2, pt=(0.6 - 3.0 * HS_X, 0.7)))
        btn0 = len(r.out.buttons)
        tx = 0.6 + 0.6 * HS_X
        thief = lambda i: _h(side="Left", hid=1, pt=(tx, 0.7), state="pinch")  # noqa: E731
        self._feed(r, 2, lambda i: None)
        subs = []
        for i in range(5):
            self._feed(r, 1, thief)
            subs.append((r.m._owner_seen, r.m._owner.state, r.m.sub))
        self.assertIn((True, "pinch", hm.FREE), subs, "the pinch was never held back")
        self.assertNotIn(hm.PENDING, [s for _a, _b, s in subs])
        self._feed(r, 10, lambda i: _h(), thief)
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], 0.6, places=3)
        self.assertGreaterEqual(r.m.status()["reverts"], 1)
        # an already-held drag goes on through a miss and a lone return
        self._feed(r, round(0.6 * FPS), lambda i: _h(state="pinch"),
                   lambda i: _h(side="Left", hid=2, pt=(0.6 - 3.0 * HS_X, 0.7)))
        self.assertEqual(r.m.sub, hm.DRAG)
        self._feed(r, 2, lambda i: None)
        self._feed(r, 4, lambda i: _h(state="pinch", pt=(0.6 + 0.01 * (i + 1), 0.7)))
        self.assertEqual(r.m.sub, hm.DRAG)
        self.assertTrue(r.m.button_down())

    def test_the_owner_gliding_to_a_stop_by_a_resting_other_hand_keeps_the_cursor(self):
        """Round-5 verify: the owner moves fast (~3.2 hand sizes/s) straight
        at a resting proven other hand and stops 0.6-0.8 hand sizes short;
        the tracker misses it 3-4 frames (only the other hand in view), then
        only one hand is seen at a time for 2-4 frames (the owner first),
        then both, and the other hand pinches. The owner's path coasts on
        past where it stopped, onto the other hand, so the other hand's own
        sightings fit it as well as the owner's do: still no button, and the
        owner keeps the cursor (round 5: 60 of 60 sim runs clicked with the
        other hand at 0.6 hand sizes; v3.0.28 under fixed labels: 0)."""
        for owner_side, other_side in self.PAIRS:
            for d in (0.6, 0.7, 0.8):
                for miss in (3, 4):
                    for lone in (2, 3, 4):
                        with self.subTest(labels=(owner_side, other_side), hand_sizes=d,
                                          miss=miss, lone=lone):
                            self._glide_stop(owner_side, other_side, d, miss,
                                             "".join("10"[i % 2] for i in range(lone)))

    def test_the_owner_back_at_its_stop_after_a_long_miss_keeps_the_cursor(self):
        """The same glide and stop, but the owner stays missed longer: 4
        frames, then the other hand alone for 3-5 more (by then the owner's
        path is only a remembered spot, gate_slack_horizon_s), then the
        owner alone for 1-3 frames, the other alone once, then both. A still
        proven hand that fits the owner's sighting worse than the owner's
        stop does must not take it: no button, the owner keeps the cursor."""
        for owner_side, other_side in self.PAIRS:
            for d in (0.6, 0.7, 0.8):
                for others in (3, 5):
                    for mine in (1, 3):
                        with self.subTest(labels=(owner_side, other_side), hand_sizes=d,
                                          others=others, owner=mine):
                            self._glide_stop(owner_side, other_side, d, 4,
                                             "0" * others + "1" * mine + "0")

    def _glide_stop(self, owner_side, other_side, d, miss, lone):
        """Beside a resting proven other hand, the owner glides 8 frames
        (~3.2 hand sizes/s) at it and stops ``d`` hand sizes short; it is
        missed ``miss`` frames (the other hand in view); then one hand per
        frame by ``lone`` ("1" the owner, "0" the other); then both, the
        other pinching. Asserts no button and that the owner keeps the
        cursor."""
        r, qx = self._beside_a_resting_other(owner_side, other_side)
        ox = qx + 2.6 * HS_X
        tx = qx + d * HS_X * math.cos(0.3)
        ty = 0.7 + d * HS * math.sin(0.3)
        mine = lambda i: _h(side=owner_side, hid=0, pt=(tx, ty))  # noqa: E731
        rest = lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7))  # noqa: E731
        self._feed(r, 8, lambda i: _h(side=owner_side, hid=0, pt=(
            ox + (tx - ox) * (i + 1) / 8, 0.7 + (ty - 0.7) * (i + 1) / 8)), rest)
        btn0 = len(r.out.buttons)
        self._feed(r, miss, rest)
        for b in lone:
            self._feed(r, 1, mine if b == "1" else rest)
        self._feed(r, 20, mine, lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7),
                                             state="pinch" if i % 6 < 4 else "unknown"))
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], tx, places=3)
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, mine, lambda i: _h(side=other_side, hid=1,
                                            pt=(qx - 0.008 * (i + 1), 0.7)))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                             "the cursor follows the other hand")

    def test_the_owner_back_just_outside_its_gate_by_a_resting_other_hand_keeps_the_cursor(self):
        """As the test above, closer in: the owner is missed 2 frames, then
        is the only hand 0.3-0.4 hand sizes from the resting other hand -
        just outside its own gate (which keeps growing while it is missed)
        but inside gate_cap_hs. The ambiguity is kept out to gate_cap_hs, so
        the next two-hand frame still settles it: no button, the owner keeps
        the cursor."""
        for owner_side, other_side in self.PAIRS:
            for d in (0.3, 0.4):
                with self.subTest(labels=(owner_side, other_side), hand_sizes=d):
                    r, qx = self._beside_a_resting_other(owner_side, other_side)
                    tx = qx + d * HS_X * math.cos(0.3)
                    ty = 0.7 + d * HS * math.sin(0.3)
                    mine = lambda i, s=owner_side, x=tx, y=ty: _h(  # noqa: E731
                        side=s, hid=0, pt=(x, y))
                    btn0 = len(r.out.buttons)
                    self._feed(r, 2, lambda i, q=qx, s=other_side: _h(
                        side=s, hid=1, pt=(q, 0.7)))
                    self._feed(r, 1, mine)
                    self._feed(r, 20, mine, lambda i, q=qx, s=other_side: _h(
                        side=s, hid=1, pt=(q, 0.7),
                        state="pinch" if i % 6 < 4 else "unknown"))
                    self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                    self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                    self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
                    self.assertAlmostEqual(r.m._owner.pos[0], tx, places=3)

    def test_the_owner_passing_a_resting_other_hand_while_missed_keeps_the_cursor(self):
        """Round-6 verify: the owner moves at ~3 hand sizes/s past a resting
        proven other hand, 0.5-0.6 hand sizes above it, and the tracker
        misses it 4-6 frames while it passes (only the other hand in view);
        then one hand per frame (alternating, or the owner only), still
        moving on, then both, and the other hand pinches. The owner's
        decaying prediction stays behind it, so its own lone sightings
        were as close to the resting hand as to that prediction and went
        to the other hand's track; the next two-hand frame swapped the two
        and the other hand's pinch clicked (round 6: 20 of 20 sim runs in
        these cells; v3.0.28 under fixed labels: 0). A missed MOVING owner
        may have carried on at its own speed (_Path.fit stop): no button,
        the cursor follows the owner's lone sightings, and no lasting
        swap."""
        for owner_side, other_side in self.PAIRS:
            for dy in (0.5, 0.6):
                for miss in (4, 5, 6):
                    for lone in ("10", "1010", "1100", "11"):
                        with self.subTest(labels=(owner_side, other_side), hand_sizes=dy,
                                          miss=miss, lone=lone):
                            self._pass_by(owner_side, other_side, dy, miss, lone)

    def _pass_by(self, owner_side, other_side, dy, miss, lone, speed=3.0, start=1.0):
        """Beside a resting proven other hand, the owner rises ``dy`` hand
        sizes and moves left past it at ``speed`` hand sizes/s; it is missed
        ``miss`` frames from ``start`` hand sizes before the other hand (the
        other hand in view); then one hand per frame by ``lone`` ("1" the
        owner, "0" the other), the owner moving on; then both (the owner
        moving 4 more frames, then still), the other pinching."""
        r, qx = self._beside_a_resting_other(owner_side, other_side)
        ox = qx + 2.6 * HS_X
        oy = 0.7 + dy * HS
        rest = lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7))  # noqa: E731
        for k in range(6):
            self._feed(r, 1, lambda i, y=0.7 + (oy - 0.7) * (k + 1) / 6: _h(
                side=owner_side, hid=0, pt=(ox, y)), rest)
        step = speed * HS_X / FPS
        x = ox
        while x > qx + start * HS_X:
            x -= step
            self._feed(r, 1, lambda i, x=x: _h(side=owner_side, hid=0, pt=(x, oy)), rest)
        btn0 = len(r.out.buttons)
        x0 = r.out.pos[0]
        for _ in range(miss):
            x -= step
            self._feed(r, 1, rest)
        for b in lone:
            x -= step
            self._feed(r, 1, (lambda i, x=x: _h(side=owner_side, hid=0, pt=(x, oy)))
                       if b == "1" else rest)
        if lone.count("1") >= 2:            # confirmed by its own lone sightings
            self.assertLess(r.out.pos[0], x0 - 100, "the cursor froze")
        for k in range(20):
            if k < 4:
                x -= step
            self._feed(r, 1, lambda i, x=x: _h(side=owner_side, hid=0, pt=(x, oy)),
                       lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7),
                                    state="pinch" if i % 6 < 4 else "unknown"))
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], x, places=3)
        self.assertLess(r.out.pos[0], x0 - 100, "the cursor did not follow the owner")
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: _h(side=owner_side, hid=0, pt=(x, oy)),
                   lambda i: _h(side=other_side, hid=1, pt=(qx - 0.008 * (i + 1), 0.7)))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                             "the cursor follows the other hand")

    def test_the_owner_passing_from_further_away_carries_on_at_its_full_speed(self):
        """The carry-on point (_Path.fit stop) uses the hand's OWN last
        speed for the whole miss. The owner sweeps past at 4 hand sizes/s,
        0.6 above the resting other hand, missed 6-7 frames from 2.2 hand
        sizes before it, and turns up again right by it (within the other
        hand's gate). A point carried on at half or three quarters of that
        speed, or only for gate_slack_horizon_s, stays well behind the
        owner, so its sighting would go to the other hand's track and the
        other hand's pinch would click: no button, the cursor follows the
        owner."""
        for owner_side, other_side in self.PAIRS:
            for miss in (6, 7):
                for lone in ("10", "1010", "11"):
                    with self.subTest(labels=(owner_side, other_side), miss=miss, lone=lone):
                        self._pass_by(owner_side, other_side, 0.6, miss, lone,
                                      speed=4.0, start=2.2)

    def test_two_hands_moving_side_by_side_keep_the_owner_through_a_long_miss(self):
        """Round-7 verify: both hands move left together (2-4 hand sizes/s,
        the other 0.8-1.2 hand sizes below the owner); the owner is missed
        5-6 frames (past gate_slack_horizon_s: its path is stale), then it
        is the only hand once, then the other hand alone once, then both,
        still moving, and the other hand pinches. The owner's sighting fits
        its own carried-on path far better than the MOVING other hand's,
        but only a still other hand was exempt from the stale-owner rule:
        its track took the owner's sighting, the next two-hand frame
        settled the owner onto it and its pinch clicked (round 7: 20 of 20
        sim runs in such cells; v3.0.28 under fixed labels: 0). A MOVING
        proven hand does not make a moving stale owner give way either
        while the owner (its stop / carry-on alternatives included) fits the
        hand better than that hand's own path does (its own stop / carry-on
        alternatives included): no button, the cursor follows the owner, no
        lasting swap."""
        cells = [(speed, dy, miss, "10") for speed in (2.0, 3.0, 4.0)
                 for dy in (0.8, 1.2) for miss in (5, 6)]
        # closer and faster: the owner's error is under the other hand's but
        # not under half of it
        cells += [(4.0, 0.6, 6, "10"), (5.0, 0.5, 6, "11"), (5.0, 0.6, 6, "11")]
        for owner_side, other_side in self.PAIRS:
            for speed, dy, miss, lone in cells:
                with self.subTest(labels=(owner_side, other_side), speed=speed,
                                  hand_sizes=dy, miss=miss, lone=lone):
                    self._side_by_side(owner_side, other_side, speed, dy, miss, lone)

    def _side_by_side(self, owner_side, other_side, speed, dy, miss, lone):
        """Engaged with a proven other hand ``dy`` hand sizes below; both
        move left at ``speed`` hand sizes/s for 5 frames, the owner is
        missed ``miss`` frames (the other hand in view), then one hand per
        frame by ``lone`` ("1" the owner, "0" the other), then both (moving
        6 more frames, then still), the other pinching. Asserts no button,
        the owner's track and spot, the cursor following it, and that the
        other hand moves nothing afterwards."""
        x, oy = 0.66, 0.62
        ky = oy + dy * HS
        r = self._engaged(at=(x, oy))
        self._feed(r, round(2.0 * FPS),
                   lambda i: _h(side=owner_side, hid=0, pt=(
                       x + 0.4 * HS_X * math.sin(2 * math.pi * i / FPS), oy)),
                   lambda i: _h(side=other_side, hid=1, pt=(x, ky)))
        self.assertTrue(any(t.proven for t in r.m._others))
        step = speed * HS_X / FPS
        mine = lambda i, x: _h(side=owner_side, hid=0, pt=(x, oy))  # noqa: E731
        for _ in range(5):
            x -= step
            self._feed(r, 1, lambda i, x=x: mine(i, x),
                       lambda i, x=x: _h(side=other_side, hid=1, pt=(x, ky)))
        btn0 = len(r.out.buttons)
        x0 = r.out.pos[0]
        for _ in range(miss):
            x -= step
            self._feed(r, 1, lambda i, x=x: _h(side=other_side, hid=1, pt=(x, ky)))
        for b in lone:
            x -= step
            self._feed(r, 1, (lambda i, x=x: mine(i, x)) if b == "1" else
                       (lambda i, x=x: _h(side=other_side, hid=1, pt=(x, ky))))
        for k in range(20):
            if k < 6:
                x -= step
            self._feed(r, 1, lambda i, x=x: mine(i, x),
                       lambda i, x=x, k=k: _h(side=other_side, hid=1, pt=(x, ky),
                                              state="pinch" if k % 6 < 4 else "unknown"))
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], x, places=3)
        self.assertAlmostEqual(r.m._owner.pos[1], oy, places=3)
        self.assertLess(r.out.pos[0], x0 - 100, "the cursor did not follow the owner")
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: mine(i, x),
                   lambda i: _h(side=other_side, hid=1, pt=(x + 0.008 * (i + 1), ky)))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                             "the cursor follows the other hand")
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: mine(i, x + 0.008 * (i + 1)),
                   lambda i: _h(side=other_side, hid=1, pt=(x, ky)))
        self.assertGreater(self._moved_px(r, mv0, pos0), 30, "the cursor froze")

    def test_a_hand_that_veered_while_missed_keeps_its_own_hand(self):
        """Round-8 verify (kveer2): both hands move left together, the other
        1.2 hand sizes below the owner. The owner is missed past
        gate_slack_horizon_s (its path is stale); the other hand, missed too
        for 2-3 frames, veers up meanwhile and comes back 0.5 hand sizes
        below the owner's carried-on line (0.7 from its own), then pinches
        alone. Its own stop / carry-on fit, from its old line, was worse than
        the owner's carry-on error, so the moving-hand exemption gave its
        sighting to the stale owner path and its pinch clicked (round 8:
        1880 of 5760 sim runs at 12.7 fps; round 7: 340). The exemption now
        needs that hand seen on the previous frame, counted in frames: it is
        missed for only one frame at 12.7 fps in some cells (a 2-frame
        allowance fails them) and for 2-3 frames at 30 fps in others (a
        0.15 s window fails them). No button; with the owner back on its
        line the owner keeps the cursor and moving the other hand moves
        nothing; with the owner gone for good the mouse lets go."""
        cells = []        # (fps, speed, missed, hidden, alone, back frames)
        for speed in (2.0, 3.0, 4.0):
            cells += [(FPS, speed, m, h, 4, 8) for m, h in ((4, 2), (4, 3), (5, 2))]
            cells += [(FPS, speed, m, h, 8, 0) for m, h in ((4, 2), (6, 3), (6, 1))]
        cells += [(FPS, 2.0, 5, 1, 4, 8)]
        cells += [(30.0, speed, m, h, 9, 19) for speed in (2.0, 3.0) for m, h in ((12, 2), (14, 3))]
        for owner_side, other_side in self.PAIRS:
            for fps, speed, missed, hidden, alone, back in cells:
                with self.subTest(labels=(owner_side, other_side), fps=fps, speed=speed,
                                  missed=missed, hidden=hidden,
                                  owner="back" if back else "gone"):
                    self._veer_in(owner_side, other_side, speed, missed, hidden, alone, back,
                                  fps=fps)

    def _veer_in(self, owner_side, other_side, speed, missed, hidden, alone, back,
                 dy=1.2, end=0.5, fps=FPS):
        """Engaged with a proven other hand ``dy`` hand sizes below; both
        move left at ``speed`` hand sizes/s for 5 frames; the owner is
        missed ``missed`` frames (the other hand in view, moving on), then
        no hand for ``hidden`` frames while the other hand veers to ``end``
        hand sizes below the owner's line, then the other hand alone,
        pinching, for ``alone`` frames; then the owner back on its
        carried-on line beside it for ``back`` frames (0: never), both
        moving on."""
        x, oy = 0.66, 0.62
        ky = oy + dy * HS
        r = self._engaged(at=(x, oy), fps=fps)
        self._feed(r, round(2.0 * fps),
                   lambda i: _h(side=owner_side, hid=0, pt=(
                       x + 0.4 * HS_X * math.sin(2 * math.pi * i / fps), oy)),
                   lambda i: _h(side=other_side, hid=1, pt=(x, ky)))
        self.assertTrue(any(t.proven for t in r.m._others))
        step = speed * HS_X / fps
        mine = lambda i, x: _h(side=owner_side, hid=0, pt=(x, oy))  # noqa: E731
        theirs = lambda x, y, k=0: _h(  # noqa: E731
            side=other_side, hid=1, pt=(x, y), state="pinch" if k % 6 < 4 else "unknown")
        kx = x
        for _ in range(5):
            x -= step; kx -= step
            self._feed(r, 1, lambda i, x=x: mine(i, x), lambda i, kx=kx: theirs(kx, ky, 5))
        btn0 = len(r.out.buttons)
        for _ in range(missed):
            x -= step; kx -= step
            self._feed(r, 1, lambda i, kx=kx: theirs(kx, ky, 5))
        ky = oy + end * HS
        for _ in range(hidden):
            x -= step; kx -= step
            self._feed(r, 1)
        self.assertGreater(r.t - r.m._path.t, r.m.p.gate_slack_horizon_s)
        for k in range(alone):
            x -= step; kx -= step
            self._feed(r, 1, lambda i, kx=kx, k=k: theirs(kx, ky, k))
        if not back:
            self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
            self.assertNotEqual(r.m.phase, hm.ENGAGED, "the other hand kept the mouse")
            return
        for k in range(back):
            x -= step; kx -= step
            self._feed(r, 1, lambda i, x=x: mine(i, x),
                       lambda i, kx=kx, k=k: theirs(kx, ky, alone + k))
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], x, places=3)
        self.assertAlmostEqual(r.m._owner.pos[1], oy, places=3)
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: mine(i, x),
                   lambda i: theirs(kx + 0.008 * (i + 1), ky, 5))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                             "the cursor follows the other hand")
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, lambda i: mine(i, x + 0.008 * (i + 1)),
                   lambda i: theirs(kx, ky, 5))
        self.assertGreater(self._moved_px(r, mv0, pos0), 30, "the cursor froze")

    def test_a_resting_hand_dragged_by_one_sighting_keeps_its_own_hand(self):
        """The moving-other comparison above is like with like: the other
        hand's error there includes ITS stop / carry-on alternatives too.
        The owner sweeps at a resting proven hand (3-5 hand sizes/s, 0.5
        above it) and stops abruptly 0.4 hand sizes short while the tracker
        misses it 5-7 frames; then the other hand alone, the owner alone
        (its sighting goes to the resting hand's track, which it fits about
        as well, and pulls that path along: now it has a speed), the other
        hand alone again, then both, the other pinching. Against the
        dragged path's plain prediction (which runs on past the pull) the
        owner's carry-on point fitted the other hand's own sighting better,
        so the owner took it and the other hand's pinch clicked: no button,
        the owner keeps its spot and the cursor."""
        for owner_side, other_side in self.PAIRS:
            for speed, miss, lone in ((5.0, 5, "0010"), (5.0, 5, "00100"), (3.0, 7, "0010")):
                with self.subTest(labels=(owner_side, other_side), speed=speed, miss=miss,
                                  lone=lone):
                    self._stop_short(owner_side, other_side, speed, 0.5, 0.4, miss, lone)

    def _stop_short(self, owner_side, other_side, speed, dy, sx, miss, lone):
        """Beside a resting proven other hand, the owner (``dy`` hand sizes
        above it) moves left at ``speed`` and is missed exactly while it
        covers its last ``miss`` frames, stopping abruptly ``sx`` hand sizes
        right of the other hand; then one hand per frame by ``lone`` ("1"
        the owner, "0" the other), then both, the other pinching."""
        r, qx = self._beside_a_resting_other(owner_side, other_side)
        ox = qx + 2.6 * HS_X
        oy = 0.7 + dy * HS
        rest = lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7))  # noqa: E731
        for k in range(6):
            self._feed(r, 1, lambda i, y=0.7 + (oy - 0.7) * (k + 1) / 6: _h(
                side=owner_side, hid=0, pt=(ox, y)), rest)
        step = speed * HS_X / FPS
        tx = qx + sx * HS_X
        xs = tx + miss * step
        x = max(ox, xs + 4 * step)
        while x - step > xs:
            x -= step
            self._feed(r, 1, lambda i, x=x: _h(side=owner_side, hid=0, pt=(x, oy)), rest)
        self._feed(r, 1, lambda i: _h(side=owner_side, hid=0, pt=(xs, oy)), rest)
        btn0 = len(r.out.buttons)
        self._feed(r, miss, rest)
        mine = lambda i: _h(side=owner_side, hid=0, pt=(tx, oy))  # noqa: E731
        for b in lone:
            self._feed(r, 1, mine if b == "1" else rest)
        self._feed(r, 20, mine, lambda i: _h(side=other_side, hid=1, pt=(qx, 0.7),
                                             state="pinch" if i % 6 < 4 else "unknown"))
        self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
        self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
        self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
        self.assertAlmostEqual(r.m._owner.pos[0], tx, places=3)
        pos0, mv0 = r.out.pos, len(r.out.moves)
        self._feed(r, 6, mine, lambda i: _h(side=other_side, hid=1,
                                            pt=(qx - 0.008 * (i + 1), 0.7)))
        self.assertLessEqual(self._moved_px(r, mv0, pos0), 30,
                             "the cursor follows the other hand")

    def test_a_still_proven_hand_that_fits_better_still_makes_a_stale_owner_give_way(self):
        """The round-6 exemption (a STILL proven hand does not make a stale
        owner path give way) holds only while the owner fits the hand
        better. Two resting proven other hands (another person's): the
        owner stops 0.6-0.7 hand sizes from the first and is missed past
        gate_slack_horizon_s; then the first shifts 0.2-0.3 hand sizes
        toward the owner's spot, pinching, while the second shifts toward
        it. The first hand's own track fits it better than the owner's
        stop does, so it stays that hand's, although giving it to the owner
        (and the second hand to the first track) would cost less in total:
        no button, the cursor stays, and the owner back on its spot keeps
        it."""
        for gap in (0.6, 0.7):
            for shift in (0.2, 0.3):
                with self.subTest(hand_sizes=gap, shift=shift):
                    qx = 0.45
                    k1, k2 = (qx, 0.7), (qx - 1.4 * HS_X, 0.7)
                    spot = (qx + gap * HS_X, 0.7)
                    r = self._engaged(at=spot)
                    for i in range(round(1.5 * FPS)):        # both proven, one at a time
                        self._feed(r, 1, lambda j: _h(hid=0, pt=spot),
                                   lambda j, i=i: _h(side="Left", hid=1 + i % 2,
                                                     pt=k2 if i % 2 else k1))
                    self.assertEqual(sum(1 for t in r.m._others if t.proven), 2)
                    btn0 = len(r.out.buttons)
                    pos0, mv0 = r.out.pos, len(r.out.moves)
                    self._feed(r, 7, lambda j: _h(side="Left", hid=1, pt=k1),
                               lambda j: _h(side="Right", hid=2, pt=k2))
                    a, b = (qx + shift * HS_X, 0.7), (qx - 0.5 * HS_X, 0.7)
                    self._feed(r, 4, lambda j: _h(side="Left", hid=1, pt=a, state="pinch"),
                               lambda j: _h(side="Right", hid=2, pt=b))
                    self.assertAlmostEqual(r.m._path.p[0], spot[0], places=3)
                    self._feed(r, 12, lambda j: _h(hid=0, pt=spot),
                               lambda j: _h(side="Left", hid=1, pt=a,
                                            state="pinch" if j % 6 < 4 else "unknown"))
                    self.assertEqual(r.out.buttons[btn0:], [], "a wrong-hand click")
                    self.assertLessEqual(self._moved_px(r, mv0, pos0), 5)
                    self.assertEqual(r.m.phase, hm.ENGAGED, r.m.last_reason)
                    self.assertIs(r.m._tracks.get(r.m.side), r.m._owner)
                    self.assertAlmostEqual(r.m._owner.pos[0], spot[0], places=3)

    @staticmethod
    def _phantom(pt, hid=1):
        """A small phantom at ``pt``: the tracker's per-track "size" reads
        real, its own landmarks are 0.35 of a hand (not a real hand)."""
        h = _h(side="Left", hid=hid, pt=pt)
        cx, cy = pt
        h["lm"] = [[cx + (x - cx) * 0.35, cy + (y - cy) * 0.35, z] for x, y, z in h["lm"]]
        h["size"] = 0.05
        return h

    def _pinch_latency(self, miss, j, other=None, other_after=True, phantom=False):
        """Frames from the owner's first pinch frame to PENDING. The owner
        rests at (0.6, 0.7) (``other``: plus a resting other hand there, seen
        side by side; ``phantom``: a small phantom there instead); ``miss``
        frames without the owner (the other hand still seen), ``j`` frames
        back, then it pinches. ``other_after``: the other hand is in view
        after the miss too."""
        r = self._engaged()
        if other and phantom:
            oth = lambda i: self._phantom(other)  # noqa: E731
        elif other:
            oth = lambda i: _h(side="Left", hid=1, pt=other)  # noqa: E731
        else:
            oth = lambda i: None  # noqa: E731
        self._feed(r, round(1.0 * FPS), lambda i: _h(), oth)
        if phantom:
            self.assertTrue(r.m._others, "the phantom has no track")
            self.assertFalse(any(t.proven for t in r.m._others))
        self._feed(r, miss, oth if other_after else (lambda i: None))
        after = oth if other_after else (lambda i: None)
        self._feed(r, j, lambda i: _h(), after)
        for n in range(1, 16):
            self._feed(r, 1, lambda i: _h(state="pinch"), after)
            if r.m.sub in (hm.PENDING, hm.DRAG):
                return n
        return None

    def test_one_hand_use_pays_at_most_the_provisional_frame(self):
        """One hand, no other hand about: a pinch 0-5 frames (0-0.4 s) after
        a missed frame starts at most one frame later than with no miss; with
        a resting other hand 2 hand sizes away, at most 0.30 s later (here
        even when the other hand vanishes with the owner's miss)."""
        base = self._pinch_latency(0, 0)
        self.assertIsNotNone(base)
        for j in range(6):
            with self.subTest(other=None, frames_after_miss=j):
                n = self._pinch_latency(1, j)
                self.assertIsNotNone(n)
                self.assertLessEqual(n - base, 1)
        near = (0.6 - 2.0 * HS_X, 0.7)
        base = self._pinch_latency(0, 0, other=near)
        for j in range(6):
            for after in (True, False):
                with self.subTest(other=near, frames_after_miss=j, other_after=after):
                    n = self._pinch_latency(1, j, other=near, other_after=after)
                    self.assertIsNotNone(n)
                    self.assertLessEqual((n - base) / FPS, 0.30)

    def test_a_real_hand_seen_only_while_the_owner_was_missed_holds_a_pinch_back(self):
        """The safety net counts an UNPROVEN real other hand too: one seen
        only while the owner was missed (2 hand sizes away, never side by
        side with it) may be the hand whose return is now being followed.
        The owner is back alone and pinches at once or a frame later: the
        pinch starts later than with no miss (past the provisional frame),
        but at most RETURN_HOLD_S later."""
        base = self._pinch_latency(0, 0)
        self.assertIsNotNone(base)
        for miss in (1, 2):
            for j, at_least in ((0, 2), (1, 1)):
                with self.subTest(miss=miss, frames_after_miss=j):
                    r = self._engaged()
                    self._feed(r, round(1.0 * FPS), lambda i: _h())
                    self._feed(r, miss, lambda i: _h(side="Left", hid=1,
                                                     pt=(0.6 - 2.0 * HS_X, 0.7)))
                    self.assertTrue(r.m._others)
                    self.assertFalse(any(t.proven for t in r.m._others))
                    self._feed(r, j, lambda i: _h())
                    n = None
                    for k in range(1, 16):
                        self._feed(r, 1, lambda i: _h(state="pinch"))
                        if r.m.sub in (hm.PENDING, hm.DRAG):
                            n = k
                            break
                    self.assertIsNotNone(n)
                    self.assertGreaterEqual(n - base, at_least, "the pinch was never held back")
                    self.assertLessEqual((n - base) / FPS, hm.HandMouse.RETURN_HOLD_S)

    def test_a_phantom_beside_the_owner_costs_one_hand_use_nothing(self):
        """Round-5 verify: only a small phantom (no real hand) is seen beside
        the owner. A pinch 0-5 frames after a missed frame starts at most one
        frame later than with no miss, as with no other hand at all: the
        RETURN_HOLD_S safety net is for another REAL hand about."""
        ghost = (0.6 - 2.0 * HS_X, 0.7)
        base = self._pinch_latency(0, 0, other=ghost, phantom=True)
        self.assertIsNotNone(base)
        for j in range(6):
            for after in (True, False):
                with self.subTest(frames_after_miss=j, phantom_after=after):
                    n = self._pinch_latency(1, j, other=ghost, other_after=after,
                                            phantom=True)
                    self.assertIsNotNone(n)
                    self.assertLessEqual(n - base, 1)


class CounterTests(_Base):
    def test_a_contested_frame_counts_once(self):
        """status()["contested"] counts FRAMES where a hand inside the owner's
        gate was another's: once per frame even while a jump is pending (the
        pre-jump path is fitted too)."""
        r = self._engaged()
        other = lambda i: _h(side="Left", hid=1, pt=(0.6 - 1.3 * HS_X, 0.7))  # noqa: E731
        self._feed(r, round(1.0 * FPS), lambda i: _h(), other)
        self._feed(r, 5, other)          # the owner missed: its gate reaches the other hand
        r.m._path_alt = r.m._path.copy()     # a jump pending (the pre-jump path)
        c0 = r.m.status()["contested"]
        self._feed(r, 1, other)
        self.assertEqual(r.m.status()["contested"] - c0, 1)


if __name__ == "__main__":
    unittest.main()
