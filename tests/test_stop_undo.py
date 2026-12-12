"""core/stop_undo.py and core/action_fit rule 9 (2026-12-11 live daily test).

  * a bare "stop" (meant to cut JARVIS off) ran the desk robot's stop action
    and latched it: is_bare_stop recognises the whole-line stop, and rule 9
    refuses a robot / rover motion or stop action when no robot is named;
  * "actually put it back" after "turn the volume down a little" ran the
    FILE-move undo twice: plan_undo maps it to the inverse of the last
    simple change (volume_down -> volume_up).

The robot is a stand-in ('deskbot'); no device name. Pure, no monolith.

    python -m pytest -q tests/test_stop_undo.py
"""
from __future__ import annotations

import unittest

from core import action_fit as af
from core import stop_undo as su


class BareStopTests(unittest.TestCase):
    def test_bare_stops(self):
        for said in ("stop", "Stop.", "stop it", "stop that", "Jarvis, stop",
                     "okay stop", "shut up", "quiet", "that's enough",
                     "Stop it, please.", "stop stop", "hey jarvis, stop!",
                     "please stop", "That’s enough.", "stop talking",
                     "knock it off", "hush"):
            with self.subTest(said=said):
                self.assertTrue(su.is_bare_stop(said))

    def test_not_bare(self):
        for said in ("stop the music", "stop the deskbot", "deskbot stop",
                     "stop exploring", "stop listening", "never mind",
                     "if I say stop, pause", "emergency stop", "e-stop",
                     "cancel", "abort", "", "   ", "be quiet please and "
                     "turn off the lights", "stop the robot", "okay",
                     "stop the timer", "don't stop", None):
            with self.subTest(said=said):
                self.assertFalse(su.is_bare_stop(said))


class UndoRequestTests(unittest.TestCase):
    def test_undo_lines(self):
        for said in ("put it back", "actually put it back", "Actually, put "
                     "it back.", "change it back", "undo that",
                     "set it back the way it was", "no wait, change that "
                     "back", "can you put it back please", "revert that",
                     "move the file back", "put the file back",
                     "undo that move", "turn it back"):
            with self.subTest(said=said):
                self.assertTrue(su.is_undo_request(said))

    def test_not_undo_lines(self):
        for said in ("put it back together", "put the kettle back on",
                     "go back", "take that back", "turn it back on",
                     "put it on the back burner", "bring it back", "",
                     "put it back together please", "what did you undo"):
            with self.subTest(said=said):
                self.assertFalse(su.is_undo_request(said))

    def test_mentions_files(self):
        self.assertTrue(su.mentions_files("put the file back"))
        self.assertTrue(su.mentions_files("move it back"))
        self.assertTrue(su.mentions_files("undo that move"))
        self.assertFalse(su.mentions_files("actually put it back"))
        self.assertFalse(su.mentions_files("turn the volume down"))


def _e(action, at, turn, result="ok", **kw):
    d = {"action": action, "arg": "", "result": result, "at": at,
         "turn": turn}
    d.update(kw)
    return d


class PlanUndoTests(unittest.TestCase):
    NOW = 10_000.0

    def test_live_volume_down_then_put_it_back(self):
        hist = [_e("volume_down", self.NOW - 18, 7, "volume down")]
        self.assertEqual(su.plan_undo("actually put it back", hist, self.NOW),
                         ("inverse", [("volume_up", "")]))

    def test_three_steps_in_one_turn_give_three(self):
        hist = [_e("volume_down", self.NOW - 20, 7, "volume down")
                for _ in range(3)]
        self.assertEqual(su.plan_undo("put it back", hist, self.NOW),
                         ("inverse", [("volume_up", "")] * 3))

    def test_only_the_newest_turn(self):
        hist = [_e("volume_up", self.NOW - 60, 5, "volume up"),
                _e("volume_down", self.NOW - 20, 7, "volume down")]
        self.assertEqual(su.plan_undo("put it back", hist, self.NOW),
                         ("inverse", [("volume_up", "")]))

    def test_pause_resume_and_mute(self):
        self.assertEqual(
            su.plan_undo("change it back",
                         [_e("pause_music", self.NOW - 5, 2, "paused")],
                         self.NOW),
            ("inverse", [("resume_music", "")]))
        self.assertEqual(
            su.plan_undo("undo that",
                         [_e("volume_mute", self.NOW - 5, 2,
                             "system audio muted, sir")], self.NOW),
            ("inverse", [("volume_unmute", "")]))

    def test_a_read_in_the_same_turn_does_not_block(self):
        hist = [_e("volume_down", self.NOW - 20, 7, "volume down"),
                _e("audio_check", self.NOW - 19, 7, "volume 40%")]
        self.assertEqual(su.plan_undo("put it back", hist, self.NOW),
                         ("inverse", [("volume_up", "")]))

    def test_a_mixed_turn_goes_to_the_brain(self):
        hist = [_e("launch_app", self.NOW - 20, 7, "opened"),
                _e("volume_down", self.NOW - 19, 7, "volume down")]
        self.assertIsNone(su.plan_undo("put it back", hist, self.NOW))

    def test_nothing_changed_is_nothing_to_undo(self):
        for res in ("system audio was already muted, sir",
                    "pyautogui unavailable", "could not press the key"):
            with self.subTest(res=res):
                hist = [_e("volume_mute", self.NOW - 5, 2, res)]
                self.assertIsNone(su.plan_undo("put it back", hist, self.NOW))

    def test_files(self):
        self.assertEqual(
            su.plan_undo("put it back",
                         [_e("move_file", self.NOW - 30, 3, "moved")],
                         self.NOW), ("files",))
        self.assertEqual(
            su.plan_undo("put the file back",
                         [_e("volume_down", self.NOW - 5, 3, "volume down")],
                         self.NOW), ("files",))
        self.assertEqual(su.plan_undo("undo that move", [], self.NOW),
                         ("files",))

    def test_falls_through(self):
        self.assertIsNone(su.plan_undo(
            "put it back", [_e("volume_down", self.NOW - 121, 3)], self.NOW))
        self.assertIsNone(su.plan_undo(
            "undo that", [_e("click_on_screen", self.NOW - 5, 3)], self.NOW))
        self.assertIsNone(su.plan_undo("put it back", [], self.NOW))
        self.assertIsNone(su.plan_undo(
            "turn the volume up", [_e("volume_down", self.NOW - 5, 3)],
            self.NOW))
        self.assertIsNone(su.plan_undo("put it back", None, self.NOW))

    def test_already_back(self):
        hist = [_e("volume_down", self.NOW - 30, 3, "volume down"),
                _e("volume_up", self.NOW - 10, 4, "volume up", undo=True)]
        self.assertEqual(su.plan_undo("actually put it back", hist, self.NOW),
                         ("already",))


class RobotMotionRuleTests(unittest.TestCase):
    def test_unnamed_motion_is_refused(self):
        rule, reason = af.check_rule("move it forward", "deskbot_move")
        self.assertEqual(rule, af.RULE_ROBOT_MOTION)
        self.assertIn("named no robot", reason)
        for said in ("Stop.", "whoa", "no no", "move it forward",
                     "reset it", "that's enough"):
            for nm in ("deskbot_move", "rover_drive", "deskbot_reset",
                       "deskbot_explore"):
                with self.subTest(said=said, nm=nm):
                    self.assertEqual(af.check_rule(said, nm)[0],
                                     af.RULE_ROBOT_MOTION)

    def test_a_stop_is_never_refused(self):
        # Review 2026-12-11: a refused emergency stop is worse than a
        # spurious latch; the bare-stop shortcut keeps a plain "stop" away.
        for said, nm in (("emergency stop", "deskbot_estop"),
                         ("e-stop", "deskbot_estop"),
                         ("halt", "deskbot_halt"),
                         ("freeze", "desk_bot_halt"),
                         ("whoa", "deskbot_stop"),
                         ("stop", "rover_stop"),
                         ("enough", "deskbot_e_stop"),
                         ("stop now", "deskbot_stop_exploring")):
            with self.subTest(said=said, nm=nm):
                self.assertEqual(af.check_rule(said, nm), (0, None))

    def test_a_follow_on_inside_a_robot_exchange_fits(self):
        for prior in (("deskbot_move", "forward"), ("deskbot_stop", ""),
                      "rover_drive"):
            for said, nm in (("go forward", "deskbot_move"),
                             ("drive forward a foot", "rover_drive"),
                             ("reset it", "deskbot_reset")):
                with self.subTest(prior=prior, said=said):
                    self.assertEqual(af.check_rule(said, nm, "", [prior]),
                                     (0, None))
        # Another action on the previous turn is no robot exchange.
        self.assertEqual(af.check_rule("go forward", "deskbot_move", "",
                                       [("pause_music", "")])[0],
                         af.RULE_ROBOT_MOTION)

    def test_robot_stop_names(self):
        self.assertEqual(af.robot_stop_names("deskbot_move"),
                         ["deskbot_stop", "deskbot_halt", "deskbot_estop"])
        self.assertEqual(af.robot_stop_names("rover_explore")[:2],
                         ["rover_explore_stop", "rover_stop_exploring"])
        for nm in ("deskbot_stop", "deskbot_halt", "pause_music",
                   "deskbot_speak", ""):
            with self.subTest(nm=nm):
                self.assertEqual(af.robot_stop_names(nm), [])

    def test_named_robot_fits(self):
        for said, nm in (("stop the deskbot", "deskbot_stop"),
                         ("deskbot stop", "deskbot_stop"),
                         ("halt the robot", "deskbot_halt"),
                         ("stop the rover", "rover_stop"),
                         ("move the bot forward", "deskbot_move"),
                         ("stop exploring", "deskbot_explore_stop"),
                         ("go exploring", "deskbot_explore")):
            with self.subTest(said=said):
                self.assertEqual(af.check_rule(said, nm), (0, None))

    def test_other_actions_untouched(self):
        self.assertEqual(af.check_rule("stop", "pause_music"), (0, None))
        self.assertEqual(af.check_rule("stop", "deskbot_speak",
                                       robot_speaker=False)[0],
                         af.RULE_ROBOT_SPEECH)
        self.assertFalse(af.is_robot_motion_action("deskbot_banter"))
        self.assertFalse(af.is_robot_motion_action("deskbot_report"))
        # engage starts a conversation with the robot, not a motion.
        self.assertFalse(af.is_robot_motion_action("deskbot_engage"))
        self.assertFalse(af.is_robot_motion_action("abbot_stop_x"))
        self.assertTrue(af.is_robot_motion_action("deskbot_stop"))

    def test_no_owner_words_never_flags(self):
        self.assertEqual(af.check_rule("", "deskbot_stop"), (0, None))

    def test_switch_off(self):
        self.assertEqual(af.check_rule("move it", "deskbot_move",
                                       robot_motion=False), (0, None))


if __name__ == "__main__":
    unittest.main()
