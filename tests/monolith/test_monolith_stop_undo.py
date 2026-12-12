"""A bare "stop" and "put it back" through the REAL monolith paths
(2026-12-11 live daily test):

  * 13:56:14 a bare "stop" (meant to cut JARVIS off) went to the brain,
    which ran the desk robot's stop action and latched it. Now
    _run_voice_shortcuts answers it (BARE_STOP_SHORTCUT): speech is cut, or
    playing media is paused when nothing was being said, the brain is never
    called, and a robot that moved in the last minute gets its stop; and
    core/action_fit rule 9 refuses a robot motion / reset action with no
    robot named (ACTION_FIT_ROBOT_MOTION_ENFORCE), even in 'shadow' - never
    a robot stop.
  * 14:00:26 "actually put it back" after "turn the volume down a little"
    ran undo_last_move (the FILE undo) twice. Now the inverse runs
    (UNDO_LAST_CHANGE_ROUTE: volume_down -> volume_up, once), and
    undo_last_move with no file words is refused before its move-back
    question (ACTION_FIT_FILE_UNDO_ENFORCE).

The robot is a stand-in ('deskbot'). Every action is a stub; no LLM, no
audio, no media session.

    python -m unittest tests.monolith.test_monolith_stop_undo
"""
from __future__ import annotations

import collections
import contextlib
import io
import time
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith


class _Base(MonolithGlobalsTestCase):
    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.spoken = []
        self._p(bc, "_speak", lambda t, *a, **k: self.spoken.append(t))
        self._p(bc, "set_state")
        self.appended = []
        self._p(bc, "_append_turn",
                lambda u, r: self.appended.append((u, r)))
        self._p(bc, "_call_llm", side_effect=AssertionError("LLM called"))
        self._p(bc, "get_response_with_animation",
                side_effect=AssertionError("LLM called"))
        self._p(bc, "_alarm_ringing_shortcut", return_value=False)
        self._p(bc, "_browser_bg_stop_shortcut", return_value=False)
        self._p(bc, "_repeat_last_line_shortcut", return_value=False)
        self.interrupt = self._p(bc, "request_tts_interrupt",
                                 return_value=False)
        self._p(bc, "_last_user_text", [None])
        self._p(bc, "_last_turn_ctx_at", [0.0])
        self._p(bc, "_last_line_turn", [10])
        self.history = collections.deque(maxlen=5)
        self._p(bc, "_action_history", self.history)
        self._p(bc, "BARE_STOP_SHORTCUT", True, create=True)
        self._p(bc, "UNDO_LAST_CHANGE_ROUTE", True, create=True)
        self._p(bc, "ACTION_FIT_ROBOT_MOTION_ENFORCE", True, create=True)
        self._p(bc, "ACTION_FIT_FILE_UNDO_ENFORCE", True, create=True)
        self.calls = collections.defaultdict(list)
        self.acts = dict(bc.ACTIONS)
        for name, res in (("deskbot_stop", "Deskbot stopped and latched."),
                          ("pause_music", "paused Music"),
                          ("resume_music", "resumed Music"),
                          ("volume_up", "volume up"),
                          ("volume_down", "volume down"),
                          ("undo_last_move", "moved it back")):
            self.acts[name] = self._stub(name, res)
        # restore_volume (v3.0.36) is faked too: the real one reads the
        # audio endpoint. Default: no earlier level on record.
        from core.actions import NO_EARLIER_VOLUME
        self.restore_result = NO_EARLIER_VOLUME

        def _restore(arg=""):
            self.calls["restore_volume"].append(arg)
            return self.restore_result
        self.acts["restore_volume"] = _restore
        self._p(bc, "ACTIONS", self.acts)
        self.playing = None
        self._p(bc, "_media_playing_now",
                side_effect=lambda: bool(self.playing))

    def _stub(self, name, res):
        def fn(arg=""):
            self.calls[name].append(arg)
            return res
        return fn

    def _turn(self, text):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            handled = self.bc._run_voice_shortcuts(text)
        return handled, buf.getvalue()


@requires_monolith
class BareStopTests(_Base):
    def test_bare_stop_is_handled_without_the_brain_or_the_robot(self):
        handled, log = self._turn("stop")
        self.assertTrue(handled)
        self.assertEqual(self.calls["deskbot_stop"], [])
        self.assertEqual(self.calls["pause_music"], [])
        self.assertEqual(self.bc._last_user_text[0], "stop")
        self.assertIn("[route] bare stop -> quiet", log)
        self.assertEqual(self.spoken, ["Stopped, sir."])
        self.interrupt.assert_called_once_with("voice-stop", acoustic=False)

    def test_variants(self):
        for said in ("Jarvis, stop.", "shut up", "that's enough", "stop it"):
            with self.subTest(said=said):
                self.assertTrue(self._turn(said)[0])
        self.assertEqual(self.calls["deskbot_stop"], [])

    def test_pauses_only_when_media_plays(self):
        self.playing = True
        handled, log = self._turn("stop")
        self.assertTrue(handled)
        self.assertEqual(self.calls["pause_music"], [""])
        self.assertIn("[route] bare stop -> pause_music", log)
        self.assertEqual(self.spoken, ["Paused, sir."])
        self.assertEqual([e["action"] for e in self.history], ["pause_music"])

    def test_cut_speech_stays_quiet(self):
        self.interrupt.return_value = True
        self.assertTrue(self._turn("stop")[0])
        self.assertEqual(self.spoken, [])

    def test_cut_speech_leaves_the_music_playing(self):
        # Review 2026-12-11: the stop cut JARVIS off; the music stays.
        self.interrupt.return_value = True
        self.playing = True
        handled, log = self._turn("stop")
        self.assertTrue(handled)
        self.assertEqual(self.calls["pause_music"], [])
        self.assertIn("[route] bare stop -> quiet", log)

    def _robot_moved(self, ago, name="deskbot_move"):
        self.acts["deskbot_move"] = self._stub("deskbot_move", "moving")
        self.history.append({"action": name, "arg": "forward",
                             "result": "moving", "at": time.time() - ago})

    def test_a_robot_that_just_moved_is_stopped(self):
        self._robot_moved(10)
        handled, log = self._turn("stop")
        self.assertTrue(handled)
        self.assertEqual(self.calls["deskbot_stop"], [""])
        self.assertIn("[route] bare stop -> deskbot_stop", log)
        self.assertEqual(self.history[-1]["action"], "deskbot_stop")

    def test_the_robot_stop_runs_even_when_speech_was_cut(self):
        self.interrupt.return_value = True
        self._robot_moved(10)
        self.assertTrue(self._turn("stop")[0])
        self.assertEqual(self.calls["deskbot_stop"], [""])

    def test_an_old_or_stopped_robot_move_is_left_alone(self):
        self._robot_moved(600)
        self.assertTrue(self._turn("stop")[0])
        self.assertEqual(self.calls["deskbot_stop"], [])
        self._robot_moved(10)
        self.history.append({"action": "deskbot_stop", "arg": "",
                             "result": "ok", "at": time.time() - 5})
        self.assertTrue(self._turn("stop")[0])
        self.assertEqual(self.calls["deskbot_stop"], [])

    def test_named_stops_are_not_bare(self):
        self._p(self.bc, "_run_fast_paths", return_value=False)
        for said in ("stop the deskbot", "stop the music"):
            with self.subTest(said=said):
                self.spoken.clear()
                handled, log = self._turn(said)
                self.assertNotIn("[route] bare stop", log)

    def test_flag_off_falls_through(self):
        self._p(self.bc, "BARE_STOP_SHORTCUT", False)
        self.assertFalse(self.bc._bare_stop_shortcut("stop"))


@requires_monolith
class UndoLastChangeTests(_Base):
    def _seed(self, action, ago, turn=9, result="volume down", **kw):
        e = {"action": action, "arg": "", "result": result,
             "at": time.time() - ago, "turn": turn}
        e.update(kw)
        self.history.append(e)

    def test_live_put_it_back_after_volume_down(self):
        self._seed("volume_down", 18)
        handled, log = self._turn("actually put it back")
        self.assertTrue(handled)
        self.assertEqual(self.calls["volume_up"], [""])
        self.assertEqual(self.calls["undo_last_move"], [])
        self.assertEqual(self.spoken, ["Put it back, sir."])
        self.assertIn("[route] undo last change -> volume_up", log)
        self.assertTrue(self.history[-1].get("undo"))
        self.assertEqual(self.bc._last_user_text[0], "actually put it back")
        # The second one (live 14:00:43) does not flip it again.
        handled, _log = self._turn("actually put it back")
        self.assertTrue(handled)
        self.assertEqual(self.calls["volume_up"], [""])
        self.assertEqual(self.spoken[-1], "It's already back, sir.")

    def test_live_too_loud_put_it_back_restores_the_earlier_level(self):
        # v3.0.36 (live 2026-12-11): two nudges up (12 -> 14 -> 16), then
        # "ok thats too loud put it back to where it was" undid ONE nudge.
        self._seed("volume_up", 40, turn=8,
                   result="volume up to 14 percent, sir")
        self._seed("volume_up", 20, turn=9,
                   result="volume up to 16 percent, sir")
        self.restore_result = "volume back to 12 percent, sir"
        handled, log = self._turn(
            "ok thats too loud put it back to where it was")
        self.assertTrue(handled)
        self.assertEqual(self.calls["restore_volume"], [""])
        self.assertEqual(self.calls["volume_down"], [])
        self.assertEqual(self.calls["undo_last_move"], [])
        self.assertEqual(self.spoken, ["Volume back to 12 percent, sir."])
        self.assertIn("[route] undo last change -> restore_volume", log)
        self.assertEqual(self.history[-1]["action"], "restore_volume")
        self.assertTrue(self.history[-1].get("undo"))
        handled, _log = self._turn("put it back")
        self.assertEqual(self.spoken[-1], "It's already back, sir.")
        self.assertEqual(self.calls["restore_volume"], [""])

    def test_restore_also_runs_the_same_turns_other_inverses(self):
        # Verifier 2026-12-11: a pause_music next to the volume_down was
        # dropped once restore_volume succeeded.
        self._seed("pause_music", 12, turn=9, result="paused Music")
        self._seed("volume_down", 11, turn=9,
                   result="volume down to 20 percent, sir")
        self.restore_result = "volume back to 30 percent, sir"
        handled, log = self._turn("put it back")
        self.assertTrue(handled)
        self.assertEqual(self.calls["restore_volume"], [""])
        self.assertEqual(self.calls["resume_music"], [""])
        self.assertEqual(self.calls["volume_up"], [])
        self.assertEqual(self.spoken, ["Volume back to 30 percent, sir."])
        self.assertIn("[route] undo last change -> also resume_music", log)
        self.assertTrue(self.history[-1].get("undo"))

    def test_restore_says_so_when_another_inverse_fails(self):
        self._seed("pause_music", 12, turn=9, result="paused Music")
        self._seed("volume_down", 11, turn=9,
                   result="volume down to 20 percent, sir")
        self.restore_result = "volume back to 30 percent, sir"
        self.acts["resume_music"] = self._stub("resume_music",
                                               "resume_music failed")
        handled, _log = self._turn("put it back")
        self.assertTrue(handled)
        self.assertEqual(self.spoken, [
            "Volume back to 30 percent, but I couldn't undo the rest of "
            "that change, sir."])

    def test_put_it_back_is_heard_once(self):
        # v3.0.36 Dell gate + the v3.0.35 live 00:34:36 turn ("Put it back,
        # sir." with the action's own "volume up to 20 percent, sir" beside
        # it in the log): the route speaks ONE line, and restore_volume's
        # result is only logged. It sits in no speak set, like its siblings,
        # so no other path could voice that result a second time.
        bc = self.bc
        for name in ("restore_volume", "volume_up", "volume_down",
                     "set_volume"):
            with self.subTest(name=name):
                self.assertNotIn(name, bc.SPEAK_RESULT_VERBATIM_ACTIONS)
                self.assertNotIn(name, bc.INFORMATIVE_ACTIONS)
                self.assertFalse(bc.is_self_voiced(name))
        from tests.monolith.test_monolith_speak_contract_ratchet import (
            NEVER_VOICED)
        self.assertIn("restore_volume", NEVER_VOICED)
        self._seed("volume_up", 30, turn=8,
                   result="volume up to 22 percent, sir")
        self._seed("volume_up", 15, turn=9,
                   result="volume up to 24 percent, sir")
        self.restore_result = "volume back to 20 percent, sir"
        handled, log = self._turn("put it back")
        self.assertTrue(handled)
        self.assertEqual(self.spoken, ["Volume back to 20 percent, sir."])
        self.assertEqual(self.appended,
                         [("put it back", "Volume back to 20 percent, sir.")])
        self.assertIn("[action] restore_volume: volume back to 20 percent, "
                      "sir", log)
        self.assertEqual(self.calls["volume_down"], [])

    def test_no_earlier_level_and_no_inverse_says_so(self):
        self._seed("set_volume", 10, result="volume set to 60 percent, sir")
        handled, _log = self._turn("put it back")
        self.assertTrue(handled)
        self.assertEqual(self.calls["restore_volume"], [""])
        self.assertIn("couldn't put the volume back", self.spoken[-1])

    def test_bare_stop_pause_then_put_it_back_resumes(self):
        self.playing = True
        self.assertTrue(self._turn("stop")[0])
        self.playing = False
        self.assertTrue(self._turn("put it back")[0])
        self.assertEqual(self.calls["resume_music"], [""])

    def test_file_move_falls_through_to_the_file_route(self):
        self._seed("move_file", 20, result="moved")
        self.assertIsNone(self.bc.maybe_undo_last_change("put it back"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.bc._file_undo_route_reply("put it back"),
                             "[ACTION: undo_last_move]")
        self.assertEqual(self.calls["undo_last_move"], [])

    def test_volume_undo_never_routes_to_the_file_undo(self):
        self._seed("volume_down", 18)
        self.assertIsNone(self.bc._file_undo_route_reply("put it back"))

    def test_unknown_last_action_falls_through(self):
        self._seed("click_on_screen", 5, result="clicked")
        self.assertIsNone(self.bc.maybe_undo_last_change("undo that"))

    def test_flag_off(self):
        self._p(self.bc, "UNDO_LAST_CHANGE_ROUTE", False)
        self._seed("volume_down", 18)
        self.assertIsNone(self.bc.maybe_undo_last_change("put it back"))
        self.assertIsNone(self.bc._file_undo_route_reply("put the file back"))


@requires_monolith
class FitGateTests(_Base):
    def _in_turn(self, said, fn, *args):
        bc = self.bc
        prev = bc._begin_turn_grounding(said)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return fn(*args)
        finally:
            bc._end_turn_grounding(prev)

    def _seed(self, action, ago):
        self.history.append({"action": action, "arg": "", "result": "ok",
                             "at": time.time() - ago, "turn": 9})

    def test_unnamed_robot_motion_refused_in_shadow(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        res = self._in_turn("move it forward", self.bc._action_fit_refusal,
                            "deskbot_move", "forward")
        self.assertIsNotNone(res)
        self.assertIn("refused (action-fit)", res)

    def test_an_emergency_stop_always_runs(self):
        # Review 2026-12-11: never refuse a robot stop under rule 9.
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        for said, nm in (("emergency stop", "deskbot_estop"),
                         ("halt", "deskbot_halt"), ("stop", "deskbot_stop")):
            with self.subTest(said=said):
                self.assertIsNone(self._in_turn(
                    said, self.bc._action_fit_refusal, nm, ""))

    def test_named_robot_stop_runs(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        self.assertIsNone(self._in_turn("stop the deskbot",
                                        self.bc._action_fit_refusal,
                                        "deskbot_stop", ""))

    def test_motion_flag_off_only_logs_in_shadow(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        self._p(self.bc, "ACTION_FIT_ROBOT_MOTION_ENFORCE", False)
        self.assertIsNone(self._in_turn("move it forward",
                                        self.bc._action_fit_refusal,
                                        "deskbot_move", "forward"))

    def test_file_undo_refused_after_a_volume_step(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        self._seed("volume_down", 18)
        res = self._in_turn("put it back", self.bc._file_undo_fit_refusal,
                            "undo_last_move")
        self.assertIsNotNone(res)
        self.assertIn("moves FILES back", res)

    def test_file_undo_fits_after_a_move_or_with_file_words(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        self.assertIsNone(self._in_turn(
            "move the file back", self.bc._file_undo_fit_refusal,
            "undo_last_move"))
        self._seed("move_file", 20)
        self.assertIsNone(self._in_turn(
            "put it back", self.bc._file_undo_fit_refusal, "undo_last_move"))

    def test_file_undo_no_owner_words_or_flag_off(self):
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(self.bc._file_undo_fit_refusal("undo_last_move"))
        self._p(self.bc, "ACTION_FIT_FILE_UNDO_ENFORCE", False)
        self.assertIsNone(self._in_turn(
            "put it back", self.bc._file_undo_fit_refusal, "undo_last_move"))

    def test_runner_refuses_before_the_pushback(self):
        bc = self.bc
        self._p(bc, "ACTION_FIT_MODE", "shadow")
        self._p(bc, "PC_CONTROL_ENABLED", True)
        self._p(bc, "MISSION_NARRATION_ENABLED", False)
        self._p(bc, "MID_TASK_STATUS_ENABLED", False)
        self._p(bc, "_write_hud_state", lambda **k: None)
        self._p(bc, "record_session_action", lambda *a, **k: None)
        self._p(bc, "record_action_error", lambda *a, **k: None)
        pushback = self._p(bc, "_jarvis_pushback", return_value=None)
        self._p(bc._cmd_autocorrect, "_embed_disabled", True)
        self._seed("volume_down", 18)
        _c, results = self._in_turn("actually put it back",
                                    bc.parse_and_run_actions,
                                    "[ACTION: undo_last_move]")
        self.assertEqual(self.calls["undo_last_move"], [])
        self.assertIn("refused (action-fit)", results[0][1])
        self.assertNotIn(mock.call("undo_last_move", ""),
                         pushback.call_args_list)


@requires_monolith
class ConfigTests(_Base):
    def test_shipped_defaults_and_turn_flags(self):
        from core import config
        for key in ("BARE_STOP_SHORTCUT", "UNDO_LAST_CHANGE_ROUTE",
                    "ACTION_FIT_ROBOT_MOTION_ENFORCE",
                    "ACTION_FIT_FILE_UNDO_ENFORCE"):
            with self.subTest(key=key):
                self.assertIs(getattr(config, key), True)
                self.assertIn(key, self.bc._TURN_FLAG_KEYS)

    def test_shortcut_order(self):
        import inspect
        src = inspect.getsource(self.bc._run_voice_shortcuts)
        self.assertLess(src.index("_browser_bg_stop_shortcut(text)"),
                        src.index("_bare_stop_shortcut(text)"))
        self.assertLess(src.index("maybe_replay_last_action(text)"),
                        src.index("maybe_undo_last_change(text)"))


if __name__ == "__main__":
    import unittest
    unittest.main()
