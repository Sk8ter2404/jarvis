"""v3.0.38 brief L + K in the monolith:

  * L (sheet J-551): _apple_music_resolve_track scores every iTunes
    candidate (core.song_match) - the live "Poll by Don Tolliver" plays
    "No Pole", not the API's first hit "No Idea"; a title-and-artist ask with
    no clear match is said honestly (TERMINAL) and nothing is opened;
  * K: a music / video play still running after MUSIC_PROGRESS_LINE_DELAY_S
    says ONE progress line through _speak - wired into the dispatcher, never
    after the play returned, never while the gates (his voice, a line
    playing, DND / quiet modes) hold it, switchable off.

Song titles / artists are public catalog data; the iTunes API is faked."""
from __future__ import annotations

import io
import sys
import threading
import types
from contextlib import redirect_stdout
from unittest import mock

from core import music_progress as mp
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.test_song_match import ARTIST_ID, TOLIVER, FakeItunes, _row


class _Base(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val


@requires_monolith
class ResolverTests(_Base):
    def test_live_case_plays_no_pole_and_logs_it(self):
        api = FakeItunes(
            search={"Poll by Don Tolliver": [_row("No Idea"),
                                             _row("After Party")]},
            by_id={ARTIST_ID: [_row(n) for n in TOLIVER]})
        self.p(self.bc, "_itunes_get_json", side_effect=api)
        out = io.StringIO()
        with redirect_stdout(out):
            res = self.bc._apple_music_resolve_track("Poll by Don Tolliver")
        self.assertEqual(res["name"], "No Pole")
        self.assertEqual(res["artist"], "Don Toliver")
        self.assertTrue(res["url"].startswith("https://music.apple.com/"))
        self.assertIn("[music-resolve] heard Poll by Don Tolliver -> chose "
                      "No Pole by Don Toliver (score ", out.getvalue())

    def test_unsure_and_failures(self):
        api = FakeItunes(search={"Purple Elephant by Don Toliver": [
            _row("No Idea")]}, by_id={ARTIST_ID: []})
        self.p(self.bc, "_itunes_get_json", side_effect=api)
        with redirect_stdout(io.StringIO()):
            res = self.bc._apple_music_resolve_track(
                "Purple Elephant by Don Toliver")
        self.assertTrue(res["unsure"])
        self.assertIn("I'm not sure which song you meant, sir", res["line"])
        self.assertIn("'No Idea' by Don Toliver", res["line"])
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(self.bc._apple_music_resolve_track(""))
        self.p(self.bc, "_itunes_get_json", side_effect=OSError("offline"))
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(self.bc._apple_music_resolve_track(
                "No Pole by Don Toliver"))

    def test_unsure_is_said_and_nothing_is_opened(self):
        bc = self.bc
        line = "I'm not sure which song you meant, sir - I heard x."
        self.p(bc, "_apple_music_resolve_track",
               return_value={"unsure": True, "line": line, "closest": []})
        opened = self.p(bc, "_open_url_in_browser")
        stop = self.p(bc, "_stop_jarvis_music_players", return_value=0)
        uia = self.p(bc, "_apple_music_uia_play")
        out = bc._streaming_auto_play_steps("apple_music",
                                            "Purple Elephant by Don Toliver")
        self.assertEqual(out, TFP + line)
        opened.assert_not_called()
        stop.assert_not_called()          # his current music is left alone
        uia.assert_not_called()


@requires_monolith
class ProgressGateTests(_Base):
    def setUp(self):
        super().setUp()
        bc = self.bc
        self.p(bc, "_is_staging", return_value=False)
        self.p(bc, "_tts_muted", [False])
        self.p(bc, "_sleep_mode", [False])
        self.p(bc, "_standby_mode", [False])
        self.p(bc, "_focus_mode", [False])
        self.p(bc, "_realtime_session", [None])
        self.p(bc, "_utterance_in_progress", [False])
        self.p(bc, "_tts_playback_active", [False])
        self.p(bc, "_filler_on_device", [False])
        self.p(bc, "_tts_layer", None)
        patcher = mock.patch.dict(sys.modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        for mod in ("skill_dnd_focus_mode", "skill_night_owl_mode",
                    "skill_game_mode"):
            sys.modules.pop(mod, None)

    def test_clear_when_nothing_holds_it(self):
        # Neither the filler's own switch, its clip backend nor a running
        # wake-word listener holds a status line.
        bc = self.bc
        self.p(bc, "PROCESSING_FILLER_ENABLED", False)
        self.p(bc, "_tts_engine_kind", return_value="edge")
        self.p(bc, "_filler_barge_in_live", return_value=True)
        self.assertIsNone(bc._music_progress_suppressed())
        # ...while the filler itself is still held by them.
        self.assertEqual(bc._filler_suppressed(), "disabled")

    def test_held_while_he_speaks_or_a_line_plays(self):
        bc = self.bc
        bc._utterance_in_progress[0] = True
        self.assertEqual(bc._music_progress_suppressed(), "owner speaking")
        bc._utterance_in_progress[0] = False
        bc._tts_playback_active[0] = True
        self.assertEqual(bc._music_progress_suppressed(), "speaking")

    def test_held_in_quiet_and_dnd_modes(self):
        bc = self.bc
        sys.modules["skill_dnd_focus_mode"] = types.SimpleNamespace(
            is_focus_mode_active=lambda: True)
        self.assertEqual(bc._music_progress_suppressed(), "dnd")
        sys.modules.pop("skill_dnd_focus_mode")
        sys.modules["skill_night_owl_mode"] = types.SimpleNamespace(
            is_night_owl_active=lambda: True)
        self.assertEqual(bc._music_progress_suppressed(), "night-owl")
        sys.modules.pop("skill_night_owl_mode")
        bc._standby_mode[0] = True
        self.assertEqual(bc._music_progress_suppressed(), "standby")
        bc._standby_mode[0] = False
        bc._tts_muted[0] = True
        self.assertEqual(bc._music_progress_suppressed(), "tray-mute")

    def test_which_actions_get_it(self):
        bc = self.bc
        for name in ("play_music", "play_playlist", "apple_music",
                     "youtube_music", "youtube_play", "netflix"):
            with self.subTest(name=name):
                self.assertTrue(bc._music_progress_wanted(name))
        for name in ("upgrade", "start_overnight_upgrade", "see_screen",
                     "web_search"):
            with self.subTest(name=name):
                self.assertFalse(bc._music_progress_wanted(name))
        self.p(bc, "MUSIC_PROGRESS_LINE_ENABLED", False)
        self.assertFalse(bc._music_progress_wanted("play_music"))
        self.assertIsNone(bc._music_progress_start("play_music"))


@requires_monolith
class ProgressDispatchTests(_Base):
    NAME = "fake_music_play"

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.said = []
        self.spoke = threading.Event()

        def _speak(text, *a, **k):
            self.said.append(text)
            self.spoke.set()
        self.p(bc, "_speak", side_effect=_speak)
        self.p(bc, "_write_hud_state", lambda **k: None)
        self.p(bc, "record_session_action", lambda *a, **k: None)
        self.p(bc, "record_action_history", lambda *a, **k: None)
        self.p(bc, "record_action_error", lambda *a, **k: None)
        self.p(bc, "_cmd_autocorrect", None)
        self.p(bc, "PC_CONTROL_ENABLED", True)
        self.p(bc, "_needs_confirmation", lambda n, a: False)
        self.p(bc, "_jarvis_pushback", lambda n, a: None)
        self.p(bc, "MID_TASK_STATUS_ENABLED", False)
        self.p(bc, "_music_progress_line", None)
        self.p(bc, "_music_progress_suppressed", return_value=None)
        self.p(bc, "LONG_RUNNING_ACTIONS",
               set(bc.LONG_RUNNING_ACTIONS) | {self.NAME})
        self.p(bc, "_MID_TASK_STATUS_BUCKET",
               dict(bc._MID_TASK_STATUS_BUCKET, **{self.NAME: "music"}))

    def _run(self, fn):
        acts = dict(self.bc.ACTIONS)
        acts[self.NAME] = fn
        self.p(self.bc, "ACTIONS", acts)
        with redirect_stdout(io.StringIO()):
            return self.bc.parse_and_run_actions(f"[ACTION: {self.NAME}, x]")

    def test_a_slow_play_says_one_line(self):
        self.p(self.bc, "MUSIC_PROGRESS_LINE_DELAY_S", 0.05)

        def slow(_arg):
            self.spoke.wait(3.0)
            threading.Event().wait(0.3)     # room for a (wrong) second line
            return "playing x"
        _cleaned, results = self._run(slow)
        self.assertEqual(results[0][1], "playing x")
        self.assertEqual(len(self.said), 1)
        self.assertIn(self.said[0], mp.LINES)

    def test_a_play_that_returns_first_says_nothing(self):
        self.p(self.bc, "MUSIC_PROGRESS_LINE_DELAY_S", 0.3)
        self._run(lambda _arg: "playing x")
        self.assertFalse(self.spoke.wait(0.8))
        self.assertEqual(self.said, [])

    def test_a_failed_play_says_nothing_after_it(self):
        self.p(self.bc, "MUSIC_PROGRESS_LINE_DELAY_S", 0.3)

        def boom(_arg):
            raise RuntimeError("player")
        self._run(boom)
        self.assertFalse(self.spoke.wait(0.8))

    def test_switched_off(self):
        self.p(self.bc, "MUSIC_PROGRESS_LINE_ENABLED", False)
        self.p(self.bc, "MUSIC_PROGRESS_LINE_DELAY_S", 0.05)
        self._run(lambda _arg: self.spoke.wait(0.6) and "" or "played")
        self.assertEqual(self.said, [])
