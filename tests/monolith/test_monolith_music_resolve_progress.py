"""v3.0.38 brief L + K in the monolith:

  * L (sheet J-551): _apple_music_resolve_track scores every iTunes
    candidate (core.song_match) - the brief's "Poll by Don Tolliver" plays
    "No Pole", not the API's first hit "No Idea"; a title-and-artist ask with
    no clear match is said honestly (TERMINAL), nothing is opened and his
    player window is left alone;
  * K: a music / video play still running after MUSIC_PROGRESS_LINE_DELAY_S
    says ONE progress line per owner turn through _speak - wired into the
    dispatcher, never after the play returned, never while the gates (his
    voice on the open mic, a line playing, DND / quiet modes) hold it,
    switchable off.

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
    def test_misheard_title_plays_no_pole_and_logs_it(self):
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

    def test_unsure_leaves_his_player_window_alone(self):
        # v3.0.38 review: the visible-play wrapper must not minimize the
        # player noted from his CURRENT song, nor claim it did.
        bc = self.bc
        from core import song_match as sm
        line = sm.UNSURE_PREFIX + ", sir - I heard 'x' by Y."
        self.p(bc, "_apple_music_resolve_track",
               return_value={"unsure": True, "line": line, "closest": []})
        self.p(bc, "_open_url_in_browser")
        self.p(bc, "_stop_jarvis_music_players", return_value=0)
        self.p(bc, "_apple_music_uia_play")
        self.p(bc, "_foreground_now", return_value=(111, "chrome"))
        self.p(bc, "_cursor_keep_begin")
        self.p(bc, "_cursor_keep_end")
        self.p(bc, "_music_stuck_note", return_value="")
        mini = self.p(bc, "_minimize_no_activate", return_value=True)
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {"apple_music": 4242})
        with redirect_stdout(io.StringIO()):
            out = bc._streaming_auto_play("apple_music", "x by Y")
        self.assertEqual(out, TFP + line)
        self.assertNotIn("minimized", out)
        mini.assert_not_called()
        # Any other failed play is still put away.
        self.p(bc, "_streaming_auto_play_steps",
               return_value=TFP + "the player never started, sir.")
        with redirect_stdout(io.StringIO()):
            out = bc._streaming_auto_play("apple_music", "x by Y")
        mini.assert_called_once_with(4242)
        self.assertTrue(out.endswith("It's minimized on the taskbar."))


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
        self.p(bc, "_mic_bus_obj", [None])
        patcher = mock.patch.dict(sys.modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        for mod in ("skill_dnd_focus_mode", "skill_night_owl_mode",
                    "skill_game_mode", "skill_wake_listener"):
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

    def test_held_while_the_open_mic_hears_him_during_the_play(self):
        # v3.0.38 review: a play runs on the main thread, so record_speech
        # is not listening and _utterance_in_progress stays False - the open
        # mic's newest samples are what hold the line.
        bc = self.bc
        loud = [0.05, -0.05] * 4000
        quiet = [0.0005, -0.0005] * 4000

        class Bus:
            def __init__(self, samples):
                self.samples, self.asked = samples, []

            def is_open(self):
                return True

            def last(self, kind, n):
                self.asked.append((kind, n))
                return self.samples
        bus = Bus(loud)
        bc._mic_bus_obj[0] = bus
        self.assertEqual(bc._music_progress_suppressed(), "owner speaking")
        self.assertEqual(bus.asked[0][0], "sup")
        bus.samples = quiet
        self.assertIsNone(bc._music_progress_suppressed())
        # No bus: the wake listener's rolling voice buffer.
        bc._mic_bus_obj[0] = None
        sys.modules["skill_wake_listener"] = types.SimpleNamespace(
            _snapshot_voice_audio=lambda secs, sr: loud)
        self.assertEqual(bc._music_progress_suppressed(), "owner speaking")
        sys.modules["skill_wake_listener"] = types.SimpleNamespace(
            _snapshot_voice_audio=lambda secs, sr: None)
        self.assertIsNone(bc._music_progress_suppressed())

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

    def test_a_retry_in_the_same_turn_says_no_second_line(self):
        self.p(self.bc, "MUSIC_PROGRESS_LINE_DELAY_S", 0.05)
        self.p(self.bc, "_last_owner_turn_at", [500.0])

        def slow(_arg):
            self.spoke.wait(3.0)
            return "failed: the player never started"
        self._run(slow)
        self.assertEqual(len(self.said), 1)
        # The follow-up retry of the same turn: slow again, no line.
        self._run(lambda _arg: threading.Event().wait(0.4) and "" or "x")
        self.assertEqual(len(self.said), 1)
        # His next turn may hear one again.
        self.bc._last_owner_turn_at[0] = 600.0
        self.spoke.clear()
        self._run(slow)
        self.assertEqual(len(self.said), 2)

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
