"""Music Phase A, monolith side (v3.0.36).

  * the quiet player (_music_quiet_play): JARVIS's previous player paused
    through the media session and its own window closed (LIVE 119), the new
    one opened as a dedicated window (media=True) that is never activated,
    maximized or put in full screen (LIVE 87/115), confirmed by the media
    session, then minimized without activation; an unconfirmed play is a
    TERMINAL line, never "playing";
  * the hands-off fence around the monolith's hands;
  * play_* actions: a long-running "music" line at 2.5 s and a verbatim
    result (LIVE 89/114/117: 37-44 s of silence).

Every window, media session, browser and key is faked. Synthetic titles.

    python tools/run_tests.py tests.monolith.test_monolith_music_phase_a
"""
from __future__ import annotations

from unittest import mock

from core import hands_off
from core import media_now_playing as mnp
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith


class _Win:
    def __init__(self, hwnd, title):
        self._hWnd = hwnd
        self.title = title
        self.activated = False

    def activate(self):
        self.activated = True


@requires_monolith
class QuietPlayerTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.ops = []
        self.status = "playing"

        def fake_op(kind, arg=None, runner=None):
            self.ops.append((kind, arg))
            if kind == "list":
                return [{"app": "Chrome", "title": "Lofi Girl - Chill Mix",
                         "artist": "Lofi Girl", "status": self.status}]
            return 1 if kind == "pause_titles" else True
        self.p(mnp, "session_op", side_effect=fake_op)
        self.p(mnp, "note_last_player")
        self.p(mnp, "note_started_media")
        self.p(mnp, "recent_started_titles", return_value=("Old Song",))
        self.p(mnp, "last_player", return_value={})
        self.opened = self.p(bc, "_open_url_in_browser", return_value="chrome")
        self.p(bc, "_window_handles_snapshot", return_value=set())
        self.win = _Win(4242, "Lofi Girl - YouTube Music - Google Chrome")
        self.p(bc, "_find_browser_window_matching", return_value=self.win)
        self.p(bc.time, "sleep")
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)
        self.maximize = self.p(bc, "_ensure_window_visible_maximized")
        self.full = self.p(bc, "_streaming_go_fullscreen")
        self.closed = self.p(bc, "_close_browser_windows_matching",
                             return_value=1)
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {"youtube": 77})
        self.p(bc, "_youtube_resolve_video", return_value={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "video_id": "abcdefghijk", "title": "Lofi Girl - Chill Mix"})
        self.p(bc._opened_ledger, "note_opened")

    def play(self):
        return self.bc._streaming_auto_play("youtube_music", "lofi music mix")

    def test_plays_quietly_and_says_what_plays(self):
        out = self.play()
        self.assertEqual(out, "playing Chill Mix by Lofi Girl on YouTube Music, sir")
        self.assertTrue(self.opened.call_args.kwargs.get("media"))
        self.assertIsNone(self.opened.call_args.kwargs.get("close_hwnd"))
        self.assertFalse(self.win.activated)
        self.maximize.assert_not_called()
        self.full.assert_not_called()
        self.minimize.assert_called_once_with(4242)
        self.assertEqual(self.bc._JARVIS_MEDIA_WINDOW_HWND.get("youtube_music"),
                         4242)

    def test_previous_player_paused_first_then_only_its_window_closed(self):
        # LIVE 119: JARVIS's earlier YouTube window kept playing.
        self.play()
        self.assertEqual(self.ops[0][0], "pause_titles")
        self.assertIn("Old Song", self.ops[0][1])
        self.closed.assert_called_once_with(None, only_hwnd=77)
        self.assertNotIn("youtube", self.bc._JARVIS_MEDIA_WINDOW_HWND)

    def test_never_confirmed_is_terminal_not_playing(self):
        self.status = "paused"
        out = self.play()
        self.assertTrue(out.startswith(TFP))
        self.assertIn("hasn't started playing", out)
        self.minimize.assert_not_called()
        # One TryPlay nudge on the paused session, never a key.
        self.assertEqual(sum(1 for k, _ in self.ops if k == "play_title"), 1)

    def test_nothing_found_is_terminal(self):
        self.p(self.bc, "_youtube_resolve_video", return_value=None)
        out = self.play()
        self.assertTrue(out.startswith(TFP))
        self.opened.assert_not_called()

    def test_the_fence_is_up_while_it_plays(self):
        seen = []
        self.opened.side_effect = (
            lambda *a, **k: seen.append(hands_off.active()) or "chrome")
        self.play()
        self.assertEqual(seen, ["music:youtube_music"])
        self.assertEqual(hands_off.active(), "")

    def test_a_plain_youtube_music_video_is_not_the_quiet_player(self):
        # Verifier 2026-12-11: "play the X music video on youtube" - a plain
        # YouTube result titled "(Official Video)" sets cfg["music"] (no full
        # screen, no maximize) but is a video he asked to WATCH. It must not
        # go to the quiet player, which minimizes the window and closes his
        # other JARVIS players.
        bc = self.bc

        class _Stop(Exception):
            pass
        self.p(bc, "_youtube_resolve_video", return_value={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "video_id": "abcdefghijk",
            "title": "Example Band - Example Song (Official Video)"})
        quiet = self.p(bc, "_music_quiet_play", return_value="quiet")
        self.p(bc, "_foreground_now", return_value=None)
        self.opened.side_effect = _Stop
        with self.assertRaises(_Stop):
            bc._streaming_auto_play("youtube", "example song music video")
        quiet.assert_not_called()
        self.minimize.assert_not_called()
        self.assertFalse([k for k, _ in self.ops if k == "pause_titles"])

    def test_youtube_music_is_the_quiet_player(self):
        quiet = self.p(self.bc, "_music_quiet_play", return_value="quiet")
        self.assertEqual(self.play(), "quiet")
        quiet.assert_called_once()


@requires_monolith
class HandsOffWiringTests(MonolithGlobalsTestCase):
    def tearDown(self):
        hands_off.reset()
        super().tearDown()

    def test_hands_refused_inside_the_fence(self):
        bc = self.bc
        pag = mock.Mock()
        with hands_off.fence("music:test"):
            with self.assertRaises(hands_off.HandsOffRefused):
                bc._ui_safe(pag, pag.click, 1, 2)
            with self.assertRaises(hands_off.HandsOffRefused):
                bc._focus_window_hwnd(123)
            with self.assertRaises(hands_off.HandsOffRefused):
                bc._ensure_window_visible_maximized(123)
            with self.assertRaises(hands_off.HandsOffRefused):
                bc._media_key_with_focus("playpause", "play", "x")
        pag.click.assert_not_called()

    def test_adopt_never_activates_music(self):
        bc = self.bc
        win = _Win(9, "Song - YouTube Music")
        with mock.patch.object(bc, "_find_browser_window_matching",
                               return_value=win), \
             mock.patch.object(bc, "_ensure_window_visible_maximized") as mx, \
             mock.patch.object(bc, "_monitor_name_for_window",
                               return_value=None), \
             mock.patch.object(bc, "_JARVIS_MEDIA_WINDOW_HWND", {}), \
             mock.patch.object(bc._opened_ledger, "note_opened"):
            bc._adopt_media_window({"tab_match": ["youtube music"],
                                    "music": True}, "youtube_music", set())
        self.assertFalse(win.activated)
        mx.assert_not_called()


@requires_monolith
class MusicActionSetTests(MonolithGlobalsTestCase):
    def test_play_actions_speak_early_and_verbatim(self):
        bc = self.bc
        for name in ("play_music", "play_playlist", "shuffle_library",
                     "play_vibe", "play_mood"):
            self.assertIn(name, bc.LONG_RUNNING_ACTIONS)
            self.assertEqual(bc._MID_TASK_STATUS_BUCKET.get(name), "music")
            self.assertEqual(bc._MID_TASK_DELAY_S.get(name), 2.5)
            self.assertIn(name, bc.SPEAK_RESULT_VERBATIM_ACTIONS)
            self.assertNotIn(name, bc.INFORMATIVE_ACTIONS)
        self.assertIn("play_mood", bc.ACTIONS)
        self.assertIn("play_mood", bc.MUSIC_ACTION_NAMES)
        self.assertTrue(bc._pick_mid_task_status_line("play_mood"))
