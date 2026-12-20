"""The 2026-12-11 music / media fixes, monolith side.

A live turn "play <song> on youtube music" opened regular YouTube, pressed F
and maximized the window on the left monitor; 14:07:16 "ok resume it" right
after "pause the music" ran session_resume. Pinned here:

  * the youtube_music service: music.youtube.com, no fullscreen key, never
    maximized, a resolved song opened as music.youtube.com/watch?v=<id>;
  * a plain-YouTube result that is a music video gets no F either;
  * a video JARVIS started is remembered for next_song / previous_song;
  * the routes: "play X on YouTube Music" -> youtube_music, "ok resume it"
    after a pause -> resume_music; the brain's youtube_play / session_resume
    are corrected from this turn's words.

Every real-world edge is faked: no browser, window, key, network or media
session is touched. Synthetic titles only.

    python -m unittest tests.monolith.test_monolith_media_fixes
"""
from __future__ import annotations

import contextlib
import io
import time
from collections import deque
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.monolith.test_monolith_claim_validation import _Base as _ClaimBase


class _MediaBase(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def started_titles(self):
        from core import state
        saved = list(state._jarvis_started_media_titles)
        state._jarvis_started_media_titles[:] = []
        self.addCleanup(lambda: state._jarvis_started_media_titles.__setitem__(
            slice(None), saved))
        return state._jarvis_started_media_titles


@requires_monolith
class YouTubeMusicServiceTests(_MediaBase):

    def test_service_config(self):
        bc = self.bc
        cfg = bc._STREAMING_SERVICES["youtube_music"]
        self.assertIsNone(cfg["fullscreen_key"])
        self.assertTrue(cfg["music"])
        self.assertIn("music.youtube.com", cfg["home"])
        self.assertNotIn("playpause", cfg["play_strategies"])
        # A plain YouTube video stays visible, never full screen (his words,
        # 2026-12-11; 2026-12-12 LIVE music test).
        self.assertIsNone(bc._STREAMING_SERVICES["youtube"]["fullscreen_key"])
        self.assertEqual(bc._normalize_service("youtube music"), "youtube_music")
        self.assertEqual(bc._normalize_service("yt music"), "youtube_music")
        self.assertEqual(bc._normalize_service("youtube"), "youtube")

    def test_registered(self):
        bc = self.bc
        self.assertIn("youtube_music", bc.ACTIONS)
        self.assertIn("youtube_music", bc.MUSIC_ACTION_NAMES)

    def _fullscreen_presses(self, cfg):
        bc = self.bc
        self.p(bc, "UI_AUTOMATION_ENABLED", True)
        self.p(bc, "_streaming_auto_fullscreen_enabled", return_value=True)
        self.p(bc, "_focus_window_hwnd", return_value=True)
        self.p(bc.time, "sleep")
        press = self.p(bc, "ui_press")
        bc._streaming_go_fullscreen(cfg, cfg.get("name", "x"))
        return press

    def test_music_never_goes_fullscreen(self):
        cfg = dict(self.bc._STREAMING_SERVICES["youtube_music"],
                   service_key="youtube_music")
        self._fullscreen_presses(cfg).assert_not_called()

    def test_music_video_on_youtube_never_goes_fullscreen(self):
        cfg = dict(self.bc._STREAMING_SERVICES["youtube"], service_key="youtube",
                   music=True)
        self._fullscreen_presses(cfg).assert_not_called()

    def test_a_youtube_video_never_goes_fullscreen(self):
        # 2026-12-12: visible, never full screen - even a cfg that still
        # carries 'f' (the service key decides).
        cfg = dict(self.bc._STREAMING_SERVICES["youtube"], service_key="youtube",
                   fullscreen_key="f")
        self._fullscreen_presses(cfg).assert_not_called()

    def test_fullscreen_key_per_service(self):
        svc = self.bc._STREAMING_SERVICES
        for key in ("apple_music", "spotify", "youtube", "youtube_music"):
            with self.subTest(key=key):
                self.assertIsNone(svc[key]["fullscreen_key"])
        for key in ("netflix", "prime_video", "disney_plus", "hulu", "max"):
            with self.subTest(key=key):
                self.assertEqual(svc[key]["fullscreen_key"], "f")

    def test_music_services_never_press_f_even_if_a_cfg_says_so(self):
        for key in ("apple_music", "spotify"):
            with self.subTest(key=key):
                cfg = dict(self.bc._STREAMING_SERVICES[key], service_key=key,
                           fullscreen_key="f")
                self._fullscreen_presses(cfg).assert_not_called()

    def test_a_video_service_still_presses_f(self):
        cfg = dict(self.bc._STREAMING_SERVICES["netflix"], service_key="netflix")
        self._fullscreen_presses(cfg).assert_called_once_with("f")

    def _adopt(self, cfg, key):
        bc = self.bc
        win = mock.Mock(_hWnd=4242, title="Song - YouTube Music")
        self.p(bc, "_find_browser_window_matching", return_value=win)
        self.p(bc.time, "sleep")
        self.p(bc, "_monitor_name_for_window", return_value="left")
        self.p(bc._opened_ledger, "note_opened")
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {})
        maxi = self.p(bc, "_ensure_window_visible_maximized")
        bc._adopt_media_window(cfg, key, set(), url="https://example.invalid/")
        return maxi

    def test_music_window_is_recorded_but_not_maximized(self):
        cfg = dict(self.bc._STREAMING_SERVICES["youtube_music"])
        maxi = self._adopt(cfg, "youtube_music")
        maxi.assert_not_called()
        self.assertEqual(self.bc._JARVIS_MEDIA_WINDOW_HWND["youtube_music"], 4242)
        self.assertEqual(cfg["vision_monitor"], "left")

    def test_video_window_is_still_maximized(self):
        cfg = dict(self.bc._STREAMING_SERVICES["youtube"])
        self._adopt(cfg, "youtube").assert_called_once_with(4242)

    def test_resolved_song_opens_on_youtube_music(self):
        cfg = dict(self.bc._STREAMING_SERVICES["youtube_music"])
        out = self.bc._streaming_music_resolved(cfg, "youtube_music", {
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "video_id": "abcdefghijk", "title": "Band - Song (Official Video)"})
        self.assertEqual(out["url"], "https://music.youtube.com/watch?v=abcdefghijk")
        self.assertEqual(cfg["expect_title"], "Band - Song (Official Video)")

    def test_youtube_music_video_is_marked_music(self):
        bc = self.bc
        cfg = dict(bc._STREAMING_SERVICES["youtube"])
        out = bc._streaming_music_resolved(cfg, "youtube", {
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "video_id": "abcdefghijk", "title": "Band - Song (Official Video)"})
        self.assertTrue(cfg.get("music"))
        self.assertIn("www.youtube.com", out["url"])
        cfg2 = dict(bc._STREAMING_SERVICES["youtube"])
        bc._streaming_music_resolved(cfg2, "youtube", {
            "url": "u", "video_id": "abcdefghijk", "title": "How to fix a sink"})
        self.assertFalse(cfg2.get("music"))

    def test_json_escapes_in_the_title_are_decoded(self):
        self.assertEqual(self.bc._yt_json_text("Rock \\u0026 Roll"), "Rock & Roll")
        self.assertEqual(self.bc._yt_json_text("plain"), "plain")

    def test_auto_play_opens_the_music_watch_page_and_remembers_it(self):
        # Music Phase A (2026-12-11): the quiet player - opened in its own
        # window (media=True), never adopted / activated / maximized, the
        # media session confirms it (see test_monolith_music_phase_a).
        bc = self.bc
        titles = self.started_titles()
        self.p(bc, "_youtube_resolve_video", return_value={
            "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "video_id": "abcdefghijk", "title": "Band - Song (Official Video)"})
        opened = self.p(bc, "_open_url_in_browser", return_value="chrome")
        self.p(bc, "_window_handles_snapshot", return_value=set())
        self.p(bc, "_find_browser_window_matching", return_value=None)
        self.p(bc.time, "sleep")
        adopt = self.p(bc, "_adopt_media_window")
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {})
        from core import media_now_playing as mnp
        playing = {"app": "Chrome", "title": "Band - Song (Official Video)",
                   "artist": "Band", "status": "playing"}

        def fake_op(kind, arg=None, runner=None):
            return [playing] if kind == "list" else 0
        self.p(mnp, "session_op", side_effect=fake_op)
        self.p(mnp, "note_last_player")
        out = bc._streaming_auto_play("youtube_music", "song by band")
        self.assertEqual(out, "playing Song by Band on YouTube Music, sir")
        self.assertEqual(opened.call_args[0][0],
                         "https://music.youtube.com/watch?v=abcdefghijk")
        self.assertTrue(opened.call_args[1].get("media"))
        adopt.assert_not_called()
        self.assertEqual([t for t, _ in titles][0],
                         "Band - Song (Official Video)")

    def test_media_session_confirms_the_song(self):
        bc = self.bc
        cfg = {"smtc_confirm": True, "expect_title": "Band - Song (Official Video)"}
        snap = {"app": "Chrome", "title": "Song", "artist": "Band",
                "status": "playing", "playing": True}
        with mock.patch("core.media_now_playing.get_now_playing", return_value=snap):
            ok, _ = bc._streaming_title_confirms_playback(cfg)
        self.assertTrue(ok)
        other = dict(snap, title="Another Tune")
        with mock.patch("core.media_now_playing.get_now_playing", return_value=other):
            ok, _ = bc._streaming_title_confirms_playback(cfg)
        self.assertFalse(ok)
        with mock.patch("core.media_now_playing.get_now_playing", return_value=None):
            ok, _ = bc._streaming_title_confirms_playback(cfg)
        self.assertFalse(ok)


@requires_monolith
class MediaRouteTests(_MediaBase):
    def setUp(self):
        super().setUp()
        bc = self.bc
        self.p(bc, "PC_CONTROL_ENABLED", True)
        self.p(bc, "_screen_route_reply", return_value=None)
        self.p(bc, "_camera_ask_route_reply", return_value=None)
        if hasattr(bc, "_file_undo_route_reply"):
            self.p(bc, "_file_undo_route_reply", return_value=None)
        self.p(bc, "_front_browser_page", return_value=None)
        self.paused = self.p(bc, "_media_session_paused", return_value=False)

    def history(self, *entries):
        self.p(self.bc, "_action_history", deque(entries, maxlen=5))

    def test_play_on_youtube_music_routes_to_youtube_music(self):
        tok = self.bc._utterance_route_reply(
            "play back in black by ac dc on youtube music")
        self.assertEqual(tok, "[ACTION: youtube_music, back in black by ac dc]")

    def test_ok_resume_it_after_a_pause(self):
        self.history({"action": "pause_music", "arg": "", "result": "paused Chrome, sir",
                      "at": time.time() - 20})
        self.assertEqual(self.bc._utterance_route_reply("ok resume it"),
                         "[ACTION: resume_music]")

    def test_resume_with_nothing_paused_is_not_claimed(self):
        self.history()
        self.assertNotEqual(self.bc._utterance_route_reply("ok resume it"),
                            "[ACTION: resume_music]")
        self.assertNotEqual(self.bc._utterance_route_reply("play it again"),
                            "[ACTION: resume_music]")

    def test_resumed_since_the_pause_is_not_a_recent_pause(self):
        now = time.time()
        self.history({"action": "pause_music", "at": now - 30},
                     {"action": "resume_music", "at": now - 10})
        self.assertIsNone(self.bc._last_pause_music_age_s())

    def test_route_switch_off(self):
        self.history({"action": "pause_music", "at": time.time() - 20})
        self.p(self.bc, "MEDIA_RESUME_ROUTE", False, create=True)
        self.assertIsNone(self.bc._media_resume_route_reply("ok resume it"))


@requires_monolith
class LiveTurnTests(_ClaimBase):
    """The live turns through the REAL dispatch, every action stubbed."""

    def setUp(self):
        super().setUp()
        bc = self.bc
        self._p(bc, "_UTTERANCE_ROUTES", [])
        self._p(bc, "_media_session_paused", return_value=False)
        self._stub("youtube_music", "playing 'x' on YouTube Music")
        self._stub("youtube_play", "playing 'x' on YouTube")
        self._stub("resume_music", "resumed Chrome, sir")
        self._stub("session_resume", "No clear recollection, sir.")
        self.llm = self._p(bc, "get_response_with_animation",
                           return_value="Of course, sir. [ACTION: session_resume]")
        self._p(bc, "get_followup_response", side_effect=[None] * 8)

    def _run(self, text):
        with contextlib.redirect_stdout(io.StringIO()):
            self.bc._run_llm_dispatch(text)

    def test_play_on_youtube_music_runs_youtube_music(self):
        self._run("play back in black by ac dc on youtube music")
        self.assertEqual(self.calls["youtube_music"], ["back in black by ac dc"])
        self.assertEqual(self.calls["youtube_play"], [])
        self.llm.assert_not_called()

    def test_ok_resume_it_after_a_pause_resumes_the_music(self):
        self._p(self.bc, "_action_history", deque(
            [{"action": "pause_music", "arg": "", "at": time.time() - 20}],
            maxlen=5))
        self._run("ok resume it")
        self.assertEqual(self.calls["resume_music"], [""])
        self.assertEqual(self.calls["session_resume"], [])
        self.llm.assert_not_called()


@requires_monolith
class BrainAliasTests(_MediaBase):
    def said(self, text):
        self.p(self.bc, "_last_user_text", [text])

    def test_youtube_play_becomes_youtube_music(self):
        self.said("put back in black on youtube music please and turn it up")
        self.assertEqual(self.bc._youtube_music_alias("youtube_play", "back in black"),
                         "youtube_music")

    def test_plain_youtube_stays(self):
        self.said("play back in black on youtube")
        self.assertEqual(self.bc._youtube_music_alias("youtube_play", "back in black"),
                         "youtube_play")

    def test_session_resume_after_a_pause_is_resume_music(self):
        bc = self.bc
        self.said("ok resume it")
        self.p(bc, "_action_history", deque(
            [{"action": "pause_music", "at": time.time() - 20}], maxlen=5))
        self.p(bc, "_media_session_paused", return_value=False)
        self.assertEqual(bc._session_resume_media_alias("session_resume"),
                         "resume_music")

    def test_session_resume_for_the_conversation_stays(self):
        bc = self.bc
        self.p(bc, "_action_history", deque(
            [{"action": "pause_music", "at": time.time() - 20}], maxlen=5))
        self.p(bc, "_media_session_paused", return_value=True)
        self.said("where did we leave off")
        self.assertEqual(bc._session_resume_media_alias("session_resume"),
                         "session_resume")

    def test_a_stale_paused_session_alone_is_not_resume_music(self):
        # Review 2026-12-11: a tab paused hours ago, no recent pause_music.
        bc = self.bc
        self.said("ok resume it")
        self.p(bc, "_action_history", deque([], maxlen=5))
        self.p(bc, "_media_session_paused", return_value=True)
        self.assertEqual(bc._session_resume_media_alias("session_resume"),
                         "session_resume")

    def test_continue_and_pick_up_name_the_conversation(self):
        bc = self.bc
        self.p(bc, "_action_history", deque(
            [{"action": "pause_music", "at": time.time() - 20}], maxlen=5))
        for text in ("let's continue", "pick up from before",
                     "pick it up again"):
            with self.subTest(text=text):
                self.said(text)
                self.assertEqual(
                    bc._session_resume_media_alias("session_resume"),
                    "session_resume")

    def test_session_resume_with_nothing_paused_stays(self):
        bc = self.bc
        self.said("resume")
        self.p(bc, "_action_history", deque([], maxlen=5))
        self.p(bc, "_media_session_paused", return_value=False)
        self.assertEqual(bc._session_resume_media_alias("session_resume"),
                         "session_resume")
