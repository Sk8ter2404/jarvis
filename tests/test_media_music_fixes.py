"""The 2026-12-11 music / media fixes (light tier: no monolith).

Live test day 2026-12-11:
  1  "play <song> on youtube music" played on regular YouTube, pressed F and
     maximized a window: core.dispatcher.youtube_music_route + the
     youtube_music action (the monolith side is in
     tests/monolith/test_monolith_media_fixes.py);
  2  next_song / previous_song refused a VEVO video JARVIS had started:
     core.media_now_playing.looks_like_music_video / is_music_session and
     the started-media titles (tests/test_actions_sec2.py has the actions);
  3  "ok resume it" right after pause_music ran session_resume:
     core.dispatcher.media_resume_route and the prompt lines;
  4  "what's playing" read "(Official 4K Video) by ...VEVO":
     core.media_now_playing.clean_now_playing;
  5  volume_down then volume_up did not land where it started: exact
     endpoint steps (core.actions._nudge_volume);
  6  "nothing is playing" told him to open Apple Music.

Synthetic titles; nothing real is played, read or changed.

    python -m pytest -q tests/test_media_music_fixes.py
"""
from __future__ import annotations

import unittest
from unittest import mock

import core.actions as A
import core.media_now_playing as m
from core import dispatcher
from core import prompts
from core import state


# ── 2: music videos ─────────────────────────────────────────────────────────
class LooksLikeMusicVideoTests(unittest.TestCase):

    def test_vevo_official_video(self):
        self.assertTrue(m.looks_like_music_video({
            "app": "Chrome", "title": "AC/DC - Back In Black (Official 4K Video)",
            "artist": "acdcVEVO"}))

    def test_topic_channel(self):
        self.assertTrue(m.looks_like_music_video(
            {"app": "Chrome", "title": "Song", "artist": "Artist - Topic"}))

    def test_bracket_tags(self):
        for title in ("Song [Official Audio]", "Song (Lyric Video)",
                      "Song (Official Music Video)", "Song (Lyrics)",
                      "Song (Audio)", "Song (Official Visualizer)"):
            with self.subTest(title=title):
                self.assertTrue(m.looks_like_music_video(
                    {"app": "Chrome", "title": title, "artist": "Some Channel"}))

    def test_not_music(self):
        for info in ({"app": "Chrome", "title": "Episode 3", "artist": "Some Channel"},
                     {"app": "Chrome", "title": "Big Movie (Official Trailer)",
                      "artist": "Studio"},
                     {"app": "VLC", "title": "Song (Official Video)",
                      "artist": "bandVEVO"}):
            with self.subTest(info=info):
                self.assertFalse(m.looks_like_music_video(info))

    def test_is_music_session_keeps_the_web_player_rule(self):
        self.assertTrue(m.is_music_session(
            {"app": "Chrome", "title": "Billie Jean", "artist": "Michael Jackson",
             "album": "Thriller"}))
        self.assertFalse(m.is_music_session({"app": "Chrome", "title": "Episode 3"}))

    def test_a_music_session_is_skipped_on_next(self):
        sessions = [{"app": "Chrome", "status": "playing", "current": True,
                     "music": "web"}]
        self.assertEqual(m.choose_transport_target(sessions, "next"), ("go", 0))


class StartedMediaTests(unittest.TestCase):
    def setUp(self):
        saved = list(state._jarvis_started_media_titles)
        state._jarvis_started_media_titles[:] = []
        self.addCleanup(lambda: state._jarvis_started_media_titles.__setitem__(
            slice(None), saved))

    def test_recent_titles_newest_first_and_expiry(self):
        m.note_started_media("Old Song", now=1000.0)
        m.note_started_media("New Song", now=1900.0)
        self.assertEqual(m.recent_started_titles(1800, now=2000.0),
                         ("New Song", "Old Song"))
        self.assertEqual(m.recent_started_titles(500, now=2000.0), ("New Song",))

    def test_bounded_to_five(self):
        for i in range(8):
            m.note_started_media(f"Song {i}", now=100.0 + i)
        self.assertEqual(len(state._jarvis_started_media_titles), 5)
        self.assertEqual(m.recent_started_titles(1e6, now=200.0)[0], "Song 7")

    def test_blank_title_is_not_recorded(self):
        m.note_started_media("  ")
        self.assertEqual(state._jarvis_started_media_titles, [])


# ── 4: a clean "what's playing" ─────────────────────────────────────────────
class CleanNowPlayingTests(unittest.TestCase):

    def test_vevo_video(self):
        self.assertEqual(
            m.clean_now_playing("AC/DC - Back In Black (Official 4K Video)",
                                "acdcVEVO"),
            ("Back In Black", "AC/DC"))

    def test_topic_channel(self):
        self.assertEqual(m.clean_now_playing("Song [Official Audio]",
                                             "Artist - Topic"),
                         ("Song", "Artist"))

    def test_plain_song_unchanged(self):
        self.assertEqual(m.clean_now_playing("Billie Jean", "Michael Jackson"),
                         ("Billie Jean", "Michael Jackson"))

    def test_meaningful_brackets_kept(self):
        self.assertEqual(m.clean_now_playing("Song (Live at Wembley)", "Band"),
                         ("Song (Live at Wembley)", "Band"))
        self.assertEqual(m.clean_now_playing("Song (feat. Someone)", "Band"),
                         ("Song (feat. Someone)", "Band"))

    def test_no_dash_unrelated_channel_unchanged(self):
        self.assertEqual(m.clean_now_playing("How to fix a sink", "Some Channel"),
                         ("How to fix a sink", "Some Channel"))

    def test_dash_with_an_unrelated_channel_is_not_split(self):
        self.assertEqual(m.clean_now_playing("Part 1 - The Start", "Some Channel"),
                         ("Part 1 - The Start", "Some Channel"))

    def test_same_name_channel_splits(self):
        self.assertEqual(m.clean_now_playing("Band - Song (Official Video)", "Band"),
                         ("Song", "Band"))

    def test_remastered_year_dropped(self):
        self.assertEqual(m.clean_now_playing("Song (Remastered 2009)", "Band"),
                         ("Song", "Band"))

    def test_tray_text_is_clean(self):
        saved = (m._available, m._snapshot, m._last_read)
        self.addCleanup(lambda: setattr(m, "_available", saved[0])
                        or setattr(m, "_snapshot", saved[1])
                        or setattr(m, "_last_read", saved[2]))
        m._available = False
        m._snapshot = {"app": "Chrome", "title": "Band - Song (Official Video)",
                       "artist": "bandVEVO", "status": "playing", "playing": True}
        self.assertEqual(m.now_playing_text(), "Song — Band")


# ── 5: exact volume nudges ──────────────────────────────────────────────────
class _FakeEndpoint:
    def __init__(self, level):
        self.level = level

    def GetMasterVolumeLevelScalar(self):
        return self.level

    def SetMasterVolumeLevelScalar(self, value, _ctx):
        self.level = value

    muted = False

    def GetMute(self):
        return int(self.muted)

    def SetMute(self, value, _ctx):
        self.muted = bool(value)


class VolumeNudgeTests(unittest.TestCase):
    def setUp(self):
        self.bc = mock.Mock()
        self.pag = mock.Mock()
        self.bc._get_pyautogui.return_value = self.pag
        p = mock.patch.object(A, "_bc", return_value=self.bc)
        p.start()
        self.addCleanup(p.stop)

    def _endpoint(self, level):
        ep = _FakeEndpoint(level)
        p = mock.patch.object(A, "_endpoint_volume", return_value=ep)
        p.start()
        self.addCleanup(p.stop)
        return ep

    def test_down_then_up_lands_where_it_started(self):
        ep = self._endpoint(0.24)
        down = A._act_volume_down("")
        up = A._act_volume_up("")
        self.assertAlmostEqual(ep.level, 0.24)
        self.assertEqual(down, "volume down to 22 percent, sir")
        self.assertEqual(up, "volume up to 24 percent, sir")
        self.pag.press.assert_not_called()

    def test_clamped_at_both_ends(self):
        ep = self._endpoint(0.01)
        self.assertIn("0 percent", A._act_volume_down(""))
        self.assertEqual(ep.level, 0.0)
        ep.level = 0.99
        self.assertIn("100 percent", A._act_volume_up(""))
        self.assertEqual(ep.level, 1.0)

    def test_step_follows_the_setting(self):
        ep = self._endpoint(0.50)
        with mock.patch("core.config.VOLUME_NUDGE_PCT", 5, create=True):
            self.assertIn("45 percent", A._act_volume_down(""))
        self.assertAlmostEqual(ep.level, 0.45)

    def test_falls_back_to_the_key_without_an_endpoint(self):
        with mock.patch.object(A, "_endpoint_volume",
                               side_effect=OSError("no device")):
            self.assertEqual(A._act_volume_down(""), "volume down")
        self.pag.press.assert_called_once_with("volumedown")

    def test_up_unmutes_a_muted_endpoint(self):
        # Review 2026-12-11: the volume-up key unmuted; the scalar does not.
        ep = self._endpoint(0.22)
        ep.muted = True
        self.assertEqual(A._act_volume_up(""), "volume up to 24 percent, sir")
        self.assertFalse(ep.muted)

    def test_down_leaves_mute_alone(self):
        ep = self._endpoint(0.24)
        ep.muted = True
        A._act_volume_down("")
        self.assertTrue(ep.muted)

    def test_a_failed_mute_read_still_sets_the_level(self):
        ep = self._endpoint(0.22)
        with mock.patch.object(ep, "GetMute", side_effect=OSError("com")):
            self.assertIn("24 percent", A._act_volume_up(""))
        self.assertAlmostEqual(ep.level, 0.24)

    def test_result_is_not_failure_shaped(self):
        from core.failure_markers import FAILURE_MARKERS
        self._endpoint(0.3)
        out = A._act_volume_up("").lower()
        self.assertFalse(any(mk in out for mk in FAILURE_MARKERS))


# ── 6: the nothing-playing line ─────────────────────────────────────────────
class NothingPlayingLineTests(unittest.TestCase):
    def test_no_apple_music_instruction(self):
        self.assertNotIn("Apple Music", A._NOTHING_PLAYING_MSG)
        self.assertIn("Nothing seems to be playing", A._NOTHING_PLAYING_MSG)


# ── 1: the YouTube Music route ──────────────────────────────────────────────
class YouTubeMusicRouteTests(unittest.TestCase):

    def test_the_live_sentence(self):
        self.assertEqual(
            dispatcher.youtube_music_route(
                "play back in black by ac dc on youtube music"),
            "[ACTION: youtube_music, back in black by ac dc]")

    def test_wake_word_and_yt_music(self):
        self.assertEqual(
            dispatcher.youtube_music_route("Jarvis, play Clair de Lune on YT music."),
            "[ACTION: youtube_music, Clair de Lune]")

    def test_plain_youtube_stays_youtube_play(self):
        self.assertIsNone(dispatcher.youtube_music_route(
            "play back in black on youtube"))
        self.assertEqual(dispatcher.youtube_play_route(
            "play back in black on youtube"),
            "[ACTION: youtube_play, back in black]")
        # The YouTube route never takes the "music" tail.
        self.assertIsNone(dispatcher.youtube_play_route(
            "play back in black on youtube music"))

    def test_vague_or_extra_clause_is_not_claimed(self):
        for text in ("play it on youtube music", "play some music on youtube music",
                     "play X on youtube music on the left monitor",
                     "search for X on youtube music"):
            with self.subTest(text=text):
                self.assertIsNone(dispatcher.youtube_music_route(text))

    def test_says_youtube_music(self):
        self.assertTrue(dispatcher.says_youtube_music("put that on YouTube Music"))
        self.assertFalse(dispatcher.says_youtube_music("play it on YouTube"))

    def test_action_registered_in_core_actions(self):
        self.assertIn("_act_youtube_music", A.__all__)
        bc = mock.Mock()
        bc._streaming_auto_play.return_value = "playing 'x' on YouTube Music"
        with mock.patch.object(A, "_bc", return_value=bc):
            A._act_youtube_music("Clair de Lune")
        bc._streaming_auto_play.assert_called_once_with("youtube_music",
                                                        "Clair de Lune")


# ── 3: "resume it" after a pause ────────────────────────────────────────────
class MediaResumeRouteTests(unittest.TestCase):
    TOK = "[ACTION: resume_music]"

    def r(self, text, age=20.0, paused=False):
        return dispatcher.media_resume_route(
            text, recent_pause_age_s=age, media_paused=paused)

    def test_bare_resumes_after_a_recent_pause(self):
        for text in ("ok resume it", "resume", "Jarvis, resume it.",
                     "unpause it", "play it again", "okay keep playing",
                     "continue the music", "resume the song please"):
            with self.subTest(text=text):
                self.assertEqual(self.r(text), self.TOK)

    def test_nothing_paused_is_not_claimed(self):
        for text in ("play it again", "resume", "ok resume it"):
            with self.subTest(text=text):
                self.assertIsNone(self.r(text, age=None, paused=False))
                self.assertIsNone(self.r(text, age=3600.0, paused=False))

    def test_a_paused_media_session_is_enough(self):
        self.assertEqual(self.r("resume it", age=None, paused=lambda: True),
                         self.TOK)

    def test_bare_continue_needs_a_recent_pause(self):
        # Review 2026-12-11: "continue" / "carry on" also steer a task or
        # ask JARVIS to keep talking; a tab paused hours ago is not enough.
        for text in ("continue", "Jarvis, continue.", "carry on",
                     "ok continue it", "carry on please"):
            with self.subTest(text=text):
                self.assertIsNone(self.r(text, age=None,
                                         paused=lambda: True))
                self.assertIsNone(self.r(text, age=3600.0,
                                         paused=lambda: True))
                self.assertEqual(self.r(text, age=20.0), self.TOK)

    def test_explicit_resume_still_uses_a_paused_session(self):
        for text in ("resume", "unpause", "continue the music",
                     "resume the song please"):
            with self.subTest(text=text):
                self.assertEqual(self.r(text, age=None,
                                        paused=lambda: True), self.TOK)

    def test_media_session_read_only_when_needed(self):
        probe = mock.Mock(return_value=True)
        self.r("what time is it", age=None, paused=probe)
        self.r("resume it", age=5.0, paused=probe)
        probe.assert_not_called()

    def test_conversation_and_songs_are_never_claimed(self):
        for text in ("resume our conversation", "where did we leave off",
                     "play it again by some artist", "play Play It Again",
                     "resume the conversation"):
            with self.subTest(text=text):
                self.assertIsNone(self.r(text))


class PromptTests(unittest.TestCase):
    def test_bare_resume_left_the_session_resume_triggers(self):
        text = prompts.PC_CONTROL_PROMPT
        i = text.index("SESSION RESUME:")
        section = text[i:text.index("DO-NOT-DISTURB", i)]
        self.assertNotIn("'resume',", section)
        self.assertIn("resume_music", section)
        # Conditional (review 2026-12-11): only while music is paused.
        self.assertIn("While music is paused", section)

    def test_music_examples(self):
        # Kept short (scorecard 12-11 multi-01 / n066: these lines must not
        # push a streaming turn over the prompt budget). A bare 'resume' is
        # the music; "on YouTube Music" is youtube_music (also code-routed by
        # dispatcher.youtube_music_route).
        text = prompts.PC_CONTROL_PROMPT
        self.assertIn("'resume' / 'resume the music'    → [ACTION: resume_music]",
                      text)
        self.assertIn("youtube_music, <query>     — YouTube Music\n", text)


if __name__ == "__main__":
    unittest.main()
