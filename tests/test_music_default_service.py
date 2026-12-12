"""MUSIC_DEFAULT_SERVICE - the default music player is a real setting
(2026-12-12).

  * the setting: a core/config.py constant that data/user_settings.json
    overrides, validated (a bad value falls back to 'youtube_music'), an enum
    in the Settings window's Music group; the legacy MUSIC_PHASE_A_YOUTUBE
    flag still wins when code / a test sets it;
  * BOTH values, every music path: play_music, play_mood, apple_music,
    youtube_music, spotify, play_streaming and the chain resolver;
  * a service he names wins: "on YouTube Music" / "on YouTube" plays there
    and never says "Apple Music isn't hooked up yet"; Spotify is the honest
    line in either mode, on every path, never a Spotify window;
  * 'apple_music' mode: a mood searches a MIX (LIVE 88), never the bare word;
  * an empty ask never opens a signed-out, maximized home page.

Every boundary is faked (the monolith is a Mock; no window, media session,
browser or network). Synthetic titles only.

    python tools/run_tests.py tests.test_music_default_service
"""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

import core.config as cfg
from core import actions as A
from core import dispatcher as d
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests.test_actions_sec2 import _BaseActTest

_APPLE_LEAD = "Apple Music isn't hooked up yet"
_PLAYING = "playing Example Song by Example Band on YouTube Music, sir"


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ── the setting ──────────────────────────────────────────────────────────
class MusicDefaultServiceSettingTests(unittest.TestCase):
    def setUp(self):
        orig = cfg.MUSIC_DEFAULT_SERVICE
        self.addCleanup(setattr, cfg, "MUSIC_DEFAULT_SERVICE", orig)

    def _apply(self, fake: dict) -> None:
        m = mock.mock_open(read_data=json.dumps(fake))
        with mock.patch("core.config.os.path.exists", return_value=True), \
             mock.patch("core.config.open", m, create=True), \
             contextlib.redirect_stderr(io.StringIO()):
            cfg._apply_user_settings()

    def test_code_default_is_the_quiet_player(self):
        self.assertIn(cfg.MUSIC_DEFAULT_SERVICE, ("youtube_music",
                                                  "apple_music"))
        self.assertFalse(hasattr(cfg, "MUSIC_PHASE_A_YOUTUBE"))

    def test_loads_from_user_settings(self):
        self._apply({"MUSIC_DEFAULT_SERVICE": "apple_music"})
        self.assertEqual(cfg.MUSIC_DEFAULT_SERVICE, "apple_music")
        self._apply({"MUSIC_DEFAULT_SERVICE": "youtube_music"})
        self.assertEqual(cfg.MUSIC_DEFAULT_SERVICE, "youtube_music")

    def test_a_spelling_variant_is_canonicalised(self):
        self._apply({"MUSIC_DEFAULT_SERVICE": "Apple Music"})
        self.assertEqual(cfg.MUSIC_DEFAULT_SERVICE, "apple_music")
        self._apply({"MUSIC_DEFAULT_SERVICE": "YouTube-Music"})
        self.assertEqual(cfg.MUSIC_DEFAULT_SERVICE, "youtube_music")

    def test_a_bad_value_falls_back_to_the_quiet_player(self):
        for bad in ("tidal", "spotify", "", 123, None, ["apple_music"]):
            with self.subTest(bad=bad):
                cfg.MUSIC_DEFAULT_SERVICE = "apple_music"
                self._apply({"MUSIC_DEFAULT_SERVICE": bad})
                self.assertIn(cfg.MUSIC_DEFAULT_SERVICE,
                              ("youtube_music", "apple_music"))
                if bad not in (None, ["apple_music"]):
                    # A str / number is applied, then validated.
                    self.assertEqual(cfg.MUSIC_DEFAULT_SERVICE,
                                     "youtube_music")

    def test_normalize(self):
        n = cfg.normalize_music_service
        self.assertEqual(n("youtube"), "youtube_music")
        self.assertEqual(n(" Apple "), "apple_music")
        self.assertIsNone(n("spotify"))
        self.assertIsNone(n(object()))

    def test_settings_window_music_enum(self):
        from tools import settings_window as sw
        row = sw.SCHEMA["MUSIC_DEFAULT_SERVICE"]
        self.assertEqual(row["type"], "enum")
        self.assertEqual(sorted(row["choices"]),
                         ["apple_music", "youtube_music"])
        self.assertEqual(row["default"], "youtube_music")   # the code default
        music = dict(sw.TAB_SECTIONS[row["tab"]])["Music"]
        self.assertIn("MUSIC_DEFAULT_SERVICE", music)
        self.assertIn("MUSIC_DEFAULT_SERVICE", sw.persisted_keys())


class MusicDefaultServiceReaderTests(unittest.TestCase):
    def test_reads_the_setting(self):
        with mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "apple_music"):
            self.assertEqual(A._music_default_service(), "apple_music")
            self.assertFalse(A._music_phase_a_on())
        with mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "youtube_music"):
            self.assertTrue(A._music_phase_a_on())

    def test_a_bad_live_value_is_the_quiet_player(self):
        with mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "winamp"):
            self.assertEqual(A._music_default_service(), "youtube_music")

    def test_legacy_flag_still_wins(self):
        with mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "youtube_music"), \
             mock.patch("core.config.MUSIC_PHASE_A_YOUTUBE", False,
                        create=True):
            self.assertEqual(A._music_default_service(), "apple_music")
        with mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "apple_music"), \
             mock.patch("core.config.MUSIC_PHASE_A_YOUTUBE", True,
                        create=True):
            self.assertEqual(A._music_default_service(), "youtube_music")


# ── both modes, every path ───────────────────────────────────────────────
class _ModeBase(_BaseActTest):
    MODE = "youtube_music"

    def setUp(self):
        super().setUp()
        p = mock.patch("core.config.MUSIC_DEFAULT_SERVICE", self.MODE)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(A, "_turn_said", return_value="")
        self.said = p.start()
        self.addCleanup(p.stop)
        bc = self.bc
        bc._streaming_auto_play.return_value = _PLAYING
        bc._looks_like_playlist_request.return_value = (False, None)
        bc._normalize_service.side_effect = lambda s: (s or "").strip().lower()
        bc._STREAMING_SERVICES = {k: {} for k in (
            "youtube", "youtube_music", "apple_music", "spotify", "netflix")}

    def svc_calls(self):
        return [c.args for c in self.bc._streaming_auto_play.call_args_list]

    def assert_no_spotify_ever(self):
        for args in self.svc_calls():
            self.assertNotEqual(args[0], "spotify", args)

    # Shared by both modes.
    def test_spotify_action_is_honest(self):
        out = A._act_spotify("humble")
        self.assertTrue(out.startswith(TFP))
        self.assertIn("don't use Spotify", out)
        self.assertIn("humble", out)
        self.bc._streaming_auto_play.assert_not_called()

    def test_play_music_on_spotify_is_honest(self):
        out = _quiet(A._act_play_music, "humble on spotify")
        self.assertIn("don't use Spotify", out)
        self.assertIn("put humble on YouTube Music", out)
        self.said.return_value = "play humble on spotify"
        out = _quiet(A._act_play_music, "humble")
        self.assertIn("don't use Spotify", out)
        out = _quiet(A._act_play_mood, "chill")
        self.assertIn("don't use Spotify", out)
        out = _quiet(A._act_apple_music, "humble")
        self.assertIn("don't use Spotify", out)
        self.bc._streaming_auto_play.assert_not_called()

    def test_play_streaming_spotify_is_honest(self):
        out = _quiet(A._act_play_streaming, "spotify|Bohemian Rhapsody")
        self.assertTrue(out.startswith(TFP))
        self.assertIn("don't use Spotify", out)
        self.assertIn("Bohemian Rhapsody", out)
        self.bc._streaming_auto_play.assert_not_called()

    def test_chain_play_on_spotify_and_a_timer(self):
        timer = mock.Mock(return_value="timer set for 5 minutes")
        acts = {"play_streaming": A._act_play_streaming,
                "play_music": A._act_play_music,
                "apple_music": A._act_apple_music,
                "spotify": A._act_spotify,
                "set_timer": timer}
        out = _quiet(d.resolve_and_dispatch,
                     "play bohemian rhapsody on spotify and set a timer for "
                     "5 minutes", acts)
        self.assertIsNotNone(out)
        self.bc._streaming_auto_play.assert_not_called()
        timer.assert_called_once()
        self.assertIn("don't use Spotify", out)
        self.assertNotIn("failed (final)", out)
        self.assertNotIn("playback started", out)

    def test_youtube_music_action(self):
        out = _quiet(A._act_youtube_music, "Example Song")
        self.assertEqual(self.svc_calls(), [("youtube_music", "Example Song")])
        self.assertEqual(out, _PLAYING)

    def test_on_youtube_music_plays_there_without_the_apple_line(self):
        out = _quiet(A._act_play_music, "Example Song on YouTube Music")
        self.assertEqual(self.svc_calls()[0][0], "youtube_music")
        self.assertNotIn("on youtube", self.svc_calls()[0][1].lower())
        self.assertNotIn(_APPLE_LEAD, out)
        self.assertIn("YouTube Music", out)

    def test_his_words_on_youtube_play_there_without_the_apple_line(self):
        for said in ("play example song on youtube music",
                     "play example song on youtube"):
            with self.subTest(said=said):
                self.bc._streaming_auto_play.reset_mock()
                self.said.return_value = said
                out = _quiet(A._act_play_music, "example song")
                self.assertEqual(self.svc_calls()[0][0], "youtube_music")
                self.assertNotIn(_APPLE_LEAD, out)

    def test_play_streaming_youtube_music(self):
        _quiet(A._act_play_streaming, "youtube_music|Example Song")
        self.assertEqual(self.svc_calls(), [("youtube_music", "Example Song")])

    def test_empty_asks_open_nothing(self):
        for fn in (A._act_apple_music, A._act_youtube_music):
            with self.subTest(fn=fn.__name__):
                out = _quiet(fn, "")
                self.assertTrue(out.startswith(TFP))
                self.assertIn("Which song", out)
                out = _quiet(fn, "   ")
                self.assertIn("Which song", out)
        out = _quiet(A._act_play_streaming, "apple_music|")
        self.assertIn("Which song", out)
        self.bc._streaming_auto_play.assert_not_called()


class YouTubeMusicDefaultTests(_ModeBase):
    """MUSIC_DEFAULT_SERVICE 'youtube_music' (the quiet player)."""
    MODE = "youtube_music"

    def test_play_music_plain(self):
        out = _quiet(A._act_play_music, "Example Song")
        self.assertEqual(self.svc_calls()[0][0], "youtube_music")
        self.assertTrue(out.startswith(_APPLE_LEAD), out)

    def test_play_mood_is_a_mix(self):
        out = _quiet(A._act_play_mood, "lofi")
        self.assertEqual(self.svc_calls(), [("youtube_music", "lofi music mix")])
        self.assertTrue(out.startswith(_APPLE_LEAD))

    def test_apple_music_action_says_so(self):
        out = _quiet(A._act_apple_music, "Example Song")
        self.assertEqual(self.svc_calls()[0][0], "youtube_music")
        self.assertTrue(out.startswith(_APPLE_LEAD))
        self.bc._apple_music_play_playlist.assert_not_called()

    def test_on_apple_music_says_so(self):
        out = _quiet(A._act_play_music, "Example Song on Apple Music")
        self.assertEqual(self.svc_calls()[0][0], "youtube_music")
        self.assertNotIn("apple", self.svc_calls()[0][1].lower())
        self.assertTrue(out.startswith(_APPLE_LEAD))

    def test_play_streaming_apple_music_is_the_quiet_player(self):
        _quiet(A._act_play_streaming, "apple_music|Example Song")
        self.assertEqual(self.svc_calls()[0][0], "youtube_music")

    def test_playlist_and_library_are_honest_lines(self):
        self.said.return_value = "play my gym playlist"
        out = _quiet(A._act_play_music, "gym")
        self.assertTrue(out.startswith(TFP))
        self.assertIn("playlists aren't hooked up yet", out)
        self.said.return_value = "shuffle my library"
        out = _quiet(A._act_play_music, "library")
        self.assertIn("library isn't hooked up yet", out)
        self.said.return_value = ""
        out = _quiet(A._act_apple_music, "gym playlist")
        self.assertIn("playlists aren't hooked up yet", out)
        self.bc._streaming_auto_play.assert_not_called()
        self.bc._apple_music_play_playlist.assert_not_called()


class AppleMusicDefaultTests(_ModeBase):
    """MUSIC_DEFAULT_SERVICE 'apple_music' (the web player, his choice)."""
    MODE = "apple_music"

    def test_play_music_plain(self):
        out = _quiet(A._act_play_music, "Example Song")
        self.assertEqual(self.svc_calls(), [("apple_music", "Example Song")])
        self.assertEqual(out, _PLAYING)

    def test_play_mood_searches_a_mix_never_the_word(self):
        # LIVE 88: "play some lofi" played a song titled "Lofi".
        _quiet(A._act_play_mood, "lofi")
        self.assertEqual(self.svc_calls(), [("apple_music", "lofi music mix")])

    def test_play_music_some_lofi_searches_a_mix(self):
        # The chain resolver's "play some lofi and ..." -> play_music, lofi.
        _quiet(A._act_play_music, "lofi")
        self.assertEqual(self.svc_calls(), [("apple_music", "lofi music mix")])

    def test_apple_music_action_is_the_web_flow(self):
        _quiet(A._act_apple_music, "Example Song")
        self.assertEqual(self.svc_calls(), [("apple_music", "Example Song")])
        _quiet(A._act_play_streaming, "apple_music|Other Song")
        self.assertEqual(self.svc_calls()[1], ("apple_music", "Other Song"))

    def test_on_apple_music_tail_is_not_searched(self):
        _quiet(A._act_play_music, "Example Song on Apple Music")
        self.assertEqual(self.svc_calls(), [("apple_music", "Example Song")])

    def test_a_named_playlist_is_the_library_flow(self):
        self.bc._looks_like_playlist_request.return_value = (True, "gym")
        self.bc._apple_music_play_playlist.return_value = "playing playlist gym"
        out = _quiet(A._act_apple_music, "gym playlist")
        self.bc._apple_music_play_playlist.assert_called_once_with("gym")
        self.assertEqual(out, "playing playlist gym")
        self.bc._streaming_auto_play.assert_not_called()


class MusicPromptRowTests(unittest.TestCase):
    """The rows the brain reads never promise a player the code may not use
    (the default is a setting)."""

    def test_rows_are_service_neutral(self):
        import re
        from core import prompts as P
        text = P.PC_CONTROL_PROMPT
        for row_start in ("    play_playlist, <name>", "    shuffle_library",
                          "    apple_music, <query>", "    now_playing "):
            with self.subTest(row=row_start):
                i = text.index(row_start)
                m = re.compile(r"\n    \S").search(text, i + 1)
                row = text[i:m.start() if m else len(text)]
                self.assertNotIn("music.apple.com", row)
                self.assertNotIn("Streams", row)
                self.assertNotIn("via Apple Music", row)
                self.assertNotIn("Apple Music app", row)
        self.assertIn("the code picks the\n      player", text)


if __name__ == "__main__":
    unittest.main()
