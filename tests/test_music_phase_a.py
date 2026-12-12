"""Music Phase A + honest media transport + JARVIS's own tabs (v3.0.36).

Reproduces the 2026-12-11 live bugs (LIVE numbers in each test) and pins
the fixes:

  * transport verified after the call ("paused Chrome" while it played);
  * skip / previous on YouTube music JARVIS started, or when his words say
    song / track / music; a live stream has no next track;
  * the intent parser: a mood is a mix, "my X playlist" is never a song;
  * the hands-off fence;
  * play_music / play_mood / spotify / "like this song" / "something like
    this";
  * music_status and now_playing read the real session state;
  * web_search is a quiet lookup unless he asks to see it; every tab
    JARVIS opens is recorded, and a tab in his window is never closed with
    his keyboard.

Every boundary is faked (media sessions, windows, network, browser).
Synthetic titles only.

    python tools/run_tests.py tests.test_music_phase_a
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

from core import actions as A
from core import hands_off
from core import media_now_playing as mnp
from core import music_intent as mi
from core import opened_ledger
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests.test_actions_sec2 import _BaseActTest


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class _TmpDataDir(unittest.TestCase):
    def setUp(self):
        super().setUp()
        d = tempfile.mkdtemp(prefix="jarvis_music_a_")
        p = mock.patch.dict(os.environ, {"JARVIS_DATA_DIR": d})
        p.start()
        self.addCleanup(p.stop)


# ─── core.music_intent ──────────────────────────────────────────────────────
class MusicIntentTests(unittest.TestCase):
    def kind(self, text, **kw):
        it = mi.parse(text, **kw)
        return (it.kind, it.query) if it else None

    def test_a_mood_is_a_mix_never_a_song(self):
        # LIVE 88: "play some lofi music" played a track named "Lofi".
        self.assertEqual(self.kind("play some lofi music"),
                         ("mood", "lofi music mix"))
        self.assertEqual(self.kind("play some jazz"), ("mood", "jazz music mix"))
        self.assertEqual(self.kind("put on some lo-fi beats"),
                         ("mood", "lofi music mix"))
        self.assertEqual(self.kind("lofi", have_play_verb=False),
                         ("mood", "lofi music mix"))
        self.assertEqual(mi.play_query(mi.parse("play some christmas music")),
                         "christmas music mix")

    def test_my_playlist_is_never_a_song(self):
        # LIVE 117: "start up my gym playlist" played an unrelated single.
        self.assertEqual(self.kind("start up my gym playlist"),
                         ("my_playlist", "gym"))
        self.assertEqual(self.kind("play my 90s rock playlist"),
                         ("my_playlist", "90s rock"))
        self.assertEqual(self.kind("play playlist road trip"),
                         ("my_playlist", "road trip"))
        self.assertEqual(self.kind("shuffle my music"),
                         ("library_shuffle", ""))

    def test_songs_artists_and_others(self):
        it = mi.parse("play humble by kendrick lamar on spotify")
        self.assertEqual((it.kind, it.query, it.artist),
                         ("song", "humble", "kendrick lamar"))
        self.assertEqual(mi.service_named("play humble on spotify"), "spotify")
        it = mi.parse("play some skrillex on shuffle")
        self.assertEqual((it.kind, it.query, it.shuffle),
                         ("artist", "skrillex", True))
        self.assertEqual(mi.play_query(it), "skrillex mix")
        self.assertEqual(self.kind("play the album thriller"),
                         ("album", "thriller"))
        self.assertIsNone(mi.parse("play the new mrbeast video on youtube"))
        self.assertIsNone(mi.parse("watch the next episode"))
        self.assertIsNone(mi.parse(""))

    def test_shuffle_a_name_is_an_artist_mix(self):
        # LIVE 113: "shuffle skrillex" is the artist, never one song.
        it = mi.parse("shuffle skrillex")
        self.assertEqual((it.kind, it.query, it.shuffle),
                         ("artist", "skrillex", True))
        self.assertEqual(self.kind("shuffle my music"),
                         ("library_shuffle", ""))
        self.assertEqual(self.kind("shuffle my road trip playlist"),
                         ("my_playlist", "road trip"))
        self.assertTrue(mi.says_playlist("start up my gym playlist"))
        self.assertFalse(mi.says_playlist("play some skrillex on shuffle"))
        self.assertTrue(mi.same_name("Skrillex", "skrillex"))
        self.assertTrue(mi.same_name("The Weeknd", "weeknd"))
        self.assertFalse(mi.same_name("skrillex", "deadmau5"))
        self.assertFalse(mi.same_name("", ""))

    def test_like_and_similar(self):
        # LIVE 111 / 112.
        self.assertEqual(mi.parse("like this song").kind, "like")
        self.assertEqual(mi.parse("I love this track").kind, "like")
        self.assertEqual(mi.parse("play something like this").kind, "similar")
        self.assertEqual(mi.parse("more songs like this").kind, "similar")


# ─── core.hands_off ─────────────────────────────────────────────────────────
class HandsOffTests(unittest.TestCase):
    def tearDown(self):
        hands_off.reset()

    def test_no_fence_allows(self):
        self.assertFalse(hands_off.refused("ui_click"))

    def test_fence_refuses_and_raises_under_the_guard(self):
        with hands_off.fence("music:test"):
            self.assertEqual(hands_off.active(), "music:test")
            with mock.patch.object(hands_off, "_hermetic", return_value=False):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertTrue(hands_off.refused("ui_click"))
            self.assertIn("[hands-off] refused ui_click", out.getvalue())
            with self.assertRaises(hands_off.HandsOffRefused):
                _quiet(hands_off.refused, "ui_click")
        self.assertEqual(hands_off.active(), "")

    def test_another_thread_is_not_fenced(self):
        # Verifier 2026-12-11: a process-wide fence refused a UI action the
        # owner asked for on another thread while music started.
        import threading
        seen = {}

        def other():
            seen["active"] = hands_off.active()
            seen["refused"] = hands_off.refused("ui_click")
        with hands_off.fence("music:test"):
            t = threading.Thread(target=other)
            t.start()
            t.join(5)
            self.assertEqual(hands_off.active(), "music:test")
            self.assertEqual(hands_off.any_active(), "music:test")
        self.assertEqual(seen, {"active": "", "refused": False})
        self.assertEqual(hands_off.any_active(), "")

    def test_reentrant_and_deadline(self):
        with hands_off.fence("outer"):
            with hands_off.fence("inner"):
                self.assertEqual(hands_off.active(), "inner")
            self.assertEqual(hands_off.active(), "outer")
        f = hands_off.fence("short", max_s=0.1)
        f.__enter__()
        try:
            import time
            self.assertEqual(hands_off.active(now=time.monotonic() + 1.0), "")
        finally:
            f.__exit__(None, None, None)


# ─── core.media_now_playing: verify, choose, pick, persist ──────────────────
class TransportEffectTests(unittest.TestCase):
    def test_pause_still_playing_is_not_done(self):
        # LIVE 123: TryPause accepted, the track kept playing.
        b = {"status": "playing", "title": "Song"}
        self.assertEqual(mnp.transport_effect("pause", b, b), "pending")
        self.assertEqual(mnp.transport_effect(
            "pause", b, {"status": "paused", "title": "Song"}), "done")
        self.assertEqual(mnp.transport_effect(
            "play", {"status": "paused"}, {"status": "paused"}), "pending")
        self.assertEqual(mnp.transport_effect(
            "next", b, {"status": "playing", "title": "Other"}), "done")
        self.assertEqual(mnp.transport_effect("next", b, b), "pending")
        self.assertEqual(mnp.transport_effect("bogus", b, b), "stuck")

    def test_prev_with_the_same_title_is_never_done_on_faith(self):
        # Verifier 2026-12-11: a playing session whose title never changed
        # was read back as "went back to <same title>".
        b = {"status": "playing", "title": "Song", "position": 95.0}
        same = {"status": "playing", "title": "Song", "position": 96.5}
        self.assertEqual(mnp.settle_transport("prev", b, same, "pending"),
                         "stuck")
        # The timeline went back to the start: a verified restart.
        back = {"status": "playing", "title": "Song", "position": 0.8}
        self.assertEqual(mnp.settle_transport("prev", b, back, "pending"),
                         "restarted")
        # Position unknown: no proof, so stuck.
        nopos = {"status": "playing", "title": "Song"}
        self.assertEqual(mnp.settle_transport(
            "prev", {"status": "playing", "title": "Song"}, nopos, "pending"),
            "stuck")
        self.assertEqual(mnp.settle_transport(
            "prev", b, {"status": "playing", "title": "Other"}, "done"), "done")
        self.assertEqual(mnp.settle_transport("pause", b, same, "pending"),
                         "stuck")
        self.assertEqual(mnp.settle_transport("prev", None, None, "x"), "stuck")

    def test_transport_passes_a_restart_with_its_title(self):
        res = mnp.transport(
            "prev", runner=lambda op, t: ("restarted", "Chrome", "Song", "Band"))
        self.assertEqual(res, ("restarted", "Chrome"))
        self.assertEqual(mnp.last_transport_title(), "Song")

    def test_transport_passes_new_outcomes_and_title(self):
        def runner(op, titles, assume_music=False):
            return ("done", "Chrome", "Next Song", "Band")
        self.assertEqual(mnp.transport("next", runner=runner), ("done", "Chrome"))
        self.assertEqual(mnp.last_transport_title(), "Next Song")
        self.assertEqual(mnp.transport("pause", runner=lambda o, t: ("stuck", "Chrome")),
                         ("stuck", "Chrome"))
        self.assertEqual(mnp.transport("next", runner=lambda o, t: ("no_next", "Chrome")),
                         ("no_next", "Chrome"))

    def test_assume_music_reaches_the_runner(self):
        seen = {}

        def runner(op, titles, assume_music=False):
            seen["a"] = assume_music
            return ("done", "Chrome")
        mnp.transport("next", runner=runner, assume_music=True)
        self.assertTrue(seen["a"])


class ChooseTargetTests(unittest.TestCase):
    VIDEO = {"app": "Chrome", "status": "playing", "current": True, "music": None}

    def test_his_words_name_the_music(self):
        # LIVE 93/109/136: "skip this song" refused the YouTube music.
        self.assertEqual(mnp.choose_transport_target([self.VIDEO], "next"),
                         ("not_music", 0))
        self.assertEqual(mnp.choose_transport_target([self.VIDEO], "next",
                                                     assume_music=True),
                         ("go", 0))


class PickNowPlayingTests(_TmpDataDir):
    def test_a_playing_music_session_beats_a_paused_current_one(self):
        # LIVE 104: with everything paused he heard a page title "playing".
        rows = [{"app": "Chrome", "title": "Some Page", "status": "paused",
                 "current": True},
                {"app": "Apple Music", "title": "Tune", "artist": "Band",
                 "status": "playing", "current": False}]
        got = mnp.pick_now_playing(rows)
        self.assertEqual(got["title"], "Tune")
        self.assertTrue(got["playing"])
        self.assertNotIn("current", got)

    def test_all_paused_reads_paused(self):
        rows = [{"app": "Chrome", "title": "Track", "status": "paused",
                 "current": True}]
        self.assertFalse(mnp.pick_now_playing(rows)["playing"])
        self.assertIsNone(mnp.pick_now_playing([]))


class LastPlayerTests(_TmpDataDir):
    def test_round_trip_and_age(self):
        mnp.note_last_player("Lofi Mix", app="Chrome", service="youtube_music",
                             now=1000.0)
        self.assertEqual(mnp.last_player(now=1010.0)["title"], "Lofi Mix")
        self.assertEqual(mnp.last_player(now=1000.0 + 7 * 3600), {})

    def test_titles_match(self):
        self.assertTrue(mnp.titles_match("Band - Song (Official Video)", "Song"))
        self.assertTrue(mnp.titles_match("lofi hip hop radio beats to relax",
                                         "lofi hip hop radio"))
        self.assertFalse(mnp.titles_match("Song", "Other Thing"))
        self.assertFalse(mnp.titles_match("", "x"))


class SessionHelperTests(_TmpDataDir):
    def test_confirm_playing_nudges_a_paused_match_once(self):
        calls = []
        state = {"status": "paused"}

        def runner(kind, arg=None):
            calls.append(kind)
            if kind == "play_title":
                state["status"] = "playing"
                return True
            return [{"app": "Chrome", "title": "Band - Song",
                     "status": state["status"]}]
        got = mnp.confirm_playing("Song", runner=runner, wait_s=2,
                                  poll_s=0.5, sleep=lambda s: None)
        self.assertEqual(got["status"], "playing")
        self.assertEqual(calls.count("play_title"), 1)

    def test_confirm_playing_nudges_again_while_still_paused(self):
        # 2026-12-12 LIVE music test: one TryPlay can land before the player
        # is ready - a match still paused is nudged every _NUDGE_EVERY_S.
        calls = []

        def runner(kind, arg=None):
            calls.append(kind)
            if kind == "play_title":
                return True
            return [{"app": "Chrome", "title": "Band - Song",
                     "status": "playing" if calls.count("play_title") >= 3
                     else "paused"}]
        got = mnp.confirm_playing("Song", runner=runner, wait_s=10,
                                  poll_s=0.5, sleep=lambda s: None)
        self.assertEqual(got["status"], "playing")
        self.assertEqual(calls.count("play_title"), 3)

    def test_confirm_playing_never_nudges_a_playing_session(self):
        calls = []

        def runner(kind, arg=None):
            calls.append(kind)
            return [{"app": "Chrome", "title": "Band - Song",
                     "status": "playing"}]
        mnp.confirm_playing("Song", runner=runner, wait_s=2, poll_s=0.5,
                            sleep=lambda s: None)
        self.assertNotIn("play_title", calls)

    def test_confirm_playing_gives_up(self):
        got = mnp.confirm_playing("Song", runner=lambda k, a=None: [],
                                  wait_s=1, poll_s=0.5, sleep=lambda s: None)
        self.assertIsNone(got)

    def test_pause_jarvis_media_only_his_titles(self):
        # LIVE 119: JARVIS's old YouTube player kept playing.
        mnp.note_last_player("Old Video", now=None)
        seen = {}

        def runner(kind, arg=None):
            seen[kind] = arg
            return 1
        with mock.patch.object(mnp, "recent_started_titles", return_value=()):
            n = _quiet(mnp.pause_jarvis_media, runner=runner)
        self.assertEqual(n, 1)
        self.assertEqual(seen["pause_titles"], ("Old Video",))


# ─── actions: transport replies ─────────────────────────────────────────────
class TransportReplyTests(_BaseActTest):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(A, "_turn_said", return_value="")
        self.said = p.start()
        self.addCleanup(p.stop)

    def test_pause_that_did_not_take_is_terminal_and_honest(self):
        # LIVE 123: "paused Chrome, sir" while it kept playing.
        self.pin_smtc_transport(("stuck", "Chrome"))
        out = A._act_pause_music("")
        self.assertTrue(out.startswith(TFP))
        self.assertIn("still playing", out)
        self.assertNotIn("paused Chrome", out)

    def test_live_stream_has_no_next(self):
        self.pin_smtc_transport(("no_next", "Chrome"))
        out = A._act_next_song("")
        self.assertIn("live stream", out)
        self.assertTrue(out.startswith(TFP))

    def test_a_verified_restart_says_started_over_not_went_back(self):
        def fake(op, *a, **k):
            mnp._last_transport.update(title="Back In Black (Official Video)",
                                       artist="acdcVEVO")
            return ("restarted", "Chrome")
        self.pin_smtc_transport(fake)
        out = A._act_previous_song("")
        self.assertEqual(out,
                         "started Back In Black by acdc over in Chrome, sir")
        self.assertNotIn("went back", out)

    def test_next_reads_back_the_new_title(self):
        def fake(op, *a, **k):
            mnp._last_transport.update(title="Back In Black (Official Video)",
                                       artist="acdcVEVO")
            return ("done", "Chrome")
        mk = self.pin_smtc_transport(fake)
        out = A._act_next_song("")
        self.assertEqual(out, "skipped to Back In Black by acdc in Chrome, sir")
        self.assertNotIn("assume_music", mk.call_args.kwargs)

    def test_skip_this_song_counts_his_words(self):
        self.said.return_value = "skip this song"
        mk = self.pin_smtc_transport(("done", "Chrome"))
        mnp._last_transport.update(title="", artist="")
        _quiet(A._act_next_song, "")
        self.assertTrue(mk.call_args.kwargs.get("assume_music"))

    def test_like_this_song_is_never_transport(self):
        # LIVE 111: "like this song" fired previous_song.
        self.said.return_value = "like this song"
        mk = self.pin_smtc_transport(("done", "Chrome"))
        out = _quiet(A._act_previous_song, "")
        mk.assert_not_called()
        self.assertIn("can't favourite songs", out)


# ─── actions: the music requests ────────────────────────────────────────────
class MusicRequestTests(_BaseActTest):
    """MUSIC_DEFAULT_SERVICE 'youtube_music' (pinned: the 'apple_music'
    side is tests/test_music_default_service.py)."""

    def setUp(self):
        super().setUp()
        p = mock.patch.object(A, "_turn_said", return_value="")
        self.said = p.start()
        self.addCleanup(p.stop)
        p = mock.patch("core.config.MUSIC_DEFAULT_SERVICE", "youtube_music")
        p.start()
        self.addCleanup(p.stop)
        self.bc._streaming_auto_play.return_value = (
            "playing Lofi Girl Mix on YouTube Music, sir")

    def test_play_some_lofi_is_a_mix_on_the_quiet_player(self):
        self.said.return_value = "play some lofi music"
        out = _quiet(A._act_play_music, "lofi")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "lofi music mix")
        self.assertEqual(out, "Apple Music isn't hooked up yet, sir, so it's "
                              "on YouTube Music: Lofi Girl Mix.")

    def test_play_mood_action(self):
        _quiet(A._act_play_mood, "jazz")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "jazz music mix")
        self.assertEqual(A._act_play_mood(""), "format: play_mood, <mood or genre>")

    def test_my_playlist_gets_an_honest_line_never_a_song(self):
        # LIVE 117.
        self.said.return_value = "start up my gym playlist"
        out = _quiet(A._act_play_music, "gym")
        self.bc._streaming_auto_play.assert_not_called()
        self.assertTrue(out.startswith(TFP))
        self.assertIn("playlists aren't hooked up yet", out)
        out = _quiet(A._act_play_music, "workout playlist")
        self.bc._streaming_auto_play.assert_not_called()

    def test_spotify_is_honest_and_never_plays_elsewhere(self):
        # LIVE 120.
        out = A._act_spotify("humble")
        self.assertTrue(out.startswith(TFP))
        self.assertIn("don't use Spotify", out)
        self.said.return_value = "play humble by kendrick lamar on spotify"
        out = _quiet(A._act_play_music, "humble by kendrick lamar")
        self.bc._streaming_auto_play.assert_not_called()
        self.assertIn("don't use Spotify", out)

    def test_apple_music_goes_to_the_quiet_player(self):
        _quiet(A._act_apple_music, "Back In Black by AC/DC")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "Back In Black AC/DC")
        self.bc._apple_music_play_playlist.assert_not_called()

    def test_something_like_this_plays_a_mix_never_a_search(self):
        # LIVE 112.
        self.said.return_value = "play something like this"
        self.pin_smtc_snapshot({"app": "Chrome", "title": "Song",
                                "artist": "BandVEVO", "status": "playing",
                                "playing": True})
        with mock.patch.object(A, "_webbrowser_open") as wb:
            _quiet(A._act_web_search, "songs similar to current music")
        wb.assert_not_called()
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "Band radio mix")

    def test_skrillex_on_shuffle_is_an_artist_mix_on_every_route(self):
        # LIVE 113, the ACTION path (not just the parser): his words parse
        # as an artist, so the brain's "skrillex" (play_music) and
        # play_playlist's "skrillex playlist" (apple_music) both play the
        # artist mix - never a song search, never "can't start your
        # skrillex playlist".
        self.said.return_value = "play some skrillex on shuffle"
        out = _quiet(A._act_play_music, "skrillex")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "skrillex mix")
        self.assertFalse(out.startswith(TFP))
        self.bc._streaming_auto_play.reset_mock()
        out = _quiet(A._act_apple_music, "skrillex playlist")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "skrillex mix")
        self.assertNotIn("playlist", out)

    def test_play_playlist_shuffle_skrillex_end_to_end(self):
        # The prompt teaches play_playlist, shuffle skrillex: the skill
        # hands "skrillex playlist" to apple_music, which plays the mix.
        import sys
        import types
        from skills import itunes_library
        self.said.return_value = "play some skrillex on shuffle"
        fake_main = types.SimpleNamespace(
            ACTIONS={"apple_music": A._act_apple_music,
                     "play_music": A._act_play_music})
        with mock.patch.dict(sys.modules, {"__main__": fake_main}), \
                mock.patch.object(itunes_library.itunes_bridge, "get_client",
                                  return_value=(None, "no iTunes")):
            out = _quiet(itunes_library.play_playlist, "shuffle skrillex")
        self.bc._streaming_auto_play.assert_called_once_with(
            "youtube_music", "skrillex mix")
        self.assertIn("YouTube Music", out)
        self.assertNotIn("can't start", out)

    def test_a_playlist_he_named_stays_a_playlist(self):
        # The turn says "playlist": honest line, never a mix or a song.
        self.said.return_value = "put on the gym playlist"
        out = _quiet(A._act_apple_music, "gym playlist")
        self.bc._streaming_auto_play.assert_not_called()
        self.assertIn("playlists aren't hooked up yet", out)
        # No turn words at all (a tray / scheduled call): still a playlist.
        self.said.return_value = ""
        out = _quiet(A._act_apple_music, "skrillex playlist")
        self.bc._streaming_auto_play.assert_not_called()
        self.assertIn("playlists aren't hooked up yet", out)

    def test_failure_line_passes_through(self):
        self.bc._streaming_auto_play.return_value = TFP + "nope"
        self.assertEqual(_quiet(A._act_play_music, "Some Song"), TFP + "nope")


class MusicStatusPhaseATests(_BaseActTest):
    def test_a_tab_title_is_never_now_playing(self):
        # LIVE 100/105: a signed-out page's title was read as playing.
        self.patch_apple_music_app(running=False)
        self.bc._apple_music_web_player_titles.return_value = ["Lofi - Apple Music"]
        self.bc._apple_music_chrome_active.return_value = True
        self.bc._apple_music_title_now_playing.return_value = "Lofi — Someone"
        self.pin_smtc_snapshot({"app": "Chrome", "title":
                                "Back In Black (Official 4K Video)",
                                "artist": "acdcVEVO", "status": "paused",
                                "playing": False})
        out = A._act_music_status("")
        self.assertNotIn("Lofi", out)
        self.assertIn("nothing is playing in it", out)
        self.assertIn("Back In Black by acdc is paused", out)


# ─── web_search quiet; JARVIS's own tabs ────────────────────────────────────
class QuietSearchTests(_BaseActTest):
    PAGE = ('<a class="result__a" href="x">Super Bowl LX</a>'
            '<a class="result__snippet" href="x">The <b>team</b> won.</a>')

    def setUp(self):
        super().setUp()
        self.bc._VIDEO_QUERY_HINTS = ("youtube", "video")
        p = mock.patch.object(A, "_turn_said")
        self.said = p.start()
        self.addCleanup(p.stop)

    def test_a_question_opens_no_tab(self):
        # LIVE 43: a Google tab opened on its own, nothing read back.
        self.said.return_value = "who won the super bowl this year"
        with mock.patch.object(A, "_quiet_search_fetch", return_value=self.PAGE), \
             mock.patch.object(A, "_webbrowser_open") as wb:
            out = A._act_web_search("super bowl winner")
        wb.assert_not_called()
        self.assertIn("no tab opened", out)
        self.assertIn("Super Bowl LX: The team won.", out)
        self.assertIn("Super Bowl LX", A._act_read_search_results(""))

    def test_nothing_fetched_still_opens_no_tab(self):
        self.said.return_value = "google how many ounces in a cup"
        with mock.patch.object(A, "_quiet_search_fetch", return_value=""), \
             mock.patch.object(A, "_webbrowser_open") as wb:
            out = A._act_web_search("ounces in a cup")
        wb.assert_not_called()
        self.assertIn("no tab opened", out)

    def test_asking_to_see_it_opens_the_page(self):
        self.said.return_value = "open a google search for cats"
        with mock.patch.object(A, "_quiet_search_fetch") as fetch, \
             mock.patch.object(A, "_webbrowser_open") as wb, \
             mock.patch.object(A, "_await_opened_page", return_value=None), \
             mock.patch.object(A, "_foreground_snapshot",
                               return_value=(None, "", None)):
            _quiet(A._act_web_search, "cats")
        fetch.assert_not_called()
        wb.assert_called_once()


class TabLedgerTests(_BaseActTest):
    def setUp(self):
        super().setUp()
        opened_ledger.reset()
        self.addCleanup(opened_ledger.reset)

    def test_a_tab_in_his_window_is_recorded(self):
        # LIVE 131/132: "no record of opening a window or tab".
        with mock.patch.object(A, "_loaded_bc", return_value=self.bc), \
             mock.patch.object(A, "_foreground_snapshot",
                               return_value=(11, "Inbox - Chrome", None)):
            A._note_browser_tab_open("web_search", "https://www.google.com/"
                                     "search?q=x", (11, "Inbox - Chrome"))
        e = opened_ledger.last_opened()
        self.assertIsNotNone(e)
        self.assertEqual((e.kind, e.hwnd), ("tab", None))

    def test_closing_a_tab_in_his_window_is_an_honest_no(self):
        opened_ledger.note_opened("web_search",
                                  "https://www.google.com/search?q=x",
                                  hwnd=None, kind="tab")
        with mock.patch.object(A, "_close_browser_tab") as ct:
            out = A._act_close_last_opened("")
        ct.assert_not_called()
        self.assertTrue(out.startswith(TFP))
        self.assertIn("without taking your keyboard", out)


if __name__ == "__main__":
    unittest.main()
