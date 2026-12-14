"""v3.0.38 (2026-12-13): music and video by NAME through UI Automation -
the monolith flows end to end against fake UIA pages
(tests/_media_uia_fakes.py) and a fake Windows media session:

  * Apple Music: the resolved song's own "Play <title> by <artist>", a mood
    via the search page's best result, one of his playlists via the sidebar
    (matched, cached in data/apple_playlists.json, "Play" / "Shuffle"),
    honest lines for a near-tie / a weak match / an unreadable library;
  * YouTube Music: the search page's "Play <title> - <artist>" (the autoplay
    fix), the watch page only as the fallback;
  * YouTube video: "Play (k)" by name, a results page picked by name;
  * nothing but the media session confirms; a failure is minimized and
    handed back like a success; vision / clicks / keys never run when UIA
    could press; the kill switch sends everything back to the older path;
  * the main loop's heartbeat ticks through the waits; /api/status's
    now_playing; the honest pause with JARVIS's player still open.

Every playlist, song and artist name here is invented."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import types
from unittest import mock

from core import media_now_playing as mnp
from core import media_uia
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests._media_uia_fakes import (
    FakePage, apple_page, buttons, fake_uia, links)
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith

LIBRARY = ["Indie Evenings", "Back Porch", "Heavy Metal Cardio", "Road Trip 2024"]
HW = 4242
HIS = (999, "His Editor")
SONG = {"name": "Glass Harbor", "artist": "The Example Tides",
        "url": "https://music.apple.com/us/album/glass-harbor/1?i=2",
        "track_id": 2}


def _playing(title, artist="The Example Tides", app="Chrome"):
    return {"app": app, "title": title, "artist": artist, "status": "playing"}


class _MusicUiaBase(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.tmp = tempfile.mkdtemp(prefix="jarvis_music_uia_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cache = os.path.join(self.tmp, "apple_playlists.json")
        self.p(media_uia, "playlist_cache_path", return_value=self.cache)
        self.pages = {}
        self.opened = []
        self.wins = []                    # the windows the opens produce

        def _open(url, *a, **k):
            self.opened.append((url, k))
            return "chrome"
        self.open = self.p(bc, "_open_url_in_browser", side_effect=_open)

        def _find(terms, exclude=None):
            if not self.wins:
                return None
            w = self.wins[0] if len(self.wins) == 1 else self.wins.pop(0)
            return w
        self.p(bc, "_find_browser_window_matching", side_effect=_find)
        self.p(bc, "_window_handles_snapshot", return_value=set())
        self.p(bc, "_window_title_for_hwnd", side_effect=lambda h: (
            self.pages[h].title if h in self.pages else ""))
        self.p(bc, "_opened_ledger", mock.Mock())
        self.stop = self.p(bc, "_stop_jarvis_music_players", return_value=0)
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {})
        self.p(bc, "_MUSIC_STUCK_PLAYERS", {})
        self.fg = [HIS]
        self.p(bc, "_foreground_now", side_effect=lambda: (
            self.fg.pop(0) if len(self.fg) > 1 else self.fg[0]))
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)
        # The window table (read-only): no fake handle is a real window.
        self.facts = self.p(bc, "_music_window_facts", return_value={})
        self.restore = self.p(bc, "_restore_foreground", return_value=True)
        self.p(bc, "_cursor_keep_begin")
        self.p(bc, "_cursor_keep_end")
        self.p(bc, "_turn_user_text", return_value="")
        self.beat = self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        # Never on the UIA path: vision, clicks, keys, activation.
        self.never = {n: self.p(bc, n) for n in (
            "ui_click", "ui_double_click", "ui_press", "find_click_target",
            "take_screenshot", "_streaming_find_text_and_activate",
            "_adopt_media_window", "_focus_window_hwnd",
            "_ensure_window_visible_maximized")}
        # The media session.
        self.rows = []
        self.ops = []

        def _op(kind, arg=None, runner=None):
            self.ops.append((kind, arg))
            return [dict(r) for r in self.rows] if kind == "list" else 1
        self.p(mnp, "session_op", side_effect=_op)
        self.started = self.p(mnp, "note_started_media")
        self.noted = self.p(mnp, "note_last_player")

    def page(self, hw, items, title=""):
        pg = FakePage(items, title=title)
        self.pages[hw] = pg
        self.wins.append(types.SimpleNamespace(_hWnd=hw, title=title))
        return pg

    def plays(self, pg, name, row):
        pg.on_invoke[name] = lambda _p: self.rows.append(row)

    def assert_hands_off(self):
        for n, m in self.never.items():
            with self.subTest(never=n):
                m.assert_not_called()


@requires_monolith
class AppleSongTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.resolve = self.p(self.bc, "_apple_music_resolve_track",
                              return_value=dict(SONG))

    def song_page(self):
        pg = self.page(HW, apple_page(
            LIBRARY, *buttons("Play", "Shuffle",
                              "Play Glass Harbor (Live) by The Example Tides",
                              "Play Glass Harbor by The Example Tides",
                              "Play Another Album")),
            title="Glass Harbor - Song by The Example Tides - Apple Music")
        return pg

    def test_the_song_row_is_pressed_by_name_and_the_session_confirms(self):
        pg = self.song_page()
        self.plays(pg, "Play Glass Harbor by The Example Tides",
                   _playing("Glass Harbor"))
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertEqual(
            out, "playing Glass Harbor by The Example Tides on Apple Music, sir")
        self.assertEqual(pg.invoked, ["Play Glass Harbor by The Example Tides"])
        self.assertEqual(self.opened[0][0], SONG["url"])
        self.assertTrue(self.opened[0][1].get("media"))
        self.noted.assert_called_with("Glass Harbor", app="Chrome",
                                      service="apple_music")
        # Put away, never activated: his window was never taken.
        self.minimize.assert_called_once_with(HW)
        self.restore.assert_not_called()
        self.assertEqual(self.bc._JARVIS_MEDIA_WINDOW_HWND["apple_music"], HW)
        self.assert_hands_off()
        # The sidebar's playlists were kept on the way.
        with open(self.cache, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["names"], LIBRARY)
        self.assertTrue(self.beat.called)

    def test_no_song_row_presses_the_main_play(self):
        pg = self.page(HW, apple_page(LIBRARY, *buttons("Play", "Shuffle")),
                       title="Glass Harbor - Apple Music")
        self.plays(pg, "Play", _playing("Glass Harbor"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual(pg.invoked, ["Play"])

    def test_pressed_but_silent_is_honest_closed_and_never_pressed_twice(self):
        # Round 2: the unconfirmed press may be queued in the page - the
        # window is paused and closed, never left minimized to start later.
        pg = self.song_page()                  # the press starts nothing
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("hasn't started playing", out)
        self.assertTrue(out.endswith(
            "I closed that window so it can't start on its own later."), out)
        self.assertEqual(pg.invoked, ["Play Glass Harbor by The Example Tides"])
        self.stop.assert_called_with(keys=["apple_music"])
        self.minimize.assert_not_called()
        self.assertNotIn("apple_music", self.bc._JARVIS_MEDIA_WINDOW_HWND)
        self.noted.assert_not_called()
        self.assert_hands_off()

    def test_another_tab_playing_is_not_this_song(self):
        pg = self.song_page()
        self.plays(pg, "Play Glass Harbor by The Example Tides",
                   _playing("Some Podcast Episode", artist=""))
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertTrue(out.startswith(TFP), out)

    def test_a_mood_plays_the_search_pages_best_playlist(self):
        self.resolve.return_value = None
        pg = self.page(HW, apple_page(
            LIBRARY, *buttons("Play Lofi - Single", "Play Lofi Late Night",
                              "Play Next"),
            *links("Lofi Late Night · Playlist · Example Curator")),
            title="Search - Apple Music")
        def started(p):
            self.rows.append(_playing("Rainy Window", artist="Example Beats"))
            p.title = "Rainy Window — Example Beats - Google Chrome"
        pg.on_invoke["Play Lofi Late Night"] = started
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "lofi music mix")
        self.assertEqual(
            out, "playing Rainy Window by Example Beats on Apple Music, sir")
        self.assertEqual(pg.invoked, ["Play Lofi Late Night"])
        self.assertIn("search", self.opened[0][0])

    def test_a_search_press_never_claims_his_own_new_tab(self):
        # Review S1: with no known song title, a NEW session of HIS (another
        # Chrome tab moving to its next track) is not this play, and a paused
        # one is never nudged.
        self.resolve.return_value = None
        pg = self.page(HW, apple_page(
            LIBRARY, *buttons("Play Lofi Late Night")),
            title="Search - Apple Music")
        pg.on_invoke["Play Lofi Late Night"] = lambda p: self.rows.extend([
            _playing("His Podcast Episode", artist=""),
            dict(_playing("His Paused Video", artist=""), status="paused")])
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "lofi music mix")
        self.assertTrue(out.startswith(TFP), out)
        self.assertNotIn("play_title", [k for k, _ in self.ops])
        self.noted.assert_not_called()

    def test_the_main_play_fallback_confirms_any_track_of_the_album(self):
        # Review M5: no row matched, so the page's main "Play" starts the
        # album from track 1 - that is a success, said with its real title.
        pg = self.page(HW, apple_page(LIBRARY, *buttons(
            "Play", "Shuffle", "Play Opening Track by The Example Tides",
            "Play Second Track by The Example Tides")),
            title="Glass Harbor - Apple Music")
        self.plays(pg, "Play", _playing("Opening Track"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertEqual(
            out, "playing Opening Track by The Example Tides on Apple Music, "
                 "sir")
        self.assertEqual(pg.invoked, ["Play"])

    def test_nothing_to_press_goes_back_to_the_older_steps(self):
        self.page(HW, buttons("Sign In", "Back"), title="Apple Music")
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._apple_music_uia_play(
                dict(self.bc._STREAMING_SERVICES["apple_music"]),
                "glass harbor", dict(SONG))
        self.assertIsNone(out)
        self.assertEqual(self.pages[HW].invoked, [])
        self.assert_hands_off()

    def test_a_window_never_found_hands_over_to_the_older_steps(self):
        # Review M7: nothing was pressed, so the older open-and-adopt runs -
        # never a terminal "couldn't find its window".
        cfg = dict(self.bc._STREAMING_SERVICES["apple_music"])
        with fake_uia(self.pages):
            self.assertIsNone(self.bc._apple_music_uia_play(
                cfg, "glass harbor", dict(SONG)))
            self.assertIsNone(self.bc._apple_music_uia_playlist(
                cfg, "back porch"))
        self.assert_hands_off()

    def test_a_window_found_late_is_still_used(self):
        pg = self.song_page()
        self.plays(pg, "Play Glass Harbor by The Example Tides",
                   _playing("Glass Harbor"))
        calls = []
        win = self.wins[0]

        def _late(terms, exclude=None):
            calls.append(1)
            return win if len(calls) > 8 else None   # after the 8 polls
        self.bc._find_browser_window_matching.side_effect = _late
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("apple_music", "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual(len(self.opened), 1)

    def test_the_older_steps_never_run_when_uia_pressed_nothing(self):
        # Round 2 live retest: the older keyboard / vision steps moved his
        # mouse. With UI Automation up they are never reached from music.
        bc = self.bc
        uia = self.p(bc, "_apple_music_uia_play", return_value=None)
        self.p(bc, "_music_uia_ready", return_value=True)
        out = bc._streaming_auto_play_steps("apple_music", "glass harbor")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("without taking your mouse or keyboard", out)
        uia.assert_called_once()
        self.open.assert_not_called()           # no older path's own open
        self.assert_hands_off()

    def test_the_kill_switch_skips_uia(self):
        # Round 2 review (2026-12-14): and never the old keyboard / vision
        # steps either (they double-click by coordinates) - nothing is
        # opened, an honest line is said.
        from core import config
        uia = self.p(self.bc, "_apple_music_uia_play")
        with fake_uia(self.pages), \
                mock.patch.object(config, "MUSIC_UIA_ENABLED", False):
            self.assertFalse(self.bc._music_uia_ready())
            out = self.bc._streaming_auto_play_steps("apple_music", "x")
        uia.assert_not_called()
        self.open.assert_not_called()
        self.assertIn("won't take your mouse or keyboard", out)


@requires_monolith
class ApplePlaylistTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.p(self.bc, "_apple_music_playlist_link", return_value=None)

    def library(self, names=LIBRARY):
        pg = self.page(HW, apple_page(names), title="Apple Music")
        return pg

    def navigates(self, pg, name, names=LIBRARY):
        def go(p):
            p.title = f"{name} - Apple Music - Google Chrome"
            p.items = apple_page(names, *buttons(
                "Play", "Shuffle", "Play First Song by Example Band"))
        pg.on_invoke[name] = go
        # "Play" starts a track the page lists; "Shuffle" one it may not
        # list (a long playlist) - the player's tab then shows the track.
        self.plays(pg, "Play", _playing("First Song", artist="Example Band"))

        def shuffled(p):
            self.rows.append(_playing("Random Song", artist="Example Band"))
            p.title = "Random Song — Example Band - Google Chrome"
        pg.on_invoke["Shuffle"] = shuffled

    def test_a_playlist_is_matched_opened_and_played(self):
        pg = self.library()
        self.navigates(pg, "Heavy Metal Cardio")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("heavy metal")
        self.assertEqual(
            out, "playing your Heavy Metal Cardio playlist on Apple Music, sir")
        self.assertEqual(pg.invoked, ["Heavy Metal Cardio", "Play"])
        self.assertEqual(self.opened[0][0],
                         "https://music.apple.com/library/all-playlists/")
        self.minimize.assert_called_once_with(HW)
        self.assert_hands_off()
        # His library is logged (his 2026-12-13 ask), refreshed every read.
        self.assertEqual(media_uia.load_playlist_cache(path=self.cache),
                         LIBRARY)

    def test_shuffle_when_he_said_shuffle(self):
        self.p(self.bc, "_turn_user_text",
               return_value="shuffle my back porch playlist")
        pg = self.library()
        self.navigates(pg, "Back Porch")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertEqual(
            out, "playing your Back Porch playlist on shuffle on Apple Music, "
                 "sir")
        self.assertEqual(pg.invoked, ["Back Porch", "Shuffle"])

    def test_a_synonym_finds_the_one_workout_playlist(self):
        pg = self.library()
        self.navigates(pg, "Heavy Metal Cardio")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("gym")
        self.assertIn("Heavy Metal Cardio", out)

    def test_a_near_tie_asks_and_presses_nothing(self):
        names = ["Workout Mix", "Sunday Lifts", "Back Porch"]
        pg = self.library(names)
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("gym")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("'Workout Mix'", out)
        self.assertIn("'Sunday Lifts'", out)
        self.assertNotRegex(out, r"couldn.t find a playlist")
        self.assertEqual(pg.invoked, [])

    def test_a_weak_match_names_the_closest_and_never_guesses(self):
        pg = self.library(["Rock Classics", "Back Porch"])
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("rock climbing")
        self.assertIn("I don't see a playlist called 'rock climbing'", out)
        self.assertIn("'Rock Classics'", out)
        # Not the "couldn't find a playlist" line: that one makes the
        # playlist skill run a second, music play of the name.
        self.assertNotRegex(out, r"couldn.t find a playlist")
        self.assertEqual(pg.invoked, [])

    def test_a_name_like_a_playlist_he_never_called_one_plays_as_music(self):
        # Review M3: "shuffle <artist>" reached the playlist flow through the
        # playlist skill; a weak / near-tie match must keep the "couldn't
        # find a playlist" line so the skill plays the name as music.
        from skills import itunes_library as IL
        for said, spoken, names in (
                ("shuffle rock climbing", "rock climbing",
                 ["Rock Classics", "Back Porch"]),
                ("shuffle gym", "gym",
                 ["Workout Mix", "Sunday Lifts", "Back Porch"])):
            with self.subTest(said=said):
                self.p(self.bc, "_turn_user_text", return_value=said)
                pg = self.library(names)
                with fake_uia(self.pages):
                    out = self.bc._apple_music_play_playlist(spoken)
                self.assertRegex(out, r"couldn.t find a playlist")
                self.assertEqual(pg.invoked, [])
                with mock.patch.object(IL, "_play_as_music_request",
                                       return_value="playing it") as music:
                    alt = IL._not_a_playlist_then_music(spoken, spoken, out)
                music.assert_called_once_with(spoken)
                self.assertIn("played it as music instead", alt)
                self.pages.clear()
                self.wins.clear()

    def test_his_own_new_tab_is_not_the_playlist(self):
        # Review S1: "Play" pressed, the playlist stays silent, while his own
        # Chrome tab moves on to a new track - never claimed as JARVIS's.
        pg = self.library()
        self.navigates(pg, "Back Porch")
        pg.on_invoke["Play"] = lambda p: self.rows.extend([
            _playing("His Next Track", artist="His Band"),
            dict(_playing("His Paused Clip", artist=""), status="paused")])
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("hasn't started playing", out)
        self.noted.assert_not_called()
        self.assertNotIn("play_title", [k for k, _ in self.ops])

    def test_no_match_at_all_is_said(self):
        pg = self.library()
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("polka")
        self.assertIn("couldn't find a playlist named 'polka'", out)
        self.assertEqual(pg.invoked, [])

    def test_a_library_that_cannot_be_read_is_said(self):
        self.page(HW, buttons("Sign In", "Try It Free"), title="Apple Music")
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._apple_music_play_playlist("indie evenings")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("couldn't read your playlists", out)
        self.assertNotRegex(out, r"couldn.t find a playlist")
        self.assertEqual(self.pages[HW].invoked, [])

    def test_a_page_that_never_shows_goes_back_to_the_older_steps(self):
        pg = self.page(HW, [], title="Apple Music")
        pg.doc = False
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._apple_music_uia_playlist(
                dict(self.bc._STREAMING_SERVICES["apple_music"]), "indie evenings")
        self.assertIsNone(out)

    def test_a_playlist_page_that_never_loads_presses_nothing(self):
        pg = self.library()
        pg.on_invoke["Indie Evenings"] = lambda p: None     # stays on the library
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._apple_music_play_playlist("indie evenings")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("didn't finish loading", out)
        self.assertEqual(pg.invoked, ["Indie Evenings"])

    def test_pressed_but_silent_is_honest_and_closed(self):
        # Round 2 (2026-12-14, measured): an unconfirmed press may still be
        # queued in the page and start when the window is next shown - the
        # window is paused and closed, never left minimized.
        pg = self.library()
        self.navigates(pg, "Indie Evenings")
        pg.on_invoke.pop("Play")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("indie evenings")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("hasn't started playing", out)
        self.assertIn("closed that window", out)
        self.stop.assert_called_with(keys=["apple_music"])
        self.minimize.assert_not_called()
        self.assertNotIn("apple_music", self.bc._JARVIS_MEDIA_WINDOW_HWND)

    def test_a_sidebar_still_filling_in_never_shrinks_the_cache(self):
        media_uia.save_playlist_cache(LIBRARY, path=self.cache)
        self.bc._music_uia_note_playlists(
            [n for _, n in apple_page(LIBRARY[:2])])
        self.assertEqual(media_uia.load_playlist_cache(path=self.cache),
                         LIBRARY)
        self.bc._music_uia_save_playlists(LIBRARY[:2], authoritative=True)
        self.assertEqual(media_uia.load_playlist_cache(path=self.cache),
                         LIBRARY[:2])


@requires_monolith
class YouTubeMusicTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.resolve = self.p(self.bc, "_youtube_resolve_video")
        self.close = self.p(self.bc, "_close_browser_windows_matching",
                            return_value=1)

    def test_the_search_pages_song_is_pressed_by_name(self):
        pg = self.page(HW, buttons(
            "Play", "Play Glass Harbor (Official Video) - The Example Tides",
            "Play Glass Harbor - The Example Tides", "Save to playlist"),
            title="Glass Harbor - YouTube Music")
        self.plays(pg, "Play Glass Harbor - The Example Tides",
                   _playing("Glass Harbor"))
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play(
                "youtube_music", "glass harbor by the example tides")
        self.assertEqual(
            out, "playing Glass Harbor by The Example Tides on YouTube Music, "
                 "sir")
        self.assertEqual(pg.invoked, ["Play Glass Harbor - The Example Tides"])
        self.assertIn("music.youtube.com/search?q=", self.opened[0][0])
        self.resolve.assert_not_called()
        self.minimize.assert_called_once_with(HW)
        self.restore.assert_not_called()        # he kept the foreground
        self.assert_hands_off()

    def test_a_stray_new_session_is_not_the_song(self):
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="YouTube Music")
        self.plays(pg, "Play Glass Harbor - The Example Tides",
                   _playing("Unrelated Advert", artist=""))
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("youtube_music", "glass harbor")
        self.assertTrue(out.startswith(TFP), out)
        self.assertEqual(pg.invoked, ["Play Glass Harbor - The Example Tides"])

    def test_nothing_to_press_falls_back_to_the_watch_page(self):
        self.page(HW, buttons("Save to playlist"), title="YouTube Music")
        self.page(HW + 1, [], title="Glass Harbor - YouTube Music")
        self.resolve.return_value = {
            "video_id": "abcdefghijk", "title": "Glass Harbor",
            "url": "https://www.youtube.com/watch?v=abcdefghijk"}
        self.rows.append(_playing("Glass Harbor"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._streaming_auto_play("youtube_music", "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual([u for u, _ in self.opened][1],
                         "https://music.youtube.com/watch?v=abcdefghijk")
        self.close.assert_called_once()
        self.assertEqual(self.close.call_args.kwargs.get("only_hwnd"), HW)
        self.assertIs(self.close.call_args.kwargs.get("title_must_match"), True)
        self.assertEqual(self.bc._JARVIS_MEDIA_WINDOW_HWND["youtube_music"],
                         HW + 1)

    def test_a_search_window_found_late_is_pressed_not_orphaned(self):
        # Review M7: the search window showed up after the 4 s poll - it is
        # used (and recorded), never left open under a second watch window.
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="YouTube Music")
        self.plays(pg, "Play Glass Harbor - The Example Tides",
                   _playing("Glass Harbor"))
        calls = []
        win = self.wins[0]

        def _late(terms, exclude=None):
            calls.append(1)
            return win if len(calls) > 8 else None
        self.bc._find_browser_window_matching.side_effect = _late
        with fake_uia(self.pages):
            out = self.bc._streaming_auto_play("youtube_music", "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual(len(self.opened), 1)          # no second window
        self.assertEqual(pg.invoked, ["Play Glass Harbor - The Example Tides"])
        self.assertEqual(self.bc._JARVIS_MEDIA_WINDOW_HWND["youtube_music"],
                         HW)

    def test_a_mix_with_no_matching_row_never_plays_another_song(self):
        # Review M4 end to end: "<artist> radio mix" with only unrelated rows
        # and no top "Play" - nothing pressed there; the watch page plays.
        self.page(HW, buttons("Play Rainy Day Study - Example Lofi Channel"),
                  title="YouTube Music")
        self.page(HW + 1, [], title="Glass Harbor Radio - YouTube Music")
        self.resolve.return_value = {
            "video_id": "abcdefghijk", "title": "Glass Harbor Radio",
            "url": "https://www.youtube.com/watch?v=abcdefghijk"}
        self.rows.append(_playing("Glass Harbor Radio"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = self.bc._streaming_auto_play("youtube_music",
                                               "glass harbor radio mix")
        self.assertEqual(self.pages[HW].invoked, [])
        self.assertTrue(out.startswith("playing Glass Harbor Radio"), out)

    def test_he_switched_windows_so_the_foreground_stays_his(self):
        # v3.0.37 review: the minimize came while HIS other window (555) was
        # in front - the hand-back must not take it from him.
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="YouTube Music")
        self.plays(pg, "Play Glass Harbor - The Example Tides",
                   _playing("Glass Harbor"))
        self.fg[:] = [HIS, (555, "His Browser")]
        with fake_uia(self.pages):
            self.bc._streaming_auto_play("youtube_music", "glass harbor")
        self.restore.assert_not_called()

    def test_the_foreground_comes_back_when_the_player_took_it(self):
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="YouTube Music")
        self.plays(pg, "Play Glass Harbor - The Example Tides",
                   _playing("Glass Harbor"))
        self.fg[:] = [HIS, (HW, "YouTube Music")]
        with fake_uia(self.pages):
            self.bc._streaming_auto_play("youtube_music", "glass harbor")
        self.restore.assert_called_once_with(999)


@requires_monolith
class YouTubeVideoTests(_MusicUiaBase):
    def test_play_k_is_pressed_only_while_not_playing(self):
        bc = self.bc
        pg = self.page(31, buttons("Play (k)", "Mute (m)", "Full screen (f)"))
        bc._JARVIS_MEDIA_WINDOW_HWND["youtube"] = 31
        cfg = {"service_key": "youtube"}
        with fake_uia(self.pages):
            ok, desc = bc._streaming_apply_play_strategy("uia_play", cfg, None)
        self.assertTrue(ok)
        self.assertEqual(pg.invoked, ["Play (k)"])
        pg.items = buttons("Pause (k)", "Mute (m)")
        with fake_uia(self.pages):
            ok, desc = bc._streaming_apply_play_strategy("uia_play", cfg, None)
        self.assertTrue(ok)
        self.assertEqual(pg.invoked, ["Play (k)"])   # never toggled off
        self.never["ui_press"].assert_not_called()

    def test_already_playing_by_title_presses_nothing(self):
        bc = self.bc
        pg = self.page(31, buttons("Play (k)"))
        bc._JARVIS_MEDIA_WINDOW_HWND["youtube"] = 31
        self.rows.append(_playing("Example Band - Glass Harbor"))
        with fake_uia(self.pages):
            ok, desc = bc._youtube_uia_press_play(
                {"service_key": "youtube", "expect_title": "Glass Harbor"})
        self.assertTrue(ok)
        self.assertIn("already playing", desc)
        self.assertEqual(pg.invoked, [])

    def test_no_uia_or_no_window_is_skipped(self):
        ok, _ = self.bc._youtube_uia_press_play({"service_key": "youtube"})
        self.assertFalse(ok)

    def _run_steps(self, resolved):
        bc = self.bc
        self.p(bc, "_youtube_resolve_video", return_value=resolved)
        self.p(bc, "_streaming_page_wall", return_value=None)
        self.never["_adopt_media_window"].side_effect = (
            lambda cfg, key, before, **k:
            bc._JARVIS_MEDIA_WINDOW_HWND.__setitem__(key, 31))
        seen = {}

        def pv(cfg, label, q, result_coords=None):
            seen.update(cfg)
            return f"playing '{q}' on {label}"
        self.p(bc, "_streaming_play_and_verify", side_effect=pv)
        with fake_uia(self.pages):
            bc._streaming_auto_play_steps("youtube", "glass harbor example band")
        return seen

    def test_uia_play_replaces_the_first_blind_recheck(self):
        self.page(31, buttons("Play (k)"))
        cfg = self._run_steps({"video_id": "abcdefghijk",
                               "title": "Example Band - Glass Harbor",
                               "url": "https://www.youtube.com/watch?v=abcdefghijk"})
        self.assertEqual(cfg["play_strategies"][0], "uia_play")
        self.assertNotIn("uia_play", self.bc._STREAMING_SERVICES["youtube"][
            "play_strategies"])                 # the template is untouched

    def test_a_results_page_is_picked_by_name_not_by_vision(self):
        pg = self.page(31, links(
            "Shorts", "Example Band - Glass Harbor (Official Video) 3 minutes",
            "Other Band - Neon Static 4 minutes"))
        cfg = self._run_steps(None)
        self.assertEqual(pg.invoked,
                         ["Example Band - Glass Harbor (Official Video) 3 minutes"])
        self.assertEqual(cfg["expect_title"],
                         "Example Band - Glass Harbor (Official Video)")
        self.never["find_click_target"].assert_not_called()
        self.never["ui_click"].assert_not_called()


@requires_monolith
class HeartbeatAndNowPlayingTests(_MusicUiaBase):
    def test_music_sleep_slices_and_beats(self):
        bc = self.bc
        sleeps = []
        with mock.patch.object(bc.time, "sleep", side_effect=sleeps.append):
            bc._music_sleep(2.5)
        self.assertEqual(sleeps, [1.0, 1.0, 0.5])
        self.assertEqual(self.beat.call_count, 3)

    def test_now_playing_value_is_read_and_throttled(self):
        bc = self.bc
        self.p(bc, "_hud_now_playing_last", [0.0])
        self.assertEqual(bc._hud_now_playing_value(
            now=1000.0, reader=lambda: "Glass Harbor — The Example Tides"),
            "Glass Harbor — The Example Tides")
        self.assertIsNone(bc._hud_now_playing_value(
            now=1001.0, reader=lambda: "x"))
        self.assertEqual(bc._hud_now_playing_value(
            now=1004.0, reader=lambda: None), "")

    def test_a_test_process_never_reads_his_real_session(self):
        self.p(self.bc, "_hud_now_playing_last", [0.0])
        self.assertIsNone(self.bc._hud_now_playing_value(now=1000.0))

    def test_the_publisher_writes_now_playing(self):
        bc = self.bc
        stop = bc._tray_publisher_stop
        stop.clear()
        writes = []

        def _wait(_):
            stop.set()
            return True
        cache = bc._hud_state_cache
        snap = dict(cache)
        self.addCleanup(lambda: (cache.clear(), cache.update(snap)))
        cache.pop("now_playing", None)
        with mock.patch.object(bc, "_write_hud_state",
                               side_effect=lambda **k: writes.append(k)), \
                mock.patch.object(bc, "_hud_now_playing_value",
                                  return_value="Glass Harbor — The Example Tides"), \
                mock.patch.object(stop, "wait", side_effect=_wait), \
                mock.patch.object(bc, "_hud_cal_last", [10 ** 12]):
            try:
                bc._tray_state_publisher()
            finally:
                stop.clear()
        merged = {}
        for w in writes:
            merged.update(w)
        self.assertEqual(merged.get("now_playing"),
                         "Glass Harbor — The Example Tides")


@requires_monolith
class ApplePlaylistRoutingTests(MonolithGlobalsTestCase):
    """His words said "my <name> playlist" while the brain passed only the
    name: still his playlist (v3.0.38)."""

    def _route(self, said, arg):
        from core import actions as A
        bc = self.bc
        with mock.patch.object(A, "_music_phase_a_on", return_value=False), \
                mock.patch.object(A, "_turn_said", return_value=said), \
                mock.patch.object(A, "_bc", return_value=bc), \
                mock.patch.object(bc, "_apple_music_play_playlist",
                                  return_value="pl") as pl, \
                mock.patch.object(bc, "_streaming_auto_play",
                                  return_value="song") as song:
            out = A._act_apple_music(arg)
        return out, pl, song

    def test_my_playlist_in_his_words_routes_to_the_playlist(self):
        out, pl, song = self._route("play my heavy metal cardio playlist",
                                    "heavy metal cardio")
        self.assertEqual(out, "pl")
        pl.assert_called_once_with("heavy metal cardio")
        song.assert_not_called()

    def test_name_then_playlist_without_my_routes_to_the_playlist(self):
        # Review M2: "play <name> playlist" parses as a song.
        out, pl, song = self._route("play back porch playlist", "back porch")
        self.assertEqual(out, "pl")
        pl.assert_called_once_with("back porch")
        song.assert_not_called()

    def test_some_genre_music_from_my_genre_playlist_routes(self):
        # Review M2: the owner's own phrasing parses as an artist.
        for arg in ("indie", "indie music"):
            with self.subTest(arg=arg):
                out, pl, song = self._route(
                    "play some indie music from my indie playlist", arg)
                self.assertEqual(out, "pl")
                pl.assert_called_once_with("indie")
                song.assert_not_called()

    def test_a_playlist_named_in_his_words_must_be_this_arg(self):
        out, pl, song = self._route("play glass harbor then my back porch "
                                    "playlist", "glass harbor")
        self.assertEqual(out, "song")
        pl.assert_not_called()

    def test_a_plain_name_is_still_a_song(self):
        out, pl, song = self._route("play heavy metal cardio",
                                    "heavy metal cardio")
        self.assertEqual(out, "song")
        pl.assert_not_called()


@requires_monolith
class MusicBeatTests(MonolithGlobalsTestCase):
    def test_the_beat_is_the_main_loops_heartbeat(self):
        bc = self.bc
        with mock.patch.object(bc, "_dispatch_heartbeat") as hb:
            bc._music_beat()
        hb.assert_called_once_with()
        with mock.patch.object(bc, "_dispatch_heartbeat",
                               side_effect=RuntimeError("x")):
            bc._music_beat()                     # never raises

    def test_a_long_verify_loop_beats_every_attempt(self):
        bc = self.bc
        cfg = {"play_strategies": ["recheck"], "verify_attempts": 3,
               "verify_wait": 0, "fullscreen_key": None}
        with mock.patch.object(bc, "_music_beat") as beat, \
                mock.patch.object(bc, "_streaming_confirm_playback",
                                  return_value=(False, "no")), \
                mock.patch.object(bc.time, "sleep"):
            bc._streaming_play_and_verify(cfg, "Svc", "song")
        # Review M6: each attempt beats before it, after its strategy, after
        # the wait and after the confirm (each can be a vision call).
        self.assertEqual(beat.call_count, 3 * 4)

    def test_vision_fallback_finds_beat_after_every_call(self):
        bc = self.bc
        with mock.patch.object(bc, "_music_beat") as beat, \
                mock.patch.object(bc, "find_click_target",
                                  return_value=None) as find, \
                mock.patch.object(bc.time, "sleep"):
            self.assertIsNone(bc._streaming_find_with_retry(
                "the play button", attempts=3, wait_between=2.0))
        self.assertEqual(find.call_count, 3)
        self.assertGreaterEqual(beat.call_count, 3 + 2)

    def test_the_playlist_never_runs_the_vision_chain(self):
        # Review M6 gave the old vision chain (step 2c) its heartbeats; round
        # 2 review (2026-12-14): with UI Automation not ready a playlist
        # never reaches that chain at all - no open, no vision, no click.
        bc = self.bc
        order = []
        with mock.patch.object(bc, "_music_beat",
                               side_effect=lambda: order.append("beat")), \
                mock.patch.object(bc, "find_click_target",
                                  side_effect=lambda *a, **k: (
                                      order.append("find"), (5, 5))[1]), \
                mock.patch.object(bc, "_streaming_find_with_retry",
                                  side_effect=lambda *a, **k: (
                                      order.append("retry"), None)[1]), \
                mock.patch.object(bc, "ui_click") as click, \
                mock.patch.object(bc, "_music_uia_ready", return_value=False), \
                mock.patch.object(bc, "_stop_jarvis_music_players",
                                  return_value=0), \
                mock.patch.object(bc, "_apple_music_playlist_link",
                                  return_value=None), \
                mock.patch.object(bc, "_open_url_in_browser") as opened, \
                mock.patch.object(bc, "_window_handles_snapshot",
                                  return_value=set()), \
                mock.patch.object(bc, "_adopt_media_window"), \
                mock.patch.object(bc, "_streaming_sessions_snapshot",
                                  return_value=[]), \
                mock.patch.object(bc, "_apple_music_keyboard_open_playlist",
                                  return_value=False) as kb, \
                mock.patch.object(bc, "SCREEN_VISION_ENABLED", True), \
                mock.patch.object(bc, "UI_AUTOMATION_ENABLED", True), \
                mock.patch.object(bc, "_vision_click_backend_available",
                                  return_value=True), \
                mock.patch.object(bc.time, "sleep"):
            out = bc._apple_music_play_playlist_steps("back porch")
        self.assertIn("won't take your mouse or keyboard", out)
        self.assertNotIn("find", order)
        self.assertNotIn("retry", order)
        opened.assert_not_called()
        click.assert_not_called()
        kb.assert_not_called()


@requires_monolith
class HonestPauseTests(_MusicUiaBase):
    def test_the_recorded_player_label(self):
        bc = self.bc
        bc._JARVIS_MEDIA_WINDOW_HWND["apple_music"] = 55
        with mock.patch.object(bc, "_live_window_titles",
                               return_value={55: "Apple Music - Google Chrome"}):
            self.assertEqual(bc._music_recorded_player_label(), "Apple Music")
        with mock.patch.object(bc, "_live_window_titles", return_value={}):
            self.assertIsNone(bc._music_recorded_player_label())

    def test_pause_with_his_player_still_open_says_so(self):
        from core import actions as A
        bc = self.bc
        self.p(mnp, "transport", return_value=("none", None))
        self.p(A, "_turn_music_intent", return_value=None)
        self.p(A, "_music_session_titles", return_value=())
        self.p(A, "_loaded_bc", return_value=bc)
        self.p(bc, "_music_recorded_player_label", return_value="Apple Music")
        out = A._smtc_transport_reply("pause")
        self.assertIn("the Apple Music window I opened", out)
        self.assertIn("never started playing", out)
        bc._music_recorded_player_label.return_value = None
        self.assertEqual(A._smtc_transport_reply("pause"),
                         A._NOTHING_PLAYING_MSG)
