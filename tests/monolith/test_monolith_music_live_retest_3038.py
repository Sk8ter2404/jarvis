"""v3.0.38 music live retest fix-ups (2026-12-14 ~02:00) - the monolith side:

  B1  a skip / back / "what's playing" is TERMINAL: its own result line, no
      follow-up round (one "skip this song" ran next_song 9 times), and the
      loop guard ENFORCES a repeated effect (same action, same argument) in
      every mode but 'off';
  B2  the All Playlists page as measured live: the library read waits until
      it settles (the sidebar showed "All Playlists" 1.3 s before its
      playlists, and "Open in Music", an account button and "Shuffle" were
      taken as the library), the grid tile is pressed (the sidebar's links
      have no InvokePattern), a tile not rendered yet is found by a UIA
      scroll, a shuffle presses the page's Shuffle (not the player bar's),
      and an unsettled read never shrinks the cache;
  B3  "what's playing" with the only session paused says paused;
  B5  a player that holds the foreground is minimized with SW_MINIMIZE and
      the foreground handed back to HIS window - also when the window in
      front before was JARVIS's previous (closed) player; a refused
      SetForegroundWindow is not success; the open releases a new window
      that took the foreground;
  B6  a video play pauses and closes JARVIS's music player first.

Every window, real-window call and media session is faked; every playlist,
song and artist name is invented."""
from __future__ import annotations

import contextlib
import io
import sys
import types
from unittest import mock

from core import hands_off
from core.actions import _NOTHING_PLAYING_MSG as _NOTHING
from core import media_now_playing as mnp
from core import media_uia
from tests._media_uia_fakes import (
    BUTTON, apple_library_page, apple_page, buttons, el, fake_uia, set_bar)
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.monolith.test_monolith_claim_validation import _Base
from tests.monolith.test_monolith_music_uia import (
    HW, _MusicUiaBase, _playing)

LIBRARY = ["Indie Evenings", "Back Porch", "Heavy Metal Cardio",
           "Road Trip 2024", "Sunday Lifts"]
BIG_LIBRARY = [f"Invented List {i:02d}" for i in range(28)] + [
    "Back Porch", "Folder Gem"]


# ── B1 / B3: terminal transport and now_playing ─────────────────────────────
@requires_monolith
class TerminalTransportTests(_Base):
    def _run(self, first, followups, user_text):
        bc = self.bc
        self._p(bc, "get_response_with_animation", return_value=first)
        self.gfr = self._p(bc, "get_followup_response",
                           side_effect=list(followups) + [None] * 10)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bc._run_llm_dispatch(user_text)
        return buf.getvalue()

    def test_a_skip_runs_once_and_its_result_is_the_answer(self):
        for name, result in (
                ("next_song", "skipped to Example Song by Example Band in "
                              "Chrome, sir"),
                ("previous_song", "went back to Earlier Song by Example Band "
                                  "in Chrome, sir")):
            with self.subTest(name=name):
                self.spoken.clear()
                # Each skip names a new song - no repeat guard ever matched.
                self._stub(name, result, result + " again", result + " more")
                printed = self._run(f"[ACTION: {name}] On it, sir.",
                                    [f"[ACTION: {name}]"] * 9, "skip this song")
                self.assertEqual(len(self.calls[name]), 1, printed)
                self.assertEqual(self.gfr.call_count, 0)
                self.assertIn(result, self.spoken)
                self.assertNotIn("Reading results", printed)

    def test_nothing_playing_is_one_answer_and_no_retry(self):
        self._stub("next_song", _NOTHING)
        self._run("[ACTION: next_song]", ["[ACTION: next_song]"] * 9,
                  "next song")
        self.assertEqual(len(self.calls["next_song"]), 1)
        self.assertEqual(self.gfr.call_count, 0)
        self.assertIn(_NOTHING, self.spoken)

    def test_a_paused_session_is_never_revoiced_as_playing(self):
        line = "Example Song by Example Band is paused in Chrome, sir."
        self._stub("now_playing", line)
        self._run("[ACTION: now_playing] Example Song is playing now, sir.",
                  ["Example Song by Example Band is playing in Chrome, sir."],
                  "what's playing")
        self.assertEqual(self.gfr.call_count, 0)
        self.assertIn(line, self.spoken)
        self.assertFalse([s for s in self.spoken if "is playing" in s],
                         self.spoken)

    def test_the_sets_say_terminal(self):
        bc = self.bc
        for name in ("next_song", "previous_song", "now_playing",
                     "skip_track"):
            with self.subTest(name=name):
                self.assertIn(name, bc.SPEAK_RESULT_VERBATIM_ACTIONS)
                self.assertNotIn(name, bc.INFORMATIVE_ACTIONS)


@requires_monolith
class EnforcedEffectRepeatTests(_Base):
    """An effect repeated with the same argument stops the chain in
    'shadow' (the default) - the old guard only logged "would stop" at
    the THIRD call."""

    def _run(self, mode):
        bc = self.bc
        self._p(bc, "LOOP_GUARD_MODE", mode)
        # Every result differs (no success-repeat break), none is a plain
        # "paused <app>" (no media-toggle shortcut).
        self._stub("pause_music", _NOTHING,
                   "Still nothing is playing, sir.",
                   "Nothing at all is playing, sir.",
                   "Really nothing is playing, sir.")
        self._p(bc, "get_response_with_animation",
                return_value="[ACTION: pause_music]")
        self.gfr = self._p(bc, "get_followup_response",
                           side_effect=["[ACTION: pause_music]"] * 6
                           + [None] * 4)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bc._run_llm_dispatch("pause the music")
        return buf.getvalue()

    def test_shadow_mode_stops_a_repeated_effect_at_the_second_call(self):
        printed = self._run("shadow")
        self.assertIn("[loop-guard] stopping the chain "
                      "(repeat-effect pause_music x2)", printed)
        self.assertEqual(len(self.calls["pause_music"]), 2)
        self.assertEqual(self.gfr.call_count, 1)
        self.assertNotIn("would stop", printed)

    def test_off_leaves_the_chain_alone(self):
        printed = self._run("off")
        self.assertNotIn("[loop-guard]", printed)
        self.assertGreater(len(self.calls["pause_music"]), 2)

    def test_two_notches_in_one_reply_never_cut_the_answer_round(self):
        # Fix-up review (2026-12-14): a repeat inside ONE reply is what he
        # asked for ("up a couple of notches") - only a later round
        # repeating it is a loop. The time must still be read back.
        bc = self.bc
        self._p(bc, "LOOP_GUARD_MODE", "shadow")
        self._stub("volume_up", "Volume up to 60%, sir.",
                   "Volume up to 70%, sir.")
        self._stub("get_time", "It is 3:15 PM.")
        self._p(bc, "get_response_with_animation",
                return_value="[ACTION: volume_up][ACTION: volume_up]"
                             "[ACTION: get_time] Certainly, sir.")
        self.gfr = self._p(bc, "get_followup_response",
                           side_effect=["It's a quarter past three, sir."]
                           + [None] * 4)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bc._run_llm_dispatch("turn it up two notches and what time is it")
        printed = buf.getvalue()
        self.assertEqual(len(self.calls["volume_up"]), 2)
        self.assertNotIn("repeat-effect", printed)
        self.assertEqual(self.gfr.call_count, 1)
        self.assertIn("It's a quarter past three, sir.", " ".join(self.spoken))

    def test_the_cut_speaks_no_close_out_over_an_answer(self):
        bc = self.bc
        self.assertEqual(bc._chain_close_out_line(
            cut=bc._CUT_REPEATED_EFFECT, rounds=1, spoke_substance=True,
            barged=False), "")


# ── B2: the measured All Playlists page ─────────────────────────────────────
@requires_monolith
class MeasuredLibraryTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.p(self.bc, "_apple_music_playlist_link", return_value=None)

    def library(self, sidebar=LIBRARY, grid=None, loaded_after=0, **kw):
        grid = list(sidebar) if grid is None else grid
        loaded = apple_library_page(sidebar, grid, **kw)
        pg = self.page(HW, apple_library_page([]) if loaded_after else loaded,
                       title="All Playlists - Apple Music - Google Chrome")
        if loaded_after:
            pg.fill = [(loaded_after, loaded)]
        return pg

    def tile_plays(self, pg, name, song="First Song"):
        # Round 3 (live): a tile press leaves the tab title as it was - the
        # window's own player bar flips to PAUSE and its LCD names the
        # artist the media session shows.
        def go(p):
            self.rows.append(_playing(song, artist="Example Band"))
            set_bar(p, True, "Example Band", "First Album")
        pg.on_invoke[f"Play {name}"] = go

    def sidebar_opens(self, pg, name, song="First Song"):
        # Round 3 (probed): the sidebar link's Toggle() opens the
        # playlist's page; its own "Play" plays.
        def go(p):
            p.title = f"{name} - Playlist - Apple Music - Google Chrome"
            p.items = (apple_library_page(LIBRARY, grid=[])
                       + [el(BUTTON, "Play", "click-action"),
                          el(BUTTON, "Shuffle", "click-action"),
                          el(BUTTON, f"Play {song} by Example Band", "row")])
        pg.on_invoke[name] = go

        def play(p):
            self.rows.append(_playing(song, artist="Example Band"))
            set_bar(p, True, "Example Band", "First Album")
        pg.on_invoke["Play"] = play

    def test_a_library_still_filling_in_is_waited_for_then_pressed(self):
        # Live: the read 1.3 s before the playlists showed was the library
        # ("none among 3").
        pg = self.library(loaded_after=3)
        self.sidebar_opens(pg, "Back Porch")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertEqual(out,
                         "playing your Back Porch playlist on Apple Music, sir")
        # Round 3: a sidebar playlist opens through its sidebar link.
        self.assertEqual(pg.toggled, ["Back Porch"])
        self.assertEqual(pg.invoked, ["Play"])
        self.assertEqual(media_uia.load_playlist_cache(path=self.cache),
                         LIBRARY)
        self.assert_hands_off()

    def test_an_unsettled_short_read_never_shrinks_the_cache(self):
        media_uia.save_playlist_cache(BIG_LIBRARY, path=self.cache)
        three = ["Indie Evenings", "Heavy Metal Cardio", "Road Trip 2024"]
        pg = self.library(three)
        # The page keeps changing (never settles within the wait).
        pg.fill = [(i, apple_library_page(three, grid=three[: i % 3]))
                   for i in range(1, 30)]
        with fake_uia(self.pages), mock.patch.object(media_uia, "WAIT_S", 0.6):
            self.bc._apple_music_play_playlist("back porch")
        cache = media_uia.load_playlist_cache(path=self.cache)
        self.assertEqual(cache[:len(BIG_LIBRARY)], BIG_LIBRARY)

    # Fix-up review (2026-12-14): the settled read is the sidebar plus the
    # grid's RENDERED tiles only.
    def test_a_settled_read_never_drops_a_cached_folder_playlist(self):
        media_uia.save_playlist_cache(LIBRARY + ["Folder Gem"],
                                      path=self.cache)
        pg = self.library()
        self.tile_plays(pg, "Back Porch")
        with fake_uia(self.pages):
            self.bc._apple_music_play_playlist("back porch")
        self.assertIn("Folder Gem",
                      media_uia.load_playlist_cache(path=self.cache))

    def test_a_folder_playlist_never_cached_is_found_by_scrolling(self):
        pg = self.library()
        pg.scroller = True

        def scrolled(p, pct):
            if pct >= 75:
                p.items = apple_library_page(LIBRARY, ["Folder Gem"])
        pg.on_scroll = scrolled
        self.tile_plays(pg, "Folder Gem")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("folder gem")
        self.assertEqual(out,
                         "playing your Folder Gem playlist on Apple Music, sir")
        self.assertEqual(pg.invoked, ["Play Folder Gem"])
        self.assertIn("Folder Gem",
                      media_uia.load_playlist_cache(path=self.cache))
        self.assert_hands_off()

    def test_a_cached_playlist_not_rendered_yet_is_found_by_scrolling(self):
        media_uia.save_playlist_cache(LIBRARY + ["Folder Gem"],
                                      path=self.cache)
        pg = self.library()
        pg.scroller = True

        def scrolled(p, pct):
            if pct >= 50:
                p.items = apple_library_page(LIBRARY, LIBRARY + ["Folder Gem"])
        pg.on_scroll = scrolled
        self.tile_plays(pg, "Folder Gem")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("folder gem")
        self.assertEqual(out,
                         "playing your Folder Gem playlist on Apple Music, sir")
        self.assertEqual(pg.scrolled, [25.0, 50.0])
        self.assertEqual(pg.invoked, ["Play Folder Gem"])
        self.assert_hands_off()

    def test_a_shuffle_presses_the_pages_shuffle_not_the_player_bars(self):
        self.p(self.bc, "_turn_user_text",
               return_value="shuffle my back porch playlist")
        pg = self.library(subtitles={"Back Porch": "Updated Today"})

        def navigate(p):
            p.title = "Back Porch - Apple Music - Google Chrome"
            p.items = (apple_library_page(LIBRARY, grid=[])
                       + [el(BUTTON, "Play", "collection-play"),
                          el(BUTTON, "Shuffle", "collection-shuffle"),
                          el(BUTTON, "Play First Song by Example Band", "row")])
        # Round 3: the sidebar link (Toggle) opens it, for shuffle too.
        pg.on_invoke["Back Porch"] = navigate

        def shuffled(p):
            self.rows.append(_playing("Random Song", artist="Example Band"))
            p.title = "Random Song — Example Band - Google Chrome"
        pg.on_invoke["Shuffle"] = shuffled
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertEqual(out, "playing your Back Porch playlist on shuffle "
                              "on Apple Music, sir")
        self.assertEqual(pg.toggled, ["Back Porch"])   # never the bar's
        self.assertEqual(pg.invoked, ["Shuffle"])

    def test_the_old_sidebar_page_shape_still_plays(self):
        # A page read without class names (the 12-13 shape) keeps working.
        pg = self.page(HW, apple_page(LIBRARY), title="Apple Music")

        def go(p):
            p.title = "Back Porch - Apple Music - Google Chrome"
            p.items = apple_page(LIBRARY, *buttons(
                "Play", "Shuffle", "Play First Song by Example Band"))
        pg.on_invoke["Back Porch"] = go
        self.plays(pg, "Play", _playing("First Song", artist="Example Band"))
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertEqual(out,
                         "playing your Back Porch playlist on Apple Music, sir")


# ── B5: the foreground goes back to HIS window ──────────────────────────────
@requires_monolith
class ForegroundReleaseTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.fg = [(4242, "Example Song - Apple Music - Google Chrome")]
        self.p(bc, "_foreground_now", side_effect=lambda: (
            self.fg.pop(0) if len(self.fg) > 1 else self.fg[0]))
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)
        self.restore = self.p(bc, "_restore_foreground", return_value=True)
        self.facts = self.p(bc, "_music_window_facts", return_value={})
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {"apple_music": 4242})

    def test_a_player_holding_the_foreground_is_released_and_handed_back(self):
        self.assertTrue(self.bc._music_put_desk_back(4242, 999, "Apple Music"))
        self.minimize.assert_called_once_with(4242, release=True)
        self.restore.assert_called_once_with(999)

    def test_a_window_he_switched_to_is_never_touched(self):
        self.fg[:] = [(555, "His Spreadsheet")]
        self.bc._music_put_desk_back(4242, 999, "Apple Music")
        self.minimize.assert_called_once_with(4242)
        self.restore.assert_not_called()

    def test_a_closed_jarvis_player_before_means_his_last_window(self):
        # Live: the window in front before the open was JARVIS's previous
        # player, closed since - the hand-back looked for a dead window.
        bc = self.bc
        bc._MUSIC_PAST_PLAYERS.add(77)
        bc._MUSIC_HIS_FOREGROUND["hwnd"] = 999
        bc._music_put_desk_back(4242, 77, "Apple Music")
        self.restore.assert_called_once_with(999)

    def test_his_window_is_remembered_and_players_never_are(self):
        bc = self.bc
        bc._music_note_his_foreground(4242)       # a player: not his
        self.assertIsNone(bc._MUSIC_HIS_FOREGROUND["hwnd"])
        bc._music_note_his_foreground(999)
        self.assertEqual(bc._MUSIC_HIS_FOREGROUND["hwnd"], 999)

    # Fix-up review (2026-12-14): a VIDEO window JARVIS opened (recorded
    # under "youtube") that he is watching is never a music player - a
    # music play never minimizes it or hands the foreground away from it.
    def _video_in_front(self):
        self.p(self.bc, "_JARVIS_MEDIA_WINDOW_HWND",
               {"youtube": 8080, "apple_music": 4242})
        self.fg[:] = [(8080, "Some Video - YouTube - Google Chrome")]
        self.bc._MUSIC_HIS_FOREGROUND["hwnd"] = 999

    def test_a_jarvis_video_in_front_is_never_minimized_by_a_music_play(self):
        self._video_in_front()
        self.bc._music_put_desk_back(4242, 8080, "Apple Music")
        self.minimize.assert_called_once_with(4242)
        self.restore.assert_not_called()

    def test_a_quiet_play_never_takes_the_foreground_from_a_jarvis_video(self):
        self._video_in_front()
        bc = self.bc

        def steps(cfg, key, q, yt, seen, uia=False):
            seen["hwnd"] = 4242
            bc._music_quiet_minimize(4242, seen)
            return "playing Example Song on YouTube Music, sir"
        self.p(bc, "_music_quiet_play_steps", side_effect=steps)
        bc._music_quiet_play({"name": "YouTube Music"}, "youtube_music",
                             "example song", None)
        self.minimize.assert_called_once_with(4242)
        self.restore.assert_not_called()
        self.assertFalse(bc._music_jarvis_window(8080))

    def test_a_window_the_player_owns_in_front_is_released_too(self):
        # A dialog of JARVIS's player window holding the foreground.
        self.fg[:] = [(6060, "")]
        self.facts.side_effect = lambda h: (
            {"cls": "Chrome_WidgetWin_1", "iconic": False, "visible": True,
             "root_owner": 4242} if h == 6060 else {})
        self.bc._music_put_desk_back(4242, 999, "Apple Music")
        self.assertEqual(self.minimize.call_args_list,
                         [mock.call(4242), mock.call(6060, release=True)])
        self.restore.assert_called_once_with(999)

    def test_a_minimized_window_of_his_is_never_taken_for_a_player(self):
        self.facts.side_effect = lambda h: (
            {"cls": "Chrome_WidgetWin_1", "iconic": True, "visible": True,
             "root_owner": 555} if h == 555 else {})
        self.assertFalse(self.bc._music_jarvis_window(555, 4242))

    def test_a_reused_handle_of_his_is_not_a_past_player(self):
        bc = self.bc
        bc._MUSIC_PAST_PLAYERS.add(999)
        self.facts.side_effect = lambda h: (
            {"cls": "Notepad", "iconic": False, "visible": True,
             "root_owner": 999} if h == 999 else {})
        self.assertFalse(bc._music_jarvis_window(999))

    def test_the_open_releases_a_new_window_that_took_the_foreground(self):
        bc = self.bc
        self.p(bc, "_window_handles_snapshot", return_value={999, 4242})
        self.fg[:] = [(999, "His Editor"), (5151, "Untitled - Google Chrome")]
        self.facts.side_effect = lambda h: (
            {"cls": "Chrome_WidgetWin_1", "iconic": False, "visible": True,
             "root_owner": 5151, "exe": "chrome.exe"} if h == 5151 else {})
        self.p(bc, "_open_url_in_browser", return_value="chrome")
        win = types.SimpleNamespace(_hWnd=5151, title="Apple Music")
        found = self.p(bc, "_find_browser_window_matching", return_value=win)
        self.p(bc, "_opened_ledger", mock.Mock())
        self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        seen = {}
        cfg = {"name": "Apple Music", "tab_match": ["apple music"]}
        # Inside the music fence (the hermetic guard raises on a refusal):
        # the release returns focus, it never takes it.
        with hands_off.fence("music:apple_music", max_s=5):
            hw = bc._music_quiet_open(cfg, "apple_music",
                                      "https://music.apple.com/x", seen)
        self.assertEqual(hw, 5151)
        self.minimize.assert_called_once_with(5151, release=True)
        self.restore.assert_not_called()
        self.assertEqual(bc._MUSIC_HIS_FOREGROUND["hwnd"], 999)
        # Released AT ONCE - before the window was even found by title.
        self.assertEqual(found.call_count, 1)

    def test_the_open_never_minimizes_another_apps_new_window(self):
        # Fix-up review (2026-12-14): an Electron app (same window class)
        # he restores from the tray, or an Edge window, during the open is
        # his - only a new window of the browser the launch used is not.
        bc = self.bc
        self.p(bc, "_window_handles_snapshot", return_value={999, 4242})
        self.p(bc, "_open_url_in_browser", return_value="chrome")
        self.p(bc, "_find_browser_window_matching", return_value=None)
        self.p(bc, "_opened_ledger", mock.Mock())
        self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        cfg = {"name": "Apple Music", "tab_match": ["apple music"]}
        for exe in ("discord.exe", "code.exe", "msedge.exe", None):
            with self.subTest(exe=exe):
                self.minimize.reset_mock()
                self.fg[:] = [(999, "His Editor"), (7171, "His Chat")]
                self.facts.side_effect = lambda h, exe=exe: (
                    {"cls": "Chrome_WidgetWin_1", "iconic": False,
                     "visible": True, "root_owner": 7171, "exe": exe}
                    if h == 7171 else {})
                with hands_off.fence("music:apple_music", max_s=5):
                    hw = bc._music_quiet_open(cfg, "apple_music",
                                              "https://music.apple.com/x", {})
                self.assertIsNone(hw)
                self.minimize.assert_not_called()

    def test_a_press_shows_a_minimized_player_without_activation(self):
        # Round 2 (2026-12-14, measured): a press in a minimized,
        # never-played page is held back by Chrome - the player is SHOWN
        # without activation for the press (it used to be minimized).
        bc = self.bc
        shown = []
        self.facts.return_value = {"cls": "Chrome_WidgetWin_1",
                                   "iconic": True, "visible": True}
        with mock.patch.object(media_uia, "show_no_activate",
                               side_effect=lambda h: shown.append(h) or True):
            self.assertTrue(bc._music_show_player(4242))
            self.facts.return_value = {"cls": "Chrome_WidgetWin_1",
                                       "iconic": False, "visible": True}
            self.assertFalse(bc._music_show_player(4242))   # already shown
            self.facts.return_value = {}                    # not a window
            self.assertFalse(bc._music_show_player(4242))
        self.assertEqual(shown, [4242])
        self.minimize.assert_not_called()
        self.assertFalse(hasattr(bc, "_music_minimize_for_press"))


@requires_monolith
class RestoreForegroundTests(MonolithGlobalsTestCase):
    def test_a_refused_set_foreground_is_not_success(self):
        # pygetwindow raises "Error code from Windows: 0" for a REFUSED
        # SetForegroundWindow too (his PC's foreground lock never expires):
        # only his window actually in front counts.
        bc = self.bc

        class _W:
            _hWnd = 999

            def activate(self):
                raise Exception("Error code from Windows: 0 - The operation "
                                "completed successfully.")
        gw = types.SimpleNamespace(getAllWindows=lambda: [_W()])
        with mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(bc, "_foreground_now",
                                  return_value=(4242, "Apple Music")):
            self.assertFalse(bc._restore_foreground(999))
        with mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(bc, "_foreground_now",
                                  return_value=(999, "His Editor")):
            self.assertTrue(bc._restore_foreground(999))


# ── B6: one JARVIS player ───────────────────────────────────────────────────
@requires_monolith
class VideoStopsMusicTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.order = []
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND",
               {"youtube_music": 22, "youtube": 66})
        self.p(bc, "_MUSIC_STUCK_PLAYERS", {})
        self.p(bc, "_live_window_titles", return_value={})

        def paused(**k):
            self.order.append("pause")
        self.p(mnp, "pause_jarvis_media", side_effect=paused)

        def closed(terms, only_hwnd=None, **k):
            self.order.append(("close", only_hwnd))
            return 1
        self.p(bc, "_close_browser_windows_matching", side_effect=closed)
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)

        class _Stop(Exception):
            pass
        self._Stop = _Stop

        def opened(url, *a, **k):
            self.order.append(("open", k.get("close_hwnd")))
            raise _Stop
        self.p(bc, "_open_url_in_browser", side_effect=opened)
        self.p(bc, "_youtube_resolve_video", return_value=None)
        self.p(bc, "_foreground_now", return_value=(999, "His Editor"))
        self.p(bc, "_window_handles_snapshot", return_value=set())
        self.p(bc, "_streaming_sessions_snapshot", return_value=[])
        self.p(bc, "_music_uia_ready", return_value=False)
        self.p(bc.time, "sleep")

    def _play(self, fn, *args):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn(*args)
        except self._Stop:
            pass

    def test_a_youtube_video_pauses_and_closes_the_music_player_first(self):
        self._play(self.bc.ACTIONS["youtube_play"], "example talk")
        self.assertEqual(self.order[:2], ["pause", ("close", 22)])
        self.assertEqual(self.order[-1][0], "open")
        self.assertNotIn(("close", 66), self.order)
        self.assertNotIn("youtube_music", self.bc._JARVIS_MEDIA_WINDOW_HWND)
        self.minimize.assert_not_called()

    def test_a_streaming_service_play_does_the_same(self):
        self._play(self.bc._streaming_auto_play, "netflix", "example show")
        self.assertEqual(self.order[:2], ["pause", ("close", 22)])
        self.assertEqual(self.order[-1][0], "open")
        self.minimize.assert_not_called()
