"""v3.0.38 music live retest ROUND 3 (2026-12-14 ~09:00) - the monolith side.

  P1  a playlist the sidebar lists opens through its sidebar link's
      TogglePattern (probed live: DoDefaultAction was a silent no-op on a
      shown window), for play and shuffle alike; the page's own "Play" /
      "Shuffle" is pressed there;
  P2  the frames show a "play <name> playlist" ask PLAYED (player bar: a track and
      the pause icon) before JARVIS closed it: the tab title never names
      the track, so the confirm had nothing to match. JARVIS's OWN window's
      player bar (PAUSE + its LCD's artist) now confirms it; a tab of his
      own playing while that bar shows PLAY never does;
  P3  closing a playing JARVIS Apple Music window raised Chrome's "Leave
      site?" (it took the foreground): the window is paused through its own
      bar's "PAUSE" first.

Every window, real-window call and media session is faked; every playlist,
song and artist name is invented."""
from __future__ import annotations

import contextlib
import io
import sys
import types
from unittest import mock

from core import media_now_playing as mnp
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests._media_uia_fakes import (
    BUTTON, FakePage, apple_library_page, el, fake_uia, set_bar)
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.monolith.test_monolith_music_uia import HW, _MusicUiaBase, _playing

LIBRARY = ["Indie Evenings", "Back Porch", "Heavy Metal Cardio",
           "Road Trip 2024"]
WEB_PLAYER = "Apple Music - Web Player - Google Chrome"


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


@requires_monolith
class PlaylistConfirmTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.p(self.bc, "_apple_music_playlist_link", return_value=None)

    def assert_never_dropped(self):
        # The play's own window close (_music_drop_unconfirmed) is the only
        # call with keys=["apple_music"] (the open's stop of the previous
        # player passes none).
        self.assertNotIn(mock.call(keys=["apple_music"]),
                         self.stop.call_args_list)

    def library(self):
        # "Folder Gem" sits in a folder: a grid tile, no sidebar link.
        return self.page(HW, apple_library_page(LIBRARY,
                                                LIBRARY + ["Folder Gem"]),
                         title=WEB_PLAYER)

    def test_live_a_tile_press_that_plays_is_confirmed_by_the_windows_bar(self):
        # A live turn: the bar showed a track with the pause icon, the session
        # read Chrome 'Some Track' (playing), the tab title stayed "Apple
        # Music - Web Player" - and JARVIS closed it as "not playing".
        pg = self.library()

        def go(p):
            self.rows.append(_playing("Some Track", artist="Example Band"))
            set_bar(p, True, "Example Band", "Some Album")
        pg.on_invoke["Play Folder Gem"] = go
        with fake_uia(self.pages):
            out = _quiet(self.bc._apple_music_play_playlist, "folder gem")
        self.assertEqual(out,
                         "playing your Folder Gem playlist on Apple Music, sir")
        self.assertEqual(pg.title, WEB_PLAYER)        # never named the track
        self.assert_never_dropped()                   # never closed
        self.noted.assert_called_with("Some Track", app="Chrome",
                                      service="apple_music")
        self.assert_hands_off()

    def test_his_own_tab_playing_while_the_bar_shows_play_is_not_this(self):
        pg = self.library()

        def go(p):
            # Nothing starts in JARVIS's window; a tab of his own starts.
            self.rows.append(_playing("His Podcast", artist="His Show"))
        pg.on_invoke["Play Folder Gem"] = go
        with fake_uia(self.pages):
            out = _quiet(self.bc._apple_music_play_playlist, "folder gem")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("hasn't started playing", out)
        self.stop.assert_called_with(keys=["apple_music"])
        self.noted.assert_not_called()

    def test_a_sidebar_playlist_opens_by_toggle_and_plays_on_its_page(self):
        # P1 live: "could not press '<name>': not invokable", then "its page
        # didn't finish loading" - the default action never navigated.
        pg = self.library()

        def navigate(p):
            p.title = "Back Porch - Playlist - Apple Music - Google Chrome"
            p.items = apple_library_page(LIBRARY, []) + [
                el(BUTTON, "Play", "click-action"),
                el(BUTTON, "Shuffle", "click-action"),
                el(BUTTON, "Play First Song by Example Band", "row")]
        pg.on_invoke["Back Porch"] = navigate

        def play(p):
            # The page's Play starts a track its rendered rows do not list.
            self.rows.append(_playing("Unrendered Track",
                                      artist="Example Band"))
            set_bar(p, True, "Example Band", "Another Album")
        pg.on_invoke["Play"] = play
        with fake_uia(self.pages):
            out = _quiet(self.bc._apple_music_play_playlist, "back porch")
        self.assertEqual(out,
                         "playing your Back Porch playlist on Apple Music, sir")
        self.assertEqual(pg.toggled, ["Back Porch"])
        self.assertEqual(pg.defaulted, [])
        # Never the grid tile's hover "Play Back Porch".
        self.assertEqual(pg.invoked, ["Play"])
        self.assert_never_dropped()
        self.assert_hands_off()


@requires_monolith
class OwnWindowPauseBeforeCloseTests(MonolithGlobalsTestCase):
    """_stop_jarvis_music_players on JARVIS's own Apple Music window whose
    title names no track (live: "Apple Music - Web Player")."""

    def setUp(self):
        super().setUp()
        self.events = []
        self.win = types.SimpleNamespace(_hWnd=HW, title=WEB_PLAYER,
                                         closed=False)
        self.page = FakePage(apple_library_page(LIBRARY, LIBRARY),
                             title=WEB_PLAYER)

        def paused(p):
            self.events.append(("pause", HW))
            set_bar(p, False)
        self.page.on_invoke["PAUSE"] = paused

    def _run(self):
        bc = self.bc
        gw = types.SimpleNamespace(getAllWindows=lambda: [
            w for w in (self.win,) if not w.closed])

        def _close(terms, only_hwnd=None, title_must_match=False):
            self.events.append(("close", only_hwnd))
            self.win.closed = True
            return 1

        def _accept(hw, *a, **k):
            self.events.append(("leave", hw))
            return True
        with fake_uia({HW: self.page}), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(bc, "_close_browser_windows_matching",
                                  side_effect=_close), \
                mock.patch("core.screen_text.accept_leave_site",
                           side_effect=_accept), \
                mock.patch.object(mnp, "pause_jarvis_media", return_value=0), \
                mock.patch.object(bc, "_foreground_now",
                                  return_value=(999, "His Editor")), \
                mock.patch.object(bc, "_music_window_facts", return_value={}), \
                mock.patch.object(bc, "_minimize_no_activate",
                                  return_value=True), \
                mock.patch.object(bc.time, "sleep"), \
                mock.patch.object(bc, "_MUSIC_STUCK_PLAYERS", {}), \
                mock.patch.object(bc, "_JARVIS_MEDIA_WINDOW_HWND",
                                  {"apple_music": HW}):
            return _quiet(bc._stop_jarvis_music_players,
                          keys=["apple_music"])

    def test_a_playing_window_is_paused_by_its_bar_before_the_close(self):
        set_bar(self.page, True, "Example Band", "Some Album")
        n = self._run()
        self.assertEqual(n, 1)
        self.assertEqual(self.page.invoked, ["PAUSE"])
        self.assertEqual(self.events, [("pause", HW), ("close", HW)])
        self.assertNotIn(("leave", HW), self.events)   # no "Leave site?"

    def test_a_window_that_is_not_playing_is_never_pressed(self):
        n = self._run()
        self.assertEqual(n, 1)
        self.assertEqual(self.page.invoked, [])
        self.assertEqual(self.events, [("close", HW)])

    def test_a_window_he_reused_for_his_own_tab_is_never_pressed(self):
        set_bar(self.page, True, "Example Band", "Some Album")
        self.win.title = "His Notes - Google Chrome"
        self._run()
        self.assertEqual(self.page.invoked, [])
        self.assertNotIn(("pause", HW), self.events)
