"""v3.0.38 music live retest ROUND 3 (2026-12-14 ~09:00) - the core side.

Live: two spoken playlist asks ("play <name> playlist") PLAYED (the frames
show the window's player bar with a track and the pause icon), but the
confirm read "no playing session" and JARVIS closed the window, which
stopped it. A playlist's tab title never names the track, so the confirm
had nothing to match. Now JARVIS's OWN window's player bar (PAUSE, and its
LCD's artist / album) vouches for the playing media session:

  * core.media_uia.apple_bar_state / apple_player_state read the bar;
  * core.media_now_playing.confirm_playing(own_playing_fn=...) accepts a
    playing browser session the bar vouches for - never while the bar shows
    PLAY (a tab of his own playing is never this play).

Fake UIA pages (tests/_media_uia_fakes.py); every name here is invented."""
from __future__ import annotations

import unittest
from unittest import mock

from core import media_now_playing as mnp
from core import media_uia as M
from tests._media_uia_fakes import (
    BUTTON, FakePage, apple_library_page, el, fake_uia, set_bar)

LIBRARY = ["Indie Evenings", "Back Porch", "Road Trip 2024"]


def _row(title, artist="Example Band", status="playing", app="Chrome"):
    return {"app": app, "title": title, "artist": artist, "status": status}


class BarStateTests(unittest.TestCase):
    def test_the_bar_says_playing_only_with_its_pause_class(self):
        self.assertEqual(M.apple_bar_state(
            ["PLAY", "Example Band"],
            ["playback-play__play", "lcd-meta-line__fragment"]),
            (False, ["Example Band"]))
        self.assertEqual(M.apple_bar_state(
            ["PAUSE", "Example Band", "First Album - Single"],
            ["playback-play__pause svelte-1", "lcd-meta-line__fragment",
             "lcd-meta-line__fragment"]),
            (True, ["Example Band", "First Album - Single"]))
        # A Button merely NAMED "PAUSE" (no class) is not the bar.
        self.assertEqual(M.apple_bar_state(["PAUSE"], [""]), (False, []))
        self.assertEqual(M.apple_bar_state(["PAUSE"], []), (False, []))

    def test_the_players_window_is_read_through_uia(self):
        pg = FakePage(apple_library_page(LIBRARY, LIBRARY))
        with fake_uia({7: pg}):
            self.assertEqual(M.apple_player_state(7), (False, []))
            set_bar(pg, True, "Example Band", "First Album")
            self.assertEqual(M.apple_player_state(7),
                             (True, ["Example Band", "First Album"]))
            set_bar(pg, False)
            self.assertEqual(M.apple_player_state(7), (False, []))
            self.assertEqual(M.apple_player_state(8), (False, []))
        # UIA off: never raises, never playing.
        self.assertEqual(M.apple_player_state(7), (False, []))

    def test_the_bars_pause_is_an_allowed_press(self):
        pg = FakePage([el(BUTTON, "PAUSE", "playback-play__pause")])
        with fake_uia({7: pg}):
            self.assertTrue(M.invoke(7, "PAUSE", log=None))
        self.assertEqual(pg.invoked, ["PAUSE"])

    def test_playlist_urls(self):
        self.assertTrue(M.is_playlist_url(
            "https://music.apple.com/library/playlist/p.Example1"))
        self.assertTrue(M.is_playlist_url(
            "https://music.apple.com/us/playlist/example/pl.Example2"))
        for bad in ("https://music.apple.com/us/library/all-playlists/#",
                    "https://music.apple.com/us/library/all-playlists/",
                    "https://music.apple.com/library/playlist/p.X#frag",
                    "https://example.com/playlist/p.X", "", None):
            self.assertFalse(M.is_playlist_url(bad), bad)


class OwnPlayingConfirmTests(unittest.TestCase):
    """confirm_playing(own_playing_fn=...) - the round 3 live shape: the
    title hints are empty (the tab title names no track), the session shows
    the playlist's first track."""

    def run_confirm(self, rows, own, before=(), wait_s=1.0):
        calls = []

        def _op(kind, arg=None, runner=None):
            calls.append((kind, arg))
            return [dict(r) for r in rows] if kind == "list" else 1
        with mock.patch.object(mnp, "session_op", side_effect=_op):
            out = mnp.confirm_playing(
                "", before=before, titles_fn=lambda: [],
                own_playing_fn=own, wait_s=wait_s, sleep=lambda s: None)
        return out, calls

    def test_live_round_3_a_playing_playlist_is_confirmed(self):
        # Before the fix: titles_fn gave nothing, strict mode skipped every
        # session, and the played playlist was closed as "not playing".
        rows = [_row("Some Track")]
        out, _ = self.run_confirm(rows, lambda: (True, ["Example Band",
                                                        "Some Album"]))
        self.assertEqual(out["title"], "Some Track")

    def test_without_the_bar_it_is_not_confirmed(self):
        rows = [_row("Some Track")]
        out, calls = self.run_confirm(rows, None)
        self.assertIsNone(out)
        # Never nudged: with no title, a stray session may be his own tab.
        self.assertNotIn("play_title", [k for k, _ in calls])

    def test_his_own_tab_playing_while_the_bar_shows_play_is_not_this(self):
        rows = [_row("His Podcast", artist="His Show")]
        out, _ = self.run_confirm(rows, lambda: (False, ["Example Band"]))
        self.assertIsNone(out)

    def test_the_bar_vouches_only_for_a_session_its_lcd_names(self):
        rows = [_row("His Podcast", artist="His Show"),
                _row("Some Track", artist="Example Band")]
        out, _ = self.run_confirm(rows, lambda: (True, ["Example Band"]))
        self.assertEqual(out["title"], "Some Track")
        rows = [_row("His Podcast", artist="His Show")]
        out, _ = self.run_confirm(rows, lambda: (True, ["Example Band"]))
        self.assertIsNone(out)

    def test_a_paused_session_is_not_playing(self):
        rows = [_row("Some Track", status="paused")]
        out, _ = self.run_confirm(rows, lambda: (True, ["Example Band"]))
        self.assertIsNone(out)

    def test_no_lcd_read_takes_only_a_new_playing_session(self):
        before = [_row("His Podcast", artist="His Show")]
        rows = [_row("His Podcast", artist="His Show")]
        out, _ = self.run_confirm(rows, lambda: (True, []), before=before)
        self.assertIsNone(out)
        rows = rows + [_row("Some Track")]
        out, _ = self.run_confirm(rows, lambda: (True, []), before=before)
        self.assertEqual(out["title"], "Some Track")

    def test_a_raising_bar_read_is_not_playing(self):
        def boom():
            raise RuntimeError("x")
        out, _ = self.run_confirm([_row("Some Track")], boom)
        self.assertIsNone(out)

    def test_a_non_browser_session_is_never_vouched_for(self):
        rows = [_row("Some Track", app="SomePlayer.exe")]
        out, _ = self.run_confirm(rows, lambda: (True, ["Example Band"]))
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
