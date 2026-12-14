"""v3.0.38 music live retest ROUND 2 (2026-12-14 ~05:45) - the monolith side:

  R1  a playlist whose sidebar link has no InvokePattern fell into the old
      vision / keyboard steps that MOVED HIS MOUSE: with UI Automation up,
      no music path reaches them (guard tests over every entry point); the
      sidebar link is followed by its accessible default action; a grid
      tile's URL is kept so the playlist opens directly next time;
  R2  Chrome holds back media in a hidden page that never played (measured):
      a fresh player is SHOWN without activation for the press and
      minimized only after the media session confirms; an unconfirmed
      press closes its window (a queued press could start later);
  R3  Chrome's parked "Chrome Legacy Window" is JARVIS's, never his; the
      release watch runs past the window being found; every music action
      ends with the foreground back where it was;
  R4  the YouTube Music search page uses the same order (show, press,
      confirm, minimize).

Every window, real-window call and media session is faked; every playlist,
song and artist name is invented."""
from __future__ import annotations

import contextlib
import io
import types
from unittest import mock

from core import media_now_playing as mnp
from core import media_uia
from core.failure_markers import TERMINAL_FAILURE_PREFIX as TFP
from tests._media_uia_fakes import (
    apple_library_page, apple_page, buttons, fake_uia, set_bar)
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.monolith.test_monolith_music_uia import (
    HIS, HW, SONG, _MusicUiaBase, _playing)

LIBRARY = ["Indie Evenings", "Back Porch", "Heavy Metal Cardio",
           "Road Trip 2024"]
PLAYLIST_URL = "https://music.apple.com/library/playlist/p.ExampleBackPorch"
# Every hand the old fallback had: focus, mouse, coordinate clicks, keys,
# vision. A music path that reaches one fails the test loudly.
HANDS = ("ui_click", "ui_double_click", "ui_press", "find_click_target",
         "take_screenshot", "_streaming_find_text_and_activate",
         "_streaming_find_with_retry", "_apple_music_keyboard_open_playlist",
         "_streaming_play_and_verify", "_adopt_media_window",
         "_focus_window_hwnd", "_ensure_window_visible_maximized",
         "_media_key_with_focus", "_streaming_go_fullscreen")


class _Reached(AssertionError):
    pass


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ── R1: the old vision / keyboard fallback is unreachable from music ───────
@requires_monolith
class NoHandsFallbackTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.reached = []

        def _hand(name):
            def _f(*a, **k):
                self.reached.append(name)
                raise _Reached(name)
            return _f
        for n in HANDS:
            if hasattr(bc, n):
                self.p(bc, n, side_effect=_hand(n))
        self.p(bc, "_open_url_in_browser", side_effect=_hand("open (old path)"))
        self.p(bc, "_music_uia_ready", return_value=True)
        self.p(bc, "_stop_jarvis_music_players", return_value=0)
        self.p(bc, "_apple_music_playlist_link", return_value=None)
        self.p(bc, "_foreground_now", return_value=(999, "His Editor"))
        self.p(bc, "_music_window_facts", return_value={})
        self.p(bc, "_cursor_keep_begin")
        self.p(bc, "_cursor_keep_end")
        self.p(bc, "_turn_user_text", return_value="")
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {})
        self.p(bc, "_MUSIC_STUCK_PLAYERS", {})
        self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        self.p(mnp, "session_op", return_value=[])

    def test_a_playlist_uia_could_not_press_is_terminal_not_vision(self):
        # Live round 2: "could not press '<name>': not invokable", then the
        # vision steps moved the mouse 264 + 84 times.
        bc = self.bc
        uia = self.p(bc, "_apple_music_uia_playlist", return_value=None)
        for fn in (bc._apple_music_play_playlist_steps,
                   bc._apple_music_play_playlist):
            with self.subTest(fn=fn.__name__):
                out = _quiet(fn, "back porch")
                self.assertTrue(out.startswith(TFP), out)
                self.assertIn("without taking your mouse or keyboard", out)
                self.assertNotIn("couldn't find a playlist", out)
        self.assertEqual(uia.call_count, 2)
        self.assertEqual(self.reached, [])

    def test_a_song_uia_could_not_press_is_terminal_not_vision(self):
        bc = self.bc
        self.p(bc, "_apple_music_resolve_track", return_value=dict(SONG))
        uia = self.p(bc, "_apple_music_uia_play", return_value=None)
        out = _quiet(bc._streaming_auto_play, "apple_music", "glass harbor")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("Glass Harbor by The Example Tides", out)
        uia.assert_called_once()
        self.assertEqual(self.reached, [])

    def test_guard_no_music_entry_point_reaches_a_hand(self):
        # Every music entry point, UI Automation up but able to do nothing
        # (no window found / nothing pressed): none reaches a hand.
        bc = self.bc
        self.p(bc, "_apple_music_resolve_track", return_value=None)
        self.p(bc, "_apple_music_uia_play", return_value=None)
        self.p(bc, "_apple_music_uia_playlist", return_value=None)
        self.p(bc, "_music_quiet_open", return_value=None)
        self.p(bc, "_music_quiet_find_late", return_value=None)
        self.p(bc, "_youtube_resolve_video", return_value=None)
        for fn, args in (
                (bc._streaming_auto_play, ("apple_music", "glass harbor")),
                (bc._streaming_auto_play, ("apple_music", "some lofi music")),
                (bc._streaming_auto_play, ("youtube_music", "glass harbor")),
                (bc._apple_music_play_playlist, ("indie evenings",))):
            with self.subTest(args=args):
                out = _quiet(fn, *args)
                self.assertTrue(isinstance(out, str) and out.startswith(TFP),
                                out)
        self.assertEqual(self.reached, [])


# ── R1 / R2: the measured library page, pressed without the mouse ──────────
@requires_monolith
class SidebarAndTileTests(_MusicUiaBase):
    def library(self, grid=(), urls=None):
        return self.page(HW, apple_library_page(LIBRARY, list(grid),
                                                urls=urls),
                         title="All Playlists - Apple Music - Google Chrome")

    def navigates(self, pg, name):
        def go(p):
            p.title = f"{name} - Apple Music - Google Chrome"
            p.items = apple_page(LIBRARY, *buttons(
                "Play", "Shuffle", "Play First Song by Example Band"))
        pg.on_invoke[name] = go
        self.plays(pg, "Play", _playing("First Song", artist="Example Band"))

    def test_a_sidebar_link_without_invoke_is_followed_by_its_toggle(self):
        # Live round 2: no grid tile rendered, the sidebar's link has no
        # InvokePattern. Round 3 (probed): its Toggle() navigates - its
        # DoDefaultAction was a silent no-op (the fake records it only).
        pg = self.library(grid=[])
        self.navigates(pg, "Back Porch")
        with fake_uia(self.pages):
            out = self.bc._apple_music_play_playlist("back porch")
        self.assertEqual(out,
                         "playing your Back Porch playlist on Apple Music, sir")
        self.assertEqual(pg.toggled, ["Back Porch"])
        self.assertEqual(pg.defaulted, [])
        self.assertEqual(pg.invoked, ["Play"])
        self.assert_hands_off()

    def test_a_tile_url_is_kept_and_opens_the_playlist_next_time(self):
        pg = self.library(grid=LIBRARY, urls={"Back Porch": PLAYLIST_URL})
        self.navigates(pg, "Back Porch")
        with fake_uia(self.pages):
            _quiet(self.bc._apple_music_play_playlist, "back porch")
        self.assertEqual(media_uia.load_playlist_links(path=self.cache),
                         {"Back Porch": PLAYLIST_URL})
        self.assertEqual(self.bc._apple_music_playlist_link("back porch"),
                         PLAYLIST_URL)
        self.assertIsNone(self.bc._apple_music_playlist_link("road trip"))
        # The names survive a later names-only save.
        media_uia.save_playlist_cache(LIBRARY + ["New One"], path=self.cache)
        self.assertEqual(media_uia.load_playlist_links(path=self.cache),
                         {"Back Porch": PLAYLIST_URL})


# ── R2 / R4: show, press, confirm, THEN minimize ───────────────────────────
@requires_monolith
class PressOrderTests(_MusicUiaBase):
    """A fake window that starts minimized (the open's foreground release
    minimized it at once, as live) and an event log across the show, the
    press, the media-session reads and the minimize."""

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.events = []
        self.state = {"iconic": True}

        def _facts(h):
            if h != HW:
                return {}
            return {"cls": "Chrome_WidgetWin_1", "iconic": self.state["iconic"],
                    "visible": True, "exe": "chrome.exe", "pid": 77}
        self.facts.side_effect = _facts

        def _min(h, release=False):
            self.events.append(("minimize", h))
            self.state["iconic"] = True
            return True
        self.minimize.side_effect = _min
        self.p(bc, "_youtube_resolve_video", return_value=None)
        self.p(bc, "_close_browser_windows_matching", return_value=1)
        self.p(bc, "_apple_music_playlist_link", return_value=None)
        self.ops_seen = 0

    def _show(self, h):
        self.events.append(("show", h))
        self.state["iconic"] = False
        return True

    def _plays(self, pg, name, row):
        def go(_p):
            self.events.append(("invoke", name))
            if self.state["iconic"]:
                return              # Chrome holds a hidden page back
            self.rows.append(row)
        pg.on_invoke[name] = go

    def _run(self, fn, *args):
        real_op = mnp.session_op

        def _op(kind, arg=None, runner=None):
            if kind == "list":
                self.events.append(("sessions",))
            return real_op(kind, arg, runner)
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "show_no_activate",
                                  side_effect=self._show), \
                mock.patch.object(mnp, "session_op", side_effect=_op):
            return _quiet(fn, *args)

    def assert_order(self):
        ev = self.events
        inv = [i for i, e in enumerate(ev) if e[0] == "invoke"]
        self.assertEqual(len(inv), 1, ev)
        i = inv[0]
        shows = [j for j, e in enumerate(ev[:i]) if e[0] == "show"]
        self.assertTrue(shows, ev)
        self.assertFalse([e for e in ev[shows[-1]:i] if e[0] == "minimize"],
                         ev)
        mins = [j for j, e in enumerate(ev) if e[0] == "minimize" and j > i]
        self.assertTrue(mins, ev)
        self.assertIn(("sessions",), ev[i:mins[0]], ev)

    def test_apple_song_order(self):
        self.p(self.bc, "_apple_music_resolve_track", return_value=dict(SONG))
        pg = self.page(HW, apple_page(
            LIBRARY, *buttons("Play", "Play Glass Harbor by The Example Tides")),
            title="Glass Harbor - Song by The Example Tides - Apple Music")
        self._plays(pg, "Play Glass Harbor by The Example Tides",
                    _playing("Glass Harbor"))
        out = self._run(self.bc._streaming_auto_play, "apple_music",
                        "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assert_order()
        self.assert_hands_off()

    def test_apple_playlist_tile_order(self):
        # Round 3: the grid tile is only for a folder playlist the sidebar
        # does not list; its window's bar (PAUSE + LCD) confirms it.
        pg = self.page(HW, apple_library_page(LIBRARY,
                                              LIBRARY + ["Folder Gem"]),
                       title="All Playlists - Apple Music - Google Chrome")

        def go(p):
            self.events.append(("invoke", "Play Folder Gem"))
            if not self.state["iconic"]:
                self.rows.append(_playing("First Song", artist="Example Band"))
                set_bar(p, True, "Example Band", "First Album")
        pg.on_invoke["Play Folder Gem"] = go
        out = self._run(self.bc._apple_music_play_playlist, "folder gem")
        self.assertEqual(out,
                         "playing your Folder Gem playlist on Apple Music, sir")
        self.assert_order()

    def test_youtube_music_search_order(self):
        # R4: the search page loaded hidden never played (round 1 worked
        # with the page visible).
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="Glass Harbor - YouTube Music")
        self._plays(pg, "Play Glass Harbor - The Example Tides",
                    _playing("Glass Harbor"))
        out = self._run(self.bc._streaming_auto_play, "youtube_music",
                        "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assert_order()

    def test_youtube_music_unconfirmed_press_closes_its_window(self):
        pg = self.page(HW, buttons("Play Glass Harbor - The Example Tides"),
                       title="Glass Harbor - YouTube Music")
        pg.on_invoke["Play Glass Harbor - The Example Tides"] = (
            lambda _p: self.events.append(("invoke", "x")))   # plays nothing
        out = self._run(self.bc._streaming_auto_play, "youtube_music",
                        "glass harbor")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("closed that window", out)
        self.stop.assert_called_with(keys=["youtube_music"])
        self.assertNotIn("youtube_music", self.bc._JARVIS_MEDIA_WINDOW_HWND)
        self.assertFalse([e for e in self.events if e[0] == "minimize"],
                         self.events)


# ── R3: the parked Chrome window, the watch, the end-of-action hand-back ───
PARKED, PARKING = 8847, 1055


@requires_monolith
class ParkedForegroundTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.pid = {"player": 77}
        self.table = {
            4242: {"cls": "Chrome_WidgetWin_1", "iconic": True,
                   "visible": True, "root": 4242, "root_owner": 4242,
                   "pid": 77, "exe": "chrome.exe"},
            PARKED: {"cls": "Chrome_RenderWidgetHostHWND", "iconic": False,
                     "visible": True, "root": PARKING, "root_owner": PARKING,
                     "pid": 77, "exe": "chrome.exe"},
            PARKING: {"cls": "Chrome_WidgetWin_0", "iconic": False,
                      "visible": False, "root": PARKING,
                      "root_owner": PARKING, "pid": 77, "exe": "chrome.exe"},
            999: {"cls": "His_Editor", "iconic": False, "visible": True,
                  "root": 999, "root_owner": 999, "pid": 5, "exe": "x.exe"},
        }
        self.p(bc, "_music_window_facts",
               side_effect=lambda h: dict(self.table.get(h, {})))
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {"apple_music": 4242})
        self.p(bc, "_MUSIC_HIS_FOREGROUND", {"hwnd": None})
        self.p(bc, "_MUSIC_STUCK_PLAYERS", {})
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)
        self.restore = self.p(bc, "_restore_foreground", return_value=True)
        self.p(bc, "_cursor_keep_begin")
        self.p(bc, "_cursor_keep_end")
        self.p(mnp, "session_op", return_value=[])
        self.p(mnp, "note_started_media")
        self.p(mnp, "note_last_player")
        self.fg = [(999, "His Editor")]
        self.p(bc, "_foreground_now", side_effect=lambda: (
            self.fg.pop(0) if len(self.fg) > 1 else self.fg[0]))

    def test_the_parked_legacy_window_is_jarvis_never_his(self):
        bc = self.bc
        self.assertTrue(bc._music_jarvis_window(PARKED))
        bc._music_note_his_foreground(PARKED)
        self.assertIsNone(bc._MUSIC_HIS_FOREGROUND["hwnd"])
        bc._music_note_his_foreground(999)
        self.assertEqual(bc._MUSIC_HIS_FOREGROUND["hwnd"], 999)
        # Another browser's parked window (another pid) is not JARVIS's -
        # and still never "his window" to hand back to.
        self.table[PARKED]["pid"] = 12
        self.assertFalse(bc._music_jarvis_window(PARKED))
        bc._music_note_his_foreground(PARKED)
        self.assertEqual(bc._MUSIC_HIS_FOREGROUND["hwnd"], 999)
        # A page window inside a player (GA_ROOT) is the player's.
        self.table[6161] = {"cls": "Chrome_RenderWidgetHostHWND",
                            "visible": True, "root": 4242, "root_owner": 4242,
                            "pid": 77}
        self.assertTrue(bc._music_jarvis_window(6161))

    def test_a_play_ending_on_the_parked_window_hands_back(self):
        # Live round 2: the run ended with "Chrome Legacy Window" in front,
        # taken for his window and never handed back.
        bc = self.bc
        self.fg[:] = [(999, "His Editor"), (PARKED, "Chrome Legacy Window")]
        out = _quiet(bc._music_visible_play, "apple_music",
                     lambda: "playing Glass Harbor on Apple Music, sir")
        self.assertTrue(out.startswith("playing"), out)
        self.minimize.assert_any_call(4242, release=True)
        self.restore.assert_called_once_with(999)

    def test_the_end_check_releases_a_player_left_in_front(self):
        # Nothing on the way released it (no minimize in the steps): the
        # end-of-action check does.
        bc = self.bc
        self.fg[:] = [(999, "His Editor"), (4242, "Untitled - Google Chrome")]
        self.p(bc, "_music_quiet_play_steps",
               return_value="playing Glass Harbor on YouTube Music, sir")
        _quiet(bc._music_quiet_play, {"name": "YouTube Music"},
               "youtube_music", "glass harbor", None)
        self.minimize.assert_called_once_with(4242, release=True)
        self.restore.assert_called_once_with(999)

    def test_a_window_he_switched_to_is_left_alone_at_the_end(self):
        bc = self.bc
        self.table[555] = {"cls": "His_Sheet", "visible": True, "root": 555,
                           "root_owner": 555, "pid": 9}
        self.fg[:] = [(999, "His Editor"), (555, "His Sheet")]
        self.assertFalse(_quiet(bc._music_hand_back_at_end, 999, "x"))
        self.minimize.assert_not_called()
        self.restore.assert_not_called()

    def test_the_release_watch_outlives_the_window_being_found(self):
        # Live round 2: the watch stopped ~0.5 s in, once the window was
        # found; Chrome activated it later and nothing released it.
        bc = self.bc
        self.p(bc, "_window_handles_snapshot", return_value={999})
        self.p(bc, "_open_url_in_browser", return_value="chrome")
        win = types.SimpleNamespace(_hWnd=5151, title="Apple Music")
        self.p(bc, "_find_browser_window_matching", return_value=win)
        self.p(bc, "_opened_ledger", mock.Mock())
        self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        self.table[5151] = {"cls": "Chrome_WidgetWin_1", "iconic": False,
                            "visible": True, "root": 5151,
                            "root_owner": 5151, "pid": 77,
                            "exe": "chrome.exe"}
        seen = {}
        cfg = {"name": "Apple Music", "tab_match": ["apple music"]}
        hw = _quiet(bc._music_quiet_open, cfg, "apple_music",
                    "https://music.apple.com/x", seen)
        self.assertEqual(hw, 5151)
        self.minimize.assert_not_called()     # he kept it during the open
        # Two seconds later, during the page wait, Chrome activates it.
        self.fg[:] = [(5151, "Untitled - Google Chrome")]
        shown = []
        with mock.patch.object(media_uia, "show_no_activate",
                               side_effect=lambda h: shown.append(h) or True):
            def _min(h, release=False):
                self.table[5151]["iconic"] = True
                return True
            self.minimize.side_effect = _min
            _quiet(bc._music_watch_beat, seen)
        self.minimize.assert_called_once_with(5151, release=True)
        self.assertEqual(shown, [5151])         # and shown again, no focus


# ── Round 2 REVIEW (2026-12-14) ─────────────────────────────────────────────
#   1  UI Automation NOT ready (a wedged, disabled host; a slow cold start;
#      the switch off) never reaches the old hands either;
#   2  the YouTube Music watch page's own "Play" (not the video player's
#      "Play (k)") is pressed;
#   3  a foreground a press takes is handed back AT ONCE, not after the
#      confirm wait;
#   4  only exact-name tile links are kept; a kept link that opens another
#      page is dropped and the library is read instead.
@requires_monolith
class ReviewNotReadyTests(MonolithGlobalsTestCase):
    def p(self, target, name, *args, **kwargs):
        patcher = mock.patch.object(target, name, *args, **kwargs)
        val = patcher.start()
        self.addCleanup(patcher.stop)
        return val

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.reached = []

        def _hand(name):
            def _f(*a, **k):
                self.reached.append(name)
                raise _Reached(name)
            return _f
        for n in HANDS:
            if hasattr(bc, n):
                self.p(bc, n, side_effect=_hand(n))
        self.p(bc, "_open_url_in_browser", side_effect=_hand("open"))
        self.p(bc, "_music_uia_ready", return_value=False)
        self.p(bc, "_stop_jarvis_music_players", return_value=0)
        self.p(bc, "_apple_music_playlist_link", return_value=None)
        self.p(bc, "_foreground_now", return_value=(999, "His Editor"))
        self.p(bc, "_music_window_facts", return_value={})
        self.minimize = self.p(bc, "_minimize_no_activate", return_value=True)
        self.p(bc, "_cursor_keep_begin")
        self.p(bc, "_cursor_keep_end")
        self.p(bc, "_turn_user_text", return_value="")
        # An earlier player still recorded: never minimized for a play that
        # opened nothing.
        self.p(bc, "_JARVIS_MEDIA_WINDOW_HWND", {"apple_music": 4242})
        self.p(bc, "_MUSIC_STUCK_PLAYERS", {})
        self.p(bc, "_music_beat")
        self.p(bc.time, "sleep")
        self.p(mnp, "session_op", return_value=[])

    def test_not_ready_song_and_playlist_open_nothing_and_say_so(self):
        bc = self.bc
        self.p(bc, "_apple_music_resolve_track", return_value=dict(SONG))
        song_uia = self.p(bc, "_apple_music_uia_play")
        list_uia = self.p(bc, "_apple_music_uia_playlist")
        for fn, args in (
                (bc._streaming_auto_play, ("apple_music", "glass harbor")),
                (bc._apple_music_play_playlist_steps, ("back porch",)),
                (bc._apple_music_play_playlist, ("back porch",))):
            with self.subTest(fn=fn.__name__):
                out = _quiet(fn, *args)
                self.assertTrue(out.startswith(TFP), out)
                self.assertIn("won't take your mouse or keyboard", out)
                self.assertNotIn("minimized", out)
        song_uia.assert_not_called()
        list_uia.assert_not_called()
        self.minimize.assert_not_called()
        self.assertEqual(self.reached, [])


@requires_monolith
class ReviewWatchPageTests(_MusicUiaBase):
    def setUp(self):
        super().setUp()
        self.resolve = self.p(self.bc, "_youtube_resolve_video", return_value={
            "video_id": "abcdefghijk", "title": "Glass Harbor",
            "url": "https://www.youtube.com/watch?v=abcdefghijk"})
        self.p(self.bc, "_close_browser_windows_matching", return_value=1)

    def _run(self):
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            return _quiet(self.bc._streaming_auto_play, "youtube_music",
                          "glass harbor")

    def test_the_youtube_music_watch_page_play_is_pressed(self):
        # Probed read-only on JARVIS's own YouTube Music window: its player
        # bar is "Play" / "Pause" - never the video player's "Play (k)".
        self.page(HW, buttons("Save to playlist"), title="YouTube Music")
        watch = self.page(HW + 1, buttons("Previous", "Play", "Next"),
                          title="Glass Harbor - YouTube Music")
        self.plays(watch, "Play", _playing("Glass Harbor"))
        out = self._run()
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual(watch.invoked, ["Play"])
        self.assert_hands_off()

    def test_a_watch_page_already_playing_is_not_toggled(self):
        self.page(HW, buttons("Save to playlist"), title="YouTube Music")
        watch = self.page(HW + 1, buttons("Pause", "Next"),
                          title="Glass Harbor - YouTube Music")
        self.rows.append(_playing("Glass Harbor"))
        out = self._run()
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assertEqual(watch.invoked, [])


@requires_monolith
class ReviewReleaseAfterPressTests(_MusicUiaBase):
    """A press that moves the foreground to JARVIS's player: SW_MINIMIZE of
    the player at once (before the confirm wait reads a session), then
    shown again without activation."""

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.events = []
        self.state = {"iconic": False}

        def _facts(h):
            if h != HW:
                return {}
            return {"cls": "Chrome_WidgetWin_1",
                    "iconic": self.state["iconic"],
                    "visible": True, "root": HW, "root_owner": HW,
                    "exe": "chrome.exe", "pid": 77}
        self.facts.side_effect = _facts

        def _min(h, release=False):
            self.events.append(("minimize", h, release))
            if h == HW:
                self.state["iconic"] = True
            if release and self.fg[-1][0] == h:
                self.fg[:] = [HIS]          # Windows hands it to his window
            return True
        self.minimize.side_effect = _min
        self.p(bc, "_apple_music_playlist_link", return_value=None)
        real_op = mnp.session_op

        def _op(kind, arg=None, runner=None):
            if kind == "list":
                self.events.append(("sessions",))
            return real_op(kind, arg, runner)
        self.p(mnp, "session_op", side_effect=_op)

    def _takes_foreground(self, pg, name, row=None):
        def go(_p):
            self.events.append(("invoke", name))
            self.fg[:] = [(HW, "Apple Music - Google Chrome")]
            if row:
                self.rows.append(row)
        pg.on_invoke[name] = go

    def assert_released_before_confirm(self):
        ev = self.events
        i = ev.index(next(e for e in ev if e[0] == "invoke"))
        after = ev[i + 1:]
        self.assertTrue(after, ev)
        self.assertEqual(after[0], ("minimize", HW, True), ev)

    def test_an_unconfirmed_playlist_press_hands_back_at_once(self):
        # Review R3: the press took the foreground and the 10 s confirm
        # wait left Chrome in front - his keys went into the page.
        # Round 3: a folder playlist (the sidebar's go through their page).
        pg = self.page(HW, apple_library_page(LIBRARY,
                                              LIBRARY + ["Folder Gem"]),
                       title="All Playlists - Apple Music - Google Chrome")
        self._takes_foreground(pg, "Play Folder Gem")       # plays nothing
        shown = []

        def _show(h):
            shown.append((h, len(self.events)))
            self.state["iconic"] = False
            return True
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "show_no_activate",
                                  side_effect=_show):
            out = _quiet(self.bc._apple_music_play_playlist, "folder gem")
        self.assertTrue(out.startswith(TFP), out)
        self.assert_released_before_confirm()
        # Shown again (no activation) right after that release.
        rel = self.events.index(("minimize", HW, True))
        self.assertIn((HW, rel + 1), shown)
        self.assert_hands_off()

    def test_a_song_press_hands_back_at_once(self):
        self.p(self.bc, "_apple_music_resolve_track", return_value=dict(SONG))
        pg = self.page(HW, apple_page(
            LIBRARY, *buttons("Play", "Play Glass Harbor by The Example Tides")),
            title="Glass Harbor - Song by The Example Tides - Apple Music")
        self._takes_foreground(pg, "Play Glass Harbor by The Example Tides",
                               _playing("Glass Harbor"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "show_no_activate",
                                  return_value=True):
            out = _quiet(self.bc._streaming_auto_play, "apple_music",
                         "glass harbor")
        self.assertTrue(out.startswith("playing Glass Harbor"), out)
        self.assert_released_before_confirm()

    def test_a_window_he_switched_to_is_never_touched(self):
        bc = self.bc
        self.fg[:] = [(555, "His Sheet")]
        self.assertFalse(_quiet(bc._music_release_after_press, HW))
        self.minimize.assert_not_called()


@requires_monolith
class ReviewKeptLinkTests(_MusicUiaBase):
    WRONG = "https://music.apple.com/library/playlist/p.ExampleChillTwo"

    def setUp(self):
        super().setUp()
        self.p(self.bc, "APPLE_MUSIC_PLAYLIST_LINKS", {}, create=True)

    def test_only_an_exact_tile_link_is_kept(self):
        # "Chill" is in the sidebar with no tile rendered; "Chill, Vol. 2"
        # has one - its URL is never kept for "Chill".
        rd = media_uia.Read(True, True, (("Hyperlink", "Chill, Vol. 2"),), "",
                            ("product-lockup__link svelte-x3",), (self.WRONG,))
        links = _quiet(self.bc._music_uia_note_links, rd,
                       ["Chill", "Chill, Vol. 2"])
        self.assertEqual(links, {"Chill, Vol. 2": self.WRONG})
        self.assertEqual(media_uia.load_playlist_links(path=self.cache),
                         {"Chill, Vol. 2": self.WRONG})
        self.assertIsNone(self.bc._apple_music_playlist_link("chill"))

    def test_a_kept_link_that_opens_another_page_is_dropped(self):
        names = LIBRARY + ["Chill", "Chill, Vol. 2"]
        media_uia.save_playlist_links({"Chill": self.WRONG}, path=self.cache)
        # The kept link opens "Chill, Vol. 2"'s page.
        self.page(HW, apple_page(names, *buttons("Play", "Shuffle")),
                  title="Chill, Vol. 2 - Apple Music - Google Chrome")
        lib = self.page(HW + 1, apple_library_page(names, []),
                        title="All Playlists - Apple Music - Google Chrome")

        def go(p):
            p.title = "Chill - Apple Music - Google Chrome"
            p.items = apple_page(names, *buttons(
                "Play", "Shuffle", "Play First Song by Example Band"))
        lib.on_invoke["Chill"] = go
        self.plays(lib, "Play", _playing("First Song", artist="Example Band"))
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = _quiet(self.bc._apple_music_play_playlist, "chill")
        self.assertEqual(out, "playing your Chill playlist on Apple Music, sir")
        self.assertEqual([u for u, _ in self.opened],
                         [self.WRONG, self.bc.APPLE_MUSIC_LIBRARY_URL])
        self.assertEqual(self.pages[HW].invoked, [])   # never pressed there
        self.assertNotIn("Chill",
                         media_uia.load_playlist_links(path=self.cache))
        self.stop.assert_any_call(keys=["apple_music"])
        self.assert_hands_off()

    def test_his_own_configured_link_is_never_dropped(self):
        self.p(self.bc, "APPLE_MUSIC_PLAYLIST_LINKS", {"Chill": self.WRONG},
               create=True)
        self.page(HW, apple_page(LIBRARY, *buttons("Play", "Shuffle")),
                  title="Another - Apple Music - Google Chrome")
        with fake_uia(self.pages), \
                mock.patch.object(media_uia, "WAIT_S", 0.6):
            out = _quiet(self.bc._apple_music_play_playlist, "chill")
        self.assertTrue(out.startswith(TFP), out)
        self.assertIn("didn't finish loading", out)
        self.assertEqual(len(self.opened), 1)
