"""v3.0.38 music live retest ROUND 2 (2026-12-14) - the core side:

  R1  core.media_uia.press_default follows ONLY the chosen sidebar playlist
      link (class navigation-item__link, the matched name) by its accessible
      default action - never the player bar's "Shuffle" (it would toggle
      shuffle mode), never a deny-listed name; a grid tile link's URL is read
      (its Value) and kept beside the cached names; the grid scroller's other
      automation id is tried;
  R5  after a skip the reply names the title that SETTLED, read again until
      it holds - the skip itself is called once;
  R6  a disabled "next" on a PAUSED session is "nothing I can skip is
      playing", never "a live stream".

Fake UIA pages (tests/_media_uia_fakes.py) and a fake WinRT media-session
module; every name here is invented."""
from __future__ import annotations

import asyncio
import datetime
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from core import actions as A
from core import media_now_playing as mnp
from core import media_uia as M
from tests import _media_uia_fakes as _fakes
from tests._media_uia_fakes import (
    BUTTON, FakePage, apple_library_page, el, fake_uia)

LIBRARY = ["Indie Evenings", "Back Porch", "Road Trip 2024"]
URL = "https://music.apple.com/library/playlist/p.ExampleBackPorch"


# ── R1: the sidebar link, the tile URL, the scroller ──────────────────────
class PressDefaultTests(unittest.TestCase):
    def page(self):
        return FakePage(apple_library_page(LIBRARY, []))

    def test_the_chosen_sidebar_link_is_followed(self):
        # Round 3 (probed live): Toggle() is what navigates; the default
        # action (a silent no-op on a shown window) is never used when the
        # link has Toggle.
        pg = self.page()
        with fake_uia({7: pg}):
            self.assertTrue(M.press_default(7, "Back Porch",
                                            allow_exact=("Back Porch",),
                                            log=None))
        self.assertEqual(pg.toggled, ["Back Porch"])
        self.assertEqual(pg.defaulted, [])
        self.assertEqual(pg.invoked, [])

    def test_the_toggle_navigates_and_the_pages_play_is_then_there(self):
        pg = self.page()

        def go(p):
            p.items = apple_library_page(LIBRARY, []) + [
                el(BUTTON, "Play", "click-action"),
                el(BUTTON, "Shuffle", "click-action")]
        pg.on_invoke["Back Porch"] = go
        with fake_uia({7: pg}):
            self.assertTrue(M.press_default(7, "Back Porch",
                                            allow_exact=("Back Porch",),
                                            log=None))
            r = M.read(7, ("Button",))
            self.assertIn("Play", r.names("Button"))
            self.assertTrue(M.invoke(7, "Play", log=None))
        self.assertEqual(pg.toggled, ["Back Porch"])
        self.assertEqual(pg.invoked, ["Play"])

    def test_a_link_without_toggle_falls_back_to_the_default_action(self):
        pg = self.page()
        real = _fakes._El.GetCurrentPattern

        def no_toggle(el_self, pid):
            return _fakes._Null() if pid == 10015 else real(el_self, pid)
        with fake_uia({7: pg}), \
                mock.patch.object(_fakes._El, "GetCurrentPattern", no_toggle):
            self.assertTrue(M.press_default(7, "Back Porch",
                                            allow_exact=("Back Porch",),
                                            log=None))
        self.assertEqual(pg.toggled, [])
        self.assertEqual(pg.defaulted, ["Back Porch"])

    def test_the_player_bars_shuffle_is_never_followed(self):
        # "Shuffle" (button--shuffle) also has LegacyIAccessible: a default
        # action there toggles shuffle mode.
        pg = self.page()
        with fake_uia({7: pg}):
            self.assertFalse(M.press_default(7, "Shuffle",
                                             allow_exact=("Shuffle",),
                                             log=None))
        self.assertEqual(pg.defaulted, [])
        # Round 3: it has Toggle too (it flips shuffle mode) - never used.
        self.assertEqual(pg.toggled, [])

    def test_only_the_matched_name_and_never_a_menu_label(self):
        pg = FakePage(apple_library_page(
            LIBRARY + ["Delete From Library"], []))
        with fake_uia({7: pg}):
            # Not the name the matcher chose.
            self.assertFalse(M.press_default(7, "Back Porch", log=None))
            self.assertFalse(M.press_default(7, "Back Porch",
                                             allow_exact=("Indie Evenings",),
                                             log=None))
            # A dangerous menu label, even listed as a playlist.
            self.assertFalse(M.press_default(
                7, "Delete From Library",
                allow_exact=("Delete From Library",), log=None))
            # A nav link that is not on the page.
            self.assertFalse(M.press_default(7, "Gone List",
                                             allow_exact=("Gone List",),
                                             log=None))
        self.assertEqual(pg.defaulted, [])

    def test_a_same_named_button_of_another_class_is_skipped(self):
        pg = FakePage([el(BUTTON, "Back Porch", "button--other", invoke=False)]
                      + apple_library_page(LIBRARY, []))
        with fake_uia({7: pg}):
            self.assertTrue(M.press_default(7, "Back Porch",
                                            allow_exact=("Back Porch",),
                                            log=None))
        self.assertEqual(pg.toggled, ["Back Porch"])

    def test_uia_off_presses_nothing(self):
        self.assertFalse(M.press_default(7, "Back Porch",
                                         allow_exact=("Back Porch",),
                                         log=None))


class TileUrlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="jarvis_r2_links_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, "apple_playlists.json")

    def test_a_tile_links_value_is_read_and_picked(self):
        pg = FakePage(apple_library_page(LIBRARY, LIBRARY,
                                         subtitles={"Back Porch": "Playlist"},
                                         urls={"Back Porch": URL,
                                               "Road Trip 2024": "javascript:x"}))
        with fake_uia({7: pg}):
            r = M.read(7, ("Button", "Hyperlink"))
        h, c, v = (r.names("Hyperlink"), r.classes_of("Hyperlink"),
                   r.values_of("Hyperlink"))
        self.assertEqual(M.apple_grid_link_url(h, c, v, "Back Porch"), URL)
        self.assertIsNone(M.apple_grid_link_url(h, c, v, "Road Trip 2024"))
        self.assertIsNone(M.apple_grid_link_url(h, c, v, "Not There"))
        self.assertIsNone(M.apple_grid_link_url(h, c, [], "Back Porch"))
        # Round 2 review: "exact" never takes a "<name>, ..." tile.
        self.assertIsNone(M.apple_grid_link_url(h, c, v, "Back Porch",
                                                exact=True))

    def test_exact_never_takes_another_playlists_tile(self):
        other = "https://music.apple.com/library/playlist/p.ExampleTwo"
        pg = FakePage(apple_library_page(["Chill", "Chill, Vol. 2"],
                                         ["Chill, Vol. 2"],
                                         urls={"Chill, Vol. 2": other}))
        with fake_uia({7: pg}):
            r = M.read(7, ("Button", "Hyperlink"))
        h, c, v = (r.names("Hyperlink"), r.classes_of("Hyperlink"),
                   r.values_of("Hyperlink"))
        self.assertEqual(M.apple_grid_link_url(h, c, v, "Chill"), other)
        self.assertIsNone(M.apple_grid_link_url(h, c, v, "Chill", exact=True))
        self.assertEqual(M.apple_grid_link_url(h, c, v, "Chill, Vol. 2",
                                               exact=True), other)

    def test_the_page_plus_hash_is_never_a_tile_url(self):
        # Round 3 (live): every tile link's Value read the All Playlists
        # page itself plus "#" - 23 such "links" were kept, and opening one
        # wasted ~10 s on the library page.
        hashed = "https://music.apple.com/us/library/all-playlists/#"
        pg = FakePage(apple_library_page(LIBRARY, LIBRARY,
                                         urls={n: hashed for n in LIBRARY}))
        with fake_uia({7: pg}):
            r = M.read(7, ("Button", "Hyperlink"))
        h, c, v = (r.names("Hyperlink"), r.classes_of("Hyperlink"),
                   r.values_of("Hyperlink"))
        for n in LIBRARY:
            self.assertIsNone(M.apple_grid_link_url(h, c, v, n))
        self.assertIsNone(M.apple_grid_link_url(
            ["Back Porch"], ["product-lockup__link"],
            ["https://music.apple.com/us/library/all-playlists/"],
            "Back Porch"))

    def test_hashed_kept_links_are_dropped_when_loaded_and_never_saved(self):
        import json
        hashed = "https://music.apple.com/us/library/all-playlists/#"
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"names": LIBRARY, "links": {
                "Back Porch": hashed, "Indie Evenings": URL}}, f)
        self.assertEqual(M.load_playlist_links(path=self.path),
                         {"Indie Evenings": URL})
        self.assertFalse(M.save_playlist_links({"Road Trip 2024": hashed},
                                               path=self.path))
        self.assertTrue(M.save_playlist_links({"Road Trip 2024": URL + "3"},
                                              path=self.path))
        with open(self.path, encoding="utf-8") as f:
            kept = json.load(f)["links"]
        self.assertEqual(kept, {"Indie Evenings": URL,
                                "Road Trip 2024": URL + "3"})

    def test_a_kept_link_can_be_forgotten(self):
        M.save_playlist_cache(LIBRARY, path=self.path)
        M.save_playlist_links({"Back Porch": URL, "Chill": URL + "2"},
                              path=self.path)
        self.assertFalse(M.forget_playlist_link("Not Kept", path=self.path))
        self.assertTrue(M.forget_playlist_link("Chill", path=self.path))
        self.assertEqual(M.load_playlist_links(path=self.path),
                         {"Back Porch": URL})
        self.assertEqual(M.load_playlist_cache(path=self.path), LIBRARY)
        self.assertFalse(M.forget_playlist_link(
            "Chill", path=os.path.join(self.tmp, "missing.json")))

    def test_links_are_kept_beside_the_names(self):
        M.save_playlist_cache(LIBRARY, path=self.path)
        self.assertTrue(M.save_playlist_links({"Back Porch": URL,
                                               "Bad": "http://x"},
                                              path=self.path))
        self.assertFalse(M.save_playlist_links({"Back Porch": URL},
                                               path=self.path))   # no change
        self.assertEqual(M.load_playlist_links(path=self.path),
                         {"Back Porch": URL})
        M.save_playlist_cache(LIBRARY + ["New"], path=self.path)
        self.assertEqual(M.load_playlist_cache(path=self.path),
                         LIBRARY + ["New"])
        self.assertEqual(M.load_playlist_links(path=self.path),
                         {"Back Porch": URL})

    def test_the_other_scroller_id_is_tried(self):
        pg = FakePage(apple_library_page(LIBRARY, LIBRARY))
        pg.scroller = True
        pg.scroller_id = "scrollable-page"
        with fake_uia({7: pg}):
            self.assertTrue(M.scroll_page(7, 50))
        self.assertEqual(pg.scrolled, [50.0])


# ── R5 / R6: the transport, through a fake WinRT media session ─────────────
def _td(s):
    return datetime.timedelta(seconds=s)


class _Ctl:
    def __init__(self, nxt):
        self.is_next_enabled = nxt
        self.is_previous_enabled = nxt


class _Session:
    """One fake WinRT session: ``titles`` is what each read after the skip
    shows (the last one repeats)."""

    def __init__(self, title, status=4, next_enabled=True, titles=(),
                 end_s=200.0):
        self.source_app_user_model_id = "Chrome"
        self.title, self.status, self.next_enabled = title, status, next_enabled
        self.after = list(titles)
        self.skips = 0
        self.end_s = end_s

    def get_playback_info(self):
        return types.SimpleNamespace(playback_status=self.status,
                                     controls=_Ctl(self.next_enabled))

    async def try_get_media_properties_async(self):
        if self.skips and self.after:
            self.title = (self.after.pop(0) if len(self.after) > 1
                          else self.after[0])
        return types.SimpleNamespace(title=self.title, artist="Example Band",
                                     album_title="")

    def get_timeline_properties(self):
        return types.SimpleNamespace(position=_td(10), start_time=_td(0),
                                     end_time=_td(self.end_s))

    async def try_skip_next_async(self):
        self.skips += 1
        return True

    async def _never(self):
        raise AssertionError("only a skip may be sent")

    try_pause_async = try_play_async = try_skip_previous_async = _never


def _fake_winrt(sess):
    class _Mgr:
        @staticmethod
        async def request_async():
            return types.SimpleNamespace(get_sessions=lambda: [sess],
                                         get_current_session=lambda: sess)
    control = types.ModuleType("winrt.windows.media.control")
    control.GlobalSystemMediaTransportControlsSessionManager = _Mgr
    mods = {"winrt": types.ModuleType("winrt"),
            "winrt.windows": types.ModuleType("winrt.windows"),
            "winrt.windows.media": types.ModuleType("winrt.windows.media"),
            "winrt.windows.media.control": control}
    return mock.patch.dict(sys.modules, mods)


async def _no_sleep(_s):
    return None


class SkipSettleTests(unittest.TestCase):
    def test_the_settled_title_wins_over_the_first_change(self):
        reads = iter([{"title": "Song C", "status": "playing"}] * 2
                     + [{"title": "Song C", "status": "playing"}] * 20)
        seq = [{"title": "Song B", "status": "playing"},
               {"title": "Song C", "status": "playing"}]

        async def read():
            return seq.pop(0) if seq else next(reads)
        first = {"title": "Song B", "status": "playing"}
        out = asyncio.run(mnp._settle_after_skip(read, first,
                                                 sleep=_no_sleep))
        self.assertEqual(out["title"], "Song C")

    def test_a_title_that_never_holds_stops_at_the_budget(self):
        n = [0]

        async def read():
            n[0] += 1
            return {"title": f"Song {n[0]}", "status": "playing"}
        out = asyncio.run(mnp._settle_after_skip(
            read, {"title": "Song 0"}, sleep=_no_sleep, max_s=1.0,
            poll_s=0.25))
        self.assertEqual(n[0], 4)
        self.assertEqual(out["title"], "Song 4")

    def test_a_skip_is_sent_once_and_answers_the_settled_title(self):
        # Live round 2: "skipped to <A>" while <B> played a moment later.
        sess = _Session("Song A", titles=["Song B", "Song C"])
        with _fake_winrt(sess), \
                mock.patch.object(mnp.asyncio, "sleep", _no_sleep):
            res = asyncio.run(mnp._transport_async("next", (),
                                                   assume_music=True))
        self.assertEqual(sess.skips, 1)
        self.assertEqual(res[0], "done")
        self.assertEqual(res[2], "Song C")
        self.assertEqual(res[4], "Song A")


class NoNextTests(unittest.TestCase):
    def test_the_pure_mapping(self):
        self.assertEqual(mnp.no_next_outcome("paused", 200.0), "idle")
        self.assertEqual(mnp.no_next_outcome("stopped", None), "idle")
        self.assertEqual(mnp.no_next_outcome("playing", 0.0), "no_next")
        self.assertEqual(mnp.no_next_outcome("playing", None), "no_next")
        self.assertEqual(mnp.no_next_outcome("playing", 215.0), "no_queue")

    def test_the_lines(self):
        idle = A._no_next_line("next", "Chrome", "idle")
        self.assertNotIn("live stream", idle)
        self.assertIn("Nothing I can skip is playing", idle)
        self.assertIn("live stream", A._no_next_line("next", "Chrome",
                                                     "no_next"))
        self.assertNotIn("live stream", A._no_next_line("next", "Chrome",
                                                        "no_queue"))

    def test_a_paused_video_with_next_disabled_is_idle_not_live(self):
        # Live round 2: the only session, a paused music video, answered
        # "That's a live stream ..., there's no next track".
        sess = _Session("Example Song (Official Video)", status=5,
                        next_enabled=False)
        with _fake_winrt(sess), \
                mock.patch.object(mnp.asyncio, "sleep", _no_sleep):
            res = asyncio.run(mnp._transport_async("next", (),
                                                   assume_music=True))
        self.assertEqual(res[0], "idle")
        self.assertEqual(sess.skips, 0)
        live = _Session("Example Radio", status=4, next_enabled=False,
                        end_s=0.0)
        with _fake_winrt(live), \
                mock.patch.object(mnp.asyncio, "sleep", _no_sleep):
            res = asyncio.run(mnp._transport_async("next", (),
                                                   assume_music=True))
        self.assertEqual(res[0], "no_next")

    def test_the_reply_for_idle(self):
        with mock.patch.object(mnp, "transport",
                               return_value=("idle", "Chrome")), \
                mock.patch.object(A, "_turn_music_intent", return_value=None), \
                mock.patch.object(A, "_turn_names_music", return_value=True), \
                mock.patch.object(A, "_music_session_titles", return_value=()), \
                mock.patch.object(A, "_bc", return_value=None):
            # _bc() imports the Windows-only monolith; stub it so the reply
            # is tested on every platform (the Linux gate raised there).
            out = A._smtc_transport_reply("next")
        self.assertIn("Nothing I can skip is playing", out)
        self.assertNotIn("live stream", out)
        self.assertEqual(mnp.transport("next", runner=lambda op, t, **k: (
            "idle", "Chrome")), ("idle", "Chrome"))


if __name__ == "__main__":
    unittest.main()
