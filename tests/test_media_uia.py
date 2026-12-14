"""core/media_uia.py (v3.0.38, 2026-12-13): music and video played by NAME
through Windows UI Automation - the allow / deny lists, the pure pickers,
the playlist matcher, the playlist cache and the UIA read / wait / invoke
against a fake UIA page (tests/_media_uia_fakes.py). Every playlist, song and
artist name here is invented."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from core import media_uia as M
from tests._media_uia_fakes import (
    FakePage, apple_page, buttons, fake_uia, links)

# A library of invented playlists, the sidebar's order.
LIBRARY = ["Indie Evenings", "Back Porch", "Heavy Metal Cardio", "Sunday Lifts",
           "Chill Vibes", "Road Trip 2024", "Workout Mix"]


class AllowDenyTests(unittest.TestCase):
    def test_play_and_transport_shapes_are_allowed(self):
        for name in ("Play", "Shuffle", "PLAY", "PAUSE", "NEXT", "PREVIOUS",
                     "Play (k)", "Pause (k)",
                     "Play Glass Harbor by The Example Tides",
                     "Explicit, Play Neon Static by Example Echo",
                     "Play Lofi - Late Night Sessions",
                     "Play Like a Paper Lantern by Example Echo"):
            with self.subTest(name=name):
                self.assertTrue(M.is_allowed(name))

    def test_menu_items_and_page_chrome_are_refused(self):
        # The live 2026-12-13 "..." menu items, and the browser's own buttons.
        for name in ("Delete From Library", "Add to Playlist", "Pin Song",
                     "Favorite", "Suggest Less", "Share", "Copy Link",
                     "Create Station", "Play Next", "Play Last",
                     "Save to playlist", "New playlist", "Subscribe",
                     "Remove from Library", "Download", "Sign In",
                     "Back", "Reload", "Mute tab", "", "   "):
            with self.subTest(name=name):
                self.assertFalse(M.is_allowed(name))

    def test_a_picked_name_is_allowed_only_exactly(self):
        self.assertFalse(M.is_allowed("Indie Evenings"))
        self.assertTrue(M.is_allowed("Indie Evenings", allow_exact=("Indie Evenings",)))
        self.assertFalse(M.is_allowed("Indie Evening",
                                      allow_exact=("Indie Evenings",)))

    def test_a_playlist_named_like_a_verb_is_still_his_playlist(self):
        # "Save Your Tears" is a song; a playlist may be called that too.
        for name in ("Save Your Tears", "Like Crazy", "Share the Road"):
            with self.subTest(name=name):
                self.assertTrue(M.is_allowed(name, allow_exact=(name,)))

    def test_a_menu_label_never_passes_even_when_picked(self):
        for name in ("Delete From Library", "Play Next", "Favorite"):
            with self.subTest(name=name):
                self.assertFalse(M.is_allowed(name, allow_exact=(name,)))


class ApplePickerTests(unittest.TestCase):
    def test_sidebar_playlists_sit_between_all_playlists_and_the_player(self):
        names = [n for _, n in apple_page(LIBRARY, *buttons("Play"))]
        self.assertEqual(M.apple_sidebar_playlists(names), LIBRARY)

    def test_no_all_playlists_means_no_library(self):
        self.assertEqual(M.apple_sidebar_playlists(["Search", "Home", "PLAY"]),
                         [])

    def test_the_song_row_is_picked_over_the_album_play(self):
        names = ["Play", "Shuffle",
                 "Play Glass Harbor (Remix) by The Example Tides & Guest",
                 "Play Glass Harbor by The Example Tides",
                 "Play Other Album"]
        self.assertEqual(
            M.pick_apple_track(names, "Glass Harbor", "The Example Tides"),
            "Play Glass Harbor by The Example Tides")
        self.assertEqual(
            M.pick_apple_track(names, "Glass Harbor (Remix)",
                               "The Example Tides & Guest"),
            "Play Glass Harbor (Remix) by The Example Tides & Guest")

    def test_an_explicit_track_row_is_found(self):
        names = ["Play", "Explicit, Play Neon Static by Example Echo"]
        self.assertEqual(M.pick_apple_track(names, "Neon Static",
                                            "Example Echo"),
                         "Explicit, Play Neon Static by Example Echo")

    def test_a_title_holding_by_is_split_right(self):
        names = ["Play Stand by Me by Example Choir"]
        self.assertEqual(M.pick_apple_track(names, "Stand by Me",
                                            "Example Choir"),
                         "Play Stand by Me by Example Choir")

    def test_no_close_row_gives_none(self):
        names = ["Play", "Play Something Else by Nobody"]
        self.assertIsNone(M.pick_apple_track(names, "Glass Harbor",
                                             "The Example Tides"))
        self.assertEqual(M.pick_apple_collection_play(names), "Play")
        self.assertIsNone(M.pick_apple_collection_play(["PLAY", "Shuffle"]))

    def test_search_prefers_a_playlist_for_a_mood(self):
        names = ["Play Lofi - Single", "Play Lofi Late Night",
                 "Explicit, Play Other Thing", "Play Next"]
        hl = ["Lofi Late Night · Playlist · Example Curator",
              "Lofi - Single · Album · Example Artist"]
        self.assertEqual(M.pick_apple_search(names, "lofi music mix", hl),
                         "Play Lofi Late Night")

    def test_search_takes_the_best_word_match_else_the_top(self):
        names = ["Play Glass Harbor - Single", "Play Neon Static"]
        self.assertEqual(M.pick_apple_search(names, "neon static"),
                         "Play Neon Static")
        self.assertEqual(M.pick_apple_search(names, "zzz unknown words"),
                         "Play Glass Harbor - Single")
        self.assertIsNone(M.pick_apple_search(["Play Next", "Share"], "x"))


class YouTubePickerTests(unittest.TestCase):
    def test_ytm_song_row_by_words(self):
        names = ["Play", "Play Glass Harbor (Official Video) - The Example Tides",
                 "Play Glass Harbor - The Example Tides", "Save to playlist",
                 "Play Neon Static - Example Echo"]
        self.assertEqual(M.pick_ytm_track(names, "glass harbor example tides"),
                         "Play Glass Harbor - The Example Tides")
        self.assertEqual(M.pick_ytm_track(names, "neon static"),
                         "Play Neon Static - Example Echo")

    def test_ytm_falls_back_to_the_top_play(self):
        names = ["Play", "Play Glass Harbor - The Example Tides"]
        self.assertEqual(M.pick_ytm_track(names, "qqq zzz"), "Play")
        self.assertIsNone(M.pick_ytm_track(["Save to playlist"], "x"))

    def test_ytm_never_presses_an_unrelated_song_row(self):
        # Review M4: no row matches and no top "Play" -> nothing (the resolve
        # fallback runs), never the first song on the page.
        rows = ["Play Rainy Day Study - Example Lofi Channel",
                "Play Other Song - Someone"]
        self.assertIsNone(M.pick_ytm_track(rows, "glass harbor radio mix"))
        self.assertIsNone(M.pick_ytm_track(rows, "qqq zzz"))
        self.assertEqual(M.ytm_track_rows(["Play"] + rows + ["Save to playlist"]),
                         rows)

    def test_ytm_a_mix_ask_takes_the_top_result(self):
        names = ["Play", "Play Rainy Day Study - Example Lofi Channel"]
        self.assertEqual(M.pick_ytm_track(names, "lofi music mix"), "Play")
        self.assertEqual(M.pick_ytm_track(names, "glass harbor radio mix"),
                         "Play")

    def test_youtube_result_title_drops_the_duration(self):
        self.assertEqual(
            M.youtube_result_title("Example Band - Glass Harbor (Live) "
                                   "1 hour, 2 minutes, 3 seconds"),
            "Example Band - Glass Harbor (Live)")
        self.assertEqual(M.youtube_result_title("Shorts"), "")

    def test_youtube_result_by_words(self):
        hl = ["Shorts", "Example Band - Neon Static 4 minutes",
              "Example Band - Glass Harbor (Official Video) 3 minutes, 5 seconds"]
        self.assertEqual(M.pick_youtube_result(hl, "glass harbor example band"),
                         hl[2])
        self.assertIsNone(M.pick_youtube_result(["Shorts", "Home"], "x"))


class PlaylistMatcherTests(unittest.TestCase):
    def check(self, spoken, verdict, name=None, names=LIBRARY):
        m = M.match_playlist(spoken, names)
        self.assertEqual(m.verdict, verdict, (spoken, m))
        if name is not None:
            self.assertEqual(m.name, name, (spoken, m))
        return m

    def test_exact_and_filler_words(self):
        self.check("indie evenings", "match", "Indie Evenings")
        self.check("my indie evenings playlist", "match", "Indie Evenings")
        self.check("the Heavy Metal Cardio", "match", "Heavy Metal Cardio")

    def test_prefix_and_subset(self):
        self.check("heavy metal", "match", "Heavy Metal Cardio")
        self.check("road trip", "match", "Road Trip 2024")
        self.check("sunday lift", "match", "Sunday Lifts")

    def test_a_misheard_letter_still_matches(self):
        self.check("heavy metl cardio", "match", "Heavy Metal Cardio")
        self.check("back porche", "match", "Back Porch")

    def test_numbers_spoken_as_words(self):
        self.check("road trip twenty twenty four", "match", "Road Trip 2024",
                   names=["Road Trip 2024", "Road Trip 2019"])

    def test_synonyms_find_a_single_kind(self):
        self.check("gym", "match", "Heavy Metal Cardio",
                   names=["Indie Evenings", "Heavy Metal Cardio", "Back Porch"])
        self.check("relaxing", "match", "Chill Vibes")

    def test_the_exact_name_beats_a_longer_one_with_filler_words(self):
        # Review M1: "Indie" vs "Indie Classics" - a filler word ("music",
        # "shuffle", "some ... from my") must not make it a near-tie.
        names = ["Indie Classics", "Back Porch", "Indie", "Road Trip 2024"]
        for spoken in ("indie", "indie playlist", "my indie playlist",
                       "indie music", "shuffle my indie",
                       "some indie music from my indie"):
            with self.subTest(spoken=spoken):
                self.check(spoken, "match", "Indie", names=names)
        self.check("indie classics", "match", "Indie Classics", names=names)

    def test_names_said_before_the_word_playlist(self):
        self.assertEqual(M.playlist_names_said(
            "play some indie music from my indie playlist"), ["indie"])
        self.assertEqual(M.playlist_names_said("play back porch playlist"),
                         ["back porch"])
        self.assertEqual(M.playlist_names_said("shuffle my indie play list"),
                         ["indie"])
        self.assertEqual(M.playlist_names_said("play glass harbor"), [])
        self.assertTrue(M.same_playlist_words("indie music", "indie"))
        self.assertTrue(M.same_playlist_words("my back porch", "back porch"))
        self.assertFalse(M.same_playlist_words("indie classics", "indie"))
        self.assertFalse(M.same_playlist_words("music", "songs"))

    def test_two_names_with_the_same_words_stay_a_tie(self):
        m = self.check("indie music", "ambiguous",
                       names=["Indie Songs", "Indie Mix", "Back Porch"])
        self.assertEqual(set(m.closest), {"Indie Songs", "Indie Mix"})

    def test_a_near_tie_is_never_guessed(self):
        m = self.check("gym", "ambiguous")
        self.assertIsNone(m.name)
        self.assertGreaterEqual(len(m.closest), 2)
        self.assertIn("Workout Mix", m.closest)

    def test_weak_and_none(self):
        m = self.check("indie evenigs", "match")    # one letter off
        self.assertEqual(m.name, "Indie Evenings")
        m = M.match_playlist("polka party", LIBRARY)
        self.assertIn(m.verdict, ("none", "weak"))
        self.assertIsNone(m.name)
        m = self.check("jazz", "none")
        self.assertEqual(m.closest, ())

    def test_a_weak_match_names_the_closest(self):
        m = M.match_playlist("rock climbing", ["Rock Classics", "Back Porch"])
        self.assertEqual(m.verdict, "weak", m)
        self.assertEqual(m.closest[0], "Rock Classics")

    def test_empty_inputs(self):
        self.assertEqual(M.match_playlist("", LIBRARY).verdict, "none")
        self.assertEqual(M.match_playlist("indie", []).verdict, "none")


class PlaylistCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="jarvis_media_uia_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, "apple_playlists.json")

    def test_round_trip_and_dedupe(self):
        self.assertTrue(M.save_playlist_cache(["Indie Evenings", "Indie Evenings",
                                               "Back Porch", " "],
                                              path=self.path, now=123.0))
        self.assertEqual(M.load_playlist_cache(path=self.path),
                         ["Indie Evenings", "Back Porch"])
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["updated"], 123.0)

    def test_nothing_saved_for_an_empty_list(self):
        self.assertFalse(M.save_playlist_cache([], path=self.path))
        self.assertFalse(os.path.exists(self.path))
        self.assertEqual(M.load_playlist_cache(path=self.path), [])

    def test_a_broken_file_reads_as_empty(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(M.load_playlist_cache(path=self.path), [])


class SwitchTests(unittest.TestCase):
    def test_kill_switch_and_uia_switch(self):
        from core import config
        with mock.patch.object(config, "MUSIC_UIA_ENABLED", False):
            self.assertFalse(M.enabled())
            self.assertFalse(M.ready(0))
        with mock.patch.object(config, "MUSIC_UIA_ENABLED", True), \
                mock.patch.object(config, "SCREEN_UIA_ENABLED", False):
            self.assertFalse(M.enabled())
        with mock.patch.object(config, "MUSIC_UIA_ENABLED", True):
            self.assertTrue(M.enabled())

    def test_no_backend_in_a_test_process_means_not_ready(self):
        self.assertFalse(M.ready(0))

    def test_ready_with_a_fake_backend(self):
        with fake_uia({}):
            self.assertTrue(M.ready(2.0))


class ReadWaitInvokeTests(unittest.TestCase):
    def test_read_lists_document_buttons_and_links_in_order(self):
        page = FakePage(buttons("Play", "Shuffle") + links("A Link"))
        with fake_uia({7: page}):
            r = M.read(7)
            self.assertTrue(r.ok and r.doc)
            self.assertEqual(r.names("Button"), ["Play", "Shuffle"])
            self.assertEqual(r.names("Hyperlink"), ["A Link"])
            self.assertEqual(M.read(7, ("Button",)).names(), ["Play", "Shuffle"])

    def test_no_document_is_said(self):
        with fake_uia({7: FakePage(doc=False)}):
            r = M.read(7)
        self.assertTrue(r.ok)
        self.assertFalse(r.doc)

    def test_read_without_uia_is_not_ok(self):
        r = M.read(7)
        self.assertFalse(r.ok)
        self.assertFalse(M.read("not a window").ok)

    def test_wait_shows_a_never_shown_window_without_activation(self):
        page = FakePage(buttons("Play"), doc=False)
        page.doc_on_show = True
        sleeps, beats = [], []
        with fake_uia({7: page}) as uia:
            r = M.wait_for(7, lambda r: "Play" in r.names("Button"),
                           sleep=sleeps.append, beat=lambda: beats.append(1))
        self.assertEqual(uia.shown, [7])
        self.assertTrue(r.doc)
        self.assertEqual(r.names("Button"), ["Play"])
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(len(beats), 1)

    def test_wait_gives_up_after_its_budget(self):
        page = FakePage(buttons("Shuffle"))
        sleeps = []
        with fake_uia({7: page}):
            r = M.wait_for(7, lambda r: "Play" in r.names("Button"),
                           wait_s=1.0, poll_s=0.25, sleep=sleeps.append)
        self.assertEqual(r.names("Button"), ["Shuffle"])
        self.assertEqual(len(sleeps), 4)

    def test_wait_stops_at_once_when_uia_is_off(self):
        sleeps = []
        r = M.wait_for(7, lambda r: True, sleep=sleeps.append)
        self.assertFalse(r.ok)
        self.assertEqual(sleeps, [])

    def test_invoke_presses_exactly_that_element(self):
        page = FakePage(buttons("Play", "Shuffle", "Delete From Library"))
        with fake_uia({7: page}):
            self.assertIs(M.invoke(7, "Shuffle", log=None), True)
            self.assertIs(M.invoke(7, "Delete From Library", log=None), False)
            self.assertIs(M.invoke(7, "Play Next", log=None), False)
            self.assertIs(M.invoke(7, "Play Glass Harbor", log=None), False)
        self.assertEqual(page.invoked, ["Shuffle"])

    def test_invoke_checks_the_live_name_too(self):
        page = FakePage(buttons("Play"))
        page.live_names["Play"] = "Delete From Library"
        with fake_uia({7: page}):
            self.assertIs(M.invoke(7, "Play", log=None), False)
        self.assertEqual(page.invoked, [])

    def test_invoke_a_picked_playlist_and_a_link(self):
        page = FakePage(buttons("Indie Evenings") + links("Example Video 3 minutes"))
        with fake_uia({7: page}):
            self.assertIs(M.invoke(7, "Indie Evenings", log=None), False)
            self.assertIs(M.invoke(7, "Indie Evenings", allow_exact=("Indie Evenings",),
                                   log=None), True)
            self.assertIs(M.invoke(7, "Example Video 3 minutes", "Hyperlink",
                                   allow_exact=("Example Video 3 minutes",),
                                   log=None), True)
        self.assertEqual(page.invoked, ["Indie Evenings", "Example Video 3 minutes"])

    def test_invoke_is_off_with_the_kill_switch(self):
        from core import config
        page = FakePage(buttons("Play"))
        with fake_uia({7: page}), \
                mock.patch.object(config, "MUSIC_UIA_ENABLED", False):
            self.assertIs(M.invoke(7, "Play", log=None), False)
        self.assertEqual(page.invoked, [])

    def test_a_late_answer_is_unconfirmed_never_false(self):
        from core import uia_host
        with mock.patch.object(uia_host, "call",
                               return_value=(False, "timeout")), \
                mock.patch.object(M, "enabled", return_value=True):
            self.assertIsNone(M.invoke(7, "Play", log=None))

    def test_a_press_queued_behind_a_busy_host_is_false_and_never_runs(self):
        # Review T2, against the REAL uia_host (fake backend): a press that
        # times out while still queued is dropped by the host - so invoke
        # must say False (the caller falls back), never None ("may land").
        import threading
        import time
        from core import uia_host
        page = FakePage(buttons("Play"))
        release = threading.Event()
        with fake_uia({7: page}):
            self.assertTrue(uia_host.available(2.0))
            self.assertTrue(uia_host.submit(lambda uia: release.wait(2.0)))
            try:
                self.assertIs(M.invoke(7, "Play", timeout_s=0.1, log=None),
                              False)
            finally:
                release.set()
            ok, _ = uia_host.call(lambda uia: True, timeout_s=2.0)
            self.assertTrue(ok)
            time.sleep(0.05)
        self.assertEqual(page.invoked, [])

    def test_a_press_that_started_but_ran_late_is_unconfirmed(self):
        import time
        from core import uia_host
        page = FakePage(buttons("Play"))
        page.on_invoke["Play"] = lambda p: time.sleep(0.4)
        with fake_uia({7: page}):
            self.assertTrue(uia_host.available(2.0))
            self.assertIsNone(M.invoke(7, "Play", timeout_s=0.1, log=None))
            ok, _ = uia_host.call(lambda uia: True, timeout_s=2.0)
            self.assertTrue(ok)
        self.assertEqual(page.invoked, ["Play"])


if __name__ == "__main__":
    unittest.main()
