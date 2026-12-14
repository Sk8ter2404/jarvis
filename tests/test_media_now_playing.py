"""Tests for core.media_now_playing — the SMTC now-playing reader.

The real WinRT read is platform-only (pragma'd in the module). These tests pin
``_available = False`` so the cache / format / parse logic is deterministic on
any machine (CI / Linux or the Windows dev box) and never performs a real SMTC
read or spawns work.
"""
import unittest

import core.media_now_playing as m


class CleanAppTests(unittest.TestCase):
    def test_known_sources(self):
        self.assertEqual(m._clean_app("Chrome"), "Chrome")
        self.assertEqual(m._clean_app("Microsoft.MicrosoftEdge_8wekyb!App"), "Edge")
        self.assertEqual(m._clean_app("308046B0AF4A39CB"), "Firefox")
        self.assertEqual(
            m._clean_app("SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"), "Spotify")
        self.assertEqual(
            m._clean_app("AppleInc.AppleMusicWin_nzyj5cx40ttqa!App"), "Apple Music")
        self.assertEqual(m._clean_app("iTunes"), "iTunes")
        self.assertEqual(m._clean_app("VLC media player"), "VLC")
        self.assertEqual(m._clean_app("Microsoft.ZuneMusic_8wekyb!App"), "Media Player")

    def test_blank_and_unknown(self):
        self.assertEqual(m._clean_app(""), "media")
        self.assertEqual(m._clean_app(None), "media")
        self.assertEqual(m._clean_app("SomeRandomApp"), "SomeRandomApp")


class _PinnedNoWinrt(unittest.TestCase):
    """Base: force the no-winrt path so injected snapshots flow through."""

    def setUp(self):
        self._save = (m._available, m._snapshot, m._last_read)
        m._available = False
        m._snapshot = None
        m._last_read = 0.0

    def tearDown(self):
        m._available, m._snapshot, m._last_read = self._save


class NowPlayingTextTests(_PinnedNoWinrt):
    def test_playing(self):
        m._snapshot = {"app": "Chrome", "title": "The Lady in My Life",
                       "artist": "Michael Jackson", "status": "playing", "playing": True}
        self.assertEqual(m.now_playing_text(), "The Lady in My Life — Michael Jackson")

    def test_paused_suffix(self):
        m._snapshot = {"title": "X", "artist": "Y", "status": "paused", "playing": False}
        self.assertEqual(m.now_playing_text(), "X — Y (paused)")

    def test_no_artist(self):
        m._snapshot = {"title": "Solo", "artist": "", "status": "playing", "playing": True}
        self.assertEqual(m.now_playing_text(), "Solo")

    def test_no_title_returns_none(self):
        m._snapshot = {"title": "", "artist": "Z", "status": "playing", "playing": True}
        self.assertIsNone(m.now_playing_text())

    def test_none_snapshot(self):
        m._snapshot = None
        self.assertIsNone(m.now_playing_text())
        self.assertIsNone(m.get_now_playing())

    def test_truncation(self):
        m._snapshot = {"title": "A" * 80, "artist": "B" * 80,
                       "status": "playing", "playing": True}
        out = m.now_playing_text(max_len=30)
        self.assertEqual(len(out), 30)
        self.assertTrue(out.endswith("…"))

    def test_get_returns_copy(self):
        m._snapshot = {"title": "T", "artist": "A", "status": "playing", "playing": True}
        got = m.get_now_playing()
        got["title"] = "MUTATED"
        self.assertEqual(m._snapshot["title"], "T")


class RefreshOnceTests(_PinnedNoWinrt):
    def test_reader_dict_sets_snapshot(self):
        snap = {"title": "T", "artist": "A", "status": "playing", "playing": True}
        out = m._refresh_once(reader=lambda: snap)
        self.assertEqual(out, snap)
        self.assertEqual(m._snapshot, snap)
        self.assertGreater(m._last_read, 0)

    def test_reader_raises_clears_snapshot(self):
        m._snapshot = {"title": "old"}

        def boom():
            raise RuntimeError("smtc down")

        self.assertIsNone(m._refresh_once(reader=boom))
        self.assertIsNone(m._snapshot)

    def test_reader_non_dict_ignored(self):
        self.assertIsNone(m._refresh_once(reader=lambda: "not a dict"))
        self.assertIsNone(m._snapshot)

    def test_reader_none(self):
        self.assertIsNone(m._refresh_once(reader=lambda: None))
        self.assertIsNone(m._snapshot)


class WinrtAvailableTests(unittest.TestCase):
    def test_returns_bool_and_caches(self):
        save = m._available
        try:
            m._available = None
            v = m._winrt_available()
            self.assertIsInstance(v, bool)
            self.assertEqual(m._winrt_available(), v)  # cached
        finally:
            m._available = save

    def test_pinned_value_used(self):
        save = m._available
        try:
            m._available = True
            self.assertTrue(m._winrt_available())
            m._available = False
            self.assertFalse(m._winrt_available())
        finally:
            m._available = save


# ─── transport (B029, 2026-10-01) ────────────────────────────────────────────
# pause/resume/next/previous used to press blind media-key TOGGLES at whatever
# Windows called the current session. choose_transport_target picks the
# session by its real state; these pin the choices. No test here touches a
# real SMTC session: transport() is always given a runner.

def _s(app, status, current=False, music=None, **props):
    """One SMTC session as choose_transport_target sees it. The Store app is
    always the "app" music player (what _transport_async assigns)."""
    if music is None and app == "Apple Music":
        music = "app"
    return {"app": app, "status": status, "current": current, "music": music,
            **props}


class ChooseTransportTargetTests(unittest.TestCase):
    def test_pause_on_a_paused_player_is_already_not_a_toggle(self):
        # The bug: "pause" with the music already paused STARTED it.
        self.assertEqual(
            m.choose_transport_target([_s("Apple Music", "paused", True)], "pause"),
            ("already", 0))

    def test_pause_prefers_the_music_app_when_two_play(self):
        sessions = [_s("Chrome", "playing", True), _s("Apple Music", "playing")]
        self.assertEqual(m.choose_transport_target(sessions, "pause"), ("go", 1))

    def test_pause_pauses_what_is_actually_playing(self):
        sessions = [_s("Apple Music", "paused"), _s("Chrome", "playing", True)]
        self.assertEqual(m.choose_transport_target(sessions, "pause"), ("go", 1))

    def test_resume_while_playing_is_already_not_a_toggle(self):
        # The bug: "resume" with the music playing PAUSED it.
        self.assertEqual(
            m.choose_transport_target([_s("Apple Music", "playing", True)], "play"),
            ("already", 0))

    def test_resume_the_music_not_the_video(self):
        # Apple Music paused, an HBO video playing in Chrome (current):
        # "resume the music" resumes Apple Music, never toggles Chrome.
        sessions = [_s("Chrome", "playing", True), _s("Apple Music", "paused")]
        self.assertEqual(m.choose_transport_target(sessions, "play"), ("go", 1))

    def test_resume_does_not_start_a_second_random_player(self):
        sessions = [_s("Chrome", "playing", True), _s("Spotify", "paused")]
        self.assertEqual(m.choose_transport_target(sessions, "play"), ("already", 0))

    def test_resume_falls_back_to_the_current_paused_session(self):
        sessions = [_s("Spotify", "paused"), _s("Chrome", "paused", True)]
        self.assertEqual(m.choose_transport_target(sessions, "play"), ("go", 1))

    def test_next_song_targets_the_music_app_not_the_video(self):
        # The bug: "next song" sent nexttrack to the HBO video (next episode).
        sessions = [_s("Chrome", "playing", True), _s("Apple Music", "paused")]
        self.assertEqual(m.choose_transport_target(sessions, "next"), ("go", 1))

    def test_prev_with_only_a_paused_video_is_not_music(self):
        # Neither skipped nor "nothing is playing": the honest middle.
        self.assertEqual(
            m.choose_transport_target([_s("Chrome", "paused", True)], "prev"),
            ("not_music", 0))

    def test_no_sessions_is_none_for_every_op(self):
        for op in ("pause", "play", "next", "prev"):
            self.assertEqual(m.choose_transport_target([], op), ("none", None), op)

    # ── the web player is the music (2026-10-01, actions-a review) ─────────
    # The owner's player is the Apple Music WEB player, whose session is
    # "Chrome". The first fix counted only the Store app as music.

    def test_live_session_shape_never_skips_the_chrome_video(self):
        # Read live on 2026-10-01: the Store app open but idle ("opened"),
        # Chrome playing a video (current). "next song" skipped the video.
        sessions = [_s("Apple Music", "opened"), _s("Chrome", "playing", True)]
        for op in ("next", "prev"):
            self.assertEqual(m.choose_transport_target(sessions, op),
                             ("not_music", 1), op)

    def test_paused_web_player_is_what_next_song_skips(self):
        # The regression: a paused web player read as "nothing is playing".
        sessions = [_s("Apple Music", "opened"),
                    _s("Chrome", "paused", True, music="web")]
        self.assertEqual(m.choose_transport_target(sessions, "next"), ("go", 1))

    def test_next_skips_the_playing_web_player_not_the_paused_store_app(self):
        sessions = [_s("Apple Music", "paused"),
                    _s("Chrome", "playing", True, music="web")]
        self.assertEqual(m.choose_transport_target(sessions, "next"), ("go", 1))

    def test_resume_prefers_the_web_player_over_the_store_app(self):
        sessions = [_s("Apple Music", "paused", True),
                    _s("Chrome", "paused", music="web")]
        self.assertEqual(m.choose_transport_target(sessions, "play"), ("go", 1))

    def test_the_store_app_is_the_fallback_without_a_web_player(self):
        sessions = [_s("Chrome", "paused", True), _s("Apple Music", "paused")]
        self.assertEqual(m.choose_transport_target(sessions, "play"), ("go", 1))
        self.assertEqual(m.choose_transport_target(sessions, "next"), ("go", 1))

    def test_a_playing_desktop_player_is_still_skipped(self):
        self.assertEqual(
            m.choose_transport_target([_s("Spotify", "playing", True)], "next"),
            ("go", 0))

    def test_pause_still_pauses_a_video(self):
        # Pausing is never harmful: "pause" stops whatever is playing.
        self.assertEqual(
            m.choose_transport_target([_s("Chrome", "playing", True)], "pause"),
            ("go", 0))


class IsWebPlayerSessionTests(unittest.TestCase):
    def test_a_song_with_artist_and_album_is_the_web_player(self):
        self.assertTrue(m.is_web_player_session(
            {"app": "Chrome", "title": "Billie Jean", "artist": "Michael Jackson",
             "album": "Thriller"}))

    def test_a_video_is_not(self):
        # YouTube publishes the channel as the artist, and no album.
        self.assertFalse(m.is_web_player_session(
            {"app": "Chrome", "title": "Episode 3", "artist": "Some Channel",
             "album": ""}))
        self.assertFalse(m.is_web_player_session({"app": "Chrome", "title": "Episode 3"}))

    def test_its_title_in_a_live_web_player_tab_title(self):
        # The real tab title carries U+200E and an NBSP.
        titles = ["‎Billie\xa0Jean — Michael Jackson - Apple Music - Google Chrome"]
        self.assertTrue(m.is_web_player_session(
            {"app": "Edge", "title": "Billie Jean", "artist": "Michael Jackson"},
            titles))
        self.assertFalse(m.is_web_player_session(
            {"app": "Chrome", "title": "Episode 3"}, titles))

    def test_only_browser_sessions_qualify(self):
        for app in ("Apple Music", "Spotify", "VLC"):
            self.assertFalse(m.is_web_player_session(
                {"app": app, "title": "Billie Jean", "artist": "MJ",
                 "album": "Thriller"}), app)

    def test_an_empty_title_matches_nothing(self):
        self.assertFalse(m.is_web_player_session(
            {"app": "Chrome", "title": ""}, ["Apple Music - Web Player - Google Chrome"]))


class TransportTests(unittest.TestCase):
    def test_no_winrt_returns_none_for_the_legacy_path(self):
        save = m._available
        try:
            m._available = False
            self.assertIsNone(m.transport("pause"))
        finally:
            m._available = save

    def test_runner_result_passes_through(self):
        calls = []

        def runner(op, titles):
            calls.append((op, titles))
            return ("done", "Apple Music")
        self.assertEqual(m.transport("next", runner=runner), ("done", "Apple Music"))
        self.assertEqual(calls, [("next", ())])

    def test_web_player_titles_reach_the_runner(self):
        seen = []

        def runner(op, titles):
            seen.append(titles)
            return ("not_music", "Chrome")
        self.assertEqual(
            m.transport("next", web_player_titles=["Apple Music - Web Player - Google Chrome"],
                        runner=runner),
            ("not_music", "Chrome"))
        self.assertEqual(seen, [("Apple Music - Web Player - Google Chrome",)])

    def test_runner_error_is_failed_never_raised(self):
        def runner(op, titles):
            raise OSError("RPC_E_WRONG_THREAD")
        self.assertEqual(m.transport("pause", runner=runner), ("failed", None))

    def test_malformed_runner_result_is_failed(self):
        self.assertEqual(m.transport("pause", runner=lambda o, t: "yes"),
                         ("failed", None))
        self.assertEqual(m.transport("pause", runner=lambda o, t: ("maybe", "x")),
                         ("failed", None))

    def test_unknown_op_is_failed_without_running(self):
        def runner(op, titles):
            raise AssertionError("must not run")
        self.assertEqual(m.transport("toggle", runner=runner), ("failed", None))

    def test_transport_invalidates_the_now_playing_cache(self):
        save = (m._last_read,)
        try:
            m._last_read = 12345.0
            m.transport("pause", runner=lambda o, t: ("done", "Chrome"))
            self.assertEqual(m._last_read, 0.0)
        finally:
            (m._last_read,) = save

    def test_the_title_before_a_skip_is_kept(self):
        # v3.0.38: the monolith re-points "JARVIS's player" only when the
        # session that moved was his.
        res = m.transport("next", runner=lambda o, t: (
            "done", "Chrome", "New Song", "Example Band", "Old Song"))
        self.assertEqual(res, ("done", "Chrome"))
        self.assertEqual(m.last_transport_title(), "New Song")
        self.assertEqual(m.last_transport_before_title(), "Old Song")

    def test_no_before_title_reported_is_none(self):
        m.transport("next", runner=lambda o, t: ("done", "Chrome", "New Song"))
        self.assertIsNone(m.last_transport_before_title())
        m.transport("next", runner=lambda o, t: (
            "done", "Chrome", "New Song", "", ""))
        self.assertEqual(m.last_transport_before_title(), "")


class ConfirmPlayingStrictTests(unittest.TestCase):
    """v3.0.38: a song pressed by its own name has a KNOWN title - a stray
    new browser session (an advert, another tab) is not that song."""

    def _rows(self, *rows):
        return lambda kind, arg=None: list(rows) if kind == "list" else 1

    def test_strict_needs_the_title(self):
        other = {"app": "Chrome", "title": "Unrelated Advert",
                 "status": "playing"}
        self.assertIsNone(m.confirm_playing(
            "Glass Harbor", runner=self._rows(other), wait_s=1, poll_s=0.5,
            sleep=lambda s: None, strict=True))
        # Not strict: a new browser session counts (a mood / playlist play).
        self.assertEqual(m.confirm_playing(
            "Glass Harbor", runner=self._rows(other), wait_s=1, poll_s=0.5,
            sleep=lambda s: None)["title"], "Unrelated Advert")

    def test_strict_accepts_the_song(self):
        mine = {"app": "Chrome", "title": "Glass Harbor", "status": "playing"}
        self.assertEqual(m.confirm_playing(
            "Glass Harbor", runner=self._rows(mine), wait_s=1, poll_s=0.5,
            sleep=lambda s: None, strict=True)["title"], "Glass Harbor")

    def test_strict_without_a_title_is_not_strict(self):
        new = {"app": "Chrome", "title": "Anything", "status": "playing"}
        self.assertIsNotNone(m.confirm_playing(
            "", runner=self._rows(new), wait_s=1, poll_s=0.5,
            sleep=lambda s: None, strict=True))


if __name__ == "__main__":
    unittest.main()


class DefaultReaderThreadTests(unittest.TestCase):
    """2026-10-01 regression: the WinRT read ran on the CALLER's thread. From
    the main loop (a COM STA) that raised a handled RPC_E_WRONG_THREAD which
    faulthandler dumped to crash_traces.log on every utterance (368 MB)."""

    def setUp(self):
        self._save = (m._read_session_async, m._READ_TIMEOUT_S,
                      list(getattr(m, "_reader_state", [])))
        if hasattr(m, "_reader_state"):
            m._reader_state[:] = [None, None, 0.0]

    def tearDown(self):
        m._read_session_async, m._READ_TIMEOUT_S, state = self._save
        if hasattr(m, "_reader_state"):
            m._reader_state[:] = state or [None, None, 0.0]

    def test_read_runs_off_the_calling_thread(self):
        import threading
        seen = {}

        async def _fake():
            seen["thread"] = threading.current_thread()
            return {"title": "T", "playing": True}

        m._read_session_async = _fake
        self.assertEqual(m._default_reader(), {"title": "T", "playing": True})
        self.assertIsNot(seen["thread"], threading.current_thread())

    def test_read_error_returns_none(self):
        async def _boom():
            raise OSError("winrt gone")

        m._read_session_async = _boom
        self.assertIsNone(m._default_reader())

    def test_hung_read_times_out_and_is_not_stacked(self):
        import threading
        release = threading.Event()
        calls = {"n": 0}

        async def _hang():
            calls["n"] += 1
            release.wait(5.0)   # blocks the worker's loop, not the caller
            return {"title": "late"}

        m._read_session_async = _hang
        m._READ_TIMEOUT_S = 0.05
        try:
            self.assertIsNone(m._default_reader())   # timed out: fail-open
            self.assertIsNone(m._default_reader())   # still in flight: no 2nd
            self.assertEqual(calls["n"], 1)
        finally:
            release.set()
            t = getattr(m, "_reader_state", [None])[0]
            if t is not None:
                t.join(2.0)

    def test_hung_read_is_logged_rate_limited(self):
        # 2026-10-01 review: a read hung past the budget made every caller
        # get None (not playing) with no trace in the log.
        import contextlib
        import io
        import threading
        release = threading.Event()

        async def _hang():
            release.wait(5.0)
            return {"title": "late"}

        logged_at = getattr(m, "_hung_logged_at", {})
        saved_logged = dict(logged_at)
        logged_at.clear()
        self.addCleanup(lambda: (logged_at.clear(),
                                 logged_at.update(saved_logged)))
        m._read_session_async = _hang
        m._READ_TIMEOUT_S = 0.05
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                self.assertIsNone(m._default_reader())   # ran out its budget
                self.assertIsNone(m._default_reader())   # reused, still hung
                self.assertIsNone(m._default_reader())   # rate-limited: quiet
                self.assertIsNone(m._default_reader())
            finally:
                release.set()
                t = m._reader_state[0]
                if t is not None:
                    t.join(2.0)
        lines = [ln for ln in out.getvalue().splitlines() if "[media]" in ln]
        self.assertEqual(sum("ran out its budget" in ln for ln in lines), 1,
                         lines)
        self.assertEqual(sum("still running" in ln for ln in lines), 1, lines)
        self.assertEqual(sum("returned after" in ln for ln in lines), 1, lines)
        self.assertEqual(len(lines), 3, lines)

    def test_a_read_within_budget_logs_nothing(self):
        import contextlib
        import io

        async def _fast():
            return {"title": "T", "playing": True}

        m._read_session_async = _fast
        m._READ_TIMEOUT_S = 3.0
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(m._default_reader()["title"], "T")
        self.assertNotIn("[media]", out.getvalue())

    def test_concurrent_callers_share_one_read(self):
        import threading
        release = threading.Event()
        calls = {"n": 0}

        async def _slow():
            calls["n"] += 1
            release.wait(2.0)
            return {"title": "shared"}

        m._read_session_async = _slow
        m._READ_TIMEOUT_S = 3.0
        got = []
        other = threading.Thread(target=lambda: got.append(m._default_reader()))
        other.start()
        for _ in range(200):          # until the first read is in flight
            if calls["n"]:
                break
            threading.Event().wait(0.01)
        threading.Timer(0.1, release.set).start()
        mine = m._default_reader()
        other.join(3.0)
        self.assertEqual(calls["n"], 1, "a second read was stacked")
        self.assertEqual(mine, {"title": "shared"})
        self.assertEqual(got, [{"title": "shared"}])
