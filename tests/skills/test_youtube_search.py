"""Logic tests for skills/youtube_search.py.

Resolves a search query to a canonical YouTube watch URL via yt-dlp. We never
spawn yt-dlp or open a browser:
  * subprocess.run is mocked to return canned CompletedProcess-likes,
  * webbrowser.open is mocked (asserted, never actually opens),
  * time.sleep is mocked so the post-open settle doesn't slow the test.

Covered: the PATH/`python -m` probe + its cache, URL extraction from stdout,
returncode / timeout / empty-output failure paths, the missing-dep hint, and
both graceful-fallback branches of the action (no yt-dlp, and yt-dlp found no
match) which still open the results page.
"""
from __future__ import annotations

import io
import subprocess
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests._skill_harness import load_skill_isolated

_WATCH = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _completed(stdout="", returncode=0):
    cp = mock.MagicMock()
    cp.stdout = stdout
    cp.returncode = returncode
    return cp


class YtdlpProbeTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("youtube_search")
        self.mod._YTDLP_CMD = None  # reset the probe cache each test

    def test_probe_prefers_path_binary(self):
        with mock.patch.object(self.mod.shutil, "which",
                               side_effect=lambda n: r"C:\bin\yt-dlp.exe"
                               if n == "yt-dlp" else None):
            cmd = self.mod._probe_ytdlp()
        self.assertEqual(cmd, [r"C:\bin\yt-dlp.exe"])

    def test_probe_falls_back_to_python_module(self):
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(returncode=0)):
            cmd = self.mod._probe_ytdlp()
        self.assertEqual(cmd[1:], ["-m", "yt_dlp"])  # [sys.executable, -m, yt_dlp]

    def test_probe_returns_empty_when_absent(self):
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(returncode=1)):
            self.assertEqual(self.mod._probe_ytdlp(), [])

    def test_probe_is_cached(self):
        # Once probed, a second call must not touch shutil.which again.
        self.mod._YTDLP_CMD = ["yt-dlp"]
        with mock.patch.object(self.mod.shutil, "which") as which:
            self.assertEqual(self.mod._probe_ytdlp(), ["yt-dlp"])
        which.assert_not_called()

    def test_probe_subprocess_exception_treated_as_absent(self):
        # The `import yt_dlp` confirmation subprocess raises (e.g. OSError on a
        # locked-down host) -> the broad except swallows it and the probe
        # reports unavailable.
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod.subprocess, "run",
                               side_effect=OSError("exec denied")):
            self.assertEqual(self.mod._probe_ytdlp(), [])


class FindDirectUrlTests(unittest.TestCase):
    def setUp(self):
        self.mod, _ = load_skill_isolated("youtube_search")
        self.mod._YTDLP_CMD = ["yt-dlp"]  # pretend yt-dlp is available

    def test_empty_query_returns_none(self):
        self.assertIsNone(self.mod.find_direct_url("   "))

    def test_no_ytdlp_returns_none(self):
        self.mod._YTDLP_CMD = []  # probed → unavailable
        self.assertIsNone(self.mod.find_direct_url("never gonna give you up"))

    def test_extracts_watch_url_from_stdout(self):
        with mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(stdout=_WATCH + "\n")):
            url = self.mod.find_direct_url("rick astley")
        self.assertEqual(url, _WATCH)

    def test_ignores_non_watch_lines(self):
        noisy = "WARNING: something\n" + _WATCH + "\nextra\n"
        with mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(stdout=noisy)):
            self.assertEqual(self.mod.find_direct_url("q"), _WATCH)

    def test_nonzero_returncode_returns_none(self):
        with mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(stdout=_WATCH, returncode=1)):
            self.assertIsNone(self.mod.find_direct_url("q"))

    def test_timeout_returns_none(self):
        with mock.patch.object(self.mod.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("yt-dlp", 10)):
            self.assertIsNone(self.mod.find_direct_url("q"))

    def test_generic_subprocess_exception_returns_none(self):
        # A non-timeout spawn failure (OSError) hits the broad `except
        # Exception` and degrades to None.
        with mock.patch.object(self.mod.subprocess, "run",
                               side_effect=OSError("spawn failed")):
            self.assertIsNone(self.mod.find_direct_url("q"))

    def test_empty_stdout_returns_none(self):
        with mock.patch.object(self.mod.subprocess, "run",
                               return_value=_completed(stdout="")):
            self.assertIsNone(self.mod.find_direct_url("q"))


class YoutubeSearchDirectActionTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("youtube_search")
        self.mod._YTDLP_CMD = ["yt-dlp"]
        # The real-window boundary is faked for every test here: no window
        # JARVIS opened is on record, and a close request would be recorded,
        # never posted (the v3.0.35 gate: the action reached a real Chrome
        # window through SetForegroundWindow).
        self.posted = []
        # The media session (2026-12-11, v3.0.36) is faked too: JARVIS's
        # previous player is paused through it and the new video noted.
        self.events = []
        for name, kw in (("_jarvis_youtube_hwnds", {"return_value": {}}),
                         ("_post_wm_close",
                          {"side_effect": lambda h: self.posted.append(h)}),
                         ("_pause_prior_media",
                          {"side_effect": lambda: self.events.append("pause")
                           or 0}),
                         ("_media_sessions", {"return_value": []}),
                         ("_note_started_video",
                          {"side_effect": lambda b: self.events.append(
                              "noted") or ""}),
                         ("_note_opened_tab",
                          {"side_effect": lambda u: self.events.append(
                              ("tab", u))})):
            p = mock.patch.object(self.mod, name, **kw)
            p.start()
            self.addCleanup(p.stop)

    def test_prior_media_paused_first_and_the_tab_recorded(self):
        # LIVE 119 (two players at once) and LIVE 132 ("close the youtube
        # tab" -> "no record").
        with mock.patch.object(self.mod, "find_direct_url", return_value=_WATCH), \
             mock.patch.object(self.mod.webbrowser, "open",
                               side_effect=lambda u: self.events.append("open")), \
             mock.patch.object(self.mod.time, "sleep"):
            self.actions["youtube_search_direct"]("rick astley")
        self.assertEqual(self.events,
                         ["pause", "open", ("tab", _WATCH), "noted"])

    def test_nothing_on_record_closes_nothing(self):
        with mock.patch.object(self.mod, "find_direct_url", return_value=_WATCH), \
             mock.patch.object(self.mod.webbrowser, "open"), \
             mock.patch.object(self.mod.time, "sleep"):
            self.actions["youtube_search_direct"]("rick astley")
        self.assertEqual(self.posted, [])

    def test_the_old_window_is_closed_before_the_new_video_opens(self):
        # Paused first, then WM_CLOSE (no "Leave site?"), then the open.
        with mock.patch.object(self.mod, "_close_prior_youtube_windows",
                               side_effect=lambda: self.events.append(
                                   "close")), \
             mock.patch.object(self.mod, "find_direct_url", return_value=_WATCH), \
             mock.patch.object(self.mod.webbrowser, "open",
                               side_effect=lambda u: self.events.append(
                                   "open")), \
             mock.patch.object(self.mod.time, "sleep"):
            self.actions["youtube_search_direct"]("rick astley")
        self.assertEqual(self.events[:3], ["pause", "close", "open"])

    def test_no_query(self):
        self.assertIn("no query", self.actions["youtube_search_direct"]("").lower())

    def test_happy_path_opens_resolved_url(self):
        with mock.patch.object(self.mod, "find_direct_url", return_value=_WATCH), \
             mock.patch.object(self.mod.webbrowser, "open") as wopen, \
             mock.patch.object(self.mod.time, "sleep"):
            out = self.actions["youtube_search_direct"]("rick astley")
        wopen.assert_called_once_with(_WATCH)
        self.assertIn(_WATCH, out)
        self.assertIn("playing", out)

    def test_no_ytdlp_falls_back_to_results_page(self):
        self.mod._YTDLP_CMD = []  # unavailable
        with mock.patch.object(self.mod.webbrowser, "open") as wopen:
            out = self.actions["youtube_search_direct"]("lofi beats")
        # Opens the SERP with the url-encoded query as a graceful fallback.
        self.assertIn("results page", out)
        opened = wopen.call_args[0][0]
        self.assertIn("results?search_query=lofi", opened)
        self.assertIn("yt-dlp is not installed", out)

    def test_no_match_falls_back_to_results_page(self):
        with mock.patch.object(self.mod, "find_direct_url", return_value=None), \
             mock.patch.object(self.mod.webbrowser, "open") as wopen:
            out = self.actions["youtube_search_direct"]("zzz nonexistent zzz")
        self.assertIn("couldn't find a direct match", out)
        self.assertIn("results?search_query=", wopen.call_args[0][0])

    def test_browser_open_failure_is_reported(self):
        with mock.patch.object(self.mod, "find_direct_url", return_value=_WATCH), \
             mock.patch.object(self.mod.webbrowser, "open",
                               side_effect=RuntimeError("no browser")), \
             mock.patch.object(self.mod.time, "sleep"):
            out = self.actions["youtube_search_direct"]("q")
        self.assertIn("couldn't open the browser", out)
        self.assertIn(_WATCH, out)

    def test_no_ytdlp_fallback_swallows_browser_error(self):
        # yt-dlp absent AND the results-page open() raises -> the except swallows
        # it and the install-hint message is still returned.
        self.mod._YTDLP_CMD = []
        with mock.patch.object(self.mod.webbrowser, "open",
                               side_effect=RuntimeError("no browser")):
            out = self.actions["youtube_search_direct"]("lofi beats")
        self.assertIn("yt-dlp is not installed", out)
        self.assertIn("results page", out)

    def test_no_match_fallback_swallows_browser_error(self):
        # yt-dlp found no match AND the results-page open() raises -> swallowed;
        # the "couldn't find a direct match" message is still returned.
        with mock.patch.object(self.mod, "find_direct_url", return_value=None), \
             mock.patch.object(self.mod.webbrowser, "open",
                               side_effect=RuntimeError("no browser")):
            out = self.actions["youtube_search_direct"]("zzz nope zzz")
        self.assertIn("couldn't find a direct match", out)


class _FakeDesk:
    """The real-window boundary of _close_prior_youtube_windows: which
    handles exist, their titles, and what WM_CLOSE does to them."""

    def __init__(self, titles, closes=True, post_ok=True):
        self.titles = dict(titles)          # hwnd -> title (present = exists)
        self.closes = closes                # WM_CLOSE really closes it
        self.post_ok = post_ok
        self.posted = []
        self.exists_calls = 0

    def exists(self, hwnd):
        self.exists_calls += 1
        return hwnd in self.titles

    def title(self, hwnd):
        return self.titles.get(hwnd, "")

    def post(self, hwnd):
        self.posted.append(hwnd)
        if self.post_ok and self.closes:
            self.titles.pop(hwnd, None)
        return self.post_ok


class CloseOwnYoutubeWindowTests(unittest.TestCase):
    """_close_prior_youtube_windows (2026-12-11): only the window JARVIS
    himself opened (its recorded handle), by a posted WM_CLOSE, never with
    focus or keys, and counted only once it is gone."""

    JARVIS = 0x2001
    OWNER = 0x3001

    def setUp(self):
        self.mod, _actions = load_skill_isolated("youtube_search")
        self.forgot = []
        p = mock.patch.object(self.mod, "_forget_jarvis_hwnd",
                              side_effect=lambda k, h: self.forgot.append((k, h)))
        p.start()
        self.addCleanup(p.stop)
        # Anything that could focus a window or press a key: a call on one of
        # these is the bug.
        self.gw = mock.Mock(name="pygetwindow")
        self.pag = mock.Mock(name="pyautogui")
        p = mock.patch.dict(sys.modules, {"pygetwindow": self.gw,
                                          "pyautogui": self.pag})
        p.start()
        self.addCleanup(p.stop)

    def run_close(self, desk, record):
        with mock.patch.object(self.mod, "_jarvis_youtube_hwnds",
                               return_value=dict(record)), \
             mock.patch.object(self.mod, "_window_exists", side_effect=desk.exists), \
             mock.patch.object(self.mod, "_window_title", side_effect=desk.title), \
             mock.patch.object(self.mod, "_post_wm_close", side_effect=desk.post), \
             mock.patch.object(self.mod.time, "sleep") as slept:
            n = self.mod._close_prior_youtube_windows()
        return n, slept

    def assert_no_focus_or_keys(self):
        self.assertEqual(self.gw.mock_calls, [])
        self.assertEqual(self.pag.mock_calls, [])

    def test_the_recorded_window_is_closed_by_handle_and_confirmed(self):
        desk = _FakeDesk({self.JARVIS: "Loud Song - YouTube - Google Chrome",
                          self.OWNER: "Other Song - YouTube - Google Chrome"})
        n, _slept = self.run_close(desk, {"youtube": self.JARVIS})
        self.assertEqual(n, 1)
        self.assertEqual(desk.posted, [self.JARVIS])      # never the owner's
        self.assertIn(self.OWNER, desk.titles)
        self.assertEqual(self.forgot, [("youtube", self.JARVIS)])
        self.assert_no_focus_or_keys()

    def test_no_recorded_window_closes_nothing(self):
        # An owner's window titled YouTube is not JARVIS's to close.
        desk = _FakeDesk({self.OWNER: "Other Song - YouTube - Google Chrome"})
        n, _slept = self.run_close(desk, {})
        self.assertEqual(n, 0)
        self.assertEqual(desk.posted, [])
        self.assert_no_focus_or_keys()

    def test_a_window_that_stays_open_is_not_reported_closed(self):
        desk = _FakeDesk({self.JARVIS: "Loud Song - YouTube - Google Chrome"},
                         closes=False)
        out = io.StringIO()
        with redirect_stdout(out):
            n, slept = self.run_close(desk, {"youtube": self.JARVIS})
        self.assertEqual(n, 0)
        self.assertEqual(desk.posted, [self.JARVIS])
        self.assertEqual(self.forgot, [])                 # still on record
        self.assertIn("still open", out.getvalue())
        self.assertNotIn("confirmed gone", out.getvalue())
        # The wait is bounded: _CLOSE_VERIFY_S / _CLOSE_POLL_S polls.
        polls = round(self.mod._CLOSE_VERIFY_S / self.mod._CLOSE_POLL_S)
        self.assertEqual(slept.call_count, polls)
        self.assert_no_focus_or_keys()

    def test_a_recorded_handle_no_longer_on_youtube_is_left_alone(self):
        # He navigated JARVIS's window to his own page, or the handle was
        # reused by another window.
        desk = _FakeDesk({self.JARVIS: "Billing - Google Chrome"})
        n, _slept = self.run_close(desk, {"youtube": self.JARVIS})
        self.assertEqual(n, 0)
        self.assertEqual(desk.posted, [])
        self.assert_no_focus_or_keys()

    def test_a_non_browser_window_is_left_alone(self):
        desk = _FakeDesk({self.JARVIS: "youtube notes.txt - Notepad"})
        n, _slept = self.run_close(desk, {"youtube": self.JARVIS})
        self.assertEqual((n, desk.posted), (0, []))

    def test_a_recorded_window_already_gone_is_forgotten(self):
        desk = _FakeDesk({})
        n, _slept = self.run_close(desk, {"youtube_music": self.JARVIS})
        self.assertEqual(n, 0)
        self.assertEqual(desk.posted, [])
        self.assertEqual(self.forgot, [("youtube_music", self.JARVIS)])

    def test_a_failed_post_closes_nothing(self):
        desk = _FakeDesk({self.JARVIS: "Loud Song - YouTube - Google Chrome"},
                         post_ok=False)
        with redirect_stdout(io.StringIO()):
            n, _slept = self.run_close(desk, {"youtube": self.JARVIS})
        self.assertEqual(n, 0)
        self.assertEqual(self.forgot, [])

    def test_a_boundary_error_never_raises(self):
        with mock.patch.object(self.mod, "_jarvis_youtube_hwnds",
                               side_effect=RuntimeError("boom")):
            self.assertEqual(self.mod._close_prior_youtube_windows(), 0)


class WindowBoundaryCallTests(unittest.TestCase):
    """The three real-window calls against a FAKE user32 (the module's
    _user32 seam is patched, so nothing reaches a real window): two reads,
    and one posted WM_CLOSE aimed at exactly the handle - never a focus or
    input call."""

    HWND = 0x2001

    def setUp(self):
        self.mod, _actions = load_skill_isolated("youtube_search")
        self.user32 = mock.Mock(name="user32")
        self.user32.IsWindow.return_value = 1
        self.user32.PostMessageW.return_value = 1

        def _text(_hwnd, buf, _n):
            buf.value = "Loud Song - YouTube - Google Chrome"
            return len(buf.value)
        self.user32.GetWindowTextW.side_effect = _text
        p = mock.patch.object(self.mod, "_user32", return_value=self.user32)
        self.windll = p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def _val(arg):
        return getattr(arg, "value", arg)

    def test_post_wm_close_posts_exactly_wm_close_to_the_handle(self):
        self.assertTrue(self.mod._post_wm_close(self.HWND))
        (args, _kw), = self.user32.PostMessageW.call_args_list
        self.assertEqual([self._val(a) for a in args],
                         [self.HWND, 0x0010, 0, 0])
        called = {c[0].split(".")[0] for c in self.user32.mock_calls}
        self.assertEqual(called, {"PostMessageW"})

    def test_a_refused_post_is_reported_as_not_sent(self):
        self.user32.PostMessageW.return_value = 0
        self.assertFalse(self.mod._post_wm_close(self.HWND))

    def test_the_reads_use_the_handle_and_change_nothing(self):
        self.assertTrue(self.mod._window_exists(self.HWND))
        self.assertEqual(self.mod._window_title(self.HWND),
                         "Loud Song - YouTube - Google Chrome")
        self.assertEqual(self._val(self.user32.IsWindow.call_args[0][0]),
                         self.HWND)
        self.assertEqual(self._val(self.user32.GetWindowTextW.call_args[0][0]),
                         self.HWND)
        self.user32.PostMessageW.assert_not_called()

    def test_no_user32_reads_as_gone_and_posts_nothing(self):
        self.windll.side_effect = OSError("no user32 here")
        self.assertFalse(self.mod._window_exists(self.HWND))
        self.assertEqual(self.mod._window_title(self.HWND), "")
        self.assertFalse(self.mod._post_wm_close(self.HWND))


class JarvisWindowRecordTests(unittest.TestCase):
    """_jarvis_youtube_hwnds / _forget_jarvis_hwnd read and trim the
    monolith's _JARVIS_MEDIA_WINDOW_HWND (a fake module here)."""

    def setUp(self):
        self.mod, _actions = load_skill_isolated("youtube_search")
        self.reg = {"youtube": 11, "youtube_music": 22, "netflix": 33}
        fake = types.SimpleNamespace(_JARVIS_MEDIA_WINDOW_HWND=self.reg)
        p = mock.patch.dict(sys.modules, {"bobert_companion": fake})
        p.start()
        self.addCleanup(p.stop)

    def test_only_the_youtube_services_are_read(self):
        self.assertEqual(self.mod._jarvis_youtube_hwnds(),
                         {"youtube": 11, "youtube_music": 22})

    def test_forget_drops_only_the_handle_still_on_record(self):
        self.mod._forget_jarvis_hwnd("youtube", 99)       # replaced since
        self.assertEqual(self.reg["youtube"], 11)
        self.mod._forget_jarvis_hwnd("youtube", 11)
        self.assertNotIn("youtube", self.reg)
        self.assertEqual(self.reg["netflix"], 33)

    def test_no_monolith_means_no_record(self):
        with mock.patch.dict(sys.modules, {"bobert_companion": None}):
            self.assertEqual(self.mod._jarvis_youtube_hwnds(), {})


class NoFocusSourceTests(unittest.TestCase):
    """The owner's rule (2026-12-11), pinned in the source: the skill never
    focuses a window or sends a key or mouse event to manage one."""

    FORBIDDEN_CALLS = {"activate", "SetForegroundWindow", "BringWindowToTop",
                       "SwitchToThisWindow", "hotkey", "press", "typewrite",
                       "keybd_event", "SendInput", "mouse_event", "click",
                       "close"}               # pygetwindow's close(): by title
    FORBIDDEN_IMPORTS = {"pyautogui", "pygetwindow", "keyboard", "pynput"}

    def test_no_focus_or_input_calls(self):
        import ast
        import os
        root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        with open(os.path.join(root, "skills", "youtube_search.py"),
                  encoding="utf-8") as f:
            tree = ast.parse(f.read())
        called, imported = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                called.add(fn.attr if isinstance(fn, ast.Attribute)
                           else getattr(fn, "id", ""))
            elif isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertEqual(sorted(called & self.FORBIDDEN_CALLS), [])
        self.assertEqual(sorted(imported & self.FORBIDDEN_IMPORTS), [])


if __name__ == "__main__":
    unittest.main()
