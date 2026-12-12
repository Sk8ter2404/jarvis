"""
YouTube search-to-direct-URL resolver (skills/youtube_search.py).

Uses yt-dlp under the hood to resolve a search query straight to a
`https://www.youtube.com/watch?v=...` URL without scraping a Google SERP
or having JARVIS vision-click the first result.

Why this exists:
  The legacy `_act_youtube` action opens the YouTube search-results page and
  relies on vision to figure out where the user wanted to go. The
  vision-based `youtube_play` pipeline does the same thing more aggressively
  (it actually clicks the first result and presses play). Both fail badly
  on flaky vision or unusual layouts and tend to fall into "see_screen →
  guess" loops. This skill short-circuits the lookup by asking yt-dlp for
  the canonical video URL, then opens it directly in the default browser.

Actions added:
  youtube_search_direct, <query>
      Resolve <query> to the first matching YouTube watch URL and open it
      in the default browser. Returns either the URL string or a friendly
      install/troubleshooting hint.

Module-level helper:
  find_direct_url(query) -> str | None
      Same resolution logic without opening a browser. Used by
      bobert_companion._extract_youtube_url_from_search() so the
      web_search video-intent shortcut benefits from the same fast path.
      Returns None on any failure so callers can fall back cleanly.

yt-dlp lookup:
  We prefer the `yt-dlp` executable on PATH, then fall back to
  `python -m yt_dlp`. Either form accepts the `ytsearch1:<query>` URL
  scheme to mean "first YouTube search hit" and `--print` to emit a
  single line containing only the resolved URL. No video download.

Optional dep:
  yt-dlp must be installed (pip install yt-dlp) OR a `yt-dlp` binary must
  be on PATH. The skill registers cleanly without it; the action returns a
  one-line install hint and the helper returns None.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
import webbrowser

# Single-call budget. yt-dlp's search backend usually answers in under 3 s
# on a warm connection; 10 s is generous but still short enough that a
# failing lookup doesn't strand the voice loop.
_YTDLP_TIMEOUT_S = 10.0

# Cache the resolved invocation so we don't re-probe PATH / `python -m
# yt_dlp` on every call. None means "not probed yet"; an empty list means
# "probed and not available".
_YTDLP_CMD: list[str] | None = None


def _probe_ytdlp() -> list[str]:
    """Return the argv prefix to invoke yt-dlp, or [] if it can't be found.

    Tries the `yt-dlp` binary on PATH first (fastest startup), then falls
    back to `python -m yt_dlp` so a pure `pip install yt-dlp` works even
    when the user hasn't restarted their shell to refresh PATH.
    """
    global _YTDLP_CMD
    if _YTDLP_CMD is not None:
        return _YTDLP_CMD

    exe = shutil.which("yt-dlp") or shutil.which("yt-dlp.exe")
    if exe:
        _YTDLP_CMD = [exe]
        return _YTDLP_CMD

    # Fall back to the Python module form. Confirm the import is available
    # before claiming success — otherwise the subprocess call would emit a
    # ModuleNotFoundError every time and we'd never reach the friendlier
    # install hint.
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import yt_dlp"],
            capture_output=True,
            timeout=5.0,
        )
        if probe.returncode == 0:
            _YTDLP_CMD = [sys.executable, "-m", "yt_dlp"]
            return _YTDLP_CMD
    except Exception:
        pass

    _YTDLP_CMD = []
    return _YTDLP_CMD


def _missing_dep_hint() -> str:
    return ("yt-dlp is not installed, sir — pip install yt-dlp (or put the "
            "yt-dlp binary on PATH) to enable direct YouTube search.")


def find_direct_url(query: str) -> str | None:
    """Resolve `query` to a YouTube watch URL via yt-dlp.

    Returns the watch URL string on success, or None if yt-dlp isn't
    available, the search returned no hits, or the subprocess errored /
    timed out. Never raises — callers chain this with a SERP fallback.
    """
    query = (query or "").strip()
    if not query:
        return None

    cmd = _probe_ytdlp()
    if not cmd:
        return None

    # ytsearch1:<query> → first matching video.
    # --print emits one line per item; the format string yields only the
    #     watch URL so we don't have to parse JSON.
    # --skip-download / -s keep the subprocess from grabbing any media.
    # --no-warnings keeps stderr clean enough that we can log it on failure.
    argv = [
        *cmd,
        "--print", "https://www.youtube.com/watch?v=%(id)s",
        "--no-playlist",
        "--skip-download",
        "--no-warnings",
        "--quiet",
        f"ytsearch1:{query}",
    ]

    try:
        # Hide a console window on Windows so headless boots don't flash a
        # black flicker for every lookup.
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=_YTDLP_TIMEOUT_S,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None

    if proc.returncode != 0:
        return None

    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("https://www.youtube.com/watch?v="):
            return line
    return None


_BROWSER_MARKERS = ("chrome", "edge", "firefox", "brave", "opera")
# The monolith's media services whose dedicated window holds a YouTube video
# (bobert_companion._JARVIS_MEDIA_WINDOW_HWND keys).
_YOUTUBE_SERVICE_KEYS = ("youtube", "youtube_music")
_WM_CLOSE = 0x0010
# How long a posted WM_CLOSE gets to take the window away before it is called
# not closed, and how often that is checked.
_CLOSE_VERIFY_S = 2.0
_CLOSE_POLL_S = 0.1


# ── the real-window boundary (each one patched in tests) ───────────────────
def _jarvis_youtube_hwnds() -> dict:
    """{service key: window handle} of the YouTube windows JARVIS HIMSELF
    opened and recorded (bobert_companion._JARVIS_MEDIA_WINDOW_HWND), or {}
    when the monolith is not loaded. Never raises."""
    try:
        bc = sys.modules.get("bobert_companion")
        reg = getattr(bc, "_JARVIS_MEDIA_WINDOW_HWND", None)
        if not isinstance(reg, dict):
            return {}
        return {k: reg[k] for k in _YOUTUBE_SERVICE_KEYS
                if isinstance(reg.get(k), int) and reg.get(k)}
    except Exception:
        return {}


def _forget_jarvis_hwnd(key: str, hwnd: int) -> None:
    """Drop ``key`` from the monolith's window record, only while it still
    names ``hwnd`` (a later open may have replaced it). Never raises."""
    try:
        bc = sys.modules.get("bobert_companion")
        reg = getattr(bc, "_JARVIS_MEDIA_WINDOW_HWND", None)
        if isinstance(reg, dict) and reg.get(key) == hwnd:
            reg.pop(key, None)
    except Exception:
        pass


def _user32():
    """The real user32 - the one handle on the owner's windows below (tests
    patch this with a fake). Raises where there is none (not Windows)."""
    import ctypes
    return ctypes.WinDLL("user32")


def _hwnd_arg(hwnd: int):
    """``hwnd`` as a pointer-sized HWND (wintypes.HWND is a c_void_p): a bare
    Python int is passed to a foreign function as a 32-bit C int."""
    import ctypes
    return ctypes.c_void_p(int(hwnd))


def _window_title(hwnd: int) -> str:
    """The window's title ("" when unreadable / gone). Reads only."""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(512)
        _user32().GetWindowTextW(_hwnd_arg(hwnd), buf, 512)
        return buf.value or ""
    except Exception:
        return ""


def _window_exists(hwnd: int) -> bool:
    """True while ``hwnd`` is still a window. Reads only."""
    try:
        return bool(_user32().IsWindow(_hwnd_arg(hwnd)))
    except Exception:
        return False


def _post_wm_close(hwnd: int) -> bool:
    """Post WM_CLOSE to exactly ``hwnd`` - the window's X button, never a
    kill. PostMessage does not activate, raise or focus the window, and no
    key or mouse input is sent. True when the message was queued."""
    try:
        import ctypes
        # UINT msg, WPARAM (pointer-sized unsigned), LPARAM (pointer-sized
        # signed) - the ctypes.wintypes shapes, without importing wintypes.
        return bool(_user32().PostMessageW(
            _hwnd_arg(hwnd), ctypes.c_uint(_WM_CLOSE), ctypes.c_size_t(0),
            ctypes.c_ssize_t(0)))
    except Exception:
        return False


def _close_prior_youtube_windows() -> int:
    """Best-effort: close the YouTube window JARVIS HIMSELF opened for the
    last video, so a new one does not play over it. Returns how many windows
    were closed AND confirmed gone. Never raises.

    NO FOCUS, NO KEYS, NOTHING OF HIS (2026-12-11, the owner's rule: JARVIS
    never steals focus or drives the mouse / keyboard to manage windows).
    This used to activate() every browser window whose title said YouTube
    (SetForegroundWindow) and press Ctrl+W into it - the input guard caught
    it in the v3.0.35 gate, aimed at a real Chrome window on the desk.

    Never a window merely titled YouTube (2026-07-14 audit, user data lost):
    a browser window's TITLE is its ACTIVE TAB's, so WM_CLOSE to "a YouTube
    window" closed the owner's whole 12-tab Chrome window. Only the handle
    the monolith recorded for the window IT opened (_JARVIS_MEDIA_WINDOW_HWND,
    the same rule _close_browser_windows_matching's safe mode keeps) is
    closed, and only while that window is still a browser window showing
    YouTube (a reused handle, or a window he took over and navigated away,
    is left alone). WM_CLOSE is posted to that handle - nothing is brought to
    the front - and it counts only once the window is gone; one still there
    after _CLOSE_VERIFY_S is reported and left. With no recorded window,
    nothing is closed: the video opens beside the old one, which is far
    cheaper than his tabs or his focus."""
    closed = 0
    try:
        targets = _jarvis_youtube_hwnds()
    except Exception:
        return 0
    for key, hwnd in targets.items():
        try:
            if not _window_exists(hwnd):
                _forget_jarvis_hwnd(key, hwnd)
                continue
            t = (_window_title(hwnd) or "").lower()
            if "youtube" not in t or not any(b in t for b in _BROWSER_MARKERS):
                continue
            if not _post_wm_close(hwnd):
                print(f"  [youtube-direct] could not ask JARVIS's {key} "
                      f"window to close; left it open", flush=True)
                continue
            gone = not _window_exists(hwnd)
            for _ in range(max(1, int(round(_CLOSE_VERIFY_S / _CLOSE_POLL_S)))):
                if gone:
                    break
                time.sleep(_CLOSE_POLL_S)
                gone = not _window_exists(hwnd)
            if gone:
                _forget_jarvis_hwnd(key, hwnd)
                closed += 1
                print(f"  [youtube-direct] closed JARVIS's previous {key} "
                      f"window (confirmed gone)", flush=True)
            else:
                print(f"  [youtube-direct] JARVIS's previous {key} window "
                      f"is still open {_CLOSE_VERIFY_S:.0f}s after the "
                      f"close request; left it", flush=True)
        except Exception:
            continue
    return closed


# ── JARVIS's own media, through the media session (2026-12-11) ────────────
# LIVE 119: a video this action opened (through webbrowser.open: a TAB in
# his window, no handle to record) kept auto-playing under every later song.
# Before a new one starts, the media JARVIS himself started is PAUSED
# through the media session (SMTC: no window, no focus, no key, and nothing
# for a page to raise "Leave site?" about); after the open, the video now
# playing is remembered as JARVIS's, and the tab is noted in the opened
# ledger so "close the youtube tab" gets an honest answer (LIVE 132).

def _pause_prior_media() -> int:
    """Pause the player JARVIS started last (media session). Never raises."""
    try:
        from core.media_now_playing import pause_jarvis_media
        return int(pause_jarvis_media() or 0)
    except Exception:
        return 0


def _media_sessions() -> list:
    """The media sessions now (for telling the new video apart). [] when
    unreadable. Never raises."""
    try:
        from core.media_now_playing import session_op
        return list(session_op("list") or [])
    except Exception:
        return []


def _note_started_video(before) -> str:
    """Remember the video that started playing since ``before`` (the session
    list taken before the open) as JARVIS's media. Its title, or ''."""
    try:
        from core.media_now_playing import confirm_playing, note_started_media
        sess = confirm_playing("", before=before, wait_s=0.0)
        title = (sess or {}).get("title") or ""
        if title:
            note_started_media(title)
        return title
    except Exception:
        return ""


def _note_opened_tab(url: str) -> None:
    """Record the tab JARVIS opened (core.opened_ledger, by url). Never
    raises."""
    try:
        from core import opened_ledger
        opened_ledger.note_opened("youtube_search_direct", url, hwnd=None,
                                  kind="tab", title="")
    except Exception:
        pass


def youtube_search_direct(query: str) -> str:
    """Action: resolve `query` to a YouTube watch URL and open it.

    Falls back to the YouTube results page (no auto-click) when yt-dlp
    isn't installed or returns no hits — that path is still better than
    nothing because the user can pick a result manually instead of being
    stuck in a vision retry loop.
    """
    query = (query or "").strip()
    if not query:
        return "no query given, sir"

    # Don't play over the last video: pause JARVIS's previous player through
    # the media session FIRST (a paused page has nothing to ask "Leave
    # site?" about), then close the YouTube window JARVIS himself opened for
    # it (by its recorded handle, never by title, never with focus or keys)
    # before opening this one.
    _pause_prior_media()
    _close_prior_youtube_windows()

    cmd = _probe_ytdlp()
    if not cmd:
        # Open the search results page as a graceful fallback so the user
        # at least lands somewhere useful.
        import urllib.parse
        url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
        try:
            webbrowser.open(url)
        except Exception:
            pass
        return (
            f"{_missing_dep_hint()} Opened the YouTube results page for "
            f"'{query}' instead."
        )

    url = find_direct_url(query)
    if not url:
        # Fall back to the search-results page so the user isn't stranded.
        import urllib.parse
        results = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
        try:
            webbrowser.open(results)
        except Exception:
            pass
        return (
            f"yt-dlp couldn't find a direct match for '{query}', sir — "
            f"opened the YouTube results page instead."
        )

    before = _media_sessions()
    try:
        webbrowser.open(url)
    except Exception as e:
        return f"resolved {url} but couldn't open the browser: {e}"
    _note_opened_tab(url)

    # Brief settle so any follow-up see_screen captures the player and not
    # a blank tab. Mirrors the timing used by _act_web_search / _act_youtube.
    time.sleep(3.0)
    _note_started_video(before)
    # State only what actually happened — this fast-path deliberately does NO
    # playback verification (that's youtube_play's job), so it must not assert
    # the video is playing or that nothing more is needed; that phrasing
    # suppressed the user's correction when the video was unavailable /
    # age-gated / region-blocked. 2026-07-14 bug-hunt.
    return (f"opened {url} on YouTube (resolved via yt-dlp for '{query}') — "
            f"it should start playing now, sir.")


def register(actions: dict) -> None:
    """Register the action with bobert_companion's dispatcher."""
    actions["youtube_search_direct"] = youtube_search_direct
    # Common phrasing aliases so the LLM has a few names to land on.
    actions["youtube_direct"]        = youtube_search_direct
    actions["yt_direct"]             = youtube_search_direct
