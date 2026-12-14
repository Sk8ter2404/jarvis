"""core/media_uia.py - play music and video by NAME through Windows UI
Automation: no mouse, no keys, no focus, no vision (v3.0.38, 2026-12-13).

WHY THIS EXISTS
===============
Live 2026-12-13 (v3.0.37) the Apple Music web player was driven by vision
clicks: one landed on a result's "..." menu (Pin Song / Delete From Library /
Add to Playlist ...), one landed above the song, and a vision "YES playing"
was taken as proof while Chrome made no sound. The same pages expose every
control to UI Automation by name: "Play <Title> by <Artist>", the sidebar's
one button per library playlist, YouTube Music's "Play <Title> - <Artist>".
An InvokePattern.Invoke on one of them plays exactly that and never moves
the cursor. Round 2 live retest (2026-12-14, measured): in a page that is
HIDDEN (minimized) and has not played yet, Chrome holds the media back - the
Invoke returns OK, nothing plays, and the press fires later when the window
is shown; once the page is visible (shown without activation) it plays, and
an Invoke can move the foreground to Chrome. The caller shows the window
without activation for the press and minimizes it after the media session
confirms (the monolith's _music_show_player).

Rules:
  * every real UIA call goes through core.uia_host.call (one thread, bounded
    waits); element pointers never leave that thread - jobs return plain
    (control type, name) pairs and an invoke re-finds its element by exact
    name inside one job;
  * searches start at the page's web Document, never the window root, so
    the browser's own buttons ("Back", "Reload", "Mute tab", extensions) are
    out of reach;
  * a window that was opened and minimized before it was ever shown exposes
    no web Document: show it once WITHOUT activation (show_no_activate,
    SW_SHOWNOACTIVATE) and poll (wait_for: the caller's loop, never a sleep
    inside a host job);
  * nothing is invoked unless its name passes the ALLOW-LIST of play /
    shuffle / transport shapes (or is a name a picker chose from this very
    page: a sidebar playlist, a YouTube result link) AND fails the DENY-LIST
    (delete, add to, share, pin, favorite, "Play Next" ...) - checked before
    the job and again on the element's live name inside it;
  * the pickers and the playlist matcher are pure functions over name lists;
  * whether music PLAYS is never decided here: the caller confirms through
    the Windows media session (core.media_now_playing).

Kill switch: core.config.MUSIC_UIA_ENABLED (default True) - False sends every
music / video play back to the older keyboard / vision strategies. The global
SCREEN_UIA_ENABLED switch (core.uia_host.switched_off) stops it too.

Stdlib + core.uia_host only (never imports the monolith). Never raises at the
public API.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import time
import unicodedata
from typing import NamedTuple, Optional

from core import uia_host

__all__ = [
    "enabled", "ready", "Read", "read", "wait_for", "show_no_activate",
    "invoke", "is_allowed", "is_denied", "apple_sidebar_playlists",
    "apple_grid_playlists", "apple_grid_play_button", "apple_grid_link",
    "library_playlists", "wait_library", "scroll_page",
    "pick_apple_track", "pick_apple_collection_play", "pick_apple_search",
    "pick_ytm_track", "pick_youtube_result", "youtube_result_title",
    "PlaylistMatch", "match_playlist", "save_playlist_cache",
    "load_playlist_cache", "playlist_cache_path",
    "APPLE_PLAY", "APPLE_SHUFFLE", "YT_PLAY", "YT_PAUSE",
    "YTM_PLAY", "YTM_PAUSE",
    "press_default", "apple_grid_link_url", "save_playlist_links",
    "load_playlist_links", "forget_playlist_link",
    "is_playlist_url", "apple_bar_state", "apple_player_state",
]

# ── UIA ids (the same values core.screen_text uses) ─────────────────────────
P_CTYPE, P_NAME = 30003, 30005
P_AUTOMATION_ID, P_CLASS = 30011, 30012
PAT_INVOKE = 10000
PAT_SCROLL = 10004
# LegacyIAccessible (round 2, 2026-12-14): the sidebar's playlist links have
# no InvokePattern - their accessible default action ("Press") is the only
# way to follow one without the mouse (see press_default).
PAT_LEGACY = 10018
# TogglePattern (round 3, 2026-12-14, probed live on JARVIS's own window):
# the sidebar's playlist links also expose Toggle, and Toggle() is what
# NAVIGATES - DoDefaultAction was a silent no-op on a window shown without
# activation (and a COMError on a minimized one); Toggle() opened the
# playlist's page in 0.8-2.0 s, minimized or shown.
PAT_TOGGLE = 10015
P_VALUE = 30045                     # ValuePattern.Value (a link's URL)
SCROLL_NO_CHANGE = -1.0
TS_DESCENDANTS = 4
CT_BUTTON, CT_HYPERLINK, CT_LISTITEM, CT_DOCUMENT = 50000, 50005, 50007, 50030
_KIND_IDS = {"Button": CT_BUTTON, "Hyperlink": CT_HYPERLINK,
             "ListItem": CT_LISTITEM}
_ID_KINDS = {v: k for k, v in _KIND_IDS.items()}
DEFAULT_KINDS = ("Button", "Hyperlink")

SW_SHOWNOACTIVATE = 4
# Bounded waits (the live page answered in ~0.8 s after a show, one cached
# read of 400-900 elements took ~170 ms).
WAIT_S = 6.0
POLL_S = 0.3
LIST_TIMEOUT_S = 1.5
INVOKE_TIMEOUT_S = 2.5
UIA_READY_WAIT_S = 2.5

# Names measured live 2026-12-13 (MUSIC_UIA_BRIEF_20261213).
APPLE_PLAY = "Play"                  # a collection's / song page's main play
APPLE_SHUFFLE = "Shuffle"
APPLE_ALL_PLAYLISTS = "All Playlists"
APPLE_PLAYER_BAR = frozenset({
    "MediaComponents.Playback.Shuffle", "PLAY", "PAUSE", "PREVIOUS", "NEXT",
    "MediaComponents.Playback.Repeat", "Mute"})
# Where the sidebar's playlists END, by name - the fallback when a read has
# no class names (v3.0.38 live retest 2026-12-14, measured on the All
# Playlists page): after the last playlist come "Open in Music", an account
# menu button, then the player bar, which now starts with a plain "Shuffle"
# (Value pattern only - no Invoke) and has a renamed repeat button. Before
# the library loads, "All Playlists" is followed by those at once: the old
# stop set (the "MediaComponents..." names, gone) read "Open in Music", the
# account button and "Shuffle" as three playlists, and the cache was
# overwritten with them.
APPLE_SIDEBAR_END = APPLE_PLAYER_BAR | frozenset({
    "Open in Music", "Shuffle", "Repeat"})
# Class names measured live (2026-12-14): the sidebar's links, a grid
# tile's play button and its link (the tile Hyperlink reads "<name>" or
# "<name>, <subtitle>"); the All Playlists grid scrolls in the element with
# automation id "scrollable-page-override" (virtualised rows).
APPLE_NAV_CLASS = "navigation-item__link"
APPLE_TILE_PLAY_CLASS = "play-button"
APPLE_TILE_LINK_CLASS = "product-lockup__link"
APPLE_GRID_SCROLLER_ID = "scrollable-page-override"
# Round 2 (2026-12-14, probed): other Apple pages scroll in
# "scrollable-page" - tried when the override id is not there.
APPLE_GRID_SCROLLER_IDS = (APPLE_GRID_SCROLLER_ID, "scrollable-page")
# Round 3 (2026-12-14, probed live on JARVIS's own window): the player bar's
# play / pause button carries its state in its class, and the "LCD" shows
# what plays as fragment Buttons (artist, album). A playlist's tab title
# never names the track ("<Playlist> - Playlist - Apple Music" / "Apple
# Music - Web Player"), so this bar is how JARVIS's OWN window says it plays.
APPLE_BAR_PAUSE_CLASS = "playback-play__pause"
APPLE_BAR_PLAY_CLASS = "playback-play__play"
APPLE_LCD_CLASS = "lcd-meta-line__fragment"
YT_PLAY = "Play (k)"
YT_PAUSE = "Pause (k)"
# YouTube Music's player bar (round 2 review, 2026-12-14, probed read-only
# on JARVIS's own music.youtube.com window): plain "Play" / "Pause" - the
# "(k)" names are the YouTube VIDEO player's only.
YTM_PLAY = "Play"
YTM_PAUSE = "Pause"

# ── allow / deny ────────────────────────────────────────────────────────────
_ALLOW_EXACT = frozenset({
    "Play", "Shuffle", "PLAY", "PAUSE", "NEXT", "PREVIOUS", YT_PLAY, YT_PAUSE})
_EXPLICIT_RE = re.compile(r"^explicit\s*,\s*", re.IGNORECASE)
_PLAY_SHAPE_RE = re.compile(r"^(?:Explicit\s*,\s*)?Play\s+\S")
# Leading action words that are never pressed (context-menu items, account
# and library changes). Matched on the name's LEADING words, so a song
# called "Like a Prayer" in "Play Like a Prayer by ..." still plays.
_DENY_LEADS = (
    "delete", "remove", "add to", "add", "save to", "save", "new playlist",
    "create", "share", "copy", "report", "subscribe", "unsubscribe", "pin",
    "unpin", "favorite", "favourite", "unfavorite", "suggest", "download",
    "buy", "purchase", "sign", "rate", "like", "dislike", "unlike",
    "go to", "edit", "rename", "hide", "block", "mute", "undo",
)
# Whole names that are never pressed even though they look like play shapes
# (they change the queue, not what plays now) - and the menu labels
# themselves, which also bar a sidebar playlist of exactly that name.
_DENY_EXACT = frozenset({
    "play next", "play last", "delete from library", "add to playlist",
    "add to library", "pin song", "pin", "favorite", "favourite",
    "suggest less", "share", "copy link", "create station", "new playlist",
    "save to playlist", "save to library", "report", "subscribe",
    "download", "remove from playlist", "remove from library",
    "remove from queue", "sign in", "sign out", "like", "dislike",
})


def _fold_name(name) -> str:
    return " ".join(str(name or "").split()).strip()


def is_denied(name) -> bool:
    """True when ``name`` is a control that must never be pressed (see the
    module docstring). A "Play <...>" name is judged by its action words
    only - the rest is the song / album the page names. Pure."""
    n = _fold_name(name).lower()
    if not n:
        return True
    bare = _EXPLICIT_RE.sub("", n)
    if n in _DENY_EXACT or bare in _DENY_EXACT:
        return True
    if bare.startswith("play "):
        return False
    for lead in _DENY_LEADS:
        if bare == lead or bare.startswith(lead + " ") or bare.startswith(
                lead + ","):
            return True
    return False


def _is_menu_label(name) -> bool:
    """True when ``name`` IS one of the dangerous menu labels ("Delete From
    Library", "Play Next" ...), whole. Pure."""
    n = _fold_name(name).lower()
    return n in _DENY_EXACT or _EXPLICIT_RE.sub("", n) in _DENY_EXACT


def is_allowed(name, allow_exact=()) -> bool:
    """True when ``name`` may be invoked: a play / shuffle / transport shape
    ("Play", "Shuffle", "Play <...>", "Explicit, Play <...>", "PLAY",
    "PAUSE", "NEXT", "PREVIOUS", "Play (k)", "Pause (k)") that is not
    denied (is_denied), or exactly one of ``allow_exact`` - a name a picker
    chose from THIS page (a sidebar playlist, a YouTube result link) - that
    is not itself a dangerous menu label. (A playlist or a video may well be
    called "Save Your Tears" or "Like Crazy": the leading-word deny is for
    unknown controls, not for a name the page lists as a playlist.) Pure."""
    raw = _fold_name(name)
    if not raw:
        return False
    if raw in _ALLOW_EXACT or _PLAY_SHAPE_RE.match(raw):
        return not is_denied(raw)
    if raw in {_fold_name(a) for a in (allow_exact or ()) if a}:
        return not _is_menu_label(raw)
    return False


# ── switches ────────────────────────────────────────────────────────────────
def enabled() -> bool:
    """MUSIC_UIA_ENABLED (default True) and UI Automation not switched off.
    Never raises."""
    try:
        from core import config as _c
        if getattr(_c, "MUSIC_UIA_ENABLED", True) is False:
            return False
    except Exception:
        pass
    try:
        return not uia_host.switched_off()
    except Exception:
        return False


def ready(wait_s: float = UIA_READY_WAIT_S) -> bool:
    """enabled() and the UIA host is up (waits up to ``wait_s`` the first
    time the host starts). False in a test process without a fake backend.
    Never raises."""
    try:
        return enabled() and bool(uia_host.available(wait_s))
    except Exception:
        return False


# ── reads ───────────────────────────────────────────────────────────────────
class Read(NamedTuple):
    ok: bool            # the UIA job ran
    doc: bool           # the window had a web Document
    items: tuple        # ((kind, raw name), ...) in document order
    why: str = ""
    classes: tuple = ()  # each item's ClassName, parallel to items (v3.0.38)
    values: tuple = ()   # each item's Value (a link's URL) or '' (round 2)

    def names(self, kind=None) -> list:
        return [n for k, n in self.items if kind is None or k == kind]

    def classes_of(self, kind=None) -> list:
        """The ClassName of each ``kind`` item, parallel to names(kind);
        '' for each when the read carried none."""
        cls = self.classes if len(self.classes) == len(self.items) else (
            ("",) * len(self.items))
        return [c for (k, _n), c in zip(self.items, cls)
                if kind is None or k == kind]

    def values_of(self, kind=None) -> list:
        """The Value (a Hyperlink's URL) of each ``kind`` item, parallel to
        names(kind); '' for each when the read carried none."""
        val = self.values if len(self.values) == len(self.items) else (
            ("",) * len(self.items))
        return [v for (k, _n), v in zip(self.items, val)
                if kind is None or k == kind]


def _nil(p) -> bool:
    """None or a NULL COM pointer (falsy). Never raises."""
    try:
        return p is None or not bool(p)
    except Exception:
        return True


def _doc(uia, hwnd):
    """The window's web Document element (host thread only), or None."""
    root = uia.ElementFromHandle(int(hwnd))
    if _nil(root):
        return None
    d = root.FindFirst(TS_DESCENDANTS,
                       uia.CreatePropertyCondition(P_CTYPE, CT_DOCUMENT))
    return None if _nil(d) else d


def _cached(e, pid):
    try:
        return e.GetCachedPropertyValue(pid)
    except Exception:
        return None


def read(hwnd, kinds=DEFAULT_KINDS, timeout_s: float = LIST_TIMEOUT_S) -> Read:
    """The (kind, name) of every ``kinds`` control inside the window's web
    Document, in one cached cross-process call. ``doc`` False: the window
    shows no web Document (never shown / still loading). Never raises."""
    try:
        h = int(hwnd)
    except Exception:
        return Read(False, False, (), "bad window")
    ids = [_KIND_IDS[k] for k in kinds if k in _KIND_IDS]
    if not ids or h <= 0:
        return Read(False, False, (), "bad request")

    def job(uia):
        d = _doc(uia, h)
        if d is None:
            return (False, (), ())
        conds = [uia.CreatePropertyCondition(P_CTYPE, i) for i in ids]
        cond = conds[0]
        for c in conds[1:]:
            cond = uia.CreateOrCondition(cond, c)
        cr = uia.CreateCacheRequest()
        cr.AddProperty(P_NAME)
        cr.AddProperty(P_CTYPE)
        cr.AddProperty(P_CLASS)
        cr.AddProperty(P_VALUE)
        arr = d.FindAllBuildCache(TS_DESCENDANTS, cond, cr)
        out, cls, vals = [], [], []
        for i in range(int(getattr(arr, "Length", 0) or 0)):
            try:
                e = arr.GetElement(i)
                ct = int(_cached(e, P_CTYPE) or 0)
                name = str(_cached(e, P_NAME) or "")
                cn = str(_cached(e, P_CLASS) or "")
                v = _cached(e, P_VALUE)
                v = v if isinstance(v, str) else ""
            except Exception:
                continue
            if name.strip() and ct in _ID_KINDS:
                out.append((_ID_KINDS[ct], name))
                cls.append(cn)
                vals.append(v)
        return (True, tuple(out), tuple(cls), tuple(vals))
    try:
        ok, val = uia_host.call(job, timeout_s=timeout_s)
    except Exception as e:
        return Read(False, False, (), type(e).__name__)
    if not ok:
        return Read(False, False, (), str(val or "failed"))
    try:
        has_doc, items = val[0], val[1]
        cls = tuple(val[2]) if len(val) > 2 else ()
        vals = tuple(val[3]) if len(val) > 3 else ()
        return Read(True, bool(has_doc), tuple(items),
                    "" if has_doc else "no web document", cls, vals)
    except Exception:
        return Read(False, False, (), "bad answer")


def show_no_activate(hwnd) -> bool:
    """Show ``hwnd`` WITHOUT activating it (SW_SHOWNOACTIVATE) when it is
    minimized or hidden - a page that was never shown has no web Document.
    True when it was shown. The real-window boundary (tests patch it).
    Never raises."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        h = ctypes.c_void_p(int(hwnd))
        if user32.IsIconic(h) or not user32.IsWindowVisible(h):
            user32.ShowWindow(h, SW_SHOWNOACTIVATE)
            return True
    except Exception:
        pass
    return False


# Answers that mean "UIA will not answer at all" - no point polling.
_DEAD = frozenset({uia_host.DISABLED, uia_host.SWITCHED_OFF, "unavailable",
                   "bad window", "bad request"})


def wait_for(hwnd, want, *, kinds=DEFAULT_KINDS, wait_s: float = WAIT_S,
             poll_s: float = POLL_S, sleep=None, beat=None) -> Read:
    """Poll read(hwnd) until ``want(read)`` is true (it is only asked on a
    read that found the web Document), up to ``wait_s``. The window is shown
    without activation once if a read finds no Document. ``beat()`` runs
    between polls (the main loop's heartbeat). Returns the last read - the
    caller checks ``want`` itself. The wait is this caller's loop: a host
    job never sleeps. Never raises."""
    sleep = sleep or time.sleep
    t_end = time.monotonic() + max(0.0, float(wait_s)) + 2.0
    waited, shown = 0.0, False
    last = Read(False, False, (), "not read")
    while True:
        last = read(hwnd, kinds)
        try:
            if last.ok and last.doc and want(last):
                return last
        except Exception:
            pass
        if not last.ok and last.why in _DEAD:
            return last
        if not shown and not last.doc:
            shown = True
            try:
                show_no_activate(hwnd)
            except Exception:
                pass
        if waited >= wait_s or time.monotonic() >= t_end:
            return last
        try:
            sleep(poll_s)
        except Exception:
            pass
        waited += poll_s
        if beat is not None:
            try:
                beat()
            except Exception:
                pass


def invoke(hwnd, name, kind: str = "Button", allow_exact=(),
           timeout_s: float = INVOKE_TIMEOUT_S, log=print) -> Optional[bool]:
    """Invoke the ONE ``kind`` element named exactly ``name`` inside the
    window's web Document (InvokePattern - no mouse, no keys, no focus).
    Refused before and inside the job unless is_allowed(name, allow_exact).
    True invoked / False not (refused, missing, no Document, UIA off) /
    None sent but unconfirmed (the wait ran out: it may still land - never
    press anything else on top of it). Never raises."""
    raw = str(name or "")
    if not is_allowed(raw, allow_exact):
        _log(log, f"  [media-uia] refused to press {raw[:60]!r} (not a "
                  f"play / shuffle control)")
        return False
    if not enabled():
        return False
    try:
        h = int(hwnd)
        ct = _KIND_IDS[kind]
    except Exception:
        return False
    allow = tuple(allow_exact or ())

    def job(uia):
        d = _doc(uia, h)
        if d is None:
            return "no web document"
        cond = uia.CreateAndCondition(
            uia.CreatePropertyCondition(P_CTYPE, ct),
            uia.CreatePropertyCondition(P_NAME, raw))
        # Every element of that name, page order: the FIRST one may not be
        # the one to press (v3.0.38 live retest 2026-12-14: the player bar's
        # "Shuffle" - Value pattern only, no Invoke - comes before a
        # playlist page's own "Shuffle"). The first that passes the live
        # name check AND has an InvokePattern is pressed; nothing else.
        arr = d.FindAll(TS_DESCENDANTS, cond)
        n = int(getattr(arr, "Length", 0) or 0) if not _nil(arr) else 0
        if n <= 0:
            return "not on the page"
        why = "not invokable"
        for i in range(n):
            e = arr.GetElement(i)
            if _nil(e):
                continue
            try:
                live = str(e.CurrentName or "")
            except Exception:
                live = raw
            if not is_allowed(live, allow):
                why = "refused (its live name)"
                continue
            p = e.GetCurrentPattern(PAT_INVOKE)
            if _nil(p):
                continue
            from comtypes.gen import UIAutomationClient as UIA
            p.QueryInterface(UIA.IUIAutomationInvokePattern).Invoke()
            return "invoked"
        return why
    try:
        ok, val = uia_host.call(job, timeout_s=timeout_s)
    except Exception as e:
        ok, val = False, type(e).__name__
    if ok and val == "invoked":
        _log(log, f"  [media-uia] pressed {raw[:70]!r}")
        return True
    if not ok and val == "timeout":
        _log(log, f"  [media-uia] pressed {raw[:70]!r} - unconfirmed (the "
                  f"page answered late)")
        return None
    _log(log, f"  [media-uia] could not press {raw[:60]!r}: {val}")
    return False


def press_default(hwnd, name, allow_exact=(), timeout_s: float = INVOKE_TIMEOUT_S,
                  log=print) -> Optional[bool]:
    """Follow ONE Apple Music sidebar playlist link without the mouse: its
    TogglePattern.Toggle() (round 3, 2026-12-14, probed live: the one call
    that navigates - minimized in 0.8-2.0 s, shown in 1.3 s), else its
    accessible default action (LegacyIAccessible DoDefaultAction - a silent
    no-op on a shown window, a COMError on a minimized one: a fallback
    only). No keys, no focus. Round 2 live retest (2026-12-14, probed): the
    sidebar's links (class APPLE_NAV_CLASS) have NO InvokePattern, so
    invoke() could not press them and the play fell into the old vision
    clicks that moved the mouse.

    Narrow on purpose: ``name`` must be exactly one of ``allow_exact`` (the
    playlist the matcher chose from this page), pass is_allowed / the deny
    list, and the element's live class must carry APPLE_NAV_CLASS. Never a
    general fallback for invoke(): the player bar's "Shuffle"
    (button--shuffle, also Toggle + LegacyIAccessible) would TOGGLE shuffle
    mode - the class guard keeps it out.
    True pressed / False not / None sent but unconfirmed. Never raises."""
    raw = str(name or "")
    allow = tuple(a for a in (allow_exact or ()) if a)
    if (not raw.strip() or _fold_name(raw) not in {_fold_name(a) for a in allow}
            or not is_allowed(raw, allow)):
        _log(log, f"  [media-uia] refused to follow {raw[:60]!r} (not the "
                  f"chosen playlist link)")
        return False
    if not enabled():
        return False
    try:
        h = int(hwnd)
    except Exception:
        return False

    def job(uia):
        d = _doc(uia, h)
        if d is None:
            return "no web document"
        cond = uia.CreateAndCondition(
            uia.CreatePropertyCondition(P_CTYPE, CT_BUTTON),
            uia.CreatePropertyCondition(P_NAME, raw))
        arr = d.FindAll(TS_DESCENDANTS, cond)
        n = int(getattr(arr, "Length", 0) or 0) if not _nil(arr) else 0
        if n <= 0:
            return "not on the page"
        why = "not a sidebar link"
        for i in range(n):
            e = arr.GetElement(i)
            if _nil(e):
                continue
            try:
                live = str(e.CurrentName or "")
                cls = str(e.CurrentClassName or "")
            except Exception:
                continue
            if not is_allowed(live, allow) or _fold_name(live) != _fold_name(
                    raw):
                why = "refused (its live name)"
                continue
            if not _has_class(cls, APPLE_NAV_CLASS):
                continue
            from comtypes.gen import UIAutomationClient as UIA
            # Round 3 (probed live): Toggle() navigates, minimized or shown;
            # DoDefaultAction was a silent no-op on a shown window - kept
            # only for a link without Toggle.
            try:
                t = e.GetCurrentPattern(PAT_TOGGLE)
            except Exception:
                t = None
            if not _nil(t):
                t.QueryInterface(UIA.IUIAutomationTogglePattern).Toggle()
                return "pressed"
            p = e.GetCurrentPattern(PAT_LEGACY)
            if _nil(p):
                why = "no default action"
                continue
            p.QueryInterface(
                UIA.IUIAutomationLegacyIAccessiblePattern).DoDefaultAction()
            return "pressed"
        return why
    try:
        ok, val = uia_host.call(job, timeout_s=timeout_s)
    except Exception as e:
        ok, val = False, type(e).__name__
    if ok and val == "pressed":
        _log(log, f"  [media-uia] followed the sidebar link {raw[:70]!r}")
        return True
    if not ok and val == "timeout":
        _log(log, f"  [media-uia] followed {raw[:70]!r} - unconfirmed (the "
                  f"page answered late)")
        return None
    _log(log, f"  [media-uia] could not follow {raw[:60]!r}: {val}")
    return False


def _log(log, line) -> None:
    try:
        if log is not None:
            log(line, flush=True) if log is print else log(line)
    except Exception:
        pass


# ── text helpers (pure) ─────────────────────────────────────────────────────
_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


def _spoken_numbers(words) -> list:
    """Number words as digits: "twenty four" -> "24", and a spoken year
    ("twenty twenty four", "nineteen ninety nine") -> "2024" / "1999".
    Pure."""
    out, nums = [], []          # nums: (value, spoken) parallel to out
    for w in words:
        v = _NUM_WORDS.get(w)
        if v is None:
            out.append(w)
            nums.append(None)
            continue
        prev = nums[-1] if nums else None
        if (prev is not None and prev % 10 == 0 and 20 <= prev <= 90
                and 1 <= v <= 9):
            nums[-1] = prev + v                       # twenty four
            out[-1] = str(prev + v)
            continue
        out.append(str(v))
        nums.append(v)
    merged, mnums = [], []
    for w, v in zip(out, nums):
        p = mnums[-1] if mnums else None
        if (p is not None and v is not None and 10 <= p <= 20
                and 0 <= v <= 99 and (v >= 10 or v == 0)):
            merged[-1] = f"{p}{v:02d}"                # twenty twenty four
            mnums[-1] = None
            continue
        merged.append(w)
        mnums.append(v)
    return merged


def _norm(text) -> str:
    """Lower case, accents off, "&" -> "and", apostrophes dropped, every
    other non-alphanumeric a space, number words as digits, "hip hop" one
    word. Pure."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("&", " and ")
    s = re.sub(r"['’‘ʼ`]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    words = _spoken_numbers(s.split())
    return " ".join(words).replace("hip hop", "hiphop")


def _tokens(text, drop=frozenset()) -> list:
    out = []
    for w in _norm(text).split():
        if w not in drop and w not in out:
            out.append(w)
    return out


def _ratio(a, b) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _sim(a, b) -> float:
    """0..1 likeness of two titles / names: exact 1.0, else the best of the
    character ratio and the share of ``a``'s words found in ``b``. Pure."""
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    cover = len(ta & tb) / len(ta) if ta else 0.0
    both = len(ta & tb) / max(len(ta | tb), 1)
    return max(difflib.SequenceMatcher(None, na, nb).ratio(),
               0.6 * cover + 0.35 * both)


_BRACKETS_RE = re.compile(r"\s*[\(\[][^\)\]]*[\)\]]")


def _bare_title(title) -> str:
    return _BRACKETS_RE.sub("", str(title or "")).strip()


# ── Apple Music pickers (pure) ──────────────────────────────────────────────
def _has_class(cls, token) -> bool:
    return token in str(cls or "").split()


def _classes_for(names, classes) -> list:
    """``classes`` when it is parallel to ``names`` and names any class,
    else [] (a read without class names: match by name only). Pure."""
    cls = [str(c or "") for c in (classes or ())]
    if len(cls) != len(names) or not any(cls):
        return []
    return cls


def apple_sidebar_playlists(names, classes=()) -> list:
    """The library playlists in an Apple Music page's sidebar: the Buttons
    after "All Playlists" (MUSIC_UIA_BRIEF: "Search", "Home", ..., "All
    Playlists", <one per playlist>, ...). With ``classes`` (each Button's
    ClassName, parallel to ``names`` - v3.0.38 live retest 2026-12-14) only
    the sidebar's own links count (APPLE_NAV_CLASS), up to the first Button
    that is not one; without them the names up to APPLE_SIDEBAR_END ("Open
    in Music", the player bar's "Shuffle" ...). [] when "All Playlists" is
    not there (signed out / not loaded) or nothing follows it yet. Pure."""
    seq = [str(n or "") for n in (names or ())]
    cls = _classes_for(seq, classes)
    try:
        start = next(i for i, n in enumerate(seq)
                     if _fold_name(n) == APPLE_ALL_PLAYLISTS)
    except StopIteration:
        return []
    out = []
    for i in range(start + 1, len(seq)):
        n = seq[i]
        f = _fold_name(n)
        if cls:
            if not _has_class(cls[i], APPLE_NAV_CLASS):
                break
        elif f in APPLE_SIDEBAR_END:
            break
        if f and n not in out:
            out.append(n)
    return out


def apple_grid_playlists(names, classes=()) -> list:
    """The playlists the All Playlists page's GRID shows: each tile's play
    Button (class APPLE_TILE_PLAY_CLASS) reads "Play <name>" (measured live
    2026-12-14; the grid also lists playlists inside a folder, which the
    sidebar folds away). Only the rows rendered so far - the grid is
    virtualised. [] without class names. Only meaningful on that page.
    Pure."""
    seq = [str(n or "") for n in (names or ())]
    cls = _classes_for(seq, classes)
    out = []
    for n, c in zip(seq, cls):
        if not _has_class(c, APPLE_TILE_PLAY_CLASS):
            continue
        m = _APPLE_TRACK_RE.match(_fold_name(n))
        name = m.group("rest").strip() if m else ""
        if name and name not in out:
            out.append(name)
    return out


def apple_grid_play_button(names, classes, playlist) -> Optional[str]:
    """The grid tile's own "Play <playlist>" Button name (exact), or None
    when that tile is not rendered. Pure."""
    want = _fold_name(playlist)
    if not want:
        return None
    seq = [str(n or "") for n in (names or ())]
    cls = _classes_for(seq, classes)
    for n, c in zip(seq, cls):
        if not _has_class(c, APPLE_TILE_PLAY_CLASS):
            continue
        m = _APPLE_TRACK_RE.match(_fold_name(n))
        if m and m.group("rest").strip() == want:
            return n
    return None


def apple_grid_link(names, classes, playlist) -> Optional[str]:
    """The grid tile's Hyperlink for ``playlist`` - it reads "<name>" or
    "<name>, <subtitle>" - or None. The exact name wins over a longer one
    (a playlist "Rock" beside "Rock, Paper"). Pure."""
    want = _fold_name(playlist)
    if not want:
        return None
    seq = [str(n or "") for n in (names or ())]
    cls = _classes_for(seq, classes)
    starts = None
    for n, c in zip(seq, cls):
        if not _has_class(c, APPLE_TILE_LINK_CLASS):
            continue
        f = _fold_name(n)
        if f == want:
            return n
        if starts is None and f.startswith(want + ","):
            starts = n
    return starts


def is_playlist_url(url) -> bool:
    """True for an Apple Music PLAYLIST page URL (https://music.apple.com/
    ... /playlist/ ..., no "#" fragment). Round 3 (2026-12-14, live): every
    grid tile link's Value read ".../library/all-playlists/#" - the page
    itself plus "#" - and opening that kept "link" wasted ~10 s on the
    All Playlists page. Pure."""
    u = str(url or "").strip()
    return (u.startswith("https://music.apple.com/") and "#" not in u
            and "/playlist/" in u)


def apple_bar_state(names, classes) -> tuple:
    """(playing, fragments) of an Apple Music page's PLAYER BAR, from one
    read's Button names and their classes (parallel): ``playing`` True when
    the bar's play button is its PAUSE (class APPLE_BAR_PAUSE_CLASS) - the
    window is playing; ``fragments`` the LCD's fragment Buttons (artist,
    album - APPLE_LCD_CLASS), page order. (False, []) without class names.
    Pure."""
    seq = [str(n or "") for n in (names or ())]
    cls = _classes_for(seq, classes)
    playing, frags = False, []
    for n, c in zip(seq, cls):
        if _has_class(c, APPLE_BAR_PAUSE_CLASS) and _fold_name(n) == "PAUSE":
            playing = True
        elif _has_class(c, APPLE_LCD_CLASS):
            f = _fold_name(n)
            if f and f not in frags:
                frags.append(f)
    return playing, frags


def apple_player_state(hwnd, timeout_s: float = LIST_TIMEOUT_S) -> tuple:
    """(playing, fragments) of JARVIS's OWN Apple Music window ``hwnd`` -
    apple_bar_state over one read. Round 3 (2026-12-14, probed live): after
    a playlist press the tab title never names the track, but this window's
    bar flips PLAY -> PAUSE and its LCD names the artist the media session
    shows; a tab of his own can never flip THIS window's bar. (False, [])
    when unreadable. Never raises."""
    try:
        r = read(hwnd, ("Button",), timeout_s=timeout_s)
        if not (r.ok and r.doc):
            return False, []
        return apple_bar_state(r.names("Button"), r.classes_of("Button"))
    except Exception:
        return False, []


def apple_grid_link_url(names, classes, values, playlist,
                        exact: bool = False) -> Optional[str]:
    """The URL of ``playlist``'s grid tile link (its Hyperlink's Value -
    measured round 2: https://music.apple.com/... on every tile link), or
    None when the tile is not rendered or its Value is no Apple Music
    PLAYLIST URL (is_playlist_url - round 3: the live Value was the page
    itself plus "#").
    ``exact`` (round 2 review): only a tile whose link reads exactly the
    name - never apple_grid_link's "<name>, ..." fallback, which takes
    "Chill, Vol. 2" for a "Chill" with no tile rendered. Pure."""
    link = apple_grid_link(names, classes, playlist)
    if not link:
        return None
    if exact and _fold_name(link) != _fold_name(playlist):
        return None
    seq = [str(n or "") for n in (names or ())]
    vals = [str(v or "") for v in (values or ())]
    if len(vals) != len(seq):
        return None
    cls = _classes_for(seq, classes)
    for n, c, v in zip(seq, cls, vals):
        if n == link and _has_class(c, APPLE_TILE_LINK_CLASS):
            v = v.strip()
            return v if is_playlist_url(v) else None
    return None


def library_playlists(r) -> list:
    """Every playlist one read of the All Playlists page shows: the
    sidebar's (apple_sidebar_playlists), then the grid's rendered tiles
    that the sidebar does not list (folder playlists). Never raises."""
    try:
        b, c = r.names("Button"), r.classes_of("Button")
        out = list(apple_sidebar_playlists(b, c))
        for n in apple_grid_playlists(b, c):
            if n not in out:
                out.append(n)
        return out
    except Exception:
        return []


# A library read is SETTLED when it found playlists and neither their count
# nor the page's Button count changed for this long (v3.0.38 live retest
# 2026-12-14: the sidebar showed "All Playlists" at 2.2 s, its 59 playlists
# only at 3.5 s; a read in between was taken as the library).
SETTLE_S = 1.0


def wait_library(hwnd, *, wait_s=None, settle_s=None, poll_s: float = POLL_S,
                 sleep=None, beat=None) -> tuple:
    """Poll the All Playlists page until its library read settles (see
    SETTLE_S), up to ``wait_s`` (WAIT_S). (last Read, its playlists,
    settled). The window is shown without activation once if a read finds
    no Document (as wait_for). Never raises."""
    sleep = sleep or time.sleep
    wait_s = WAIT_S if wait_s is None else wait_s
    settle_s = SETTLE_S if settle_s is None else settle_s
    t_end = time.monotonic() + max(0.0, float(wait_s)) + 2.0
    waited, shown = 0.0, False
    sig, since, names = None, 0.0, []
    last = Read(False, False, (), "not read")
    while True:
        last = read(hwnd, ("Button", "Hyperlink"))
        if last.ok and last.doc:
            names = library_playlists(last)
            now = (len(names), len(last.names("Button")))
            if now != sig:
                sig, since = now, waited
            elif names and waited - since >= settle_s:
                return last, names, True
        else:
            names = []
            if not last.ok and last.why in _DEAD:
                return last, [], False
        if not shown and not last.doc:
            shown = True
            try:
                show_no_activate(hwnd)
            except Exception:
                pass
        if waited >= wait_s or time.monotonic() >= t_end:
            return last, names, False
        try:
            sleep(poll_s)
        except Exception:
            pass
        waited += poll_s
        if beat is not None:
            try:
                beat()
            except Exception:
                pass


def scroll_page(hwnd, percent, timeout_s: float = INVOKE_TIMEOUT_S) -> bool:
    """Scroll the All Playlists grid (automation id APPLE_GRID_SCROLLER_ID)
    to ``percent`` (0-100) down through its UIA ScrollPattern - never the
    mouse or keys - so the virtualised grid renders more tiles. True when
    the scroll was sent. Never raises."""
    if not enabled():
        return False
    try:
        h = int(hwnd)
        pct = max(0.0, min(100.0, float(percent)))
    except Exception:
        return False

    def job(uia):
        d = _doc(uia, h)
        if d is None:
            return "no web document"
        e = None
        for aid in APPLE_GRID_SCROLLER_IDS:
            e = d.FindFirst(TS_DESCENDANTS, uia.CreatePropertyCondition(
                P_AUTOMATION_ID, aid))
            if not _nil(e):
                break
        if _nil(e):
            return "no grid"
        p = e.GetCurrentPattern(PAT_SCROLL)
        if _nil(p):
            return "not scrollable"
        from comtypes.gen import UIAutomationClient as UIA
        p.QueryInterface(UIA.IUIAutomationScrollPattern).SetScrollPercent(
            SCROLL_NO_CHANGE, pct)
        return "scrolled"
    try:
        ok, val = uia_host.call(job, timeout_s=timeout_s)
    except Exception:
        return False
    return bool(ok and val == "scrolled")


_APPLE_TRACK_RE = re.compile(r"^(?:Explicit\s*,\s*)?Play\s+(?P<rest>.+)$")


def _apple_track_parts(name):
    """[(title, artist), ...] for a "Play <t> by <a>" name - one per " by "
    (a title can hold " by " itself). [] for any other shape. Pure."""
    m = _APPLE_TRACK_RE.match(_fold_name(name))
    if not m:
        return []
    rest = m.group("rest")
    out = []
    for mm in re.finditer(r"\s+by\s+", rest):
        t, a = rest[:mm.start()].strip(), rest[mm.end():].strip()
        if t and a:
            out.append((t, a))
    return out


def apple_track_titles(names) -> list:
    """The track titles a playlist / album page lists ("Play <t> by <a>"
    rows), page order, no repeats - what a press of its "Play" / "Shuffle"
    can start (v3.0.38 review S1). Pure."""
    out = []
    for n in names or ():
        parts = _apple_track_parts(n)
        if parts:
            t = parts[-1][0]        # a title may hold " by ", an artist rarely
            if t and t not in out:
                out.append(t)
    return out


def play_target(name) -> str:
    """'Blinding Lights - Single' for "Play Blinding Lights - Single" (the
    album / playlist a search-page result plays); '' otherwise. Pure."""
    return _play_target(name)


def pick_apple_track(names, title, artist="") -> Optional[str]:
    """The "Play <title> by <artist>" (or "Explicit, Play ...") button for
    the resolved song, or None when no track button is a close match (the
    caller then presses the page's main "Play"). Pure."""
    want_t = str(title or "").strip()
    if not want_t:
        return None
    best, best_score = None, 0.0
    for n in names or ():
        for t, a in _apple_track_parts(n):
            ts = max(_sim(want_t, t), _sim(_bare_title(want_t),
                                           _bare_title(t)) - 0.05)
            if artist:
                asim = max(_sim(artist, a), _sim(a, artist))
                score = 0.7 * ts + 0.3 * asim
            else:
                score = ts
            if ts >= 0.75 and score > best_score:
                best, best_score = n, score
    return best if best_score >= 0.7 else None


def pick_apple_collection_play(names) -> Optional[str]:
    """The page's main "Play" (Title case - the player bar's is "PLAY"), or
    None. Pure."""
    for n in names or ():
        if _fold_name(n) == APPLE_PLAY:
            return n
    return None


# Words in a spoken / searched request that say nothing about WHICH result.
_SEARCH_FILLER = frozenset({
    "music", "mix", "songs", "song", "playlist", "playlists", "some", "the",
    "a", "an", "by", "of", "my", "me", "play", "please", "radio", "station",
    "tracks", "track", "vibes", "beats"})


def _play_target(name) -> str:
    """'Blinding Lights - Single' for "Play Blinding Lights - Single" /
    "Explicit, Play ..."; '' for any other name. Pure."""
    m = _APPLE_TRACK_RE.match(_fold_name(name))
    if not m:
        return ""
    rest = m.group("rest").strip()
    return "" if rest.lower() in ("next", "last") else rest


def pick_apple_search(names, query, links=()) -> Optional[str]:
    """The best "Play <...>" result on an Apple Music search page for a
    query / mood: the most of the query's real words, a PLAYLIST result
    (its Hyperlink reads "<Name> · Playlist · <Curator>") preferred for a
    mood / mix, ties to Apple's own order; the top result when no result
    holds any of the words. None when the page has no result play button.
    Pure."""
    want = _tokens(query, _SEARCH_FILLER) or _tokens(query)
    mixy = bool(re.search(r"\b(?:mix|music|playlist|radio)\b",
                          str(query or ""), re.I))
    playlists = set()
    for ln in links or ():
        parts = [p.strip() for p in re.split(r"\s+[·•|]\s+",
                                             _fold_name(ln))]
        if len(parts) >= 2 and parts[1].lower() == "playlist":
            playlists.add(_norm(parts[0]))
    cands = []
    for i, n in enumerate(names or ()):
        target = _play_target(n)
        if not target or not is_allowed(n):
            continue
        toks = set(_tokens(target))
        cover = (sum(1 for w in want if w in toks) / len(want)) if want else 0
        is_pl = _norm(target) in playlists
        score = cover + (0.15 if (mixy and is_pl) else 0.0)
        cands.append((score, -i, n, cover))
    if not cands:
        return None
    best = max(cands)
    if best[3] <= 0:
        return min(cands, key=lambda c: -c[1])[2]      # the top result
    return best[2]


# ── YouTube Music / YouTube pickers (pure) ──────────────────────────────────
_YTM_TRACK_RE = re.compile(r"^Play\s+(?P<t>.+)\s+-\s+(?P<a>[^-]+)$")
_VIDEOISH_RE = re.compile(r"\((?:official\s+)?(?:music\s+)?video\)|"
                          r"\b(?:official video|lyric video|visualizer)\b",
                          re.I)


_MIXY_RE = re.compile(r"\b(?:mix|radio|station)\b", re.I)
YTM_ROW_MIN = 0.5


def ytm_track_rows(names) -> list:
    """The "Play <t> - <a>" song rows among a YouTube Music page's Button
    names (the plain top-result "Play" is not one). Pure."""
    return [n for n in names or () if _YTM_TRACK_RE.match(_fold_name(n))
            and is_allowed(n)]


def pick_ytm_track(names, query, title="", artist="") -> Optional[str]:
    """The YouTube Music search result to press: the "Play <t> - <a>" whose
    title and artist hold the most of the query's words (the song before its
    "(Official Video)", ties to the page's order) when one scores at least
    YTM_ROW_MIN; else the top result's plain "Play"; else None - never an
    unrelated song row (a "<artist> radio mix" with no matching row must not
    play some other song). A mix / radio / station ask takes the top
    result's "Play" (the mix itself) over a song row. ``title`` / ``artist``
    (a resolved song) weigh in when known. Pure."""
    top = next((n for n in names or () if _fold_name(n) == "Play"), None)
    if top is not None and not title and _MIXY_RE.search(str(query or "")):
        return top
    want = _tokens(query, _SEARCH_FILLER) or _tokens(query)
    cands = []
    for i, n in enumerate(names or ()):
        m = _YTM_TRACK_RE.match(_fold_name(n))
        if not m or not is_allowed(n):
            continue
        t, a = m.group("t").strip(), m.group("a").strip()
        toks = set(_tokens(f"{t} {a}"))
        cover = (sum(1 for w in want if w in toks) / len(want)) if want else 0
        score = cover
        if title:
            score = 0.5 * cover + 0.5 * max(_sim(_bare_title(title),
                                                 _bare_title(t)),
                                            _sim(title, t))
            if artist:
                score = 0.8 * score + 0.2 * _sim(artist, a)
        if _VIDEOISH_RE.search(t):
            score -= 0.05
        cands.append((score, -i, n))
    if cands:
        best = max(cands)
        if best[0] >= YTM_ROW_MIN:
            return best[2]
    return top


_DURATION_RE = re.compile(
    r"\s+(?:\d+\s+(?:hours?|minutes?|seconds?)(?:,\s*|\s+)?)+$", re.I)


def youtube_result_title(link) -> str:
    """The video title of a YouTube results-page link ("<Title> 6 minutes,
    3 seconds" -> "<Title>"), or '' when the name has no duration words (not
    a video result). Pure."""
    n = _fold_name(link)
    m = _DURATION_RE.search(n)
    if not m or m.start() == 0:
        return ""
    return n[:m.start()].strip()


def pick_youtube_result(links, query, title="") -> Optional[str]:
    """The YouTube results-page video link to open: the one whose title holds
    the most of the query's words (or is closest to ``title``, a resolved
    video), ties to the page's order. Only links that read as a video (a
    title then its duration). None when there is none. Pure."""
    want = _tokens(query, _SEARCH_FILLER) or _tokens(query)
    cands = []
    for i, ln in enumerate(links or ()):
        t = youtube_result_title(ln)
        if not t or _is_menu_label(t):
            continue
        toks = set(_tokens(t))
        cover = (sum(1 for w in want if w in toks) / len(want)) if want else 0
        score = cover if not title else 0.5 * cover + 0.5 * _sim(title, t)
        cands.append((score, -i, ln))
    if not cands:
        return None
    best = max(cands)
    return best[2] if best[0] > 0 else min(cands, key=lambda c: -c[1])[2]


# ── the playlist matcher (pure) ─────────────────────────────────────────────
class PlaylistMatch(NamedTuple):
    name: Optional[str]     # the library playlist to play ("match" only)
    score: float            # the best score, 0..1
    verdict: str            # "match" | "ambiguous" | "weak" | "none"
    closest: tuple          # the closest names (best first, at most 3)


MATCH_MIN = 0.70
WEAK_MIN = 0.45
TIE_MARGIN = 0.05
_PL_EXACT = 1.0         # every spoken word is the name
_PL_KEY_EQUAL = 0.97    # the same words once filler is dropped
# Words that never tell playlists apart ("my", "playlist", "music" ...).
_PL_FILLER = frozenset({
    "my", "the", "a", "an", "playlist", "playlists", "list", "music",
    "songs", "song", "tracks", "some", "from", "play", "me", "please", "on",
    "in", "of", "called", "named", "titled", "mix", "shuffle", "shuffled"})
_PL_SOFT = frozenset({"my", "the", "playlist", "playlists", "play", "please",
                      "some", "from", "called", "named", "titled"})
# Spoken words that name the same kind of playlist (both ways).
_PL_SYNONYMS = (
    frozenset({"gym", "workout", "workouts", "lifting", "lift", "lifts",
               "pump", "training", "exercise", "fitness", "weights",
               "cardio", "running", "run", "gains"}),
    frozenset({"chill", "chillout", "chilled", "relax", "relaxing",
               "relaxed", "lofi", "calm", "mellow", "easy"}),
    frozenset({"focus", "study", "studying", "concentration", "concentrate"}),
    frozenset({"party", "hype", "bangers", "pregame", "turnup"}),
    frozenset({"drive", "driving", "road", "roadtrip", "car", "cruise",
               "cruising", "trip"}),
    frozenset({"sad", "crying", "heartbreak", "breakup", "depressing"}),
    frozenset({"sleep", "sleeping", "sleepy", "bedtime"}),
    frozenset({"christmas", "xmas", "holiday", "holidays"}),
    frozenset({"rap", "hiphop"}),
)


def _syn(word) -> frozenset:
    for group in _PL_SYNONYMS:
        if word in group:
            return group
    return frozenset({word})


def _pl_score(spoken, name) -> float:
    """0..1: how surely the spoken words name library playlist ``name``.
    exact > prefix > word subset > fuzzy > synonyms. Pure."""
    full_s = _tokens(spoken, _PL_SOFT)
    full_n = _tokens(name, _PL_SOFT)
    key_s = _tokens(spoken, _PL_FILLER) or full_s
    key_n = _tokens(name, _PL_FILLER) or full_n
    if not key_s or not key_n:
        return 0.0
    if full_s and full_s == full_n:
        return _PL_EXACT
    if key_s == key_n:
        return _PL_KEY_EQUAL
    ks, kn = " ".join(key_s), " ".join(key_n)
    cov = len(set(key_s) & set(key_n)) / max(len(set(key_n)), 1)
    score = 0.0
    if kn.startswith(ks + " "):
        score = 0.9 + 0.05 * cov                 # "back porch" -> "Back Porch Nights"
    elif set(key_s) <= set(key_n):
        score = 0.8 + 0.1 * cov                  # every spoken word is in it
    elif set(key_n) <= set(key_s):
        score = 0.75 + 0.1 * (len(key_n) / max(len(key_s), 1))
    else:
        r = difflib.SequenceMatcher(None, ks, kn).ratio()
        score = r * (0.9 if r >= 0.75 else 0.75)
        # Misheard words: each spoken word close to one of the name's.
        per = [max(difflib.SequenceMatcher(None, w, x).ratio() for x in key_n)
               for w in key_s]
        if per and min(per) >= 0.8:
            score = max(score, 0.72 + 0.1 * cov)
    # Synonyms (gym -> workout): every spoken word, or one of its synonyms.
    if score < 0.8:
        names = set(key_n)
        hits = [w in names or bool(_syn(w) & names) for w in key_s]
        used = any(w not in names and _syn(w) & names for w in key_s)
        if all(hits) and used:
            covered = set()
            for w in key_s:
                covered |= (_syn(w) | {w}) & names
            score = max(score, 0.74 + 0.08 * len(covered) / len(names))
    return round(min(score, 1.0), 4)


def same_playlist_words(a, b) -> bool:
    """True when two spoken playlist names hold the same real words once
    filler ("my", "music", "songs", "some", "from", "shuffle" ...) is
    dropped: "indie music" / "indie", "my back porch" / "back porch".
    Pure."""
    ka, kb = _tokens(a, _PL_FILLER), _tokens(b, _PL_FILLER)
    return bool(ka) and ka == kb


# The words that end a spoken playlist name when reading back from its
# "playlist" ("play some indie music from my INDIE playlist").
_PL_NAME_CUES = frozenset({"from", "my", "the", "play", "shuffle", "put",
                           "start", "queue", "throw", "your", "on", "up"})


def playlist_names_said(text) -> list:
    """The names his words give right before the word "playlist" - "play
    some indie music from my indie playlist" -> ["indie"], "play back porch
    playlist" -> ["back porch"]. Pure."""
    out = []
    s = str(text or "")
    for m in re.finditer(r"(?i)\bplay\s*lists?\b", s):
        words = re.findall(r"[\w'’&]+", s[:m.start()])
        name = []
        for w in reversed(words):
            if w.lower() in _PL_NAME_CUES:
                break
            name.insert(0, w)
        n = " ".join(name).strip()
        if n and n not in out:
            out.append(n)
    return out


def match_playlist(spoken, names) -> PlaylistMatch:
    """The library playlist a spoken name means. A clear winner at
    MATCH_MIN or better is a "match"; two within TIE_MARGIN of each other
    are "ambiguous" (never a guess); below MATCH_MIN it is "weak" (the
    closest names to say) or "none". Pure."""
    seen, pool = set(), []
    for n in names or ():
        n = str(n or "")
        if n.strip() and n not in seen:
            seen.add(n)
            pool.append(n)
    if not str(spoken or "").strip() or not pool:
        return PlaylistMatch(None, 0.0, "none", ())
    scored = sorted(((_pl_score(spoken, n), -i, n) for i, n in enumerate(pool)),
                    reverse=True)
    best_s, _, best_n = scored[0]
    if best_s >= MATCH_MIN:
        ties = [n for s, _, n in scored if s >= best_s - TIE_MARGIN]
        if len(ties) > 1:
            # One name that IS what he said (every word, or every word once
            # filler like "music" / "shuffle" / "some" is dropped) beats a
            # longer name that merely starts with it: "some indie music from
            # my indie" -> "Indie", never a tie with "Indie Classics".
            for floor in (_PL_EXACT, _PL_KEY_EQUAL):
                sure = [n for s, _, n in scored if s >= floor]
                if len(sure) == 1:
                    return PlaylistMatch(sure[0], best_s, "match", (sure[0],))
                if sure:
                    break
            return PlaylistMatch(None, best_s, "ambiguous", tuple(ties[:3]))
        return PlaylistMatch(best_n, best_s, "match", (best_n,))
    closest = tuple(n for s, _, n in scored[:3] if s >= 0.3)
    if best_s >= WEAK_MIN:
        return PlaylistMatch(None, best_s, "weak", closest)
    return PlaylistMatch(None, best_s, "none", closest)


# ── the playlist cache (data/apple_playlists.json, git-ignored) ─────────────
_CACHE_FILE = "apple_playlists.json"


def playlist_cache_path() -> str:
    from core import paths as _paths
    return os.path.join(_paths.data_dir(), _CACHE_FILE)


def save_playlist_cache(names, path=None, now=None) -> bool:
    """Keep the library's playlist names (refreshed on every Apple Music page
    JARVIS reads). Nothing written for an empty list. Never raises."""
    try:
        lst = []
        for n in names or ():
            n = str(n or "")
            if n.strip() and n not in lst:
                lst.append(n)
        if not lst:
            return False
        p = path or playlist_cache_path()
        old = load_playlist_cache(path=p)
        links = load_playlist_links(path=p)
        tmp = p + ".tmp"
        data = {"names": lst, "count": len(lst),
                "updated": float(time.time() if now is None else now)}
        if links:
            data["links"] = links
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        if old != lst:
            print(f"  [media-uia] library playlists noted: {len(lst)}",
                  flush=True)
        return True
    except Exception:
        return False


def load_playlist_cache(path=None) -> list:
    """The cached library playlist names ([] when none). Never raises."""
    try:
        with open(path or playlist_cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        names = data.get("names") if isinstance(data, dict) else None
        return [str(n) for n in names or () if str(n or "").strip()]
    except Exception:
        return []


def load_playlist_links(path=None) -> dict:
    """{playlist name: its https://music.apple.com/ URL} kept from the grid
    tiles' links ({} when none). Never raises."""
    try:
        with open(path or playlist_cache_path(), encoding="utf-8") as f:
            data = json.load(f)
        links = data.get("links") if isinstance(data, dict) else None
        # Round 3: a kept ".../all-playlists/#" (no playlist page) is
        # skipped - is_playlist_url.
        return {str(k): str(v) for k, v in (links or {}).items()
                if str(k or "").strip() and is_playlist_url(v)}
    except Exception:
        return {}


def forget_playlist_link(name, path=None) -> bool:
    """Drop the kept link of playlist ``name`` (its exact key) from the
    playlist cache - round 2 review: a kept link whose page did not turn
    out to be that playlist (a wrong tile, a playlist deleted and made
    again) is never used again. True when one was dropped. Never raises."""
    try:
        key = str(name or "")
        p = path or playlist_cache_path()
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        links = data.get("links") if isinstance(data, dict) else None
        if not isinstance(links, dict) or key not in links:
            return False
        links.pop(key, None)
        data["links"] = links
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        print("  [media-uia] dropped a kept playlist link that did not open "
              "its playlist", flush=True)
        return True
    except Exception:
        return False


def save_playlist_links(links, path=None) -> bool:
    """Add ``links`` ({name: Apple Music URL}) to the playlist cache
    (data/apple_playlists.json, git-ignored), keeping its names. Round 2:
    a playlist whose URL is known opens its own page next time - no
    sidebar, no grid. True when something new was written. Never raises."""
    try:
        new = {str(k): str(v).strip() for k, v in (links or {}).items()
               if str(k or "").strip() and is_playlist_url(v)}
        if not new:
            return False
        p = path or playlist_cache_path()
        old = load_playlist_links(path=p)
        merged = dict(old)
        merged.update(new)
        if merged == old:
            return False
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        data["links"] = merged
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        print(f"  [media-uia] playlist links noted: {len(merged)}",
              flush=True)
        return True
    except Exception:
        return False
