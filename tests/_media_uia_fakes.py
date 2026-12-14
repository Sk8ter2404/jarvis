"""Fake UI Automation pages for core.media_uia and the monolith's music flows
(v3.0.38). No COM, no real windows: core.uia_host runs every job against a
FakeMediaUia through uia_host.set_backend, and a fake comtypes.gen module
supplies the InvokePattern interface the invoke job asks for.

A FakePage is one window: its web Document's (control type, name) items in
page order, a title, and callbacks run when an element is invoked (a sidebar
playlist navigates, a "Play" starts the fake media session). An item may
also carry its ClassName and whether it has an InvokePattern -
``el(ctype, name, cls, invoke)`` - and a page may fill in over reads
(``FakePage.fill``) or scroll (``FakePage.on_scroll``), the All Playlists
page's measured shape (v3.0.38 live retest 2026-12-14,
``apple_library_page``). Every name here is invented.
"""
from __future__ import annotations

import contextlib
import sys
import types
from unittest import mock

BUTTON, HYPERLINK, LISTITEM, DOCUMENT = 50000, 50005, 50007, 50030
P_CTYPE, P_NAME, P_AUTOMATION_ID, P_CLASS = 30003, 30005, 30011, 30012
P_VALUE = 30045

# An Apple Music page's sidebar and player bar (shape measured live
# 2026-12-13; the playlist names are invented).
APPLE_SIDEBAR_HEAD = ["Search", "Home", "New", "Radio", "Recently Added",
                      "Artists", "Albums", "Songs", "Music Videos",
                      "Made for You", "All Playlists"]
APPLE_PLAYER_BAR = ["MediaComponents.Playback.Shuffle", "PLAY", "PREVIOUS",
                    "NEXT", "MediaComponents.Playback.Repeat", "Mute"]


def buttons(*names):
    return [(BUTTON, n) for n in names]


def links(*names):
    return [(HYPERLINK, n) for n in names]


def el(ctype, name, cls="", invoke=True, value=""):
    """One item with its ClassName, whether it can be invoked and its
    Value (a link's URL)."""
    return (ctype, name, cls, invoke, value)


def apple_page(playlists, *main):
    """An Apple Music page: the sidebar (with ``playlists``), the player
    bar, then the page's own ``main`` items ((ctype, name) pairs)."""
    return (buttons(*APPLE_SIDEBAR_HEAD) + buttons(*playlists)
            + buttons(*APPLE_PLAYER_BAR) + list(main))


# The All Playlists page as measured live 2026-12-14 (names invented): the
# sidebar's links (class navigation-item__link, NO InvokePattern), then
# "Open in Music", an account menu button, the player bar (a plain "Shuffle"
# with no Invoke first, a renamed repeat button), then the grid: per tile a
# Hyperlink "<name>" / "<name>, <subtitle>" and a "Play <name>" Button.
NAV = "navigation-item__link svelte-x1"
TILE_PLAY = "play-button svelte-x2 play-button--platter"
TILE_LINK = "product-lockup__link svelte-x3"
APPLE_LIBRARY_TAIL = [
    el(BUTTON, "Open in Music", "native-cta__button"),
    el(BUTTON, "Acct Menu", "contextual-menu__trigger", invoke=False),
    el(BUTTON, "Shuffle", "button--shuffle", invoke=False),
    el(BUTTON, "PREVIOUS", "skip__button"),
    el(BUTTON, "PLAY", "playback-play__play"),
    el(BUTTON, "NEXT", "skip__button"),
    el(BUTTON, "Repeat", "button--repeat", invoke=False),
    el(BUTTON, "Mute", "chrome-volume__button"),
]


def apple_library_page(sidebar, grid=(), subtitles=None, urls=None):
    """The measured All Playlists page: ``sidebar`` playlists (none yet =
    the library still loading), then the tail, then a grid tile per
    ``grid`` name (default: the sidebar's); ``urls`` {name: URL} gives a
    tile link its Value."""
    subtitles = subtitles or {}
    urls = urls or {}
    items = [el(BUTTON, n, NAV, invoke=False)
             for n in APPLE_SIDEBAR_HEAD + list(sidebar)]
    items += APPLE_LIBRARY_TAIL
    for n in grid:
        sub = subtitles.get(n)
        items.append(el(HYPERLINK, f"{n}, {sub}" if sub else n, TILE_LINK,
                        value=urls.get(n, "")))
        items.append(el(BUTTON, f"Play {n}", TILE_PLAY))
        items.append(el(BUTTON, "More", "contextual-menu__trigger",
                        invoke=False))
    return items


class FakePage:
    def __init__(self, items=(), doc=True, title="", doc_after=0):
        self.items = list(items)
        self.doc = doc
        self.title = title
        self.doc_after = doc_after      # Document lookups before it shows
        self.doc_lookups = 0
        self.invoked = []
        self.defaulted = []             # LegacyIAccessible default actions
        self.toggled = []               # TogglePattern.Toggle() calls
        self.on_invoke = {}             # name -> callable(page)
        self.live_names = {}            # name -> CurrentName override
        self.reads = 0                  # FindAllBuildCache calls so far
        self.fill = []                  # [(after n reads, items), ...]
        self.scroller = False           # has the grid's ScrollPattern
        self.scrolled = []              # percents scrolled to
        self.on_scroll = None           # callable(page, percent)


class _Null:
    def __bool__(self):
        return False


class _Arr:
    def __init__(self, els):
        self._els = els
        self.Length = len(els)

    def GetElement(self, i):
        return self._els[i]


def _parts(item):
    """(ctype, name, class, invokable, value) of a 2-, 4- or 5-item page
    entry."""
    if len(item) >= 5:
        return item[0], item[1], item[2], item[3], item[4]
    if len(item) >= 4:
        return item[0], item[1], item[2], item[3], ""
    return item[0], item[1], "", True, ""


class _Legacy:
    """LegacyIAccessible: DoDefaultAction is RECORDED only (page.defaulted)
    - round 3 (2026-12-14, probed live): on Apple's sidebar links it was a
    silent no-op on a shown window, so it never navigates here either (the
    round 2 tests passed for the wrong reason when it did)."""

    def __init__(self, el):
        self.el = el

    def QueryInterface(self, iface):
        return self

    def DoDefaultAction(self):
        self.el.page.defaulted.append(self.el.name)


class _Toggle:
    """TogglePattern (10015) - on the sidebar's links (class
    navigation-item__link) and the player bar's "Shuffle" (button--shuffle),
    as measured live. Toggle() is recorded in page.toggled and runs the
    page's on_invoke callback (round 3, probed: a sidebar link's Toggle()
    navigates to its playlist)."""

    def __init__(self, el):
        self.el = el

    def QueryInterface(self, iface):
        return self

    def Toggle(self):
        page = self.el.page
        page.toggled.append(self.el.name)
        cb = page.on_invoke.get(self.el.name)
        if cb is not None:
            cb(page)


class _El:
    def __init__(self, page, ctype, name, cls="", invoke=True, value=""):
        self.page, self.ctype, self.name = page, ctype, name
        self.cls, self.invokable, self.value = cls, invoke, value

    def GetCachedPropertyValue(self, pid):
        return {P_NAME: self.name, P_CTYPE: self.ctype,
                P_CLASS: self.cls, P_VALUE: self.value}.get(pid)

    @property
    def CurrentName(self):
        return self.page.live_names.get(self.name, self.name)

    @property
    def CurrentClassName(self):
        return self.cls

    def GetCurrentPattern(self, pid):
        if pid == 10018:
            return _Legacy(self)
        if pid == 10015:
            toggles = str(self.cls or "").split()
            return _Toggle(self) if ("navigation-item__link" in toggles
                                     or "button--shuffle" in toggles) \
                else _Null()
        return self if (pid == 10000 and self.invokable) else _Null()

    def QueryInterface(self, iface):
        return self

    def Invoke(self):
        self.page.invoked.append(self.name)
        cb = self.page.on_invoke.get(self.name)
        if cb is not None:
            cb(self.page)


def _ctypes_in(cond):
    """The control types an (or of) property condition(s) asks for."""
    if isinstance(cond, tuple) and cond and cond[0] == "or":
        return _ctypes_in(cond[1]) | _ctypes_in(cond[2])
    if isinstance(cond, tuple) and cond[:2] == ("prop", P_CTYPE):
        return {cond[2]}
    return set()


class _Scroller:
    def __init__(self, page):
        self.page = page

    def GetCurrentPattern(self, pid):
        return self if pid == 10004 else _Null()

    def QueryInterface(self, iface):
        return self

    def SetScrollPercent(self, horizontal, vertical):
        self.page.scrolled.append(vertical)
        if self.page.on_scroll is not None:
            self.page.on_scroll(self.page, vertical)


class _Doc:
    def __init__(self, page):
        self.page = page

    def FindAllBuildCache(self, scope, cond, cache_request):
        page = self.page
        page.reads += 1
        for step in list(page.fill):
            if page.reads > step[0]:
                page.items = list(step[1])
                page.fill.remove(step)
        want = _ctypes_in(cond)
        return _Arr([_El(page, *_parts(i)) for i in page.items
                     if _parts(i)[0] in want])

    def _matches(self, cond):
        try:
            _, (_, _, ct), (_, _, name) = cond
        except Exception:
            return []
        return [_El(self.page, *_parts(i)) for i in self.page.items
                if _parts(i)[0] == ct and _parts(i)[1] == name]

    def FindAll(self, scope, cond):
        return _Arr(self._matches(cond))

    def FindFirst(self, scope, cond):
        if (isinstance(cond, tuple) and cond[:2] == ("prop", P_AUTOMATION_ID)
                and cond[2] == getattr(self.page, "scroller_id",
                                       "scrollable-page-override")):
            return _Scroller(self.page) if self.page.scroller else _Null()
        found = self._matches(cond)
        return found[0] if found else _Null()


class _Root:
    def __init__(self, page):
        self.page = page

    def FindFirst(self, scope, cond):
        if cond == ("prop", P_CTYPE, DOCUMENT):
            self.page.doc_lookups += 1
            if self.page.doc and self.page.doc_lookups > self.page.doc_after:
                return _Doc(self.page)
        return _Null()


class FakeMediaUia:
    """The UIA object: ElementFromHandle(hwnd) -> that FakePage's root."""

    def __init__(self, pages):
        self.pages = pages              # {hwnd: FakePage}

    def ElementFromHandle(self, hwnd):
        page = self.pages.get(int(hwnd))
        return _Root(page) if page is not None else _Null()

    def CreatePropertyCondition(self, pid, value):
        return ("prop", pid, value)

    def CreateOrCondition(self, a, b):
        return ("or", a, b)

    def CreateAndCondition(self, a, b):
        return ("and", a, b)

    def CreateCacheRequest(self):
        return types.SimpleNamespace(AddProperty=lambda pid: None)


@contextlib.contextmanager
def fake_uia(pages):
    """Run core.uia_host against FakeMediaUia(pages) (and a fake
    comtypes.gen.UIAutomationClient) inside the block; shows of a window
    are recorded in the yielded object's ``shown`` list, never real."""
    from core import media_uia, uia_host
    uia = FakeMediaUia(pages)
    uia.shown = []
    gen = types.ModuleType("comtypes.gen.UIAutomationClient")
    gen.IUIAutomationInvokePattern = object()
    gen.IUIAutomationScrollPattern = object()
    gen.IUIAutomationLegacyIAccessiblePattern = object()
    gen.IUIAutomationTogglePattern = object()
    pkg = types.ModuleType("comtypes.gen")
    pkg.UIAutomationClient = gen

    def _show(hwnd):
        uia.shown.append(hwnd)
        page = pages.get(int(hwnd))
        if page is not None and page.doc is False and getattr(
                page, "doc_on_show", False):
            page.doc = True
        return True
    with mock.patch.dict(sys.modules, {
            "comtypes.gen": pkg, "comtypes.gen.UIAutomationClient": gen}), \
            mock.patch.object(media_uia, "show_no_activate",
                              side_effect=_show):
        uia_host.set_backend(lambda: uia)
        try:
            yield uia
        finally:
            uia_host.set_backend(None)


# The player bar's state (round 3, 2026-12-14, probed live): its play button
# is "PLAY" (class playback-play__play) or, while the window plays, "PAUSE"
# (class playback-play__pause); the LCD names what plays in fragment Buttons
# (class lcd-meta-line__fragment: artist, album).
BAR_PLAY = el(BUTTON, "PLAY", "playback-play__play")
BAR_PAUSE = el(BUTTON, "PAUSE", "playback-play__pause")
LCD = "lcd-meta-line__fragment svelte-x4"


def set_bar(page, playing, *fragments):
    """Flip ``page``'s player bar to PAUSE (``playing``) or PLAY, and set
    its LCD fragments - in place, wherever the bar's button sits (a page
    without one gets it, plus the fragments, at the end)."""
    items = [i for i in page.items
             if not (len(i) >= 3 and ("lcd-meta-line__fragment"
                                      in str(i[2]).split()))]
    want = BAR_PAUSE if playing else BAR_PLAY
    out, done = [], False
    for i in items:
        if len(i) >= 3 and str(i[2]).split()[:1] in (
                ["playback-play__play"], ["playback-play__pause"]):
            out.append(want)
            out += [el(BUTTON, f, LCD) for f in fragments]
            done = True
            continue
        out.append(i)
    if not done:
        out.append(want)
        out += [el(BUTTON, f, LCD) for f in fragments]
    page.items = out
