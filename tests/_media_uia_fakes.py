"""Fake UI Automation pages for core.media_uia and the monolith's music flows
(v3.0.38). No COM, no real windows: core.uia_host runs every job against a
FakeMediaUia through uia_host.set_backend, and a fake comtypes.gen module
supplies the InvokePattern interface the invoke job asks for.

A FakePage is one window: its web Document's (control type, name) items in
page order, a title, and callbacks run when an element is invoked (a sidebar
playlist navigates, a "Play" starts the fake media session). Every name here
is invented.
"""
from __future__ import annotations

import contextlib
import sys
import types
from unittest import mock

BUTTON, HYPERLINK, LISTITEM, DOCUMENT = 50000, 50005, 50007, 50030
P_CTYPE, P_NAME = 30003, 30005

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


def apple_page(playlists, *main):
    """An Apple Music page: the sidebar (with ``playlists``), the player
    bar, then the page's own ``main`` items ((ctype, name) pairs)."""
    return (buttons(*APPLE_SIDEBAR_HEAD) + buttons(*playlists)
            + buttons(*APPLE_PLAYER_BAR) + list(main))


class FakePage:
    def __init__(self, items=(), doc=True, title="", doc_after=0):
        self.items = list(items)
        self.doc = doc
        self.title = title
        self.doc_after = doc_after      # Document lookups before it shows
        self.doc_lookups = 0
        self.invoked = []
        self.on_invoke = {}             # name -> callable(page)
        self.live_names = {}            # name -> CurrentName override


class _Null:
    def __bool__(self):
        return False


class _Arr:
    def __init__(self, els):
        self._els = els
        self.Length = len(els)

    def GetElement(self, i):
        return self._els[i]


class _El:
    def __init__(self, page, ctype, name):
        self.page, self.ctype, self.name = page, ctype, name

    def GetCachedPropertyValue(self, pid):
        return {P_NAME: self.name, P_CTYPE: self.ctype}.get(pid)

    @property
    def CurrentName(self):
        return self.page.live_names.get(self.name, self.name)

    def GetCurrentPattern(self, pid):
        return self if pid == 10000 else _Null()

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


class _Doc:
    def __init__(self, page):
        self.page = page

    def FindAllBuildCache(self, scope, cond, cache_request):
        want = _ctypes_in(cond)
        return _Arr([_El(self.page, c, n) for c, n in self.page.items
                     if c in want])

    def FindFirst(self, scope, cond):
        try:
            _, (_, _, ct), (_, _, name) = cond
        except Exception:
            return _Null()
        for c, n in self.page.items:
            if c == ct and n == name:
                return _El(self.page, c, n)
        return _Null()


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
