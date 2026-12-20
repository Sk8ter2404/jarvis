"""Read the Windows "now playing" media session (SMTC).

SMTC = System Media Transport Controls, the OS-level now-playing that Chrome,
Spotify, the Apple Music app, YouTube, VLC, etc. all report to (it is what
powers the media flyout shown when you press the keyboard play/pause key).
Reading it is source-agnostic and far more reliable than scraping a browser
window title (which yields the useless "Apple Music: Apple Music").

Backed by the WinRT ``Windows.Media.Control`` projection
(``winrt-Windows.Media.Control``, matched to the installed ``winrt-runtime``).
Everything degrades to ``None`` when winrt / Windows / a live session is absent,
so the tray label and the ``now_playing`` action still render on any machine
(CI / Linux, a box without the projection, or when nothing is playing).

No background thread: ``get_now_playing()`` reads synchronously on demand and
caches the result for ~2s, so the (right-click) tray label and the occasional
voice action stay cheap without leaking a daemon into the test suite. (Each
read runs on a short-lived worker thread that the caller joins -- see
``_default_reader`` -- so the CALLER's thread never touches WinRT.)
"""
from __future__ import annotations

import asyncio
import re
import threading
import time
import unicodedata

# Seconds a snapshot is reused before the next on-demand SMTC read.
_REFRESH_INTERVAL = 2.0
# Longest a caller waits for one SMTC read before treating it as "nothing
# playing" (fail-open, same as a failed read).
_READ_TIMEOUT_S = 1.5
# The in-flight read, shared by concurrent callers: [thread, result box,
# time.monotonic() it started]. Guarded by _reader_lock.
_reader_state: list = [None, None, 0.0]
_reader_lock = threading.Lock()
# 2026-10-01 (review): a read that hangs past the budget used to be silent -
# while its worker stays alive every caller gets None at once, so a wedged
# WinRT read turned the media-playing refusal off for the session with no
# trace. Each kind of hung-read line ("exceeded", "reused", "returned") is
# printed at most once per this many seconds (stdout = the session log).
_HUNG_LOG_GAP_S = 600.0
_hung_logged_at: dict = {}        # kind -> time.monotonic() last printed

_snapshot: dict | None = None      # last read {app,title,artist,status,playing} or None
_last_read = 0.0
_lock = threading.Lock()
_available: bool | None = None     # tri-state cache of the winrt import probe

# Windows.Media.Control.GlobalSystemMediaTransportControlsSessionPlaybackStatus
_STATUS_NAMES = {
    0: "closed", 1: "opened", 2: "changing",
    3: "stopped", 4: "playing", 5: "paused",
}


def _winrt_available() -> bool:
    """True iff the SMTC projection imports (probed once, then cached). Tests
    pin ``_available`` directly to stay deterministic across platforms."""
    global _available
    if _available is None:  # pragma: no cover - platform/env dependent
        try:
            from winrt.windows.media.control import (
                GlobalSystemMediaTransportControlsSessionManager as _M,
            )
            # Probe only. pyflakes ignores `# noqa` AND a `del` inside an `if`,
            # so the name is read instead — a class, so this is always True
            # once the import succeeds (2026-10-02, CI lints core/).
            _available = _M is not None
        except Exception:
            _available = False
    return _available


def _clean_app(aumid: str) -> str:
    """Map a raw AppUserModelID to a short, friendly source name."""
    a = (aumid or "").split("!")[0].split("_")[0]
    low = a.lower()
    if "chrome" in low:
        return "Chrome"
    if "msedge" in low or "edge" in low:
        return "Edge"
    if "firefox" in low or "308046b0af4a39cb" in low:
        return "Firefox"
    if "spotify" in low:
        return "Spotify"
    if "applemusic" in low or "apple.music" in low:
        return "Apple Music"
    if "itunes" in low:
        return "iTunes"
    if "vlc" in low:
        return "VLC"
    if "zune" in low or "music" in low:
        return "Media Player"
    return a or "media"


async def _read_session_async() -> "dict | None":  # pragma: no cover - winrt-only
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as MGR,
    )
    mgr = await MGR.request_async()
    cur = mgr.get_current_session()
    cur_id = cur.source_app_user_model_id if cur is not None else None
    infos = []
    # 2026-12-11 (Phase A step 7): every session, so a PLAYING music
    # session wins over a paused OS "current" one (pick_now_playing).
    for s in list(mgr.get_sessions()):
        try:
            props = await s.try_get_media_properties_async()
            pb = s.get_playback_info()
            status = _STATUS_NAMES.get(int(pb.playback_status), "unknown")
            infos.append({
                "app": _clean_app(s.source_app_user_model_id),
                "title": (props.title or "").strip(),
                "artist": (props.artist or "").strip(),
                # 2026-10-01: lets music_status tell the Apple Music web
                # player (a song: artist + album) from a browser video.
                "album": (props.album_title or "").strip(),
                "status": status,
                "playing": status == "playing",
                "current": s.source_app_user_model_id == cur_id,
            })
        except Exception:
            continue
    return pick_now_playing(infos)


def _default_reader() -> "dict | None":
    """Synchronous one-shot SMTC read on a private event loop, run on a
    short-lived worker thread that the caller joins for up to _READ_TIMEOUT_S.

    2026-10-01: the background-audio gate calls this from the MAIN loop
    thread (a COM STA). There every WinRT read raised a handled
    RPC_E_WRONG_THREAD (0x8001010e) about twice, and faulthandler wrote a
    ~40 KB all-threads dump to logs/crash_traces.log for each one: 8,914 such
    dumps, 368 MB, burying the real native crashes. The same read from a
    worker thread (the ambient-learn daemon) produced none. A caller that
    finds a read already in flight waits for THAT read (within the same
    budget) instead of stacking another; a read that has outlived the budget
    is not waited on again - None (not playing), as a timed-out read is.
    Both cases are logged (rate-limited, _note_hung_read)."""
    with _reader_lock:
        t, box, started = _reader_state
        if t is None or not t.is_alive():
            box = {}
            started = time.monotonic()
            t = threading.Thread(target=_run_read, args=(box, started),
                                 name="smtc-read", daemon=True)
            _reader_state[:] = [t, box, started]
            t.start()
    left = _READ_TIMEOUT_S - (time.monotonic() - started)
    if left > 0:
        t.join(left)
        if t.is_alive():
            _note_hung_read("exceeded", started)
    elif t.is_alive():
        _note_hung_read("reused", started)
    return box.get("v")


def _note_hung_read(kind: str, started: float) -> None:
    """Print one rate-limited line about a slow SMTC read. NEVER raises."""
    try:
        now = time.monotonic()
        with _reader_lock:
            last = _hung_logged_at.get(kind, 0.0)
            if last and (now - last) < _HUNG_LOG_GAP_S:
                return
            _hung_logged_at[kind] = now
        age = now - started
        if kind == "returned":
            print(f"  [media] the SMTC read returned after {age:.1f}s "
                  f"(budget {_READ_TIMEOUT_S:.1f}s); media state is live again.")
        else:
            how = ("a caller found it still running"
                   if kind == "reused" else "it ran out its budget")
            print(f"  [media] the SMTC read has been running {age:.1f}s "
                  f"({how}; budget {_READ_TIMEOUT_S:.1f}s) - media reads as "
                  f"NOT playing until it returns.")
    except Exception:
        pass


def _run_read(box: dict, started: float = 0.0) -> None:
    """Worker-thread body for _default_reader: one SMTC read into box["v"]."""
    loop = asyncio.new_event_loop()
    try:
        box["v"] = loop.run_until_complete(_read_session_async())
    except Exception:
        box["v"] = None
    finally:
        loop.close()
        if started and (time.monotonic() - started) > _READ_TIMEOUT_S:
            _note_hung_read("returned", started)


def _refresh_once(reader=None) -> "dict | None":
    """Read once via ``reader`` (defaults to the real SMTC read) and update the
    cached snapshot + timestamp. Never raises — a failed read clears it."""
    global _snapshot, _last_read
    try:
        snap = (reader or _default_reader)()
    except Exception:
        snap = None
    if snap is not None and not isinstance(snap, dict):
        snap = None
    with _lock:
        _snapshot = snap
        _last_read = time.time()
    return snap


def get_now_playing() -> "dict | None":
    """Best-effort current media session as a dict, or ``None``.

    Keys: ``app``, ``title``, ``artist``, ``status``, ``playing``. Returns a
    copy of the cached snapshot when it is younger than ``_REFRESH_INTERVAL``,
    else does one synchronous SMTC read. ``None`` when winrt is unavailable or
    nothing is playing."""
    if not _winrt_available():
        with _lock:
            return dict(_snapshot) if _snapshot else None
    with _lock:  # pragma: no cover - winrt-only
        fresh = _last_read > 0 and (time.time() - _last_read) < _REFRESH_INTERVAL
        cached = dict(_snapshot) if _snapshot else None
    if fresh:  # pragma: no cover - winrt-only
        return cached
    snap = _refresh_once()  # pragma: no cover - winrt-only
    return dict(snap) if snap else None  # pragma: no cover - winrt-only


# ─── Transport: pause / play / skip ON a chosen session ────────────────────
#
# 2026-10-01 (B029). pause_music / resume_music / next_song / previous_song
# used to press the OS media keys (playpause / nexttrack / prevtrack). Those
# are blind TOGGLES aimed at whatever Windows considers the "current" session:
# with the Apple Music app merely running, "pause the music" toggled an HBO
# video in Chrome, "pause" on a paused player STARTED it, "resume" on a
# playing one paused it, and "next song" skipped the video's episode. SMTC can
# instead call the idempotent TryPause / TryPlay / TrySkip* on ONE session we
# pick by its real state, so pause can only ever pause and resume can only
# ever resume (the repo's NEVER TOGGLE BLIND rule, applied to transport).

_TRANSPORT_OPS = ("pause", "play", "next", "prev")
# How long an action thread waits for one SMTC transport call.
_TRANSPORT_TIMEOUT_S = 3.0
# Friendly app names (see _clean_app) that are web browsers. A browser
# session is whatever its active media tab is: the Apple Music web player,
# or an HBO / YouTube video.
_BROWSER_APPS = frozenset({"Chrome", "Edge", "Firefox"})
_BROWSER_AUMID_HINTS = ("brave", "opera", "vivaldi", "chromium")
# The Microsoft-Store Apple Music app's friendly name (from _clean_app).
_STORE_APP = "Apple Music"


def _is_browser_app(app) -> bool:
    a = str(app or "")
    return a in _BROWSER_APPS or any(h in a.lower() for h in _BROWSER_AUMID_HINTS)


def _fold(text) -> str:
    """Lower-case, NBSP -> space, invisible format characters (the U+200E
    the web player puts in its tab title) dropped, whitespace collapsed."""
    t = str(text or "").replace("\xa0", " ")
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")
    return " ".join(t.lower().split())


def is_web_player_session(info: dict, web_player_titles=()) -> bool:
    """True when a BROWSER media session is the Apple Music web player (the
    owner's music player), not a video playing in the same browser. Pure.

    2026-10-01 (actions-a review): the transport chooser counted only the
    Store app as "the music", so with the live session shape [Store app
    opened, Chrome playing] "next song" still skipped whatever Chrome played
    (an HBO / YouTube video: the next episode), and a PAUSED web player read
    as "nothing playing". Either piece of evidence is enough:
      * the session publishes a SONG: an artist AND an album (the web player
        sets both in its media metadata; a video publishes no album, and the
        live Chrome video read on 2026-10-01 published neither);
      * its title appears in a live Apple Music web-player window title
        (``web_player_titles``: the tab title carries the playing track).
    """
    if not _is_browser_app(info.get("app")):
        return False
    if (info.get("artist") or "").strip() and (info.get("album") or "").strip():
        return True
    title = _fold(info.get("title"))
    return bool(title) and any(title in _fold(t) for t in web_player_titles or ())


# ─── Music videos (2026-12-11) ─────────────────────────────────────────────
# A live turn "next song" refused with "what's playing in Chrome doesn't look
# like music" while the AC/DC video JARVIS himself had started played: a
# YouTube video publishes the CHANNEL as the artist ("acdcVEVO") and no album,
# so is_web_player_session said no. These markers say "a song" on YouTube:
# a "...VEVO" or "<Artist> - Topic" channel, a music.youtube.com page, or a
# bracketed packaging tag ("(Official 4K Video)", "[Official Audio]",
# "(Lyric Video)"). "(Official Trailer)" / "Episode 3" are not music.
_MUSIC_TAG_RE = re.compile(
    r"[(\[]\s*(?:"
    r"official\s+(?:(?:4k|hd|hq)\s+)?(?:music\s+)?"
    r"(?:video|audio|visuali[sz]er|lyric\s+video|lyrics?)"
    r"|(?:official\s+)?lyrics?(?:\s+video)?"
    r"|(?:official\s+)?audio"
    r"|(?:official\s+)?(?:music\s+)?visuali[sz]er"
    r"|(?:official\s+)?(?:4k\s+|hd\s+)?music\s+video"
    r")\s*[)\]]", re.IGNORECASE)
_VEVO_RE = re.compile(r"vevo\s*$", re.IGNORECASE)
_TOPIC_RE = re.compile(r"\s+-\s*topic\s*$", re.IGNORECASE)


def is_music_video_title(title, channel="") -> bool:
    """True when a video's title / channel carry a music-video marker (see
    _MUSIC_TAG_RE, _VEVO_RE, _TOPIC_RE) or name music.youtube.com. Pure;
    never raises."""
    try:
        t = str(title or "")
        c = str(channel or "").strip()
        if c and (_VEVO_RE.search(c) or _TOPIC_RE.search(c)):
            return True
        if "music.youtube.com" in t.lower():
            return True
        return bool(_MUSIC_TAG_RE.search(t))
    except Exception:
        return False


def looks_like_music_video(info) -> bool:
    """True when a BROWSER media session looks like a song on YouTube (see
    is_music_video_title over its title and artist = the channel). Pure."""
    try:
        if not isinstance(info, dict) or not _is_browser_app(info.get("app")):
            return False
        return is_music_video_title(info.get("title"), info.get("artist"))
    except Exception:
        return False


def is_music_session(info: dict, web_player_titles=()) -> bool:
    """A browser session that is music: the Apple Music web player (or a
    title JARVIS started, passed in ``web_player_titles``) or a music video.
    Pure."""
    return (is_web_player_session(info, web_player_titles)
            or looks_like_music_video(info))


# ─── Media JARVIS started (2026-12-11) ─────────────────────────────────────
_STARTED_MAX = 5


def note_started_media(title, now=None) -> None:
    """Remember a video title JARVIS just started (core.state.
    _jarvis_started_media_titles, newest last, at most 5). Never raises."""
    try:
        t = " ".join(str(title or "").split())
        if not t:
            return
        from core import state as _state
        lst = _state._jarvis_started_media_titles
        lst.append((t, float(time.time() if now is None else now)))
        del lst[:-_STARTED_MAX]
        # Kept across restarts too (Phase A step 7).
        note_last_player(t, now=now)
    except Exception:
        pass


def recent_started_titles(max_age_s, now=None) -> tuple:
    """The started titles younger than ``max_age_s`` seconds, newest first.
    Never raises."""
    try:
        from core import state as _state
        t_now = float(time.time() if now is None else now)
        age = float(max_age_s)
        return tuple(t for t, at in reversed(list(
            _state._jarvis_started_media_titles))
            if t and 0 <= t_now - float(at) <= age)
    except Exception:
        return ()


# ─── A clean "what's playing" (2026-12-11) ─────────────────────────────────
# A live turn "whats playing" read "AC/DC - Back In Black (Official 4K Video)
# by acdcVEVO". A bracket group made only of these words is packaging, not
# part of the song's name ("(Live at Wembley)", "(feat. X)" stay).
_PACKAGING_WORDS = frozenset({
    "official", "video", "audio", "music", "lyric", "lyrics", "visualizer",
    "visualiser", "4k", "hd", "hq", "remaster", "remastered", "explicit",
    "mv", "clip", "videoclip",
})
_BRACKET_GROUP_RE = re.compile(r"\s*(?:\(([^()]*)\)|\[([^\[\]]*)\])")
_DASH_SPLIT_RE = re.compile(r"\s+[-–—]\s+")


def _alnum(text) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def _drop_packaging(title: str) -> str:
    def _sub(m):
        body = m.group(1) if m.group(1) is not None else m.group(2)
        words = re.findall(r"[a-z0-9]+", (body or "").lower())
        if not words:
            return m.group(0)
        remaster = any(w.startswith("remaster") for w in words)
        if all(w in _PACKAGING_WORDS or (remaster and re.fullmatch(r"\d{4}", w))
               for w in words):
            return ""
        return m.group(0)
    return " ".join(_BRACKET_GROUP_RE.sub(_sub, title).split())


def clean_now_playing(title, artist) -> "tuple[str, str]":
    """(title, artist) fit to say aloud: packaging bracket groups off the
    title, a trailing "VEVO" / " - Topic" off the channel, and a YouTube
    "Artist - Song" title split when the channel is empty, a VEVO channel or
    the same name as the left side. Pure; never raises."""
    raw_t = " ".join(str(title or "").split())
    raw_a = " ".join(str(artist or "").split())
    try:
        t = _drop_packaging(raw_t) or raw_t
        vevo = bool(raw_a and _VEVO_RE.search(raw_a))
        topic = bool(raw_a and _TOPIC_RE.search(raw_a))
        a = _TOPIC_RE.sub("", raw_a) if topic else raw_a
        if vevo:
            a = _VEVO_RE.sub("", a)
        a = a.strip(" -")
        parts = _DASH_SPLIT_RE.split(t, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            left, right = parts[0].strip(), parts[1].strip()
            same = bool(a) and _alnum(left) == _alnum(a)
            if not raw_a or same or (vevo and not topic):
                return right, left
        return t, a
    except Exception:
        return raw_t, raw_a


def choose_transport_target(sessions: list, op: str, assume_music: bool = False
                            ) -> "tuple[str, int | None]":
    """Pick which session ``op`` acts on. Pure, so it is tested on any OS.

    ``sessions``: one dict per SMTC session, ``{"app", "status", "current",
    "music"}`` (``status`` from ``_STATUS_NAMES``; ``current`` = it is the OS
    current session; ``music`` = ``"web"`` for the Apple Music web player,
    ``"app"`` for the Store app, else falsy). Returns ``(outcome, index)``:
    ``("go", i)`` to act on session ``i``; ``("already", i)`` when the request
    is already true of session ``i`` (pause with nothing playing but
    something paused; resume while something plays); ``("not_music", i)``
    when next/prev would only skip a browser session that isn't the music (a
    video, never skipped on "next song"); or ``("none", None)``.

    The music player always wins: the web player first (the owner's player),
    the Store app only when no web-player session fits; then the OS current
    session; then list order.

    ``assume_music`` (2026-12-11, LIVE 93/109/136): his words this turn said
    song / track / music ("skip this song"), so for next / prev a browser
    session counts as the music even without a marker - he named it.
    """
    rank = {"web": 0, "app": 1}

    def _best(pred):
        found = [(rank.get(s.get("music"), 2), not s.get("current"), i)
                 for i, s in enumerate(sessions) if pred(s)]
        return min(found)[2] if found else None

    playing = lambda s: s.get("status") == "playing"  # noqa: E731
    paused = lambda s: s.get("status") == "paused"    # noqa: E731
    music = lambda s: s.get("music") in rank           # noqa: E731
    if op == "pause":
        i = _best(playing)
        if i is not None:
            return "go", i
        i = _best(paused)
        return ("already", i) if i is not None else ("none", None)
    if op == "play":
        # Music already playing: never start a second player. A paused music
        # player wins even over another app's video: the owner said "resume
        # the MUSIC". Otherwise resume only when nothing at all is playing.
        i = _best(lambda s: music(s) and playing(s))
        if i is not None:
            return "already", i
        i = _best(lambda s: music(s) and paused(s))
        if i is not None:
            return "go", i
        i = _best(playing)
        if i is not None:
            return "already", i
        i = _best(paused)
        return ("go", i) if i is not None else ("none", None)
    # next / prev: "next SONG" means the music player (a playing one before a
    # paused one), then a playing non-browser player (Spotify, VLC ...).
    i = _best(lambda s: music(s) and playing(s))
    if i is None:
        i = _best(lambda s: music(s) and paused(s))
    if i is None:
        i = _best(lambda s: playing(s) and not _is_browser_app(s.get("app")))
    if i is not None:
        return "go", i
    # Only a browser session that isn't the web player is left: skipping it
    # would skip the video (the next episode). Say so instead.
    i = _best(lambda s: playing(s) and _is_browser_app(s.get("app")))
    if i is None:
        i = _best(lambda s: paused(s) and _is_browser_app(s.get("app")))
    if i is not None and assume_music:
        return "go", i
    return ("not_music", i) if i is not None else ("none", None)


# ─── Did the transport call really take? (2026-12-11, LIVE 123) ────────────
# "pause it" answered "paused Chrome, sir" while the track KEPT PLAYING: a
# frozen page (a "Leave site?" dialog) accepts TryPause and does nothing.
# After the call the session is read again (_VERIFY_WAIT_S, polled); a pause
# that is still playing, a resume still paused, or a skip whose title never
# changed is "stuck" - never "done".
_VERIFY_WAIT_S = 1.5
_VERIFY_POLL_S = 0.25


def transport_effect(op: str, before: dict, after: dict) -> str:
    """``"done"`` when the session state after the call shows ``op`` took,
    ``"stuck"`` when it plainly did not, ``"pending"`` while it may still
    land (keep polling). ``before`` / ``after``: ``{"status", "title"}``.
    Pure; never raises ("stuck" on garbage)."""
    try:
        b_title = _fold((before or {}).get("title"))
        a_status = str((after or {}).get("status") or "")
        a_title = _fold((after or {}).get("title"))
        if op == "pause":
            return "done" if a_status in ("paused", "stopped") else "pending"
        if op == "play":
            return "done" if a_status == "playing" else "pending"
        if op in ("next", "prev"):
            if a_title and a_title != b_title:
                return "done"
            return "pending"
        return "stuck"
    except Exception:
        return "stuck"


def _position_s(state) -> "float | None":
    try:
        v = (state or {}).get("position")
        return None if v is None else float(v)
    except Exception:
        return None


def settle_transport(op: str, before: dict, after: dict, verdict: str) -> str:
    """The final outcome once polling stopped on ``verdict``
    (transport_effect's last answer). A "previous" whose title never changed
    is "restarted" ONLY when the session's timeline shows the track went back
    to its start (position before / after, seconds) - otherwise "stuck",
    never "done" on faith (verifier 2026-12-11: a playing session whose
    title never changed was read back as "went back to <same title>").
    Pure; never raises ("stuck" on garbage)."""
    try:
        if verdict == "done":
            return "done"
        if op == "prev":
            b_pos, a_pos = _position_s(before), _position_s(after)
            if (b_pos is not None and a_pos is not None
                    and str((after or {}).get("status") or "") == "playing"
                    and a_pos + 1.0 < b_pos and a_pos <= 5.0):
                return "restarted"
        return "stuck"
    except Exception:
        return "stuck"


# Round 2 live retest (2026-12-14, R5): "skip this song" said "skipped to
# <A>" while the session went on to <B> a moment later - the first title
# change was taken as the answer. After a skip the title must hold this
# long (polled, up to _SKIP_SETTLE_MAX_S, never a second skip).
_SKIP_STABLE_S = 1.0
_SKIP_SETTLE_MAX_S = 3.5


async def _settle_after_skip(read_state, first: dict, sleep=None,
                             max_s: float = _SKIP_SETTLE_MAX_S,
                             stable_s: float = _SKIP_STABLE_S,
                             poll_s: float = _VERIFY_POLL_S) -> dict:
    """The session state once a skip's new title has HELD for ``stable_s``
    (``first``: the read that first showed the change; ``read_state``: an
    async re-read of the same session), or the last read after ``max_s``.
    Only reads - never calls the transport again. Never raises (``first``
    on an error)."""
    try:
        sleep = sleep or asyncio.sleep
        last = dict(first or {})
        title = _fold(last.get("title"))
        held, waited = 0.0, 0.0
        while waited < max_s and held < stable_s:
            await sleep(poll_s)
            waited += poll_s
            cur = await read_state()
            t = _fold((cur or {}).get("title"))
            if t and t != title:
                title, held = t, 0.0
                last = dict(cur)
            else:
                held += poll_s
                if t:
                    last = dict(cur)
        return last
    except Exception:
        return dict(first or {})


def no_next_outcome(status, span_s) -> str:
    """What a disabled next / previous means (round 2, R6: a PAUSED video
    was answered "That's a live stream"): ``"idle"`` when the session is not
    playing (nothing JARVIS can skip is playing), ``"no_next"`` (a live
    stream) only when it plays and its timeline has no end, ``"no_queue"``
    when it plays a track with an end but has nothing queued. ``span_s``:
    the timeline's end - start in seconds, None when unreadable. Pure."""
    try:
        if str(status or "") != "playing":
            return "idle"
        if span_s is None or float(span_s) <= 0:
            return "no_next"
        return "no_queue"
    except Exception:
        return "idle"


def _timeline_span_s(sess) -> "float | None":  # pragma: no cover - winrt-only
    """end - start of a WinRT session's timeline in seconds, or None."""
    try:
        tl = sess.get_timeline_properties()

        def _s(v):
            return (v.total_seconds() if hasattr(v, "total_seconds")
                    else float(getattr(v, "duration", v)) / 1e7)
        return _s(tl.end_time) - _s(tl.start_time)
    except Exception:
        return None


_last_transport: dict = {"title": "", "artist": "", "op": "",
                         "before_title": None}


def last_transport_title() -> str:
    """The title the last verified next / prev landed on ('' unknown)."""
    try:
        return str(_last_transport.get("title") or "")
    except Exception:
        return ""


def last_transport_before_title() -> "str | None":
    """The title the moved session showed BEFORE the last verified next /
    prev (v3.0.38), or None when the transport did not report it. Never
    raises."""
    try:
        v = _last_transport.get("before_title")
        return None if v is None else str(v)
    except Exception:
        return None


async def _transport_async(op: str, web_player_titles,
                           assume_music: bool = False):  # pragma: no cover - winrt-only
    """One SMTC transport call -> ``(outcome, app[, title])`` (see
    transport())."""
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as MGR,
    )
    mgr = await MGR.request_async()
    sessions = list(mgr.get_sessions())
    cur = mgr.get_current_session()
    cur_id = cur.source_app_user_model_id if cur is not None else None
    infos = []
    for s in sessions:
        status = _STATUS_NAMES.get(int(s.get_playback_info().playback_status),
                                   "unknown")
        info = {"app": _clean_app(s.source_app_user_model_id),
                "status": status,
                "current": s.source_app_user_model_id == cur_id}
        if _is_browser_app(info["app"]):
            try:
                props = await s.try_get_media_properties_async()
                info.update(title=(props.title or "").strip(),
                            artist=(props.artist or "").strip(),
                            album=(props.album_title or "").strip())
            except Exception:  # noqa: BLE001 - unreadable: not the web player
                pass
        info["music"] = ("app" if info["app"] == _STORE_APP else
                         "web" if is_music_session(info, web_player_titles)
                         else None)
        infos.append(info)
    outcome, idx = choose_transport_target(infos, op, assume_music)
    if idx is None:
        return outcome, None
    app = infos[idx]["app"]
    if outcome != "go":
        return outcome, app
    sess = sessions[idx]
    # A live stream publishes next / previous as disabled: say so instead
    # of "skipped" (Phase A step 7).
    if op in ("next", "prev"):
        try:
            ctl = sess.get_playback_info().controls
            enabled = (ctl.is_next_enabled if op == "next"
                       else ctl.is_previous_enabled)
            if not enabled:
                return (no_next_outcome(infos[idx].get("status"),
                                        _timeline_span_s(sess)), app)
        except Exception:
            pass

    async def _read_state():
        st = _STATUS_NAMES.get(
            int(sess.get_playback_info().playback_status), "unknown")
        title = artist = ""
        try:
            p = await sess.try_get_media_properties_async()
            title, artist = (p.title or "").strip(), (p.artist or "").strip()
        except Exception:
            pass
        pos = None
        try:
            tl = sess.get_timeline_properties()
            pv = tl.position
            pos = (pv.total_seconds() if hasattr(pv, "total_seconds")
                   else float(getattr(pv, "duration", pv)) / 1e7)
        except Exception:
            pos = None
        return {"status": st, "title": title, "artist": artist,
                "position": pos}

    before = await _read_state()
    call = {"pause": sess.try_pause_async, "play": sess.try_play_async,
            "next": sess.try_skip_next_async,
            "prev": sess.try_skip_previous_async}[op]
    ok = await call()
    if not ok:
        return "failed", app
    # Verify (LIVE 123): re-read THIS session until the change shows.
    waited, last = 0.0, {}
    while True:
        last = await _read_state()
        verdict = transport_effect(op, before, last)
        if verdict != "pending" or waited >= _VERIFY_WAIT_S:
            break
        await asyncio.sleep(_VERIFY_POLL_S)
        waited += _VERIFY_POLL_S
    if verdict == "done" and op in ("next", "prev"):
        # R5: answer with the title that SETTLED, not the first change.
        last = await _settle_after_skip(_read_state, last)
    verdict = settle_transport(op, before, last, verdict)
    if verdict == "stuck":
        return "stuck", app
    # v3.0.38: the title BEFORE the skip too - the monolith re-points its
    # "JARVIS's player" note only when the session that moved was that one.
    return (verdict, app, (last.get("title") or ""),
            (last.get("artist") or ""), (before.get("title") or ""))


def _default_transport(op: str, web_player_titles=(),
                       assume_music: bool = False):  # pragma: no cover - winrt-only
    """Run one SMTC transport call on a short-lived worker thread with its own
    event loop, so the WinRT call never runs on the caller's (possibly main)
    thread and a hung call can't freeze it. A timeout reports "failed" — never
    a fallback key press, which could double-act once the slow call lands.

    This really pauses / skips the owner's media, so the test suite's
    hermetic guard (tools/hermetic_guard.py) refuses it: an unpinned test
    can never reach it."""
    box: dict = {}

    def _run():
        loop = asyncio.new_event_loop()
        try:
            box["v"] = loop.run_until_complete(
                _transport_async(op, tuple(web_player_titles or ()),
                                 assume_music))
        except Exception as e:  # noqa: BLE001 - reported to the caller
            box["e"] = e
        finally:
            loop.close()

    t = threading.Thread(target=_run, name="smtc-transport", daemon=True)
    t.start()
    t.join(_TRANSPORT_TIMEOUT_S + _VERIFY_WAIT_S + _SKIP_SETTLE_MAX_S)
    if "e" in box:
        raise box["e"]
    return box.get("v", ("failed", None))


# "stuck": the session accepted the call but its state never changed (LIVE
# 123). "no_next": next / previous are disabled on a playing live stream;
# "idle": disabled on a session that is not playing (nothing JARVIS can
# skip plays); "no_queue": disabled on a playing track with nothing queued
# (round 2, no_next_outcome).
# "restarted": a previous that started the same track over, proved by the
# session's timeline (settle_transport).
_TRANSPORT_OUTCOMES = ("done", "already", "none", "failed", "not_music",
                       "stuck", "no_next", "restarted", "idle", "no_queue")


def transport(op: str, web_player_titles=(),
              runner=None, assume_music: bool = False
              ) -> "tuple[str, str | None] | None":
    """Pause / resume / skip the right media session, idempotently.

    ``op`` is one of ``"pause"``, ``"play"``, ``"next"``, ``"prev"``.
    ``web_player_titles``: the live Apple Music web-player window titles (see
    is_web_player_session). Returns ``(outcome, app)`` with outcome
    ``"done"`` (the session accepted it), ``"already"`` (pause on a paused
    player, resume while one plays), ``"not_music"`` (next/prev with only a
    browser video to skip, left alone), ``"none"`` (no media session fits)
    or ``"failed"`` (the session refused, the call errored or timed out).
    Returns ``None`` ONLY when the SMTC projection is unavailable (CI / Linux
    / no winrt), so the caller may use its legacy path. Never raises.
    ``runner(op, web_player_titles)`` is the test seam."""
    global _last_read
    if op not in _TRANSPORT_OPS:
        return ("failed", None)
    if runner is None:
        if not _winrt_available():
            return None
        runner = _default_transport  # pragma: no cover - winrt-only
    try:
        if assume_music:
            res = runner(op, tuple(web_player_titles or ()), assume_music=True)
        else:
            res = runner(op, tuple(web_player_titles or ()))
    except Exception as e:  # noqa: BLE001 - never raise into an action
        print(f"  [smtc] transport {op} failed: {type(e).__name__}: {e}",
              flush=True)
        return ("failed", None)
    if (not isinstance(res, tuple) or len(res) not in (2, 3, 4, 5)
            or res[0] not in _TRANSPORT_OUTCOMES):
        return ("failed", None)
    _last_transport.update(op=op, title="", artist="", before_title=None)
    if len(res) > 2 and res[0] in ("done", "restarted"):
        _last_transport.update(title=str(res[2] or ""),
                               artist=str(res[3] or "") if len(res) > 3 else "")
        if len(res) > 4:
            # v3.0.38: what the moved session showed BEFORE the skip
            # (None = not reported, '' = it had no title).
            _last_transport["before_title"] = str(res[4] or "")
    with _lock:  # the cached now-playing snapshot is stale after a transport
        _last_read = 0.0
    return res[0], res[1]


def now_playing_text(max_len: int = 60) -> "str | None":
    """One-line ``"Title — Artist"`` (em dash; ``" (paused)"`` suffix when
    paused), or ``None`` when nothing is playing / no title is known."""
    snap = get_now_playing()
    if not snap or not snap.get("title"):
        return None
    title, artist = clean_now_playing(snap["title"], snap.get("artist") or "")
    line = f"{title} — {artist}" if artist else title
    if snap.get("status") == "paused":
        line += " (paused)"
    if len(line) > max_len:
        line = line[: max_len - 1].rstrip() + "…"
    return line


# ─── Which session "now playing" means (2026-12-11, Phase A step 7) ───────
# LIVE 104: with everything paused, "what's playing right now" read a page
# title as playing. The OS "current" session can be a PAUSED one while a
# music session plays; the PLAYING music session wins.

def pick_now_playing(sessions) -> "dict | None":
    """The session a "what's playing" means, from every SMTC session
    ({app, title, artist, album, status, playing, current}): a PLAYING
    music session (the Store app, a web-player / music-video session, or the
    one JARVIS last started), then any playing session (the current one
    first), then the OS current session, then the first. Pure; never
    raises (None)."""
    try:
        rows = [s for s in (sessions or ()) if isinstance(s, dict)
                and (s.get("title") or s.get("status"))]
        if not rows:
            return None
        last = last_player()
        last_t = last.get("title") if last else ""

        def _musicish(s):
            if s.get("app") == _STORE_APP:
                return True
            if is_music_session(s):
                return True
            return bool(last_t) and titles_match(s.get("title"), last_t)

        playing = [s for s in rows if s.get("status") == "playing"]
        for pool in ([s for s in playing if _musicish(s)], playing,
                     [s for s in rows if s.get("current")], rows):
            if pool:
                best = sorted(pool, key=lambda s: not s.get("current"))[0]
                out = {k: v for k, v in best.items() if k != "current"}
                out["playing"] = out.get("status") == "playing"
                return out
        return None
    except Exception:
        return None


# ─── Title matching (pure) ────────────────────────────────────────────────
_STOP_WORDS = frozenset({"the", "a", "an", "of", "and", "by", "ft", "feat",
                         "official", "video", "audio", "music", "lyrics",
                         "lyric", "hd", "4k", "mix", "topic"})


def titles_match(a, b) -> bool:
    """True when two media titles name the same thing: one folded title
    contains the other, or most of the shorter one's real words are in the
    longer one. Pure; never raises."""
    try:
        fa, fb = _alnum(_fold(a)), _alnum(_fold(b))
        if not fa or not fb:
            return False
        if fa in fb or fb in fa:
            return True
        wa = {w for w in re.findall(r"[a-z0-9]+", _fold(a)) if w not in _STOP_WORDS}
        wb = {w for w in re.findall(r"[a-z0-9]+", _fold(b)) if w not in _STOP_WORDS}
        if not wa or not wb:
            return False
        small, big = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
        return len(small & big) / len(small) >= 0.6
    except Exception:
        return False


# ─── The player JARVIS last started, kept across restarts ─────────────────
# Phase A step 7: data/music_last_player.json. A restart used to forget the
# YouTube song JARVIS had put on, and "next song" refused it as "a video".
_LAST_PLAYER_FILE = "music_last_player.json"
# Older than this, the record no longer says "JARVIS's music".
LAST_PLAYER_MAX_AGE_S = 6 * 3600.0


def _last_player_path() -> str:
    import os
    from core import paths as _paths
    return os.path.join(_paths.data_dir(), _LAST_PLAYER_FILE)


def note_last_player(title, app="", service="", now=None, path=None) -> None:
    """Persist the music session JARVIS just started. Never raises."""
    try:
        import json
        import os
        t = " ".join(str(title or "").split())
        if not t:
            return
        p = path or _last_player_path()
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"title": t, "app": str(app or ""),
                       "service": str(service or ""),
                       "at": float(time.time() if now is None else now)}, f)
        os.replace(tmp, p)
    except Exception:
        pass


def last_player(max_age_s=None, now=None, path=None) -> dict:
    """The persisted last player ({title, app, service, at}) while younger
    than ``max_age_s`` (LAST_PLAYER_MAX_AGE_S), else {}. Never raises."""
    try:
        import json
        with open(path or _last_player_path(), encoding="utf-8") as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or not rec.get("title"):
            return {}
        age = float(time.time() if now is None else now) - float(rec.get("at", 0))
        limit = LAST_PLAYER_MAX_AGE_S if max_age_s is None else float(max_age_s)
        return rec if 0 <= age <= limit else {}
    except Exception:
        return {}


# ─── Session reads / ops for the quiet music player (Phase A step 5) ──────
# ``session_op(kind, arg)``:
#   "list"          -> [ {app, title, artist, album, status, current}, ... ]
#   "pause_titles"  -> how many PLAYING sessions whose title matches one of
#                      ``arg`` (titles) were paused - JARVIS's own player only
#   "play_title"    -> TryPlay on the paused session whose title matches
#                      ``arg`` (one title); True when it was asked
# The WinRT body is _default_session_op (the hermetic guard refuses it).

async def _session_op_async(kind: str, arg):  # pragma: no cover - winrt-only
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as MGR,
    )
    mgr = await MGR.request_async()
    cur = mgr.get_current_session()
    cur_id = cur.source_app_user_model_id if cur is not None else None
    rows = []
    for s in list(mgr.get_sessions()):
        try:
            props = await s.try_get_media_properties_async()
            st = _STATUS_NAMES.get(int(s.get_playback_info().playback_status),
                                   "unknown")
            rows.append((s, {"app": _clean_app(s.source_app_user_model_id),
                             "title": (props.title or "").strip(),
                             "artist": (props.artist or "").strip(),
                             "album": (props.album_title or "").strip(),
                             "status": st,
                             "current": s.source_app_user_model_id == cur_id}))
        except Exception:
            continue
    if kind == "list":
        return [info for _s, info in rows]
    if kind == "pause_titles":
        n = 0
        for s, info in rows:
            if info["status"] == "playing" and any(
                    titles_match(info["title"], t) for t in (arg or ())):
                if await s.try_pause_async():
                    n += 1
        return n
    if kind == "play_title":
        for s, info in rows:
            if info["status"] == "paused" and titles_match(info["title"], arg):
                return bool(await s.try_play_async())
        return False
    return None


def _default_session_op(kind: str, arg=None):  # pragma: no cover - winrt-only
    """Run one _session_op_async on a short-lived worker thread (the caller's
    thread never touches WinRT). Refused by the hermetic guard."""
    box: dict = {}

    def _run():
        loop = asyncio.new_event_loop()
        try:
            box["v"] = loop.run_until_complete(_session_op_async(kind, arg))
        except Exception as e:  # noqa: BLE001
            box["e"] = e
        finally:
            loop.close()

    t = threading.Thread(target=_run, name="smtc-session-op", daemon=True)
    t.start()
    t.join(_TRANSPORT_TIMEOUT_S)
    if "e" in box:
        raise box["e"]
    return box.get("v")


def session_op(kind: str, arg=None, runner=None):
    """One session read / op (see above). None when SMTC is unavailable or
    the call failed. ``runner(kind, arg)`` is the test seam. Never
    raises."""
    global _last_read
    if runner is None:
        if not _winrt_available():
            return None
        runner = _default_session_op  # pragma: no cover - winrt-only
    try:
        out = runner(kind, arg)
    except Exception as e:  # noqa: BLE001
        print(f"  [smtc] session op {kind} failed: {type(e).__name__}: {e}",
              flush=True)
        return None
    if kind != "list":
        with _lock:
            _last_read = 0.0
    return out


def pause_jarvis_media(extra_titles=(), runner=None) -> int:
    """Pause the player JARVIS himself started last (the started titles,
    the persisted last player and ``extra_titles``) before a new one starts
    (2026-12-11, LIVE 119: a YouTube video JARVIS had opened kept playing
    under every later song). Only a PLAYING session whose title matches is
    touched - never one of his own. How many were paused. Never raises."""
    try:
        titles = list(recent_started_titles(LAST_PLAYER_MAX_AGE_S))
        lp = last_player()
        if lp.get("title"):
            titles.append(lp["title"])
        titles += [t for t in (extra_titles or ()) if t]
        if not titles:
            return 0
        n = session_op("pause_titles", tuple(titles), runner=runner)
        n = int(n or 0)
        if n:
            print(f"  [music] paused JARVIS's previous player ({n})",
                  flush=True)
        return n
    except Exception:
        return 0


def _own_playing_match(own_playing_fn, rows, seen) -> "dict | None":
    """The playing browser session JARVIS's own window vouches for (see
    confirm_playing's ``own_playing_fn``), or None. Never raises."""
    if own_playing_fn is None:
        return None
    try:
        own = own_playing_fn() or (False, [])
        playing, frags = bool(own[0]), [str(f) for f in (own[1] or ())
                                         if str(f or "").strip()]
    except Exception:
        return None
    if not playing:
        return None
    fresh = None
    for s in rows or ():
        if (not isinstance(s, dict) or not _is_browser_app(s.get("app"))
                or s.get("status") != "playing"):
            continue
        if frags:
            fields = [s.get("artist"), s.get("title"), s.get("album")]
            if any(f and titles_match(f, fr) for f in fields
                   for fr in frags):
                return dict(s)
            continue
        key = (_fold(s.get("app")), _fold(s.get("title")))
        if s.get("title") and key not in seen and fresh is None:
            fresh = s
    return dict(fresh) if fresh is not None else None


# Seconds between TryPlay nudges on a paused match inside confirm_playing.
_NUDGE_EVERY_S = 2.0


def confirm_playing(title_hint, before=(), runner=None, wait_s: float = 10.0,
                    poll_s: float = 0.5, sleep=None,
                    strict: bool = False, any_of=(),
                    titles_fn=None, own_playing_fn=None) -> "dict | None":
    """Wait (up to ``wait_s``) for the music JARVIS just opened to show up
    as a media session and PLAY: a browser session whose title matches
    ``title_hint``, or one that was not in ``before`` (the session list
    taken before the open). A matching session that loaded paused gets a
    TryPlay, again every ``_NUDGE_EVERY_S`` while it stays paused (2026-12-12
    LIVE music test: one nudge can land before the player is ready). The
    playing session's dict, or None. Never raises.

    ``strict`` (v3.0.38: the song was pressed by its own name, so its title
    is KNOWN): only a session whose title matches ``title_hint`` counts -
    a stray new browser session is not this song.

    ``any_of`` / ``titles_fn`` (v3.0.38 review S1): more titles that are
    this play - the tracks a pressed playlist page lists, and (called every
    poll) what JARVIS's own player window shows now. When any is given only
    a session matching one of them counts (strict). With no title at all,
    a stray new session is NEVER nudged (TryPlay) - it may be a tab of his
    own.

    ``own_playing_fn`` (round 3, 2026-12-14 live: two playlists PLAYED and
    were closed as "not playing" - a playlist's tab title never names the
    track, so ``titles_fn`` had nothing to match): called every poll, it
    returns (playing, fragments) for JARVIS's OWN player window - its
    player bar shows pause, its LCD names the artist / album. While it says
    playing, a PLAYING browser session whose title, artist or album matches
    a fragment is this play; with no fragments read, a playing browser
    session that was not in ``before`` is. A tab of his own never flips
    JARVIS's window's bar, so the review-S1 rule still holds."""
    if sleep is None:
        sleep = time.sleep   # read at call time (tests patch time.sleep)
    extra = [str(t) for t in (any_of or ()) if str(t or "").strip()]
    strict = bool((strict and title_hint) or extra or titles_fn is not None)
    try:
        seen = {(_fold(s.get("app")), _fold(s.get("title")))
                for s in (before or ()) if isinstance(s, dict)}
        waited, nudged = 0.0, None
        while True:
            wants = ([title_hint] if title_hint else []) + extra
            if titles_fn is not None:
                try:
                    wants += [str(t) for t in (titles_fn() or ())
                              if str(t or "").strip()]
                except Exception:
                    pass
            rows = session_op("list", runner=runner) or []
            own = _own_playing_match(own_playing_fn, rows, seen)
            if own is not None:
                return own
            cand, matched = None, False
            for s in rows:
                if not isinstance(s, dict) or not _is_browser_app(s.get("app")):
                    continue
                if wants and any(titles_match(s.get("title"), w)
                                 for w in wants):
                    cand, matched = s, True
                    break
                if strict:
                    continue
                key = (_fold(s.get("app")), _fold(s.get("title")))
                if s.get("title") and key not in seen and cand is None:
                    cand = s
            if cand is not None and cand.get("status") == "playing":
                return dict(cand)
            if (cand is not None and (matched or title_hint)
                    and cand.get("status") == "paused"
                    and (nudged is None or waited - nudged >= _NUDGE_EVERY_S)):
                nudged = waited
                session_op("play_title", cand.get("title"), runner=runner)
            if waited >= wait_s:
                return None
            sleep(poll_s)
            waited += poll_s
    except Exception:
        return None
