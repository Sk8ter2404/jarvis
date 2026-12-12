"""command_chain_resolver — detect multi-step intents in a single utterance.

A user can say something like
  "play Michael Jackson and dim the lights and start a 45 minute focus timer"
and the LLM, given this as one ambiguous prompt, often drops one of the
intents or only emits a single [ACTION:] token. This module pre-resolves
the utterance: if it cleanly splits into 2+ recognized commands, each is
dispatched directly via the actions dict and a single consolidated
confirmation is returned for TTS. Anything that doesn't cleanly resolve
falls through to the LLM (the resolver returns None).

Public API:
  resolve_and_dispatch(utterance, actions) -> Optional[str]
      Returns a consolidated TTS confirmation if a chain was dispatched,
      else None (caller should fall through to the LLM as before).

  command_chain_resolver(utterance, available_actions) -> Optional[ChainResult]
      Pure resolution — splits and matches; does not execute. Useful for
      tests and for callers that want to inspect the plan before dispatch.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable

from core import streaming_search as _streaming_search
from core.failure_markers import FAILURE_MARKERS, TERMINAL_FAILURE_PREFIX
from core.lead_fillers import strip_lead_filler as _strip_lead_filler


# ──────────────────────────────────────────────────────────────────────────
#  TYPES
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class ChainStep:
    """One resolved intent within a chain."""
    action: str                    # action name in the ACTIONS dict
    arg: str                       # argument string for the action handler
    confirmation: str              # short phrase for the consolidated TTS line
    source: str                    # the raw segment from the utterance


@dataclass
class ChainResult:
    """Output of command_chain_resolver — the plan, not the execution."""
    steps: list[ChainStep] = field(default_factory=list)
    unknown: list[str]     = field(default_factory=list)   # unmatched segments


# ──────────────────────────────────────────────────────────────────────────
#  INTENT RULES
# ──────────────────────────────────────────────────────────────────────────
# Each rule binds one or more regex patterns to a target action name. The
# arg_fn turns the regex match into the string passed to the action.
# Rules are tried in order; first match wins. `requires_action` is the action
# name that must exist in the live ACTIONS dict for the rule to be eligible
# (defaults to the rule's `action`). Rules whose required action isn't loaded
# (skill not registered, etc.) are silently skipped.

_PUNCT_TAIL = re.compile(r"[.!?,;:]+\s*$")


def _strip(s: str) -> str:
    return _PUNCT_TAIL.sub("", s.strip())


def _arg_first_group(m: re.Match) -> str:
    g = m.group(1) if m.lastindex else ""
    return _strip(g) if g else ""


def _strip_play_filler(raw: str) -> str:
    """Drop a leading 'some ' / 'me some ' / 'me ' (original casing kept)."""
    raw_low = raw.lower()
    for filler in ("some ", "me some ", "me "):
        if raw_low.startswith(filler):
            raw = raw[len(filler):]
            break
    return raw.strip()


def _arg_play_music(m: re.Match) -> str:
    """Extract artist/song from 'play X' / 'put on X' / 'queue X'.

    If the user said 'play some <X>' or 'play me <X>', drop the filler so
    iTunes search gets the bare query.
    """
    # Preserve original casing where possible.
    return _strip_play_filler(_arg_first_group(m))


# A trailing "on <service>" names WHERE to play, so the request is not an
# Apple Music song search (2026-10-01). Without this rule the music rule took
# "play Stranger Things on Netflix" whole, and play_music resolved an iTunes
# SONG for "Stranger Things on Netflix" while the chain still said "music
# queued". Apple Music itself is deliberately absent: play_music already IS
# Apple Music.
_STREAMING_SERVICE_ALT = (
    r"netflix|you\s?tube|yt|spotify|hulu|disney(?:\s*\+|\s+plus)?"
    r"|(?:amazon\s+)?prime(?:\s+video)?|amazon|hbo(?:\s+max)?|max"
)


def _canon_streaming_service(svc: str) -> str:
    """Spoken service name → the _STREAMING_SERVICES key play_streaming takes.
    The video services resolve through the ONE verified table
    (core.streaming_search.canon_service, 2026-10-02); anything else
    (spotify) passes through as spoken."""
    s = re.sub(r"\s+", " ", (svc or "").strip().lower())
    return _streaming_search.canon_service(s) or s


def _arg_play_streaming(m: re.Match) -> str:
    """'play <title> on <service>' → the 'service|title' play_streaming takes."""
    title = _strip_play_filler(_strip(m.group(1) or ""))
    return f"{_canon_streaming_service(m.group(2) or '')}|{title}"


# ── Single-command route: "play X on YouTube" (NEW #7, 2026-10-02) ─────────
# Live 21:43:17 (2026-10-01): Whisper wrote "Jarvis plays <artist> essentials
# on YouTube". ONE command never reaches the chain rules below (they need two
# or more segments), so the model chose: it emitted [ACTION: youtube] - the
# SEARCH action - the results page opened, nothing played, and JARVIS said
# "Right away, sir." The monolith's built-in utterance route
# (_utterance_route_reply) asks THIS function first, so a whole "play / plays
# / put on <X> on YouTube" request runs youtube_play without the model. A
# search, a vague object ("play it on YouTube"), another service, or an extra
# clause ("... on the left monitor") is NOT claimed - the model keeps those.
_YT_WAKE_LEAD_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay)[\s,]+)?jarvis\b[\s,.:;!?-]*", re.IGNORECASE)
_YT_PLAY_RE = re.compile(
    r"^(?:play|plays|put\s+on)\s+(.+?)\s+(?:on|from)\s+(?:the\s+)?"
    r"(?:you\s?tube|yt)(?:[\s,]+(?:please|for\s+me|now))?$", re.IGNORECASE)
# Objects that only make sense against earlier context: the model, which
# sees the conversation, resolves those - a literal YouTube search for "it"
# would play a random video.
_YT_VAGUE_OBJECTS = frozenset({
    "it", "that", "this", "them", "those", "these", "one", "something",
    "anything", "whatever", "something good", "a video", "the video",
    "a song", "the song", "music", "some music", "that video", "that song",
    "this video", "this song",
})
_YT_ROUTE_MAX_ARG = 150
# A trailing monitor (live 2026-10-26 20:05, "Jarvis play famous last words on
# YouTube on the left monitor"): the route did not claim it, and the model
# followed WINDOW MANAGEMENT's search example - open_on_monitor with a YouTube
# SEARCH - so the results page opened and nothing played. Now: play it, then
# move its window to that monitor (move_window_to_monitor, title "youtube").
_YT_MONITOR_TAIL_RE = re.compile(
    r"\s+(?:on|to)\s+(?:the\s+|my\s+)?(left|right|middle|center|centre|top|"
    r"bottom|main|primary|second|other)(?:\s+(?:monitor|screen|display))?$",
    re.IGNORECASE)


def youtube_play_route(utterance) -> str | None:
    """``"[ACTION: youtube_play, <X>]"`` for a whole "play <X> on YouTube"
    request (Whisper's "plays" and a leading wake word / "can you" / "please"
    included), else None. "... on YouTube on the left monitor" adds
    ``[ACTION: move_window_to_monitor, youtube | left]`` after it. Never
    raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        monitor = ""
        mon = _YT_MONITOR_TAIL_RE.search(s)
        if mon:
            monitor = mon.group(1).lower()
            s = s[:mon.start()].rstrip(" ,")
        m = _YT_PLAY_RE.match(s)
        if not m:
            return None
        query = " ".join(_strip_play_filler(_strip(m.group(1) or "")).split())
        # "play THAT MrBeast video on YouTube" points at something already
        # on screen (2026-10-05, live 00:28:23): never a new search - the
        # screen route / the brain's click takes it.
        if re.match(r"^(?:that|this|the\s+one)\b", query, re.IGNORECASE):
            return None
        if (not query or query.lower() in _YT_VAGUE_OBJECTS
                or len(query) > _YT_ROUTE_MAX_ARG
                or any(c in query for c in "[]\r\n")):
            return None
        if monitor:
            return (f"[ACTION: youtube_play, {query}] "
                    f"[ACTION: move_window_to_monitor, youtube | {monitor}]")
        return f"[ACTION: youtube_play, {query}]"
    except Exception:
        return None


# ── Single-command route: "play X on YouTube Music" (2026-12-11) ──────────
# Live 14:05:35 "play back in black by ac dc on youtube music": _YT_PLAY_RE
# needs the line to END at "youtube", streaming_route rejects the "music"
# tail, so the brain picked youtube_play - regular YouTube, F for full
# screen, a maximized window. A whole "play / put on / listen to <X> on
# YouTube Music" now runs youtube_music. A vague object or an extra clause
# (a monitor too: music does not take a screen) stays with the brain.
_YTM_PLAY_RE = re.compile(
    r"^(?:play|plays|put\s+on|listen\s+to)\s+(.+?)\s+(?:on|from|in)\s+"
    r"(?:the\s+)?(?:you\s?tube|yt)\s+music"
    r"(?:[\s,]+(?:please|for\s+me|now))?$", re.IGNORECASE)


def youtube_music_route(utterance) -> str | None:
    """``"[ACTION: youtube_music, <X>]"`` for a whole "play <X> on YouTube
    Music" request (a leading wake word / "can you" / "please" included),
    else None. Never raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        m = _YTM_PLAY_RE.match(s)
        if not m:
            return None
        query = " ".join(_strip_play_filler(_strip(m.group(1) or "")).split())
        if re.match(r"^(?:that|this|the\s+one)\b", query, re.IGNORECASE):
            return None
        if (not query or query.lower() in _YT_VAGUE_OBJECTS
                or len(query) > _YT_ROUTE_MAX_ARG
                or any(c in query for c in "[]|\r\n")):
            return None
        return f"[ACTION: youtube_music, {query}]"
    except Exception:
        return None


_YTM_WORDS_RE = re.compile(r"\b(?:you\s?tube|yt)\s+music\b", re.IGNORECASE)


def says_youtube_music(utterance) -> bool:
    """True when the owner's words name YouTube Music ("on youtube music",
    "yt music"). Never raises."""
    try:
        return bool(isinstance(utterance, str)
                    and _YTM_WORDS_RE.search(utterance))
    except Exception:
        return False


# ── The search action on a PLAY request (2026-10-15) ──────────────────────
# Live 21:21:52 "Jarvis, play it on YouTube instead. It's broken on Apple
# Music." - "it" keeps the request away from youtube_play_route (only the
# model can resolve "it"), and the model, whose prompt that turn did not carry
# the youtube / youtube_play grammar ("[router-miss] youtube indexed"), chose
# the SEARCH action twice: the results page opened and nothing played. The
# monolith's action runner asks THIS whether the turn's own words ask to PLAY;
# if so a [ACTION: youtube, <X>] runs as youtube_play with the model's
# resolved <X>. Asking to search / find / show / look stays a search, and so
# does a reference to something already on screen (the screen route's job).
_YT_PLAY_INTENT_RE = re.compile(
    r"\b(?:play|plays|playing|put\b.*?\bon|listen\s+to|shuffle|start)\b",
    re.IGNORECASE)
_YT_SEARCH_INTENT_RE = re.compile(
    r"\b(?:search|searches|searching|find|look\s+up|look\s+for|results?|"
    r"show\s+me|pull\s+up|browse|list)\b", re.IGNORECASE)
_YT_ONSCREEN_RE = re.compile(
    r"\b(?:that|this)\s+(?:one|video|clip|song)\b|\bthe\s+one\s+(?:on|that)\b",
    re.IGNORECASE)


def youtube_search_means_play(utterance) -> bool:
    """True when the owner's utterance asks to PLAY something and not to
    search, so the model's ``youtube`` (search-only) action should run as
    ``youtube_play``. Never raises; False on anything unexpected."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return False
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        if _YT_SEARCH_INTENT_RE.search(s) or _YT_ONSCREEN_RE.search(s):
            return False
        return bool(_YT_PLAY_INTENT_RE.search(s))
    except Exception:
        return False


# ── "Delete / close that website" = the tab in front (2026-10-15) ─────────
# Live 22:06:25 "Jarvis, delete that website." while a YouTube video played:
# the model read "delete" as a click on a Delete BUTTON (click_on_screen,
# delete), the send/delete hard stop asked for a yes, and "I give you
# permission, go ahead and delete it" planned the same click again. The owner
# meant the browser tab. The monolith closes the tab in FRONT through
# close_window when THIS claims the whole utterance; anything longer ("delete
# that website from my bookmarks") stays with the model.
_CLOSE_TAB_RE = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
    r"(?:delete|remove|close|close\s+out|get\s+rid\s+of|kill|exit|shut)\s+"
    r"(?:out\s+)?(?:of\s+)?(?:that|this|the)\s+(?:current\s+)?"
    r"(?:website|web\s*site|site|web\s*page|page|tab)"
    r"(?:\s+(?:please|for\s+me|now|already))?$", re.IGNORECASE)


def close_front_tab_route(utterance) -> bool:
    """True when the WHOLE utterance asks to delete / close "that website /
    page / tab" - the browser tab in front. Never raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return False
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        return bool(_CLOSE_TAB_RE.match(s))
    except Exception:
        return False


# ── Transport words are not a song (v3.0.9, PLAY_MUSIC_TRANSPORT_WORDS) ───
# Live 2026-10-29 19:12 "Jarvis Resume movie." while a movie sat paused in
# Chrome: the brain wrote [ACTION: play_music, resume], play_music searched
# Apple Music for "resume", opened a song called "Resume" and spent 45 s
# failing to confirm it; the movie stayed paused. Two pure checks:
#   * transport_arg_op(arg): a play_music ARGUMENT that is only a transport
#     request ("resume", "continue the movie", "unpause it", "pause",
#     "next song") -> 'resume' / 'pause' / 'next'; core.actions.
#     _act_play_music then runs resume_music / pause_music / next_song (the
#     Windows media session first) unless the owner's own words this turn
#     were "play <that title>";
#   * video_transport_route(utterance): a WHOLE "resume / unpause / continue
#     the movie / video / show / episode / film" (or "pause the movie") ->
#     [ACTION: resume_music] / [ACTION: pause_music], so the brain is not
#     asked at all. Music words stay with the brain (it gets those right).
# A real query ("Resume by <artist>", "song:Resume", "play Earth Song",
# "continue by <artist>") matches neither. The switch lives with the callers.
_TRANSPORT_FILLER = r"(?:please|sir|jarvis|(?:hey|ok|okay)\s+jarvis)"
_TRANSPORT_TAIL_FILLER = r"(?:please|sir|jarvis|now)"
_TRANSPORT_RESUME_VERB = (
    r"(?:resume(?:\s+playing)?|un-?\s?pause|play|start\s+again|"
    r"keep\s+playing|(?:continue|carry\s+on)(?:\s+(?:with|playing))?)")
_TRANSPORT_PAUSE_VERB = (r"(?:(?:pause|stop)(?:\s+playing)?|"
                         r"hold\s+(?:it|that))")
_TRANSPORT_NEXT_VERB = (r"(?:next(?:\s+(?:song|track))?|"
                        r"skip(?:\s+(?:(?:this|the)\s+)?(?:song|track)|"
                        r"\s+(?:it|this))?)")
_TRANSPORT_PLACE = (r"(?:chrome|the\s+browser|youtube|netflix|hulu|max|"
                    r"disney\+?|prime(?:\s+video)?)")
_TRANSPORT_OBJECT = (
    r"(?:(?:(?:the|my|this)\s+)?(?:paused\s+)?"
    r"(?:movie|video|youtube\s+video|(?:tv\s+)?show|episode|film|music|"
    r"song|track|playback|media|audio|stream)"
    r"(?:\s+(?:in|on)\s+" + _TRANSPORT_PLACE + r")?"
    r"|it|that|" + _TRANSPORT_PLACE + r")")
_TRANSPORT_ARG_RE = re.compile(
    r"^(?:" + _TRANSPORT_FILLER + r"\s+)*"
    r"(?:(?P<resume>" + _TRANSPORT_RESUME_VERB + r")"
    r"|(?P<pause>" + _TRANSPORT_PAUSE_VERB + r")"
    r"|(?P<next>" + _TRANSPORT_NEXT_VERB + r"))"
    # "resume again" right after the verb only ("Play It Again" is a song).
    r"(?:\s+again)?"
    r"(?:\s+(?:" + _TRANSPORT_OBJECT + r"))?"
    r"(?:\s+" + _TRANSPORT_TAIL_FILLER + r")*$")
# One wrapping pair of quotes / brackets ('"resume"', "(resume)").
_TRANSPORT_WRAP_RE = re.compile(
    r"""^\s*(?:"(.*)"|'(.*)'|\((.*)\)|\[(.*)\]|<(.*)>)\s*$""", re.S)
# The route: video words only, and no bare "play" / "stop" ("play the movie
# <title>" is a request, "stop the movie" may mean close it).
_VIDEO_NOUN = (r"(?:(?:the|my|this)\s+)?"
               r"(?:movie|video|show|episode|film)")
_VIDEO_TRANSPORT_RE = re.compile(
    r"^(?:(?P<resume>resume|un-?\s?pause|continue(?:\s+with)?|"
    r"carry\s+on\s+with|keep\s+playing)"
    r"|(?P<pause>pause))\s+" + _VIDEO_NOUN
    + r"(?:\s+(?:please|sir|now))*$")


def _transport_norm(text) -> str:
    """Lower case, accents off ("resumé" -> "resume"), one wrapping pair of
    quotes / brackets off ('"Resume"' -> "resume"), sentence punctuation
    and extra spaces gone. A field colon ("song:") stays."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    m = _TRANSPORT_WRAP_RE.match(s)
    if m:
        s = next(g for g in m.groups() if g is not None)
    s = s.lower()
    s = re.sub(r"[.,!?;]+", " ", s)
    return " ".join(s.split())


def transport_arg_op(arg) -> str | None:
    """'resume' / 'pause' / 'next' when the WHOLE play_music argument is
    only a transport request, else None (a song query). A bare "it" /
    "that" (the brain's play_music, it for "play it") is 'resume'; "the
    movie" stays a query. Never raises."""
    try:
        if not isinstance(arg, str):
            return None
        norm = _transport_norm(arg)
        if norm in ("it", "that"):
            return "resume"
        m = _TRANSPORT_ARG_RE.match(norm)
        if not m:
            return None
        if m.group("resume"):
            return "resume"
        return "pause" if m.group("pause") else "next"
    except Exception:
        return None


def video_transport_route(utterance) -> str | None:
    """``"[ACTION: resume_music]"`` / ``"[ACTION: pause_music]"`` for a WHOLE
    "resume / unpause / continue the movie / video / show / episode / film"
    or "pause the movie" (a leading wake word / "can you" / "please"
    included), else None. Never raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _transport_norm(utterance)
        s = _YT_WAKE_LEAD_RE.sub("", s, count=1)
        s = " ".join(_strip_lead_filler(s).split())
        m = _VIDEO_TRANSPORT_RE.match(s)
        if not m:
            return None
        return ("[ACTION: resume_music]" if m.group("resume")
                else "[ACTION: pause_music]")
    except Exception:
        return None


# ── "Resume it" right after a pause (2026-12-11) ──────────────────────────
# Live 14:07:16 "ok resume it", 20 s after "pause the music", ran
# session_resume (the CONVERSATION recall: "no clear recollection of where we
# left off") and the song stayed paused; the same words at 14:07:35 resumed
# it - a coin flip in the brain. A WHOLE bare resume ("resume", "resume it",
# "unpause", "continue the music", "keep playing", "start it again", "play it
# again") is resume_music, but ONLY while media is paused: pause_music ran in
# the last MEDIA_RESUME_WINDOW_S seconds, or a media session reads paused.
# Otherwise None - "Play It Again" is a song, and "resume our conversation"
# / "where did we leave off" never match.
MEDIA_RESUME_WINDOW_S = 600.0
_MEDIA_RESUME_LEAD_RE = re.compile(
    r"^(?:(?:ok|okay|alright|all\s+right|now|and|so|yeah|yes)\s+)+")
_MEDIA_RESUME_OBJ = (r"(?:it|that|this|(?:the|my)\s+(?:music|song|track|"
                     r"video|media|audio|playback))")
_MEDIA_RESUME_TAIL = r"(?:\s+again)?(?:\s+(?:please|sir|now|jarvis))*$"
_MEDIA_RESUME_RE = re.compile(
    r"^(?:resume(?:\s+playing)?(?:\s+" + _MEDIA_RESUME_OBJ + r")?"
    r"|un-?\s?pause(?:\s+" + _MEDIA_RESUME_OBJ + r")?"
    r"|(?:continue|carry\s+on)(?:\s+playing)?(?:\s+" + _MEDIA_RESUME_OBJ + r")?"
    r"|keep\s+(?:it\s+)?playing"
    r"|start\s+(?:it|that|the\s+music|the\s+song)\s+(?:again|back\s+up)"
    r"|play\s+(?:it|that)\s+again)" + _MEDIA_RESUME_TAIL)
# Review 2026-12-11: a bare "continue" / "carry on" (or "continue it") also
# steers an agent / screen task or asks JARVIS to keep talking, and a media
# session can read paused for hours (a YouTube tab paused long ago). Those
# words are a resume only right after a pause_music, never on a stale
# paused session alone.
_MEDIA_RESUME_SOFT_RE = re.compile(
    r"^(?:continue|carry\s+on)(?:\s+(?:it|that|this))?" + _MEDIA_RESUME_TAIL)


def media_resume_route(utterance, *, recent_pause_age_s=None,
                       media_paused=False) -> str | None:
    """``"[ACTION: resume_music]"`` for a WHOLE bare resume ("ok resume
    it", "unpause", "play it again") while media is paused, else None.

    ``recent_pause_age_s``: seconds since the last pause_music (None = none
    on record). ``media_paused``: a bool, or a no-argument callable read
    only when the words match and no recent pause did (a media-session read
    costs time). Never raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _transport_norm(utterance)
        s = _YT_WAKE_LEAD_RE.sub("", s, count=1)
        s = " ".join(_strip_lead_filler(s).split())
        s = _MEDIA_RESUME_LEAD_RE.sub("", s)
        s = " ".join(_strip_lead_filler(s).split())
        if not _MEDIA_RESUME_RE.match(s):
            return None
        recent = (isinstance(recent_pause_age_s, (int, float))
                  and 0 <= float(recent_pause_age_s) <= MEDIA_RESUME_WINDOW_S)
        if not recent:
            if _MEDIA_RESUME_SOFT_RE.match(s):
                return None
            paused = media_paused() if callable(media_paused) else media_paused
            if not paused:
                return None
        return "[ACTION: resume_music]"
    except Exception:
        return None


# ── Screen routes (2026-10-05) ────────────────────────────────────────────
# The monolith's _utterance_route_reply asks THIS first (before the YouTube
# route): pure text over core.onscreen_refs, with the moment's state passed
# in by the caller (an open "which one?", a recent JARVIS UI action, whether
# the screen watcher runs). Each claim is a token the parse loop runs like
# any other, so the guards still apply.
#   * the answer to JARVIS's own "which one?" (<= 90 s): "the second one",
#     "the burger one", a plain "yes" only when one option was offered and no
#     other confirmation / offer is open        -> click_on_screen, pick:<n>
#   * within 120 s of a JARVIS UI action: "not that one" / "that's not the
#     right video"                              -> undo_click, other
#     "go back" / "undo that"                   -> undo_click
#   * "the one that was on screen at the time" (a scene to read it from)
#                                               -> click_on_screen, scene:previous
#   * "tell Claude to ..." (a developer note)   -> note_for_claude, <note>
#   * "stop watching (for N minutes)" / "don't watch this" / "you can watch
#     again" / "start watching" / "are you watching?" -> screen_memory, ...
#   * "stop / start commenting", "comment less / more"
#                                               -> screen_memory, remarks <op>
#   * "forget the last hour of what you saw"    -> forget_screen, <span>
#   * a WHOLE "click that X" / "play that X video" (no second command)
#                                               -> click_on_screen, <X>
def _token_arg(text) -> str:
    """An action argument with no brackets / newlines (they would end or
    break the token)."""
    return " ".join(str(text or "").replace("[", "(").replace("]", ")")
                    .split())[:300]


def screen_route(utterance, state=None) -> str | None:
    """The token a screen route claims ``utterance`` with, else None (see
    the block comment). ``state`` keys: pending (core.grounded_click's open
    question or None), allow_yes, recent_ui (core.grounded_click.undoable),
    watching, other_watch, scenes, claude_note, click, click_route, and
    app_known (name -> True when an open window is that app). Never
    raises."""
    try:
        from core import onscreen_refs as _or
        st = dict(state or {})
        if not isinstance(utterance, str) or not _or.clean(utterance):
            return None
        click_ok = st.get("click", True)
        p = st.get("pending")
        if p and click_ok:
            idx = _or.pending_choice_answer(utterance, p.get("options") or (),
                                            allow_yes=bool(st.get("allow_yes")),
                                            hard_yes=bool(p.get("hard")))
            if idx is not None:
                return f"[ACTION: click_on_screen, pick:{idx + 1}]"
        if st.get("recent_ui") or p:
            c = _or.is_ui_correction(utterance)
            if c == "other":
                return "[ACTION: undo_click, other]"
            if c == "undo" and st.get("recent_ui"):
                return "[ACTION: undo_click]"
        if click_ok and _or.is_scene_back_reference(utterance) and (
                st.get("recent_ui") or p or st.get("scenes")):
            return "[ACTION: click_on_screen, scene:previous]"
        if st.get("claude_note", True):
            note = _or.claude_note(utterance)
            if note:
                return f"[ACTION: note_for_claude, {_token_arg(note)}]"
        cmd = _or.screen_memory_command(utterance)
        if cmd:
            op = cmd["op"]
            if op.startswith("remarks_"):
                # Screen comments (core.screen_remarks): "stop commenting".
                return f"[ACTION: screen_memory, remarks {op[8:]}]"
            bare = not re.search(r"\b(?:screens?|monitors?)\b",
                                 _or.clean(utterance), re.IGNORECASE)
            if op == "pause":
                if bare and (not st.get("watching") or st.get("other_watch")):
                    return None
                mins = cmd.get("minutes")
                return ("[ACTION: screen_memory, pause"
                        + (f" {mins:g}" if mins else "") + "]")
            if op == "resume":
                return "[ACTION: screen_memory, unpause]"
            if op == "status":
                return "[ACTION: screen_memory, status]"
            if op == "exclude_this":
                return "[ACTION: screen_memory, exclude_this]"
            if op == "exclude_app":
                # "stop watching the room" (guard mode), "stop watching the
                # video" are not about screen memory (review 2026-10-05):
                # an app exclusion is claimed only while screen memory runs
                # AND the words name an app that is open on the screen
                # (``app_known``); anything else is the brain's.
                known = st.get("app_known")
                if not (st.get("watching") and callable(known)
                        and known(cmd["app"])):
                    return None
                return (f"[ACTION: screen_memory, exclude "
                        f"{_token_arg(cmd['app'])}]")
        span = _or.forget_span(utterance)
        if span:
            if span.get("all"):
                arg = "all"
            elif span.get("today"):
                arg = "today"
            else:
                arg = f"{float(span['seconds']) / 60.0:g}m"
            return f"[ACTION: forget_screen, {arg}]"
        if click_ok and st.get("click_route", True):
            target = _or.onscreen_click_target(utterance)
            if target:
                return f"[ACTION: click_on_screen, {_token_arg(target)}]"
    except Exception:
        return None
    return None


# ── Single-command route: "close all windows except X" (2026-10-03) ─────────
# Live 17:22: a request to close every window but the Claude app went to the
# model, which had no action for it: it ran list_windows and then
# minimize_window six times - JARVIS's own HUD and Reticle and two shell
# windows among them - and closed nothing. The monolith's built-in utterance
# route (_utterance_route_reply) asks THIS function, so a whole "close /
# minimize all windows except X" request runs close_all_windows_except /
# minimize_all_windows_except with the owner's own names, never a minimize the
# model improvised. The token still goes through parse_and_run_actions, so the
# "Close N windows, sir? Say yes." pushback applies. Deliberately NOT one of
# the chain rules below: the chain resolver and Controlled mode run their
# steps directly, which would skip that confirmation.
_WK_VERB_RE = (r"(?P<verb>close(?:\s+(?:out|down))?|closed|shut(?:\s+down)?|"
               r"minimi[sz]e|hide)")
_WK_OBJECT_RE = (
    r"(?:all(?:\s+of)?(?:\s+(?:the|my))?(?:\s+(?:other|open))*"
    r"(?:\s+(?:windows?|apps?|applications?|programs?))?"
    r"|every(?:thing(?:\s+else)?|(?:\s+(?:other|open))*\s+"
    r"(?:window|app|application|program)))"
    r"(?:\s+(?:that\s+(?:are|is)\s+)?open)?")
_WK_EXCEPT_RE = (r"(?:except(?:\s+for)?|but(?:\s+not)?|other\s+than|"
                 r"apart\s+from|besides|save\s+for|excluding)")
_WK_KEEP_VERB_RE = r"(?:(?:and|but)\s+)?(?:keep|keeping|leave|leaving)"
_WINDOW_KEEP_RE = re.compile(
    r"^" + _WK_VERB_RE + r"\s+" + _WK_OBJECT_RE + r"[\s,]+"
    r"(?:" + _WK_EXCEPT_RE + r"|" + _WK_KEEP_VERB_RE + r")\s+"
    r"(?P<keep>.+?)"
    r"(?:\s+(?:open|alone|running))?"
    r"(?:[\s,]+(?:please|for\s+me|now))*$", re.IGNORECASE)
# A keep that only makes sense against context, or names nothing: the model
# resolves those. ("this one" / "the current window" are fine: the action
# keeps the window in front.)
_WK_VAGUE_RE = re.compile(
    r"\b(?:it|them|those|these|you|your|yours|yourself|which|whatever|"
    r"something|anything)\b|^(?:the\s+)?one$", re.IGNORECASE)
_WK_MAX_KEEP = 120
# A trailing vocative or thanks is not a name to keep (review 2026-10-03:
# "..., Jarvis" kept every window of the owner's titled with the word, and
# "thanks" was reported as "I saw no thanks window").
_WK_TRAIL_RE = re.compile(
    r"(?:[\s,]+(?:jarvis|sir|thanks|thank\s+you|cheers))+[\s.!?]*$",
    re.IGNORECASE)
# A second command riding in the keep ("... except Claude, minimize Spotify",
# "... and focus Chrome"): the chain splitter knows no window verbs, so the
# command was swallowed as a name to keep (review 2026-10-03). The model
# takes such a turn.
_WK_SECOND_COMMAND_RE = re.compile(
    r"(?:^|[,;&]|\band\b|\bplus\b)\s*(?:then\s+)?"
    r"(?:minimi[sz]e|maximi[sz]e|hide|show|focus|move|snap|restore|open|"
    r"launch|start|play|close|closed|shut|turn|set|put|mute|unmute|pause|"
    r"resume|stop|kill|quit|exit|switch|bring|search|find|take|send|tell|"
    r"read|remind|make|dim|skip)\b", re.IGNORECASE)


def window_keep_route(utterance) -> str | None:
    """``"[ACTION: close_all_windows_except, <keep>]"`` (or
    ``minimize_all_windows_except`` for "minimize" / "hide") for a whole
    "close all windows except X" request - "everything but X", "all apps
    except for X and Y", "all windows and keep X open" - with a leading wake
    word / "can you" / "please"; else None. A keep that also carries a second
    command ("... except Claude and play jazz") is left to the model. Never
    raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        s = _strip(_WK_TRAIL_RE.sub("", s))
        m = _WINDOW_KEEP_RE.match(s)
        if not m:
            return None
        keep = " ".join(_strip(m.group("keep") or "").split())
        # "... but leave Claude open": the "but" took the except slot.
        keep = re.sub(r"^(?:keep|keeping|leave|leaving)\s+", "", keep,
                      flags=re.IGNORECASE)
        # "... but don't close Claude": the name is what follows.
        keep = re.sub(r"^(?:do\s*n[o']?t|do\s+not)\s+(?:close|touch|"
                      r"minimi[sz]e|hide)\s+", "", keep, flags=re.IGNORECASE)
        if (not keep or len(keep) > _WK_MAX_KEEP
                or any(c in keep for c in "[]\r\n")
                or _WK_VAGUE_RE.search(keep)
                or _WK_SECOND_COMMAND_RE.search(keep)
                or len(_split_chain(keep)) > 1
                or re.search(r"\bthen\b", keep, re.IGNORECASE)):
            return None
        verb = (m.group("verb") or "").lower()
        action = ("minimize_all_windows_except"
                  if verb.startswith(("minimi", "hide"))
                  else "close_all_windows_except")
        return f"[ACTION: {action}, {keep}]"
    except Exception:
        return None


# ── A NAMED close: "close File Explorer" (2026-10-05) ───────────────────────
# Live 00:24:21-00:25:43 the owner said "go ahead and close out File Explorer
# 2" ("too"), "close file explorer" twice and "close Google Chrome"; every one
# was answered [ACTION: close_last_opened] - which closes only what JARVIS
# itself opened, so each failed "I have no record of opening a window". The
# owner had NAMED the window each time. named_close_target reads the name out
# of a whole "close <name>" request; the monolith routes it to close_window
# when that name is an open window (or a running app's), and rewrites a
# close_last_opened the brain still writes for it. "close that / it / this
# one / the window" names nothing: that stays close_last_opened's, and a bulk
# "close everything ..." stays window_keep_route's.
_NC_VERB_RE = re.compile(
    r"^(?:close|closed|quit)(?:\s+(?:out(?:\s+of)?|down|up))?\s+"
    r"(?P<name>.+)$",
    re.IGNORECASE)
# Trailing words that are not part of the name: "too" (Parakeet wrote it as
# "2" live), "as well", "for me", "please", "now", "real quick".
_NC_TAIL_RE = re.compile(
    r"(?:[\s,]+(?:too|2|two|also|as\s+well|for\s+me|please|now|real\s+quick|"
    r"right\s+now|thanks|thank\s+you|jarvis|sir))+[\s.!?]*$", re.IGNORECASE)
_NC_LEAD_RE = re.compile(r"^(?:(?:the|my|that|this|our)\s+)+", re.IGNORECASE)
_NC_KIND_RE = re.compile(
    r"(?:\s+(?:app|application|program|window|windows|folder))+$",
    re.IGNORECASE)
# Names that point back at what JARVIS opened, played or found (review
# 2026-10-05: "close what you just opened", "close the tab you opened" and
# "close that YouTube video" were read as NAMES and rewritten away from
# close_last_opened, the one action they are for): a relative clause about
# JARVIS, a lone kind of thing ("the song", "the page", "the browser"), or a
# name that ends in one ("that YouTube video", "the YouTube tab") - but not
# an app that ends in a common word ("Apple Music", "Epic Games").
_NC_RELATIVE_RE = re.compile(
    r"^what\b|\bwhat(?:ever)?\s+you\b|\b(?:you|jarvis)\s+(?:just\s+|already\s+"
    r"|have\s+|had\s+|'ve\s+)?(?:opened|open|played|play|put\s+(?:on|up)|"
    r"pulled\s+up|brought\s+up|started|launched|loaded|showed|found|"
    r"searched|made|did)\b", re.IGNORECASE)
_NC_GENERIC_ONE_RE = re.compile(
    r"^(?:videos?|songs?|tracks?|music|pages?|sites?|websites?|webpages?|"
    r"browsers?|things?|stuff|shows?|movies?|clips?|playlists?|search|"
    r"results?|links?|articles?|tabs?|documents?|files?|folders?|games?|"
    r"streams?|others?|ones?|everything|all)$", re.IGNORECASE)
_NC_GENERIC_TAIL_RE = re.compile(
    r"\s(?:videos?|songs?|tracks?|clips?|shows?|movies?|tabs?|pages?|sites?|"
    r"websites?|webpages?|search|results?|playlists?|links?|articles?|"
    r"things?)$", re.IGNORECASE)
# Names that point back or name nothing ("close that", "close it out",
# "close the window", "close them all"), and the bulk ones.
_NC_DEICTIC_RE = re.compile(
    r"^(?:(?:the|that|this|those|these)\s+)?(?:it|that|this|those|these|them|"
    r"one|ones|window|windows|tab|tabs|page|pages|app|apps|program|programs|"
    r"thing|things|last\s+one|other\s+one|current\s+(?:one|window|tab)|"
    r"(?:the\s+)?(?:video|show|search|results?))(?:\s+(?:one|out|down|up))?$",
    re.IGNORECASE)
_NC_BULK_RE = re.compile(
    r"\b(?:all|every|everything|everybody|except|but|other\s+than|besides|"
    r"apart\s+from)\b", re.IGNORECASE)
# "close Chrome on the left monitor" carries a monitor; "close Spotify and
# open Netflix" a second step; "close my eyes" / "close the door" are not
# windows at all (the monolith only routes a name that IS one).
_NC_MONITOR_RE = re.compile(
    r"\bon\s+(?:the|my)\s+\w+(?:\s+(?:monitor|screen|display))?$|"
    r"\b(?:monitor|screen|display)$", re.IGNORECASE)
_NC_MAX_NAME = 60


def named_close_target(utterance) -> str | None:
    """The window / app NAME of a whole "close <name>" request ("Jarvis, go
    ahead and close out File Explorer 2." -> "File Explorer"), else None: a
    pointing-back close ("close that"), a bulk one ("close everything but
    X"), a second command riding along, a monitor qualifier. Never
    raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        m = _NC_VERB_RE.match(s)
        if not m:
            return None
        name = _strip(_NC_TAIL_RE.sub("", m.group("name") or ""))
        name = " ".join(name.split())
        if (not name or len(name) > _NC_MAX_NAME
                or any(c in name for c in "[]\r\n,;")
                or _NC_BULK_RE.search(name)
                or _NC_MONITOR_RE.search(name)
                or _NC_RELATIVE_RE.search(name)
                or _WK_SECOND_COMMAND_RE.search(name)
                or len(_split_chain(name)) > 1
                or re.search(r"\b(?:then|and)\b", name, re.IGNORECASE)):
            return None
        name = _NC_KIND_RE.sub("", _NC_LEAD_RE.sub("", name)).strip()
        if (not name or _NC_DEICTIC_RE.match(name) or len(name) < 2
                or _NC_GENERIC_ONE_RE.match(name)
                or _NC_GENERIC_TAIL_RE.search(name)):
            return None
        return name
    except Exception:
        return None


# ── "You forgot X" right after a bulk close (2026-10-05) ────────────────────
# Live 00:25:27, straight after "Closed 5 windows, sir; kept Claude." the
# owner said "you forgot Google Chrome", and the brain added Chrome to the
# names to KEEP. forgot_close_target reads the window out of "you forgot X" /
# "you missed X" / "you left X open" / "X is still open"; the monolith turns
# it into close_window X only while the bulk close is fresh
# (core.actions._last_bulk_close).
_FC_FORGOT_RE = re.compile(
    r"^(?:(?:but|and|oh|hey|wait)[\s,]+)*(?:you\s+)?(?:forgot|missed|"
    r"skipped|didn'?t\s+close|did\s+not\s+close|left(?:\s+out)?)\s+(?:about\s+)?"
    r"(?P<name>.+?)(?:\s+(?:open|up|running|alone|behind|there))?$",
    re.IGNORECASE)
_FC_STILL_RE = re.compile(
    r"^(?:(?:but|and|oh|hey|wait)[\s,]+)*(?P<name>.+?)\s+(?:is|'s|are)\s+"
    r"still\s+(?:open|up|there|running|on\s+(?:the\s+)?screen)$",
    re.IGNORECASE)


def forgot_close_target(utterance) -> str | None:
    """The window named in "you forgot X" / "you missed X" / "you left X
    open" / "X is still open" (a whole utterance), else None. Never
    raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(_WK_TRAIL_RE.sub("", _strip(s))).split())
        s = re.sub(r"(\w)'s\s+still\b", r"\1 is still", s)
        m = _FC_FORGOT_RE.match(s) or _FC_STILL_RE.match(s)
        if not m:
            return None
        name = " ".join(_strip(m.group("name") or "").split())
        if (not name or len(name) > _NC_MAX_NAME
                or any(c in name for c in "[]\r\n,;")
                or _NC_BULK_RE.search(name)
                or _WK_VAGUE_RE.search(name)
                or _WK_SECOND_COMMAND_RE.search(name)
                or re.search(r"\b(?:then|and|to)\b", name, re.IGNORECASE)):
            return None
        name = _NC_KIND_RE.sub("", _NC_LEAD_RE.sub("", name)).strip()
        if not name or _NC_DEICTIC_RE.match(name):
            return None
        return name
    except Exception:
        return None


# ── "turn on hand tracking" (2026-10-09; target changed 2026-10-14) ─────────
# Live 18:02:58 "turn on hand tracking" was answered "I can't do hand
# tracking", so a WHOLE on/off request routes without the brain: turn /
# switch / enable / disable / start / stop, or "hand tracking on / off". A
# question ("is hand tracking on?") or any other words riding along stay with
# the model. Until 2026-10-14 it went to the Kinect AIR MOUSE, which takes the
# real cursor - the owner turned that off on 10-13 because it kept stealing the
# mouse. Since hand tracking v2 it means the MediaPipe tracker
# (skills/hand_tracking.py: hand_tracking_on / off), which never moves the
# cursor; "hand tracking off" there also stops the air mouse. The air mouse
# keeps its own words ("air mouse on").
_HT_NAME = r"(?:the\s+)?(?:my\s+)?hand[\s-]*track(?:ing|er)(?:\s+(?:mode|feature))?"
_HT_ON_RE = re.compile(
    r"^(?:(?:turn|switch|flip|put)\s+on\s+" + _HT_NAME
    + r"|(?:turn|switch)\s+" + _HT_NAME + r"\s+on"
    + r"|(?:enable|activate|start|begin|engage|resume)\s+" + _HT_NAME
    + r"|" + _HT_NAME + r"\s+(?:on|please\s+on)"
    + r"|(?:let'?s\s+)?(?:use|get)\s+" + _HT_NAME + r")$", re.IGNORECASE)
_HT_OFF_RE = re.compile(
    r"^(?:(?:turn|switch|shut|flip)\s+off\s+" + _HT_NAME
    + r"|(?:turn|switch|shut)\s+" + _HT_NAME + r"\s+off"
    + r"|(?:disable|deactivate|stop|end|kill)\s+" + _HT_NAME
    + r"|" + _HT_NAME + r"\s+off)$", re.IGNORECASE)
_HT_POLITE_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?|"
    r"(?:[\s,]+(?:please|for\s+me|now|thanks|thank\s+you|jarvis|sir))+[\s.!?]*$",
    re.IGNORECASE)


def hand_tracking_route(utterance) -> str | None:
    """``"[ACTION: hand_tracking_on]"`` / ``"[ACTION: hand_tracking_off]"``
    for a whole "turn on / off hand tracking" request, else None. Never
    raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        s = " ".join(_strip(_HT_POLITE_RE.sub("", s)).split())
        s = " ".join(_HT_POLITE_RE.sub("", s).split())
        if _HT_ON_RE.match(s):
            return "[ACTION: hand_tracking_on]"
        if _HT_OFF_RE.match(s):
            return "[ACTION: hand_tracking_off]"
        return None
    except Exception:
        return None


# ── the hologram window (2026-10-14) ────────────────────────────────────────
# The owner: "if I do want the hologram thing, I can say hey open up the
# hologram thing and it'll open up my camera". Whole open / close / hand-menu
# requests route without the brain. The older holographic OVERLAY keeps its own
# words ("holographic overlay", "holographic display", "the holo") and
# "hologram" is never them.
# "Show me the arc reactor", "explode it" and "put it back together" are the
# hologram's ONLY while its window is up: otherwise "show the arc reactor" stays
# the compact corner canvas (arc_reactor) the brain already knows, and a stray
# "explode it" is left to the brain - a camera window never opens on a guess.
# "The holo HUD" / "the hologram HUD" is what the owner CALLS this window
# (2026-11-17, v3.0.26): live 16:03:52, 16:54:41 and 17:00:24 "open the
# hologram HUD" all went to the brain, which ran holo_mode_on each time, and
# 16:11:01 "close holographic hug" ran holo_mode_off. The same request misheard
# failed every time: 16:53:44 "open a hollow hood" (declined), 16:53:58 "open
# hologram hot hood" (holo_show, 'hot hood'), 17:12:41 / 17:12:54 "open hollow
# hood / hud" (launch_app "Hollow Hood", then an invented "Hollow Knight"). So
# "hologram" / "holographic" may take a HUD word, and "holo" / "hollow" count
# ONLY with one after them: a bare "hollow" or "holo" never matches, and the
# route is anchored at both ends, so "open Hollow Knight" or "the holo HUD v2"
# stays with the brain. Bare "holographic" is not this window either.
_HOLO_HUD_WORD = r"(?:hud|hood|hug|hut)"
_HOLO_NAME = (r"(?:the\s+|my\s+|a\s+)?(?:"
              r"hologram(?:\s+(?:thing|mode|view|window|(?:hot\s+)?" + _HOLO_HUD_WORD + r"))?"
              r"|holographic\s+(?:thing|mode|view|window|" + _HOLO_HUD_WORD + r")"
              r"|(?:holo|hollow)\s+" + _HOLO_HUD_WORD + r")")
# "Jarvis is open the hologram HUD" (live 16:03:52): the wake word heard as
# "Jarvis is". Dropped only right before an open / close verb, so "is the
# hologram on" stays a question for the brain.
_HOLO_IS_LEAD_RE = re.compile(
    r"^is\s+(?=(?:open|close|show|start|launch|bring|pull|fire|put|turn|switch|"
    r"hide|dismiss|kill|exit|stop|end|shut)\b)", re.IGNORECASE)
_HOLO_ON_RE = re.compile(
    r"^(?:(?:open|bring|pull|fire|put)\s+up\s+" + _HOLO_NAME
    + r"|(?:open|show(?:\s+me)?|start|launch|activate|load)\s+" + _HOLO_NAME
    + r"|(?:turn|switch)\s+on\s+" + _HOLO_NAME
    + r"|(?:turn|switch)\s+" + _HOLO_NAME + r"\s+on"
    + r"|" + _HOLO_NAME + r"\s+on)$", re.IGNORECASE)
# "open up the hologram WITH THE KINECT" (2026-10-15, Phase 2): the same open
# request plus a Kinect tail (or "the Kinect hologram") routes to holo_mode_on
# with the argument "kinect" - Kinect colour + depth for as long as it is up.
_HOLO_KINECT_TAIL_RE = re.compile(
    r"\s+(?:with|using|on|from|via|in)\s+(?:the\s+|my\s+)?(?:xbox\s+)?kinect"
    r"(?:\s+(?:camera|sensor|depth))?(?:\s+(?:and\s+)?(?:with\s+)?depth)?$", re.IGNORECASE)
_HOLO_KINECT_ADJ_RE = re.compile(r"\bkinect\s+(?=hologram\b)", re.IGNORECASE)
# "open the hologram ON THE QUEST" (2026-10-15, Phase 3): the WebXR page for the
# headset. Only a Quest / headset tail (or "the Quest hologram") on an open
# request routes to holo_quest; nothing opens on this PC.
_HOLO_QUEST_TAIL_RE = re.compile(
    r"\s+(?:on|in|to|for|with|using|through|via)\s+(?:the\s+|my\s+)?(?:meta\s+|oculus\s+)?"
    r"(?:quest(?:\s*(?:3s?|2|pro))?|(?:vr\s+|ar\s+)?headset)$", re.IGNORECASE)
_HOLO_QUEST_ADJ_RE = re.compile(r"\b(?:meta\s+|oculus\s+)?quest(?:\s*(?:3s?|2|pro))?\s+(?=hologram\b)", re.IGNORECASE)
_HOLO_OFF_RE = re.compile(
    r"^(?:(?:close|hide|dismiss|kill|exit|stop|end)\s+" + _HOLO_NAME
    + r"|(?:turn|switch|shut)\s+off\s+" + _HOLO_NAME
    + r"|(?:turn|switch|shut)\s+" + _HOLO_NAME + r"\s+(?:off|down)"
    + r"|shut\s+down\s+" + _HOLO_NAME
    + r"|" + _HOLO_NAME + r"\s+off)$", re.IGNORECASE)
_HAND_MENU_RE = re.compile(
    r"^(?:(?:(?:open|bring|pull)\s+up|open|show(?:\s+me)?)\s+)?(?:the\s+|my\s+)?"
    r"hand\s+menu$", re.IGNORECASE)
_HOLO_REACTOR_RE = re.compile(
    r"^(?:(?:show|give|bring|pull|put|spawn|load)(?:\s+(?:me|up))?\s+)?(?:the\s+|an\s+|a\s+)?"
    r"arc\s+reactor(?:\s+(?:up|back))?$", re.IGNORECASE)
_HOLO_EXPLODE_RE = re.compile(
    r"^(?:explode|blow\s+up|blow\s+apart|break\s+apart)\s+(?:it|that|the\s+(?:arc\s+)?reactor)"
    r"|^(?:explode|blow\s+it\s+(?:up|apart))$", re.IGNORECASE)
_HOLO_ASSEMBLE_RE = re.compile(
    r"^(?:put\s+(?:it|that|the\s+(?:arc\s+)?reactor)\s+back\s+together"
    r"|reassemble(?:\s+(?:it|that|the\s+(?:arc\s+)?reactor))?"
    r"|(?:re)?build\s+it|assemble\s+(?:it|that))$", re.IGNORECASE)


def holo_route(utterance, holo_up: bool = False) -> str | None:
    """The hologram window's action token for a WHOLE request, else None:
    open / close the hologram and the hand menu always; the arc reactor,
    explode and reassemble only while the window is up (``holo_up``).
    Never raises."""
    try:
        if not isinstance(utterance, str) or not utterance.strip():
            return None
        s = _YT_WAKE_LEAD_RE.sub("", utterance, count=1)
        s = _strip_lead_filler(s)
        s = " ".join(_strip(s).split())
        s = " ".join(_strip(_HT_POLITE_RE.sub("", s)).split())
        s = " ".join(_HT_POLITE_RE.sub("", s).split())
        s = _HOLO_IS_LEAD_RE.sub("", s, count=1)
        qst = _HOLO_QUEST_TAIL_RE.search(s)
        if qst is not None and _HOLO_ON_RE.match(s[:qst.start()]):
            return "[ACTION: holo_quest]"
        if _HOLO_QUEST_ADJ_RE.search(s) and _HOLO_ON_RE.match(_HOLO_QUEST_ADJ_RE.sub("", s)):
            return "[ACTION: holo_quest]"
        kin = _HOLO_KINECT_TAIL_RE.search(s)
        if kin is not None and _HOLO_ON_RE.match(s[:kin.start()]):
            return "[ACTION: holo_mode_on, kinect]"
        if _HOLO_KINECT_ADJ_RE.search(s) and _HOLO_ON_RE.match(_HOLO_KINECT_ADJ_RE.sub("", s)):
            return "[ACTION: holo_mode_on, kinect]"
        if _HOLO_ON_RE.match(s):
            return "[ACTION: holo_mode_on]"
        if _HOLO_OFF_RE.match(s):
            return "[ACTION: holo_mode_off]"
        if _HAND_MENU_RE.match(s):
            return "[ACTION: hand_menu]"
        if not holo_up:
            return None
        if _HOLO_REACTOR_RE.match(s):
            return "[ACTION: holo_show, arc reactor]"
        if _HOLO_EXPLODE_RE.match(s):
            return "[ACTION: holo_explode]"
        if _HOLO_ASSEMBLE_RE.match(s):
            return "[ACTION: holo_assemble]"
        return None
    except Exception:
        return None


# Map common spoken units to seconds (used by both timer and focus rules).
_UNIT_SECONDS = {
    "second": 1, "seconds": 1, "sec": 1, "secs": 1,
    "minute": 60, "minutes": 60, "min": 60, "mins": 60,
    "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600,
}


def _arg_focus_duration(m: re.Match) -> str:
    """Build a duration string the focus_mode action understands.

    focus_mode accepts strings like '45 minutes' or '2 hours' (it has its
    own parser). If the user didn't give a number, return '' so the
    action falls back to its DEFAULT_DURATION_SECONDS.
    """
    n = m.group(1) if m.lastindex and m.lastindex >= 1 else None
    unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
    if not n or not unit:
        return ""
    unit = unit.lower()
    # Normalize 'min' / 'hr' to their long forms.
    long_unit = {"min": "minutes", "mins": "minutes",
                 "hr": "hours", "hrs": "hours"}.get(unit, unit)
    if not long_unit.endswith("s"):
        long_unit = long_unit + "s"
    return f"{n} {long_unit}"


def _arg_set_timer(m: re.Match) -> str:
    """Build the 'duration | message' string set_timer wants.

    Patterns capture (number, unit, optional_message).
    """
    n = m.group(1) if m.lastindex and m.lastindex >= 1 else None
    unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
    msg = m.group(3) if m.lastindex and m.lastindex >= 3 else None
    if not n or not unit:
        return ""
    long_unit = {"min": "minutes", "mins": "minutes",
                 "hr": "hours", "hrs": "hours"}.get(unit.lower(), unit.lower())
    if not long_unit.endswith("s"):
        long_unit = long_unit + "s"
    message = (msg or "").strip() or "timer"
    return f"{n} {long_unit} | {message}"


# Each rule: (regex_list, action_name, arg_fn, confirmation_phrase, [aliases])
_INTENT_RULES: list[dict] = [
    # ── Streaming: 'play X on Netflix' (must come BEFORE the music rule,
    #    which would otherwise take 'X on Netflix' as a song) ──────────
    {
        "patterns": [
            r"^(?:play|put\s+on|queue(?:\s+up)?)\s+(.+?)\s+on\s+"
            r"(" + _STREAMING_SERVICE_ALT + r")$",
        ],
        "action": "play_streaming",
        "arg_fn": _arg_play_streaming,
        "confirmation": "playback started",
    },
    # ── Music playback ───────────────────────────────────────────────
    {
        "patterns": [
            r"^play\s+(.+)$",
            r"^put\s+on\s+(.+)$",
            r"^queue\s+(?:up\s+)?(.+)$",
        ],
        "action": "play_music",
        # Fallbacks if iTunes/play_music isn't available but a streaming
        # service action is.
        "fallbacks": ["apple_music", "spotify", "play_streaming"],
        "arg_fn": _arg_play_music,
        "confirmation": "music queued",
    },
    {
        "patterns": [
            r"^pause(?:\s+(?:the\s+)?(?:music|song|track|it|that))?$",
            r"^stop(?:\s+(?:the\s+)?(?:music|song|track))$",
        ],
        "action": "pause_music",
        "fallbacks": ["media_playpause"],
        "arg_fn": lambda m: "",
        "confirmation": "music paused",
    },
    {
        "patterns": [
            r"^resume(?:\s+(?:the\s+)?(?:music|song|track))?$",
            r"^(?:un[- ]?pause|continue)(?:\s+(?:the\s+)?(?:music|song|track))?$",
        ],
        "action": "resume_music",
        "fallbacks": ["media_playpause"],
        "arg_fn": lambda m: "",
        "confirmation": "music resumed",
    },
    {
        "patterns": [
            r"^(?:next|skip)(?:\s+(?:this\s+)?(?:song|track|one))?$",
            r"^skip\s+(?:this|it|ahead)$",
        ],
        "action": "next_song",
        "fallbacks": ["media_next"],
        "arg_fn": lambda m: "",
        "confirmation": "skipped to next track",
    },
    {
        "patterns": [
            r"^(?:previous|prev|last)(?:\s+(?:song|track))?$",
            r"^go\s+back(?:\s+(?:a\s+)?(?:song|track))?$",
        ],
        "action": "previous_song",
        "fallbacks": ["media_prev"],
        "arg_fn": lambda m: "",
        "confirmation": "back one track",
    },

    # ── Focus mode (must come BEFORE the generic timer rule so
    #     'start a 45 minute focus timer' routes to focus_mode, not
    #     set_timer) ────────────────────────────────────────────────
    {
        "patterns": [
            r"^(?:start|begin|engage|turn\s+on|activate|enter|kick\s+off)\s+"
            r"(?:a\s+|an\s+)?"
            r"(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\s+"
            r"focus(?:\s+(?:mode|timer|session|block))?$",
            r"^(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\s+"
            r"focus(?:\s+(?:mode|timer|session|block))?$",
        ],
        "action": "focus_mode",
        "arg_fn": _arg_focus_duration,
        "confirmation": "focus mode armed",
    },
    {
        "patterns": [
            r"^(?:start|begin|engage|turn\s+on|activate|enter|kick\s+off)\s+"
            r"(?:a\s+|an\s+)?focus(?:\s+(?:mode|session|block))?$",
            r"^focus\s+mode$",
            r"^do\s+not\s+disturb$",
            r"^(?:start|begin|engage)\s+(?:a\s+)?(?:dnd|d\.n\.d\.)$",
        ],
        "action": "focus_mode",
        "arg_fn": lambda m: "",
        "confirmation": "focus mode armed",
    },

    # ── Generic timer ─────────────────────────────────────────────────
    {
        "patterns": [
            r"^(?:set|start|begin|kick\s+off)\s+(?:a\s+|an\s+)?"
            r"(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)"
            r"\s+timer(?:\s+(?:for|to)\s+(.+))?$",
            r"^(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\s+timer$",
            # "set a timer for 5 minutes" (live 2026-12-11: only "set a 5
            # minute timer" matched).
            r"^(?:set|start|begin|kick\s+off)\s+(?:a\s+|an\s+)?timer\s+"
            r"(?:for\s+)?(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)"
            r"(?:\s+(?:for|to)\s+(.+))?$",
            r"^remind\s+me\s+in\s+(\d+)\s*(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)"
            r"(?:\s+to\s+(.+))?$",
        ],
        "action": "set_timer",
        "arg_fn": _arg_set_timer,
        "confirmation": "timer set",
    },

    # ── Volume ────────────────────────────────────────────────────────
    {
        "patterns": [
            r"^(?:turn\s+(?:it\s+|the\s+(?:volume|sound)\s+)?up|"
            r"volume\s+up|louder|crank\s+(?:it|the\s+volume)\s+up)$",
        ],
        "action": "volume_up",
        "arg_fn": lambda m: "",
        "confirmation": "volume up",
    },
    {
        "patterns": [
            r"^(?:turn\s+(?:it\s+|the\s+(?:volume|sound)\s+)?down|"
            r"volume\s+down|quieter|lower\s+(?:it|the\s+volume))$",
        ],
        "action": "volume_down",
        "arg_fn": lambda m: "",
        "confirmation": "volume down",
    },
    {
        "patterns": [
            r"^(?:mute(?:\s+(?:it|that|the\s+(?:sound|music|volume)))?|silence(?:\s+(?:it|that))?)$",
        ],
        "action": "volume_mute",
        "arg_fn": lambda m: "",
        "confirmation": "muted",
    },
    {
        # 2026-10-01: volume_mute now SETS mute instead of toggling it, so
        # "unmute" needs its own deterministic route (it used to reach the
        # toggle). Anchored like the mute rule: "unmute" never matches it.
        "patterns": [
            r"^(?:unmute(?:\s+(?:it|that|the\s+(?:sound|music|volume|audio)))?|"
            r"turn\s+the\s+(?:sound|audio|volume)\s+back\s+on)$",
        ],
        "action": "volume_unmute",
        "arg_fn": lambda m: "",
        "confirmation": "unmuted",
    },

    # ── Screenshot ────────────────────────────────────────────────────
    {
        "patterns": [
            r"^(?:take\s+(?:a\s+)?screenshot|screenshot(?:\s+(?:the\s+)?screen)?|"
            r"capture\s+(?:the\s+)?screen|grab\s+(?:a\s+|the\s+)?screen(?:shot)?)$",
        ],
        "action": "screenshot",
        "arg_fn": lambda m: "",
        "confirmation": "screenshot captured",
    },

    # ── Task queue ────────────────────────────────────────────────────
    {
        "patterns": [
            r"^(?:show|list|read)\s+(?:my\s+)?tasks?$",
            r"^what(?:'s|\s+is)\s+(?:on\s+)?(?:my|the)\s+(?:task\s+list|to-?do(?:\s+list)?)$",
        ],
        "action": "show_tasks",
        "arg_fn": lambda m: "",
        "confirmation": "tasks shown",
    },
]


# Compile patterns once at module load.
for _rule in _INTENT_RULES:
    _rule["_compiled"] = [re.compile(p, re.IGNORECASE) for p in _rule["patterns"]]


# ──────────────────────────────────────────────────────────────────────────
#  SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────
# Split the utterance on chain conjunctions. The split is conservative:
# only conjunctions surrounded by word boundaries split, and the result is
# only treated as a chain if ≥2 segments survive normalization.

# Two-tier separators. Tier-strong markers are very unlikely to appear
# inside an entity name ("Earth Wind and Fire"), so we split on them
# eagerly. Tier-weak (bare " and ") is ambiguous, so we only split there
# when the right-hand side looks like a fresh command (starts with a
# command verb).
_STRONG_SEP_RE = re.compile(
    r"(?:"
    r",\s+(?:and\s+then|and|then|also|plus)\s+"
    r"|;\s+(?:and\s+)?(?:then\s+)?"
    r"|\s+and\s+then\s+"
    r"|\s+then\s+"
    r"|\s+also\s+"
    r"|\s+plus\s+"
    # NOTE: the bare `,\s+` alternative was REMOVED (2026-07-14 bug-hunt #10).
    # It split eagerly on ANY comma, so "play Earth, Wind and Fire" and "set a
    # timer for 1, 2, 3" and "remind me to call Bob, Jr." tore a comma-bearing
    # ENTITY into a bogus second action. A comma followed by a real chain
    # connector (line 1 above: ", and then …") is still a strong marker; a BARE
    # comma is now gated by _split_on_comma, exactly like bare " and ".
    r")",
    re.IGNORECASE,
)

# Bare comma — split only where the right-hand side opens with a command verb.
_COMMA_SEP_RE = re.compile(r",\s+")

# Bare " and " — only used after a stronger marker has confirmed the
# utterance is structurally a chain, OR the right-hand side begins with
# a recognized command verb.
_AND_SEP_RE = re.compile(r"\s+and\s+", re.IGNORECASE)

# Words that, when they open a segment, signal "this is a fresh command,
# not a continuation of the previous entity." Used to gate bare " and "
# splitting against false positives like "Michael Jackson and the
# Jackson 5".
_COMMAND_VERBS = {
    "activate", "begin", "capture", "close", "crank", "dim", "do",
    "engage", "find", "go", "grab", "kick", "launch", "list", "lower",
    "louder", "make", "mute", "next", "open", "pause", "play", "previous",
    "put", "queue", "quieter", "read", "remind", "resume", "screenshot",
    "search", "set", "show", "silence", "skip", "start", "stop", "take",
    "tell", "turn", "unpause", "volume",
}


def _looks_like_command_start(segment: str) -> bool:
    """Does this segment open with a known command verb?"""
    seg = segment.strip().lower()
    if not seg:
        return False
    first = seg.split(None, 1)[0]
    # Strip leading articles users sometimes drop in front of a verb
    # ("the volume up"). If the first token is an article, peek at the
    # second.
    if first in {"the", "a", "an"} and " " in seg:
        first = seg.split(None, 2)[1]
    return first in _COMMAND_VERBS

# Filler / lead-ins are stripped from the beginning of the WHOLE utterance by
# the shared core.lead_fillers.strip_lead_filler (imported above as
# _strip_lead_filler). This module used to carry its own stale copy — no comma
# wake variants ("jarvis, "), single pass — so Controlled mode refused
# "JARVIS, take a screenshot" (2026-07-21 audit). ONE implementation now.


def _split_on_and(chunk: str) -> list[str]:
    """Split `chunk` on bare ' and ', but only at boundaries where the
    right-hand side opens with a recognized command verb. This stops
    'Michael Jackson and the Jackson 5' / 'Earth Wind and Fire' from
    being torn apart while still catching 'play X and start Y'."""
    pieces: list[str] = []
    last = 0
    for m in _AND_SEP_RE.finditer(chunk):
        rhs = chunk[m.end():]
        if _looks_like_command_start(rhs):
            pieces.append(chunk[last:m.start()])
            last = m.end()
    pieces.append(chunk[last:])
    return pieces


def _split_on_comma(chunk: str) -> list[str]:
    """Split `chunk` on a bare ', ', but only where the right-hand side opens
    with a recognized command verb — the same gate _split_on_and uses. This
    keeps 'play Earth, Wind and Fire' and 'call Bob, Jr.' intact while still
    catching 'dim the lights, play jazz'. 2026-07-14 bug-hunt #10."""
    pieces: list[str] = []
    last = 0
    for m in _COMMA_SEP_RE.finditer(chunk):
        rhs = chunk[m.end():]
        if _looks_like_command_start(rhs):
            pieces.append(chunk[last:m.start()])
            last = m.end()
    pieces.append(chunk[last:])
    return pieces


def _split_chain(utterance: str) -> list[str]:
    """Split into segments using strong separators eagerly, then bare
    ' and ' only at command-verb boundaries.

    Returns trimmed segments. A single-segment result means no chain
    was detected.
    """
    s = _strip_lead_filler(utterance)
    # Trim trailing punctuation that the LLM / Whisper sometimes adds.
    s = _PUNCT_TAIL.sub("", s)

    strong = _STRONG_SEP_RE.split(s)
    expanded: list[str] = []
    for chunk in strong:
        for comma_piece in _split_on_comma(chunk):
            for piece in _split_on_and(comma_piece):
                expanded.append(piece)
    return [p.strip() for p in expanded if p and p.strip()]


# ──────────────────────────────────────────────────────────────────────────
#  MATCHING
# ──────────────────────────────────────────────────────────────────────────

def _resolve_action(rule: dict, available_actions: Iterable[str]) -> str | None:
    """Return the first action name (primary or fallback) that's registered."""
    actions = set(available_actions)
    primary = rule.get("action")
    if primary and primary in actions:
        return primary
    for fb in rule.get("fallbacks", []) or []:
        if fb in actions:
            return fb
    return None


def _match_segment(segment: str, available_actions: Iterable[str]) -> ChainStep | None:
    """Try every rule against `segment`. Return the first match whose action
    is actually registered, else None."""
    seg = _strip(segment)
    for rule in _INTENT_RULES:
        action_name = _resolve_action(rule, available_actions)
        if not action_name:
            continue
        for pat in rule["_compiled"]:
            m = pat.match(seg)
            if not m:
                continue
            try:
                arg = rule["arg_fn"](m)
            except Exception:
                arg = ""
            return ChainStep(
                action=action_name,
                arg=arg,
                confirmation=rule["confirmation"],
                source=segment,
            )
    return None


# ──────────────────────────────────────────────────────────────────────────
#  PUBLIC API
# ──────────────────────────────────────────────────────────────────────────

def match_single_intent(
    utterance: str,
    available_actions: Iterable[str],
) -> ChainStep | None:
    """Try to match `utterance` against the intent rules as a single command.

    Same rule set as the chain resolver, but treats the entire utterance
    as one segment instead of splitting on chain separators. Filler
    lead-ins ("could you", "please", "jarvis,") and trailing punctuation
    are stripped before matching.

    Returns the matched ChainStep (action name, arg string, confirmation
    phrase) when the utterance maps cleanly onto one rule, else None.
    Used by core.mode_router for Controlled mode dispatch, where the
    user wants deterministic skill matching with no LLM in the loop.
    """
    if not utterance or not utterance.strip():
        return None
    s = _strip_lead_filler(utterance)
    s = _PUNCT_TAIL.sub("", s).strip()
    if not s:
        return None
    return _match_segment(s, available_actions)


def command_chain_resolver(
    utterance: str,
    available_actions: Iterable[str],
) -> ChainResult | None:
    """Detect multi-step intents in `utterance`.

    Returns a ChainResult only when:
      • the utterance splits into ≥2 segments via a chain separator, AND
      • at least 2 segments match known intent rules whose target action
        is in `available_actions`.

    Otherwise returns None (caller should fall through to the LLM).
    """
    if not utterance or not utterance.strip():
        return None

    segments = _split_chain(utterance)
    if len(segments) < 2:
        return None

    steps: list[ChainStep] = []
    unknown: list[str] = []
    for seg in segments:
        step = _match_segment(seg, available_actions)
        if step is not None:
            steps.append(step)
        else:
            unknown.append(seg)

    # Conservative: require at least 2 matched steps to treat this as a
    # chain. One match + one unknown could just be a normal sentence the
    # LLM should handle.
    if len(steps) < 2:
        return None

    return ChainResult(steps=steps, unknown=unknown)


# Words used to count chained steps in the consolidated confirmation.
_COUNT_WORDS = {
    2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven",
}


# Canonical marker list lives in core/failure_markers.py and is shared with
# bobert_companion._is_failure so the two can't drift. Actions return free-text
# strings; these substrings (case-insensitive) flag a result as a failure even
# though the call didn't raise.
_FAIL_MARKERS = FAILURE_MARKERS


def _is_failure_result(result) -> bool:
    if not isinstance(result, str) or not result:
        return False
    lower = result.lower()
    return any(m in lower for m in _FAIL_MARKERS)


# Honest NO-OP results: not errors, but the step did nothing, so the rule's
# success phrase would be false. "pause the music and turn it down" with
# nothing playing said "music paused" (2026-10-01). Chain-only on purpose:
# FAILURE_MARKERS also drives the monolith's failure re-prompt, and the
# single-command pause_music path already voices these results as they are.
_CHAIN_NOOP_MARKERS: dict[str, str] = {
    "nothing seems to be playing": "nothing was playing",
    "pyautogui unavailable": "media keys unavailable",
}


def _noop_phrase(result) -> str | None:
    """The consolidated-line phrase for a no-op step result, else None."""
    if not isinstance(result, str) or not result:
        return None
    low = result.lower()
    for marker, phrase in _CHAIN_NOOP_MARKERS.items():
        if marker in low:
            return phrase
    return None


def _failure_phrase(result: str, fallback: str) -> str:
    """Compress a failure result into one short phrase for the consolidated reply."""
    if not isinstance(result, str) or not result.strip():
        return f"{fallback} failed"
    s = result.strip().split("\n", 1)[0]
    # A TERMINAL line is already his sentence (2026-12-12: "play X on
    # spotify and set a timer" said "failed (final): You don't use ...").
    if s.lower().startswith(TERMINAL_FAILURE_PREFIX):
        s = s[len(TERMINAL_FAILURE_PREFIX):].lstrip()
    s = re.split(r"[.!?](?:\s|$)", s, maxsplit=1)[0].strip()
    if not s:
        return f"{fallback} failed"
    s = _PUNCT_TAIL.sub("", s)
    if s[:1].isupper() and not s.startswith(("JARVIS", "J.A.R.V.I.S.")):
        s = s[0].lower() + s[1:]
    if len(s) > 80:
        s = s[:77].rstrip() + "..."
    return s


def _format_consolidated(steps: list[ChainStep], unknown: list[str]) -> str:
    """Build the single TTS line summarizing what got dispatched.

    Example output:
      "Three things, sir: music queued, focus mode armed, timer set."
    """
    n = len(steps)
    word = _COUNT_WORDS.get(n, str(n))
    confirmations = [s.confirmation for s in steps]
    line = f"{word} things, sir: " + ", ".join(confirmations) + "."
    if unknown:
        # Note dropped segments succinctly — keeps the user informed
        # without dumping them into a chatty multi-sentence reply.
        if len(unknown) == 1:
            line += f" I didn't catch '{unknown[0]}', though."
        else:
            line += f" {len(unknown)} other items I couldn't place."
    return line


def resolve_and_dispatch(
    utterance: str,
    actions: dict[str, Callable[[str], str]],
    is_self_voiced: Callable[[str], bool] | None = None,
) -> str | None:
    """One-call entry point used by the main loop.

    Resolves the chain and, if successful, runs each step against the
    `actions` dict in order. Returns the consolidated TTS confirmation
    string, or None if no chain was detected.

    Action exceptions are caught per-step so one failing step never
    aborts the rest of the chain. A failed step is reported in the
    consolidated line as 'X failed'.

    ``is_self_voiced(name)``: an action that does all of its own talking
    (a device dialogue) is never run as a chain step: it is skipped with a
    log line, like an unregistered action. Default: nothing is.
    """
    result = command_chain_resolver(utterance, actions.keys())
    if result is None:
        return None

    # Re-check action availability BEFORE executing anything. An action can be
    # de-registered between resolve and dispatch (actions.get() -> None). If we
    # discover that mid-execution and then bail with <2 survivors, the caller
    # treats None as 'no chain' and re-runs the surviving command through the
    # LLM path — double-executing it (timer started twice, volume applied
    # twice). Resolving availability up front means that when we bail, NOTHING
    # has run yet, so the LLM fall-through is safe.
    runnable: list[tuple[ChainStep, Callable[[str], str]]] = []
    for step in result.steps:
        if is_self_voiced is not None:
            try:
                _sv = bool(is_self_voiced(step.action))
            except Exception:
                _sv = False
            if _sv:
                print(f"  [chain] skipped self-voiced action {step.action}")
                result.unknown.append(step.source)
                continue
        fn = actions.get(step.action)
        if fn is None:
            # Race: action was registered when we resolved but isn't now.
            # Demote to unknown.
            result.unknown.append(step.source)
            continue
        runnable.append((step, fn))

    if len(runnable) < 2:
        # Too few survivors to be a chain. Bail BEFORE executing so the caller
        # can safely fall through to the LLM with nothing double-dispatched.
        return None

    dispatched: list[ChainStep] = []
    for step, fn in runnable:
        try:
            rv = fn(step.arg)
            _noop = _noop_phrase(rv)
            if _is_failure_result(rv) or _noop:
                # Action ran without raising but returned a failure marker
                # (or an honest "did nothing") — surface that instead of the
                # success confirmation so the user hears what really happened.
                dispatched.append(ChainStep(
                    action=step.action,
                    arg=step.arg,
                    confirmation=_noop or _failure_phrase(rv, step.confirmation),
                    source=step.source,
                ))
            else:
                dispatched.append(step)
        except Exception as e:
            # Keep the step's slot but flag the failure in the
            # confirmation so the user knows it didn't land.
            dispatched.append(ChainStep(
                action=step.action,
                arg=step.arg,
                confirmation=f"{step.confirmation} failed ({type(e).__name__})",
                source=step.source,
            ))

    # Every runnable step appends exactly one entry above (success, failure
    # marker, or caught exception all append), so len(dispatched) == len(runnable)
    # >= 2 here. We must NOT return None once actions have executed: that would
    # let the caller re-run them via the LLM. The <2 floor now lives in the
    # pre-execution availability check above.
    return _format_consolidated(dispatched, result.unknown)
