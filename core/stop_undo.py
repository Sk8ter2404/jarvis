"""stop_undo - a bare "stop" and "put it back", recognised without the brain
(2026-12-11, live daily test).

Two live turns went wrong because the brain picked the action:

  * a bare "stop" (meant to cut JARVIS off) ran the desk robot's stop action
    and latched it, though the robot was not moving and nobody named it;
  * "actually put it back", right after "turn the volume down a little",
    ran undo_last_move (the FILE-move undo) twice instead of volume_up.

This module only RECOGNISES; bobert_companion acts on what it returns
(_bare_stop_shortcut, maybe_undo_last_change, _file_undo_route_reply):

  * ``is_bare_stop(text)`` - the WHOLE line is a plain stop ("stop", "stop
    it", "shut up", "that's enough" ...). "stop the music", "stop the
    <robot>", "stop exploring", "never mind" and "emergency stop" are not.
  * ``is_undo_request(text)`` - the whole line asks to put back the last
    change ("put it back", "change it back", "undo that", "set it back the
    way it was"). "put it back together" and "go back" are not.
  * ``mentions_files(text)`` - the words are about files / folders / a move.
  * ``plan_undo(text, history, now)`` - what that undo means, judged from the
    replay history (bobert_companion._action_history entries: dicts with
    action, arg, result, at, turn and, for an undo JARVIS made, undo=True):
      ('files',)                 the file-move undo (its own yes/no question);
      ('inverse', [(name, arg)]) the inverse of every simple change the last
                                 turn made (volume_down -> volume_up ...);
      ('volume', [(name, arg)])  the newest change was a volume change
                                 (volume_up / volume_down / set_volume):
                                 restore_volume puts back the level from
                                 before JARVIS's first change of the run; the
                                 list is the last turn's plain inverse, the
                                 fallback when no level is on record
                                 (2026-12-11, live "ok that's too loud put it
                                 back to where it was" after two nudges);
      ('already',)               the last thing JARVIS did WAS an undo;
      None                       not an undo, or nothing simple to undo -
                                 the turn goes to the routes / the brain.

Pure stdlib plus core helpers; no state, never raises.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from core.failure_markers import FAILURE_MARKERS
from core.lead_fillers import strip_lead_filler

__all__ = ["INVERSE", "UNDO_WINDOW_S", "VOLUME_CHANGES", "is_bare_stop",
           "is_undo_request", "mentions_files", "plan_undo"]

# ── Bare stop ──────────────────────────────────────────────────────────────
# The shared stop vocabulary (core.dialogue.STOP_PHRASES / core.
# device_speech_filter.STOP_WORDS), minus what is not a plain "stop talking":
# "never mind" / "cancel" / "abort" answer a question or a task, and
# "estop" / "emergency" are a device's emergency stop.
_BARE_STOP_LINES = frozenset({
    "stop", "stop it", "stop that", "stop talking", "stop now",
    "shut up", "quiet", "hush", "shush", "enough", "that's enough",
    "that is enough", "that'll do", "that will do", "knock it off",
})
# Courtesy words peeled off either end of the line before the match.
_COURTESY = frozenset({"please", "sir", "jarvis", "okay", "ok", "now", "hey",
                       "oh", "um", "uh", "just", "alright", "all", "right"})
_PUNCT_RE = re.compile(r"[^\w\s']+")


def _norm(text) -> str:
    s = str(text or "").replace("’", "'").replace("‘", "'")
    s = _PUNCT_RE.sub(" ", s.lower())
    return " ".join(s.split())


def _peel(words: list, keep_last: int = 1) -> list:
    """Courtesy words off both ends (at least ``keep_last`` words kept)."""
    while len(words) > keep_last and words[0] in _COURTESY:
        words = words[1:]
    while len(words) > keep_last and words[-1] in _COURTESY:
        words = words[:-1]
    return words


def _core_words(text) -> list:
    s = strip_lead_filler(_norm(text))
    return _peel(s.split())


def is_bare_stop(text) -> bool:
    """True when the WHOLE line is a plain stop: one of _BARE_STOP_LINES
    after the wake word, a lead filler and courtesy words are taken off
    ("Jarvis, stop.", "okay stop", "stop it please", "stop stop"). Anything
    that names what to stop ("stop the music", "stop the <robot>", "stop
    exploring") is not. Never raises."""
    try:
        words = _core_words(text)
        if not words:
            return False
        if all(w == "stop" for w in words):
            return True
        return " ".join(words) in _BARE_STOP_LINES
    except Exception:
        return False


# ── Undo the last change ───────────────────────────────────────────────────
# A whole line asking to put back what JARVIS just changed. Lead words
# ("actually", "no", "wait", "oh") come off first; "back together" (the
# hologram), "back on" and "go back" (the screen route's undo_click) never
# match because the pattern must cover the whole line.
_UNDO_LEAD = frozenset({"actually", "no", "nope", "wait", "oh", "um", "uh",
                        "hmm", "hey", "jarvis", "sir", "please", "okay", "ok",
                        "so", "and", "just", "sorry", "hold", "on", "yeah",
                        "can", "could", "would", "you"})
_THING = (r"(?:it|that|this|them|those|everything|things|the\s+(?:file|folder|"
          r"document|photo|picture|download)s?|my\s+(?:file|folder|document|"
          r"photo|picture)s?)")
_HOW = (r"(?:\s+(?:the\s+way\s+it\s+was|how\s+it\s+was|to\s+how\s+it\s+was|"
        r"where\s+it\s+was|to\s+where\s+it\s+was|like\s+it\s+was|"
        r"to\s+what\s+it\s+was|to\s+normal|again)(?:\s+before)?)?")
# A complaint said in front of the undo ("ok that's too loud put it back to
# where it was", live 2026-12-11): peeled off like a lead word. Only a short
# fixed clause - "too loud" / "too quiet" / "not right" / "wrong" - so a line
# that asks something else first is still not an undo.
_COMPLAINT_RE = re.compile(
    r"^(?:(?:that'?s|that\s+is|it'?s|it\s+is|this\s+is|its)\s+)?"
    r"(?:(?:way|much|far|a\s+(?:bit|little)(?:\s+bit)?|kind\s+of|kinda|"
    r"really|still)\s+)?"
    r"(?:too\s+(?:loud|quiet|soft|low|high|much|bright|dim|dark|fast|slow)"
    r"|not\s+(?:right|it|good|what\s+i\s+(?:wanted|meant|asked\s+for))"
    r"|wrong|worse)"
    r"\s+")
_UNDO_RE = re.compile(
    r"^(?:"
    r"(?:put|set|change|turn|switch|move)\s+" + _THING + r"\s+back"
    + _HOW +
    r"|undo\s+(?:that|it|this|the\s+last\s+(?:change|thing|one|action|step|"
    r"move)|what\s+you\s+(?:just\s+)?did|that\s+move|the\s+move)"
    r"|revert\s+(?:that|it|this)(?:\s+back)?" + _HOW +
    r")$")
_FILE_WORD_RE = re.compile(
    r"\b(?:files?|folders?|documents?|docs?|downloads?|desktop|photos?|"
    r"pictures?|move|moved|moving|resume|invoice)\b")


def _undo_core(text) -> str:
    words = _norm(text).split()
    while words and words[0] in _UNDO_LEAD:
        words = words[1:]
    # One complaint clause, then any lead words after it ("that's too loud,
    # so put it back").
    m = _COMPLAINT_RE.match(" ".join(words) + " ")
    if m:
        words = " ".join(words)[m.end():].split()
        while words and words[0] in _UNDO_LEAD:
            words = words[1:]
    while words and words[-1] in ("please", "sir", "jarvis", "now", "for",
                                  "me", "thanks", "thank", "you"):
        words = words[:-1]
    return " ".join(words)


def is_undo_request(text) -> bool:
    """True when the whole line asks to put back the last change: "put it
    back", "actually put it back", "change it back", "undo that", "set it
    back the way it was", "move the file back". "put it back together",
    "put the kettle back on", "go back" and "take that back" are not. Never
    raises."""
    try:
        core = _undo_core(text)
        return bool(core) and _UNDO_RE.match(core) is not None
    except Exception:
        return False


def mentions_files(text) -> bool:
    """True when the words are about a file, a folder or a move. Never
    raises."""
    try:
        return _FILE_WORD_RE.search(_norm(text)) is not None
    except Exception:
        return False


# A simple change -> the action that puts it back. Only one-step, exact
# inverses: set_volume, lights and the rest go to the brain.
INVERSE = {
    "volume_down": "volume_up",
    "volume_up": "volume_down",
    "volume_mute": "volume_unmute",
    "volume_unmute": "volume_mute",
    "pause_music": "resume_music",
    "resume_music": "pause_music",
}
# Changes of the volume LEVEL: "put it back" after one of these restores the
# level from before JARVIS's first change of the run (restore_volume).
VOLUME_CHANGES = frozenset({"volume_up", "volume_down", "set_volume"})
# Actions that only read (they change nothing, so they never block an undo
# of a change made in the same turn).
_READ_ONLY = frozenset({"audio_check", "system_pulse", "get_time",
                        "now_playing", "what_is_playing"})
UNDO_WINDOW_S = 120.0


def _changed_nothing(result) -> bool:
    """True when an action's result says it changed nothing (already in that
    state, or it failed)."""
    low = str(result or "").lower()
    if "already" in low or "unavailable" in low:
        return True
    return any(m in low for m in FAILURE_MARKERS)


def plan_undo(text, history: Iterable, now: float,
              window_s: float = UNDO_WINDOW_S) -> Optional[tuple]:
    """What "put it back" means right now (see the module docstring).
    ``history`` holds replay entries oldest first; ``now`` is time.time().
    Never raises (None)."""
    try:
        if not is_undo_request(text):
            return None
        if mentions_files(text):
            return ("files",)
        entries = [e for e in (history or ()) if isinstance(e, dict)
                   and (now - float(e.get("at") or 0.0)) <= window_s]
        # The newest CHANGE: a read ("what's the volume now?") after it is
        # not what he wants put back.
        while entries and str(entries[-1].get("action") or "").strip() \
                .lower() in _READ_ONLY:
            entries = entries[:-1]
        if not entries:
            return None
        newest = entries[-1]
        if newest.get("undo"):
            return ("already",)
        name = str(newest.get("action") or "").strip().lower()
        if name == "move_file":
            return ("files",)
        volume = name in VOLUME_CHANGES
        if name not in INVERSE and not volume:
            return None
        turn = newest.get("turn")
        steps = []
        for e in reversed(entries):
            if e.get("turn") != turn:
                break
            n = str(e.get("action") or "").strip().lower()
            if n in INVERSE:
                if not _changed_nothing(e.get("result")):
                    steps.append((INVERSE[n], ""))
            elif volume and n == "set_volume":
                # No one-step inverse: restore_volume covers it.
                continue
            elif n not in _READ_ONLY:
                # A turn that also changed something with no simple inverse:
                # the brain decides.
                return None
        if volume:
            return ("volume", steps)
        return ("inverse", steps) if steps else None
    except Exception:
        return None
