"""What a timer or alarm turn says around its action's result (v3.0.36).

Two live faults from 2026-12-11, both in the words spoken around a
schedule action the brain ran:

  * A cancel that found nothing still got its "Done, sir" voiced. The reply
    is written before its actions run: "Done, sir. [ACTION: cancel_alarm, at
    6]" was spoken as "Done, sir." and then the real answer, "Which alarm,
    sir?". The result hold (bobert_companion._result_hold_cut) keeps the
    prose BEFORE a held token; for a cancel that missed (cancel_missed) that
    prose is a claim the result contradicts, so none of it is spoken and the
    result says what happened.

  * A timer the brain set was confirmed with only "Certainly, sir." -
    set_timer's result ("timer #3 set - will remind you in 5m") is
    deliberately not voiced (a side effect: the inline reply confirms it),
    so he never heard the length or when it would go off. When the spoken
    reply names no length, timer_set_line gives one short line with words,
    never "5m" (TTS reads "5 metres"): "5 minutes, sir - it goes off at
    4:43 PM."

Pure: no clock of its own (``now`` is passed), no I/O. Never raises.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Optional

CANCEL_ACTIONS = ("cancel_alarm", "cancel_timer")

# A cancel that did something: "Cancelled the 9:00 PM alarm, sir.",
# "cancelled timer #3, sir.", "cancelled 2 timer(s), sir.", "Alarm stopped,
# sir.", "replaced ...". Anything else - "Which alarm, sir?", "There is no
# alarm #9", "no timer #1", "there are no timers running", "I don't see a
# timer matching" - is a miss.
_CANCEL_DONE_RE = re.compile(
    r"\s*(?:cancell?ed\b|alarm (?:stopped|off)\b)", re.IGNORECASE)


def cancel_missed(name, result) -> bool:
    """True when ``name`` is cancel_alarm / cancel_timer and its ``result``
    says nothing was cancelled (a which-question, no such alarm or timer).
    Never raises."""
    try:
        if str(name or "").strip().lower() not in CANCEL_ACTIONS:
            return False
        if not isinstance(result, str) or not result.strip():
            return False
        return _CANCEL_DONE_RE.match(result) is None
    except Exception:
        return False


# set_timer's result (skills/timer.py): "timer #3 set — will remind you in
# 5m: 'check the oven'" / "replaced timer #2 with timer #3 — will ...".
_SET_RE = re.compile(
    r"^(?:timer #\d+ set|replaced timer #\d+ with timer #\d+)\s*[—-]+\s*"
    r"will remind you in (?P<when>[0-9hms ]+?)(?::\s*'(?P<label>.*)')?\s*$")
_PART_RE = re.compile(r"(\d+)\s*([hms])")
# The spoken reply already names a length ("five minutes", "a 5-minute
# timer", "half an hour", "90 seconds").
_NUM_WORDS = (r"\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
              r"eleven|twelve|fifteen|twenty|thirty|forty|forty-five|fifty|"
              r"sixty|ninety|half|a couple of|couple of|a few")
_LENGTH_SAID_RE = re.compile(
    rf"\b(?:{_NUM_WORDS})(?:\s+and\s+a\s+half)?[\s-]*"
    r"(?:secs?|seconds?|mins?|minutes?|hrs?|hours?)\b", re.IGNORECASE)
_UNIT = {"h": ("hour", 3600), "m": ("minute", 60), "s": ("second", 1)}


def _secs(when: str) -> Optional[int]:
    parts = _PART_RE.findall(when or "")
    if not parts:
        return None
    return sum(int(n) * _UNIT[u][1] for n, u in parts)


def _length_words(when: str) -> str:
    """ "5m 30s" -> "5 minutes 30 seconds"; "1h 0m" -> "1 hour"."""
    out = []
    for n, u in _PART_RE.findall(when or ""):
        n = int(n)
        if n == 0:
            continue
        word = _UNIT[u][0]
        out.append(f"{n} {word}{'' if n == 1 else 's'}")
    return " ".join(out)


def _clock(t: datetime) -> str:
    h = t.hour % 12 or 12
    return f"{h}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def timer_set_line(result, spoken, now=None) -> str:
    """The short confirmation to add after a brain-set timer, or "" when
    none is needed: ``result`` is not set_timer's success line, or the
    ``spoken`` reply already names a length. ``now`` (a datetime) gives the
    clock time it goes off; without it only the length is said. Never
    raises."""
    try:
        if not isinstance(result, str):
            return ""
        m = _SET_RE.match(result.strip())
        if not m:
            return ""
        if _LENGTH_SAID_RE.search(spoken or ""):
            return ""
        words = _length_words(m.group("when"))
        secs = _secs(m.group("when"))
        if not words or not secs:
            return ""
        label = (m.group("label") or "").strip()
        line = f"{words[:1].upper()}{words[1:]}, sir"
        if label:
            line += f", for {label}"
        if isinstance(now, datetime):
            line += f" - it goes off at {_clock(now + timedelta(seconds=secs))}"
        return line + "."
    except Exception:
        return ""
