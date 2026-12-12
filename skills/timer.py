"""
Timer / reminder skill for JARVIS.

Actions added:
  set_timer, <duration> [| <message>] e.g. "5 minutes", "5 minutes for tea",
                                      "an hour and a half", or the legacy
                                      "5 minutes | check the oven"
  list_timers                         show what's pending
  cancel_timer[, <id|label|all>]      no arg → cancel the running/soonest one;
                                      a number → that id; "all" → clear all;
                                      text → match a timer by its message.
                                      In an owner turn, ids / "all" / "that"
                                      are checked against his words
                                      (TIMER_CANCEL_GROUNDING).

When a timer fires it writes the reminder to pending_speech.json in the project
root. The JARVIS main loop polls that file between listen cycles and speaks any
pending messages aloud.
"""
import importlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta

_PROJECT_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SPEECH_QUEUE = os.path.join(_PROJECT_DIR, "pending_speech.json")

# Ensure the project root is importable so `core.atomic_io` resolves whether
# this module is loaded as `skills.timer` or run directly.
if _PROJECT_DIR not in sys.path:  # pragma: no cover - import-time sys.path guard; already satisfied under the test harness (root on path)
    sys.path.insert(0, _PROJECT_DIR)

from core.atomic_io import _atomic_write_json  # noqa: E402

# File-level lock so concurrent timer firings don't interleave their
# read-modify-write on pending_speech.json and corrupt it.
_speech_lock = threading.Lock()

_timers: dict[int, tuple[threading.Timer, str, float]] = {}
_next_id = [1]
_lock    = threading.Lock()

# Pending timers survive a restart (2026-10-01). They lived only in _timers,
# and only a blue/green handoff carried them over - so a crash, the watchdog,
# tray Restart, "restart yourself" or an upgrade silently dropped every
# reminder JARVIS had already promised ("will remind you in 45m"). Every
# set / fire / cancel / restore rewrites this snapshot; boot re-arms it via
# restore_persisted_timers(). Resolved at call time through core.paths, so a
# staging process or a test run (JARVIS_DATA_DIR) never touches live data/.
_TIMERS_FILE_NAME = "timers.json"
# Serialises snapshot+write so an older snapshot can never land last.
_persist_lock = threading.Lock()


def _timers_file() -> str:
    from core import paths as _paths
    return _paths.data_file(_TIMERS_FILE_NAME)


def _persist() -> None:
    """Write the live timers to the timers file. Call with _lock NOT held
    (enumerate_timers takes it). Never raises: a failed write costs only
    the restart-survival of this change, never the timer itself."""
    try:
        with _persist_lock:
            _atomic_write_json(_timers_file(), enumerate_timers())
    except Exception as e:
        print(f"  [timer] could not save timers ({e})")


def restore_persisted_timers() -> int:
    """Re-arm the timers saved by the previous process. Returns the count
    restored. restore_timers skips ids already armed (a same-boot handoff
    restore) and fires overdue ones at once."""
    try:
        with open(_timers_file(), "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return 0
    except Exception as e:
        print(f"  [timer] could not read saved timers ({e})")
        return 0
    return restore_timers(data)


# Spelled-out small numbers the LLM (and users) emit in voice transcripts:
# "set a timer for five minutes", "ten min". Kept short — anything bigger is
# almost always dictated as digits.
_WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "forty five": 45,
    "sixty": 60, "ninety": 90,
}

# A number followed by a unit word, as two shapes unified into one finditer
# via an alternation:
#   digits + (optionally bare-letter) unit:  "10m", "5 min", "30 seconds"
#   spelled word + a SPELLED-OUT unit only:  "five minutes", "ten min"
# Bare single-letter units (s/m/h/d) are allowed ONLY after digits — nobody
# writes "tenm", and allowing a lone letter after a word makes the 'd' in
# "and" parse as a day. group(1)/group(2) = digit form; group(3)/group(4) = word form.
_DUR_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)\b"
    r"|"
    r"\b([a-z]+)\s+(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b"
)

# "half an hour" / "half a minute" — the whole span, so we can both add 0.5
# of the unit AND remove it from the text before the digit+unit scan (else
# the 'an hour' inside would also score a full hour).
_HALF_UNIT_RE = re.compile(
    r"\bhalf\s+(?:an?\s+)?(hour|hr|minute|min|day|second|sec)s?\b")
# "<unit> and a half" → add 0.5 of that trailing unit.
_AND_HALF_RE = re.compile(
    r"\b(hour|hr|minute|min|day|second|sec)s?\s+and\s+a\s+half\b")


def _unit_seconds(unit: str) -> int:
    if unit in ("s",) or unit.startswith("sec"):
        return 1
    if unit in ("m",) or unit.startswith("min"):
        return 60
    if unit in ("h",) or unit.startswith(("hr", "hour")):
        return 3600
    if unit in ("d",) or unit.startswith("day"):
        return 86400
    return 0


def _word_to_num(tok: str) -> float | None:
    tok = tok.strip()
    try:
        return float(tok)
    except ValueError:
        return _WORD_NUMBERS.get(tok)


def _parse_clock_time(text: str) -> int | None:
    """If `text` names an absolute CLOCK time ('8 pm', '7:30 am', '20:00'),
    return seconds from now until the next occurrence of it (today, or tomorrow
    if it has already passed). Else None.

    Without this, 'remind me at 8 pm' fell through to the bare-number rule and
    set an 8-MINUTE timer (the 'pm' was ignored) — a silent wrong result."""
    t = (text or "").strip().lower()
    hour = minute = None
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?\b", t)
    if m:
        hour = int(m.group(1)) % 12
        if m.group(3) == "p":
            hour += 12
        minute = int(m.group(2) or 0)
    else:
        # 24-hour "20:00" / "07:30" — require the colon so a bare "8" isn't read
        # as a time (that stays a duration).
        m2 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", t)
        if m2:
            hour, minute = int(m2.group(1)), int(m2.group(2))
    if hour is None or not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    now = datetime.fromtimestamp(time.time())
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return int((target - now).total_seconds())


def _parse_duration(text: str) -> int | None:
    """Parse a free-text duration → total seconds, or None if unparseable.

    Handles the shapes the local LLM and users actually emit:
      '5 minutes', '30 seconds', '2 hours', '1 day'   (digit + unit)
      '5 min', '10m', '90 secs', '1h'                 (abbrev / bare-letter unit)
      'five minutes', 'an hour', 'ten min'            (spelled-out number)
      '1 hour 30 minutes', '2 hours 15 minutes'       (combined units, summed)
      'an hour and a half', 'half an hour'            ('and a half' / 'half a')
      '5'                                             (bare number → minutes)
    """
    text = (text or "").strip().lower()
    if not text:
        return None

    # An absolute clock time ('8 pm', '7:30 am', '20:00') wins over the
    # duration rules below — otherwise '8 pm' loses its 'pm' and becomes an
    # 8-MINUTE timer.
    clock = _parse_clock_time(text)
    if clock is not None:
        return clock

    total = 0.0
    found = False

    # '<unit> and a half' first (covers 'an hour and a half') — add 0.5 of the
    # trailing unit. The leading 'an hour' is still scored as a full unit below.
    tail = _AND_HALF_RE.search(text)
    if tail:
        total += 0.5 * _unit_seconds(tail.group(1))
        found = True

    # 'half an hour' / 'half a minute' → 0.5 of the named unit, then REMOVE the
    # span so the 'an hour' inside it isn't double-counted as a full hour.
    def _half_repl(m):
        nonlocal total, found
        total += 0.5 * _unit_seconds(m.group(1))
        found = True
        return " "
    text = _HALF_UNIT_RE.sub(_half_repl, text)

    for m in _DUR_UNIT_RE.finditer(text):
        num_tok = m.group(1) if m.group(1) is not None else m.group(3)
        unit_tok = m.group(2) if m.group(2) is not None else m.group(4)
        num = _word_to_num(num_tok)
        if num is None:
            continue
        per = _unit_seconds(unit_tok)
        if per:
            total += num * per
            found = True

    if not found:
        # Bare number with no unit ("5", "for 5", "set a timer for 5") — JARVIS
        # convention is minutes, matching how people speak. Accept a lone digit
        # token anywhere, or a single spelled-out number word.
        digits = re.findall(r"\d+(?:\.\d+)?", text)
        if len(digits) == 1:
            num = float(digits[0])
            if num > 0:
                return int(round(num * 60))
        if not digits:
            # No digits → try a single spelled-out number word ("five").
            # Exclude the articles 'a'/'an' (they're filler here, not a real
            # count — otherwise "set a timer" with no number → a phantom 1-min
            # timer). A real count requires an explicit number word.
            words = [w for w in re.findall(r"[a-z]+", text)
                     if w in _WORD_NUMBERS and w not in ("a", "an")]
            if len(words) == 1:
                num = _WORD_NUMBERS[words[0]]
                if num > 0:
                    return int(round(num * 60))
        return None

    secs = int(round(total))
    return secs if secs > 0 else None


def _enqueue_speech(message: str, key: str | None = None):
    """Append a reminder to pending_speech.json for the main loop to speak.

    Routes through bobert_companion.proactive_announce() so this skill shares
    one write path with every other pending_speech.json co-writer
    (bambu_monitor, status_panel, night_owl_mode, screen_watch,
    …) and they don't race each other. Falls back to a local atomic write
    only when the parent module isn't loaded yet (import-time registration /
    unit tests) or the announcer call fails — so a broken parent import
    can't silence a timer.

    `key` (2026-10-01) is the timer's own identity ("timer#3"), handed to the
    drainer as its dedupe key. Every unlabelled timer speaks the SAME text,
    and the drainer used to drop a line whose text was spoken in the last
    60 s — so "set a 30 second timer", then the same again, went silent the
    second time. Keyed by number, different timers are all spoken."""
    try:
        bc = importlib.import_module("bobert_companion")
        announcer = getattr(bc, "proactive_announce", None)
        if callable(announcer):
            if key:
                announcer(message, source="timer", dedupe_key=key)
            else:
                announcer(message, source="timer")
            return
    except Exception:
        pass

    with _speech_lock:
        data = []
        if os.path.exists(_SPEECH_QUEUE):
            try:
                with open(_SPEECH_QUEUE, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = []
        # Tagged like proactive_announce's entries (2026-10-01): standby
        # speaks only the owner's own reminders, keyed on "source".
        entry = {"ts": time.time(), "message": message, "source": "timer"}
        if key:
            entry["dedupe_key"] = key
        data.append(entry)
        try:
            _atomic_write_json(_SPEECH_QUEUE, data)
        except Exception as e:
            # Atomic write failed (e.g. read-only network share, full disk,
            # permission denied). Fall back to console so the reminder isn't
            # silently lost — at minimum the user sees it in the log stream.
            print(f"  [timer] speech-queue write failed ({e}); reminder: {message}")


def _spoken_remaining(seconds: int) -> str:
    """'45 seconds', '4 minutes 10 seconds', '1 hour 5 minutes', '2 days 3
    hours' — words, because TTS reads "4m" as "4 metres"."""
    s = max(0, int(seconds))

    def unit(n, word):
        return f"{n} {word}" + ("" if n == 1 else "s")
    if s < 60:
        return unit(s, "second")
    if s < 3600:
        m, sec = divmod(s, 60)
        return unit(m, "minute") + (f" {unit(sec, 'second')}" if sec else "")
    if s < 86400:
        h, rest = divmod(s, 3600)
        m = rest // 60
        return unit(h, "hour") + (f" {unit(m, 'minute')}" if m else "")
    d, rest = divmod(s, 86400)
    h = rest // 3600
    return unit(d, "day") + (f" {unit(h, 'hour')}" if h else "")


def _scheduled_reminder_count() -> int:
    """How many SPOKEN reminders core.scheduler is holding - jobs that run
    say_aloud (the schedule_once / schedule_recurring reminder shape), not
    JARVIS's own housekeeping jobs (the self-diagnostic's interval sweep, the
    Hue reconnect). 0 when the scheduler is not running. Never raises."""
    try:
        from core import scheduler as _sched
        n = 0
        for job in _sched.list_jobs() or []:
            if not isinstance(job, dict):
                continue
            steps = [job.get("action")] + [
                (st or {}).get("action") for st in (job.get("chain") or [])
                if isinstance(st, dict)]
            if "say_aloud" in steps:
                n += 1
        return n
    except Exception:
        return 0


def describe_timers(now: float | None = None) -> str:
    """The real timers, one spoken line — list_timers' answer (2026-10-01).

    The 09-05 live diagnostic: "list_timers can make things up". The store
    was never wrong; what the owner heard was the MODEL's own words about
    timers (the monolith now refuses those — see its _TIMER_STATE_CLAIM_RE),
    next to this action's terse "no active timers" / "#1: 'tea' in 4m 10s"
    (TTS: "four metres"). This line is built only from _timers: "No timers
    are running, sir." when there are none, else each timer by number,
    label and time left in words. Spoken reminders held by the scheduler
    (schedule_once / schedule_recurring + say_aloud) are a separate list -
    when any exist the line says so and names the command, instead of
    implying there are no reminders at all. Marker-free on success (it is
    voiced verbatim). Never raises."""
    try:
        t_now = time.time() if now is None else float(now)
        with _lock:
            items = sorted(_timers.items())
        parts = []
        for tid, (_t, msg, fire_at) in items:
            left = _spoken_remaining(int(fire_at - t_now))
            label = (msg or "").strip()
            if label and label != "your timer is up":
                parts.append(f"number {tid}, '{label}', in {left}")
            else:
                parts.append(f"number {tid}, in {left}")
        if not parts:
            line = "No timers are running, sir."
        elif len(parts) == 1:
            line = f"One timer is running, sir: {parts[0]}."
        else:
            line = (f"{len(parts)} timers are running, sir: "
                    + "; ".join(parts) + ".")
        jobs = _scheduled_reminder_count()
        if jobs:
            line += (f" You also have {jobs} scheduled "
                     f"reminder{'s' if jobs != 1 else ''} — say 'list my "
                     f"schedules' to hear {'them' if jobs != 1 else 'it'}.")
        return line
    except Exception as e:
        # Never "no timers" on an error: that would be the very invention
        # this exists to stop. A marker line routes to the failure follow-up.
        print(f"  [timer] could not describe the timers: {e}")
        return "I could not read the timer list just now, sir."


def enumerate_timers() -> list[dict]:
    """Snapshot every active timer as {id, message, fire_at}.

    Used by the blue/green producer (bobert_companion handoff writer) so the
    incoming process can rebuild outstanding reminders instead of dropping
    them. Snapshot is taken under _lock so a concurrent fire/cancel can't
    expose a half-mutated entry. fire_at is absolute wall-clock seconds so
    the consumer can compute a fresh remaining duration."""
    with _lock:
        return [
            {"id": tid, "message": msg, "fire_at": float(fire_at)}
            for tid, (_, msg, fire_at) in sorted(_timers.items())
        ]


def restore_timers(payload: list) -> int:
    """Reinstate timers from a handoff payload. Returns the count restored.

    Each entry must look like {id, message, fire_at}. Entries whose fire_at
    has already passed fire immediately via _enqueue_speech (so the user
    isn't silently robbed of a reminder by handoff latency). _next_id is
    bumped past every restored id so post-handoff set_timer calls can't
    collide with a reinstated one."""
    if not isinstance(payload, list):
        return 0
    restored = 0
    now = time.time()
    with _lock:
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            try:
                tid = int(entry.get("id"))
                msg = str(entry.get("message") or "")
                fire_at = float(entry.get("fire_at") or 0.0)
            except (TypeError, ValueError):
                continue
            if not msg or tid <= 0:
                continue
            if tid in _timers:
                continue
            remaining = fire_at - now
            if remaining <= 0:
                # Fire-on-restore — releases _lock briefly so _enqueue_speech
                # (which may route through proactive_announce) doesn't deadlock
                # if the announcer ever calls back into this module.
                _next_id[0] = max(_next_id[0], tid + 1)
                try:
                    _enqueue_speech(f"Reminder, sir — {msg}", key=f"timer#{tid}")
                except Exception as e:
                    print(f"  [timer] restore-fire failed for #{tid}: {e}")
                restored += 1
                continue

            def _fire(_tid=tid, _msg=msg):
                print(f"  [timer] 🔔 fired #{_tid}: {_msg}")
                _enqueue_speech(f"Reminder, sir — {_msg}", key=f"timer#{_tid}")
                with _lock:
                    _timers.pop(_tid, None)
                _persist()

            t = threading.Timer(remaining, _fire)
            t.daemon = True
            t.start()
            _timers[tid] = (t, msg, fire_at)
            _next_id[0] = max(_next_id[0], tid + 1)
            restored += 1
    if restored:
        # Overdue entries fired above and were never armed: save the set
        # that IS live, or the next boot would fire them all again.
        _persist()
    return restored


# Words that introduce a label after a duration in free text:
# "5 minutes FOR tea", "10 min TO check the oven", "30 seconds, then stretch".
_LABEL_INTRO_RE = re.compile(r"\b(?:for|to|about|that|then|and)\b", re.IGNORECASE)

# What may sit between two parts of ONE duration: "1 hour 30 minutes",
# "1 hour, 30 minutes", "an hour and 10 minutes".
_DUR_JOIN_RE = re.compile(r"[\s,]*(?:and\s+)?", re.IGNORECASE)
# A trailing "and a half" / "a half" ("an hour and a half").
_DUR_HALF_TAIL_RE = re.compile(r"(?:and\s+)?a\s+half\b", re.IGNORECASE)


def _duration_span(raw: str, m: re.Match) -> tuple[int, int]:
    """(start, end) of the duration phrase that begins at the first
    duration token `m`: the token, any duration tokens chained right after
    it, a trailing 'and a half', and a leading 'half'. Nothing past that run
    is duration - it is the label (2026-10-01)."""
    start, end = m.start(), m.end()
    hm = re.search(r"\bhalf\s+$", raw[:start], re.IGNORECASE)
    if hm:
        start = hm.start()
    while True:
        pos = _DUR_JOIN_RE.match(raw, end).end()
        d = _DUR_UNIT_RE.match(raw, pos)
        if d is not None:
            num_tok = d.group(1) if d.group(1) is not None else d.group(3)
            if _word_to_num(num_tok) is not None:
                end = d.end()
                continue
        h = _DUR_HALF_TAIL_RE.match(raw, pos)
        if h is not None:
            end = h.end()
        return start, end


# Words that may sit around a bare number in a timer request ("for 5",
# "five minutes please", "a timer of ten") without making it a sentence.
_BARE_DURATION_FILLER = frozenset({
    "a", "an", "the", "for", "of", "about", "around", "like", "just", "set",
    "timer", "please", "minute", "minutes", "min", "mins", "me", "to", "in",
    "sir", "jarvis",
})


def _is_bare_duration_text(raw: str) -> bool:
    """True when ``raw`` is a number (digits or a number word) and nothing but
    timer filler - the only text a unit-less duration may be read from."""
    for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", (raw or "").lower()):
        if w in _BARE_DURATION_FILLER or w in _WORD_NUMBERS:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?", w):
            continue
        return False
    return True


def _split_timer_args(args: str) -> tuple[int | None, str]:
    """Pull a (duration_seconds, label) pair out of whatever the LLM emitted.

    Accepts, in priority order:
      1. legacy 'duration | message'      → '5 minutes | check the oven'
      2. duration + 'for/to' label        → '5 minutes for tea', '10 min to stretch'
      3. label-then-duration              → 'tea timer 5 minutes', 'oven 10 min'
      4. bare duration, no label          → '5 minutes', 'an hour', '5'
    Returns (None, '') when no duration can be found so the caller can emit an
    HONEST parse-failure instead of silently inventing one.
    """
    raw = (args or "").strip()
    if not raw:
        return None, ""

    # 1. Legacy pipe form — keep supporting it verbatim.
    if "|" in raw:
        dur_str, label = (s.strip() for s in raw.split("|", 1))
        return _parse_duration(dur_str), label

    # 2/3. There's a duration token somewhere; split the string around the
    # FIRST number+unit match so text on either side becomes the label.
    m = _DUR_UNIT_RE.search(raw)
    num_tok = (m.group(1) or m.group(3)) if m else None
    if m and num_tok is not None and _word_to_num(num_tok) is not None:
        # Parse ONLY the duration phrase, never the label (2026-10-01). This
        # parsed the whole argument, so a clock time in the label won ("15
        # minutes to leave for the 6:30 pm game" fired at 6:30 PM) and a
        # number+unit in it was added on ("30 minutes to check the 3d print"
        # became 3 days) - silently: set_timer's result is not spoken.
        start, end = _duration_span(raw, m)
        secs = _parse_duration(raw[start:end])
        before = raw[:start].strip(" ,.-")
        # Label is whatever trails the duration ("for tea"), else whatever
        # preceded it ("tea timer"). Strip a leading "for/to" connector and a
        # trailing/leading "timer"/"reminder" noise word. The span already
        # took compound parts and "and a half", so the label is left as said.
        after = raw[end:].strip(" ,.-")
        label = after or before
        label = _LABEL_INTRO_RE.sub("", label, count=1).strip(" ,.-") if label else ""
        label = re.sub(r"\b(?:timer|reminder)\b", "", label, flags=re.IGNORECASE).strip(" ,.-")
        return secs, label

    # 4. Bare number / spelled-out number with no unit word ("5", "five") -
    # but ONLY when that is all there is. "buy two eggs" is not a 2-minute
    # timer: a number word inside other text used to be read as minutes, a
    # silent invented duration (2026-10-12).
    if not _is_bare_duration_text(raw):
        return None, ""
    return _parse_duration(raw), ""


def _untimed_task(args: str) -> str:
    """The task when a set_timer argument names NO usable duration but does
    carry a task ("later | buy milk", "buy milk", "remind me to call mom"), else
    "". Such a request is a reminder with no time - a list item, never a timer
    (and never an invented duration)."""
    raw = (args or "").strip()
    if "|" in raw:
        return raw.split("|", 1)[1].strip(" ,.")
    low = raw.lower()
    for lead in ("remind me to ", "remind me ", "to "):
        if low.startswith(lead):
            return raw[len(lead):].strip(" ,.")
    try:
        from core import untimed_reminders as _ur
        if _ur.shopping_items(raw):
            return raw.strip(" ,.")
    except Exception:
        pass
    return ""


# Words a timer label may carry that say nothing about WHAT it is for, so they
# never count as "he said this" evidence (nor against it).
_LABEL_FILLER = frozenset("""
a an the and or but for to of in on at by my me your you his her it its this
that these those is are was be been am do does did go get got with from up out
off into now then just please sir jarvis timer reminder remind alarm set some
minute minutes min mins hour hours second seconds secs day days
""".split())


def _label_content_words(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) >= 3 and w not in _LABEL_FILLER]


def _word_said(word: str, said: set) -> bool:
    """``word`` is in ``said`` outright, or one is the other plus an ending of
    up to 3 letters with a 4+ letter stem ("stretch" / "stretching", "pasta" /
    "pastas"; "bake" / "baking" does not) - a light match so his own wording,
    re-inflected, still counts."""
    if word in said:
        return True
    for s in said:
        n = min(len(word), len(s))
        if n >= 4 and word[:n] == s[:n] and abs(len(word) - len(s)) <= 3:
            return True
    return False


def grounded_label(label: str, utterance: str) -> str:
    """``label`` when he could have given it, else "".

    Live 2026-10-28 17:53: "set a timer for three minutes" became
    ``set_timer 3 minutes | check the oven`` - the model copied the only
    example in the prompt, and three minutes later JARVIS would have said
    "Reminder, sir - check the oven" for a timer he never labelled. A label
    is kept when ANY of its content words is in what he said this turn
    (stem match), or when there is no turn to judge by (``utterance`` empty:
    a scheduled / restored / proactive call keeps today's behaviour), or when
    the label has no content words at all. Pure; never raises."""
    try:
        lab = (label or "").strip()
        said_text = (utterance or "").strip()
        if not lab or not said_text:
            return lab
        words = _label_content_words(lab)
        if not words:
            return lab
        said = set(re.findall(r"[a-z0-9]+", said_text.lower()))
        if any(_word_said(w, said) for w in words):
            return lab
        return ""
    except Exception:
        return label or ""


def _label_grounding_on() -> bool:
    """TIMER_LABEL_GROUNDING (core/config.py), read per call. Never raises."""
    try:
        from core import config as _cfg
        return bool(getattr(_cfg, "TIMER_LABEL_GROUNDING", True))
    except Exception:
        return True


def _owner_utterance() -> str:
    """What he said this turn, plus JARVIS's own last reply when there is a
    turn in progress - so an accepted offer ("Shall I set a ten-minute timer
    to check the bread?" / "yes") keeps the label the offer named. "" outside
    an owner turn. Never raises."""
    try:
        from core.owner_turn import current_owner_utterance
        said = current_owner_utterance()
    except Exception:
        return ""
    if not said:
        return ""
    try:
        hist = getattr(sys.modules.get("bobert_companion"),
                       "conversation_history", None)
        if isinstance(hist, list):
            # The assistant line BEFORE the latest user entry is the offer he
            # answered. The line AFTER it is the reply being executed right
            # now (_call_llm appends it before the action runs) and carries
            # the brain's own "[ACTION: set_timer, 3 minutes | check the
            # oven]", so it can never vouch for its own label (live
            # 2026-10-28 17:53; review).
            from core import onscreen_refs as _or
            upto = _or.history_through_latest_user(hist)
            if (upto and isinstance(upto[-1], dict)
                    and upto[-1].get("role") == "user"):
                for turn in reversed(upto[:-1]):
                    if not isinstance(turn, dict):
                        continue
                    if turn.get("role") == "user":
                        break  # no assistant line between two user lines
                    if (turn.get("role") == "assistant"
                            and isinstance(turn.get("content"), str)):
                        offer = _or.strip_reply_tokens(turn["content"])
                        if offer:
                            return said + " " + offer
                        break
    except Exception:
        pass
    return said


# ── cancel / correction grounding (TIMER_CANCEL_GROUNDING, 2026-12-11) ─────
# Live 2026-12-11: "cancel that timer" right after a 3-minute timer reached
# cancel_timer as "3" (no timer #3; the real one kept running), "actually
# never mind cancel that" after "remind me in 20 minutes to check the
# laundry" reached it as "20 minutes | check the laundry" (no timer #20), and
# "no wait I meant 5 minutes" reached it as "1" (an id the model cannot see).
# The model's argument is checked against what he SAID this turn: a number is
# an id only when he said it as one, a duration never is, and "that" / "it" /
# "never mind" / a correction mean the timer set MOST RECENTLY.

def _cancel_grounding_on() -> bool:
    """TIMER_CANCEL_GROUNDING (core/config.py), read per call. Never raises."""
    try:
        from core import config as _cfg
        return bool(getattr(_cfg, "TIMER_CANCEL_GROUNDING", True))
    except Exception:
        return True


def _said_now() -> str:
    """His words this turn (lower-cased), or "" outside an owner turn. Only
    his own words: JARVIS's previous line (which _owner_utterance adds for an
    accepted offer) may carry numbers and "that". Never raises."""
    try:
        from core.owner_turn import current_owner_utterance
        return (current_owner_utterance() or "").strip().lower()
    except Exception:
        return ""


def _said_tokens(said: str) -> list:
    return re.findall(r"#?\d+|[a-z]+", (said or "").lower())


# A leading "no / actually / wait" (after an optional wake word) is a
# correction of what was just done.
_CORRECTION_LEAD_RE = re.compile(
    r"^(?:(?:hey|ok|okay|oh)\s+)?(?:jarvis\W*\s*)?"
    r"(?:no|nope|nah|actually|wait(?!\s+for\b)|sorry|oops|scratch that)\b")
# A bare "i mean" ("i mean it, set an egg timer") is no correction; "i mean"
# followed by a duration is (_is_correction).
_CORRECTION_ANY_RE = re.compile(
    r"\b(?:i meant|make it|change it to|instead)\b")
_I_MEAN_RE = re.compile(r"\bi mean\b")
# "that" / "it" / "never mind": the one just set.
_DEICTIC_RE = re.compile(
    r"\b(?:that|this|it|never\s*mind|forget it|i meant|i mean)\b")
# A second, separate timer, not a correction of the first.
_ANOTHER_RE = re.compile(
    r"\b(?:another|second|also|too|as well|extra|separate|more|new one)\b")
# He asked for every timer to go.
_SAID_ALL_RE = re.compile(
    r"\b(?:all|every|everything|both|them|timers|reminders)\b")
_TIME_UNIT_WORDS = frozenset(
    "s m h d sec secs second seconds min mins minute minutes hr hrs hour "
    "hours day days".split())
# Words in a cancel request that never say WHICH timer it is.
_CANCEL_STOP_WORDS = frozenset(
    "one ones cancel stop kill delete remove clear never mind actually wait "
    "meant mean nope number scratch forget instead".split())


def _is_correction(said: str) -> bool:
    s = (said or "").strip().lower()
    if not s:
        return False
    if _CORRECTION_LEAD_RE.search(s) or _CORRECTION_ANY_RE.search(s):
        return True
    m = _I_MEAN_RE.search(s)
    return bool(m) and _duration_in(s[m.end():]) is not None


def _duration_in(text: str) -> int | None:
    """Seconds of the duration ``text`` names ("cancel the 10 minute timer"
    -> 600, "the ten minute one" -> 600), or None when it names none (a bare
    number is no duration here). Never raises."""
    try:
        s = (text or "").strip().lower()
        if not s:
            return None
        named = _HALF_UNIT_RE.search(s) is not None or any(
            _word_to_num(m.group(1) if m.group(1) is not None
                         else m.group(3)) is not None
            for m in _DUR_UNIT_RE.finditer(s))
        return _parse_duration(s) if named else None
    except Exception:
        return None


# Ordinals name a timer NUMBER ("cancel the second timer" -> #2).
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_CANCEL_VERBS = frozenset("cancel stop kill delete remove clear".split())


def _is_deictic(said: str) -> bool:
    s = (said or "").strip().lower()
    return bool(s) and bool(_DEICTIC_RE.search(s) or _is_correction(s))


def _said_names_id(said: str, n: int) -> bool:
    """True when he said ``n`` as a timer NUMBER: digits not followed by a
    time unit ("cancel 9", "timer 9", "#9"), a number word right after
    "timer" / "number" / "reminder" or a cancel verb ("timer nine", "number
    nine", "cancel three"), or an ordinal before "timer" / "one" /
    "reminder" or at the end ("the second timer", "the third one"). "a 3
    minute timer", "a 30 second timer" and "20 minutes" never name an id."""
    toks = _said_tokens(said)
    for i, tok in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        prev = toks[i - 1] if i else ""
        if tok in _ORDINALS and nxt in ("timer", "one", "reminder", ""):
            # Not after a number ("30 second timer") or "a" ("a second
            # timer" asks for ANOTHER one); _WORD_NUMBERS holds a / an.
            if (_ORDINALS[tok] == n and not prev.isdigit()
                    and prev not in _WORD_NUMBERS):
                return True
            continue
        if nxt in _TIME_UNIT_WORDS:
            continue
        if tok.lstrip("#").isdigit():
            if int(tok.lstrip("#")) == n:
                return True
            continue
        if (tok in _WORD_NUMBERS and tok not in ("a", "an")
                and _WORD_NUMBERS[tok] == n
                and prev in ("timer", "number", "reminder", *_CANCEL_VERBS)):
            return True
    return False


def _is_duration_text(text: str) -> bool:
    """True when ``text`` is a duration and nothing else ("3 minutes",
    "20 minutes", "an hour and a half") - never a timer id or a label."""
    raw = (text or "").strip().lower()
    m = _DUR_UNIT_RE.search(raw)
    if not m:
        return False
    num_tok = m.group(1) if m.group(1) is not None else m.group(3)
    if _word_to_num(num_tok) is None:
        return False
    start, end = _duration_span(raw, m)
    rest = (raw[:start] + " " + raw[end:]).strip(" ,.-")
    rest = re.sub(r"\b(?:the|a|an|my|for|timer|reminder|of)\b", "", rest)
    return not rest.strip(" ,.-")


def _target_words(text: str) -> list:
    return [w for w in _label_content_words(text)
            if w not in _CANCEL_STOP_WORDS]


# The last timer set in an owner turn - (id, monotonic time, his words) - and
# the monotonic time of the last cancel, for set_timer's correction backstop.
_last_set: list = [0, 0.0, ""]
_last_cancel_at = [0.0]
# The length each running timer was SET for (id -> seconds), so "cancel the
# 10 minute timer" finds the 10-minute one (review 2026-12-11). Kept beside
# _timers (whose 3-tuple shape the handoff / persist code relies on); a
# restored timer has no entry and is matched by its time left. Guarded by
# _lock; ids no longer in _timers are ignored and pruned on the next set.
_set_secs: dict = {}
# A correction replaces the timer set this long ago at most.
_REPLACE_WINDOW_S = 120.0
# A cancel this recent already handled the correction (the usual
# "[ACTION: cancel_timer] [ACTION: set_timer, 5 minutes]" pair).
_RECENT_CANCEL_S = 10.0


def register(actions):
    def set_timer(args: str) -> str:
        secs, msg = _split_timer_args(args)
        if secs is not None and secs > 0 and msg.strip() and _label_grounding_on():
            kept = grounded_label(msg, _owner_utterance())
            if not kept:
                print(f"  [timer] label {msg.strip()!r} dropped: not in "
                      "what he said this turn")
            msg = kept
        if secs is None or secs <= 0:
            task = _untimed_task(args)
            add = actions.get("add_reminder")
            if task and callable(add):
                listed = add(task)
                # add_reminder set a timer after all (he said a time:
                # skills/shopping_list._timed_reminder) - no "no timer" lead.
                if str(listed or "").startswith("Timer "):
                    return listed
                return "No time given, so no timer, sir. " + listed
            return ("I couldn't tell how long, sir — try 'set a timer for "
                    "5 minutes' (or '5 minutes for tea').")
        # A label is optional; default to a generic reminder so a bare
        # "set a timer for 5 minutes" still fires a real, speakable timer.
        labelled = bool(msg.strip())
        msg = msg.strip() or "your timer is up"

        # "No wait, I meant 5 minutes" reaching ONLY set_timer: replace the
        # timer just set instead of leaving both running (live 2026-12-11).
        said = _said_now() if _cancel_grounding_on() else ""
        replaced = _replace_target(said, msg if labelled else "")
        if replaced is not None:
            if _cancel_one(replaced).startswith("cancelled"):
                print(f"  [timer] correction: replacing timer #{replaced}")
            else:
                replaced = None

        with _lock:
            tid = _next_id[0]
            _next_id[0] += 1

        def _fire():
            print(f"  [timer] 🔔 fired #{tid}: {msg}")
            _enqueue_speech(f"Reminder, sir — {msg}", key=f"timer#{tid}")
            with _lock:
                _timers.pop(tid, None)
            _persist()

        t = threading.Timer(secs, _fire)
        t.daemon = True
        t.start()
        with _lock:
            _timers[tid] = (t, msg, time.time() + secs)
            for _k in [k for k in _set_secs if k not in _timers]:
                del _set_secs[_k]
            _set_secs[tid] = int(secs)
        _persist()
        if said:
            _last_set[:] = [tid, time.monotonic(), said]

        # Human-readable summary of when it'll fire
        if secs < 60:
            when = f"{secs}s"
        elif secs < 3600:
            when = f"{secs // 60}m {secs % 60}s" if secs % 60 else f"{secs // 60}m"
        else:
            when = f"{secs // 3600}h {(secs % 3600) // 60}m"
        lead = (f"replaced timer #{replaced} with timer #{tid}"
                if replaced is not None else f"timer #{tid} set")
        if labelled:
            return f"{lead} — will remind you in {when}: '{msg}'"
        return f"{lead} — will remind you in {when}"

    def _replace_target(said: str, new_label: str = ""):
        """The id of the timer a correction ("no wait, I meant 5 minutes")
        replaces, or None: the timer set by his PREVIOUS turn, still
        running, set at most _REPLACE_WINDOW_S ago, with no cancel in the
        last _RECENT_CANCEL_S (the model's own cancel already handled it).
        "Actually, set another one" is a second timer, never a correction,
        and so is a new LABEL that shares no word with the old one ("nope,
        set a pasta timer" leaves the tea timer; review 2026-12-11)."""
        try:
            if not said or not _is_correction(said) or _ANOTHER_RE.search(said):
                return None
            tid, at, set_said = _last_set
            now = time.monotonic()
            if not tid or set_said == said:
                return None   # nothing set, or set by THIS turn
            if now - at > _REPLACE_WINDOW_S:
                return None
            if _last_cancel_at[0] and now - _last_cancel_at[0] <= _RECENT_CANCEL_S:
                return None
            with _lock:
                entry = _timers.get(tid)
            if entry is None:
                return None
            new_words = _label_content_words(new_label)
            if new_words:
                old = entry[1] if entry[1] != "your timer is up" else ""
                have = set(re.findall(r"[a-z0-9]+", old.lower()))
                if not any(_word_said(w, have) for w in new_words):
                    return None
            return tid
        except Exception:
            return None

    def list_timers(_: str = "") -> str:
        """The timers in this process's store, read out as ONE spoken line
        (it is voiced verbatim). See describe_timers."""
        return describe_timers()

    def _cancel_one(tid: int) -> str:
        with _lock:
            entry = _timers.pop(tid, None)
        if entry is None:
            return f"no timer #{tid}, sir."
        timer, msg, _ = entry
        timer.cancel()
        _persist()
        _last_cancel_at[0] = time.monotonic()
        # An unlabelled timer's stand-in message is not a name: it was read
        # aloud as "cancelled timer #3 ('your timer is up')" (live
        # 2026-12-11).
        if not msg or msg in ("your timer is up", "timer"):
            return f"cancelled timer #{tid}, sir."
        return f"cancelled timer #{tid} ('{msg}'), sir."

    def _match_label(text: str, strict: bool = False) -> list:
        """Ids of the running timers whose label ``text`` names, by its
        words ("the laundry one" / "laundry reminder" -> 'check the
        laundry'; stem match, filler and cancel words ignored). Every word
        of ``text`` must be in the label; when none is (and not
        ``strict``), the labels naming the most of its words. A ``text``
        with no content words matches by substring, as before (nothing when
        ``strict``). Call with _lock held."""
        words = _target_words(text)
        labelled = [(tid, msg) for tid, (_, msg, _) in _timers.items()
                    if msg and msg != "your timer is up"]
        if not words:
            if strict:
                return []
            needle = re.sub(r"\b(?:timer|reminder|for|the|my)\b", "",
                            (text or "").lower()).strip()
            return [tid for tid, msg in labelled
                    if needle and needle in msg.lower()]
        scores = {}
        for tid, msg in labelled:
            have = set(re.findall(r"[a-z0-9]+", msg.lower()))
            scores[tid] = sum(1 for w in words if _word_said(w, have))
        full = [tid for tid, s in scores.items() if s == len(words)]
        if full or strict:
            return full
        best = max(scores.values(), default=0)
        return [tid for tid, s in scores.items() if best and s == best]

    def _several_line(needle: str, matches: list) -> str:
        return (f"several timers match '{needle}', sir — "
                f"say the number: {', '.join(f'#{t}' for t in sorted(matches))}.")

    def _match_duration(secs: int) -> list:
        """Ids of the running timers SET for ``secs`` (_set_secs); when none
        is, the restored ones (no set length on record) with at most that
        long left. Call with _lock held."""
        exact = [tid for tid in _timers if _set_secs.get(tid) == secs]
        if exact:
            return exact
        now = time.time()
        return [tid for tid, (_, _, fire_at) in _timers.items()
                if tid not in _set_secs and 0 < fire_at - now <= secs + 5]

    def _cancel_loose(said: str = "", dur: "int | None" = None,
                      unsure: bool = False) -> str:
        """No usable target: the only running timer, else - when his words
        point at the one just set ("cancel that", "never mind", "no wait")
        - the one set MOST RECENTLY, else the one firing SOONEST (and say
        which). A label he named himself ("cancel the laundry one") wins.

        A duration in his words (or ``dur``, the argument's, outside an
        owner turn) names the timer SET for that long ("cancel the 10 minute
        timer"; review 2026-12-11: it cancelled the soonest one) - none such
        is the honest 'no timer matching' line. Not in a correction ("no
        wait, I meant 5 minutes"), where the duration is the NEW length.
        ``unsure`` (the model gave a number or duration he did not say):
        with several timers running and no better pointer, ask for the
        number instead of guessing."""
        if said:
            if dur is not None:
                unsure = True   # the model's duration counts only if he said one
            # His own duration rules; a correction's duration is the new one.
            dur = None if _is_correction(said) else _duration_in(said)
        with _lock:
            if not _timers:
                return "there are no timers running, sir."
            only = len(_timers) == 1
            by_said = _match_label(said, strict=True) if said else []
            by_dur = _match_duration(dur) if dur and len(by_said) != 1 else []
            if len(by_said) == 1:
                tid, why = by_said[0], ""
            elif dur:
                if len(by_dur) == 1:
                    tid, why = by_dur[0], ""
                elif by_dur:
                    return _several_line(_spoken_remaining(dur), by_dur)
                else:
                    return (f"I don't see a timer matching "
                            f"'{_spoken_remaining(dur)}', sir — say 'list "
                            "timers' to hear them, or 'cancel all'.")
            elif unsure and not only and not (said and _is_deictic(said)):
                ids = ", ".join(f"#{t}" for t in sorted(_timers))
                return (f"there are {len(_timers)} timers running, sir — "
                        f"say the number: {ids}.")
            elif said and _is_deictic(said):
                tid, why = max(_timers), " (the one set last)"
            else:
                # soonest to fire = smallest fire_at
                tid = min(_timers, key=lambda k: _timers[k][2])
                why = " (the next one due; say 'cancel all' to clear the rest)"
        res = _cancel_one(tid)
        if only or not why or res.startswith("no timer"):
            return res
        return res + why

    def _cancel_by_label(text: str = ""):
        """The cancel line when ``text`` names exactly one running timer by
        its label (every word of it), the 'several match' line when more
        than one does, else None - for remove_reminder_item ("cancel the
        laundry reminder" reaching the reminders LIST). Never raises."""
        try:
            if not _cancel_grounding_on() or not (text or "").strip():
                return None
            with _lock:
                matches = _match_label(text, strict=True)
            if len(matches) == 1:
                return _cancel_one(matches[0])
            if len(matches) > 1:
                return _several_line(text.strip(), matches)
        except Exception as e:
            print(f"  [timer] label lookup failed: {type(e).__name__}")
        return None

    def cancel_timer(args: str = "") -> str:
        """Cancel a timer from whatever the LLM emitted.

        '' / 'my timer' / 'the timer' → cancel the only running one (or, if
        several, the one firing SOONEST, and say which). 'all' → clear them
        all. A bare number → that id. Any other text → match a timer by the
        words of its message. Honest 'no timers' message when none exist.

        TIMER_CANCEL_GROUNDING, during an owner turn: a number he did not say
        as an id, a duration ("20 minutes"), or an "all" he did not say is
        no target - "that" / "never mind" / a correction then mean the timer
        set most recently. The 'duration | label' form targets the label."""
        args = (args or "").strip()
        grounding = _cancel_grounding_on()
        said = _said_now() if grounding else ""
        if grounding and "|" in args:
            dur_part, label_part = (s.strip() for s in args.split("|", 1))
            args = label_part or dur_part
        low = args.lower()

        # Cancel-everything.
        if low in ("all", "everything", "them all", "all timers"):
            if said and not _SAID_ALL_RE.search(said):
                print(f"  [timer] 'all' not said ({said!r}): one timer only")
                return _cancel_loose(said)
            with _lock:
                count = len(_timers)
                for _tid, (timer, _, _) in list(_timers.items()):
                    timer.cancel()
                _timers.clear()
            if count:
                _persist()
                _last_cancel_at[0] = time.monotonic()
            if not count:
                return "there are no timers running, sir."
            return f"cancelled {count} timer(s), sir."

        # Explicit id ("cancel timer 3").
        m = re.search(r"\d+", args)
        if m and m.group(0) == args.strip("#").strip():
            n = int(m.group(0))
            if said and not _said_names_id(said, n):
                print(f"  [timer] #{n} not said as a timer number "
                      f"({said!r}): not an id")
                return _cancel_loose(said, unsure=True)
            return _cancel_one(n)

        # A duration is never an id ("20 minutes" -> not #20): it names the
        # timer set for that long.
        if grounding and _is_duration_text(args):
            return _cancel_loose(said, dur=_parse_duration(args))

        # No specific target — pick the single running timer, or the soonest.
        loose = (not args) or low in (
            "my timer", "the timer", "timer", "my", "the", "it",
            "this", "that", "my reminder", "the reminder", "reminder",
            "current", "active",
        )
        if loose:
            return _cancel_loose(said)

        # Fall back to matching the timer message
        # ("cancel the tea timer" → the timer whose message mentions tea).
        with _lock:
            if not _timers:
                return "there are no timers running, sir."
            if grounding:
                matches = _match_label(args)
                needle = args
            else:
                needle = re.sub(r"\b(?:timer|reminder|for|the|my)\b", "",
                                low).strip()
                matches = [tid for tid, (_, msg, _) in _timers.items()
                           if needle and needle in msg.lower()]
        if len(matches) == 1:
            return _cancel_one(matches[0])
        if len(matches) > 1:
            return _several_line(needle, matches)
        # Bare number with stray chars (the old behaviour only: it read the
        # "20" of "20 minutes | check the laundry" as timer #20).
        if m and not grounding:
            return _cancel_one(int(m.group(0)))
        return (f"I don't see a timer matching '{args}', sir — "
                "say 'list timers' to hear them, or 'cancel all'.")

    # remove_reminder_item (skills/shopping_list.py) tries a running timer's
    # label first through this - no new LLM action.
    cancel_timer.by_label = _cancel_by_label

    actions["set_timer"]    = set_timer
    actions["list_timers"]  = list_timers
    actions["cancel_timer"] = cancel_timer
