"""alarm skill - a wake-up alarm that rings until someone answers it.

Live 2026-11-12 11:32-11:34 the owner asked four times for "an actual alarm
that will wake me up" and got set_timer each time: one spoken line at speech
volume, then silence. A timer tells; an alarm rings.

  set_alarm, <clock time | duration> [| label]   "wake me at 7", "alarm in 20
                                                 minutes"
  list_alarms                                    what is set
  cancel_alarm, [id|all]                         drop a pending alarm
  stop_alarm                                     silence the one ringing
  snooze_alarm, [minutes]                        ring again later (9 min)

When an alarm is due it:
  * moves the default output to the desk speakers when the audio autoswitch
    skill offers that (a headset on the desk wakes nobody),
  * unmutes the master volume and starts it at ALARM_VOLUME_START, then
    raises it a step at a time to the ALARM_VOLUME cap over ALARM_RAMP_S
    (never above the cap, even when his own level was higher),
  * loops a tone through Windows' own player (winsound), not PortAudio, so a
    device re-enumeration or a busy TTS stream cannot stop or crash it,
  * says a wake-up line over the tone every ALARM_SAY_EVERY_S ("Sir, you
    need to wake up."), naming what the alarm is for when he gave a label,
  * rings until "stop" / "I'm up" / "snooze" is heard, a key or the mouse is
    touched by him (input an automation could have made counts only with
    his voice or a face just before it: _input_is_his), or ALARM_MAX_RING_S
    passes, then puts the volume back.

Pending alarms are saved (data/alarms.json) and re-armed at boot; one that
came due while JARVIS was down rings at once if it is under
ALARM_LATE_RING_S late, otherwise it is reported as missed. It cannot ring
while the PC or JARVIS is off: it is not a substitute for a phone alarm on a
morning that matters.

Everything that touches the machine goes through the module-level hooks
(_sound_start, _sound_stop, _volume_read, _volume_write, _input_tick,
_to_speakers) so tests replace them and nothing real is reached.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import threading
import time
import wave
from datetime import datetime, timedelta

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:  # pragma: no cover - import-time guard
    sys.path.insert(0, _PROJECT_DIR)

from core.atomic_io import _atomic_write_json  # noqa: E402

# Every reply is a finished sentence about the alarm store: voiced as written.
SPEAK_VERBATIM_ACTIONS = (
    "set_alarm", "list_alarms", "cancel_alarm", "stop_alarm", "snooze_alarm",
)

# Live 2026-11-16 09:20, the first real ring: straight from his 18 % to 100 %
# clipped the speakers and played through the whole house. He asked for a
# ring that starts low and rises, with a ceiling: "start at like 15 and work
# your way up to maybe 50".
ALARM_VOLUME_START = 0.15    # master volume when the ring starts
ALARM_VOLUME = 0.50          # rises to this cap, never above it
ALARM_RAMP_S = 45.0          # from the start level to the cap over this long
ALARM_RAMP_STEP_S = 3.0      # one volume step this often
ALARM_MAX_RING_S = 600.0     # give up after ten minutes with no answer
# An alarm made from a REMINDER ("remind me at 9 tonight to take the trash
# out"). Owner 2026-12-11 16:29: "if it's a reminder, just make it stop after
# like 5 minutes or so" - it rings at most this long, then stops for good: no
# retry round. A wake-up alarm keeps ALARM_MAX_RING_S and the retries.
REMINDER_MAX_RING_S = 300.0
ALARM_SNOOZE_MIN = 9         # default snooze
ALARM_INPUT_GRACE_S = 3.0    # input in the first seconds does not dismiss
ALARM_LATE_RING_S = 2 * 3600.0
ALARM_SAY_FIRST_S = 2.0      # first spoken line, seconds into the ring
ALARM_SAY_EVERY_S = 18.0     # then one every this many seconds
ALARM_RETRY_GAP_S = 300.0    # no answer for ALARM_MAX_RING_S: quiet this long,
ALARM_MAX_RETRIES = 6        # then ring again, up to this many more times
ALARM_BUSY_RETRY_S = 30.0    # came due while another rings: try again after
ALARM_DUP_S = 2.0            # same label, same moment as the one ringing: a duplicate
# The same "in 20 minutes" heard twice lands seconds apart, maybe across a
# minute: one alarm. Only ever between two asks for a length of time; a clock
# time is the same ask only in the same minute (live 2026-11-16 09:20:37: "at
# 9:21" was refused as "already set for 9:20 AM" by a 60 s window, and no
# 9:21 alarm was set).
ALARM_SAME_ASK_S = 60.0
# A key or the mouse stops the ring only when it is his (live 2026-11-16 the
# low-level hook was off at every boot, so the OS input timer was the only
# reading, and it counts injected input: AFK-Helper's clicks, an automation,
# the Kinect air-mouse). Polled input counts only with his voice or a face
# within ALARM_INPUT_WITNESS_S (bobert_companion._polled_input_backed); with
# the hook, injected input never counts. Saying "stop" always works.
# core/config.py ALARM_INPUT_NEEDS_WITNESS (False = any input, the old way).
ALARM_INPUT_NEEDS_WITNESS = True
ALARM_INPUT_WITNESS_S = 180.0
ALARM_INPUT_SLOP_S = 0.5     # the input stamp may trail the tick by this much
ALARM_PREP_MAX_S = 8.0       # speakers + volume get this long; the tone starts anyway
ALARM_VOLUME_RETRY_S = 2.0   # the volume would not go up: try again this often
ALARM_ASKED_WHEN_S = 90.0    # "what time should it ring?" is live this long
# Row 451: a ring killed mid-way (a crash, a restart) left the PC at the
# ring's level, and the re-ring then read that as his. The ringing row now
# keeps his level from before the ring and the level the ring set; at the
# next start his level is put back ONLY while the volume still reads as the
# ring left it (level within this much, unmuted). If he has changed it since,
# his choice wins and nothing is written.
ALARM_RESTORE_MATCH = 0.02
ALARM_RESTORE_LATE_S = 20.0  # one already due at start-up waits for the speakers
ALARM_TONE_RETRY_S = 1.0     # the tone would not start: one more try after this
ALARM_TONE_AGAIN_S = 10.0    # still no tone mid-ring: try it again this often
ALARM_STOP_MAX_WORDS = 5     # a bare "stop" counts only in a line this short
# What he says over the tone, in order, then round again from the second.
# None of them may read as an answer to the alarm (ringing_command): the mic
# hears the speakers, and a line with "stop" in it could end its own alarm.
WAKE_LINES = (
    "Sir, it is {clock}. Time to wake up.",
    "Sir, you need to wake up.",
    "I must insist, sir. You asked me to wake you.",
    "Sir. Wake up.",
    "On your feet, sir. The day is not going to wait.",
    "Still asleep, sir? This has been ringing for {minutes}.",
    "Sir, I can keep this up far longer than you can sleep through it.",
)
_ALARMS_FILE_NAME = "alarms.json"
_TONE_FILE_NAME = "alarm_tone.wav"

_lock = threading.Lock()
_persist_lock = threading.Lock()
# id -> {"at": epoch seconds, "label": str, "timer": threading.Timer,
#        "tries": rings already given up on}
_alarms: dict = {}
_next_id = [1]
# The alarm ringing now: {"id", "label", "at", "stop": Event, "why": str} or
# None.
_ringing: list = [None]
_actions_ref: list = [None]
# When set_alarm last asked "What time should it ring" (monotonic), so the
# next bare time can be read as the answer. None = no question open. Not
# 0.0: a fresh machine's monotonic clock starts near 0, so "now - 0.0" read
# as a question asked moments ago for the first 90 s after boot.
_asked_when_at: list = [None]


# ── machine hooks (tests replace these) ─────────────────────────────────
def _data_file(name: str) -> str:
    from core import paths as _paths
    return _paths.data_file(name)


def _sound_start(path: str) -> None:
    import winsound
    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC
                       | winsound.SND_LOOP | winsound.SND_NODEFAULT)


def _sound_stop() -> None:
    # A None sound stops whatever this process is playing. SND_PURGE is not
    # honoured on current Windows, so it is not what this relies on.
    import winsound
    winsound.PlaySound(None, 0)


def _beep() -> None:
    """One round of the tone through the PC-speaker call: what rings when the
    tone file will not play. Blocks for its length (well under a second)."""
    import winsound
    for freq in (1900, 2400, 1900, 2400):
        winsound.Beep(freq, 160)


def _com_enter() -> None:
    """COM for the ring's own thread. The volume and the speaker switch are
    COM calls, and a timer thread has never initialised it: measured
    2026-11-12, they fail there with "CoInitialize has not been called"
    unless some other thread happens to hold a multithreaded apartment. Not
    undone: the thread ends with the ring."""
    try:
        import comtypes
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    except Exception as e:
        print(f"  [alarm] COM not initialised on the ring thread ({e})")


def _endpoint():
    from core import actions as _ca
    return _ca._endpoint_volume()


def _volume_read():
    """(level 0..1, muted) of the default output, or None when unreadable."""
    try:
        vol = _endpoint()
        return (float(vol.GetMasterVolumeLevelScalar()), bool(vol.GetMute()))
    except Exception:
        return None


def _volume_write(level, muted) -> bool:
    try:
        vol = _endpoint()
        vol.SetMute(1 if muted else 0, None)
        vol.SetMasterVolumeLevelScalar(max(0.0, min(1.0, float(level))), None)
        return True
    except Exception:
        return False


def _input_tick():
    """Windows' last-input tick (keyboard or mouse), or None."""
    try:
        import ctypes

        class _LII(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        lii = _LII()
        lii.cbSize = ctypes.sizeof(_LII)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return int(lii.dwTime)
    except Exception:
        pass
    return None


def _monolith():
    """The running bobert_companion module, or None (isolated tests)."""
    return sys.modules.get("bobert_companion")


def _cfg_bool(name: str, default: bool) -> bool:
    """A bool setting from the running monolith (owner settings applied),
    else ``default``. Never raises."""
    try:
        v = getattr(_monolith(), name, None)
        return v if isinstance(v, bool) else default
    except Exception:
        return default


def _input_is_his(since_s: float) -> bool:
    """May keyboard / mouse input the OS timer just showed stop the ring?
    ``since_s``: seconds since the ring's input grace ended; input older than
    that is not this ring's answer.

    With the low-level hook live, only non-injected input counts (the
    monolith's _physical_input_age_s). On the polling fallback - every boot
    of 2026-11-16/17 - the OS timer cannot tell AFK-Helper or an automation
    from him, so it counts only with his voice or a face within
    ALARM_INPUT_WITNESS_S (_polled_input_backed, the presence rule, with the
    alarm's own window). No monolith (a bare skill) or a fault: True, the
    plain tick as before. Never raises."""
    try:
        if not _cfg_bool("ALARM_INPUT_NEEDS_WITNESS", ALARM_INPUT_NEEDS_WITNESS):
            return True
        bc = _monolith()
        age_fn = getattr(bc, "_physical_input_age_s", None)
        backed_fn = getattr(bc, "_polled_input_backed", None)
        if not (callable(age_fn) and callable(backed_fn)):
            return True
        try:
            from skills import _air_mouse_yield as _y
            source = _y.input_source()
        except Exception:
            source = "none"
        if source == "none":
            # The watcher never started: nothing stamps real input, so the
            # OS tick this ring already read is all there is.
            return bool(backed_fn(ALARM_INPUT_WITNESS_S))
        age = float(age_fn(ALARM_INPUT_WITNESS_S))
        return age <= max(0.0, float(since_s)) + ALARM_INPUT_SLOP_S
    except Exception:
        return True


def _to_speakers() -> None:
    """Ask the audio autoswitch skill for the desk speakers, if it is loaded."""
    try:
        fn = (_actions_ref[0] or {}).get("switch_to_speakers")
        if callable(fn):
            print(f"  [alarm] speakers: {fn('')}")
        else:
            print("  [alarm] no speaker switch loaded: ringing on the "
                  "current output")
    except Exception as e:
        print(f"  [alarm] could not move audio to the speakers ({e})")


def _say(message: str, key: str | None = None) -> None:
    try:
        from skills import timer as _timer
        _timer._enqueue_speech(message, key=key)
    except Exception as e:
        print(f"  [alarm] could not queue speech ({e}): {message}")


# ── the tone ─────────────────────────────────────────────────────────────
def _tone_path() -> str:
    """The looped alarm tone, written once: four rising beeps and a gap, so
    a spoken "stop" has quiet to land in."""
    path = _data_file(_TONE_FILE_NAME)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    rate = 22050
    frames = bytearray()

    def beep(freq: float, secs: float) -> None:
        n = int(rate * secs)
        for i in range(n):
            # 8 ms fade at both ends: no click, still sharp.
            edge = min(1.0, i / (rate * 0.008), (n - i) / (rate * 0.008))
            v = 0.9 * edge * math.sin(2.0 * math.pi * freq * i / rate)
            frames.extend(struct.pack("<h", int(v * 32767)))

    def gap(secs: float) -> None:
        frames.extend(b"\x00\x00" * int(rate * secs))

    for freq in (1900.0, 2400.0, 1900.0, 2400.0):
        beep(freq, 0.16)
        gap(0.09)
    gap(1.1)
    tmp = path + ".tmp"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    os.replace(tmp, path)
    return path


# ── parsing ──────────────────────────────────────────────────────────────
# Whole unit words only: "6 day shift" and "daily" are not six days.
_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b"
# A clock time the way speech-to-text writes it: "422", "4 22", "4.22",
# "1030". Live 2026-11-12 16:21:15: "an alarm for 4:22" arrived as "422", fell
# through to the bare-number-is-minutes rule and was set 422 minutes ahead
# (11:23 PM). Never a number that carries a unit ("100 seconds").
_SPOKEN_CLOCK_RE = re.compile(
    r"(?<![\d:.])(\d{1,2})[ .]?(\d{2})(?![\d:])"
    r"(?!\s*" + _UNIT + r"|\s*[smhd]\b)")
# "4:22" with no am/pm and no leading zero ("07:15" stays 24-hour).
_CLOCK_NO_HALF_RE = re.compile(
    r"(?<![\d:])([1-9]|1[0-2]):([0-5]\d)\b(?!\s*[ap]\.?\s*m)")
_AMPM_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\.?\b")
_H24_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
# "at 7", "for 7 o'clock", "by 7", "around 7ish", "7 o'clock": an hour, unless
# a unit follows ("for 10 more minutes", "for 2 and a half hours").
_BARE_HOUR_RE = re.compile(
    r"\b(?:at|for|by|around)\s+(\d{1,2})(?:ish)?(?:\s*o'?clock)?\b"
    r"(?![:.]\d|\s*(?:more\s+|and\s+a\s+half\s+|or\s+so\s+)?" + _UNIT
    + r"|\s*[smhd]\b)"
    r"|(?<![\d:.])(\d{1,2})\s*(?:o'?clock|ish)\b")
# Where the ask itself starts: a time before it is talk ("i have a class at
# 9, wake me at 7").
_ANCHOR_RE = re.compile(
    r"\b(?:wake\s+(?:me\s+)?(?:up\s+)?|alarms?\s+|get\s+me\s+up\s+"
    r"|(?:ring|go\s+off|call)\s+(?:me\s+)?)(?:at|for|by|around)\b"
    r"|\b(?:set|make|give|put)\s+(?:me\s+)?(?:it|one|that|another)\s+"
    r"(?:for|at)\b|\bmake\s+it\b|\balarms?\s+(?=\d)")
# A length of time said before any clock: "in 30 minutes", "for an hour",
# "20 minutes".
_DURATION_FIRST_RE = re.compile(
    r"\b(?:in\s+|for\s+)?(?:about\s+)?(?:(?:an?|half\s+an?|\d+(?:\.\d+)?)\s*)"
    + _UNIT)
# Only today and tomorrow can be named. "on saturday", "in 2 days at 7" used
# to be set for the next time the clock read that hour, the wrong day.
_FAR_DAY_RE = re.compile(
    r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\bday after tomorrow\b"
    r"|\bnext week\b|\bin\s+\d+\s+days?\b")

# The half of the day in words, for a time said with no am/pm: "5:30 in the
# morning" (heard live 2026-11-12 16:22:30), "7 tonight".
_MORNING_RE = re.compile(
    r"\b(?:in the|this|tomorrow|every|each|early) morning\b|\bin the a\.?\s?m\b"
    r"|\bmorning alarm\b")
_AFTERNOON_RE = re.compile(r"\b(?:in the|this|tomorrow) (?:afternoon|evening)\b")
_NIGHT_RE = re.compile(r"\b(?:tonight|at night|tomorrow night)\b")
# The same words when they come BEFORE the time ("tomorrow morning at 7",
# "morning alarm at 6"), read at the end of what precedes it.
_MORNING_BEFORE_RE = re.compile(
    r"(?:\b(?:in the|this|tomorrow|every|each|early) morning"
    r"|\bin the a\.?\s?m\.?|(?<!good )\bmorning)$")
_AFTERNOON_BEFORE_RE = re.compile(
    r"\b(?:in the|this|tomorrow) (?:afternoon|evening)$")
_NIGHT_BEFORE_RE = re.compile(r"\b(?:tonight|at night|tomorrow night)$")
_TOMORROW_BEFORE_RE = re.compile(
    r"\btomorrow(?: (?:morning|afternoon|evening|night))?$")
# What may stand between such a word and the time it belongs to.
_LEAD_IN_RE = re.compile(
    r"(?:[,\s]+|\b(?:at|around|by|about|for|alarms?|an?|set|wake|me|up|get)\b)*$")
# Where the words about the time end and other talk begins: "wake me at 7
# pm, i have a class tomorrow at 9" is not tomorrow, "wake me at 6 i have a
# game tonight" is not 6 PM (both measured wrong 2026-11-12).
_CLAUSE_RE = re.compile(
    r"[,.;!?]|\b(?:i|i've|i'm|im|because|so|since|when|before|after|my|we|and"
    r"|then|to|for)\b")
_HINTED_HOUR_RE = re.compile(
    r"(?<![\d:.])(\d{1,2})(?![\d:.])(?!\s*" + _UNIT + r"|\s*[smhd]\b)")

# Number words, as the speech-to-text writes small numbers ("one minute",
# "three minutes" in the 2026-11-12 logs).
_ONES = "one|two|three|four|five|six|seven|eight|nine"
_NUM = {w: i + 1 for i, w in enumerate(_ONES.split("|"))}
_NUM.update({w: i + 10 for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen".split())})
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_WORDNUM_RE = re.compile(
    r"\b(?:(" + "|".join(_TENS) + r")(?:[ -](" + _ONES + r"))?"
    r"|(ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|two|three|four|five|six|seven|eight|nine))\b")
# "one" is also a pronoun ("set one for 7"): a number only next to a clock
# or unit word.
_ONE_RE = re.compile(
    r"\b(at|for|past|to|till|after|in)\s+one\b"
    r"|\bone(?=\s+(?:o'?clock|[ap]\.?\s?m\b|oh\b|and\s+a\s+half\b|\d|"
    + _UNIT + r"))")
# "half past 6", "quarter to 7", "10 to 7", "20 minutes before 7".
_RELATIVE_RE = re.compile(
    r"\b(?:(?:a\s+)?(quarter|half)|(5|10|15|20|25)(?:\s+minutes?)?)\s+"
    r"(past|after|to|till|til|before)\s+(\d{1,2})\b(?![:.]?\d|\s*" + _UNIT + ")")


def _normalise(t: str) -> str:
    """The TIME half of the argument (never a label) with number words,
    "half past" forms and machine formats rewritten to what the rules below
    read. Durations the shared timer parser drops a part of are completed."""
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}[t ]?", "", t)                # an ISO date
    # "a.m." -> "am": its full stops are not the end of a clause.
    t = re.sub(r"\b([ap])\.\s?m\b\.?", r"\1m", t)
    t = re.sub(r"\b(\d{1,2}:\d{2}):\d{2}\b", r"\1", t)            # seconds
    t = re.sub(r"\bthree\s+quarters\s+of\s+an\s+hour\b", "45 minutes", t)
    t = re.sub(r"\b(?:a\s+)?quarter\s+of\s+an\s+hour\b", "15 minutes", t)
    # Tens first: "twenty one minutes" is 21, not "twenty" and "1 minutes".
    t = _WORDNUM_RE.sub(lambda m: str(
        _TENS[m.group(1)] + _NUM.get(m.group(2), 0) if m.group(1)
        else _NUM[m.group(3)]), t)
    t = _ONE_RE.sub(lambda m: (m.group(1) + " 1") if m.group(1) else "1", t)
    t = re.sub(r"\b(\d{4})\s*(?:hours|hrs)\b", r"\1", t)         # "0700 hours"
    t = re.sub(r"(?<![\d-])(\d{1,2})-(\d{2})(?![\d-])", r"\1 \2", t)   # "6-30"
    t = re.sub(r"\b(\d{1,2})\s+(?:oh|o)\s+(\d)\b", r"\1:0\2", t)       # "7 oh 5"

    def rel(m):
        mins = {"quarter": 15, "half": 30}.get(m.group(1)) or int(m.group(2))
        hour = int(m.group(4))
        if not 1 <= hour <= 12:
            return m.group(0)
        if m.group(3) in ("past", "after"):
            return f"{hour}:{mins:02d}"
        return f"{(hour - 2) % 12 + 1}:{60 - mins:02d}"
    t = _RELATIVE_RE.sub(rel, t)
    t = re.sub(r"\b(\d+)\s+and\s+a\s+half\s+(?=" + _UNIT + ")", r"\1.5 ", t)
    t = re.sub(r"\ba\s+couple\s+(?:of\s+)?(?=" + _UNIT + ")", "2 ", t)
    t = re.sub(r"\b(hours?|hrs?)\s+(?:and\s+)?(\d{1,2})\b(?![:.]?\d|\s*"
               + _UNIT + ")", r"\1 \2 minutes", t)
    return t


def _hints_in(s: str) -> tuple:
    """(half of the day, tomorrow, today) named anywhere in ``s``. The half
    is 'am', 'pm', 'night' or ''."""
    half = ("am" if _MORNING_RE.search(s) else
            "pm" if _AFTERNOON_RE.search(s) else
            "night" if _NIGHT_RE.search(s) else "")
    return (half, bool(re.search(r"\btomorrow\b", s)),
            bool(re.search(r"\btoday\b", s)))


def _hint_near(t: str, start: int, end: int) -> tuple:
    """The same three, but only from the words that belong to the time at
    ``t[start:end]``: what follows it up to the next clause, and a hint that
    leads straight into it."""
    after = t[end:end + 40]
    cut = _CLAUSE_RE.search(after)
    half, tomorrow, today = _hints_in(after[:cut.start()] if cut else after)
    head = t[:start]
    head = head[:_LEAD_IN_RE.search(head).start()]
    if not half:
        half = ("am" if _MORNING_BEFORE_RE.search(head) else
                "pm" if _AFTERNOON_BEFORE_RE.search(head) else
                "night" if _NIGHT_BEFORE_RE.search(head) else "")
    tomorrow = tomorrow or bool(_TOMORROW_BEFORE_RE.search(head))
    today = today or bool(re.search(r"\btoday$", head))
    return half, tomorrow, today


def _hours(hour: int, half: str = "", tomorrow: bool = False) -> tuple:
    """The 24-hour hours a 12-hour ``hour`` may mean: one when the half of
    the day is known, else both (the sooner one is used)."""
    h = hour % 12
    if half == "am":
        return (h,)
    if half == "pm":
        return (h + 12,)
    if half == "night":
        # "12 at night", "2 at night" are after midnight; "9 tonight" is not.
        return (h,) if hour in (12, 1, 2, 3, 4) else (h + 12,)
    if tomorrow:
        # "7 tomorrow", for an alarm, is the morning; "12 tomorrow" is noon.
        return (12,) if hour == 12 else (h,)
    return (h, h + 12)


def _half_hours(t: str, hour: int) -> tuple:
    """_hours for a text that is nothing but one time ("the 7 am one")."""
    half, tomorrow, _today = _hints_in(t)
    return _hours(hour, half, tomorrow)


def _spoken_clock(t: str) -> str:
    """``t`` with a spoken clock time rewritten as H:MM ("422" -> "4:22").
    Unchanged when the number follows "in" (a duration) or is no clock time."""
    t = re.sub(r"\bmidnight\b", "12:00 am", t)
    t = re.sub(r"\bnoon\b", "12:00 pm", t)
    m = _SPOKEN_CLOCK_RE.search(t)
    if not m or re.search(r"\bin\s+$", t[:m.start()]):
        return t
    hour, minute = int(m.group(1)), int(m.group(2))
    if hour > 23 or minute > 59:
        return t
    return f"{t[:m.start()]}{m.group(1)}:{minute:02d}{t[m.end():]}"


def _until_clock(minute: int, *hours: int) -> int:
    """Seconds until the clock next reads any of ``hours``:``minute``. Real
    timestamps, so a daylight-saving night still rings at the hour asked;
    rounded UP, so now + this never lands in the minute before (a 7:00 alarm
    was confirmed as "6:59")."""
    now_ts = time.time()
    now = datetime.fromtimestamp(now_ts)
    best = None
    for h in hours:
        target = now.replace(hour=h, minute=minute, second=0, microsecond=0)
        delta = target.timestamp() - now_ts
        if delta <= 0:
            delta = (target + timedelta(days=1)).timestamp() - now_ts
        best = delta if best is None else min(best, delta)
    return int(math.ceil(best - 1e-6))


def _tomorrow_shift(secs: int) -> int:
    """"7 am tomorrow" said at 6 AM is not fifty minutes away: when the time
    found is still today, it is the same clock time a day later. Before 4 AM
    "tomorrow" is the morning that is coming, so nothing moves. Wall-clock
    arithmetic, so a daylight-saving night keeps the hour."""
    now_ts = time.time()
    now = datetime.fromtimestamp(now_ts)
    target = datetime.fromtimestamp(now_ts + secs)
    if now.hour >= 4 and target.date() == now.date():
        secs = int(math.ceil((target + timedelta(days=1)).timestamp()
                             - now_ts - 1e-6))
    return secs


def _parse_when(text: str):
    """Seconds from now for 'at 7', '7:30 am', '422', 'seven thirty', 'half
    past six', 'in 20 minutes', '6 tomorrow'. None when no time is named, or
    when a day other than today or tomorrow is. See _parse_when_kind."""
    return _parse_when_kind(text)[0]


def _parse_when_kind(text: str):
    """(seconds from now, kind) for an alarm time; (None, "") when none is
    named. kind is "clock" for a time of day (also "20 minutes before my 8
    am class") and "relative" for a length of time ("in 20 minutes"): the
    same-ask check treats the two differently (set_alarm).

    The FIRST thing in the ask that reads as a time wins ("7 am for the 9 30
    lecture" is 7 AM), starting at "wake me at" / "alarm for" when the line
    has them. A length of time said first ("in 30 minutes, before my 9 am
    class") is that length of time, and "20 minutes before my 8 am class" is
    7:40. "in the morning", "tonight" and "tomorrow" count only next to the
    time they belong to."""
    from skills import timer as _timer
    t = _spoken_clock(_normalise((text or "").strip().lower()))
    if not t or _FAR_DAY_RE.search(t):
        return None, ""
    a = _ANCHOR_RE.search(t)
    pos = a.start() if a else 0
    cands = []            # (where its hour starts, rule, minute, hours, tomorrow)

    def add(start, end, rule, minute, hour, fixed=None):
        half, tomorrow, _today = _hint_near(t, start, end)
        hours = fixed if fixed is not None else _hours(hour, half, tomorrow)
        if all(0 <= h <= 23 for h in hours) and minute <= 59:
            cands.append((start, rule, minute, hours, tomorrow))

    m = _AMPM_RE.search(t, pos)
    if m:
        add(m.start(1), m.end(), 0, int(m.group(2) or 0), 0,
            (int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0),))
    m = _CLOCK_NO_HALF_RE.search(t, pos)
    if m:
        add(m.start(1), m.end(), 1, int(m.group(2)), int(m.group(1)))
    m = _H24_RE.search(t, pos)
    if m:
        add(m.start(1), m.end(), 2, int(m.group(2)), 0, (int(m.group(1)),))
    m = _BARE_HOUR_RE.search(t, pos)
    if m:
        g = 1 if m.group(1) else 2
        if 1 <= int(m.group(g)) <= 12:
            add(m.start(g), m.end(), 3, 0, int(m.group(g)))
    else:
        # "7 in the morning", "9 tonight", "7 tomorrow": the hint beside it
        # makes a bare number an hour, unless it follows "in" (a duration).
        for m in _HINTED_HOUR_RE.finditer(t, pos):
            if re.search(r"\bin\s+$", t[:m.start()]) or \
                    not 1 <= int(m.group(1)) <= 12:
                continue
            if any(_hint_near(t, m.start(1), m.end())):
                add(m.start(1), m.end(), 3, 0, int(m.group(1)))
                break
    first = min(cands) if cands else None
    d = _DURATION_FIRST_RE.search(t, pos)
    if d and (first is None or d.start() < first[0]):
        seg = t[d.start():first[0]] if first else t[d.start():]
        rel = re.search(r"\s+(before|after)\s+(?:(?:my|the|our|that)\s+)?$", seg)
        if first and rel:
            # "20 minutes before my 8 am class": the clock, less the span.
            span = _timer._parse_duration(seg[:rel.start()])
            clock = _until_clock(first[2], *first[3])
            if span is not None and span > 0:
                secs = clock - span if rel.group(1) == "before" else clock + span
                return int(secs if secs > 0 else secs + 86400), "clock"
        else:
            secs = _timer._parse_duration(seg)
            if secs is not None and secs > 0:
                return int(secs), "relative"
    if first:
        secs = _until_clock(first[2], *first[3])
        return (_tomorrow_shift(secs) if first[4] else secs), "clock"
    secs = _timer._parse_duration(t)
    if secs is not None and secs > 0:
        return int(secs), "relative"
    return None, ""


# Words a time is made of. A label half that is nothing else is the time,
# said the other way round ("gym | 6:30").
_TIME_ONLY_RE = re.compile(
    r"\b(?:at|in|for|by|around|about|am|pm|a\.?m\.?|p\.?m\.?|o'?clock|minutes?"
    r"|mins?|hours?|hrs?|seconds?|secs?|tonight|tomorrow|today|morning"
    r"|afternoon|evening|night|noon|midnight|half|quarter|past|to|an?|the"
    r"|and|this)\b|[\d:.\s]")


def _split_args(args: str):
    """(seconds, label) from "<time>" or "<time> | <label>". Only the time
    half is ever rewritten. "gym | 6:30" is read the other way round, but a
    digit inside a real label ("lunch | take 2 pills") is never the time."""
    secs, label, _kind = _split_when(args)
    return secs, label


def _split_when(args: str):
    """_split_args plus the kind of time asked for (_parse_when_kind)."""
    raw = (args or "").strip()
    when, _, label = raw.partition("|")
    if not label.strip():
        secs, kind = _parse_when_kind(when)
        return secs, "", kind
    secs, kind = _parse_when_kind(when)
    if secs is None and not re.search(r"\d", when) and \
            not _TIME_ONLY_RE.sub("", label.lower()).strip():
        other, other_kind = _parse_when_kind(label)
        if other is not None:
            return other, when.strip(), other_kind
    return secs, label.strip(), kind


def _clock(epoch: float) -> str:
    d = datetime.fromtimestamp(epoch)
    hour = d.hour % 12 or 12
    return f"{hour}:{d.minute:02d} {'AM' if d.hour < 12 else 'PM'}"


def _clock_day(epoch: float) -> str:
    """The clock time, with the day when it is not today: "7:00 AM
    tomorrow", "7:00 AM on Saturday"."""
    days = (datetime.fromtimestamp(epoch).date()
            - datetime.fromtimestamp(time.time()).date()).days
    if days == 1:
        return f"{_clock(epoch)} tomorrow"
    if days > 1:
        return f"{_clock(epoch)} on {datetime.fromtimestamp(epoch):%A}"
    return _clock(epoch)


def _span(secs: float) -> str:
    secs = int(max(0, secs))
    if secs < 90:
        return f"{secs} seconds"
    mins = round(secs / 60)
    if mins < 90:
        return f"{mins} minutes"
    hours, rem = divmod(mins, 60)
    return (f"{hours} hour{'' if hours == 1 else 's'}"
            + (f" {rem} minutes" if rem else ""))


# ── persistence ──────────────────────────────────────────────────────────
def _snapshot() -> list:
    with _lock:
        return [{"id": aid, "at": a["at"], "label": a["label"]}
                for aid, a in sorted(_alarms.items())]


def _persist() -> None:
    """Save the pending alarms and the one ringing now. An alarm used to
    leave the file the moment it came due, so a crash or a restart mid-ring
    lost it; now it stays until it is answered and rings again at the next
    start. The rows are read inside the file lock, so two threads saving at
    once cannot write the older picture last."""
    try:
        with _persist_lock:
            with _lock:
                rows = [_row(aid, a["at"], a["label"], a.get("saved"),
                             a.get("source"))
                        for aid, a in sorted(_alarms.items())]
                me = _ringing[0]
                if me is not None and me.get("at") is not None \
                        and not me["why"]:
                    rows.append(_row(me["id"], me["at"], me["label"],
                                     _ring_saved(me), me.get("source")))
            _atomic_write_json(_data_file(_ALARMS_FILE_NAME), rows)
    except Exception as e:
        print(f"  [alarm] could not save alarms ({e})")


def _source(value) -> str:
    """An alarm's source as stored: "reminder" or "alarm" (the default; an
    old row without one is an alarm)."""
    return "reminder" if value == "reminder" else "alarm"


def _row(aid, at, label, saved, source=None) -> dict:
    row = {"id": aid, "at": at, "label": label}
    if _source(source) == "reminder":
        row["source"] = "reminder"
    if saved:
        row["before"] = [float(saved["before"][0]), bool(saved["before"][1])]
        row["ring_level"] = float(saved["ring_level"])
    return row


def _ring_saved(me: dict):
    """What a ring in progress must leave behind for the next start (row
    451): his level before the ring and the level the ring has set, once
    the ring has actually raised it. A re-ring that has not raised it yet
    keeps the saved pair it was started with."""
    box = me.get("box") or {}
    before = box.get("before")
    if box.get("raised") and before is not None \
            and box.get("level") is not None:
        return {"before": (float(before[0]), bool(before[1])),
                "ring_level": float(box["level"])}
    return me.get("saved")


def _saved_from_row(row):
    """The row-451 pair from a saved row, or None (an old row without it, or
    a damaged one: it then loads exactly as before)."""
    try:
        b = row.get("before")
        lvl = float(row["ring_level"]) if "ring_level" in row else None
        if not isinstance(b, (list, tuple)) or len(b) != 2 or lvl is None:
            return None
        level, muted = float(b[0]), b[1]
        if not isinstance(muted, bool):
            return None
        if not (math.isfinite(level) and math.isfinite(lvl)
                and 0.0 <= level <= 1.0 and 0.0 <= lvl <= 1.0):
            return None
        return {"before": (level, muted), "ring_level": lvl}
    except Exception:
        return None


def _at_ring_state(cur, ring_level) -> bool:
    """Does the volume ``cur`` (level, muted) still read as a ring left it?"""
    try:
        return (cur is not None and ring_level is not None and not cur[1]
                and abs(float(cur[0]) - float(ring_level))
                <= ALARM_RESTORE_MATCH)
    except Exception:
        return False


def _restore_volume_now(saved: dict, out: list) -> None:
    try:
        _com_enter()
        cur = _volume_read()
        level, muted = saved["before"]
        if cur is None:
            out.append("unreadable")
            print("  [alarm] a ring was cut off; the volume cannot be read, "
                  "so it is left as it is")
        elif not _at_ring_state(cur, saved["ring_level"]):
            out.append("changed")
            print(f"  [alarm] a ring was cut off, but the volume has changed "
                  f"since ({cur[0]:.2f}, muted={cur[1]}); leaving it")
        elif _volume_write(level, muted):
            out.append("restored")
            print(f"  [alarm] a ring was cut off at {cur[0]:.2f}; volume put "
                  f"back to {level:.2f}, muted={muted}")
        else:
            out.append("failed")
            print("  [alarm] a ring was cut off; could not put the volume back")
    except Exception as e:
        out.append("failed")
        print(f"  [alarm] volume restore failed ({e})")


def _restore_volume(saved: dict) -> str:
    """Put his pre-ring level back after a ring was cut off (row 451), on a
    thread of its own: the volume is a call into the audio service with no
    time limit, and this runs while the skills load. Returns the outcome."""
    out: list = []
    t = threading.Thread(target=_restore_volume_now, args=(saved, out),
                         daemon=True)
    t.start()
    t.join(ALARM_PREP_MAX_S)
    return out[0] if out else "pending"


def _pick_before(box: dict):
    """His level for a ring to give back when it ends. Normally the volume as
    the ring finds it. A re-ring of one that was cut off (box["saved"]) that
    finds the volume still where the cut-off ring left it uses the level saved
    from before THAT ring instead: the raised level is not his (row 451)."""
    cur = _volume_read()
    saved = box.get("saved")
    if saved and _at_ring_state(cur, saved.get("ring_level")):
        level, muted = saved["before"]
        print(f"  [alarm] the volume is still at the cut-off ring's "
              f"{cur[0]:.2f}; using the level from before it "
              f"({level:.2f}, muted={muted})")
        return (float(level), bool(muted))
    return cur


def restore_persisted_alarms() -> int:
    """Re-arm the alarms the previous process saved. Returns how many."""
    try:
        with open(_data_file(_ALARMS_FILE_NAME), "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return 0
    except Exception as e:
        print(f"  [alarm] could not read saved alarms ({e})")
        return 0
    n = 0
    still = []
    now = time.time()
    restored_volume = False
    for row in data if isinstance(data, list) else []:
        try:
            at = float(row["at"])
            label = str(row.get("label") or "")
        except Exception:
            continue
        if not math.isfinite(at) or at < 0 or at > now + 366 * 86400.0:
            continue                      # a damaged row never rings, and
                                          # its volume pair is not trusted
        saved = _saved_from_row(row)
        if saved and not restored_volume:
            # A ring was cut off mid-way: the PC may still be at its level.
            restored_volume = True
            _restore_volume(saved)
        late = now - at
        if late > ALARM_LATE_RING_S:
            print(f"  [alarm] missed while I was off: {_clock(at)} {label}".rstrip())
            _say(f"Sir, I was not running at {_clock(at)}, so that alarm "
                 "never rang.", key=f"alarm-missed#{int(at)}")
            continue
        wait = at - now
        if wait < ALARM_RESTORE_LATE_S:
            # Already due. This runs while the skills are still loading: the
            # speaker switch and the speech queue are not there yet (live
            # 2026-11-12 the switch registered 8 s after this skill).
            wait = ALARM_RESTORE_LATE_S
        else:
            still.append(at)
        _arm(wait, label, at=at, saved=saved, source=_source(row.get("source")))
        n += 1
    _persist()
    if still:
        first = min(still)
        _say(f"Your {_clock_day(first)} alarm is still set, sir."
             if len(still) == 1 else
             f"Your {len(still)} alarms are still set, sir. The next is "
             f"{_clock_day(first)}.", key=f"alarm-kept#{int(first)}")
    return n


# ── arming and ringing ───────────────────────────────────────────────────
def _arm(secs: float, label: str, at: float | None = None,
         tries: int = 0, kind: str = "", saved: dict | None = None,
         source: str = "alarm") -> int:
    """Arm one alarm. ``kind`` is how it was asked for ("clock" /
    "relative", _parse_when_kind; "" for a snooze, a retry or a restored
    one), read only by set_alarm's same-ask check. ``source`` is "reminder"
    for one made from a remind-me ask (REMINDER_MAX_RING_S, no retries),
    else "alarm"."""
    with _lock:
        aid = _next_id[0]
        _next_id[0] += 1
    fire_at = float(at) if at is not None else time.time() + float(secs)
    t = threading.Timer(max(0.0, float(secs)), _fire, args=(aid,))
    t.daemon = True
    with _lock:
        _alarms[aid] = {"at": fire_at, "label": label, "timer": t,
                        "tries": int(tries), "kind": str(kind or ""),
                        "saved": saved, "source": _source(source)}
    t.start()
    return aid


def _fire(aid: int) -> None:
    with _lock:
        a = _alarms.pop(aid, None)
    if a is None:
        return
    tries = int(a.get("tries") or 0)
    source = _source(a.get("source"))
    try:
        ring(aid, a["label"], at=a["at"], tries=tries, saved=a.get("saved"),
             source=source)
    except Exception as e:
        # ring() is written never to raise. If it does, the alarm must not
        # vanish and must not leave "ringing" set (which drops every later
        # alarm): free the slot and try again shortly, a bounded number of
        # times.
        print(f"  [alarm] #{aid} could not ring ({type(e).__name__}: {e})")
        with _lock:
            if _ringing[0] is not None and _ringing[0]["id"] == aid:
                _ringing[0] = None
        if tries < ALARM_MAX_RETRIES:
            _arm(ALARM_BUSY_RETRY_S, a["label"], at=a["at"], tries=tries + 1,
                 saved=a.get("saved"), source=source)
        _persist()


def is_ringing() -> bool:
    return _ringing[0] is not None


def _ring_while_busy(aid: int, label: str, at, tries: int, cur: dict,
                     saved: dict | None = None,
                     source: str = "alarm") -> None:
    """An alarm came due while another rings. It used to be dropped without
    a word, so a 7:05 backup behind a still-ringing 7:00 never rang. A true
    duplicate (same label, same minute) is one alarm; anything else waits
    and tries again, keeping its row-451 pair (``saved``): a re-ring of one
    that was cut off must still know his level from before it."""
    if (label == cur.get("label") and at is not None
            and cur.get("at") is not None
            and abs(float(at) - float(cur["at"])) < ALARM_DUP_S):
        print(f"  [alarm] #{aid} is a duplicate of #{cur['id']}, which is "
              "ringing")
    else:
        print(f"  [alarm] #{aid} came due while #{cur['id']} rings; trying "
              f"again in {int(ALARM_BUSY_RETRY_S)} s")
        _arm(ALARM_BUSY_RETRY_S, label, at=at, tries=tries, saved=saved,
             source=source)
    _persist()


def _start_tone() -> bool:
    """Start the looping tone. One more try after a failure; False when it
    will not play at all (the caller then beeps instead)."""
    for attempt in (0, 1):
        try:
            _sound_start(_tone_path())
            return True
        except Exception as e:
            print(f"  [alarm] the tone would not start ({e})")
            if attempt == 0:
                time.sleep(ALARM_TONE_RETRY_S)
    return False


def _ramp_level(age: float) -> float:
    """The ring's master volume `age` seconds in: ALARM_VOLUME_START rising
    in a straight line to the ALARM_VOLUME cap over ALARM_RAMP_S, then held
    there. Never above the cap."""
    cap = max(0.0, min(1.0, float(ALARM_VOLUME)))
    start = max(0.0, min(cap, float(ALARM_VOLUME_START)))
    if ALARM_RAMP_S <= 0:
        return cap
    frac = max(0.0, min(1.0, float(age) / float(ALARM_RAMP_S)))
    return round(start + (cap - start) * frac, 3)


def _prepare(box: dict) -> None:
    """Speakers and volume for a ring, on a thread of its own (see ring)."""
    try:
        _com_enter()
        _to_speakers()
        box["before"] = _pick_before(box)
        level = _ramp_level(0.0)
        # Unmuted even when the level could not be read: a muted PC is the
        # one thing an alarm cannot have. The ring loop takes it up from here.
        box["raised"] = bool(_volume_write(level, False))
        if box["raised"]:
            box["level"] = level
        print(f"  [alarm] volume {box['before']} -> {level:.2f}, unmuted, "
              f"rising to {_ramp_level(ALARM_RAMP_S):.2f} over "
              f"{ALARM_RAMP_S:.0f} s "
              f"({'done' if box['raised'] else 'COULD NOT be set'})")
    except Exception as e:
        print(f"  [alarm] speakers / volume step failed ({e})")
    finally:
        box["done"] = True


def _volume_step(box: dict, level: float) -> None:
    """One step up the ramp, on a short thread of its own (see ring).

    The volume is a call into the audio service with no time limit of its
    own, and the ring loop is the one place "stop", snooze, a key and the
    timeout are seen: it must never wait on one (review of v3.0.23,
    2026-11-16). A step that comes back after the ring ended puts his own
    level back itself."""
    try:
        with box["lock"]:
            if box["closed"]:
                return
            _com_enter()
            if not box["raised"] and box["before"] is None:
                box["before"] = _pick_before(box)
            if _volume_write(level, False):
                box["raised"] = True
                box["level"] = level
                print(f"  [alarm] volume -> {level:.2f}")
            if box["closed"] and box["before"] is not None:
                _volume_write(box["before"][0], box["before"][1])
                print("  [alarm] a late volume step returned; your level is back")
    except Exception as e:
        print(f"  [alarm] volume step failed ({e})")
    finally:
        box["stepping"] = False


def ring(aid: int, label: str = "", at: float | None = None,
         tries: int = 0, saved: dict | None = None,
         source: str = "alarm") -> None:
    """Ring until answered. Blocks its own thread; never raises.

    ``saved``: the row-451 pair of a ring that was cut off (his level from
    before it, the level it set), for a re-ring after a restart."""
    stop = threading.Event()
    box = {"before": None, "raised": False, "done": False, "level": None,
           "stepping": False, "closed": False, "lock": threading.Lock(),
           "saved": saved}
    source = _source(source)
    # A reminder rings at most REMINDER_MAX_RING_S (never longer than an
    # alarm would).
    max_ring = (min(ALARM_MAX_RING_S, REMINDER_MAX_RING_S)
                if source == "reminder" else ALARM_MAX_RING_S)
    me = {"id": aid, "label": label, "at": at, "stop": stop, "why": "",
          "since": time.monotonic(), "box": box, "saved": saved,
          "source": source}
    with _lock:
        cur = _ringing[0]
        if cur is not None and (time.monotonic() - cur.get("since", 0.0)
                                > ALARM_MAX_RING_S + 120.0):
            # A ring that never ended (a hung audio call): it must not keep
            # every later alarm from ringing.
            print(f"  [alarm] #{cur['id']} never finished; #{aid} takes over")
            cur["stop"].set()
            cur = None
        if cur is None:
            _ringing[0] = me
    if cur is not None:
        _ring_while_busy(aid, label, at, tries, cur, saved, source)
        return
    unproven = 0          # input seen but not counted as his (_input_is_his)
    try:
        print(f"  [alarm] \u23f0 ringing #{aid} {label}".rstrip())
        _persist()
        # The speaker switch and the volume are calls into the audio service
        # with no time limit of their own. They get a few seconds on their
        # own thread; the tone starts whether or not they have come back.
        prep = threading.Thread(target=_prepare, args=(box,), daemon=True)
        prep.start()
        prep.join(ALARM_PREP_MAX_S)
        if not box["done"]:
            print("  [alarm] speakers / volume still not done; ringing anyway")
        _com_enter()
        tone = _start_tone()
        if not tone:
            print("  [alarm] ringing with beeps instead of the tone")
        started = time.monotonic()
        tick0 = None
        said = 0
        say_at = ALARM_SAY_FIRST_S
        vol_at = min(ALARM_VOLUME_RETRY_S, ALARM_RAMP_STEP_S)
        tone_at = ALARM_TONE_AGAIN_S
        beeps = True
        saved_level = None    # the ring level last written to the file
        while not stop.wait(0.25):
            age = time.monotonic() - started
            # Keep the file's copy of his level and the ring's level current
            # (row 451), once per ramp step at most.
            if (box["raised"] and box["before"] is not None
                    and box["level"] is not None
                    and (saved_level is None
                         or abs(box["level"] - saved_level)
                         >= ALARM_RESTORE_MATCH)):
                saved_level = box["level"]
                _persist()
            if age >= max_ring:
                with _lock:
                    me["why"] = me["why"] or "timeout"
                break
            if age >= say_at:
                _say(wake_line(said, age, label), key=f"alarm-wake#{aid}.{said}")
                said += 1
                say_at = age + ALARM_SAY_EVERY_S
            if box["done"] and not box["stepping"] and age >= vol_at:
                # One step up the ramp, off this thread (_volume_step); a
                # write that failed is tried again (one failed write must
                # not mean ten silent minutes), one still running is waited
                # out, never joined.
                want = _ramp_level(age)
                if box["level"] is None or abs(want - box["level"]) >= 0.005:
                    box["stepping"] = True
                    threading.Thread(target=_volume_step, args=(box, want),
                                     daemon=True).start()
                vol_at = age + (ALARM_RAMP_STEP_S if box["level"] is not None
                                else ALARM_VOLUME_RETRY_S)
            tick = _input_tick()
            if age < ALARM_INPUT_GRACE_S or tick0 is None:
                tick0 = tick
            elif tick is not None and tick != tick0:
                if _input_is_his(age - ALARM_INPUT_GRACE_S):
                    with _lock:
                        me["why"] = me["why"] or "input"
                    break
                # Not provably him (an automation, an auto-clicker): the
                # ring goes on, and the next change is read afresh.
                tick0 = tick
                unproven += 1
                if unproven == 1:
                    print(f"  [alarm] #{aid} input not counted: no voice or "
                          f"face in the last {ALARM_INPUT_WITNESS_S:.0f} s "
                          "and the OS input timer counts automation too "
                          "(ALARM_INPUT_NEEDS_WITNESS); still ringing")
            if not tone:
                # No sound at all is not a reason to stop: the spoken lines
                # go out another way, and the tone is tried again.
                if beeps:
                    try:
                        _beep()
                    except Exception as e:
                        beeps = False
                        print(f"  [alarm] the beep failed too ({e})")
                if age >= tone_at:
                    tone_at = age + ALARM_TONE_AGAIN_S
                    try:
                        _sound_start(_tone_path())
                        tone = True
                        print("  [alarm] the tone started on a later try")
                    except Exception:
                        beeps = True
    except Exception as e:
        with _lock:
            me["why"] = me["why"] or f"error: {type(e).__name__}: {e}"
        print(f"  [alarm] ring failed ({e})")
    finally:
        try:
            _sound_stop()
        except Exception as e:
            print(f"  [alarm] could not stop the tone ({e})")
        # No ramp step may land after this; one still running gets a few
        # seconds, and if it is hung it puts his level back when it returns
        # (_volume_step) rather than this thread waiting on it.
        box["closed"] = True
        if box["lock"].acquire(timeout=ALARM_PREP_MAX_S):
            try:
                if box["before"] is not None:
                    _volume_write(box["before"][0], box["before"][1])
            finally:
                box["lock"].release()
        else:
            print("  [alarm] a volume step is still hung; it restores your "
                  "level when it returns")
        with _lock:
            if _ringing[0] is me:
                _ringing[0] = None
        if unproven:
            print(f"  [alarm] #{aid} ignored {unproven} input change(s) "
                  "it could not prove were yours")
    try:
        _after_ring(aid, label, me["why"] or "voice", tries, at, source)
    except Exception as e:
        print(f"  [alarm] after-ring step failed ({e})")
    _persist()


def _after_ring(aid: int, label: str, why: str, tries: int,
                at: float | None = None, source: str = "alarm") -> None:
    print(f"  [alarm] #{aid} stopped ({why})")
    mins = int(ALARM_MAX_RING_S // 60)
    if why == "timeout" and _source(source) == "reminder":
        # A reminder stops for good after REMINDER_MAX_RING_S: no retry
        # round (owner 2026-12-11 16:29).
        rmins = max(1, int(min(ALARM_MAX_RING_S, REMINDER_MAX_RING_S) // 60))
        what = f" to {label}" if label else ""
        _say(f"Sir, your reminder{what} rang for {rmins} minute"
             f"{'' if rmins == 1 else 's'} with no answer, so I have "
             "stopped it.", key=f"alarm-timeout#{aid}")
    elif why == "timeout" and tries < ALARM_MAX_RETRIES:
        # A heavy sleeper who slept through it gets another go, not silence
        # for the rest of the morning.
        gap = max(1, int(round(ALARM_RETRY_GAP_S / 60.0)))
        _arm(ALARM_RETRY_GAP_S, label, tries=tries + 1)
        _say(f"Sir, no answer after {mins} minutes. I will ring again in "
             f"{gap} minute{'' if gap == 1 else 's'}.",
             key=f"alarm-timeout#{aid}")
    elif why == "timeout":
        _say(f"Sir, your alarm rang {tries + 1} times for {mins} minutes "
             "with no answer, so I have stopped it.",
             key=f"alarm-timeout#{aid}")
    elif why == "input":
        _say("Alarm off, sir.", key=f"alarm-off#{aid}")
    elif why.startswith("error") and tries < ALARM_MAX_RETRIES:
        # Neither the tone nor the beeps would sound (the audio stack was not
        # ready). One spoken line needs that same audio: try the ring again.
        _arm(ALARM_BUSY_RETRY_S, label, at=at, tries=tries + 1,
             source=source)
    elif why.startswith("error"):
        _say("Sir, your alarm is due, and I could not ring it.",
             key=f"alarm-error#{aid}")


def wake_line(n: int, age_s: float, label: str = "", now: float | None = None) -> str:
    """The n-th line (0-based) spoken over the tone, ``age_s`` into the ring."""
    if n < len(WAKE_LINES):
        line = WAKE_LINES[n]
    else:
        line = WAKE_LINES[1 + (n - 1) % (len(WAKE_LINES) - 1)]
    mins = max(1, int(round(age_s / 60.0)))
    line = line.format(clock=_clock(time.time() if now is None else now),
                       minutes="a minute" if mins == 1 else f"{mins} minutes")
    # A label that reads as an answer ("stop smoking") is not said aloud: the
    # mic hears the speakers, and it would end its own alarm.
    if n == 0 and label and not (_STOP_RE.search(label.lower())
                                 or _reads_as_answer(f"this for {label}")):
        line += f" You set this for {label}."
    return line


def _stop_ringing(why: str) -> bool:
    with _lock:
        me = _ringing[0]
        if me is None:
            return False
        me["why"] = why
    me["stop"].set()
    return True


# ── what he says while it rings ──────────────────────────────────────────
_SNOOZE_RE = re.compile(
    r"\bsnooze\b|\b(?:five|ten|a few|\d{1,2}) more minutes\b")
# Any word that could read as an answer (what a spoken label must not hold).
_STOP_RE = re.compile(
    r"\b(?:stop|off|quiet|enough|shut up|silence|cancel|dismiss)\b"
    r"|\bi(?:'m| am|m) (?:up|awake|getting up)\b|\bok(?:ay)? ok(?:ay)?\b")
# Plainly about the alarm or about being awake: an answer at any length.
_STOP_PLAIN_RE = re.compile(
    r"\bi(?:'m| am|m) (?:up|awake|getting up)\b|\bok(?:ay)? ok(?:ay)?\b"
    r"|\bshut up\b"
    r"|\b(?:stop|cancel|silence|dismiss|kill|turn off|shut off) "
    r"(?:the |that |this |my )?alarm\b"
    r"|\balarm off\b|\b(?:turn|shut|switch) (?:it|that|the alarm) off\b")
# One word is an answer only in a short line, or one that names him or the
# alarm. The gate lets an answer through with no wake word, and measured
# 2026-11-12 "the tv is off" and a video's "... and don't stop" both ended a
# ring.
_STOP_WORD_RE = re.compile(r"\b(?:stop|quiet|enough)\b")
_STOP_SHORT_RE = re.compile(r"\b(?:off|cancel|silence|dismiss)\b")


def _reads_as_answer(text: str) -> str:
    """'stop' / 'snooze' / '' for ``text``, were an alarm ringing."""
    # Punctuation goes: speech-to-text writes "Okay, okay." and "Stop! Stop!".
    t = re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower())
    # "set an alarm to go off at 7" is not "off".
    t = re.sub(r"\bgo(?:es|ing)? off\b", " ", t)
    # "... and don't stop" (a video's sign-off) is not "stop".
    t = " ".join(re.sub(
        r"\b(?:don't|dont|do not|never|not|can't|won't) (?:ever )?stop\b",
        " ", t).split())
    if _SNOOZE_RE.search(t):
        return "snooze"
    if _STOP_PLAIN_RE.search(t):
        return "stop"
    named = bool(re.search(r"\b(?:jarvis|alarm)\b", t))
    words = t.split()
    # "stop, stop, stop, stop!" is short however often he says it.
    others = len([w for w in words if not _STOP_WORD_RE.fullmatch(w)])
    if _STOP_WORD_RE.search(t) and (named or others <= ALARM_STOP_MAX_WORDS):
        return "stop"
    if _STOP_SHORT_RE.search(t) and (named or len(words) <= 3):
        return "stop"
    return ""


def ringing_command(text: str) -> str:
    """'stop' / 'snooze' / '' for a line heard while an alarm rings."""
    if not is_ringing():
        return ""
    return _reads_as_answer(text)


def handle_ringing(text: str):
    """Act on a line heard while ringing. The spoken reply, or None when the
    line is not about the alarm (or nothing rings)."""
    cmd = ringing_command(text)
    if cmd == "snooze":
        return snooze("")
    if cmd == "stop":
        return stop_alarm("")
    return None


# ── actions ──────────────────────────────────────────────────────────────
def asked_when_recently() -> bool:
    """True while set_alarm's own "What time should it ring" is unanswered
    and fresh: the next bare time is the answer."""
    at = _asked_when_at[0]
    if at is None:
        return False
    return 0.0 <= time.monotonic() - at < ALARM_ASKED_WHEN_S


def _same_ask(a: dict, at: float, label: str, kind: str) -> bool:
    """Is an alarm being set (``at``, ``label``, ``kind``) the same ask as
    the pending alarm ``a``, heard twice? Same label, and: the same clock
    minute (a clock time asked twice), or - only between two asks for a
    length of time - within ALARM_SAME_ASK_S or ALARM_DUP_S. A clock time
    in another minute is NEVER the same ask: live 2026-11-16 "at 9:21" was
    answered "already set for 9:20 AM" (any alarm within 60 s matched) and
    nothing was set for 9:21."""
    if a["label"] != label:
        return False
    gap = abs(float(a["at"]) - float(at))
    if gap < 60.0 and _hm(a["at"]) == _hm(at):
        return True
    if kind == "clock":
        return False
    if kind == "relative" and a.get("kind") == "relative":
        return gap < ALARM_SAME_ASK_S
    return gap < ALARM_DUP_S


def _said_now() -> str:
    """His own words this turn (lower-cased), or "" outside an owner turn
    (core/owner_turn). Never raises."""
    try:
        from core.owner_turn import current_owner_utterance
        return (current_owner_utterance() or "").strip().lower()
    except Exception:
        return ""


_REMIND_RE = re.compile(r"\bremind(?:er|ers|ing)?\b")


def _asked_source(args: str) -> str:
    """"reminder" when his words this turn (or, outside a turn, the
    argument) ask to be reminded, else "alarm". A reminder rings at most
    REMINDER_MAX_RING_S and is not retried."""
    said = _said_now()
    if said and re.search(r"\b(?:alarm|wake)\b", said):
        return "alarm"
    return "reminder" if _REMIND_RE.search(said or (args or "").lower()) \
        else "alarm"


def set_alarm(args: str = "") -> str:
    secs, label, kind = _split_when(args)
    if secs is None or secs <= 0:
        if _FAR_DAY_RE.search((args or "").lower()):
            return ("I can only set an alarm for today or tomorrow, sir. "
                    "Nothing is set.")
        _asked_when_at[0] = time.monotonic()
        # A question, with no failure word in it, so it is said as written.
        return ("What time should it ring, sir? Say 'at 7 AM' or "
                "'in 20 minutes'.")
    _asked_when_at[0] = None
    at = time.time() + secs
    with _lock:
        same = next((a for a in _alarms.values()
                     if _same_ask(a, at, label, kind)), None)
    if same is not None:
        # The same ask heard twice is one alarm.
        return f"That alarm is already set for {_clock_day(same['at'])}, sir."
    aid = _arm(secs, label, kind=kind, source=_asked_source(args))
    _persist()
    tail = f" for {label}" if label else ""
    return (f"Alarm #{aid} set for {_clock_day(at)}{tail}, {_span(secs)} "
            "from now, sir. It rings until you say stop or touch the "
            "keyboard.")


def reminder_items() -> list:
    """The pending alarms made from a remind-me ask, soonest first, as
    spoken parts: "take the trash out at 9:00 PM". Read by the reminders
    overview (skills/shopping_list.list_reminders). Never raises."""
    try:
        with _lock:
            rows = sorted((a["at"], a["label"]) for a in _alarms.values()
                          if _source(a.get("source")) == "reminder")
        return [(f"{label} at {_clock_day(at)}" if label
                 else f"one at {_clock_day(at)}") for at, label in rows]
    except Exception:
        return []


def list_alarms(_: str = "") -> str:
    rows = _snapshot()
    with _lock:
        me = _ringing[0]
    now = (f"Alarm #{me['id']} is ringing now, sir. "
           if me is not None and not me["why"] else "")
    if not rows:
        return (now + "Nothing else is set.") if now else "No alarms are set, sir."
    parts = [f"#{r['id']} at {_clock_day(r['at'])}"
             + (f" for {r['label']}" if r["label"] else "") for r in rows]
    return now + ("One alarm, sir: " if len(parts) == 1
                  else f"{len(parts)} alarms, sir: ") + ", ".join(parts) + "."


# "all", "both of them", "every one", "all my alarms" - and nothing else: a
# label with "all" in it ("the all hands one") is not everything.
_CANCEL_ALL_RE = re.compile(
    r"(?:all|both|every(?:thing| one)?)(?: of)?(?: my| the| them| those)?"
    r"(?: alarms?)?")
_CANCEL_ID_RE = re.compile(r"(?:the\s+)?(?:alarm\s*)?(?:#|number\s*)?(\d{1,3})")
_CANCEL_NEXT_RE = re.compile(
    r"(?:(?:the|my|that|this)\s+)?(?:next\s+)?(?:alarm|one|it|that)?")
# His own words name more than one alarm (live 2026-12-11: "cancel an alarm"
# reached cancel_alarm as "all", which would have wiped his wake-up alarm).
_SAID_ALL_RE = re.compile(r"\b(?:all|every|everything|both)\b")
# "at 6", "for 9", "the 6 one", "the 9 tonight" - a bare hour the brain kept
# its lead word for (live 2026-12-11: "cancel the 6 am alarm" reached
# cancel_alarm as "at 6" and was answered "Which alarm, sir?").
_CANCEL_HOUR_RE = re.compile(
    r"(?:(?:at|for|the|my)\s+)+(\d{1,2})"
    r"((?:\s+(?:tonight|today|tomorrow|this|morning|evening|afternoon|in|"
    r"at|night|one|alarm|reminder))*)")


def _clock_targets(low: str):
    """The (hour, minute) pairs a clock time in ``low`` may mean, or None
    when it names none. "7 am" is one pair, "6:30" two (either half)."""
    t = _spoken_clock(_normalise(low))
    m = _AMPM_RE.search(t)
    if m:
        return {(int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0),
                 int(m.group(2) or 0))}
    m = _CLOCK_NO_HALF_RE.search(t)
    if m:
        return {(h, int(m.group(2))) for h in _half_hours(t, int(m.group(1)))}
    m = _H24_RE.search(t)
    if m:
        return {(int(m.group(1)), int(m.group(2)))}
    m = re.search(r"\b(\d{1,2})\s*o'?clock\b", t)
    if m and 1 <= int(m.group(1)) <= 12:
        return {(h, 0) for h in _half_hours(t, int(m.group(1)))}
    m = _CANCEL_HOUR_RE.fullmatch(t.strip())
    if m and 1 <= int(m.group(1)) <= 12:
        return {(h, 0) for h in _half_hours(t, int(m.group(1)))}
    return None


def _hour_only(targets) -> set:
    """The hours of ``targets`` when every one is on the hour ("at 6",
    "7 am"), else an empty set: an alarm at 6:15 answers "the 6 one" only
    when none is at 6:00."""
    if not targets or any(mi for _h, mi in targets):
        return set()
    return {h for h, _mi in targets}


def _which_line() -> str:
    """The which-alarm question, naming what is set. Call with _lock held."""
    rows = sorted(_alarms.items(), key=lambda kv: kv[1]["at"])
    if not rows:
        return "No alarms are set, sir."
    parts = [f"#{i} at {_clock_day(a['at'])}"
             + (f" for {a['label']}" if a["label"] else "") for i, a in rows]
    have = (parts[0] if len(parts) == 1
            else ", ".join(parts[:-1]) + " or " + parts[-1])
    return f"Which alarm, sir? {have}. Say its time or its number."


def _hm(epoch) -> tuple:
    d = datetime.fromtimestamp(epoch)
    return (d.hour, d.minute)


def cancel_alarm(args: str = "") -> str:
    """No argument: the next one due (or, while one rings, the one ringing).
    "all" / "both": every one. A bare number: that alarm's #. A clock time
    ("7 am", "the 6:30 one"): the alarm set for it - it used to be read as
    an id, so "cancel the 7 am alarm" answered "There is no alarm #7". A
    label ("gym"): the alarm with it. Anything else cancels NOTHING and asks
    which: a wake-up alarm must not go because the brain passed odd words."""
    low = (args or "").strip().lower().rstrip(".!?")
    norm = _normalise(low)
    want_all = bool(_CANCEL_ALL_RE.fullmatch(low))
    # "all" only when HIS words this turn say all / every / both: "cancel an
    # alarm" is one alarm, and which one is asked (live 2026-12-11).
    said = _said_now() if want_all else ""
    if want_all and said and not _SAID_ALL_RE.search(said):
        print(f"  [alarm] 'all' not said ({said!r}): asking which")
        with _lock:
            if _alarms or _ringing[0] is None:
                return _which_line()
        want_all = False
        low = ""                           # the one ringing
    by_id = None if want_all else _CANCEL_ID_RE.fullmatch(norm)
    # A live id is an id first (below). A spoken clock the id pattern also
    # fits ("730", "422" - set_alarm reads those as 7:30 / 4:22) keeps its
    # time, and a bare hour ("9") falls back to the alarm AT that hour.
    targets = None if want_all else _clock_targets(low)
    plain = bool(_CANCEL_NEXT_RE.fullmatch(low))
    with _lock:
        me = _ringing[0]
        if by_id and int(by_id.group(1)) in _alarms:
            targets = None                 # a live id is an id
        elif by_id and targets is None:
            n = int(by_id.group(1))
            # Only a bare number: "#9" / "alarm number 9" is an id.
            hours = ({n % 12, n % 12 + 12}
                     if 1 <= n <= 12 and re.fullmatch(r"(?:the\s+)?\d{1,2}",
                                                     norm.strip())
                     else set())
            if me is not None and me["id"] == n:
                pass                       # the one ringing, by number
            elif hours and any(_hm(a["at"])[0] in hours
                               for a in _alarms.values()):
                # No alarm #9, but one AT 9 (live 2026-12-11: "cancel the
                # trash alarm" reached cancel_alarm as "9"): that time.
                targets = {(h, 0) for h in hours}
                by_id = None
            elif _alarms:
                return f"There is no alarm #{n}, sir."
        if me is not None and not want_all and (
                plain or (targets and me.get("at") is not None
                          and _hm(me["at"]) in targets)
                or (by_id and me["id"] == int(by_id.group(1)))):
            ring_only = True
        else:
            ring_only = False
        ids = []
        if ring_only or not _alarms:
            pass
        elif want_all:
            ids = list(_alarms)
        elif targets:
            hits = [i for i, a in _alarms.items() if _hm(a["at"]) in targets]
            if not hits and _hour_only(targets):
                hits = [i for i, a in _alarms.items()
                        if _hm(a["at"])[0] in _hour_only(targets)]
            if not hits:
                return "There is no alarm at that time, sir."
            # "7:00" with a 7 AM and a 7 PM set: the next one, not both.
            ids = [min(hits, key=lambda i: _alarms[i]["at"])]
        elif by_id:
            ids = [int(by_id.group(1))]
        elif plain:
            ids = [min(_alarms, key=lambda k: _alarms[k]["at"])]
        else:
            key = " ".join(re.sub(r"\b(?:the|my|that|this|one|alarm)\b", " ",
                                  low).split())
            ids = [i for i, a in _alarms.items() if key and a["label"] and (
                key in a["label"].lower() or a["label"].lower() in key)][:1]
            if not ids:
                return _which_line()
        gone = [(i, _alarms.pop(i)) for i in ids]
        left = sorted(a["at"] for a in _alarms.values())
    for _i, a in gone:
        a["timer"].cancel()
    stopped = (want_all or ring_only) and _stop_ringing("cancelled")
    if not gone:
        return "Alarm stopped, sir." if stopped else "No alarms are set, sir."
    _persist()
    if len(gone) > 1:
        return f"Cancelled {len(gone)} alarms, sir."
    msg = f"Cancelled the {_clock_day(gone[0][1]['at'])} alarm, sir."
    if len(left) == 1:
        msg += f" The {_clock_day(left[0])} one is still set."
    elif left:
        msg += f" {len(left)} others are still set."
    return msg


def stop_alarm(_: str = "") -> str:
    if _stop_ringing("voice"):
        return "Alarm off, sir."
    return "No alarm is ringing, sir."


def snooze(args: str = "") -> str:
    m = re.search(r"\d+", args or "")
    mins = int(m.group(0)) if m else ALARM_SNOOZE_MIN
    mins = max(1, min(60, mins))
    with _lock:
        me = _ringing[0]
        label = me["label"] if me else ""
        source = _source(me.get("source")) if me else "alarm"
    if not _stop_ringing("snooze"):
        return "No alarm is ringing, sir."
    _arm(mins * 60.0, label, source=source)
    _persist()
    return f"Snoozed, sir. It rings again in {mins} minutes."


def register(actions):
    _actions_ref[0] = actions
    actions["set_alarm"] = set_alarm
    actions["list_alarms"] = list_alarms
    # The reminders overview (skills/shopping_list.list_reminders) reads the
    # alarms made from a remind-me ask through this, with no new action.
    list_alarms.reminder_items = reminder_items
    actions["cancel_alarm"] = cancel_alarm
    actions["stop_alarm"] = stop_alarm
    actions["snooze_alarm"] = snooze
    try:
        n = restore_persisted_alarms()
        if n:
            print(f"  [alarm] re-armed {n} saved alarm(s)")
    except Exception as e:
        print(f"  [alarm] restore failed ({e})")
