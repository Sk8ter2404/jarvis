"""JARVIS's own status questions that had no action (v3.0.36).

Actions:
  jarvis_uptime        -> how long THIS JARVIS process has been running
                          ("since 4:22 PM today, about 2 hours 40 minutes").
  quiet_hours_status   -> the quiet-hours window (PHONE_PING_QUIET_START/_END)
                          and whether it is on right now.

Live 2026-12-11 (daily test):
  * "how long have you been running" (2 of 2, also "how long have you been up
    and running") ran version_info and the brain said "199 days" - there was
    no JARVIS-uptime action at all. This is not the PC's uptime (system_pulse
    answers "how long has the PC been on").
  * "are quiet hours on right now" ran focus_mode_status and answered about
    focus mode, twice. Quiet hours are their own window: ordinary phone pings,
    desk announcements and the double-clap trigger wait through it.

Read-only. The process start time and the clock go through seams the tests
replace.
"""
from __future__ import annotations

import datetime as _dt
import os
import time

SPEAK_VERBATIM_ACTIONS = ("jarvis_uptime", "quiet_hours_status")

PROMPT_EXAMPLES = (
    "MY OWN UPTIME AND QUIET HOURS (skills/self_status.py - READ-ONLY):\n"
    "  jarvis_uptime      - how long I (JARVIS) have been running since my last\n"
    "                       start. Fire on 'how long have you been running', 'how\n"
    "                       long have you been up', 'when did you start'. Not\n"
    "                       version_info (that is the version and update date)\n"
    "                       and not system_pulse (that is the PC's own uptime).\n"
    "  quiet_hours_status - the quiet-hours window and whether it is on now.\n"
    "                       Fire on 'are quiet hours on', 'when are quiet hours'.\n"
    "                       Quiet hours are not focus mode (focus_mode_status).\n"
    "  'how long have you been running' -> [ACTION: jarvis_uptime]\n"
    "  'are quiet hours on right now' -> [ACTION: quiet_hours_status]\n"
)


def _cfg(name, default):
    try:
        from core import config as cfg
        return getattr(cfg, name, default)
    except Exception:
        return default


def _process_started_at() -> float | None:
    """Epoch seconds this process started, None when unreadable. Seam."""
    try:
        import psutil
        return float(psutil.Process(os.getpid()).create_time())
    except Exception:
        return None


def _span(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)

    def n(v, unit):
        return f"{v} {unit}{'' if v == 1 else 's'}"
    if days:
        return n(days, "day") + (f" {n(hours, 'hour')}" if hours else "")
    if hours:
        return n(hours, "hour") + (f" {n(minutes, 'minute')}" if minutes else "")
    return n(max(1, minutes), "minute")


def _clock(d: _dt.datetime) -> str:
    return d.strftime("%I:%M %p").lstrip("0")


def jarvis_uptime(_: str = "", *, started=None, now=None) -> str:
    started = _process_started_at() if started is None else started
    now = time.time() if now is None else now
    if not started or started > now:
        return ("I'm not able to read my own start time just now, sir.")
    start = _dt.datetime.fromtimestamp(started)
    today = _dt.datetime.fromtimestamp(now).date()
    if start.date() == today:
        since = f"since {_clock(start)} today"
    elif (today - start.date()).days == 1:
        since = f"since yesterday at {_clock(start)}"
    else:
        since = f"since {start.strftime('%A')} at {_clock(start)}"
    return (f"I've been running {since}, sir - about "
            f"{_span(now - started)}.")


def _minutes(hhmm) -> int | None:
    try:
        h, m = str(hhmm).strip().split(":")
        h, m = int(h), int(m)
        if 0 <= h < 24 and 0 <= m < 60:
            return h * 60 + m
    except Exception:
        pass
    return None


def _hhmm_spoken(mins: int) -> str:
    d = _dt.datetime(2000, 1, 1, mins // 60, mins % 60)
    return d.strftime("%I %p").lstrip("0") if mins % 60 == 0 else _clock(d)


def quiet_hours_status(_: str = "", *, now=None) -> str:
    start = _minutes(_cfg("PHONE_PING_QUIET_START", "23:00"))
    end = _minutes(_cfg("PHONE_PING_QUIET_END", "07:00"))
    if start is None or end is None or start == end:
        return "There are no quiet hours set, sir."
    lt = _dt.datetime.fromtimestamp(time.time() if now is None else now)
    m = lt.hour * 60 + lt.minute
    on = (start <= m < end) if start < end else (m >= start or m < end)
    window = f"Quiet hours run from {_hhmm_spoken(start)} to {_hhmm_spoken(end)}"
    if on:
        return (f"Yes, sir. {window}, so they're on right now: ordinary phone "
                f"pings and desk announcements wait until they end.")
    return f"No, sir. {window}, so they're off right now."


def register(actions: dict) -> None:
    actions["jarvis_uptime"] = jarvis_uptime
    actions["quiet_hours_status"] = quiet_hours_status
