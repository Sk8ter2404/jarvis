"""
weather_briefing skill — forward-looking weather intelligence for JARVIS.

The existing morning/evening briefings only carry a "current conditions"
weather phrase (via skills/briefing_sources.py → wttr.in / Open-Meteo
current endpoint). This skill adds an hourly forecast layer on top, so
JARVIS can:

  * Tell the user to grab an umbrella before they leave the house
    ("I'd suggest the umbrella today, sir — 80% chance of rain at 3 PM").
  * Proactively warn about significant weather transitions ~2 hours out
    ("Sir, the forecast turns notably wetter at 5 PM — 75% chance of
    rain. Worth knowing before you head outside.").

Public API (called by morning_briefing / evening_briefing):
  get_umbrella_alert(when="today") -> str
      Short JARVIS-style umbrella line for the rest of today (or tomorrow
      when when="tomorrow"). "" if no notable precipitation is expected.

  get_two_hour_alert() -> str
      Same shape as the proactive scheduler alert but synchronous, for
      callers that want to know "is something brewing in the next 2h?".
      "" if nothing significant is incoming.

Actions registered:
  weather_briefing   — manual: answers for the day that was ASKED ABOUT.
                       No day (or "today"/"now"): current conditions plus
                       any umbrella / two-hour alert. "tomorrow", "tonight",
                       "this weekend", a weekday: that day's forecast (high /
                       low, conditions, precipitation chance) from Open-Meteo's
                       daily endpoint. The day comes from the action argument
                       ([ACTION: weather_briefing, tomorrow]) or, when the
                       model passed none, from the owner's own words for this
                       turn (core.owner_turn) — see _resolve_when.
                       Since 2026-12-11 "now" adds today's high / low and
                       rain chance (_today_line), and a jacket / umbrella
                       question ("do I need a jacket", argument "jacket" or
                       "umbrella tomorrow") gets a yes / no with the reason
                       (_advice_line). Forecasts come from the US National
                       Weather Service first (briefing_sources), Open-Meteo
                       as the fallback.
  weather_forecast   — alias of weather_briefing.

Scheduler:
  Background thread polls every WEATHER_POLL_MINUTES (default 30). If a
  notable transition (precipitation probability jumping, temperature
  dropping ≥5 °C, or the weather code transitioning into a meaningfully
  different category) is forecast within the next 2 hours, it enqueues a
  spoken alert via pending_speech.json. A 4-hour cooldown per-alert-class
  prevents repeated re-fires of the same warning.

Config knobs (read live from bobert_companion at call time):
  WEATHER_BRIEFING_ENABLED          bool, default True
  WEATHER_BRIEFING_PROACTIVE        bool, default True   (background watcher)
  WEATHER_POLL_MINUTES              int,  default 30
  WEATHER_UMBRELLA_PROB_THRESHOLD   int,  default 50    (% precip prob)
  WEATHER_LOOKAHEAD_HOURS           int,  default 2     (alert window)
  WEATHER_SIGNIFICANT_TEMP_DROP_C   int,  default 5
  WEATHER_ALERT_COOLDOWN_HOURS      int,  default 4
  WEATHER_JACKET_BELOW_F            int,  default 60    (jacket advice, °F)
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta

_PROJECT_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATE_FILE   = os.path.join(_PROJECT_DIR, "weather_briefing_state.json")

# Ensure the project root is importable so `core.atomic_io` resolves whether
# this module is loaded as `skills.weather_briefing` or run directly.
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

from core.atomic_io import _atomic_write_json  # noqa: E402
from core.owner_turn import current_owner_utterance  # noqa: E402

_OPEN_METEO_URL     = "https://api.open-meteo.com/v1/forecast"
_OPEN_METEO_TIMEOUT = 6.0

# Same WMO code descriptions used by briefing_sources.py — kept inline so this
# skill doesn't reach into a private table.
_WMO_DESCRIPTIONS = {
    0:  "clear",         1:  "mainly clear",   2:  "partly cloudy",
    3:  "overcast",      45: "foggy",          48: "freezing fog",
    51: "light drizzle", 53: "drizzle",        55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain",    63: "rain",           65: "heavy rain",
    66: "freezing rain", 67: "freezing rain",
    71: "light snow",    73: "snow",           75: "heavy snow",
    77: "snow grains",
    80: "rain showers",  81: "rain showers",   82: "heavy rain showers",
    85: "snow showers",  86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}

# Weather "category" for change-detection. The proactive watcher only fires
# when category transitions between dissimilar groups (clear → rain, rain →
# snow, anything → thunderstorm), not on adjacent shading (clear → cloudy).
def _weather_category(code: int) -> str:
    if code in (95, 96, 99):       return "thunderstorm"
    if code in (71, 73, 75, 77, 85, 86, 66, 67): return "snow"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 80, 81, 82): return "rain"
    if code in (45, 48):           return "fog"
    if code in (3,):               return "overcast"
    if code in (1, 2):             return "cloudy"
    if code in (0,):               return "clear"
    return "unknown"


_DEFAULT_POLL_MINUTES         = 30
_DEFAULT_LOOKAHEAD_HOURS      = 2
_DEFAULT_UMBRELLA_PROB        = 50
_DEFAULT_SIG_TEMP_DROP_C      = 5
_DEFAULT_ALERT_COOLDOWN_HOURS = 4

_state_lock  = threading.Lock()


# ─── config helper ───────────────────────────────────────────────────────

def _config(name: str, default):
    try:
        bc = importlib.import_module("bobert_companion")
    except Exception:
        return default
    return getattr(bc, name, default)


def _read_config() -> dict:
    return {
        "enabled":         bool(_config("WEATHER_BRIEFING_ENABLED",        True)),
        "proactive":       bool(_config("WEATHER_BRIEFING_PROACTIVE",      True)),
        "poll_minutes":    int (_config("WEATHER_POLL_MINUTES",            _DEFAULT_POLL_MINUTES)),
        "umbrella_prob":   int (_config("WEATHER_UMBRELLA_PROB_THRESHOLD", _DEFAULT_UMBRELLA_PROB)),
        "lookahead_h":     int (_config("WEATHER_LOOKAHEAD_HOURS",         _DEFAULT_LOOKAHEAD_HOURS)),
        "sig_temp_drop_c": int (_config("WEATHER_SIGNIFICANT_TEMP_DROP_C", _DEFAULT_SIG_TEMP_DROP_C)),
        "cooldown_h":      int (_config("WEATHER_ALERT_COOLDOWN_HOURS",    _DEFAULT_ALERT_COOLDOWN_HOURS)),
    }


# ─── JSON I/O ────────────────────────────────────────────────────────────

def _safe_load_json(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ─── speech queue ────────────────────────────────────────────────────────

def _enqueue_speech(message: str) -> None:
    """Route a proactive announcement through bobert_companion.proactive_announce()
    — the canonical writer for pending_speech.json. Funnelling every skill
    through that one helper eliminates the cross-skill read-modify-write race
    that an independent local fallback would reintroduce. If the parent module
    isn't loaded yet (import-time / unit tests) or the announce call fails, the
    message is logged to the console so it isn't silently lost."""
    try:
        bc = importlib.import_module("bobert_companion")
        announcer = getattr(bc, "proactive_announce", None)
        if callable(announcer) and announcer(message, source="weather"):
            return
    except Exception as e:
        print(f"  [weather] speech-queue write failed ({e}); alert: {message}")
        return
    print(f"  [weather] speech-queue unavailable; alert: {message}")


# ─── location ────────────────────────────────────────────────────────────

def _briefing_sources():
    """skills/briefing_sources.py (the shared location + NWS plumbing), or
    None when it cannot be imported."""
    try:
        from . import briefing_sources  # type: ignore
    except Exception:
        try:
            if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import briefing_sources  # type: ignore
        except Exception as e:
            print(f"  [weather] briefing_sources unavailable: {e}")
            return None
    return briefing_sources


def _resolve_location() -> tuple | None:
    """Defer to briefing_sources._resolve_location so we share the same
    home-location (HOME_LAT / HOME_LON) + ipapi cache plumbing the morning
    briefing uses."""
    bs = _briefing_sources()
    if bs is None:
        return None
    try:
        return bs._resolve_location()
    except Exception as e:
        print(f"  [weather] location resolution failed: {e}")
        return None


# ─── US National Weather Service (via briefing_sources) ─────────────────
# 2026-12-11: forecasts and the current reading come from NWS first (the
# nearest observation station + the gridpoint forecast); Open-Meteo stays as
# the fallback (outside the US, NWS down). Each wrapper is [] / {} / None on
# any failure so the fallback runs.

def _nws_hourly(loc) -> list:
    bs = _briefing_sources()
    if bs is None or loc is None:
        return []
    try:
        return list(bs.nws_hourly(loc) or [])
    except Exception as e:
        print(f"  [weather] nws hourly failed: {e}")
        return []


def _nws_daily(loc) -> dict:
    bs = _briefing_sources()
    if bs is None or loc is None:
        return {}
    try:
        return dict(bs.nws_daily(loc) or {})
    except Exception as e:
        print(f"  [weather] nws daily failed: {e}")
        return {}


def _observed_now() -> dict | None:
    """The same current reading the morning briefing and the HUD show
    (briefing_sources.get_weather_data: NWS station, Open-Meteo, wttr). A
    last-known cached value is not "now", so it is ignored here."""
    bs = _briefing_sources()
    if bs is None:
        return None
    try:
        data = bs.get_weather_data()
    except Exception as e:
        print(f"  [weather] current reading failed: {e}")
        return None
    if not data or data.get("source") == "cache" or data.get("temp_c") is None:
        return None
    return data


# ─── Open-Meteo hourly fetch ─────────────────────────────────────────────

def _fetch_hourly_forecast() -> list:
    """Return a list of hourly dicts {ts, hour_local, temp_c, precip_prob,
    precip_mm, weather_code, desc, category} for roughly the next 48 hours,
    or [] on any error. NWS first, Open-Meteo when NWS has nothing."""
    loc = _resolve_location()
    if loc is None:
        return []
    nws = _nws_hourly(loc)
    if nws:
        return nws
    lat, lon = loc
    qs = urllib.parse.urlencode({
        "latitude":  f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly":    "temperature_2m,precipitation_probability,precipitation,weather_code",
        "forecast_days": "2",
        "timezone":  "auto",
    })
    url = f"{_OPEN_METEO_URL}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "jarvis/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=_OPEN_METEO_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [weather] open-meteo hourly fetch failed: {e}")
        return []
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    probs = hourly.get("precipitation_probability") or []
    mms   = hourly.get("precipitation") or []
    codes = hourly.get("weather_code") or []
    out = []
    for i, tstr in enumerate(times):
        try:
            dt = datetime.fromisoformat(tstr)
        except Exception:
            continue
        try:
            temp_c = float(temps[i]) if i < len(temps) and temps[i] is not None else None
        except (TypeError, ValueError):
            temp_c = None
        try:
            prob = int(probs[i]) if i < len(probs) and probs[i] is not None else 0
        except (TypeError, ValueError):
            prob = 0
        try:
            mm = float(mms[i]) if i < len(mms) and mms[i] is not None else 0.0
        except (TypeError, ValueError):
            mm = 0.0
        try:
            code = int(codes[i]) if i < len(codes) and codes[i] is not None else -1
        except (TypeError, ValueError):
            code = -1
        out.append({
            "dt":           dt,
            "hour_local":   dt.hour,
            "temp_c":       temp_c,
            "precip_prob":  prob,
            "precip_mm":    mm,
            "weather_code": code,
            "desc":         _WMO_DESCRIPTIONS.get(code, ""),
            "category":     _weather_category(code),
        })
    return out


# ─── formatting helpers ──────────────────────────────────────────────────

def _format_hour(hour_24: int) -> str:
    suffix = "AM" if hour_24 < 12 else "PM"
    disp = hour_24 % 12 or 12
    return f"{disp} {suffix}"


def _slice_for_day(hourly: list, when: str) -> list:
    """Return only the hours falling on the requested local day. Hours that
    have already passed today are dropped so a 7 PM 'rain at 3 PM' alert
    doesn't fire after the fact."""
    now = datetime.now()
    if when == "tomorrow":
        target = (now + timedelta(days=1)).date()
        return [h for h in hourly if h["dt"].date() == target]
    target = now.date()
    return [h for h in hourly if h["dt"].date() == target and h["dt"] >= now.replace(minute=0, second=0, microsecond=0)]


# ─── public: umbrella alert ──────────────────────────────────────────────

def get_umbrella_alert(when: str = "today") -> str:
    """JARVIS-style umbrella warning for today (default) or tomorrow.

    Returns "" if no hour in the window meets the configured probability
    threshold, so callers can simply concatenate the result to the briefing.
    """
    cfg = _read_config()
    if not cfg["enabled"]:
        return ""

    hourly = _fetch_hourly_forecast()
    if not hourly:
        return ""
    window = _slice_for_day(hourly, when)
    if not window:
        return ""

    threshold = cfg["umbrella_prob"]
    # Find the most-likely-to-rain hour above threshold.
    rainy = [h for h in window
             if h["precip_prob"] >= threshold
             and h["category"] in ("rain", "snow", "thunderstorm")]
    if not rainy:
        # Also flag hours with measurable precip (≥1 mm) even if prob is missing.
        rainy = [h for h in window if h["precip_mm"] >= 1.0
                 and h["category"] in ("rain", "snow", "thunderstorm")]
    if not rainy:
        return ""

    peak = max(rainy, key=lambda h: (h["precip_prob"], h["precip_mm"]))
    label = "snow" if peak["category"] == "snow" else (
        "thunderstorms" if peak["category"] == "thunderstorm" else "rain"
    )
    time_phrase = f"at {_format_hour(peak['hour_local'])}"
    prob = peak["precip_prob"]
    day_phrase = "today" if when == "today" else "tomorrow"
    if label == "snow":
        return (
            f"I'd suggest layering up {day_phrase}, sir — "
            f"{prob}% chance of snow {time_phrase}."
        )
    if label == "thunderstorms":
        return (
            f"There are thunderstorms forecast {day_phrase} {time_phrase}, sir — "
            f"{prob}% probability. Best stay indoors if you can."
        )
    return (
        f"I'd suggest the umbrella {day_phrase}, sir — "
        f"{prob}% chance of rain {time_phrase}."
    )


# ─── public: two-hour change detector ────────────────────────────────────

def _detect_two_hour_change(hourly: list, cfg: dict):
    """Return (alert_class, message) for the next significant change within
    cfg['lookahead_h'] hours, or (None, '') if nothing notable is imminent.

    alert_class is one of: 'precip_jump', 'temp_drop', 'category_change',
    'thunderstorm_incoming'. Used as the cooldown key so the watcher won't
    re-fire the same class within cfg['cooldown_h'] hours.
    """
    now = datetime.now()
    cutoff = now + timedelta(hours=cfg["lookahead_h"])
    window = [h for h in hourly if now <= h["dt"] <= cutoff]
    if len(window) < 2:
        return None, ""

    # Compare against "now-ish" — first hourly bucket whose dt straddles now.
    current = None
    for h in hourly:
        if h["dt"] <= now < h["dt"] + timedelta(hours=1):
            current = h
            break
    if current is None and window:
        current = window[0]

    # 1) Thunderstorms incoming take priority — they're the high-stakes case.
    for h in window:
        if h["category"] == "thunderstorm":
            return (
                "thunderstorm_incoming",
                f"Sir, thunderstorms are forecast around {_format_hour(h['hour_local'])} — "
                f"{h['precip_prob']}% probability. Worth being aware.",
            )

    # 2) Precipitation jump — current low, upcoming high.
    if current is not None:
        cur_prob = current["precip_prob"]
        for h in window:
            if (h["precip_prob"] - cur_prob) >= 40 and h["precip_prob"] >= cfg["umbrella_prob"]:
                label = "snow" if h["category"] == "snow" else "rain"
                return (
                    "precip_jump",
                    f"Sir, the forecast turns notably wetter at "
                    f"{_format_hour(h['hour_local'])} — {h['precip_prob']}% chance of {label}. "
                    f"Worth knowing before you head outside.",
                )

    # 3) Significant temperature drop within window.
    if current is not None and current["temp_c"] is not None:
        cur_t = current["temp_c"]
        for h in window:
            if h["temp_c"] is None:
                continue
            drop = cur_t - h["temp_c"]
            if drop >= cfg["sig_temp_drop_c"]:
                # Speak the delta in Fahrenheit (sir's preference). A temperature
                # drop is a span, so convert with *9/5 only -- no +32 offset. The
                # internal threshold stays Celsius; a 5C drop voices as ~9F.
                drop_f = int(round(drop * 9 / 5))
                return (
                    "temp_drop",
                    f"Sir, the temperature drops about {drop_f} degrees by "
                    f"{_format_hour(h['hour_local'])} — you may want a jacket.",
                )

    # 4) Category transition into a precipitation/fog state.
    if current is not None:
        cur_cat = current["category"]
        for h in window:
            new_cat = h["category"]
            if new_cat == cur_cat:
                continue
            if new_cat in ("rain", "snow", "fog"):
                return (
                    "category_change",
                    f"Sir, conditions shift to {h['desc']} around "
                    f"{_format_hour(h['hour_local'])}.",
                )

    return None, ""


def get_two_hour_alert() -> str:
    """Synchronous version of the proactive watcher — returns the message
    that would have been spoken, or '' if nothing notable is incoming."""
    cfg = _read_config()
    if not cfg["enabled"]:
        return ""
    hourly = _fetch_hourly_forecast()
    if not hourly:
        return ""
    _klass, msg = _detect_two_hour_change(hourly, cfg)
    return msg


# ─── proactive watcher ───────────────────────────────────────────────────

def _alert_cooldown_active(alert_class: str, cooldown_seconds: float) -> bool:
    with _state_lock:
        state = _safe_load_json(_STATE_FILE) or {}
    last = (state.get("alerts") or {}).get(alert_class)
    if last is None:
        return False
    try:
        return (time.time() - float(last)) < cooldown_seconds
    except (TypeError, ValueError):
        return False


def _record_alert(alert_class: str) -> None:
    with _state_lock:
        state = _safe_load_json(_STATE_FILE) or {}
        alerts = state.get("alerts") or {}
        alerts[alert_class] = time.time()
        state["alerts"] = alerts
        try:
            _atomic_write_json(_STATE_FILE, state)
        except Exception as e:
            print(f"  [weather] state write failed: {e}")


def _watch_loop() -> None:
    # Small initial delay so JARVIS finishes booting before we hit the network.
    time.sleep(60)
    while True:
        try:
            cfg = _read_config()
            if not (cfg["enabled"] and cfg["proactive"]):
                time.sleep(cfg["poll_minutes"] * 60)
                continue
            try:
                hourly = _fetch_hourly_forecast()
                if hourly:
                    klass, msg = _detect_two_hour_change(hourly, cfg)
                    if klass and msg:
                        cooldown_s = cfg["cooldown_h"] * 3600
                        if not _alert_cooldown_active(klass, cooldown_s):
                            print(f"  [weather] proactive alert ({klass}): {msg}")
                            _enqueue_speech(msg)
                            _record_alert(klass)
            except Exception as e:
                print(f"  [weather] watcher iteration failed: {e}")
            time.sleep(max(60, cfg["poll_minutes"] * 60))
        except Exception:
            logging.exception("[weather] _watch_loop iteration crashed")
            time.sleep(60)


# ─── current conditions ──────────────────────────────────────────────────

def _current_conditions_line() -> str:
    """Current temperature (Fahrenheit, sir's preference) plus the sky
    description: the observed reading (NWS nearest station first, the same one
    the HUD shows), else the nearest hourly sample. Returns '' on any failure
    so the caller can fall back. This is what makes "what's the weather" answer
    with the ACTUAL conditions instead of only flagging upcoming changes."""
    obs = _observed_now()
    if obs:
        try:
            temp_c = float(obs["temp_c"])
            temp_f = obs.get("temp_f")
            if not isinstance(temp_f, int) or isinstance(temp_f, bool):
                temp_f = round(temp_c * 9 / 5 + 32)
            desc = (obs.get("desc") or "").strip().lower()
            if desc:
                return f"Currently {temp_f} degrees and {desc}, sir."
            return f"Currently {temp_f} degrees, sir."
        except (KeyError, TypeError, ValueError):
            pass
    hourly = _fetch_hourly_forecast()
    if not hourly:
        return ""
    now = datetime.now()
    past = [h for h in hourly if h["dt"] <= now]
    cur = past[-1] if past else hourly[0]
    temp_c = cur.get("temp_c")
    if temp_c is None:
        return ""
    temp_f = round(temp_c * 9 / 5 + 32)
    desc = (cur.get("desc") or "").strip().lower()
    if desc:
        return f"Currently {temp_f} degrees and {desc}, sir."
    return f"Currently {temp_f} degrees, sir."


# ─── which day was asked about ───────────────────────────────────────────
# 2026-09-29, live: "what's the weather going to be like tomorrow" →
# [ACTION: weather_briefing] → "Currently 87 degrees and clear, sir." The
# handler ignored its argument and only ever knew how to describe NOW, so a
# question about tomorrow got a confident answer about today. The day is now
# read from the argument first and, when the model passed none, from the
# owner's own words for this turn — so a bare token on a "tomorrow" question
# still answers for tomorrow.

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday",
             "friday", "saturday", "sunday")

# Up to "next <weekday>" = 7 days out, i.e. 8 local days including today.
_DAILY_FORECAST_DAYS = 8


def _weekday_name(d: date) -> str:
    # Not strftime('%A'): that is locale-dependent, and this is spoken English.
    return _WEEKDAYS[d.weekday()].capitalize()


def _resolve_when(text: str, today: date):
    """Which day is `text` asking about?

    Returns one of
        ("now", None)                    today / now / currently: current conditions
        ("tonight", None)                tonight / this evening / overnight
        ("later", None)                  later / this afternoon / the rest of
                                         today: the hours left today
        ("days", (label, [date, ...]))   tomorrow, the weekend, a weekday
        None                             no day reference at all
    The most specific phrase wins: 'the day after tomorrow' before 'tomorrow',
    and 'tomorrow night' is tomorrow's forecast, not tonight's. A weekday that
    IS today counts as today unless it says 'next'. Pure; never raises."""
    t = " ".join((text or "").lower().split())
    if not t:
        return None
    if re.search(r"\bday after tomorrow\b", t):
        d = today + timedelta(days=2)
        return ("days", (_weekday_name(d), [d]))
    if re.search(r"\btomorrow\b", t):
        return ("days", ("tomorrow", [today + timedelta(days=1)]))
    if re.search(r"\b(?:tonight|this evening|overnight)\b", t):
        return ("tonight", None)
    # v3.0.36, live 2026-12-11: "is it gonna rain later" read the current
    # conditions. Later today is the hours left today - not "later this
    # week / in the month", which is not today at all.
    if re.search(r"\b(?:later(?!\s+(?:this|next|in\s+the)\s+"
                 r"(?:week|weekend|month|year)\b)(?: on| today)?|"
                 r"this afternoon|"
                 r"(?:the )?rest of (?:the day|today)|"
                 r"in a (?:bit|while|few hours)|this arvo)\b", t):
        return ("later", None)
    if re.search(r"\bweekend\b", t):
        wd = today.weekday()
        if wd == 5:                                    # Saturday
            dates = [today, today + timedelta(days=1)]
        elif wd == 6:                                  # Sunday: what is left of it
            dates = [today]
        else:
            sat = today + timedelta(days=5 - wd)
            dates = [sat, sat + timedelta(days=1)]
        return ("days", ("this weekend", dates))
    for i, name in enumerate(_WEEKDAYS):
        m = re.search(rf"\b(next\s+)?{name}\b", t)
        if not m:
            continue
        delta = (i - today.weekday()) % 7
        if delta == 0:
            if not m.group(1):
                return ("now", None)
            delta = 7
        d = today + timedelta(days=delta)
        return ("days", (_weekday_name(d), [d]))
    if re.search(r"\b(?:today|now|currently|at the moment)\b", t):
        return ("now", None)
    return None


# ─── Open-Meteo daily fetch ──────────────────────────────────────────────

def _fetch_daily_forecast(days: int = _DAILY_FORECAST_DAYS) -> dict:
    """{local date: {date, hi_c, lo_c, precip_prob, weather_code, desc,
    category}} for the next `days` days, or {} on any error. NWS first (about
    7 days), Open-Meteo when NWS has nothing."""
    loc = _resolve_location()
    if loc is None:
        return {}
    nws = _nws_daily(loc)
    if nws:
        return nws
    return _fetch_open_meteo_daily(days, loc)


def _fetch_open_meteo_daily(days: int = _DAILY_FORECAST_DAYS, loc=None) -> dict:
    """Open-Meteo's daily forecast in the _fetch_daily_forecast shape. Same
    location plumbing and timeout as the hourly fetch; precip_prob is None when
    Open-Meteo has no probability for that day (never invented as 0)."""
    if loc is None:
        loc = _resolve_location()
    if loc is None:
        return {}
    lat, lon = loc
    qs = urllib.parse.urlencode({
        "latitude":  f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "daily":     ("weather_code,temperature_2m_max,temperature_2m_min,"
                      "precipitation_probability_max"),
        "forecast_days": str(days),
        "timezone":  "auto",
    })
    req = urllib.request.Request(f"{_OPEN_METEO_URL}?{qs}",
                                 headers={"User-Agent": "jarvis/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=_OPEN_METEO_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  [weather] open-meteo daily fetch failed: {e}")
        return {}
    daily = (data.get("daily") if isinstance(data, dict) else None) or {}
    if not isinstance(daily, dict):
        return {}

    def _at(key, i, cast):
        vals = daily.get(key) or []
        try:
            v = vals[i]
            return cast(v) if v is not None else None
        except (IndexError, TypeError, ValueError):
            return None

    out = {}
    for i, tstr in enumerate(daily.get("time") or []):
        try:
            d = date.fromisoformat(str(tstr)[:10])
        except ValueError:
            continue
        code = _at("weather_code", i, int)
        code = -1 if code is None else code
        out[d] = {
            "date":         d,
            "hi_c":         _at("temperature_2m_max", i, float),
            "lo_c":         _at("temperature_2m_min", i, float),
            "precip_prob":  _at("precipitation_probability_max", i, int),
            "weather_code": code,
            "desc":         _WMO_DESCRIPTIONS.get(code, ""),
            "category":     _weather_category(code),
        }
    return out


def _f(temp_c: float) -> int:
    """Celsius → whole Fahrenheit (sir's preference, as everywhere here)."""
    return int(round(temp_c * 9 / 5 + 32))


def _precip_word(category: str) -> str:
    if category == "snow":
        return "snow"
    if category == "thunderstorm":
        return "thunderstorms"
    return "rain"


# Below this rain chance the forecast's precipitation WORDS are not spoken.
# Live 2026-12-11: "heavy drizzle ... with a 48% chance of rain" and "heavy
# rain ... 48%". Open-Meteo's daily code is the single worst hour of the day,
# so one wet hour labels the whole day "heavy rain" while the chance is under
# even odds - spoken together they contradict each other. A phrasing
# threshold, not a setting: the chance itself is always said.
_PRECIP_WORDING_MIN_PROB = 60
_PRECIP_CATEGORIES = ("rain", "snow", "thunderstorm")
_PRECIP_TEXT_RE = re.compile(
    r"rain|shower|drizzle|snow|sleet|flurr|thunder|storm|freezing|wintry|"
    r"\bice\b|hail", re.IGNORECASE)


def _sky_desc(desc, category, prob) -> str:
    """The description to speak beside a `prob`% chance. Under
    _PRECIP_WORDING_MIN_PROB a precipitation description is dropped; from an
    NWS "Partly Sunny then Chance Rain" only the sky part is kept. A missing
    chance contradicts nothing, so the description stays. Never raises."""
    try:
        desc = (desc or "").strip()
        if (not desc or category not in _PRECIP_CATEGORIES or prob is None
                or prob >= _PRECIP_WORDING_MIN_PROB):
            return desc
        parts = [p.strip() for p in re.split(r"\s+then\s+", desc, flags=re.I)]
        keep = [p for p in parts if p and not _PRECIP_TEXT_RE.search(p)]
        return keep[0] if keep else ""
    except Exception:
        return ""


def _day_phrase(day: dict | None) -> str:
    """'partly cloudy, a high of 72 and a low of 55, with a 40% chance of rain'
    — only the parts the forecast actually carries. '' when it carries none."""
    if not day:
        return ""
    bits = []
    desc = _sky_desc(day.get("desc"), day.get("category"), day.get("precip_prob"))
    if desc:
        bits.append(desc)
    hi, lo = day.get("hi_c"), day.get("lo_c")
    if hi is not None and lo is not None:
        bits.append(f"a high of {_f(hi)} and a low of {_f(lo)}")
    elif hi is not None:
        bits.append(f"a high of {_f(hi)}")
    elif lo is not None:
        bits.append(f"a low of {_f(lo)}")
    if not bits:
        return ""
    prob = day.get("precip_prob")
    if prob is not None:
        bits.append(f"with a {prob}% chance of {_precip_word(day.get('category', ''))}")
    return ", ".join(bits)


def _daily_for(dates: list) -> dict:
    """The daily forecast covering `dates`: NWS first; a date NWS does not
    reach (it gives about 7 days) is filled from Open-Meteo."""
    loc = _resolve_location()
    if loc is None:
        return {}
    forecast = _nws_daily(loc)
    if not forecast or any(d not in forecast for d in dates):
        forecast = {**_fetch_open_meteo_daily(_DAILY_FORECAST_DAYS, loc),
                    **forecast}
    return forecast


def _days_line(label: str, dates: list) -> str:
    """The spoken forecast for one or more whole days. Honest when the forecast
    could not be fetched or does not reach that far — never falls back to
    today's conditions, which is the answer to a different question."""
    forecast = _daily_for(dates)
    parts = []
    for d in dates:
        phrase = _day_phrase(forecast.get(d))
        if not phrase:
            return f"I couldn't reach the forecast for {label}, sir."
        parts.append((d, phrase))
    head = label[:1].upper() + label[1:]
    if len(parts) == 1:
        return f"{head}, sir: {parts[0][1]}."
    joined = "; ".join(f"{_weekday_name(d)}, {p}" for d, p in parts)
    return f"{head}, sir — {joined}."


# Worst-first, for naming tonight's conditions by the most significant hour.
_SEVERITY = {"thunderstorm": 6, "snow": 5, "rain": 4, "fog": 3,
             "overcast": 2, "cloudy": 1, "clear": 0}


def _tonight_line() -> str:
    """Tonight (18:00 → 06:00, or now → 06:00 in the small hours) from the
    hourly forecast: the most significant conditions, the overnight low, and
    the highest precipitation chance."""
    window = _tonight_window(_fetch_hourly_forecast())
    if not window:
        return "I couldn't reach tonight's forecast, sir."
    worst = max(window, key=lambda h: (_SEVERITY.get(h.get("category"), -1),
                                       h.get("precip_prob") or 0))
    prob = max((h.get("precip_prob") or 0) for h in window)
    desc = _sky_desc(worst.get("desc"), worst.get("category"), prob)
    bits = [desc] if desc else []
    temps = [h["temp_c"] for h in window if h.get("temp_c") is not None]
    if temps:
        bits.append(f"down to a low of {_f(min(temps))}")
    bits.append(f"with a {prob}% chance of {_precip_word(worst.get('category', ''))}")
    return f"Tonight, sir: {', '.join(bits)}."


def _tonight_window(hourly: list) -> list:
    """The hours of tonight: 18:00 → 06:00, or now → 06:00 in the small hours."""
    now = datetime.now()
    top = now.replace(minute=0, second=0, microsecond=0)
    if now.hour >= 6:
        start = max(top, now.replace(hour=18, minute=0, second=0, microsecond=0))
        end = (now + timedelta(days=1)).replace(hour=6, minute=0, second=0,
                                                microsecond=0)
    else:
        start = top
        end = now.replace(hour=6, minute=0, second=0, microsecond=0)
    return [h for h in hourly if start <= h["dt"] < end]


def _later_window(hourly: list) -> list:
    """The hours left today (from this hour to midnight). Late in the
    evening, with under three hours left, tonight's window instead."""
    now = datetime.now()
    top = now.replace(minute=0, second=0, microsecond=0)
    end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0,
                                            microsecond=0)
    if (end - top) < timedelta(hours=3):
        return _tonight_window(hourly)
    return [h for h in hourly if top <= h["dt"] < end]


def _later_line() -> str:
    """"What's the weather later": the rest of today from the hourly
    forecast - the worst conditions, the temperature range and the rain
    chance, ending with a plain rain yes or no."""
    window = _later_window(_fetch_hourly_forecast())
    if not window:
        return "I couldn't reach the forecast for later today, sir."
    worst = max(window, key=lambda h: (_SEVERITY.get(h.get("category"), -1),
                                       h.get("precip_prob") or 0))
    prob = max((h.get("precip_prob") or 0) for h in window)
    desc = _sky_desc(worst.get("desc"), worst.get("category"), prob)
    bits = [desc] if desc else []
    temps = [h["temp_c"] for h in window if h.get("temp_c") is not None]
    if temps:
        lo, hi = _f(min(temps)), _f(max(temps))
        bits.append(f"between {lo} and {hi}" if lo != hi else f"around {lo}")
    word = _precip_word(worst.get("category", ""))
    wet = prob >= _read_config()["umbrella_prob"]
    verb = "are" if word.endswith("s") else "is"
    rain = (f"{word.capitalize()} {verb} likely" if wet
            else f"No {word} expected")
    head = f"Later today, sir: {', '.join(bits)}." if bits else "Later today, sir."
    return f"{head} {rain}, a {prob}% chance."


def _today_line() -> str:
    """The rest of today in one sentence: "Today's high is 58 and the low 41,
    with a 20% chance of rain." Live 2026-12-11: "what's the weather today"
    gave only the current temperature and sky. After dark, when the forecast
    has only tonight left (NWS), "Tonight's low is 41, ...". The chance comes
    from the remaining hours when the day carries none. Parts the forecast
    lacks are left out; '' when it has nothing for today. Never raises."""
    try:
        now = datetime.now()
        day = (_fetch_daily_forecast() or {}).get(now.date()) or {}
        hi, lo = day.get("hi_c"), day.get("lo_c")
        prob = day.get("precip_prob")
        category = day.get("category", "")
        if prob is None:
            top = now.replace(minute=0, second=0, microsecond=0)
            rest = [h for h in _fetch_hourly_forecast()
                    if h["dt"].date() == now.date() and h["dt"] >= top]
            if rest:
                peak = max(rest, key=lambda h: h.get("precip_prob") or 0)
                prob = peak.get("precip_prob") or 0
                category = peak.get("category", "")
        if hi is not None and lo is not None:
            head = f"Today's high is {_f(hi)} and the low {_f(lo)}"
        elif hi is not None:
            head = f"Today's high is {_f(hi)}"
        elif lo is not None:
            head = (f"Tonight's low is {_f(lo)}" if day.get("night_only")
                    else f"Today's low is {_f(lo)}")
        elif prob is not None:
            return f"Today has a {prob}% chance of {_precip_word(category)}."
        else:
            return ""
        if prob is None:
            return f"{head}."
        return f"{head}, with a {prob}% chance of {_precip_word(category)}."
    except Exception as e:
        print(f"  [weather] today line failed: {e}")
        return ""


_SIR_WORD_RE = re.compile(r"\bsir\b", re.IGNORECASE)
_LEAD_SIR_RE = re.compile(r"^\s*sir,\s*", re.IGNORECASE)
_INNER_SIR_RE = re.compile(r",\s*sir(?=\s*[—\-–.,:;!?])", re.IGNORECASE)


def _drop_repeat_sir(earlier: str, later: str) -> str:
    """The second sentence of a joined answer, minus its own "sir" when the
    first sentence already said it.

    Live 2026-10-28 17:53: "Currently 78 degrees and clear, sir. Sir, the
    temperature drops about 10 degrees by 7 PM — you may want a jacket." The
    alert strings keep their "Sir, ..." because the proactive alert speaks
    them ALONE; only the join drops the repeat. Pure; never raises."""
    try:
        if not later or not _SIR_WORD_RE.search(earlier or ""):
            return later
        m = _LEAD_SIR_RE.match(later)
        if m:
            rest = later[m.end():]
            return (rest[:1].upper() + rest[1:]) if rest else later
        return _INNER_SIR_RE.sub("", later, count=1)
    except Exception:
        return later


def _current_briefing() -> str:
    """What 'what's the weather' has always answered: the ACTUAL current
    conditions (temp + sky), then any notable upcoming change. Before
    2026-06-04 this only reported a change and said "unremarkable" when calm —
    never the real temp. Since 2026-12-11 today's high / low and rain chance
    (_today_line) follow the current reading."""
    current = _current_conditions_line()
    today = _drop_repeat_sir(current, _today_line())
    alert = get_umbrella_alert("today") or get_two_hour_alert()
    alert = _drop_repeat_sir(" ".join(p for p in (current, today) if p), alert)
    parts = [p for p in (current, today, alert) if p]
    if parts:
        return " ".join(parts)
    return "Forecast looks unremarkable for the rest of the day, sir."


def _when_for_this_turn(arg: str):
    """The argument first (the model named the day), then the owner's own words
    for this turn, then 'now'. The argument wins so a two-day question the
    model split into two tokens ('today' and 'tomorrow') gets both answers."""
    today = datetime.now().date()
    said = _resolve_when(current_owner_utterance(), today)
    got = _resolve_when(arg, today)
    # His "later" beats a bare "today" / "now" the model passed (v3.0.36).
    # Only "later": a day he named next to "today" is a two-day question the
    # model split into two tokens, each answered for its own day.
    if got is not None and got[0] == "now" and said is not None \
            and said[0] == "later":
        return said
    return got or said or ("now", None)


# ─── "do I need a jacket" / "should I bring an umbrella" ────────────────
# Live 2026-12-11: "do i need a jacket" (four times) got only "Currently 53
# degrees and clear, sir." - nothing compared the forecast with a jacket or
# umbrella rule, so he never heard a yes or a no. These answer one, with the
# reason, from the forecast for the window asked about (the next 12 hours,
# tonight, or a named day).

_ADVICE_UMBRELLA_RE = re.compile(
    r"\b(?:umbrella|brolly|raincoat|rain\s*(?:jacket|coat|gear|boots))\b", re.I)
_ADVICE_JACKET_RE = re.compile(
    r"\b(?:jacket|coat|hoodie|sweater|sweatshirt|layers?|bundle up)\b", re.I)
_ADVICE_RAIN_NEED_RE = re.compile(
    r"\b(?:need|bring|take|grab|pack)\b.*\brain\b", re.I)
# "is it gonna rain later": a rain yes/no for the next hours. Only used when
# no day is named - a named day's forecast already carries its rain chance.
# The PRESENT tense ("is it raining (outside / right now)") is not a forecast
# question: it keeps the current-conditions answer, the observed sky (review
# 2026-12-11 - the 12-hour chance said "No" while it rained). "Is it raining
# later / tonight" is still the forecast.
_ADVICE_RAIN_QUESTION_RE = re.compile(
    r"\b(?:going to|gonna|will it|does it look like it(?:'s| is)? going to)"
    r"\s+(?:be\s+)?rain(?:ing)?\b"
    r"|\bis it\s+(?:going\s+to\s+be\s+)?rain(?:ing)?\s+"
    r"(?:later|tonight|this (?:afternoon|evening)|in a bit|soon)\b", re.I)
_ADVICE_WINDOW_HOURS = 12
_DEFAULT_JACKET_BELOW_F = 60


def _advice_kind(text: str):
    """'umbrella' / 'jacket' for an advice question, 'rain' for a plain "is it
    going to rain" one, None otherwise. Pure; never raises. Only the weather
    action calls it, so "jacket" in a non-weather sentence never reaches it."""
    try:
        t = " ".join((text or "").split())
        if not t:
            return None
        if _ADVICE_UMBRELLA_RE.search(t) or _ADVICE_RAIN_NEED_RE.search(t):
            return "umbrella"
        if _ADVICE_JACKET_RE.search(t):
            return "jacket"
        if _ADVICE_RAIN_QUESTION_RE.search(t):
            return "rain"
    except Exception:
        pass
    return None


def _advice_for_this_turn(arg: str):
    """The advice kind from the argument first, then the owner's own words for
    this turn (the same order as _when_for_this_turn)."""
    return _advice_kind(arg) or _advice_kind(current_owner_utterance())


def _jacket_below_f() -> int:
    try:
        return int(_config("WEATHER_JACKET_BELOW_F", _DEFAULT_JACKET_BELOW_F))
    except (TypeError, ValueError):
        return _DEFAULT_JACKET_BELOW_F


def _when_word(dt: datetime) -> str:
    """'tonight' for an evening / overnight hour, else 'by 3 PM'."""
    if dt.hour >= 18 or dt.hour < 6:
        return "tonight"
    return f"by {_format_hour(dt.hour)}"


def _advice_hours(when_kind: str) -> list:
    """The hourly samples for the window asked about ('now': the next 12 hours;
    'tonight': tonight). Only hours that carry a temperature or a chance."""
    hourly = _fetch_hourly_forecast()
    if not hourly:
        return []
    if when_kind == "tonight":
        return _tonight_window(hourly)
    if when_kind == "later":
        return _later_window(hourly)
    now = datetime.now()
    start = now.replace(minute=0, second=0, microsecond=0)
    end = start + timedelta(hours=_ADVICE_WINDOW_HOURS)
    return [h for h in hourly if start <= h["dt"] < end]


def _rain_bit(prob, category, *, only=False, peak_dt=None, label="") -> str:
    """'a 70% chance of rain around 3 PM' / 'only a 10% chance of rain
    tomorrow'. '' when there is no chance to quote."""
    if prob is None:
        return ""
    s = f"{'only ' if only else ''}a {prob}% chance of {_precip_word(category)}"
    if peak_dt is not None and prob > 0 and not only:
        s += f" around {_format_hour(peak_dt.hour)}"
    if label:
        s += f" {label}"
    return s


def _advice_line(kind: str, when_kind: str, detail) -> str:
    """Yes / No, sir, with the reason, for a jacket or umbrella question.

    Jacket = yes when the window dips below WEATHER_JACKET_BELOW_F (°F) or its
    rain chance reaches WEATHER_UMBRELLA_PROB_THRESHOLD (a rain jacket).
    Umbrella = yes when the rain chance reaches that threshold. Temperatures
    in °F. With no forecast it says so and never guesses."""
    no_data = "I couldn't reach the forecast, sir."
    threshold = _read_config()["umbrella_prob"]
    if kind == "rain":
        kind = "umbrella"
    label = ""
    lo_f = hi_f = cur_f = None
    lo_dt = peak_dt = None
    prob = None
    category = "rain"

    if when_kind == "days":
        label, dates = detail
        on_label = (label if label in ("tomorrow", "this weekend")
                    else f"on {label}")
        forecast = _daily_for(dates)
        days = [forecast.get(d) for d in dates]
        if not days or any(not d for d in days):
            return f"I couldn't reach the forecast for {label}, sir."
        his = [_f(d["hi_c"]) for d in days if d.get("hi_c") is not None]
        los = [_f(d["lo_c"]) for d in days if d.get("lo_c") is not None]
        hi_f = max(his) if his else None
        lo_f = min(los) if los else None
        probs = [(d.get("precip_prob"), d.get("category", "")) for d in days
                 if d.get("precip_prob") is not None]
        if probs:
            prob, category = max(probs, key=lambda pc: pc[0])
    else:
        hours = _advice_hours(when_kind)
        temps = [h for h in hours if h.get("temp_c") is not None]
        if temps:
            low_h = min(temps, key=lambda h: h["temp_c"])
            lo_f, lo_dt = _f(low_h["temp_c"]), low_h["dt"]
            hi_f = _f(max(h["temp_c"] for h in temps))
            if when_kind == "now":
                cur_f = _f(temps[0]["temp_c"])
        if hours:
            peak = max(hours, key=lambda h: h.get("precip_prob") or 0)
            prob = peak.get("precip_prob") or 0
            category = peak.get("category") or "rain"
            peak_dt = peak["dt"]
        if when_kind == "now":
            obs = _observed_now()
            if obs and obs.get("temp_c") is not None:
                try:
                    cur_f = _f(float(obs["temp_c"]))
                except (TypeError, ValueError):
                    pass
            if not hours:
                # No hourly outlook: today's daily entry still answers.
                day = (_fetch_daily_forecast() or {}).get(datetime.now().date())
                if day:
                    if day.get("hi_c") is not None:
                        hi_f = _f(day["hi_c"])
                    if day.get("lo_c") is not None:
                        lo_f = _f(day["lo_c"])
                    prob = day.get("precip_prob")
                    category = day.get("category") or "rain"
        label = on_label = ("tonight" if when_kind == "tonight" else
                            "for the rest of today" if when_kind == "later"
                            else "")

    wet = prob is not None and prob >= threshold

    if kind == "umbrella":
        if prob is None:
            return no_data if lo_f is None and hi_f is None else (
                f"The forecast gives no rain chance{(' ' + on_label) if on_label else ''}, sir.")
        if wet:
            return f"Yes, sir — {_rain_bit(prob, category, peak_dt=peak_dt, label=on_label)}."
        span = on_label or f"over the next {_ADVICE_WINDOW_HOURS} hours"
        return f"No, sir — {_rain_bit(prob, category, only=True, label=span)}."

    # jacket
    if lo_f is None and prob is None:
        return no_data
    cold = lo_f is not None and lo_f < _jacket_below_f()
    rain = _rain_bit(prob, category, only=not wet, peak_dt=peak_dt if wet else None)
    if when_kind == "days":
        head = label          # "tomorrow", "this weekend", "Friday"
        if hi_f is not None and lo_f is not None:
            temps = f"{head} has a high of {hi_f} and a low of {lo_f}"
        elif lo_f is not None:
            temps = f"{head} gets down to {lo_f}"
        elif hi_f is not None:
            temps = f"{head} has a high of {hi_f}"
        else:
            temps = ""
    elif cold:
        if cur_f is not None and lo_f < cur_f:
            temps = f"it's {cur_f} now and drops to about {lo_f} {_when_word(lo_dt)}"
        elif cur_f is not None:
            temps = f"it's {cur_f} now"
        else:
            temps = f"it gets down to about {lo_f} {_when_word(lo_dt)}"
    elif lo_f is not None and hi_f is not None and lo_f != hi_f:
        temps = f"it stays between {lo_f} and {hi_f}"
    elif lo_f is not None:
        temps = f"it stays around {lo_f}"
    else:
        temps = ""
    if wet and not cold:
        reason = f"{temps}, but there's {rain}" if temps else f"there's {rain}"
    else:
        reason = ", with ".join(p for p in (temps, rain) if p)
    word = "Yes" if (cold or wet) else "No"
    return f"{word}, sir — {reason}."


# ─── action registration ─────────────────────────────────────────────────

def register(actions):
    def weather_briefing(arg: str = "") -> str:
        try:
            kind, detail = _when_for_this_turn(arg)
            advice = _advice_for_this_turn(arg)
            # A plain "is it going to rain" on a named day keeps that day's
            # forecast (it already carries the chance); jacket / umbrella
            # questions are answered yes / no for any window.
            if advice and not (advice == "rain"
                               and kind not in ("now", "later")):
                return _advice_line(advice, kind, detail)
            if kind == "tonight":
                return _tonight_line()
            if kind == "later":
                return _later_line()
            if kind == "days":
                label, dates = detail
                return _days_line(label, dates)
            return _current_briefing()
        except Exception as e:
            return f"weather briefing failed: {e}"

    actions["weather_briefing"] = weather_briefing
    actions["weather_forecast"] = weather_briefing

    cfg = _read_config()
    if not cfg["enabled"]:
        print("  [weather] WEATHER_BRIEFING_ENABLED is False — watcher disabled")
        return
    if not cfg["proactive"]:
        print("  [weather] proactive watcher disabled (WEATHER_BRIEFING_PROACTIVE=False)")
        return
    t = threading.Thread(target=_watch_loop, daemon=True)
    t.start()
    print(
        f"  [weather] proactive watcher armed "
        f"(poll {cfg['poll_minutes']} min, lookahead {cfg['lookahead_h']} h)"
    )


# ─── manual smoke test ───────────────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover - manual smoke entry; run by hand, not under unittest
    print("umbrella (today):   ", get_umbrella_alert("today"))
    print("umbrella (tomorrow):", get_umbrella_alert("tomorrow"))
    print("two-hour alert:     ", get_two_hour_alert())
