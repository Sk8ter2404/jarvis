"""
briefing_sources.py — centralised data sources for the morning_briefing and
daily_briefing skills, with a fallback chain so a single dead service can't
silently degrade the briefing into the "wttr fetch failed / outlook query
failed" no-op that was showing up in nearly every session log.

Weather chain (get_weather_data):
  1. US National Weather Service (api.weather.gov): the latest reading from
     the nearest observation station (2026-12-11, the owner: "use whatever
     Apple uses ... as long as it's pretty accurate"; Apple's WeatherKit needs
     a paid developer account). 404s outside the US, so the rest stay live.
  2. Open-Meteo (free, no API key)
  3. wttr.in (?format=j1; pinned to the home location when one is set,
     otherwise geolocated by IP)
  4. weather_cache.json (last-known good value, written on every success)
  The location for every layer is _resolve_location(): HOME_LAT / HOME_LON
  (legacy OPEN_METEO_LAT / OPEN_METEO_LON) from core/config.py, overridable in
  data/user_settings.json, win; only without them does the 30-day IP geo
  cache (ipapi.co) stand in. nws_hourly() / nws_daily() give the NWS
  gridpoint forecasts to skills/weather_briefing.py and the HUD.

Calendar chain (get_first_meeting_data):
  1. Outlook COM (pythoncom + win32com.client)
  2. Microsoft Graph REST (best-effort; requires a token file produced by an
     external OAuth flow — when not configured, this layer silently skips.
     NOTE: the spec referenced the mcp_claude_ai_Microsoft_365 MCP tool. MCP
     tools are exposed to Claude Code / claude.ai, not to runtime Python, so
     they cannot be invoked from this file. This layer is therefore a stub
     that consults microsoft_graph_token.json if the user has configured one.)
  3. Google Calendar (secret-address ICS URL via
     bobert_companion.GOOGLE_CALENDAR_ICS_URL; standard library only)

Both getters return a dict with a 'source' field naming the layer that
succeeded, or None if every layer failed. Formatting is left to callers so
morning_briefing's "18 degrees and overcast in your area" and
daily_briefing's "outside temperature is 14 degrees and overcast" wording
can each stay intact.
"""
from __future__ import annotations

import datetime
import importlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_PROJECT_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WEATHER_CACHE_FILE = os.path.join(_PROJECT_DIR, "weather_cache.json")
_GEO_CACHE_FILE     = os.path.join(_PROJECT_DIR, "geo_cache.json")
_GRAPH_TOKEN_FILE   = os.path.join(_PROJECT_DIR, "microsoft_graph_token.json")

_WTTR_URL          = "https://wttr.in/?format=j1"
_WTTR_TIMEOUT      = 6.0
_OPEN_METEO_URL    = "https://api.open-meteo.com/v1/forecast"
_OPEN_METEO_TIMEOUT = 6.0
_IPAPI_URL         = "https://ipapi.co/json/"
_IPAPI_TIMEOUT     = 4.0
_ICS_TIMEOUT       = 6.0
_GRAPH_TIMEOUT     = 6.0

_GEO_CACHE_MAX_AGE_SECONDS = 30 * 24 * 3600   # 30 days
_WEATHER_CACHE_USABLE_MAX  = 12 * 3600        # don't quote a >12h-old reading

_cache_lock = threading.Lock()


# ─── config helpers ──────────────────────────────────────────────────────

def _config(name: str, default):
    """A setting from the ALREADY-LOADED monolith, else from core/config.py.

    Never imports bobert_companion: in a process without it (the unified HUD
    subprocess reads weather through this module) that import runs the
    monolith's boot, whose singleton lock raises SystemExit - a BaseException
    no `except Exception` here would catch (2026-12-11)."""
    bc = sys.modules.get("bobert_companion")
    if bc is not None:
        return getattr(bc, name, default)
    try:
        cfg = importlib.import_module("core.config")
    except Exception:
        return default
    return getattr(cfg, name, default)


from core.atomic_io import _atomic_write_json_plain as _atomic_write_json  # noqa: E402


def _safe_load_json(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ─── weather: wttr.in ────────────────────────────────────────────────────

# Coordinates sent to a third-party weather service are rounded to this many
# decimals (about 1 km) - plenty for a forecast, and never the house itself
# (review 2026-12-11: 4 decimals is about 11 m).
_OUTBOUND_COORD_DECIMALS = 2


def _outbound_pair(lat: float, lon: float) -> str:
    """'lat,lon' rounded to _OUTBOUND_COORD_DECIMALS, as sent to a third-party
    weather service (and used as its cache key)."""
    d = _OUTBOUND_COORD_DECIMALS
    return f"{round(float(lat), d):.{d}f},{round(float(lon), d):.{d}f}"


def wttr_url() -> str:
    """wttr.in for the configured home (never the IP guess when one is set),
    its coordinates rounded (_outbound_pair)."""
    home = _configured_home()
    if home is None:
        return _WTTR_URL
    return f"https://wttr.in/{_outbound_pair(*home)}?format=j1"


def _weather_from_wttr() -> dict | None:
    req = urllib.request.Request(wttr_url(), headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=_WTTR_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    current = data["current_condition"][0]
    temp_c = int(float(current.get("temp_C", "0")))
    desc = (current.get("weatherDesc", [{}])[0].get("value", "") or "").strip().lower()
    return {"temp_c": temp_c, "desc": desc}


# ─── weather: Open-Meteo ─────────────────────────────────────────────────

# WMO weather codes → short human descriptions
_OPEN_METEO_DESCRIPTIONS = {
    0:  "clear",
    1:  "mainly clear",
    2:  "partly cloudy",
    3:  "overcast",
    45: "foggy",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}


def _configured_home() -> tuple[float, float] | None:
    """(lat, lon) from HOME_LAT / HOME_LON, then the legacy OPEN_METEO_LAT /
    OPEN_METEO_LON, or None. A pair that is not numeric or out of range is
    skipped. Never touches the network or the geo cache."""
    for lat_key, lon_key in (("HOME_LAT", "HOME_LON"),
                             ("OPEN_METEO_LAT", "OPEN_METEO_LON")):
        lat = _config(lat_key, None)
        lon = _config(lon_key, None)
        if lat is None or lon is None or isinstance(lat, bool) or isinstance(lon, bool):
            continue
        try:
            flat, flon = float(lat), float(lon)
        except (TypeError, ValueError):
            continue
        if -90.0 <= flat <= 90.0 and -180.0 <= flon <= 180.0:
            return flat, flon
    return None


def _resolve_location() -> tuple[float, float] | None:
    """Return (lat, lon) from the configured home, cached geo, or a fresh
    ipapi lookup — in that order. Caches successful IP-based lookups for 30
    days. A configured home returns before the geo cache is read or written,
    so an IP guess can never replace it."""
    home = _configured_home()
    if home is not None:
        return home

    # Try a cached geolocation first to avoid hammering ipapi
    cached = _safe_load_json(_GEO_CACHE_FILE)
    if cached and (time.time() - cached.get("ts", 0.0)) < _GEO_CACHE_MAX_AGE_SECONDS:
        try:
            return float(cached["lat"]), float(cached["lon"])
        except (KeyError, TypeError, ValueError):
            pass

    # Fall back to a fresh ipapi lookup
    try:
        req = urllib.request.Request(_IPAPI_URL, headers={"User-Agent": "jarvis/1.0"})
        with urllib.request.urlopen(req, timeout=_IPAPI_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        flat = float(payload["latitude"])
        flon = float(payload["longitude"])
    except Exception as e:
        print(f"  [briefing-src] ipapi geolocation failed: {e}")
        # Fall back to a stale cached value if we have one
        if cached:
            try:
                return float(cached["lat"]), float(cached["lon"])
            except (KeyError, TypeError, ValueError):
                pass
        return None

    try:
        with _cache_lock:
            _atomic_write_json(_GEO_CACHE_FILE, {"lat": flat, "lon": flon, "ts": time.time()})
    except Exception:
        pass
    return flat, flon


def _weather_from_open_meteo() -> dict | None:
    loc = _resolve_location()
    if loc is None:
        return None
    lat, lon = loc
    qs = urllib.parse.urlencode({
        "latitude":  f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "current":   "temperature_2m,weather_code",
        "timezone":  "auto",
    })
    url = f"{_OPEN_METEO_URL}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "jarvis/1.0"})
    with urllib.request.urlopen(req, timeout=_OPEN_METEO_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    current = data.get("current") or {}
    if "temperature_2m" not in current:
        return None
    temp_c = int(round(float(current["temperature_2m"])))
    code = int(current.get("weather_code", -1))
    desc = _OPEN_METEO_DESCRIPTIONS.get(code, "")
    return {"temp_c": temp_c, "desc": desc}


# ─── weather: US National Weather Service (api.weather.gov) ─────────────
# /points/{lat},{lon} names the forecast + hourly-forecast URLs and the
# observation-station list for a spot (cached on disk 30 days: it never
# changes for a fixed home). Current conditions are the latest reading of the
# nearest station that has one; forecasts are the gridpoint periods. Readings
# are kept in memory (observation 10 min, forecasts 30 min).

_NWS_BASE    = "https://api.weather.gov"
_NWS_TIMEOUT = 6.0
# App name only. NWS asks clients for contact details in the User-Agent, but
# this repo is public: never put an email, URL or user name here.
_NWS_HEADERS = {"User-Agent": "JARVIS-weather/1.0",
                "Accept": "application/geo+json"}
_NWS_POINTS_CACHE_FILE      = os.path.join(_PROJECT_DIR, "nws_points_cache.json")
_NWS_POINTS_MAX_AGE_SECONDS = 30 * 24 * 3600
_NWS_OBS_TTL_SECONDS        = 10 * 60
_NWS_FORECAST_TTL_SECONDS   = 30 * 60
_NWS_OBS_MAX_AGE_SECONDS    = 2 * 3600     # an older station reading is skipped
_NWS_MAX_STATIONS           = 3

_nws_mem: dict = {}          # (kind, "lat,lon") -> (ts, value)
_nws_mem_lock = threading.Lock()
# Review 2026-12-11: a hung api.weather.gov cost up to ~30 s per turn (points,
# stations, 3 station readings at 6 s each) before Open-Meteo was tried, and
# every caller paid the points timeout again. A failure is remembered per
# (kind, place) for _NWS_FAIL_TTL_SECONDS and returns empty at once, and one
# observation lookup spends at most _NWS_OBS_BUDGET_S in total.
_NWS_FAIL_TTL_SECONDS = 5 * 60
_NWS_OBS_BUDGET_S     = 8.0
_nws_failed: dict = {}       # (kind, "lat,lon") -> monotonic time of failure


def _nws_get(url: str, timeout: float | None = None):
    req = urllib.request.Request(url, headers=dict(_NWS_HEADERS))
    t = _NWS_TIMEOUT if timeout is None else max(0.5, float(timeout))
    with urllib.request.urlopen(req, timeout=t) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _nws_key(lat: float, lon: float) -> str:
    """The place as sent to NWS and as the cache key: rounded
    (_outbound_pair)."""
    return _outbound_pair(lat, lon)


def _nws_recently_failed(kind: str, key: str) -> bool:
    with _nws_mem_lock:
        at = _nws_failed.get((kind, key))
    return at is not None and (time.monotonic() - at) < _NWS_FAIL_TTL_SECONDS


def _nws_note_failure(kind: str, key: str) -> None:
    with _nws_mem_lock:
        _nws_failed[(kind, key)] = time.monotonic()


def _nws_points(lat: float, lon: float) -> dict | None:
    """{'forecast', 'forecastHourly', 'observationStations'} URLs for the
    spot, or None (a 404 outside the US, a network error, a bad body)."""
    key = _nws_key(lat, lon)
    names = ("forecast", "forecastHourly", "observationStations")
    with _cache_lock:
        cache = _safe_load_json(_NWS_POINTS_CACHE_FILE)
    if not isinstance(cache, dict):
        cache = {}
    hit = cache.get(key)
    if isinstance(hit, dict):
        try:
            fresh = (time.time() - float(hit.get("ts", 0.0))) < _NWS_POINTS_MAX_AGE_SECONDS
        except (TypeError, ValueError):
            fresh = False
        if fresh and all(isinstance(hit.get(n), str) and hit.get(n) for n in names):
            return {n: hit[n] for n in names}
    if _nws_recently_failed("points", key):
        return None
    try:
        data = _nws_get(f"{_NWS_BASE}/points/{key}")
    except Exception as e:
        print(f"  [briefing-src] nws points lookup failed: {e}")
        _nws_note_failure("points", key)
        return None
    props = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(props, dict):
        _nws_note_failure("points", key)
        return None
    urls = {n: props.get(n) for n in names}
    if not all(isinstance(u, str) and u.startswith(_NWS_BASE) for u in urls.values()):
        _nws_note_failure("points", key)
        return None
    cache[key] = {**urls, "ts": time.time()}
    try:
        with _cache_lock:
            _atomic_write_json(_NWS_POINTS_CACHE_FILE, cache)
    except Exception:
        pass
    return urls


def _nws_cached(kind: str, loc: tuple, ttl: float, fetch):
    """fetch() at most once per `ttl` seconds per place; empties not kept.
    An empty or raising fetch is remembered for _NWS_FAIL_TTL_SECONDS, and
    inside that window this returns None at once (the exception is still
    raised the first time)."""
    place = _nws_key(*loc)
    key = (kind, place)
    now = time.time()
    with _nws_mem_lock:
        hit = _nws_mem.get(key)
    if hit and (now - hit[0]) < ttl:
        return hit[1]
    if _nws_recently_failed(kind, place):
        return None
    try:
        val = fetch()
    except Exception:
        _nws_note_failure(kind, place)
        raise
    if val:
        with _nws_mem_lock:
            _nws_mem[key] = (now, val)
    else:
        _nws_note_failure(kind, place)
    return val


def _parse_nws_time(raw) -> datetime.datetime | None:
    """NWS ISO time (with a UTC offset) -> naive LOCAL datetime, the shape the
    weather code compares with datetime.now(). None when unparseable."""
    try:
        dt = datetime.datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        return dt
    return dt.astimezone().replace(tzinfo=None)


def _nws_observation(lat: float, lon: float) -> dict | None:
    # One budget for the whole lookup (points + stations + readings).
    deadline = time.monotonic() + _NWS_OBS_BUDGET_S

    def _left() -> float:
        return deadline - time.monotonic()

    pts = _nws_points(lat, lon)
    if not pts or _left() <= 0:
        return None
    stations = _nws_get(pts["observationStations"],
                        timeout=min(_NWS_TIMEOUT, _left()))
    ids = []
    for feat in (stations.get("features") if isinstance(stations, dict) else None) or []:
        sid = ((feat or {}).get("properties") or {}).get("stationIdentifier")
        if isinstance(sid, str) and sid:
            ids.append(sid)
    # NWS lists the stations nearest first.
    for sid in ids[:_NWS_MAX_STATIONS]:
        if _left() <= 0:
            print("  [briefing-src] nws observation out of time; "
                  "no more stations tried")
            break
        try:
            obs = _nws_get(f"{_NWS_BASE}/stations/"
                           f"{urllib.parse.quote(sid)}/observations/latest",
                           timeout=min(_NWS_TIMEOUT, _left()))
        except Exception as e:
            print(f"  [briefing-src] nws station reading failed: {e}")
            continue
        props = (obs.get("properties") if isinstance(obs, dict) else None) or {}
        temp = props.get("temperature") or {}
        val = temp.get("value") if isinstance(temp, dict) else None
        if val is None:
            continue                    # station not reporting temperature
        try:
            temp_c = float(val)
        except (TypeError, ValueError):
            continue
        if str(temp.get("unitCode", "")).endswith("degF"):
            temp_c = (temp_c - 32) * 5 / 9
        try:
            stamp = datetime.datetime.fromisoformat(str(props.get("timestamp")))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=datetime.timezone.utc)
            age = (datetime.datetime.now(datetime.timezone.utc) - stamp).total_seconds()
        except (TypeError, ValueError):
            continue
        if age > _NWS_OBS_MAX_AGE_SECONDS:
            continue                    # stale reading: try the next station
        desc = (props.get("textDescription") or "").strip().lower()
        return {"temp_c": round(temp_c, 1),
                "temp_f": int(round(temp_c * 9 / 5 + 32)),
                "desc": desc}
    return None


def _weather_from_nws() -> dict | None:
    loc = _resolve_location()
    if loc is None:
        return None
    val = _nws_cached("obs", loc, _NWS_OBS_TTL_SECONDS,
                      lambda: _nws_observation(*loc))
    return dict(val) if val else None


# NWS shortForecast text -> the weather categories skills/weather_briefing.py
# uses for WMO codes. Most severe first: "Partly Sunny then Chance Rain" is rain.
_NWS_CATEGORY_RULES = (
    (re.compile(r"thunder|t-storm", re.I), "thunderstorm"),
    (re.compile(r"snow|sleet|flurr|blizzard|wintry|freezing|\bice\b", re.I), "snow"),
    (re.compile(r"rain|shower|drizzle", re.I), "rain"),
    (re.compile(r"fog|haze|smoke|mist", re.I), "fog"),
    (re.compile(r"(?:partly|mostly)\s+(?:cloudy|sunny|clear)", re.I), "cloudy"),
    (re.compile(r"cloudy|overcast", re.I), "overcast"),
    (re.compile(r"sunny|clear|fair", re.I), "clear"),
)


def nws_category(text: str) -> str:
    for rx, cat in _NWS_CATEGORY_RULES:
        if rx.search(text or ""):
            return cat
    return "unknown"


def _nws_periods(url: str) -> list:
    data = _nws_get(url)
    props = (data.get("properties") if isinstance(data, dict) else None) or {}
    periods = props.get("periods") or []
    return [p for p in periods if isinstance(p, dict)]


def _period_temp_c(period: dict) -> float | None:
    try:
        t = float(period.get("temperature"))
    except (TypeError, ValueError):
        return None
    if str(period.get("temperatureUnit", "F")).upper() == "C":
        return t
    return (t - 32) * 5 / 9


def _period_pop(period: dict) -> int | None:
    """probabilityOfPrecipitation as an int, None when NWS gives none."""
    pop = period.get("probabilityOfPrecipitation")
    val = pop.get("value") if isinstance(pop, dict) else None
    try:
        return None if val is None else int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _location_or(loc):
    if loc is not None:
        try:
            return float(loc[0]), float(loc[1])
        except (TypeError, ValueError, IndexError):
            return None
    return _resolve_location()


def _nws_hourly_fetch(lat: float, lon: float) -> list:
    pts = _nws_points(lat, lon)
    if not pts:
        return []
    out = []
    for p in _nws_periods(pts["forecastHourly"]):
        dt = _parse_nws_time(p.get("startTime"))
        if dt is None:
            continue
        short = (p.get("shortForecast") or "").strip()
        pop = _period_pop(p)
        out.append({
            "dt":           dt,
            "hour_local":   dt.hour,
            "temp_c":       _period_temp_c(p),
            # 0 for a missing hourly chance, as the Open-Meteo hourly parse does:
            # the hourly callers compare it with >=.
            "precip_prob":  0 if pop is None else pop,
            "precip_mm":    0.0,
            "weather_code": -1,
            "desc":         short.lower(),
            "category":     nws_category(short),
        })
    return out


def nws_hourly(loc=None) -> list:
    """NWS hourly forecast in skills/weather_briefing's hourly shape ({dt
    (naive local), hour_local, temp_c, precip_prob, precip_mm, weather_code,
    desc, category}), or [] on any failure (outside the US, offline)."""
    loc = _location_or(loc)
    if loc is None:
        return []
    try:
        val = _nws_cached("hourly", loc, _NWS_FORECAST_TTL_SECONDS,
                          lambda: _nws_hourly_fetch(*loc))
    except Exception as e:
        print(f"  [briefing-src] nws hourly forecast failed: {e}")
        return []
    return list(val or [])


def _nws_daily_fetch(lat: float, lon: float) -> dict:
    pts = _nws_points(lat, lon)
    if not pts:
        return {}
    periods = _nws_periods(pts["forecast"])
    out: dict = {}
    i = 0
    while i < len(periods):
        p = periods[i]
        start = _parse_nws_time(p.get("startTime"))
        if start is None:
            i += 1
            continue
        d = start.date()
        day = night = None
        if p.get("isDaytime"):
            day = p
            nxt = periods[i + 1] if i + 1 < len(periods) else None
            if nxt is not None and not nxt.get("isDaytime"):
                night = nxt
                i += 1
        else:
            night = p          # a leading "Tonight": today's day part is over
        i += 1
        if d in out:
            continue
        pops = [x for x in (_period_pop(day) if day else None,
                            _period_pop(night) if night else None) if x is not None]
        short = ((day or night).get("shortForecast") or "").strip()
        out[d] = {
            "date":         d,
            "hi_c":         _period_temp_c(day) if day else None,
            "lo_c":         _period_temp_c(night) if night else None,
            "precip_prob":  max(pops) if pops else None,
            "weather_code": -1,
            "desc":         short.lower(),
            "category":     nws_category(short),
            "night_only":   day is None,
        }
    return out


def nws_daily(loc=None) -> dict:
    """NWS 7-day forecast as {local date: {date, hi_c, lo_c, precip_prob,
    weather_code, desc, category, night_only}} (the shape of
    skills/weather_briefing._fetch_daily_forecast), or {} on any failure.
    hi from the daytime period, lo from the night after it, precip_prob the
    larger of the two (None when NWS gives neither, never 0). After dark the
    first entry is today's night only (hi None, night_only True)."""
    loc = _location_or(loc)
    if loc is None:
        return {}
    try:
        val = _nws_cached("daily", loc, _NWS_FORECAST_TTL_SECONDS,
                          lambda: _nws_daily_fetch(*loc))
    except Exception as e:
        print(f"  [briefing-src] nws daily forecast failed: {e}")
        return {}
    return dict(val or {})


# ─── weather: cache fallback ─────────────────────────────────────────────

def _save_weather_cache(data: dict) -> None:
    payload = {
        "temp_c": data.get("temp_c"),
        "desc":   data.get("desc", ""),
        "source": data.get("source", ""),
        "ts":     time.time(),
    }
    try:
        with _cache_lock:
            _atomic_write_json(_WEATHER_CACHE_FILE, payload)
    except Exception as e:
        print(f"  [briefing-src] weather cache write failed: {e}")


def _weather_from_cache() -> dict | None:
    payload = _safe_load_json(_WEATHER_CACHE_FILE)
    if not payload or "temp_c" not in payload:
        return None
    # If the cache is fresher than _WEATHER_CACHE_USABLE_MAX, just hand it back
    # silently. If it's older, still return it but mark it stale so callers can
    # caveat the report if they want to.
    age = time.time() - float(payload.get("ts", 0.0))
    return {
        "temp_c":      payload["temp_c"],
        "desc":        payload.get("desc", "") or "",
        "stale":       age > _WEATHER_CACHE_USABLE_MAX,
        "cached_age_s": age,
    }


# ─── weather: public chain entry point ───────────────────────────────────

def get_weather_data() -> dict | None:
    """Try each weather source in order. Returns {temp_c, desc, source[,
    temp_f][, stale]} or None if every layer failed. NWS (the nearest station's
    real reading) first; wttr last because without a configured home it is the
    IP guess."""
    chain = [
        ("nws",        _weather_from_nws),
        ("open-meteo", _weather_from_open_meteo),
        ("wttr",       _weather_from_wttr),
    ]
    for label, fn in chain:
        try:
            data = fn()
        except Exception as e:
            print(f"  [briefing-src] {label} fetch failed: {e}")
            continue
        if data:
            data["source"] = label
            _save_weather_cache(data)
            return data

    cached = _weather_from_cache()
    if cached:
        cached["source"] = "cache"
        return cached
    return None


# ─── calendar: Outlook COM ───────────────────────────────────────────────

def _meeting_window(when: str) -> tuple[datetime.datetime, datetime.datetime]:
    """Return (start, end) datetime window for 'today' or 'tomorrow'."""
    now = datetime.datetime.now()
    if when == "tomorrow":
        d = (now + datetime.timedelta(days=1)).date()
        return (
            datetime.datetime.combine(d, datetime.time(0, 0)),
            datetime.datetime.combine(d, datetime.time(23, 59, 59)),
        )
    # default: today, from now → end of day
    return now, now.replace(hour=23, minute=59, second=59, microsecond=0)


def _meeting_from_outlook(when: str) -> dict | None:
    try:
        import pythoncom                  # type: ignore
        import win32com.client            # type: ignore
    except Exception:
        return None

    try:
        pythoncom.CoInitialize()
    except Exception:
        pass

    try:
        outlook = win32com.client.Dispatch("Outlook.Application")
        namespace = outlook.GetNamespace("MAPI")
        calendar = namespace.GetDefaultFolder(9)   # 9 == olFolderCalendar
        items = calendar.Items
        items.IncludeRecurrences = True
        items.Sort("[Start]")

        start_dt, end_dt = _meeting_window(when)
        fmt = "%m/%d/%Y %I:%M %p"
        restriction = (
            f"[Start] >= '{start_dt.strftime(fmt)}' AND "
            f"[Start] <= '{end_dt.strftime(fmt)}'"
        )
        try:
            window_items = items.Restrict(restriction)
        except Exception:
            window_items = items

        for appt in window_items:
            try:
                start = appt.Start
                if hasattr(start, "Format"):
                    s_dt = datetime.datetime(
                        start.year, start.month, start.day,
                        start.hour, start.minute,
                    )
                else:
                    s_dt = start
                if s_dt < start_dt or s_dt > end_dt:
                    continue
                subject = (getattr(appt, "Subject", "") or "").strip()
                organizer = (getattr(appt, "Organizer", "") or "").strip()
                return {
                    "start":     s_dt,
                    "subject":   subject,
                    "organizer": organizer,
                }
            except Exception:
                continue
        return None
    except Exception as e:
        print(f"  [briefing-src] outlook query failed: {e}")
        return None
    finally:
        try:
            pythoncom.CoUninitialize()  # type: ignore
        except Exception:
            pass


# ─── calendar: Microsoft Graph (best-effort, token-file based) ───────────

def _meeting_from_graph(when: str) -> dict | None:
    """Use Microsoft Graph's /me/calendarView endpoint if the user has a
    valid bearer token cached in microsoft_graph_token.json. The MCP tool
    referenced in the original spec (mcp_claude_ai_Microsoft_365) is a
    Claude Code tool and cannot be invoked from runtime Python, so this is
    the closest direct-API equivalent.

    Expected token-file shape:
      {"access_token": "...", "expires_at": <epoch>}
    """
    payload = _safe_load_json(_GRAPH_TOKEN_FILE)
    if not payload or not payload.get("access_token"):
        return None
    if payload.get("expires_at") and float(payload["expires_at"]) < time.time():
        # Token expired — refresh flow is out of scope here; skip silently.
        return None

    start_dt, end_dt = _meeting_window(when)
    # Window is local-naive but the Prefer header pins Graph to UTC, so
    # convert local -> UTC before sending or the window skews by the offset.
    start_utc = start_dt.astimezone(datetime.timezone.utc)
    end_utc = end_dt.astimezone(datetime.timezone.utc)
    qs = urllib.parse.urlencode({
        "startDateTime": start_utc.isoformat(),
        "endDateTime":   end_utc.isoformat(),
        "$orderby":      "start/dateTime",
        "$top":          "1",
        "$select":       "subject,start,organizer",
    })
    url = f"https://graph.microsoft.com/v1.0/me/calendarView?{qs}"
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {payload['access_token']}",
        "Accept":        "application/json",
        "Prefer":        'outlook.timezone="UTC"',
    })
    try:
        with urllib.request.urlopen(req, timeout=_GRAPH_TIMEOUT) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"  [briefing-src] graph http {e.code}: {e.reason}")
        return None
    except Exception as e:
        print(f"  [briefing-src] graph query failed: {e}")
        return None

    events = body.get("value") or []
    if not events:
        return None
    evt = events[0]
    try:
        start_iso = evt["start"]["dateTime"]
        # Graph returns naive ISO; treat as UTC and convert to local
        s_dt_utc = datetime.datetime.fromisoformat(start_iso.replace("Z", ""))
        s_dt_local = s_dt_utc.replace(tzinfo=datetime.timezone.utc).astimezone(None).replace(tzinfo=None)
    except Exception:
        return None
    organizer = ""
    try:
        organizer = (evt["organizer"]["emailAddress"].get("name") or "").strip()
    except Exception:
        pass
    return {
        "start":     s_dt_local,
        "subject":   (evt.get("subject") or "").strip(),
        "organizer": organizer,
    }


# ─── calendar: Google Calendar ICS (public secret-address URL) ───────────

_ICS_VEVENT_RE  = re.compile(r"BEGIN:VEVENT(.+?)END:VEVENT", re.DOTALL)
_ICS_DTSTART_RE = re.compile(r"^DTSTART(?:;[^:]*)?:(.+)$", re.MULTILINE)
_ICS_SUMMARY_RE = re.compile(r"^SUMMARY:(.+)$", re.MULTILINE)
_ICS_ORG_RE     = re.compile(r"^ORGANIZER(?:;[^:]*CN=([^;:]+))?", re.MULTILINE)


def _parse_ics_dtstart(raw: str) -> datetime.datetime | None:
    """Parse an ICS DTSTART value into a naive local datetime."""
    raw = raw.strip()
    # All-day events use YYYYMMDD; we treat them as midnight local.
    if re.fullmatch(r"\d{8}", raw):
        return datetime.datetime.strptime(raw, "%Y%m%d")
    # UTC: YYYYMMDDTHHMMSSZ
    if raw.endswith("Z"):
        try:
            dt = datetime.datetime.strptime(raw, "%Y%m%dT%H%M%SZ")
            return dt.replace(tzinfo=datetime.timezone.utc).astimezone(None).replace(tzinfo=None)
        except ValueError:
            return None
    # Local: YYYYMMDDTHHMMSS
    try:
        return datetime.datetime.strptime(raw, "%Y%m%dT%H%M%S")
    except ValueError:
        return None


def _meeting_from_google_ics(when: str) -> dict | None:
    url = (_config("GOOGLE_CALENDAR_ICS_URL", "") or "").strip()
    if not url:
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "jarvis/1.0"})
        with urllib.request.urlopen(req, timeout=_ICS_TIMEOUT) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  [briefing-src] google-ics fetch failed: {e}")
        return None

    # ICS line-unfolding: continuation lines start with a space or tab.
    text = re.sub(r"\r?\n[ \t]", "", text)

    start_dt, end_dt = _meeting_window(when)
    best: dict | None = None
    for m in _ICS_VEVENT_RE.finditer(text):
        block = m.group(1)
        ds_m = _ICS_DTSTART_RE.search(block)
        if not ds_m:
            continue
        s_dt = _parse_ics_dtstart(ds_m.group(1))
        if s_dt is None or s_dt < start_dt or s_dt > end_dt:
            continue
        subj_m = _ICS_SUMMARY_RE.search(block)
        org_m  = _ICS_ORG_RE.search(block)
        candidate = {
            "start":     s_dt,
            "subject":   (subj_m.group(1).strip() if subj_m else ""),
            "organizer": (org_m.group(1).strip() if (org_m and org_m.group(1)) else ""),
        }
        if best is None or candidate["start"] < best["start"]:
            best = candidate
    return best


# ─── calendar: public chain entry point ──────────────────────────────────

def get_first_meeting_data(when: str = "today") -> dict | None:
    """Try each calendar source in order. Returns {start, subject, organizer,
    source} or None if every layer failed or no events were found.

    ``when`` is 'today' (now → end-of-day) or 'tomorrow'.
    """
    chain = [
        ("outlook",   _meeting_from_outlook),
        ("graph",     _meeting_from_graph),
        ("google-ics", _meeting_from_google_ics),
    ]
    for label, fn in chain:
        try:
            data = fn(when)
        except Exception as e:
            print(f"  [briefing-src] {label} lookup raised: {e}")
            continue
        if data:
            data["source"] = label
            return data
    return None


# ─── manual smoke test ───────────────────────────────────────────────────

if __name__ == "__main__":  # pragma: no cover - manual smoke entry; run by hand, not under unittest
    print("weather:", json.dumps(get_weather_data(), default=str, indent=2))
    print("meeting (today):", json.dumps(get_first_meeting_data("today"), default=str, indent=2))
    print("meeting (tomorrow):", json.dumps(get_first_meeting_data("tomorrow"), default=str, indent=2))
