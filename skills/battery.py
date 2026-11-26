"""battery skill - this PC's own battery, its charger, and the power knobs.

The owner's ask (v3.0.28): give JARVIS the battery - "make him say cool
things like the real JARVIS did, like 'this power source may not suffice' if
it's a lower-end charger" - and full battery control.

READS (cheap; the monitor polls them every BATTERY_POLL_S):
  * CallNtPowerInformation(SystemBatteryState) - AC online, charging,
    discharging, remaining / full-charge capacity in mWh, the signed rate in
    mW, Windows' own time estimate - and GetSystemPowerStatus (percent, the
    battery-saver flag). In-process ctypes: no PowerShell or WMI process per
    poll.
  * The design capacity, maker and chemistry come from `powercfg
    /batteryreport /xml` into a temp file (read-only, ~1-2 s), cached a day.
    Its cycle count is 0 on the measured laptop, which means UNKNOWN there,
    so a cycle count is only ever said when it is above zero.
  * The Dell charge settings (PrimaryBattChargeCfg, CustomChargeStart /
    Stop and their live bounds, whether a BIOS password is set) are readable
    unelevated through root\\dcim\\sysman: one fixed read-only PowerShell
    Get-CimInstance, on demand only, cached for CHARGE_CACHE_S.

WHAT A CHARGER CAN AND CANNOT TELL US. The adapter's wattage is not readable
(the USB-C connector manager's power data is a device power-state blob, not
the negotiated contract). So adequacy is INFERRED from what the battery does:
  * on AC but still discharging, sustained BATTERY_CHARGER_CHECK_S = the
    adapter cannot cover the load: "this power source may not suffice";
  * on AC and charging, but slowly while far from full = a slow charger;
  * on AC, neither charging nor discharging = the firmware is HOLDING (an
    Adaptive or Custom charge limit) - not a bad charger. Below 50 percent
    (the lowest custom start the BIOS allows) a hold is more likely an
    adapter that only covers the load, and is worded as such ("stalled").
A measured example: a 140 W USB-C charger negotiates only about 85 W on a
mobile workstation without USB-PD EPR, while its 240 W barrel adapter is the
full-power one. Lines therefore suggest "the full-power adapter" generically.

CONTROL (user-level unless noted; faked in every test):
  * power_mode: efficiency / balanced / performance / undo. The Windows
    power-mode slider (an overlay scheme) only takes effect on the Balanced
    base plan - on High performance the overlay is set but not effective -
    so efficiency and balanced move the base plan to Balanced first, and
    performance selects High performance. JARVIS itself switches to High
    performance at boot (bobert_companion._activate_high_performance_plan)
    and restores the owner's plan at shutdown; once the owner picks a mode
    here, that choice is pinned (data/battery_power.json) so neither the
    boot switch nor the shutdown restore undoes it. "undo" puts the state
    from before the first change back and clears the pin.
    Setting a mode needs a battery: on a desktop the plan stays JARVIS's own
    boot / shutdown business. A question ("am I in performance mode?") or a
    negation ("turn off performance mode") never sets the mode it names.
  * battery_saver: on / off / status through the energy-saver battery
    threshold (DC value 100 = on whenever on battery; off restores each
    plan's own previous threshold, remembered per plan). Every reply is
    phrased from the value read back afterwards.
  * charge_mode: the Dell BIOS charge mode. Writing a BIOS attribute needs
    administrator rights and JARVIS runs unelevated, so writes go through the
    POWER BROKER: a SYSTEM scheduled task (tools/power_broker.ps1, installed
    once into %ProgramFiles%\\JARVIS\\power_broker by tools/power_broker_
    setup.ps1) that accepts only a hard-coded whitelist of modes and values.
    JARVIS writes ONE request holding the whole target (mode, and start /
    stop for Custom), starts the task and reads that request's own result
    file; the broker orders and verifies the writes in a single run. No
    broker = a polite refusal; JARVIS never prompts UAC and never elevates.

PROACTIVE (a daemon started by register() only when a battery is present):
the first poll is a silent baseline (but a boot at or below the lowest
threshold while draining warns on the next poll), then plugged in (and a
verdict about BATTERY_CHARGER_CHECK_S later), unplugged (and a rough time
left once the rate settles), the BATTERY_LOW_PCTS thresholds (each once per
discharge cycle, re-armed by charging), fully charged (once per plug
session, only after real charging from below 95 percent) and a heavy-draw
note. A connector that keeps dropping out gets one line, then quiet until it
is stable (FLAP_COUNT / FLAP_WINDOW_S / FLAP_QUIET_S). Every line
goes through bobert_companion.proactive_announce with a still_valid token
(re-checked at drain time by speech_still_valid, so a line about a state that
has since changed is dropped) and the queue's own focus / sleep / media /
game holds. While the monitor runs, skills/system_pulse leaves its own
low-battery reason to it (battery_monitor_owns), so there is one owner.

No battery (a desktop on a UPS): no monitor, and every action answers that
this machine runs on mains - with the UPS's state when apcupsd's network
information server answers on 127.0.0.1:3551.

Everything that touches the machine goes through the provider object
(_PROVIDER, WindowsPower by default); tests install a fake, and the Linux CI
runner (no ctypes.WinDLL) reads as "no battery" without touching anything.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import unicodedata
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import deque, namedtuple

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:  # pragma: no cover - import-time guard
    sys.path.insert(0, _PROJECT_DIR)

from core.atomic_io import _atomic_write_json  # noqa: E402

# Every reply is a finished sentence about the battery: voiced as written.
SPEAK_VERBATIM_ACTIONS = (
    "battery_status", "battery_health", "charger_check",
    "power_mode", "battery_saver", "charge_mode",
)

# Bound at import (hard-won lesson): a test that shifts time.monotonic must
# not move the background thread's clock.
_clock = time.monotonic
_wall = time.time
_sleep = time.sleep

# ── settings (core/config.py holds the shipped values) ─────────────────────
_DEFAULTS = {
    "BATTERY_MONITOR_ENABLED": True,
    "BATTERY_POLL_S": 15.0,
    "BATTERY_LOW_PCTS": [20, 10, 5],
    "BATTERY_ANNOUNCE_PLUG": True,
    "BATTERY_CHARGER_CHECK_S": 45.0,
    "BATTERY_FULL_ANNOUNCE": True,
    "POWER_BROKER_TASK": "JARVIS-PowerBroker",
}


def _cfg(name):
    """A setting, read live from core.config so a Settings change applies;
    the core/config.py literal (mirrored in _DEFAULTS) when it cannot be."""
    default = _DEFAULTS.get(name)
    try:
        from core import config as cfg
        return getattr(cfg, name, default)
    except Exception:
        return default


def _cfg_float(name, lo, hi):
    try:
        v = float(_cfg(name))
    except (TypeError, ValueError):
        v = float(_DEFAULTS[name])
    return min(hi, max(lo, v))


def _low_pcts():
    """BATTERY_LOW_PCTS as distinct ints 1-99, highest first."""
    raw = _cfg("BATTERY_LOW_PCTS")
    out = set()
    try:
        for x in raw or ():
            n = int(x)
            if 1 <= n <= 99:
                out.add(n)
    except Exception:
        out = set()
    if not out:
        out = set(_DEFAULTS["BATTERY_LOW_PCTS"])
    return sorted(out, reverse=True)


# ── judgement calls (documented, not measured properties of any battery) ──
DRAIN_MW = 1000         # a negative rate past 1 W counts as draining
CHARGE_MW = 500         # a positive rate past 0.5 W counts as charging
SLOW_CHARGE_W = 12.0    # charging under this while far from full = slow
SLOW_BELOW_PCT = 80     # ...where "far from full" means below this
HOLD_MIN_PCT = 50       # the lowest custom charge start the BIOS allows
# On battery, this much for HEAVY_DRAW_S = heavy. Well above the measured
# ordinary draw of a mobile workstation (about 37-52 W with JARVIS running),
# so the note marks an unusual load, not every unplug.
HEAVY_DRAW_W = 65.0
HEAVY_DRAW_S = 180.0
LEFT_SETTLE_S = 90.0    # after unplugging, the rate settles this long
FLAP_S = 20.0           # plug lines closer together than this are a flap
# A connector that keeps cutting out (a marginal USB-C charger or dock
# renegotiating under load): FLAP_COUNT power-source changes inside
# FLAP_WINDOW_S get ONE "keeps dropping out" line, then plug / unplug /
# verdict lines stay quiet until the source has been stable FLAP_QUIET_S.
FLAP_WINDOW_S = 300.0
FLAP_COUNT = 3
FLAP_QUIET_S = 600.0
PLUG_SETTLE_S = 10.0    # readings this soon after a plug-in are not judged
RATE_TAU_S = 60.0       # time constant of the smoothed rate
# The smoothed rate stands in for Windows' own estimate only once the current
# power session has this many rate readings over at least this long.
RATE_SETTLE_N = 3
RATE_SETTLE_S = 30.0
REARM_MARGIN = 3        # a low threshold re-arms this far above it
HEALTH_NOTE_PCT = 80    # status mentions health below this
REPORT_CACHE_S = 24 * 3600.0
REPORT_FAIL_CACHE_S = 600.0   # a FAILED report is retried after this
CHARGE_CACHE_S = 60.0
CHARGER_SAMPLES = 4     # charger_check's own samples when it has no history
CHARGER_SAMPLE_GAP_S = 1.0

# ── Windows power GUIDs ─────────────────────────────────────────────────────
PLAN_BALANCED = "381b4222-f694-41f0-9685-ff5bb260df2e"
PLAN_HIGH_PERF = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
PLAN_POWER_SAVER = "a1841308-3541-4fab-bc81-f71556f20b4a"
OVERLAY_EFFICIENCY = "961cc777-2547-4f9d-8174-7d86181b8a7a"
OVERLAY_BALANCED = "00000000-0000-0000-0000-000000000000"
OVERLAY_PERFORMANCE = "ded574b5-45a0-4f42-8737-46345c09c238"
OVERLAY_BETTER_BATTERY = "3af9b8d9-7c97-431d-ad78-34a8bfea439f"
SUB_ENERGYSAVER = "de830923-a562-41af-a086-e3a2c6bad2da"
ES_BATT_THRESHOLD = "e69653ca-cf7f-4f05-aa73-cb833fa90ad4"
WINDOWS_SAVER_DEFAULT_PCT = 20

_PLAN_NAMES = {PLAN_BALANCED: "Balanced", PLAN_HIGH_PERF: "High performance",
               PLAN_POWER_SAVER: "Power saver"}
_OVERLAY_NAMES = {OVERLAY_EFFICIENCY: "best power efficiency",
                  OVERLAY_BALANCED: "balanced",
                  OVERLAY_PERFORMANCE: "best performance",
                  OVERLAY_BETTER_BATTERY: "better battery"}
_MODE_TARGETS = {   # mode -> (base plan, overlay or None = leave it)
    "efficiency": (PLAN_BALANCED, OVERLAY_EFFICIENCY),
    "balanced": (PLAN_BALANCED, OVERLAY_BALANCED),
    "performance": (PLAN_HIGH_PERF, None),
}
_MODE_WORDS = {"efficiency": "best power efficiency", "balanced": "balanced",
               "performance": "best performance"}
_GUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-"
                      r"[0-9a-f]{12}$")

# The owner's power-mode pin and battery-saver memory. The monolith reads the
# same file name at boot (bobert_companion._POWER_MODE_PIN_FILE; a test pins
# the two together).
STATE_FILE_NAME = "battery_power.json"

# ── power broker: the ONLY privileged path. tools/power_broker.ps1 carries
# the same whitelist (tests/skills/test_battery.py pins the two together). ──
BROKER_ENUM_ATTR = "PrimaryBattChargeCfg"
BROKER_MODES = ("Adaptive", "Standard", "Express", "PrimAcUse", "Custom")
BROKER_INT_ATTRS = ("CustomChargeStart", "CustomChargeStop")
BROKER_FIELDS = ("id", "ts", "mode", "start", "stop")
BROKER_MAX_AGE_S = 60
BROKER_MIN_GAP = 5          # custom start must sit this far below the stop
BROKER_WAIT_S = 20.0
BROKER_POLL_S = 0.25
# A start Task Scheduler did not act on (the request is still unread this
# long after `schtasks /run`) is started again, at most BROKER_RESTARTS times.
# A spare start is harmless: the broker answers nothing without a request.
BROKER_RESTART_S = 4.0
BROKER_RESTARTS = 2
_TASK_RE = re.compile(r"^[A-Za-z0-9 _.\-]{1,64}$")
_BROKER_DIR_OVERRIDE = [None]   # tests point this at a temp dir
_DELL_STATUS = {1: "it reported a failure", 2: "it called a value invalid",
                3: "it refused access", 4: "the setting isn't supported",
                5: "it ran out of memory", 6: "it reported a protocol error"}
_MODE_HUMAN = {"Adaptive": "Adaptive", "Standard": "Standard",
               "Express": "ExpressCharge", "PrimAcUse": "Primarily AC use",
               "Custom": "Custom"}


# ════════════════════════════════════════════════════════════════════════════
#  The real machine (Windows). Every method returns None / False on failure.
# ════════════════════════════════════════════════════════════════════════════

class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid_from(text):
    return _GUID.from_buffer_copy(uuid.UUID(str(text)).bytes_le)


def _guid_text(g):
    return str(uuid.UUID(bytes_le=bytes(g)))


class _SYSTEM_BATTERY_STATE(ctypes.Structure):
    _fields_ = [("AcOnLine", ctypes.c_ubyte), ("BatteryPresent", ctypes.c_ubyte),
                ("Charging", ctypes.c_ubyte), ("Discharging", ctypes.c_ubyte),
                ("Spare1", ctypes.c_ubyte * 3), ("Tag", ctypes.c_ubyte),
                ("MaxCapacity", ctypes.c_uint32),
                ("RemainingCapacity", ctypes.c_uint32),
                ("Rate", ctypes.c_int32), ("EstimatedTime", ctypes.c_uint32),
                ("DefaultAlert1", ctypes.c_uint32),
                ("DefaultAlert2", ctypes.c_uint32)]


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte),
                ("BatteryLifeTime", ctypes.c_uint32),
                ("BatteryFullLifeTime", ctypes.c_uint32)]


_SYSTEM_BATTERY_STATE_LEVEL = 5     # POWER_INFORMATION_LEVEL.SystemBatteryState
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The one Dell read, a FIXED script (nothing from speech or the model reaches
# it). Read-only: Get-CimInstance only.
_DELL_READ_PS = r"""
$ErrorActionPreference = 'Stop'
$ns = 'root\dcim\sysman\biosattributes'
$o = [ordered]@{ ok = $false }
try {
  $e = Get-CimInstance -Namespace $ns -ClassName EnumerationAttribute -Filter "AttributeName='PrimaryBattChargeCfg'"
  $o.mode = [string](@($e.CurrentValue)[0])
  $o.modes = @($e.PossibleValue | ForEach-Object { [string]$_ })
  foreach ($n in @('CustomChargeStart', 'CustomChargeStop')) {
    $i = Get-CimInstance -Namespace $ns -ClassName IntegerAttribute -Filter "AttributeName='$n'"
    $o[$n] = [ordered]@{ value = [int]$i.CurrentValue; lower = [int]$i.LowerBound; upper = [int]$i.UpperBound }
  }
  $p = @(Get-CimInstance -Namespace 'root\dcim\sysman\wmisecurity' -ClassName PasswordObject)
  $o.password_set = [bool](@($p | Where-Object { $_.IsPasswordSet -eq 1 }).Count)
  $o.ok = $true
} catch { $o.error = $_.Exception.GetType().Name }
$o | ConvertTo-Json -Compress -Depth 4
"""


def _run(argv, timeout):
    """subprocess.run with no console window; None on any failure."""
    try:
        return subprocess.run(argv, capture_output=True, text=True,
                              timeout=timeout, creationflags=_NO_WINDOW)
    except Exception:
        return None


class WindowsPower:
    """This machine's battery, power plans and BIOS charge settings.

    Reads: read(), battery_report(), dell_charge(), ups(), active_scheme(),
    overlay_actual(), overlay_effective(), es_threshold_dc(),
    broker_installed(). WRITES (user-level): set_active_scheme(),
    set_overlay(), set_es_threshold_dc(), broker_run() (starts the broker
    task; the broker decides)."""

    def __init__(self):
        self._dll_lock = threading.Lock()
        self._loaded = False
        self._pp = None
        self._k32 = None

    def _dlls(self):
        with self._dll_lock:
            if not self._loaded:
                self._loaded = True
                # Capability, not platform: no WinDLL (Linux, the CI
                # simulator) is simply "no battery API".
                windll = getattr(ctypes, "WinDLL", None)
                if windll is not None:
                    try:
                        self._pp = windll("powrprof")
                        self._k32 = windll("kernel32")
                    except Exception:
                        self._pp = self._k32 = None
        return self._pp, self._k32

    # ── battery ──
    def read(self):
        pp, k32 = self._dlls()
        if pp is None or k32 is None:
            return None
        st = _SYSTEM_BATTERY_STATE()
        try:
            rc = pp.CallNtPowerInformation(_SYSTEM_BATTERY_STATE_LEVEL, None, 0,
                                           ctypes.byref(st), ctypes.sizeof(st))
        except Exception:
            return None
        if rc != 0:
            return None
        sps = _SYSTEM_POWER_STATUS()
        try:
            ok = bool(k32.GetSystemPowerStatus(ctypes.byref(sps)))
        except Exception:
            ok = False
        present = bool(st.BatteryPresent)
        if ok and sps.BatteryFlag != 255 and (sps.BatteryFlag & 128):
            present = False
        pct = None
        if ok and sps.BatteryLifePercent <= 100:
            pct = float(sps.BatteryLifePercent)
        elif st.MaxCapacity:
            pct = max(0.0, min(100.0, 100.0 * st.RemainingCapacity / st.MaxCapacity))
        ac = bool(st.AcOnLine)
        if ok and sps.ACLineStatus in (0, 1):
            ac = bool(sps.ACLineStatus)
        rate = int(st.Rate)
        est = int(st.EstimatedTime)
        return snapshot(
            present=present, ac=ac, charging=bool(st.Charging),
            discharging=bool(st.Discharging), percent=pct,
            remaining_mwh=int(st.RemainingCapacity) or None,
            full_mwh=int(st.MaxCapacity) or None,
            rate_mw=rate if abs(rate) <= 500_000 else None,
            est_s=est if 0 < est <= 7 * 86400 else None,
            saver=bool(sps.SystemStatusFlag & 1) if ok else None)

    def battery_report(self):
        """{design_mwh, full_mwh, cycles, maker, chemistry} from powercfg's
        battery report, or None. Read-only; never the serial number."""
        tmp = None
        try:
            tmp = tempfile.mkdtemp(prefix="jarvis_battery_")
            out = os.path.join(tmp, "report.xml")
            r = _run(["powercfg", "/batteryreport", "/xml", "/output", out], 30)
            if r is None or r.returncode != 0 or not os.path.isfile(out):
                return None
            with open(out, "rb") as f:
                return parse_battery_report(f.read())
        except Exception:
            return None
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def dell_charge(self):
        """The Dell charge settings as parse_dell_charge returns, or None."""
        import base64
        enc = base64.b64encode(_DELL_READ_PS.encode("utf-16-le")).decode("ascii")
        r = _run(["powershell", "-NoProfile", "-NonInteractive",
                  "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc], 30)
        if r is None or r.returncode != 0:
            return None
        return parse_dell_charge(r.stdout)

    def ups(self):
        """apcupsd's status from its network information server, or None.
        Loopback only, bounded to ~0.6 s and 16 KB."""
        try:
            with socket.create_connection(("127.0.0.1", 3551), timeout=0.3) as s:
                s.settimeout(0.3)
                s.sendall(struct.pack(">H", 6) + b"status")
                buf = b""
                deadline = _clock() + 0.6
                while len(buf) < 16384 and _clock() < deadline:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    if buf.endswith(b"\x00\x00"):
                        break
            return parse_nis_status(buf)
        except Exception:
            return None

    # ── power plans ──
    def active_scheme(self):
        pp, k32 = self._dlls()
        if pp is None:
            return None
        ptr = ctypes.POINTER(_GUID)()
        try:
            if pp.PowerGetActiveScheme(None, ctypes.byref(ptr)) != 0 or not ptr:
                return None
            text = _guid_text(ptr.contents)
            k32.LocalFree(ptr)
            return text
        except Exception:
            return None

    def _overlay(self, fn_name):
        pp, _k32 = self._dlls()
        if pp is None:
            return None
        g = _GUID()
        try:
            if getattr(pp, fn_name)(ctypes.byref(g)) != 0:
                return None
            return _guid_text(g)
        except Exception:
            return None

    def overlay_actual(self):
        return self._overlay("PowerGetActualOverlayScheme")

    def overlay_effective(self):
        return self._overlay("PowerGetEffectiveOverlayScheme")

    def set_active_scheme(self, guid):
        if not _GUID_RE.match(str(guid)):
            return False
        r = _run(["powercfg", "/setactive", str(guid)], 10)
        return r is not None and r.returncode == 0

    def set_overlay(self, guid):
        pp, _k32 = self._dlls()
        if pp is None or not _GUID_RE.match(str(guid)):
            return False
        try:
            fn = pp.PowerSetActiveOverlayScheme
            fn.argtypes = [_GUID]          # the GUID is passed BY VALUE
            fn.restype = ctypes.c_uint32
            return fn(_guid_from(guid)) == 0
        except Exception:
            return False

    def es_threshold_dc(self, scheme=None):
        """The energy-saver battery threshold of ``scheme`` (a plan GUID), or
        of the active plan when None."""
        pp, k32 = self._dlls()
        if pp is None:
            return None
        try:
            val = ctypes.c_uint32()
            sub = _guid_from(SUB_ENERGYSAVER)
            setting = _guid_from(ES_BATT_THRESHOLD)
            if scheme is not None:
                if not _GUID_RE.match(str(scheme)):
                    return None
                g = _guid_from(scheme)
                rc = pp.PowerReadDCValueIndex(None, ctypes.byref(g), ctypes.byref(sub),
                                              ctypes.byref(setting), ctypes.byref(val))
                return int(val.value) if rc == 0 else None
            ptr = ctypes.POINTER(_GUID)()
            if pp.PowerGetActiveScheme(None, ctypes.byref(ptr)) != 0 or not ptr:
                return None
            rc = pp.PowerReadDCValueIndex(None, ptr, ctypes.byref(sub),
                                          ctypes.byref(setting), ctypes.byref(val))
            k32.LocalFree(ptr)
            return int(val.value) if rc == 0 else None
        except Exception:
            return None

    def set_es_threshold_dc(self, pct, scheme="SCHEME_CURRENT"):
        scheme = str(scheme or "SCHEME_CURRENT")
        if scheme != "SCHEME_CURRENT" and not _GUID_RE.match(scheme):
            return False
        try:
            pct = int(pct)
        except (TypeError, ValueError):
            return False
        if not 0 <= pct <= 100:
            return False
        r = _run(["powercfg", "/setdcvalueindex", scheme, SUB_ENERGYSAVER,
                  ES_BATT_THRESHOLD, str(pct)], 10)
        if r is None or r.returncode != 0:
            return False
        r = _run(["powercfg", "/setactive", "SCHEME_CURRENT"], 10)
        return r is not None and r.returncode == 0

    # ── power broker ──
    def broker_installed(self, task):
        if not _TASK_RE.match(str(task or "")):
            return False
        if not os.path.isdir(os.path.join(broker_dir(), "request")):
            return False
        r = _run(["schtasks", "/query", "/tn", str(task)], 10)
        return r is not None and r.returncode == 0

    def broker_run(self, task):
        if not _TASK_RE.match(str(task or "")):
            return False
        r = _run(["schtasks", "/run", "/tn", str(task)], 10)
        return r is not None and r.returncode == 0


_PROVIDER = [None]


def provider():
    if _PROVIDER[0] is None:
        _PROVIDER[0] = WindowsPower()
    return _PROVIDER[0]


# ════════════════════════════════════════════════════════════════════════════
#  Pure helpers (parsers, formatting, the charger verdict)
# ════════════════════════════════════════════════════════════════════════════

Snapshot = namedtuple("Snapshot", "present ac charging discharging percent "
                                  "remaining_mwh full_mwh rate_mw est_s saver")


def snapshot(present=True, ac=False, charging=False, discharging=False,
             percent=None, remaining_mwh=None, full_mwh=None, rate_mw=None,
             est_s=None, saver=None):
    return Snapshot(bool(present), bool(ac), bool(charging), bool(discharging),
                    percent, remaining_mwh, full_mwh, rate_mw, est_s, saver)


def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


_CHEMISTRY = {"lip": "lithium-polymer", "lion": "lithium-ion",
              "li-i": "lithium-ion", "li-ion": "lithium-ion",
              "nimh": "nickel-metal-hydride", "pbac": "lead-acid"}


def parse_battery_report(data):
    """The first battery in a `powercfg /batteryreport /xml` document."""
    try:
        root = ET.fromstring(data)
    except Exception:
        return None
    for el in root.iter():
        if _local(el.tag) != "Battery":
            continue
        f = {_local(c.tag): (c.text or "").strip() for c in el}

        def num(k):
            try:
                n = int(float(f.get(k) or 0))
                return n if n > 0 else None
            except ValueError:
                return None
        maker = re.sub(r"[^A-Za-z0-9 .&-]", "", f.get("Manufacturer", ""))[:24].strip()
        chem = _CHEMISTRY.get(f.get("Chemistry", "").strip().lower(), "")
        rep = {"design_mwh": num("DesignCapacity"),
               "full_mwh": num("FullChargeCapacity"),
               "cycles": num("CycleCount"), "maker": maker, "chemistry": chem}
        return rep if rep["design_mwh"] or rep["full_mwh"] else None
    return None


def parse_dell_charge(text):
    """{ok, mode, modes, start{value,lower,upper}, stop{...}, password_set}
    from the Dell read's JSON, or None. Persisted-looking input: validated."""
    try:
        line = [ln for ln in str(text or "").splitlines() if ln.strip().startswith("{")][-1]
        d = json.loads(line)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    if not d.get("ok"):
        return {"ok": False}

    def bounds(key):
        v = d.get(key)
        try:
            return {"value": int(v["value"]), "lower": int(v["lower"]),
                    "upper": int(v["upper"])}
        except Exception:
            return None
    mode = str(d.get("mode") or "")
    return {"ok": True, "mode": mode if mode in BROKER_MODES else (mode[:24] or "unknown"),
            "modes": [str(m) for m in (d.get("modes") or []) if isinstance(m, str)],
            "start": bounds("CustomChargeStart"), "stop": bounds("CustomChargeStop"),
            "password_set": bool(d.get("password_set"))}


def parse_nis_status(buf):
    """apcupsd NIS records (2-byte length + 'KEY : value') -> a small dict."""
    out = {}
    i = 0
    while i + 2 <= len(buf):
        (n,) = struct.unpack(">H", buf[i:i + 2])
        i += 2
        if n == 0:
            break
        rec = buf[i:i + n].decode("ascii", "replace")
        i += n
        if ":" in rec:
            k, v = rec.split(":", 1)
            out[k.strip().upper()] = v.strip()
    if "STATUS" not in out:
        return None

    def first_num(v):
        m = re.match(r"\s*([\d.]+)", v or "")
        return float(m.group(1)) if m else None
    return {"status": out["STATUS"].split()[0].upper() if out["STATUS"] else "",
            "charge": first_num(out.get("BCHARGE")),
            "minutes": first_num(out.get("TIMELEFT"))}


def fmt_duration(seconds):
    """'about a minute' / '25 minutes' / '1 hour 10 minutes' / '3 hours'."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(s) or s <= 0:
        return ""
    mins = s / 60.0
    if mins < 1.5:
        return "about a minute"
    if mins < 20:
        return f"{int(round(mins))} minutes"
    if mins < 60:
        return f"{int(5 * round(mins / 5))} minutes"
    total = int(5 * round(mins / 5))
    h, m = divmod(total, 60)
    hours = f"{h} hour{'s' if h != 1 else ''}"
    return hours if m == 0 else f"{hours} {m} minutes"


def _watts(mw):
    return int(round(abs(float(mw)) / 1000.0))


def _is_draining(s):
    return bool(s.discharging) or (s.rate_mw is not None and s.rate_mw <= -DRAIN_MW)


def _is_charging(s):
    return bool(s.charging) or (s.rate_mw is not None and s.rate_mw >= CHARGE_MW)


Sample = namedtuple("Sample", "t ac charging discharging rate_mw percent")


def _sample(t, snap):
    return Sample(t, snap.ac, snap.charging, snap.discharging, snap.rate_mw,
                  snap.percent)


def judge(samples, now, window_s, hold_floor=HOLD_MIN_PCT):
    """(verdict, watts, sustained) for the charger, from samples of ONE plug
    session (oldest first). verdicts: no_ac, unknown, insufficient, marginal,
    slow, fine, holding, stalled, full. `sustained` = the samples cover the
    whole window_s, so "still draining" is a fact, not one reading.
    ``hold_floor``: below this, not charging on AC is "stalled" (the adapter)
    rather than "holding" (a charge limit) - the Custom start when the BIOS
    is in Custom (it resumes charging below it), else HOLD_MIN_PCT."""
    samples = [s for s in samples if s is not None]
    if not samples:
        return "unknown", None, False
    last = samples[-1]
    if not last.ac:
        return "no_ac", None, False
    win = [s for s in samples if s.t >= now - window_s] or [last]
    sustained = samples[0].t <= now - window_s + 1e-6 and len(win) >= 2
    # The battery driver lags the plug by a few seconds: a "discharging"
    # reading right at the plug-in says nothing about the charger.
    settled = [s for s in win if s.t >= samples[0].t + PLUG_SETTLE_S] or win
    draining = [s for s in settled if _is_draining(s)]
    rates = sorted(abs(s.rate_mw) for s in draining if s.rate_mw)
    if len(draining) == len(settled):
        w = _watts(rates[len(rates) // 2]) if rates else None
        return "insufficient", w, sustained
    if _is_draining(last) or len(draining) >= 2:
        w = _watts(rates[len(rates) // 2]) if rates else None
        return "marginal", w, sustained
    if last.percent is None and not _is_charging(last):
        # Neither charging nor draining at an unknown charge: "stalled at 0
        # percent" would be invented - say nothing certain.
        return "unknown", None, sustained
    pct = last.percent if last.percent is not None else 0.0
    if _is_charging(last):
        ch = sorted(s.rate_mw for s in win if _is_charging(s) and s.rate_mw and s.rate_mw > 0)
        w = (ch[len(ch) // 2] / 1000.0) if ch else None
        if w is not None and w < SLOW_CHARGE_W and pct < SLOW_BELOW_PCT:
            return "slow", int(round(w)), sustained
        return "fine", (int(round(w)) if w is not None else None), sustained
    if pct >= 99:
        return "full", None, sustained
    if pct >= hold_floor:
        return "holding", None, sustained
    return "stalled", None, sustained


# ════════════════════════════════════════════════════════════════════════════
#  What he hears. Original lines; the owner's own phrase "this power source
#  may not suffice" is the underpowered-charger case.
# ════════════════════════════════════════════════════════════════════════════

LINES = {
    "plug": (
        "Mains power detected, sir.",
        "Power connected, sir. I'll let you know how well it keeps up.",
        "Ah, the charger. Thank you, sir.",
        "Back on the mains, sir.",
    ),
    "unplug": (
        "On internal power, sir. {pct} percent.",
        "Charger disconnected, sir - we're on battery at {pct} percent.",
        "Running on the battery now, sir. {pct} percent in reserve.",
    ),
    "left": (
        "At the current draw, sir, that's roughly {left} on the battery.",
        "By my estimate, about {left} of battery at this pace, sir.",
    ),
    "fine": (
        "Charging properly, sir - {watts} watts going in{eta}.",
        "The charger is pulling its weight, sir: {watts} watts{eta}.",
    ),
    "slow": (
        "It is charging, sir, but only at {watts} watts{eta}. A slow charger, "
        "I suspect - the full-power adapter would do better.",
        "Charging at a rather leisurely {watts} watts, sir{eta}. If you're in a "
        "hurry, the full-power adapter is the one you want.",
    ),
    "insufficient": (
        "I'm afraid this power source may not suffice, sir - we're still "
        "losing about {watts} watts with it plugged in. The full-power adapter "
        "would cover it.",
        "This power source may not suffice, sir. The battery is still draining "
        "at {watts} watts on the charger; I'd suggest the full-power adapter.",
        "The charger is losing the argument, sir: still {watts} watts out of "
        "the battery while plugged in. This power source may not suffice.",
    ),
    "marginal": (
        "It's charging, sir, but only just keeping up - the battery dips "
        "whenever the load rises. This power source may not suffice when I'm "
        "working hard.",
    ),
    "holding": (
        "The charger's connected and the battery is holding at {pct} percent, "
        "sir - that's the charge limit at work, not a fault.",
        "Holding at {pct} percent on the mains, sir. The firmware's charge "
        "limit, by the look of it; the charger itself is fine.",
    ),
    "stalled": (
        "Plugged in, sir, but the battery isn't charging at {pct} percent. "
        "That low, it looks like the adapter is only covering what the machine "
        "draws - this power source may not suffice to charge it.",
    ),
    "flaky": (
        "The charger keeps dropping out, sir - this power source may not "
        "suffice, or the cable is loose. I'll hold my tongue about it until "
        "it settles.",
        "Sir, the power keeps coming and going. Either this power source may "
        "not suffice or the connector is loose; I'll stop narrating it until "
        "it behaves.",
    ),
    "full": (
        "Fully charged, sir.",
        "The battery is full, sir. You may unplug whenever you like.",
    ),
    "limit": (
        "Charged to the limit, sir - holding at {pct} percent.",
    ),
    "heavy": (
        "We're drawing about {watts} watts on battery, sir - roughly {left} at "
        "this rate. Efficiency mode would stretch it, if you'd like.",
        "Rather a heavy draw for battery power, sir: {watts} watts, about "
        "{left} left. Say 'power mode efficiency' and I'll ease off.",
    ),
    # Low thresholds, mildest first; the lowest threshold always uses the last.
    "low0": (
        "Battery at {pct} percent, sir.{left} Might be worth finding the charger.",
        "We're down to {pct} percent, sir.{left} A charger would not go amiss.",
    ),
    "low1": (
        "Battery at {pct} percent, sir.{left} I'd plug in fairly soon.",
        "{pct} percent remaining, sir.{left} I would treat the charger as a "
        "priority.",
    ),
    "low2": (
        "Sir, battery at {pct} percent.{left} Save your work and plug in now, "
        "please.",
        "{pct} percent, sir. We are running on fumes - save your work and find "
        "the charger now.",
    ),
}


def _eta_phrase(pct, full_mwh, rate_mw, target_pct=100):
    """', full in about 50 minutes' (or 'up to your 80 percent limit')."""
    try:
        if not (full_mwh and rate_mw and rate_mw > 0 and pct is not None):
            return ""
        gap = (float(target_pct) - float(pct)) / 100.0 * float(full_mwh)
        if gap <= 0:
            return ""
        left = fmt_duration(gap / float(rate_mw) * 3600.0)
        if not left:
            return ""
        if target_pct < 100:
            return f", up to your {int(target_pct)} percent limit in about {left}"
        return f", full in about {left}"
    except Exception:
        return ""


def _left_seconds(remaining_mwh, draw_mw):
    try:
        if remaining_mwh and draw_mw and draw_mw > 0:
            return float(remaining_mwh) / float(draw_mw) * 3600.0
    except Exception:
        pass
    return None


# ════════════════════════════════════════════════════════════════════════════
#  The monitor (pure state machine; the thread only calls tick())
# ════════════════════════════════════════════════════════════════════════════

class Monitor:
    """Battery events -> spoken lines. ``say(text, token, urgent, supersede)``
    queues one line; ``clock`` is monotonic seconds. Never raises from tick().

    `epoch` counts power-source changes: every still_valid token carries the
    epoch it was said in, so a line about a plug session that has ended is
    dropped at drain time (speech_still_valid)."""

    def __init__(self, prov, say, clock=None):
        self.prov = prov
        self.say_fn = say
        self.clock = clock or _clock
        self.lock = threading.Lock()
        self.started = False
        self.baseline_epoch = True
        self.epoch = 0
        self.ac = None
        self.last = None
        self.epoch_t0 = 0.0
        self.samples = deque(maxlen=480)
        self.ewma = None
        self.ewma_t = None
        self.verdict_said = False
        self.drain_said = False
        self.full_said = False
        self.charged_below95 = False
        self.charged_seen = False
        self.unplug_said = False
        self.left_said = False
        self.heavy_since = None
        self.heavy_said = False
        self.low_armed = set()
        self.last_flip_said = -1e18
        self.flips = deque()       # times of recent power-source changes
        self.quiet_until = -1e18   # a flapping connector: plug lines held
        self.rate_n = 0            # rate readings in this power session
        self.pin_check = False     # a flip: tick() re-checks the power-mode pin
        self.picks = {}
        self.spoken = []           # (kind, text) - the last few, for tests/logs
        self._outbox = []

    # ── helpers ──
    def _pick(self, kind, **kw):
        pool = LINES[kind]
        i = (self.picks.get(kind, -1) + 1) % len(pool)
        self.picks[kind] = i
        return pool[i].format(**kw)

    def _say(self, kind, text, token, urgent=False, supersede=None):
        """Queue a line; tick() hands it to say_fn AFTER releasing the lock
        (the drain calls still_valid, which takes the same lock, possibly
        while it holds the speech queue's own lock)."""
        self.spoken.append((kind, text))
        del self.spoken[:-20]
        self._outbox.append((text, token, urgent, supersede))

    def _flush(self):
        with self.lock:
            out, self._outbox = self._outbox, []
        for text, token, urgent, supersede in out:
            try:
                self.say_fn(text, token, urgent, supersede)
            except Exception as e:
                print(f"  [battery] announce failed: {type(e).__name__}")

    def smoothed_draw_mw(self):
        """The smoothed discharge in mW (positive), or None."""
        if self.ewma is None or self.ewma >= 0:
            return None
        return -self.ewma

    def smoothed_charge_mw(self):
        if self.ewma is None or self.ewma <= 0:
            return None
        return self.ewma

    def rate_settled(self, now=None):
        """True once this power session's smoothed rate rests on at least
        RATE_SETTLE_N readings over RATE_SETTLE_S - until then it is little
        more than the first (often transient) reading after a plug change."""
        now = self.clock() if now is None else now
        return self.rate_n >= RATE_SETTLE_N and now - self.epoch_t0 >= RATE_SETTLE_S

    def settled_draw_mw(self, now=None):
        return self.smoothed_draw_mw() if self.rate_settled(now) else None

    def settled_charge_mw(self, now=None):
        return self.smoothed_charge_mw() if self.rate_settled(now) else None

    def _update_rate(self, t, snap):
        r = snap.rate_mw
        if r is None:
            return
        self.rate_n += 1
        if self.ewma is None or self.ewma_t is None or (r > 0) != (self.ewma > 0):
            self.ewma, self.ewma_t = float(r), t
            return
        dt = max(0.0, t - self.ewma_t)
        a = 1.0 - math.exp(-dt / RATE_TAU_S) if dt > 0 else 0.0
        self.ewma += a * (float(r) - self.ewma)
        self.ewma_t = t

    def session_samples(self):
        with self.lock:
            return list(self.samples)

    # ── the poll ──
    def tick(self):
        # BATTERY_MONITOR_ENABLED is read every poll, so turning it off in
        # Settings silences the monitor at once (and system_pulse warns again:
        # battery_monitor_owns).
        if not bool(_cfg("BATTERY_MONITOR_ENABLED")):
            with self.lock:
                self.started = False       # switched back on: a fresh, silent baseline
            return
        try:
            snap = self.prov.read()
            if snap is None or not snap.present:
                return
        except Exception:
            return
        now = self.clock()
        with self.lock:
            try:
                self._step(now, snap)
            except Exception as e:     # never let one bad sample kill the thread
                print(f"  [battery] monitor step failed: {type(e).__name__}: {e}")
            pin_check, self.pin_check = self.pin_check, False
        self._flush()
        if pin_check:
            try:
                _extend_power_pin(self.prov, bool(snap.ac))
            except Exception as e:
                print(f"  [battery] power-mode pin check failed: {type(e).__name__}")

    def _new_epoch(self, now, snap):
        self.epoch += 1
        self.epoch_t0 = now
        self.samples.clear()
        self.ewma = self.ewma_t = None
        self.verdict_said = self.drain_said = self.full_said = False
        self.charged_below95 = self.charged_seen = False
        self.unplug_said = self.left_said = self.heavy_said = False
        self.heavy_since = None
        self.rate_n = 0
        self.ac = bool(snap.ac)

    def quiet(self, now):
        """True while a flapping connector holds the plug / verdict lines."""
        return now < self.quiet_until

    def _step(self, now, snap):
        pct = snap.percent
        if not self.started:
            self.started = True
            self._new_epoch(now, snap)
            self.baseline_epoch = True
            levels = _low_pcts()
            if pct is not None:
                # Every threshold is armed at boot: nothing has been said this
                # cycle. _check_low speaks only the LOWEST threshold crossed
                # and disarms every one at or above it, so a boot at 15
                # percent draining warns once (then at 10), a boot at 4
                # percent once (urgent), and a boot below a threshold while
                # charging warns when the battery is later seen draining or
                # unplugged below the next one up. A silent baseline must
                # never mean a silent death.
                self.low_armed = set(levels)
            else:
                self.low_armed = set(levels)
            self.samples.append(_sample(now, snap))
            self._update_rate(now, snap)
            self.last = snap
            return                                     # boot: never announce
        if bool(snap.ac) != self.ac:
            self._new_epoch(now, snap)
            self.baseline_epoch = False
            self._on_flip(now, snap)
        self.samples.append(_sample(now, snap))
        self._update_rate(now, snap)
        self.last = snap
        if snap.ac:
            self._on_ac(now, snap)
        else:
            self._on_battery(now, snap)
        if _is_draining(snap) or not snap.ac:
            self._check_low(now, snap)

    def _on_flip(self, now, snap):
        """A power-source change: its plug / unplug line - unless the
        connector is flapping, which gets ONE line and then quiet until the
        source has been stable FLAP_QUIET_S."""
        while self.flips and self.flips[0] < now - FLAP_WINDOW_S:
            self.flips.popleft()
        self.flips.append(now)
        self.pin_check = True
        announce = bool(_cfg("BATTERY_ANNOUNCE_PLUG"))
        if self.quiet(now):
            self.quiet_until = now + FLAP_QUIET_S     # still flapping: stay quiet
            return
        if len(self.flips) >= FLAP_COUNT:
            self.quiet_until = now + FLAP_QUIET_S
            if announce:
                self._say("flaky", self._pick("flaky"), f"battery:flaky:{self.epoch}",
                          supersede="battery-power")
            return
        if (now - self.last_flip_said) < FLAP_S or not announce:
            return
        self.last_flip_said = now
        if snap.ac:
            self._say("plug", self._pick("plug"),
                      f"battery:plug:{self.epoch}", supersede="battery-power")
        else:
            self.unplug_said = True
            self._say("unplug", self._pick("unplug", pct=_pct(snap.percent)),
                      f"battery:unplug:{self.epoch}", supersede="battery-power")

    def _on_ac(self, now, snap):
        pct = snap.percent
        if pct is not None:
            for t in list(_low_pcts()):
                if t not in self.low_armed and pct >= t + REARM_MARGIN:
                    self.low_armed.add(t)
        if _is_charging(snap):
            self.charged_seen = True
            if pct is not None and pct < 95:
                self.charged_below95 = True
        check_s = _cfg_float("BATTERY_CHARGER_CHECK_S", 10.0, 600.0)
        samples = list(self.samples)
        floor = _hold_floor()
        # A flapping connector has had its one line; the verdict waits until
        # the source is stable again (then it is given for this session).
        quiet = self.quiet(now)
        # The verdict, once per plug session (never for the session JARVIS
        # booted into: that plug-in was not an event he made just now).
        if (not quiet and not self.verdict_said and not self.baseline_epoch
                and now - self.epoch_t0 >= check_s):
            self.verdict_said = True
            verdict, watts, _sus = judge(samples, now, check_s, floor)
            if verdict in ("insufficient", "marginal", "stalled"):
                self.drain_said = True
            self._say_verdict(verdict, watts, snap)
        # Still draining on the charger, sustained: once per plug session,
        # even in the boot session (a real problem whenever it started).
        if not quiet and not self.drain_said:
            verdict, watts, sustained = judge(samples, now, check_s, floor)
            if verdict == "insufficient" and sustained:
                self.drain_said = True
                self._say_verdict(verdict, watts, snap)
        # Full, or charged up to the limit: once per session, only after real
        # charging from below 95 percent.
        if (bool(_cfg("BATTERY_FULL_ANNOUNCE")) and not self.full_said
                and self.charged_below95 and pct is not None):
            holding = not _is_charging(snap) and not _is_draining(snap)
            prev = samples[-2] if len(samples) >= 2 else None
            held_twice = (holding and prev is not None
                          and not _is_charging(prev) and not _is_draining(prev))
            if pct >= 100 or (pct >= 99 and holding):
                self.full_said = True
                self._say("full", self._pick("full"), f"battery:full:{self.epoch}",
                          supersede="battery-power")
            elif held_twice and pct >= floor and self.charged_seen:
                self.full_said = True
                self._say("limit", self._pick("limit", pct=_pct(pct)),
                          f"battery:full:{self.epoch}", supersede="battery-power")

    def _say_verdict(self, verdict, watts, snap):
        pct = _pct(snap.percent)
        token = f"battery:verdict:{self.epoch}"
        if verdict == "fine":
            eta = _eta_phrase(snap.percent, snap.full_mwh,
                              self.smoothed_charge_mw() or snap.rate_mw,
                              _limit_target())
            if watts:
                self._say("fine", self._pick("fine", watts=watts, eta=eta), token,
                          supersede="battery-power")
        elif verdict == "slow":
            eta = _eta_phrase(snap.percent, snap.full_mwh,
                              self.smoothed_charge_mw() or snap.rate_mw,
                              _limit_target())
            self._say("slow", self._pick("slow", watts=watts or 0, eta=eta), token,
                      supersede="battery-power")
        elif verdict == "insufficient":
            w = watts or _watts(self.smoothed_draw_mw() or 0) or None
            text = (self._pick("insufficient", watts=w) if w else
                    "I'm afraid this power source may not suffice, sir - the "
                    "battery is still draining with it plugged in.")
            self._say("insufficient", text, token, supersede="battery-power")
        elif verdict == "marginal":
            self._say("marginal", self._pick("marginal"), token,
                      supersede="battery-power")
        elif verdict == "holding":
            self._say("holding", self._pick("holding", pct=pct), token,
                      supersede="battery-power")
        elif verdict == "stalled":
            self._say("stalled", self._pick("stalled", pct=pct), token,
                      supersede="battery-power")
        # full / unknown / no_ac: nothing worth a line here

    def _on_battery(self, now, snap):
        draw = self.smoothed_draw_mw()
        n = len(self.samples)
        if (self.unplug_said and not self.left_said and draw and n >= 3
                and now - self.epoch_t0 >= LEFT_SETTLE_S):
            left = fmt_duration(_left_seconds(snap.remaining_mwh, draw))
            if left:
                self.left_said = True
                self._say("left", self._pick("left", left=left),
                          f"battery:left:{self.epoch}", supersede="battery-power")
        if draw and draw >= HEAVY_DRAW_W * 1000.0:
            if self.heavy_since is None:
                self.heavy_since = now
            if not self.heavy_said and now - self.heavy_since >= HEAVY_DRAW_S:
                left = fmt_duration(_left_seconds(snap.remaining_mwh, draw))
                if left:
                    self.heavy_said = True
                    self._say("heavy", self._pick("heavy", watts=_watts(draw), left=left),
                              f"battery:heavy:{self.epoch}")
        else:
            self.heavy_since = None

    def _check_low(self, now, snap):
        pct = snap.percent
        if pct is None:
            return
        crossed = [t for t in self.low_armed if pct <= t]
        if not crossed:
            return
        t = min(crossed)
        self.low_armed -= {x for x in self.low_armed if x >= t}
        levels = _low_pcts()                  # highest first
        rank = levels.index(t) if t in levels else len(levels) - 1
        lowest = (t == levels[-1])
        kind = "low2" if lowest else ("low0" if rank == 0 else "low1")
        # The smoothed rate once it has settled, else Windows' own estimate
        # (never one raw post-unplug reading).
        draw = self.settled_draw_mw(now)
        left_s = (_left_seconds(snap.remaining_mwh, draw) if draw
                  else (snap.est_s if not snap.ac else None))
        left = fmt_duration(left_s) if left_s else ""
        left_txt = f" Roughly {left} left." if left else ""
        text = self._pick(kind, pct=_pct(pct), left=left_txt)
        if snap.ac:
            text += " And that's with the charger in."
        self._say(kind, text, f"battery:low:{t}:{self.epoch}", urgent=lowest,
                  supersede="battery-low")

    # ── drain-time check ──
    def still_valid(self, token):
        parts = str(token).split(":")
        if len(parts) < 3 or parts[0] != "battery":
            return True
        kind = parts[1]
        with self.lock:
            last, ac, epoch = self.last, self.ac, self.epoch
        if kind == "low":
            try:
                thr = int(parts[2])
            except ValueError:
                return True
            if last is None or last.percent is None:
                return True
            return (not _is_charging(last)) and last.percent <= thr + 2
        if kind not in _EPOCH_KINDS:
            # Not about one power session (a charge-mode answer, the flapping
            # connector line): nothing here makes it untrue. Checked BEFORE
            # any parse - a charge token's random tag can be all digits.
            return True
        try:
            said_epoch = int(parts[2])
        except ValueError:
            return True
        if said_epoch != epoch:
            return False
        if kind in ("plug", "verdict", "full"):
            return ac is True
        if kind in ("unplug", "left", "heavy"):
            return ac is False
        return True


_EPOCH_KINDS = frozenset({"plug", "verdict", "full", "unplug", "left", "heavy"})


def _pct(p):
    try:
        return int(round(float(p)))
    except (TypeError, ValueError):
        return 0


_MON = [None]
_THREAD_NAME = "battery-monitor"
_STOP = threading.Event()


def _announce(text, token, urgent=False, supersede=None):
    """Queue one proactive line through the monolith (its holds apply)."""
    bc = sys.modules.get("bobert_companion")
    fn = getattr(bc, "proactive_announce", None) if bc is not None else None
    if not urgent and not str(token).startswith(("battery:low:", "battery:charge:")):
        # Focus mode holds lines in a missed buffer recapped later WITHOUT a
        # still_valid check; a moment line (plugged in, the verdict, full,
        # time left) would be stale by then, so it is not handed over at all.
        try:
            fam = getattr(bc, "focus_mode_active", None) if bc is not None else None
            if callable(fam) and fam():
                print(f"  [battery] (focus mode - not queued) {text}")
                return
        except Exception:
            pass
    print(f"  [battery] {text}")
    if callable(fn):
        fn(text, source="battery", dedupe_key=token, still_valid=token,
           urgent=bool(urgent), supersede=supersede)


def speech_still_valid(token):
    """Drain-time check (bobert_companion._queued_skill_line_stale): False =
    the line is about a state that has changed since; drop it. True when the
    monitor is not running (nothing to judge with) or on any doubt."""
    try:
        mon = _MON[0]
        return True if mon is None else bool(mon.still_valid(token))
    except Exception:
        return True


def monitor_active():
    """True while this process's battery monitor thread is alive."""
    try:
        return any(t.name == _THREAD_NAME and t.is_alive()
                   for t in threading.enumerate())
    except Exception:
        return False


def battery_monitor_owns():
    """skills/system_pulse asks this before its own low-battery line: True
    only while the monitor thread is alive, has taken its baseline and is
    switched on (BATTERY_MONITOR_ENABLED, read live)."""
    try:
        mon = _MON[0]
        return (mon is not None and mon.started and monitor_active()
                and bool(_cfg("BATTERY_MONITOR_ENABLED")))
    except Exception:
        return False


def _monitor_loop(mon):
    mon.tick()                                  # the silent baseline
    _report()                                   # warm the health cache
    while True:
        gap = _cfg_float("BATTERY_POLL_S", 5.0, 300.0)
        if _STOP.wait(gap):
            return
        mon.tick()


# ════════════════════════════════════════════════════════════════════════════
#  Caches + persisted state
# ════════════════════════════════════════════════════════════════════════════

_cache_lock = threading.Lock()
_REPORT = {"at": None, "value": None}
_DELL = {"at": None, "value": None}


def _report(refresh=False):
    with _cache_lock:
        at = _REPORT["at"]
        # A failed read (None) is retried soon; one busy boot must not cost
        # the health data for a day.
        life = REPORT_CACHE_S if _REPORT["value"] is not None else REPORT_FAIL_CACHE_S
        if not refresh and at is not None and _clock() - at < life:
            return _REPORT["value"]
    try:
        val = provider().battery_report()
    except Exception:
        val = None
    with _cache_lock:
        _REPORT["at"], _REPORT["value"] = _clock(), val
    return val


def _report_cached():
    with _cache_lock:
        return _REPORT["value"]


def _dell(refresh=False):
    with _cache_lock:
        at = _DELL["at"]
        if not refresh and at is not None and _clock() - at < CHARGE_CACHE_S:
            return _DELL["value"]
    try:
        val = provider().dell_charge()
    except Exception:
        val = None
    with _cache_lock:
        _DELL["at"], _DELL["value"] = _clock(), val
    return val


def _limit_target():
    """The charge target the firmware stops at, from the CACHED Dell read
    only (never a fresh PowerShell from the monitor): Custom's stop, else 100."""
    with _cache_lock:
        d = _DELL["value"]
    try:
        if d and d.get("ok") and d.get("mode") == "Custom" and d.get("stop"):
            return int(d["stop"]["value"])
    except Exception:
        pass
    return 100


def _hold_floor():
    """Below this, not charging on the mains is the adapter, not a limit:
    the Custom start from the CACHED Dell read (Dell resumes charging below
    it), else HOLD_MIN_PCT."""
    with _cache_lock:
        d = _DELL["value"]
    try:
        if d and d.get("ok") and d.get("mode") == "Custom" and d.get("start"):
            return max(HOLD_MIN_PCT, int(d["start"]["value"]))
    except Exception:
        pass
    return HOLD_MIN_PCT


def _state_path():
    try:
        from core.paths import data_file
        return data_file(STATE_FILE_NAME)
    except Exception:  # pragma: no cover - core.paths is in-tree
        return os.path.join(_PROJECT_DIR, "data", STATE_FILE_NAME)


_state_lock = threading.Lock()


def _load_state():
    try:
        with open(_state_path(), "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_state(state):
    try:
        _atomic_write_json(_state_path(), state)
        return True
    except Exception as e:
        print(f"  [battery] state save failed: {type(e).__name__}")
        return False


def _guid_or_none(v):
    v = str(v or "").lower()
    return v if _GUID_RE.match(v) else None


def _pm_state(state):
    """The saved power-mode pin, or None (persisted state is input: a
    malformed entry reads as no pin)."""
    pm = state.get("power_mode") if isinstance(state, dict) else None
    if isinstance(pm, dict) and pm.get("mode") in _MODE_TARGETS:
        return pm
    return None


# ════════════════════════════════════════════════════════════════════════════
#  Actions
# ════════════════════════════════════════════════════════════════════════════

_NO_BATTERY = "No battery here, sir - this machine runs on mains."


def _read_now():
    try:
        return provider().read()
    except Exception:
        return None


def _ups_tail():
    try:
        u = provider().ups()
    except Exception:
        u = None
    if not u or not u.get("status"):
        return ""
    charge = u.get("charge")
    mins = u.get("minutes")
    bits = []
    if charge is not None:
        bits.append(f"{int(round(charge))} percent")
    if mins:
        bits.append(f"about {fmt_duration(mins * 60.0)} in reserve")
    detail = ", ".join(bits)
    if u["status"] == "ONBATT":
        return (" Mind you, the UPS is running on its battery right now"
                + (f" - {detail}." if detail else "."))
    if u["status"] == "ONLINE":
        return " The UPS behind it is online" + (f" at {detail}." if detail else ".")
    return ""


def _no_battery_line():
    return _NO_BATTERY + _ups_tail()


def _mon_samples_for(snap):
    """The monitor's samples of the CURRENT plug session (same AC state)."""
    mon = _MON[0]
    if mon is None or not monitor_active():
        return []
    if mon.ac is not bool(snap.ac):
        return []
    return mon.session_samples()


def _health_note():
    rep = _report_cached()
    try:
        if rep and rep.get("design_mwh") and rep.get("full_mwh"):
            h = int(round(100.0 * rep["full_mwh"] / rep["design_mwh"]))
            if h < HEALTH_NOTE_PCT:
                return (f" For what it's worth, it now holds {h} percent of its "
                        f"original capacity.")
    except Exception:
        pass
    return ""


def battery_status(_arg=""):
    snap = _read_now()
    if snap is None or not snap.present:
        return _no_battery_line()
    if _report_cached() is None:
        _report()
    if snap.percent is None:
        # Never "0 percent" for a charge Windows isn't reporting.
        where = "on the mains" if snap.ac else "on internal power"
        return (f"I can't read the charge level just now, sir - Windows isn't "
                f"reporting it. We're {where}.")
    pct = _pct(snap.percent)
    mon = _MON[0] if monitor_active() else None
    if not snap.ac:
        # The monitor's smoothed rate only once it has settled (several
        # readings into this unplugged session); until then Windows' own
        # estimate, never one noisy post-unplug sample.
        smoothed = mon.settled_draw_mw() if mon and mon.ac is False else None
        draw = smoothed
        if draw is None and snap.rate_mw and snap.rate_mw < 0:
            draw = float(-snap.rate_mw)
        left_s = _left_seconds(snap.remaining_mwh, smoothed) if smoothed else snap.est_s
        line = f"Battery at {pct} percent, sir, on internal power"
        left = fmt_duration(left_s) if left_s else ""
        if draw and left:
            line += f" - drawing about {_watts(draw)} watts, so roughly {left} left."
        elif left:
            line += f", roughly {left} left."
        elif draw:
            line += f", drawing about {_watts(draw)} watts."
        else:
            line += "."
        return line + _health_note()
    now = _clock()
    samples = _mon_samples_for(snap) + [_sample(now, snap)]
    check_s = _cfg_float("BATTERY_CHARGER_CHECK_S", 10.0, 600.0)
    verdict, watts, sustained = judge(samples, now, check_s, _hold_floor())
    if verdict in ("fine", "slow"):
        rate = ((mon.settled_charge_mw() if mon and mon.ac is True else None)
                or snap.rate_mw)
        eta = _eta_phrase(snap.percent, snap.full_mwh, rate, _limit_target())
        w = f" at {watts} watts" if watts else ""
        line = f"Battery at {pct} percent and charging{w}, sir{eta}."
        if verdict == "slow":
            line += " Rather slowly - a lower-powered charger, I suspect."
    elif verdict == "full":
        line = f"Fully charged at {pct} percent, sir, and on the mains."
    elif verdict == "holding":
        line = (f"Battery at {pct} percent, sir, plugged in and holding - "
                f"the charge limit, not the charger.")
    elif verdict == "stalled" and sustained:
        line = (f"Battery at {pct} percent, sir - plugged in, but not charging. "
                f"That low, the adapter is probably only covering the load; "
                f"this power source may not suffice.")
    elif verdict == "stalled":
        line = (f"Battery at {pct} percent, sir - plugged in, but not charging "
                f"just yet. It may only be settling after the plug-in; if it "
                f"stays put, this power source may not suffice.")
    elif verdict in ("insufficient", "marginal"):
        w = f" about {watts} watts" if watts else ""
        if sustained:
            line = (f"Battery at {pct} percent, sir - plugged in, but still "
                    f"losing{w}. This power source may not suffice.")
        else:
            line = (f"Battery at {pct} percent, sir - plugged in, but losing{w} "
                    f"at the moment. If that keeps up, this power source may "
                    f"not suffice.")
    else:
        line = f"Battery at {pct} percent, sir, on the mains."
    return line + _health_note()


def battery_health(_arg=""):
    snap = _read_now()
    if snap is None or not snap.present:
        return _no_battery_line()
    rep = _report()
    if rep and rep.get("design_mwh") and rep.get("full_mwh"):
        full_wh = rep["full_mwh"] / 1000.0
        design_wh = rep["design_mwh"] / 1000.0
        h = int(round(100.0 * rep["full_mwh"] / rep["design_mwh"]))
        line = (f"The battery holds {_wh(full_wh)} watt-hours against "
                f"{_wh(design_wh)} when new, sir - {h} percent health.")
        chem, maker = rep.get("chemistry"), rep.get("maker")
        if chem and maker:
            line += f" It's a {chem} pack made by {maker}."
        elif chem:
            line += f" It's a {chem} pack."
        elif maker:
            line += f" Made by {maker}."
        if rep.get("cycles"):
            line += f" {rep['cycles']} charge cycles so far."
        if h < 60:
            line += " That's worn enough that a replacement is worth considering."
        elif h < HEALTH_NOTE_PCT:
            line += " Noticeably worn, but serviceable."
        return line
    if snap.full_mwh:
        return (f"The battery's full charge is {_wh(snap.full_mwh / 1000.0)} "
                f"watt-hours, sir; I couldn't read its original design capacity "
                f"to compare.")
    return "I couldn't read the battery's health just now, sir."


def _wh(x):
    s = f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s


_CHARGER_LINES = {
    "fine": "The charger's keeping up nicely, sir - {watts} watts into the battery{eta}.",
    "slow": ("It's charging, sir, but slowly - {watts} watts{eta}. A lower-powered "
             "charger, I suspect; the full-power adapter would be quicker."),
    "insufficient": ("I'm afraid this power source may not suffice, sir - the "
                     "battery is still losing about {watts} watts with it plugged "
                     "in{span}. The full-power adapter would cover it."),
    "marginal": ("It's only just keeping up, sir - the battery dips whenever the "
                 "load rises. This power source may not suffice when I'm "
                 "working hard."),
    "holding": ("The charger's fine, sir - the battery is holding at {pct} percent "
                "because of the charge limit, not for want of power."),
    "stalled": ("Plugged in, sir, but the battery isn't charging at {pct} percent. "
                "That low, it's more likely the adapter than the charge limit - "
                "this power source may not suffice."),
    "full": "The battery is full, sir, and the charger is carrying the load.",
    "unknown": ("I can't get a clear reading from the charger yet, sir - give it "
                "a minute and ask again."),
}


def charger_check(_arg=""):
    snap = _read_now()
    if snap is None or not snap.present:
        return _no_battery_line()
    if not snap.ac:
        return ("You're on battery, sir - plug the charger in and ask me again; "
                "I need it connected to judge it.")
    check_s = _cfg_float("BATTERY_CHARGER_CHECK_S", 10.0, 600.0)
    samples = _mon_samples_for(snap)
    now = _clock()
    if not samples or now - samples[0].t < check_s:
        # Not enough history: watch it for a few seconds ourselves.
        samples = list(samples)
        for i in range(CHARGER_SAMPLES):
            if i:
                _sleep(CHARGER_SAMPLE_GAP_S)
            s = _read_now()
            if s is None or not s.present:
                break
            if not s.ac:
                return "The charger came out while I was checking it, sir."
            samples.append(_sample(_clock(), s))
        now = _clock()
        snap = _read_now() or snap
    verdict, watts, sustained = judge(samples, now, check_s, _hold_floor())
    pct = _pct(samples[-1].percent if samples else snap.percent)
    mon = _MON[0] if monitor_active() else None
    rate = ((mon.settled_charge_mw() if mon and mon.ac is True else None)
            or snap.rate_mw)
    eta = _eta_phrase(snap.percent, snap.full_mwh, rate, _limit_target())
    if verdict == "no_ac":
        return "You're on battery, sir - nothing plugged in to judge."
    if verdict in ("fine", "slow") and not watts:
        verdict = "unknown"
    if verdict == "stalled" and not sustained:
        # Neither charging nor draining: "still drawing on the battery"
        # would be false, so it gets its own hedge.
        return ("It isn't charging just yet, sir, though it may only be "
                "settling after being plugged in. If it stays put, this power "
                "source may not suffice to charge it; ask me again in a minute "
                "and I'll have a proper look.")
    if verdict in ("insufficient", "marginal") and not sustained:
        # A few seconds of readings - often right after the plug-in, while
        # the battery driver still reports discharging - say nothing certain
        # about the adapter: hedge, as battery_status does.
        w = f" about {watts} watts" if watts else ""
        return (f"It's still drawing on the battery at the moment, sir -{w} with "
                f"the charger in - though it may only be settling after being "
                f"plugged in. If that keeps up, this power source may not "
                f"suffice; ask me again in a minute and I'll have a proper look.")
    if verdict == "insufficient" and not watts:
        return ("I'm afraid this power source may not suffice, sir - the battery "
                "is still draining with it plugged in.")
    span = f" for the last {int(check_s)} seconds" if sustained else ""
    return _CHARGER_LINES.get(verdict, _CHARGER_LINES["unknown"]).format(
        watts=watts, eta=eta, pct=pct, span=span)


# ── power_mode ──────────────────────────────────────────────────────────────

def _bc():
    return sys.modules.get("bobert_companion")


def _plan_name(guid):
    return _PLAN_NAMES.get(str(guid or "").lower(), "a custom plan")


# The small local brain often copies his words into the argument, so these
# parsers are the safety backstop, built as an ALLOW-LIST: a setting is
# CHANGED only when the whole request (after the wake word, filler and a
# polite lead are removed) is one of a small set of plain command shapes -
# "performance", "set it to balanced", "turn battery saver on", "limit
# charging to 80". Anything else - a question, a remark ("the battery is
# draining too fast"), a negation ("stop express charging", "turn of
# performance mode"), a self-correction ("80 actually 90"), a floor ("keep it
# above 80") - matches no shape, so it is a status read or a question back,
# never a write. (v3.0.28: two review rounds showed that reading free text
# by keywords keeps writing the opposite of what was asked.)

# Every apostrophe look-alike speech-to-text or an LLM may emit.
_APOSTROPHES_RE = re.compile("[‘’‚‛ʻʼʽ`´′＇]")
_NORM_MAX = 400          # longer arguments are cut: no pattern ever sees more
_RAW_MAX = 20000         # a longer raw argument is never a plain command

# Wake word, filler and politeness that can lead a copied utterance.
_LEAD_FILLER_RE = re.compile(
    r"^(?:(?:hey|hi|hello|ok|okay|so|and|um+|uh+|uhm|er+|erm|hm+|well|right|"
    r"oh|alright|all\s+right|jarvis|please|now|then|also|actually|just|yo|"
    r"yes|yeah|yep|sure|certainly)"
    r"(?:\s+|$))+")
_TAIL_FILLER_RE = re.compile(
    r"(?:\s+(?:please|now|thanks|thank\s+you|for\s+me|jarvis|sir|right\s+now|"
    r"if\s+you\s+can|if\s+you\s+could|when\s+you\s+can|ok|okay))+$")


def _norm(t):
    """Lower-case, NFKC (full-width digits and punctuation become ASCII),
    apostrophe look-alikes straightened, a dash between two numbers read as
    'to', every other non-word character a space, then a leading wake word
    or filler ('hey jarvis', 'um', 'so', 'please') removed. Never raises."""
    if not isinstance(t, str):
        t = "" if t is None else str(t)
    # Whitespace is collapsed over the WHOLE argument before any cut, so
    # padding can never push the end of a request ("... actually 90") past it.
    s = re.sub(r"\s+", " ", t[:_RAW_MAX])
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s[:_NORM_MAX * 4]))
    s = s.strip()[:_NORM_MAX].lower()
    s = _APOSTROPHES_RE.sub("'", s)
    s = re.sub(r"(?<=\d)\s*[-‐-―]\s*(?=\d)", " to ", s)
    s = s.replace("%", " percent ")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return _LEAD_FILLER_RE.sub("", s).strip()


_POLITE_FILLER = (r"(?:(?:please|kindly|just|maybe|perhaps|possibly|"
                  r"go\s+ahead\s+and)\s+)*")
# A polite or wanting lead: "can you", "could you maybe", "would you mind",
# "i want", "i'd like", "how about", "go ahead and", "let's".
_REQ_PREFIX_RE = re.compile(
    r"^(?:(?:would|do)\s+you\s+mind\s+"          # before "would you ..."
    r"|(?:can|could|will|would)\s+(?:you|u|ya)\s+" + _POLITE_FILLER +
    r"|i(?:\s+(?:want|need|would\s+like|d\s+like|wanna)|'d\s+like)\s+(?:you\s+)?(?:to\s+)?"
    r"|id\s+like\s+(?:you\s+)?(?:to\s+)?"
    r"|how\s+about\s+|go\s+ahead\s+and\s+|let'?s\s+)")


# ONE CLAUSE ONLY. A plain command is a single clause: "limit charging to
# 80", "turn battery saver on". Speech-to-text punctuates a correction or a
# second thought - "No, limit charging", "um, stop, battery saver", "Don't!
# Limit it.", "limit 80, actually 90", "performance - actually balanced" - so
# once the wake word / filler lead (with its own punctuation) and a trailing
# ", please" are gone, the request may hold ONLY letters, digits, spaces, an
# in-word apostrophe or hyphen, a decimal point and '%'. ANY other character
# - a comma, a bullet, '/', '>', '+', an ideographic full stop, a minus sign
# - means it is not a plain command: never a write. A '?' anywhere is a
# question (never a write), except one '?' ending a polite request ("can you
# turn on battery saver?"). An allow-list of characters, not a list of
# punctuation: v3.0.28 review rounds 3-5 showed every list leaked.
_NEVER = "\x00"          # a core no shape can match
_LEAD_WORDS = (r"(?:hey|hi|hello|ok|okay|so|and|um+|uh+|uhm|er+|erm|hm+|well|"
               r"right|oh|alright|all\s+right|jarvis|please|now|then|also|just|yo|"
               r"yes|yeah|yep|sure|certainly)")
_SEP = r"[\s,.;:!…‐-―-]"      # what may follow a lead word
_PUNCT_LEAD_RE = re.compile(r"^(?:" + _LEAD_WORDS + r"(?:" + _SEP + r"+|$))+")
_PUNCT_TAIL_RE = re.compile(
    r"(?:[\s,;:‐-―-]+(?:please|now|thanks|thank\s+you|for\s+me|jarvis|"
    r"sir|right\s+now|if\s+you\s+can|if\s+you\s+could|when\s+you\s+can|ok|okay))+"
    r"[\s.!…]*$")
# The ONLY characters a plain command may keep once the allowed joiners
# (decimal point, letter-hyphen-letter) are taken out.
_PLAIN_CHARS_RE = re.compile(r"[a-z0-9' %]*")


def _clean(t):
    """NFKC, lower-case, apostrophe look-alikes straightened, whitespace
    collapsed - with NO length cut (the caller judges the length), and a
    wrapping quote (any quote that is not an apostrophe inside a word) or a
    round / square / curly bracket made a space. Never raises."""
    if not isinstance(t, str):
        t = "" if t is None else str(t)
    # Whitespace collapsed over the whole argument BEFORE the cut (round 8:
    # 1,600 spaces pushed "- no, wait, leave it off" past it).
    s = re.sub(r"\s+", " ", t[:_RAW_MAX])
    s = unicodedata.normalize("NFKC", s[:_NORM_MAX * 4]).lower()
    s = _APOSTROPHES_RE.sub("'", s)
    s = re.sub(r"'(?![a-z])|(?<![a-z])'|[\"()\[\]{}\u00ab\u00bb\u201c\u201d\u201e]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _core(t):
    """The request with its wake word, filler, polite lead and trailing
    'please' / 'now' / 'thanks' removed - what the allow-lists match. More
    than one clause, any character outside the plain set, a question mark,
    or more than _NORM_MAX characters after NFKC gives _NEVER: never a
    write."""
    if isinstance(t, str) and len(t) > _RAW_MAX:
        return _NEVER
    s = _clean(t)
    if len(s) > _NORM_MAX:
        return _NEVER
    if "?" in s:
        # Only one '?', at the very end, on a polite request.
        if not (s.count("?") == 1 and s.endswith("?")
                and _POLITE_LEAD_RE.search(_norm(s))):
            return _NEVER
        s = s[:-1].rstrip()
    s = re.sub(r"\ba\.\s?c\.?(?=\s|$)", "ac", s)                       # "A.C."
    s = re.sub(r"(?<=\d)\s*%?\s*[-‐-―]\s*(?=\d)", " to ", s)   # 60-80, 60%-80%
    s = _PUNCT_LEAD_RE.sub("", s).strip()
    s = _PUNCT_TAIL_RE.sub("", s).strip()
    s = re.sub(r"[.!…\s]+$", "", s)                                 # one final stop
    joined = re.sub(r"(?<=\d)\.(?=\d)|(?<=[a-z])-(?=[a-z])", " ", s)
    if not _PLAIN_CHARS_RE.fullmatch(joined):
        return _NEVER
    s = joined.replace("%", " percent ")
    s = re.sub(r"\s+", " ", s).strip()
    prev = None
    while prev != s:
        prev = s
        s = _REQ_PREFIX_RE.sub("", s).strip()
        s = _LEAD_FILLER_RE.sub("", s).strip()
    return _TAIL_FILLER_RE.sub("", s).strip()


# A question asked inside a sentence ("tell me if...", "let me know
# whether..."), or a tag question at the end ("...is on, right").
_EMBEDDED_QUESTION_RE = re.compile(
    r"\b(?:tell\s+me|let\s+me\s+know|i\s+wonder|wondering|curious|any\s+idea|"
    r"check|see|find\s+out|know|ask|confirm|show\s+me)\s+(?:if|whether)\b"
    r"|\b(?:right|correct|isn'?t\s+it|is\s+it|aren'?t\s+we|am\s+i|yeah)$")
_QUESTION_RE = re.compile(
    r"^(?!do\s+not\b|have\s+it\b|how\s+about\b)"
    r"(?:is|isn'?t|are|aren'?t|am|was|were|does|doesn'?t|do|did|has|have|had|"
    r"what|what'?s|whats|which|how|how'?s|hows|why|when|where|who|can|could|"
    r"will|would|should|shall|may|might)\b")
# A polite request is a request even with a question mark on it.
_POLITE_LEAD_RE = re.compile(
    r"^(?:(?:would|do)\s+you\s+mind\s+\w+ing\b"
    r"|(?:can|could|will|would)\s+(?:you|u|ya)\s+" + _POLITE_FILLER +
    r"(?:set|switch|turn|put|change|limit|cap|make|enable|disable|activate|"
    r"deactivate|go|move|use|stop|start|charge|flip|bump|drop|remove|take|get|"
    r"keep|hold|lower|raise|give|bring|swap|restore|undo|revert|reset|apply|"
    r"let|kill|end|exit|quit|cancel)\b)")


def _is_question(t):
    """A status question. Chooses between a status read and a question back
    only - _core never lets a '?' write either way. A '?' ANYWHERE (after
    NFKC: U+FE56, U+2047 ... become '?') is a question, except one '?' that
    ends a polite request."""
    c = _clean(t)
    s = _norm(t)
    if _EMBEDDED_QUESTION_RE.search(s):
        return True
    polite = bool(_POLITE_LEAD_RE.search(s))
    if "?" in c or re.search("[‽؟⸮¿]", c):
        return not (polite and c.count("?") == 1 and c.endswith("?"))
    if polite:
        return False
    return bool(_QUESTION_RE.search(s))


# Words that name what he does NOT want (only to word the question back).
_NEGATION_RE = re.compile(
    r"\b(?:off|disable\w*|deactivate\w*|stop\w*|quit\w*|exit\w*|leave|"
    r"leaving|end|ending|kill\w*|cancel\w*|abort\w*|don'?t|dont|do\s+not|"
    r"doesn'?t|not|never|nope|no\s+more|get\s+rid\s+of|undo|revert|drop|ditch|"
    r"pause|done\s+with|enough|hate)\b"
    r"|\b(?:get|take|come|switch|move|go|back)\s+(?:me\s+|it\s+)?out\s+of\b"
    r"|\b(?:turn|switch|shut)\s+(?:\w+\s+){0,3}?of\b")   # "turn of" = "turn off"


def _is_negated(t):
    return bool(_NEGATION_RE.search(_norm(t)))


# ── the power-mode allow-list ──
_PM_OBJ = (r"(?:it\s+|the\s+laptop\s+|the\s+pc\s+|the\s+computer\s+|windows\s+|"
           r"the\s+power\s+mode\s+|power\s+mode\s+|the\s+power\s+plan\s+|"
           r"power\s+plan\s+|the\s+mode\s+)?(?:back\s+)?")
# "set X" names the value; "switch / change / turn / move / put / go X" names
# the THING being changed ("change performance mode", or "turn performance
# mode" with its "off" cut off), so those verbs need a target preposition.
_PM_SET_VERB = (
    r"(?:(?:set|setting)\s+" + _PM_OBJ +
    r"(?:to\s+|into\s+|in\s+|on\s+|onto\s+|over\s+to\s+)?"
    r"|(?:switch|switching|change|changing|put|putting|go|going|move|moving|"
    r"turn|turning)\s+" + _PM_OBJ + r"(?:to|into|in|on|onto|over\s+to)\s+"
    r"|(?:use|using|enable|enabling|activate|activating|turn\s+on|turning\s+on|"
    r"switch\s+on|pick|choose|select)\s+"
    r"|(?:go\s+)?back\s+to\s+)")
_PM_WORDS = (
    ("efficiency", r"(?:best\s+)?(?:power\s+)?efficiency|efficient|eco|"
                   r"battery\s+saver|saver|"
                   r"(?:max(?:imum)?\s+)?(?:power|battery)\s+saving|"
                   r"(?:max(?:imum)?|best)\s+battery"
                   r"(?:\s+life)?|(?:max(?:imum)?\s+)?battery\s+life"),
    ("balanced", r"balanced|balance|recommended|default"),
    ("performance", r"(?:best\s+|high\s+|max(?:imum)?\s+|full\s+|top\s+)?"
                    r"performance|turbo"),
)
# No "... while I'm on battery" / "... on the charger": the mode is applied
# at once to the current source, so a condition naming another is asked back.
_PM_TAIL = r"(?:\s+(?:mode|plan|power\s+mode|power\s+plan|setting|profile))?"
_PM_SHAPES = tuple(
    (mode, re.compile(r"(?:" + _PM_SET_VERB + r")?(?:the\s+)?(?:" + words + r")"
                      + _PM_TAIL))
    for mode, words in _PM_WORDS)
_PM_UNDO_RE = re.compile(
    r"(?:undo|revert|reset|restore)(?:\s+(?:the\s+)?(?:power\s+(?:mode|plan)|"
    r"that|it|the\s+change|the\s+last\s+change|my\s+change|that\s+change|"
    r"this\s+change|that\s+last\s+change))?"
    r"|put\s+(?:the\s+)?(?:power\s+(?:mode|plan)|it)\s+back"
    r"|(?:go|set\s+it|put\s+it|switch)\s+back(?:\s+to\s+(?:how|what)\s+it\s+was)?"
    r"|back|undo")


def _parse_mode(arg):
    """status / efficiency / balanced / performance / undo, or "" (ask).
    A change only for a whole request on the allow-list (_PM_SHAPES,
    _PM_UNDO_RE); a question reads the mode; anything else asks which."""
    t = _norm(arg)
    if not t or _is_question(arg) or re.search(
            r"\b(?:status|current|check|tell\s+me|show\s+me)\b", t):
        return "status"
    core = _core(arg)
    for mode, rx in _PM_SHAPES:
        if rx.fullmatch(core):
            return mode
    if _PM_UNDO_RE.fullmatch(core):
        return "undo"
    return ""


def _power_status_line(prov):
    scheme = (prov.active_scheme() or "").lower()
    if not scheme:
        return "I can't read the Windows power plan just now, sir."
    eff = (prov.overlay_effective() or "").lower()
    pin = (_pm_state(_load_state()) or {}).get("mode")
    if scheme == PLAN_HIGH_PERF:
        line = ("Windows is on the High performance plan, sir - flat out. The "
                "power-mode slider has no effect on that plan")
        bc = _bc()
        prior = getattr(bc, "_prior_power_plan_guid", None) if bc is not None else None
        if not pin and prior and str(prior).lower() != PLAN_HIGH_PERF:
            line += ("; I switch to it while I'm running and put your own plan "
                     "back when I close")
        return line + "."
    name = _plan_name(scheme)
    over = _OVERLAY_NAMES.get(eff)
    if scheme == PLAN_BALANCED:
        return (f"Windows is on the Balanced plan with the power mode at "
                f"{over or 'balanced'}, sir.")
    if over and eff != OVERLAY_BALANCED:
        return f"Windows is on {name}, power mode {over}, sir."
    return f"Windows is on {name}, sir."


def power_mode(arg=""):
    mode = _parse_mode(arg)
    prov = provider()
    if mode == "status":
        return _power_status_line(prov)
    if not mode:
        if _is_negated(arg):
            return ("Turn it off in favour of which, sir - efficiency, balanced or "
                    "performance? Or 'undo the power mode' to put back what was "
                    "there before.")
        return ("Which power mode, sir - efficiency, balanced or performance? "
                "Or 'undo' to put it back.")
    snap = _read_now()
    if mode != "undo" and (snap is None or not snap.present):
        # A desktop (no battery): its power plan is JARVIS's own boot / shut-
        # down business, and "low power mode" there means game mode.
        return ("No battery here, sir - this machine runs on mains, so I'll leave "
                "its power plan as it is.")
    with _state_lock:
        if mode == "undo":
            return _power_undo(prov)
        return _power_set(prov, mode, snap)


def _power_set(prov, mode, snap=None):
    target_plan, target_overlay = _MODE_TARGETS[mode]
    before_plan = (prov.active_scheme() or "").lower()
    before_overlay = (prov.overlay_actual() or "").lower()
    if not before_plan:
        return "I can't read the Windows power plan just now, sir, so I've left it alone."
    # While battery saver is on, Windows forces the EFFECTIVE overlay to best
    # power efficiency whatever is chosen, so the choice is judged by the
    # ACTUAL (chosen) overlay then.
    saver_on = bool(snap is not None and snap.saver)

    def overlay_now():
        return ((prov.overlay_actual() if saver_on else prov.overlay_effective())
                or "").lower()
    if before_plan == target_plan and (target_overlay is None
                                       or overlay_now() == target_overlay):
        return f"It's already on {_MODE_WORDS[mode]}, sir."
    ok = True
    if before_plan != target_plan:
        ok = prov.set_active_scheme(target_plan) and ok
    if ok and target_overlay is not None:
        ok = prov.set_overlay(target_overlay) and ok
    after_plan = (prov.active_scheme() or "").lower()
    if not ok or after_plan != target_plan or (
            target_overlay is not None and overlay_now() != target_overlay):
        return "Windows didn't take the change, sir. " + _power_status_line(prov)
    state = _load_state()
    pm = _pm_state(state)
    bc = _bc()
    if not pm:
        # First change: remember what to undo to, and what JARVIS's own
        # shutdown restore was going to put back.
        prior = getattr(bc, "_prior_power_plan_guid", None) if bc is not None else None
        pm = {"previous": {"plan": before_plan, "overlay": before_overlay or None},
              "jarvis_prior": _guid_or_none(prior)}
    pm["mode"] = mode
    pm["ts"] = _wall()
    # Windows 11 may keep separate plugged-in and on-battery power modes; the
    # overlay was set for the CURRENT source only. The monitor applies the
    # same choice once on the other source (_extend_power_pin).
    pm["applied_on"] = ["ac" if (snap is not None and snap.ac) else "dc"]
    state["power_mode"] = pm
    _save_state(state)
    if bc is not None and hasattr(bc, "_prior_power_plan_guid"):
        # His choice stands: JARVIS's shutdown restore must not undo it.
        bc._prior_power_plan_guid = None
    line = f"Power mode set to {_MODE_WORDS[mode]}, sir."
    if before_plan == PLAN_HIGH_PERF and target_plan == PLAN_BALANCED:
        line += (" Windows was on High performance, where the slider does "
                 "nothing, so I've moved it to the Balanced plan for this.")
    elif target_plan == PLAN_HIGH_PERF and before_plan != PLAN_HIGH_PERF:
        line += " That's the High performance plan."
    if saver_on and target_overlay not in (None, OVERLAY_EFFICIENCY):
        line += (" Battery saver is on, though, and holds Windows at best power "
                 "efficiency until it goes off.")
    return line + " Say 'undo the power mode' to put it back."


def _extend_power_pin(prov, ac):
    """On a power-source change (the monitor): a power mode sir pinned with
    an overlay, applied so far only on the other source, is applied on this
    one too - once per source per pin, so a later choice of his own on the
    Windows slider is never overridden. Returns True when it set it."""
    src = "ac" if ac else "dc"
    with _state_lock:
        state = _load_state()
        pm = _pm_state(state)
        if not pm:
            return False
        applied = pm.get("applied_on") if isinstance(pm.get("applied_on"), list) else []
        applied = [a for a in applied if a in ("ac", "dc")]
        if src in applied:
            return False
        pm["applied_on"] = applied + [src]
        state["power_mode"] = pm
        target_plan, target_overlay = _MODE_TARGETS[pm["mode"]]
        did = False
        if (target_overlay is not None
                and (prov.active_scheme() or "").lower() == target_plan
                and (prov.overlay_actual() or "").lower() != target_overlay):
            did = bool(prov.set_overlay(target_overlay))
            print(f"  [battery] power mode '{pm['mode']}' applied on "
                  f"{'mains' if ac else 'battery'} too: {'ok' if did else 'refused'}")
        _save_state(state)
        return did


def _power_undo(prov):
    state = _load_state()
    pm = _pm_state(state)
    if not pm:
        return "I haven't changed the power mode, sir - there's nothing to undo."
    prev = pm.get("previous") if isinstance(pm.get("previous"), dict) else {}
    plan = _guid_or_none(prev.get("plan"))
    overlay = _guid_or_none(prev.get("overlay"))
    ok = True
    if plan and (prov.active_scheme() or "").lower() != plan:
        ok = prov.set_active_scheme(plan) and ok
    if ok and overlay is not None:
        ok = prov.set_overlay(overlay) and ok
    if not ok:
        return ("I couldn't put the power mode back, sir - Windows refused it. "
                + _power_status_line(prov))
    state.pop("power_mode", None)
    _save_state(state)
    bc = _bc()
    if bc is not None and hasattr(bc, "_prior_power_plan_guid"):
        bc._prior_power_plan_guid = _guid_or_none(pm.get("jarvis_prior"))
    return "Power mode put back, sir. " + _power_status_line(prov)


# ── battery_saver ───────────────────────────────────────────────────────────

# ── the battery-saver allow-list ──
_SAVER_NAMED = r"(?:the\s+)?(?:battery|energy|power)\s+saver(?:\s+mode)?|(?:the\s+)?saver"
_SAVER_OBJ = r"(?:" + _SAVER_NAMED + r"|it)"
_SAVER_SWITCH = r"(?:turn|turning|switch|switching|flip|flipping|put|putting)"
_SAVER_ON_RE = re.compile(
    r"on"
    r"|" + _SAVER_SWITCH + r"\s+on\s+" + _SAVER_OBJ +
    r"|" + _SAVER_SWITCH + r"\s+" + _SAVER_OBJ + r"\s+(?:back\s+)?on"
    r"|(?:enable|enabling|activate|activating|start|starting|use|using)\s+" + _SAVER_OBJ +
    r"|(?:" + _SAVER_NAMED + r")\s+on"
    r"|(?:keep|leave)\s+" + _SAVER_OBJ + r"\s+on")
_SAVER_OFF_RE = re.compile(
    r"off"
    r"|(?:" + _SAVER_SWITCH + r"|shut|shutting)\s+off\s+" + _SAVER_OBJ +
    r"|(?:" + _SAVER_SWITCH + r"|shut|shutting)\s+" + _SAVER_OBJ + r"\s+off"
    r"|(?:disable|disabling|deactivate|deactivating|stop|stopping|kill|end|exit|"
    r"quit|cancel)\s+" + _SAVER_OBJ +
    r"|(?:get|come)\s+out\s+of\s+(?:" + _SAVER_NAMED + r")"
    r"|(?:" + _SAVER_NAMED + r")\s+off"
    r"|no\s+more\s+(?:" + _SAVER_NAMED + r")"
    r"|(?:keep|leave)\s+" + _SAVER_OBJ + r"\s+off")


def _parse_onoff(arg):
    """status / on / off, or "" (not understood: read it, say it was left).
    A change only for a whole request on the allow-list (_SAVER_ON_RE /
    _SAVER_OFF_RE: "on", "turn battery saver on", "disable it" ...). A
    question is status; anything else - "keeps coming on", "turn it on at 20
    percent", "leave it alone", "no, battery saver" - is "", never a set."""
    if not _norm(arg) or _is_question(arg) or re.search(
            r"\b(?:status|check|tell\s+me|show\s+me)\b", _norm(arg)):
        return "status"
    core = _core(arg)
    if _SAVER_ON_RE.fullmatch(core):
        return "on"
    if _SAVER_OFF_RE.fullmatch(core):
        return "off"
    return ""


def _saver_when(thr):
    if thr is None:
        return "I couldn't read when it comes on"
    if thr >= 100:
        return "it comes on whenever you're on battery"
    if thr <= 0:
        return "it never comes on by itself"
    return f"it comes on by itself at {thr} percent"


def _saver_memory(state):
    """{plan GUID: the threshold it had before battery saver was forced on}
    (persisted state is input: anything malformed is left out)."""
    bs = state.get("battery_saver") if isinstance(state, dict) else None
    out = {}
    if not isinstance(bs, dict):
        return out
    plans = bs.get("plans")
    if isinstance(plans, dict):
        for k, v in plans.items():
            g = _guid_or_none(k)
            if g and isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100:
                out[g] = v
    # The first v3.0.28 shape: one plan.
    g = _guid_or_none(bs.get("plan"))
    v = bs.get("previous")
    if g and g not in out and isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100:
        out[g] = v
    return out


def battery_saver(arg=""):
    snap = _read_now()
    if snap is None or not snap.present:
        return "No battery here, sir, so battery saver has nothing to do."
    op = _parse_onoff(arg)
    prov = provider()
    thr = prov.es_threshold_dc()
    if op in ("status", ""):
        on = snap.saver
        state = "on" if on else ("off" if on is False else "in an unknown state")
        if thr is None:
            line = f"Battery saver is {state}, sir."
        elif thr >= 100:
            line = (f"Battery saver is {state}, sir, and set to come on whenever "
                    f"you're on battery.")
        elif thr <= 0:
            line = f"Battery saver is {state}, sir, and never comes on by itself."
        else:
            line = f"Battery saver is {state}, sir; it comes on by itself at {thr} percent."
        if op == "":
            line += (" I've left it as it is - say 'battery saver on' or 'battery "
                     "saver off' to change it.")
        return line
    plan = _guid_or_none(prov.active_scheme())
    with _state_lock:
        state = _load_state()
        memory = _saver_memory(state)
        if op == "on":
            if thr is not None and thr >= 100:
                return "Battery saver is already set to come on whenever you're on battery, sir."
            if not prov.set_es_threshold_dc(100):
                return "Windows wouldn't take the battery saver change, sir."
            # Remembered PER PLAN: power_mode may move the active plan later,
            # and "off" must restore each plan's own value.
            if plan and plan not in memory and isinstance(thr, int) and thr < 100:
                memory[plan] = thr
                state["battery_saver"] = {"plans": memory, "ts": _wall()}
                _save_state(state)
            now_thr = prov.es_threshold_dc()          # read back, never assumed
            if now_thr is None or now_thr < 100:
                return ("I asked Windows to keep battery saver on, sir, but it "
                        f"still reads that {_saver_when(now_thr)}.")
            if snap.ac:
                return ("Done, sir - battery saver will switch on the moment you "
                        "unplug. Windows keeps it off while you're on the charger.")
            return "Battery saver is on, sir."
        # off: every plan we forced goes back to its own value; the active
        # plan, if forced some other way, to the Windows default.
        restored = False
        for g, prev in list(memory.items()):
            if g == plan or (prov.es_threshold_dc(g) or 0) >= 100:
                if not prov.set_es_threshold_dc(prev, g):
                    return "Windows wouldn't take the battery saver change, sir."
                restored = True
        if plan not in memory and thr is not None and thr >= 100:
            if not prov.set_es_threshold_dc(WINDOWS_SAVER_DEFAULT_PCT):
                return "Windows wouldn't take the battery saver change, sir."
            restored = True
        if not restored and not memory:
            return f"Battery saver isn't forced on, sir - {_saver_when(thr)}."
        state.pop("battery_saver", None)
        _save_state(state)
    now_thr = prov.es_threshold_dc()                  # read back, never assumed
    if now_thr is None:
        return "Battery saver is off, sir, though I couldn't read the setting back."
    if now_thr >= 100:
        return ("I asked Windows to stop forcing battery saver, sir, but it still "
                "comes on whenever you're on battery.")
    line = f"Battery saver is back to normal, sir - {_saver_when(now_thr)}."
    if (now_thr > 0 and not snap.ac and snap.percent is not None
            and snap.percent <= now_thr):
        line += " The battery is below that already, so it stays on for now."
    return line


# ── charge_mode + the power broker ─────────────────────────────────────────

def broker_dir():
    """Where the broker lives: %ProgramFiles%\\JARVIS\\power_broker (the
    64-bit Program Files - nobody but an administrator can create anything
    there, so no part of the path can be pre-planted; tools/power_broker_
    setup.ps1)."""
    if _BROKER_DIR_OVERRIDE[0]:
        return _BROKER_DIR_OVERRIDE[0]
    base = (os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles")
            or r"C:\Program Files")
    return os.path.join(base, "JARVIS", "power_broker")


def make_broker_request(mode, start=None, stop=None, now=None):
    """The request.json payload tools/power_broker.ps1 accepts: the WHOLE
    target in one request (one task run applies it in order)."""
    return {"id": uuid.uuid4().hex,
            "ts": round(_wall() if now is None else now, 3),
            "mode": str(mode),
            "start": None if start is None else int(start),
            "stop": None if stop is None else int(stop)}


def _whole(v):
    return isinstance(v, int) and not isinstance(v, bool)


def broker_request_problem(req, now=None):
    """Why tools/power_broker.ps1 would refuse ``req`` ("" = it would accept
    the shape; the live BIOS bounds are its own check). Same whitelist as the
    script."""
    if not isinstance(req, dict):
        return "not an object"
    if set(req) - set(BROKER_FIELDS):
        return "unknown field"
    if not re.fullmatch(r"[0-9a-f]{32}", str(req.get("id") or "")):
        return "bad id"
    ts = req.get("ts")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        return "no timestamp"
    age = (_wall() if now is None else now) - float(ts)
    if age > BROKER_MAX_AGE_S or age < -5:
        return "stale request"
    mode = req.get("mode")
    if not isinstance(mode, str):
        return "mode is not a string"
    if mode not in BROKER_MODES:
        return "mode not on the whitelist"
    start, stop = req.get("start"), req.get("stop")
    if mode == "Custom":
        if not (_whole(start) and _whole(stop)):
            return "Custom needs a whole-number start and stop"
        if not (0 <= start <= 100 and 0 <= stop <= 100):
            return "outside 0-100"
        if start > stop - BROKER_MIN_GAP:
            return "the start must be 5 below the stop"
    elif start is not None or stop is not None:
        return "a start and stop only go with Custom"
    return ""


def charge_steps(target, dell):
    """The writes the broker makes for ``target`` from the BIOS state
    ``dell``, in its order (tools/power_broker.ps1 computes the same):
    start/stop BEFORE switching to Custom, the pair ordered so every
    intermediate pair keeps start <= stop-5. [] = already so."""
    steps = []
    if target["mode"] == "Custom":
        sb, tb = dell["start"], dell["stop"]
        start, stop = target["start"], target["stop"]
        pair = []
        if start != sb["value"]:
            pair.append(("CustomChargeStart", start))
        if stop != tb["value"]:
            pair.append(("CustomChargeStop", stop))
        if len(pair) == 2 and start > tb["value"] - BROKER_MIN_GAP:
            pair.reverse()                 # widen the stop first
        steps += pair
    if dell.get("mode") != target["mode"]:
        steps.append((BROKER_ENUM_ATTR, target["mode"]))
    return steps


def _read_request_id(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            d = json.load(f)
        return d.get("id") if isinstance(d, dict) else None
    except Exception:
        return None


def _broker_send(target):
    """Write ONE request for the whole target, start the task, wait for its
    result. A start Task Scheduler did not act on (the request still unread
    BROKER_RESTART_S later) is repeated, at most BROKER_RESTARTS times.
    Returns the result dict, or {"ok": False, "error": why}."""
    req = make_broker_request(target["mode"], target.get("start"), target.get("stop"))
    why = broker_request_problem(req)
    if why:
        return {"ok": False, "error": why}
    root = broker_dir()
    req_path = os.path.join(root, "request", "request.json")
    # One result file per request, named by its id: the broker never
    # replaces a file this poll may be holding open.
    res_path = os.path.join(root, "result", req["id"] + ".json")
    try:
        _atomic_write_json(req_path, req, indent=None)
    except Exception as e:
        return {"ok": False, "error": f"could not write the request ({type(e).__name__})"}
    task = _cfg("POWER_BROKER_TASK")
    prov = provider()
    if not prov.broker_run(task):
        return {"ok": False, "error": "the broker task would not start"}
    started = _clock()
    restarts = 0
    while _clock() - started < BROKER_WAIT_S:
        try:
            with open(res_path, "r", encoding="utf-8-sig") as f:
                res = json.load(f)
            if isinstance(res, dict) and res.get("id") == req["id"]:
                return res
        except Exception:
            pass
        if (restarts < BROKER_RESTARTS
                and _clock() - started >= BROKER_RESTART_S * (restarts + 1)
                and _read_request_id(req_path) == req["id"]):
            restarts += 1
            print(f"  [battery] broker start {restarts} not picked up; starting it again")
            prov.broker_run(task)
        _sleep(BROKER_POLL_S)
    # Never leave our request for a late run to apply after we have said it
    # failed.
    if _read_request_id(req_path) == req["id"]:
        try:
            os.remove(req_path)
        except OSError:
            pass
    return {"ok": False, "error": "no answer from the broker"}


# ── the charge-mode allow-list ──
# Every shape is matched against the WHOLE request (wake word, filler and a
# polite lead removed). A number is (\d{2,3}) with nothing around it, and a
# shape must use every number in the request, so "limit 80 actually 90",
# "it charged to 100 limit it to 80" or "1000" can never match.
_N = r"(\d{2,3})"
_PCT = r"(?:\s+percent)?"
_CW = (r"(?:(?:the\s+)?battery\s+charging|(?:the\s+)?battery\s+charge|"
       r"(?:the\s+)?charging|(?:the\s+)?charge|(?:the\s+)?battery|it)")
# A tail that only reinforces a limit: "... no higher", "... and no more".
_LIM_TAIL = (r"(?:\s+(?:and\s+)?(?:no\s+(?:higher|more)(?:\s+than\s+that)?|"
             r"never\s+(?:higher|more)|not\s+(?:higher|more|above)|"
             r"(?:don'?t|dont|do\s+not)\s+let\s+it\s+go\s+(?:any\s+)?higher))?")
_CHARGE_LIMIT_SHAPES = tuple(re.compile(p + _PCT + _LIM_TAIL) for p in (
    r"(?:limit|limiting|cap|capping)(?:\s+" + _CW + r")?\s+(?:to|at)\s+" + _N,
    r"(?:limit|cap)\s+" + _N,
    r"(?:set|put|make)\s+(?:a\s+|the\s+)?"
    r"(?:charge\s+|charging\s+|battery\s+)?(?:limit|cap|max(?:imum)?)"
    r"(?:\s+(?:to|at|of))?\s+" + _N + r"(?:\s+percent)?"
    r"(?:\s+on\s+(?:it|the\s+battery|charging|the\s+charge))?",
    r"(?:change|lower|raise|bump|move|up|drop)\s+(?:the\s+)?"
    r"(?:charge\s+|charging\s+|battery\s+)?(?:limit|cap|max(?:imum)?)\s+to\s+" + _N,
    r"(?:a\s+|the\s+)?(?:charge\s+|charging\s+)?(?:limit|cap|max(?:imum)?)"
    r"(?:\s+(?:of|at|to))?\s+" + _N,
    r"(?:let\s+it\s+)?(?:only\s+)?charge(?:\s+it|\s+the\s+battery)?(?:\s+only)?(?:\s+up)?"
    r"\s+(?:to|till|until)\s+" + _N,
    r"(?:(?:make|have|let)\s+it\s+|it\s+to\s+|set\s+it\s+(?:so\s+(?:that\s+)?)?(?:it\s+)?)?"
    r"stops?(?:\s+it)?(?:\s+charging)?\s+at\s+" + _N,
    # Not "keep charging at 90": that may mean "don't stop at 90".
    r"(?:keep\s+(?:it|the\s+battery|the\s+charge)|"
    r"hold\s+(?:it|the\s+battery|the\s+charge|charging))\s+at\s+" + _N,
    r"set\s+it\s+(?:to|at)\s+" + _N,
    _N,
))
# A WHOLE ceiling worded as a negation: "don't let it go over 80", "never
# charge past 90", "no more than 80", "not above 80", "don't exceed 80".
_CEILING_RE = re.compile(
    r"(?:(?:i\s+(?:don'?t|dont|do\s+not)\s+want\s+it\s+(?:to\s+)?"
    r"|(?:don'?t|dont|do\s+not|never)\s+(?:let\s+it\s+)?)"
    r"(?:(?:charge|charging|go|get|fill|fill\s+up)\s+)?(?:it\s+|up\s+)?"
    r"(?:past|over|above|beyond|higher\s+than|more\s+than)\s+" + _N +
    r"|(?:no|not)\s+(?:more|higher)\s+than\s+" + _N +
    r"|(?:not|never)\s+(?:above|over|past|beyond)\s+" + _N +
    r"|(?:don'?t|dont|do\s+not|never)\s+exceed\s+" + _N + r")" + _PCT)
# "change the limit from 90 to 80": the old limit, then the new one.
_LIMIT_CHANGE_RE = re.compile(
    r"(?:change|move|lower|raise|bump|drop|set)\s+(?:the\s+)?(?:charge\s+)?"
    r"(?:limit|cap)\s+from\s+" + _N + r"(?:\s+percent)?\s+to\s+" + _N + _PCT)
# ...and the same said new-first: "change the limit to 80 from 90".
_LIMIT_CHANGE_NEW_FIRST_RE = re.compile(
    r"(?:change|move|lower|raise|bump|drop|set)\s+(?:the\s+)?(?:charge\s+)?"
    r"(?:limit|cap)\s+to\s+" + _N + r"(?:\s+percent)?\s+from\s+" + _N + _PCT)
# Two numbers: a custom range (start, stop).
_CHARGE_RANGE_SHAPES = tuple(re.compile(p + _PCT) for p in (
    r"(?:(?:set\s+(?:it\s+)?(?:to\s+)?)?custom\s+)?(?:range\s+)?(?:from\s+)?"
    + _N + r"(?:\s+percent)?\s+to\s+" + _N,
    r"(?:charge|keep\s+it|keep\s+the\s+battery|set\s+it|custom)?\s*between\s+"
    + _N + r"(?:\s+percent)?\s+and\s+" + _N,
    r"charge(?:\s+it)?\s+from\s+" + _N + r"(?:\s+percent)?\s+to\s+" + _N,
    r"start(?:s|ing)?(?:\s+charging)?\s+at\s+" + _N + r"(?:\s+percent)?"
    r"(?:\s+and)?\s+stop(?:s|ping)?(?:\s+charging)?\s+at\s+" + _N,
))
_CHARGE_RANGE_REVERSED_RE = re.compile(
    r"stop(?:s|ping)?(?:\s+charging)?\s+at\s+" + _N + r"(?:\s+percent)?"
    r"(?:\s+and)?\s+start(?:s|ing)?(?:\s+charging)?\s+at\s+" + _N + _PCT)
# A WHOLE request for no limit (Standard). A bare "no" takes only the noun
# phrase ("no limit", "no charge limit", "no more limits"): "no limit it" /
# "no 80 limit" are asked back, never read as "no limit". A number may sit
# only after a verb that removes ("remove the 80 limit", "turn off the 80
# percent limit"). "don't limit charging", "stop limiting it" are the verb.
_NL_FILL = (r"(?:(?:the|a|any|my|its|it|that|this|battery|charge|charging|"
            r"laptop|laptop's)\s+)*")
_NL_FILL_NUM = (r"(?:(?:the|a|any|my|its|it|that|this|battery|charge|charging|"
                r"laptop|laptop's|percent|\d{2,3})\s+)*")
_NL_NOUN = r"(?:limit|limits|cap|caps)"
_NL_NOUN_TAIL = (r"(?:\s+(?:on\s+(?:it|the\s+battery|charging|the\s+charge|my\s+battery)|"
                 r"anymore|any\s+more|at\s+all|altogether|completely|entirely))*")
_NL_VERB_TAIL = (r"(?:\s+(?:it|the\s+battery|my\s+battery|the\s+charge|charging|"
                 r"the\s+charging|battery\s+charging))?"
                 r"(?:\s+(?:anymore|any\s+more|at\s+all))?")
_NL_OFF_VERB = r"(?:turn|turning|switch|switching|take|taking|shut|shutting)"
_NL_REMOVE_VERB = (r"(?:remove|removing|disable|disabling|deactivate|deactivating|"
                   r"cancel|cancelling|canceling|clear|clearing|lift|lifting|drop|"
                   r"dropping|kill|killing|delete|deleting|get\s+rid\s+of|"
                   r"getting\s+rid\s+of)")
_NO_LIMIT_RE = re.compile(
    r"(?:" + _NL_OFF_VERB + r"\s+off\s+" + _NL_FILL_NUM + _NL_NOUN + _NL_NOUN_TAIL
    + r"|" + _NL_OFF_VERB + r"\s+" + _NL_FILL_NUM + _NL_NOUN + r"\s+off" + _NL_NOUN_TAIL
    + r"|" + _NL_REMOVE_VERB + r"\s+" + _NL_FILL_NUM + _NL_NOUN + _NL_NOUN_TAIL
    + r"|(?:(?:don'?t|dont|do\s+not|never)\s+(?:limit|cap)|(?:stop|quit)\s+(?:limiting|capping))"
    + _NL_VERB_TAIL
    + r"|no(?:\s+more)?\s+(?:(?:charge|charging|battery)\s+)?" + _NL_NOUN + _NL_NOUN_TAIL
    + r"|i\s+(?:don'?t|dont|do\s+not)\s+want\s+(?:a\s+|any\s+|the\s+)?"
      r"(?:(?:charge|charging|battery)\s+)?" + _NL_NOUN + _NL_NOUN_TAIL
    + r"|" + _NL_FILL + _NL_NOUN + r"\s+off"
    + r"|unlimit(?:ed)?(?:\s+charging)?"
    + r"|(?:let\s+it\s+)?charge(?:\s+it)?\s+(?:all\s+the\s+way|to\s+full|fully)"
    + r"|(?:a\s+)?full\s+charge|fully\s+charge(?:\s+it)?"
    + r")")
# One mode, named on its own or after a plain set verb.
_CM_OBJ = (r"(?:it\s+|the\s+charge\s+mode\s+|charge\s+mode\s+|the\s+charging\s+mode\s+|"
           r"charging\s+mode\s+|the\s+charging\s+|charging\s+|the\s+battery\s+|"
           r"the\s+bios\s+)?(?:back\s+)?")
# As for the power mode: "change express charging" names the thing, not the
# value, so switch / change / put / go / move need "to" / "into" / "on".
_CM_SET_VERB = (
    r"(?:(?:set|setting)\s+" + _CM_OBJ + r"(?:to\s+|into\s+|on\s+|over\s+to\s+)?"
    r"|(?:switch|switching|change|changing|put|putting|go|going|move|moving)\s+"
    + _CM_OBJ + r"(?:to|into|on|over\s+to)\s+"
    r"|(?:use|using|enable|enabling|activate|activating|turn\s+on|turning\s+on|"
    r"switch\s+on|pick|choose|select)\s+)")
# At most one of each, in order ("express", "express charging", "express
# charge mode"): a repeating tail whose words overlap ("charge mode" = "charge"
# + "mode") backtracks exponentially on a speech-to-text repetition loop.
_CM_TAIL = r"(?:\s+(?:charging|charge))?(?:\s+(?:mode|setting))?"
# "keep it under / below N" (a ceiling, checked apart from "keep it at N").
_CHARGE_UNDER_RE = re.compile(
    r"(?:keep|hold)\s+(?:it|the\s+battery|the\s+charge|charging)\s+(?:under|below)\s+"
    + _N + _PCT + _LIM_TAIL)
_CM_WORDS = (
    ("Standard", r"standard|normal|regular"),
    ("Adaptive", r"adaptive"),
    ("Express", r"express|fast|rapid|quick"),
    ("PrimAcUse", r"primarily\s+(?:ac|a\s+c)(?:\s+use)?|primacuse|prim\s+ac\s+use|"
                  r"(?:primarily|mostly)\s+plugged\s+in|ac\s+use"),
    ("Custom", r"custom"),
)
_CM_SHAPES = tuple(
    (mode, re.compile(r"(?:" + _CM_SET_VERB + r")?(?:the\s+)?(?:" + words + r")" + _CM_TAIL))
    for mode, words in _CM_WORDS)
# Words that name what he does NOT want (only to word the question back).
_CHARGE_NEGATION_RE = re.compile(
    r"\b(?:off|disable\w*|deactivate\w*|stop\w*|end|leave|quit\w*|exit\w*|"
    r"kill\w*|cancel\w*|abort\w*|remove\w*|undo|revert|drop|ditch|pause|"
    r"don'?t|dont|do\s+not|doesn'?t|not|never|no|nope|no\s+more|get\s+rid\s+of|"
    r"instead\s+of|rather\s+than|other\s+than|except|without|besides|"
    r"anything\s+but|done\s+with|enough)\b"
    r"|\b(?:get|take|come|switch|move|go)\s+(?:me\s+|it\s+)?out\s+of\b"
    r"|\b(?:turn|switch|shut)\s+(?:\w+\s+){0,3}?of\b"
    r"|\b(?:above|at\s+least|no\s+less\s+than|over)\s+\d")
_CHARGE_ASK_INSTEAD = (
    "Instead of which, sir - standard, adaptive, express or primarily AC? "
    "I'll leave the charge mode as it is until you say.")
_CHARGE_ASK_LIMIT = (
    "Just so I don't get it backwards, sir - say 'limit charging to' and the "
    "number you want, or 'no charge limit', and I'll set exactly that. I've "
    "left the charge mode as it is.")
_CHARGE_ASK_ONE = (
    "Which one, sir - standard, adaptive, express, primarily AC, or a limit "
    "such as 'limit charging to 80'? I've left the charge mode as it is.")


def _charge_set(mode, start=None, stop=None, limit=False):
    return {"op": "set", "mode": mode, "start": start, "stop": stop, "limit": limit}


def _charge_limit(stop):
    """A charge limit of ``stop`` percent; exactly 100 is no limit at all
    (Standard). Anything else - 101 or more included - stays Custom so
    plan_charge_change checks it against the bounds the BIOS reports."""
    if stop == 100:
        return _charge_set("Standard")
    return _charge_set("Custom", None, stop, True)


def parse_charge_request(arg):
    """{"op": "status"} / {"op": "set", "mode": M, "start": s|None,
    "stop": t|None, "limit": bool} / {"op": "error", "text": line}.
    A change only for a whole request on the allow-list: a no-limit request
    (Standard), a limit or ceiling with one number, a range with two, or one
    mode named on its own or after a plain set verb. A question is status;
    anything else - "stop express charging", "keep it above 80", "80
    actually 90", "i'm mostly on battery" - is asked back, never a set."""
    t = _norm(arg)
    if (not t or _is_question(arg)
            or re.fullmatch(r"(?:status|what|which|current|check|read|tell\s+me|"
                            r"show\s+me)\b.*", t)):
        return {"op": "status"}
    core = _core(arg)
    if core == _NEVER:
        return {"op": "error",
                "text": _CHARGE_ASK_LIMIT if re.search(r"\d", t) else _CHARGE_ASK_ONE}
    if _NO_LIMIT_RE.fullmatch(core):
        return _charge_set("Standard")
    m = _CEILING_RE.fullmatch(core)
    if m:
        return _charge_limit(int(next(g for g in m.groups() if g)))
    m = _LIMIT_CHANGE_RE.fullmatch(core)
    if m:
        return _charge_limit(int(m.group(2)))
    m = _LIMIT_CHANGE_NEW_FIRST_RE.fullmatch(core)
    if m:
        return _charge_limit(int(m.group(1)))
    m = _CHARGE_UNDER_RE.fullmatch(core)
    if m:
        # "keep it under 80" caps at 80; "under 100" asks for SOME limit
        # below 100 - never Standard, which would charge to 100.
        n = int(m.group(1))
        return (_charge_limit(n) if n < 100
                else {"op": "error", "text": _CHARGE_ASK_LIMIT})
    for rx in _CHARGE_LIMIT_SHAPES:
        m = rx.fullmatch(core)
        if m:
            return _charge_limit(int(m.group(1)))
    pair = None
    for rx in _CHARGE_RANGE_SHAPES:
        m = rx.fullmatch(core)
        if m:
            pair = (int(m.group(1)), int(m.group(2)))
            break
    if pair is None:
        m = _CHARGE_RANGE_REVERSED_RE.fullmatch(core)
        if m:
            pair = (int(m.group(2)), int(m.group(1)))
    if pair is not None:
        if pair[0] >= pair[1]:
            return {"op": "error", "text": _CHARGE_ASK_ONE}
        return _charge_set("Custom", pair[0], pair[1])
    for mode, rx in _CM_SHAPES:
        if rx.fullmatch(core):
            return _charge_set(mode)
    has_num = bool(re.search(r"\d", t))
    if _CHARGE_NEGATION_RE.search(t):
        return {"op": "error", "text": _CHARGE_ASK_LIMIT if has_num else _CHARGE_ASK_INSTEAD}
    if has_num:
        return {"op": "error", "text": _CHARGE_ASK_ONE}
    return {"op": "error", "text": (
        "Which charge mode, sir - standard, adaptive, express, primarily AC, or "
        "a limit such as 'limit charging to 80'?")}


def plan_charge_change(req, dell):
    """(target, target_words) or (None, refusal line). ``target`` =
    {"mode", "start", "stop"} (start/stop only for Custom), validated against
    the bounds the BIOS reports live; charge_steps() orders the writes."""
    mode = req["mode"]
    if mode == "Custom":
        sb, tb = dell.get("start"), dell.get("stop")
        if not sb or not tb:
            return None, "I couldn't read the custom charge range from the BIOS, sir."
        stop = req["stop"] if req["stop"] is not None else tb["value"]
        start = req["start"]
        if start is None:
            start = (max(sb["lower"], stop - 10) if req["limit"]
                     else min(sb["value"], stop - BROKER_MIN_GAP))
        if not tb["lower"] <= stop <= tb["upper"]:
            return None, (f"The BIOS only allows a charging limit between "
                          f"{tb['lower']} and {tb['upper']} percent, sir.")
        if not sb["lower"] <= start <= sb["upper"]:
            return None, (f"The BIOS only allows charging to start between "
                          f"{sb['lower']} and {sb['upper']} percent, sir.")
        if start > stop - BROKER_MIN_GAP:
            return None, (f"The start has to be at least {BROKER_MIN_GAP} points "
                          f"below the stop, sir.")
        return ({"mode": "Custom", "start": start, "stop": stop},
                f"Custom, charging from {start} to {stop} percent")
    return ({"mode": mode, "start": None, "stop": None}, _MODE_HUMAN.get(mode, mode))


def _describe_dell(d):
    if not d or not d.get("ok"):
        return "unreadable"
    mode = d.get("mode") or "unknown"
    if mode == "Custom" and d.get("start") and d.get("stop"):
        return f"Custom, charging from {d['start']['value']} to {d['stop']['value']} percent"
    return _MODE_HUMAN.get(mode, mode)


def _dell_value(d, key):
    try:
        return d[key]["value"] if key in ("start", "stop") else d.get(key)
    except Exception:
        return None


def _dell_changes(before, after):
    """What differs between two Dell reads, in words - every attribute, so a
    custom start or stop that moved is named even when the mode did not."""
    if not (before and before.get("ok") and after and after.get("ok")):
        return []
    out = []
    if _dell_value(before, "mode") != _dell_value(after, "mode"):
        out.append(f"the mode is now {_MODE_HUMAN.get(after.get('mode'), after.get('mode'))}"
                   f" (was {_MODE_HUMAN.get(before.get('mode'), before.get('mode'))})")
    for key, name in (("start", "custom start"), ("stop", "custom stop")):
        b, a = _dell_value(before, key), _dell_value(after, key)
        if b != a and a is not None:
            out.append(f"the {name} is now {a} (was {b})")
    return out


def _dell_matches(d, target):
    if not d or not d.get("ok") or d.get("mode") != target["mode"]:
        return False
    if target["mode"] != "Custom":
        return True
    return (_dell_value(d, "start") == target["start"]
            and _dell_value(d, "stop") == target["stop"])


_charge_busy = threading.Lock()


def _spawn(fn):
    threading.Thread(target=fn, name="battery-charge-mode", daemon=True).start()


def _charge_token():
    # A letter first: still_valid never mistakes the tag for an epoch.
    return f"battery:charge:x{uuid.uuid4().hex[:8]}"


def _charge_worker(target, words, before_d):
    try:
        before = _describe_dell(before_d)
        res = _broker_send(target)
        after_d = _dell(refresh=True)
        after = _describe_dell(after_d)
        if _dell_matches(after_d, target):
            if res.get("ok"):
                line = (f"Done, sir - charge mode is now {after}; it was {before}. "
                        f"The BIOS reports it set. Dell normally applies charge "
                        f"settings without a restart; if the battery doesn't "
                        f"follow it, a restart will settle it.")
            else:
                line = (f"The broker didn't confirm it, sir, but the BIOS now reads "
                        f"{after}, which is what you asked for; it was {before}.")
            if after_d.get("mode") == "Express":
                line += " Express charging is quicker, at a little extra battery wear."
        else:
            status = res.get("status")
            why = (_DELL_STATUS.get(status) if isinstance(status, int) else None) \
                or str(res.get("error") or "it gave no reason")[:80]
            changed = _dell_changes(before_d, after_d)
            if after_d is None or not after_d.get("ok"):
                line = (f"The BIOS didn't confirm the charge mode change, sir - {why} - "
                        f"and I can't read it back to see what it holds now.")
            elif changed:
                line = (f"The BIOS didn't take all of the charge mode change, sir - "
                        f"{why}. Part of it went through: {'; '.join(changed)}. "
                        f"It now reads {after}.")
            else:
                line = (f"The BIOS didn't take the charge mode change, sir - {why}. "
                        f"It still reads {after}.")
        _announce(line, _charge_token())
    except Exception as e:
        _announce("Something went wrong changing the charge mode, sir - "
                  "the setting may be unchanged.", _charge_token())
        print(f"  [battery] charge worker failed: {type(e).__name__}: {e}")
    finally:
        try:
            _charge_busy.release()
        except RuntimeError:
            pass


def charge_mode(arg=""):
    snap = _read_now()
    if snap is None or not snap.present:
        return _no_battery_line()
    req = parse_charge_request(arg)
    if req["op"] == "error":
        return req["text"]
    dell = _dell(refresh=(req["op"] == "set"))
    if not dell or not dell.get("ok"):
        return ("I can't read the charge settings on this machine, sir - they "
                "come from Dell's BIOS interface, and it isn't answering.")
    if req["op"] == "status":
        line = f"Charge mode is {_describe_dell(dell)}, sir."
        note = {"Adaptive": " The firmware picks the charging pattern from how you use it.",
                "PrimAcUse": " That keeps the battery lower to spare it while you're mostly plugged in.",
                "Express": " Fast, at a small cost in battery wear."}.get(dell.get("mode"), "")
        return line + note
    if dell.get("password_set"):
        return ("There's a BIOS password set on this machine, sir, so I won't "
                "touch the charge settings - change them in the BIOS setup or "
                "Dell's own tool.")
    target, words = plan_charge_change(req, dell)
    if target is None:
        return words
    if not charge_steps(target, dell):
        return f"It's already set to {words}, sir."
    if not provider().broker_installed(_cfg("POWER_BROKER_TASK")):
        return ("Changing the charge mode needs a one-time administrator setup, "
                "sir - the power broker isn't installed yet. Reading it works "
                "without it.")
    if not _charge_busy.acquire(blocking=False):
        return "I'm already changing the charge mode, sir - one moment."
    try:
        _spawn(lambda: _charge_worker(target, words, dell))
    except Exception:
        _charge_busy.release()
        return "I couldn't start the charge mode change, sir."
    return (f"Right away, sir - asking the BIOS for {words}. I'll confirm in a "
            f"moment.")


# ════════════════════════════════════════════════════════════════════════════
#  Utterance route: unambiguous READ questions only (never a change)
# ════════════════════════════════════════════════════════════════════════════

_OTHER_DEVICE_RE = re.compile(
    r"\b(headset|headphones?|earbuds?|airpods?|phone|iphone|mouse|keyboard|"
    r"controller|watch|ups|server|unraid|car|truck|maverick|robot|bot|drill|"
    r"camera|kinect|printer|remote|doorbell|ring|scooter|bike|vape|tool)\b", re.I)
_LEAD = r"^\s*(?:hey\s+)?(?:jarvis[,.!\s]+)?"
_STATUS_RE = re.compile(
    _LEAD + r"(?:(?:how'?s|how is|what'?s|whats|what is|check|status of|how much)"
    r"\s+(?:the\s+|my\s+|our\s+)?(?:laptop'?s?\s+|computer'?s?\s+)?battery"
    r"(?:\s+(?:doing|looking|level|status|life|at|left|percentage))?"
    r"|battery\s+(?:status|level|percentage|life|check|report)"
    r"|how much battery (?:do i have|is left|have i got|have we got)(?: left)?"
    r"|how long (?:will|does|can|is) (?:the |my )?battery (?:last|going to last|have left)"
    r"|is the (?:battery|laptop) (?:charging|on charge)"
    r"|am i (?:on battery|charging|plugged in))\s*[?.!]*\s*$", re.I)
_HEALTH_RE = re.compile(
    _LEAD + r"(?:(?:what'?s|whats|what is|how'?s|how is|check)\s+(?:the\s+|my\s+)?)?"
    r"battery\s+(?:health|wear|condition|capacity)\s*[?.!]*\s*$"
    r"|" + _LEAD + r"how (?:healthy|worn) is (?:the |my )?battery\s*[?.!]*\s*$", re.I)
_CHARGER_RE = re.compile(
    _LEAD + r"(?:is|are)\s+(?:this|the|my)\s+(?:charger|adapter|power (?:brick|adapter|supply))"
    r"\s+(?:good enough|enough|strong enough|powerful enough|fast enough|sufficient|"
    r"keeping up|working|any good|ok|okay)\s*[?.!]*\s*$"
    r"|" + _LEAD + r"check (?:the|this|my) charger\s*[?.!]*\s*$", re.I)
_CHARGE_MODE_RE = re.compile(
    _LEAD + r"(?:what'?s|whats|what is|which is)\s+(?:my|the)\s+(?:battery\s+)?"
    r"(?:charge|charging)\s+(?:mode|limit|setting)\s*[?.!]*\s*$", re.I)


_PRESENT = [None]      # this machine has a battery: None = not read yet


def _battery_present():
    """Cached: a battery does not come and go while JARVIS runs."""
    if _PRESENT[0] is None:
        snap = _read_now()
        _PRESENT[0] = bool(snap is not None and snap.present)
    return _PRESENT[0]


def _route(text):
    t = str(text or "").strip()
    if not t or len(t) > 100 or _OTHER_DEVICE_RE.search(t):
        return None
    if not _battery_present():
        # A desktop: "how's the battery" is about something else here (the
        # headset, the UPS) - the brain decides, not this route.
        return None
    if _HEALTH_RE.search(t):
        return "[ACTION: battery_health]"
    if _CHARGER_RE.search(t):
        return "[ACTION: charger_check]"
    if _CHARGE_MODE_RE.search(t):
        return "[ACTION: charge_mode]"
    if _STATUS_RE.search(t):
        return "[ACTION: battery_status]"
    return None


# ════════════════════════════════════════════════════════════════════════════

def _start_monitor():
    """Start the monitor once per process, only with a battery present."""
    if not bool(_cfg("BATTERY_MONITOR_ENABLED")):
        return False
    if monitor_active():
        return False
    snap = _read_now()
    _PRESENT[0] = bool(snap is not None and snap.present)
    if not _PRESENT[0]:
        return False
    mon = Monitor(provider(), _announce)
    _MON[0] = mon
    threading.Thread(target=_monitor_loop, args=(mon,), name=_THREAD_NAME,
                     daemon=True).start()
    return True


def register(actions):
    actions["battery_status"] = battery_status
    actions["battery_health"] = battery_health
    actions["charger_check"] = charger_check
    actions["power_mode"] = power_mode
    actions["battery_saver"] = battery_saver
    actions["charge_mode"] = charge_mode
    try:
        su = globals().get("skill_utils") or {}
        reg = su.get("register_utterance_route") if isinstance(su, dict) else None
        if callable(reg):
            reg(_route, "battery")
    except Exception:
        pass
    try:
        started = _start_monitor()
    except Exception as e:
        started = False
        print(f"  [battery] monitor not started: {type(e).__name__}")
    # ASCII only: the skill loader prints this to a cp1252 console.
    if started:
        print(f"  [battery] watching the battery every "
              f"{int(_cfg_float('BATTERY_POLL_S', 5.0, 300.0))} s")
    else:
        print("  [battery] ready (no battery monitor on this machine)")
