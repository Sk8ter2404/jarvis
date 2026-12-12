"""
System pulse skill for JARVIS — the wider sibling of system_monitor.

Actions:
  system_pulse  — manually requested "status report" that gathers CPU, RAM,
                  GPU utilization, disk free, network throughput, battery,
                  system uptime, active-window count, Bambu print status, and
                  Anthropic credit balance, then renders a JARVIS-cadence
                  sentence ending with "Anything further?". An abnormal
                  reading leads instead of "All systems nominal", and high
                  (or asked-about) memory names the biggest memory users
                  (_on_demand_report, live 2026-10-28 15:59:28). Asked
                  about memory, it opens with the memory reading itself,
                  never "All systems nominal" (v3.0.7,
                  SYSTEM_PULSE_MEMORY_ANSWER).
  free_memory   — "clear the RAM" / "free up some memory" (2026-11-17,
                  free_memory_answer): the reading, the biggest users
                  (Python processes named by what they run), and an offer
                  to close the biggest one he can close, by name. Read-only:
                  nothing is closed, unloaded or trimmed.

Fast-path answer (v3.0.7):
  memory_answer(said) is the short spoken answer to an explicit memory
  question ("why is the RAM so high?", "what's using all my memory?"): the
  percent, then the biggest memory users, then - only when the GPU load is
  JARVIS's own - "that's me thinking". core/fast_paths.py calls it before
  the LLM; "" means "no answer here" (setting off, no reading) and the turn
  goes to the model as before.

Proactive thread:
  Every PULSE_PROACTIVE_INTERVAL_SECONDS (default 15 min) the same readings
  are gathered silently. If anything looks abnormal — high CPU, high RAM,
  low disk, pinned GPU, low battery, failed Bambu print, low Anthropic credits
  — JARVIS speaks the pulse unprompted, leading with the abnormal item. The
  proactive line never repeats the metric it leads with and never ends with a
  question (2026-10-02: "GPU pinned at 100 percent ... GPU working hard at 100
  percent ... Anything further?" went into an empty room at 19:36:35, and the
  question was written into the conversation as if he had been asked). A
  pinned GPU is reported only when it stays pinned across
  GPU_HIGH_SAMPLES_REQUIRED samples and the load is not just the local model
  server (llama-server / Ollama, which other clients share) or JARVIS itself.

HUD widget:
  Every PULSE_HUD_REFRESH_SECONDS (default 15 s) a compact strip of the
  non-redundant metrics (GPU utilization, battery, uptime, app count, network)
  is written into hud_state.json under the key `pulse_strip`. The HUD overlay
  picks it up and renders it as an extra line below the existing ticker
  zone, so the data is visible without speaking.

Why not just reuse skills/system_monitor?
  system_monitor is a narrow CPU/RAM alerter — single threshold, single
  cadence. system_pulse is a fleet-wide snapshot that pulls cross-skill
  data (Bambu, credits) and adds GPU/battery/uptime/app-count metrics
  the existing alerter doesn't touch.
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from core.atomic_io import _atomic_write_json
from core.units import spoken_temp_f

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:  # pragma: no cover - psutil is a guaranteed dep (dev + CI); import never fails
    _HAS_PSUTIL = False

try:
    import pygetwindow as gw   # type: ignore
    _HAS_GW = True
except Exception:
    _HAS_GW = False

# ─── thresholds (what counts as "abnormal" for the proactive trigger) ────
CPU_ABNORMAL_PCT          = 85.0
RAM_ABNORMAL_PCT          = 88.0
DISK_FREE_ABNORMAL_GB     = 20.0
GPU_UTIL_ABNORMAL_PCT     = 95.0   # GPU pinned near 100% load is the abnormal signal now
GPU_TEMP_ABNORMAL_C       = 80.0   # kept for the temperature fallback path only
BATTERY_LOW_PCT           = 20.0
CREDITS_LOW_DOLLARS       = 5.0
NETWORK_HOT_KBPS          = 50_000   # ≥50 MB/s sustained is unusual on a desktop

# A pinned GPU must stay pinned for this many samples GPU_RESAMPLE_GAP_S apart
# before it is news (one 99 % sample is a model load, a frame, a blip).
GPU_HIGH_SAMPLES_REQUIRED = 2
GPU_RESAMPLE_GAP_S        = 5.0
# A process counts toward the GPU load (nvidia-smi pmon) at or above this SM %.
GPU_PROC_BUSY_SM_PCT      = 10
# Image names (nvidia-smi pmon truncates to 15 chars, lower-cased, prefix
# match) of the LOCAL MODEL SERVER: the shared Ollama runner. Live
# 2026-10-01 19:36:35 its llama-server.exe pinned the 3090 at 99 % for
# another client of the shared server, and the pulse called that abnormal.
LOCAL_MODEL_SERVER_IMAGES = ("llama-server", "llama_server", "ollama")

# ─── cadences ────────────────────────────────────────────────────────────
PULSE_PROACTIVE_INTERVAL_SECONDS = 15 * 60
PULSE_HUD_REFRESH_SECONDS        = 15
PROACTIVE_COOLDOWN_SECONDS       = 60 * 60   # don't repeat the same abnormal item more than hourly
INITIAL_PROACTIVE_DELAY_SECONDS  = 180       # let JARVIS settle before the first pulse

_PROJECT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SPEECH_QUEUE   = os.path.join(_PROJECT_DIR, "pending_speech.json")
_HUD_STATE_FILE = os.path.join(_PROJECT_DIR, "hud_state.json")
_CREDITS_STATE  = os.path.join(_PROJECT_DIR, "credits_state.json")

_speech_lock         = threading.Lock()
_alert_lock          = threading.Lock()
_last_abnormal_alert = {}   # reason_key -> ts (guarded by _alert_lock)

# Latest gathered pulse cached by the HUD loop so the voice action can format
# a reply instantly instead of re-running nvidia-smi + a 0.6 s net sample on
# the main voice thread. {"pulse": dict, "ts": float}; None until first run.
_pulse_cache_lock = threading.Lock()
_pulse_cache: dict | None = None
# A status readout is fine up to this age; the HUD loop refreshes every
# PULSE_HUD_REFRESH_SECONDS (15 s), so bound staleness explicitly at 20 s.
PULSE_CACHE_MAX_AGE_SECONDS = 20.0


# ─── speech queue (mirrors the pattern used by sibling skills) ───────────

def _enqueue_speech(message: str, urgent: bool = False) -> None:
    """Route a proactive pulse announcement through bobert_companion's public
    proactive_announce() API when available, falling back to a direct atomic
    write against pending_speech.json via the shared `_atomic_write_json`
    helper so this writer can't race with sibling skills that touch the same
    queue file. ``urgent`` (_urgent_reason): queued urgent, so the drain's
    status gate never drops it."""
    try:
        import importlib
        bc = importlib.import_module("bobert_companion")
        announcer = getattr(bc, "proactive_announce", None)
        if callable(announcer):
            if urgent:
                announcer(message, source="pulse", urgent=True)
            else:
                announcer(message, source="pulse")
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
        data.append({"ts": time.time(), "message": message})
        try:
            _atomic_write_json(_SPEECH_QUEUE, data)
        except Exception as e:
            print(f"  [pulse] speech-queue write failed ({e}); pulse: {message}")


# ─── HUD pulse strip publishing ──────────────────────────────────────────

def _publish_hud_strip(strip: str) -> None:
    """Merge `pulse_strip` into HUD state via the canonical writer so the
    sibling `status_panel` skill can't clobber our field in a r-m-w race."""
    writer = None
    try:
        writer = skill_utils.get("write_hud_state")  # type: ignore[name-defined]
    except NameError:
        writer = None
    if writer is None:
        return
    try:
        writer(pulse_strip=strip, pulse_updated_at=time.time())
    except Exception:
        pass


# ─── metric collectors ───────────────────────────────────────────────────

def _read_cpu_ram() -> tuple[float, float, float]:
    """Return (cpu_pct, ram_pct, ram_used_gb)."""
    if not _HAS_PSUTIL:
        return 0.0, 0.0, 0.0
    cpu = psutil.cpu_percent(interval=0.4)
    vm  = psutil.virtual_memory()
    return cpu, vm.percent, vm.used / (1024 ** 3)


def _read_disk_free_gb() -> float:
    if not _HAS_PSUTIL:
        return 0.0
    try:
        return psutil.disk_usage("C:\\").free / (1024 ** 3)
    except Exception:
        return 0.0


def _read_network_rates() -> tuple[float, float]:
    """Return (down_kbps, up_kbps) over a 0.6s window."""
    if not _HAS_PSUTIL:
        return 0.0, 0.0
    try:
        a = psutil.net_io_counters()
        time.sleep(0.6)
        b = psutil.net_io_counters()
        down = (b.bytes_recv - a.bytes_recv) / 0.6 / 1024.0
        up   = (b.bytes_sent - a.bytes_sent) / 0.6 / 1024.0
        return down, up
    except Exception:
        return 0.0, 0.0


def _read_battery() -> tuple[float, bool] | None:
    """Return (percent, plugged_in) or None on a desktop with no battery."""
    if not _HAS_PSUTIL:
        return None
    try:
        b = psutil.sensors_battery()
        if b is None:
            return None
        return float(b.percent), bool(b.power_plugged)
    except Exception:
        return None


def _read_uptime_seconds() -> float:
    if not _HAS_PSUTIL:
        return 0.0
    try:
        return max(0.0, time.time() - psutil.boot_time())
    except Exception:
        return 0.0


# v3.0.26 (reliability-05): the GPU readers below ask core.gpu_sampler first
# (NVML in this process: no process start, one cached reading shared with
# the HUD's VRAM panel and the diagnostics panel). nvidia-smi runs only where
# NVML is unavailable. The reading may be this old: under the 5 s resample
# gap of _qualify_gpu_reason, so its second sample is always a new one.
GPU_SHARED_MAX_AGE_S = 1.0


def _shared_gpu_sample() -> dict | None:
    """core.gpu_sampler's reading (dict) or None without NVML. Never
    raises."""
    try:
        from core import gpu_sampler
        return gpu_sampler.sample(GPU_SHARED_MAX_AGE_S)
    except Exception:
        return None


def _read_gpu_util_pct() -> float | None:
    """Best-effort GPU utilization percent (0-100): core.gpu_sampler's NVML
    reading (v3.0.26), else nvidia-smi.

    Utilization is what the HUD now surfaces (temps are reliably fine on this
    rig). NVML / nvidia-smi are the only sources that expose a load
    percentage — HWiNFO/psutil sensor blocks report *temperature*, not
    utilization, so they are deliberately NOT consulted here; the temperature
    fallback lives in the separate `_read_gpu_temp_c`. Returns the busiest
    GPU's load, or None when neither is available (caller then falls back to
    temperature)."""
    shared = _shared_gpu_sample()
    if shared is not None and shared.get("util_pct") is not None:
        try:
            return float(shared["util_pct"])
        except Exception:
            pass
    try:
        exe = shutil.which("nvidia-smi")
        if exe:
            out = subprocess.run(
                [exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0,
                creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0),
            )
            line = (out.stdout or "").strip().splitlines()
            if line:
                # Multiple GPUs → take the busiest.
                utils = []
                for v in line:
                    v = v.strip()
                    if v.isdigit():
                        utils.append(int(v))
                if utils:
                    return float(max(utils))
    except Exception:
        pass
    return None


def _read_gpu_temp_c(hwinfo_gpu_temp_c: float | None = None) -> float | None:
    """Best-effort GPU temperature in Celsius.
    1) nvidia-smi if available (NVIDIA, most reliable)
    2) HWiNFO shared memory (reliable on Windows when Shared Memory Support is on)
    3) psutil.sensors_temperatures() — Windows rarely supports this but try
    Returns None if no GPU temp could be read.

    `hwinfo_gpu_temp_c` is the pre-fetched HWiNFO `gpu_temp_c` (from a single
    hwinfo.summary() in _gather_pulse). When the caller supplies it we skip the
    in-function HWiNFO read so the shared-memory block is parsed once per pulse;
    the nvidia-smi-first ordering is preserved either way. v3.0.26:
    core.gpu_sampler's NVML reading (the same counter nvidia-smi prints)
    comes before nvidia-smi, which then runs only without NVML."""
    shared = _shared_gpu_sample()
    if shared is not None and shared.get("temp_c") is not None:
        try:
            return float(shared["temp_c"])
        except Exception:
            pass
    try:
        exe = shutil.which("nvidia-smi")
        if exe:
            out = subprocess.run(
                [exe, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0,
                creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0),
            )
            line = (out.stdout or "").strip().splitlines()
            if line:
                # Multiple GPUs → take the hottest
                temps = []
                for v in line:
                    v = v.strip()
                    if v.isdigit():
                        temps.append(int(v))
                if temps:
                    return float(max(temps))
    except Exception:
        pass

    # 2) HWiNFO shared memory — reliable on Windows when Shared Memory Support is
    #    on (psutil.sensors_temperatures rarely returns a GPU temp there). Use a
    #    pre-fetched reading when given (single-read path); otherwise read here.
    try:
        gt = hwinfo_gpu_temp_c
        if gt is None:
            from audio import hwinfo
            gt = hwinfo.summary().get("gpu_temp_c")
        if gt is not None:
            return float(gt)
    except Exception:
        pass

    if _HAS_PSUTIL:
        try:
            sensors = psutil.sensors_temperatures()  # type: ignore[attr-defined]
            for label, entries in (sensors or {}).items():
                if any(k in label.lower() for k in ("gpu", "nvidia", "amd", "radeon")):
                    temps = [e.current for e in entries if getattr(e, "current", None)]
                    if temps:
                        return float(max(temps))
        except Exception:
            pass
    return None


def _read_cpu_temp_c(hwinfo_cpu_temp_c: float | None = None) -> float | None:
    """Best-effort CPU package temperature in Celsius.
    1) HWiNFO shared memory — effectively the only reliable CPU-temp source on
       Windows (psutil has no coretemp there).
    2) psutil.sensors_temperatures() coretemp/k10temp (Linux mostly).
    Returns None if no CPU temp could be read.

    `hwinfo_cpu_temp_c` is the pre-fetched HWiNFO `cpu_temp_c` (from a single
    hwinfo.summary() in _gather_pulse). When supplied we skip the in-function
    HWiNFO read so the shared-memory block is parsed once per pulse."""
    try:
        ct = hwinfo_cpu_temp_c
        if ct is None:
            from audio import hwinfo
            ct = hwinfo.summary().get("cpu_temp_c")
        if ct is not None:
            return float(ct)
    except Exception:
        pass
    if _HAS_PSUTIL:
        try:
            sensors = psutil.sensors_temperatures()  # type: ignore[attr-defined]
            for label, entries in (sensors or {}).items():
                if any(k in label.lower()
                       for k in ("cpu", "core", "coretemp", "k10", "package", "tctl")):
                    temps = [e.current for e in entries if getattr(e, "current", None)]
                    if temps:
                        return float(max(temps))
        except Exception:
            pass
    return None


def _read_active_app_count() -> int:
    """Count distinct visible top-level windows with non-empty titles."""
    if not _HAS_GW:
        return 0
    try:
        wins = gw.getAllWindows()
        seen = set()
        for w in wins:
            try:
                if not getattr(w, "visible", True):
                    continue
                title = (getattr(w, "title", "") or "").strip()
                if not title:
                    continue
                # Some Windows utility windows have a fixed system title; skip a few obvious ones.
                if title in ("Default IME", "MSCTFIME UI", "Program Manager"):
                    continue
                seen.add(title)
            except Exception:
                continue
        return len(seen)
    except Exception:
        return 0


def _read_bambu_status() -> dict:
    """Pull bambu_monitor's state across sys.modules. Returns dict with
    gcode_state / percent / hours_into / minutes_remaining / failed flag."""
    mod = sys.modules.get("skill_bambu_monitor")
    if mod is None:
        return {}
    try:
        with getattr(mod, "_state_lock"):
            state = dict(getattr(mod, "_state"))
    except Exception:
        return {}
    if not state or state.get("last_update", 0.0) == 0.0:
        return {}
    gcode = (state.get("gcode_state") or "").upper()
    out = {"gcode_state": gcode}
    try:
        pct = state.get("mc_percent")
        if pct is not None:
            out["percent"] = int(pct)
    except Exception:
        pass
    try:
        rem = state.get("mc_remaining")
        if rem is not None:
            out["minutes_remaining"] = int(rem)
    except Exception:
        pass
    if gcode == "RUNNING":
        try:
            pct = int(state.get("mc_percent") or 0)
            rem = int(state.get("mc_remaining") or 0)
            if pct > 0 and rem >= 0:
                # estimate hours_elapsed from percent + remaining
                total_min = (rem * 100.0 / max(pct, 1)) if pct else 0
                elapsed_min = max(0, total_min - rem)
                out["hours_into"] = elapsed_min / 60.0
        except Exception:
            pass
    return out


def _read_credit_balance() -> float | None:
    """Read the last-known credit balance from credits_state.json. Stale
    entries (>24h) are ignored — the proactive pulse doesn't trigger the
    expensive vision-based recheck."""
    if not os.path.exists(_CREDITS_STATE):
        return None
    try:
        with open(_CREDITS_STATE, "r", encoding="utf-8") as f:
            data = json.load(f) or {}
    except Exception:
        return None
    bal = data.get("balance")
    ts  = data.get("checked_at", 0.0)
    if bal is None:
        return None
    if (time.time() - ts) > 24 * 3600:
        return None
    try:
        return float(bal)
    except (TypeError, ValueError):
        return None


# ─── pulse aggregation + formatting ──────────────────────────────────────

def _read_hwinfo_summary() -> dict:
    """Read the HWiNFO shared-memory block once, returning its summary dict
    (or {} if HWiNFO/its shared memory is unavailable). Calling this once per
    pulse lets _read_gpu_temp_c / _read_cpu_temp_c reuse the same parse instead
    of each opening + parsing the shared-memory block independently."""
    try:
        from audio import hwinfo
        return hwinfo.summary() or {}
    except Exception:
        return {}


def _gather_pulse() -> dict:
    cpu, ram_pct, ram_used = _read_cpu_ram()
    # Parse the HWiNFO shared-memory block ONCE and feed the CPU/GPU temps into
    # the readers below — they fall back to nvidia-smi / psutil as before but no
    # longer each re-open + re-parse the shared memory.
    hw = _read_hwinfo_summary()
    pulse = {
        "cpu_pct":         cpu,
        "ram_pct":         ram_pct,
        "ram_used_gb":     ram_used,
        "disk_free_gb":    _read_disk_free_gb(),
        "gpu_util_pct":    _read_gpu_util_pct(),
        "gpu_temp_c":      _read_gpu_temp_c(hwinfo_gpu_temp_c=hw.get("gpu_temp_c")),  # fallback only
        "cpu_temp_c":      _read_cpu_temp_c(hwinfo_cpu_temp_c=hw.get("cpu_temp_c")),
        "uptime_seconds":  _read_uptime_seconds(),
        "active_apps":     _read_active_app_count(),
        "bambu":           _read_bambu_status(),
        "credits_dollars": _read_credit_balance(),
    }
    down, up = _read_network_rates()
    pulse["net_down_kbps"] = down
    pulse["net_up_kbps"]   = up
    bat = _read_battery()
    if bat is not None:
        pulse["battery_pct"]    = bat[0]
        pulse["battery_plugged"] = bat[1]
    return pulse


def _fmt_uptime(seconds: float) -> str:
    if seconds <= 0:
        return "unknown"
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    d = f"{days} day{'s' if days != 1 else ''}"
    h = f"{hours} hour{'s' if hours != 1 else ''}"
    m = f"{minutes} minute{'s' if minutes != 1 else ''}"
    # A zero second part is left out (v3.0.36: "1 hour 0 minutes" was said).
    if days > 0:
        return f"{d} {h}" if hours else d
    if hours > 0:
        return f"{h} {m}" if minutes else h
    return m


def _fmt_bambu(b: dict) -> str:
    if not b:
        return ""
    gcode = b.get("gcode_state", "")
    if gcode == "RUNNING":
        hours = b.get("hours_into")
        pct = b.get("percent")
        if hours is not None and hours >= 1:
            if pct is not None:
                return f"Bambu printer is {hours:.0f} hours into its print, {pct} percent complete"
            return f"Bambu printer is {hours:.0f} hours into its print"
        if pct is not None:
            return f"Bambu printer is {pct} percent into a print"
        return "Bambu printer is running"
    if gcode == "FAILED":
        return "I'm afraid the Bambu print has failed"
    if gcode == "FINISH":
        return "Bambu printer finished its last print"
    return ""


def _format_report(pulse: dict, lead: str = "", *, lead_key: str = "",
                   proactive: bool = False, mem_users: list | None = None,
                   gpu_mine: bool = False, also_said: tuple = ()) -> str:
    """Render the JARVIS-cadence pulse sentence. If `lead` is non-empty, it
    replaces the default 'All systems nominal' opener (used when an
    abnormality forced the proactive announcement, and by _on_demand_report
    when an asked-for pulse has an abnormal reading).

    `lead_key` (an _abnormal_reasons key) names the metric the lead already
    states; the body then leaves that metric out instead of saying it twice
    ("GPU pinned at 100 percent ... GPU working hard at 100 percent").
    `proactive` drops the closing "Anything further?": an unprompted line must
    not end with a question nobody asked for (in wake-word mode it cannot be
    answered, and the drain records it in the conversation as one).
    `mem_users` ([(spoken name, GB)] from _memory_users) adds the sentence
    naming the biggest memory users: straight after a memory lead (it is the
    answer to "why"), else after the readings. None/empty: no sentence (the
    proactive path never passes it, so its lines are unchanged).
    `gpu_mine` (asked-for pulse only, see _on_demand_report): the GPU reading
    is JARVIS's own inference, so it leaves the list of readings and is said
    as such in its own sentence ("The GPU's busy at 97 percent - that's me
    thinking.") instead of an unexplained "GPU working hard at 97 percent"
    behind "All systems nominal".
    `also_said` (keys, v3.0.7): further metrics the lead states after the
    `lead_key` one (a CPU lead followed by the memory sentence); the body
    leaves them out too, and the memory users follow the lead when "ram" is
    among them."""
    cpu = pulse.get("cpu_pct", 0.0)
    ram = pulse.get("ram_pct", 0.0)
    gpu_util = pulse.get("gpu_util_pct")
    gpu_temp = pulse.get("gpu_temp_c")
    disk = pulse.get("disk_free_gb", 0.0)
    apps = pulse.get("active_apps", 0)
    bambu_line = _fmt_bambu(pulse.get("bambu") or {})
    credits = pulse.get("credits_dollars")
    bat = pulse.get("battery_pct")

    opener = lead or "All systems nominal, sir."

    cpu_temp = pulse.get("cpu_temp_c")
    said = lead_key if lead else ""   # the metric the lead already states
    parts: list[str] = []
    cpu_part = (f"CPU {cpu:.0f} percent at {spoken_temp_f(cpu_temp)}"
                if cpu_temp is not None else f"CPU {cpu:.0f} percent")
    if said != "cpu":
        parts.append(cpu_part)
    if said != "ram" and "ram" not in also_said:
        parts.append(f"memory {ram:.0f} percent")
    mine_line = ""
    if said == "gpu":
        pass
    elif gpu_mine and (gpu_util is not None or gpu_temp is not None):
        mine_line = _gpu_mine_line(pulse)
    elif gpu_util is not None:
        verb = "working hard at" if gpu_util >= GPU_UTIL_ABNORMAL_PCT else "running at"
        parts.append(f"GPU {verb} {gpu_util:.0f} percent")
    elif gpu_temp is not None:
        # No utilization reading available — fall back to temperature.
        verb = "running hot at" if gpu_temp >= GPU_TEMP_ABNORMAL_C else "idling at"
        parts.append(f"GPU {verb} {spoken_temp_f(gpu_temp)}")
    if (said != "battery" and bat is not None
            and pulse.get("battery_plugged") is False):
        parts.append(f"battery at {bat:.0f} percent on battery power")
    if said != "disk" and disk and disk < DISK_FREE_ABNORMAL_GB * 2:
        # only worth mentioning if it's getting tight
        parts.append(f"C drive has {disk:.0f} gigs free")
    if apps:
        parts.append(f"{apps} windows open")

    middle = (", ".join(parts) + ".") if parts else ""
    if middle:
        middle = middle[0].upper() + middle[1:]
    if mine_line:
        middle = f"{middle} {mine_line}" if middle else mine_line
    tail_pieces = []
    if bambu_line and said != "bambu_fail":
        tail_pieces.append(bambu_line + ".")
    if credits is not None and said != "credits":
        tail_pieces.append(f"Anthropic credit balance: ${credits:.2f}.")
    tail = " " + " ".join(tail_pieces) if tail_pieces else ""
    closer = "" if proactive else " Anything further?"

    users = _memory_users_sentence(mem_users) if mem_users else ""
    if users and (said == "ram" or "ram" in also_said):
        opener = f"{opener} {users}"
    elif users:
        middle = f"{middle} {users}" if middle else users

    return " ".join(f"{opener} {middle}{tail}{closer}".split())


def _format_hud_strip(pulse: dict) -> str:
    """Compact one-line view of the non-redundant metrics — CPU/RAM are
    already on the rings, so we surface GPU/battery/uptime/apps/net here."""
    bits: list[str] = []
    cpu_temp = pulse.get("cpu_temp_c")
    if cpu_temp is not None:
        bits.append(f"CPU {cpu_temp:.0f}C")
    # GPU utilization is the primary surface; both HUD fallback parsers split on
    # "GPU " and read digits up to the first non-digit, so "%" terminates the
    # number cleanly. The temperature token ("GPU 54C") is emitted ONLY when no
    # utilization reading is available, so the consumers never feed a 0-100 load
    # value into a 30-95°C colour band.
    gpu_util = pulse.get("gpu_util_pct")
    gpu_temp = pulse.get("gpu_temp_c")
    if gpu_util is not None:
        bits.append(f"GPU {gpu_util:.0f}%")
    elif gpu_temp is not None:
        bits.append(f"GPU {gpu_temp:.0f}C")
    bat = pulse.get("battery_pct")
    if bat is not None:
        suffix = "+" if pulse.get("battery_plugged") else ""
        bits.append(f"BAT {bat:.0f}%{suffix}")
    up = pulse.get("uptime_seconds", 0.0)
    if up > 0:
        days = int(up // 86400)
        hours = int((up % 86400) // 3600)
        if days > 0:
            bits.append(f"UP {days}d{hours:02d}h")
        else:
            mins = int((up % 3600) // 60)
            bits.append(f"UP {hours}h{mins:02d}m")
    apps = pulse.get("active_apps")
    if apps:
        bits.append(f"APPS {apps}")
    down = pulse.get("net_down_kbps", 0.0)
    up_kbps = pulse.get("net_up_kbps", 0.0)
    if down >= 50 or up_kbps >= 50:
        if down >= 1024 or up_kbps >= 1024:
            bits.append(f"NET {down/1024:.1f}/{up_kbps/1024:.1f} MB/s")
        else:
            bits.append(f"NET {down:.0f}/{up_kbps:.0f} kB/s")
    return "  ·  ".join(bits)


# ─── abnormality detection ───────────────────────────────────────────────

# Abnormal items that are not readings of this PC. Said alone: live on
# 2026-10-28 10:27 the print failure came out as "I'm afraid the Bambu print
# has failed, sir. CPU 38 percent at 67 degrees, memory 94 percent, GPU running
# at 8 percent, 12 windows open. Anthropic credit balance: $7.10."
_NEWS_LEADS = frozenset({"bambu_fail", "credits"})


def _abnormal_reasons(pulse: dict) -> list[tuple[str, str]]:
    """Return [(key, lead_sentence), ...] for each abnormal reading.
    The key is used for per-reason cooldown so a sustained high-CPU doesn't
    nag every 15 min."""
    reasons: list[tuple[str, str]] = []
    if pulse.get("cpu_pct", 0.0) >= CPU_ABNORMAL_PCT:
        reasons.append(("cpu", f"Slight problem, sir — CPU at {pulse['cpu_pct']:.0f} percent."))
    if pulse.get("ram_pct", 0.0) >= RAM_ABNORMAL_PCT:
        reasons.append(("ram", _memory_lead(pulse["ram_pct"])))
    if 0 < pulse.get("disk_free_gb", 999.0) < DISK_FREE_ABNORMAL_GB:
        reasons.append(("disk", f"I'm afraid the C drive is down to {pulse['disk_free_gb']:.0f} gigs free."))
    gpu_util = pulse.get("gpu_util_pct")
    gpu_temp = pulse.get("gpu_temp_c")
    if gpu_util is not None and gpu_util >= GPU_UTIL_ABNORMAL_PCT:
        reasons.append(("gpu", f"GPU pinned at {gpu_util:.0f} percent, sir."))
    elif gpu_util is None and gpu_temp is not None and gpu_temp >= GPU_TEMP_ABNORMAL_C:
        # Utilization unavailable — fall back to the hot-temperature signal.
        reasons.append(("gpu", f"GPU running rather hot, sir — {spoken_temp_f(gpu_temp)}."))
    bat = pulse.get("battery_pct")
    if (bat is not None
            and bat < BATTERY_LOW_PCT
            and pulse.get("battery_plugged") is False):
        reasons.append(("battery", f"Battery at {bat:.0f} percent, sir — you may want to plug in."))
    bambu = pulse.get("bambu") or {}
    if (bambu.get("gcode_state") or "").upper() == "FAILED":
        reasons.append(("bambu_fail", "I'm afraid the Bambu print has failed, sir."))
    credits = pulse.get("credits_dollars")
    if credits is not None and credits < CREDITS_LOW_DOLLARS:
        reasons.append(("credits", f"Heads up, sir — Anthropic credit balance is at only ${credits:.2f}."))
    down = pulse.get("net_down_kbps", 0.0)
    up   = pulse.get("net_up_kbps", 0.0)
    if down >= NETWORK_HOT_KBPS or up >= NETWORK_HOT_KBPS:
        peak = max(down, up) / 1024
        reasons.append(("network", f"Notable network activity, sir — sustained {peak:.0f} megabytes per second."))
    return reasons


# ─── the asked-for pulse, and who is using the memory (2026-10-28) ───────
# Live 2026-10-28 15:59:11 system_monitor said "Sir, memory usage is at 92
# percent. Things may start swapping shortly." At 15:59:28 "Jarvis, why is the
# ram so high?" -> [ACTION: system_pulse] -> "All systems nominal, sir. CPU 38
# percent at 60 degrees, memory 92 percent, GPU running at 8 percent, 12
# windows open. ..." - 92 % is over this pulse's own RAM_ABNORMAL_PCT, yet the
# asked-for report opened "nominal" (only the proactive path passed a lead) and
# never said why. The real users then, grouped by app (working set): the
# local model's llama-server 8.0 GB, claude 6.7, chrome 4.5, pythonw 4.3
# (JARVIS itself among them), bztransmit (Backblaze) 4.2, msedgewebview2 3.0.
# Now an asked-for pulse opens with its first abnormal reading, worded as the
# proactive line is, and a high (or asked-about) memory reading names the top
# users. check_system is a hidden duplicate of system_pulse in the prompt
# index (core/action_aliases.HIDDEN_DUPLICATES) and the preemptive "memory is
# at N%" claim injects system_pulse, so every RAM question ends up here.
MEM_USERS_TOP    = 3       # name at most this many apps
MEM_USER_MIN_GB  = 1.0     # an app under a gigabyte does not explain high RAM

# The owner's words (or the action's argument) ask about the memory itself:
# then the users are named even under RAM_ABNORMAL_PCT ("what's using all my
# memory" at 80 %).
_ASKS_ABOUT_MEMORY_RE = re.compile(r"\b(?:ram|memory)\b", re.IGNORECASE)

# v3.0.7 review: video memory is not system RAM. These phrasings are removed
# before the search above (SYSTEM_PULSE_MEMORY_ANSWER on), so "why is my gpu
# memory so high" is not answered with the system-RAM reading. A plain
# "ram"/"memory" left over ("is it my ram or my gpu memory") still counts.
_VIDEO_MEMORY_RE = re.compile(
    r"\b(?:gpu|video|graphics?|vid|dedicated|shared\s+gpu)\s+(?:ram|memory)\b"
    r"|\bv[\s-]?ram\b"
    r"|\b(?:ram|memory)\s+(?:on|of|in)\s+(?:the|my|this|our)\s+"
    r"(?:gpu|graphics(?:\s+card)?|video(?:\s+card)?)\b",
    re.IGNORECASE)

# Image stem (lower-case, no ".exe") -> how he would say it, GROUPED by app
# (27 chrome.exe processes are one "Chrome"). Plural group names on purpose
# ("Edge web views"): this names an app's whole footprint, unlike
# system_monitor._FRIENDLY_PROCESS_NAMES, which names ONE CPU culprit.
_MEM_APP_NAMES = {
    # Ollama's model runner = JARVIS's own local brain (gemma4:26b live).
    "llama-server": "my local brain model",
    "llama_server": "my local brain model",
    "ollama": "my local brain model",
    "ollama_llama_server": "my local brain model",
    "claude": "Claude",
    "chrome": "Chrome",
    "msedge": "Edge",
    "msedgewebview2": "Edge web views",
    "firefox": "Firefox",
    "bztransmit": "Backblaze",
    "bztransmit64": "Backblaze",
    "bzserv": "Backblaze",
    "bzbui": "Backblaze",
    "bzfilelist": "Backblaze",
    "bambu-studio": "Bambu Studio",
    "bambustudio": "Bambu Studio",
    "python": "Python",
    "pythonw": "Python",
    "code": "VS Code",
    "explorer": "File Explorer",
    "dwm": "the desktop compositor",
    "msmpeng": "Windows Defender",
    "searchindexer": "Windows Search",
    "vmmem": "the WSL virtual machine",
    "vmmemwsl": "the WSL virtual machine",
    "obs64": "OBS",
    "discord": "Discord",
    "steamwebhelper": "Steam",
    "steam": "Steam",
    "spotify": "Spotify",
    "nextcloud": "Nextcloud",
    "onedrive": "OneDrive",
    "ms-teams": "Teams",
    "fortniteclient-win64-shipping": "Fortnite",
}
_MEM_SELF_NAME = "my own process"
# Not an app he can do anything about. "Memory Compression" holds OTHER apps'
# compressed pages - a symptom of the pressure, not a cause; the rest are the
# kernel's own (pid 0 has no image name).
_MEM_SKIP = frozenset({"", "memory compression", "system idle process",
                       "idle", "system", "secure system", "registry"})

# ─── which python.exe is which (v3.0.26, overhaul finding reliability-08) ─
# The 11-16/17 RAM alerts said "Python at 12 / 17 / 18 / 22 / 28 GB": EVERY
# python.exe / pythonw.exe but JARVIS's own pid summed into one "Python" -
# JARVIS's own children (the clone voice server, up since 11-13; the HUD; the
# reticle overlay; the tray) together with whatever else ran Python - and
# nothing in the log said which pid it was. A Python process is now named by
# what it RUNS (its command line's script or -m module): JARVIS's own
# scripts by role ("my voice server", "my HUD", "the test runner"), any other
# script as "the Python script <name>"; only one whose command line cannot be
# read stays plain "Python". _log_memory_hogs puts the top pids in the log
# when the RAM alert fires.
_PY_IMAGES = frozenset({"python", "pythonw", "python3", "py", "pyw"})
_PY_ROLE_NAMES = {
    "bobert_companion": "another copy of me",
    "jarvis_unified_hud": "my HUD",
    "jarvis_hud": "my HUD",
    "jarvis_reticle": "my reticle overlay",
    "jarvis_air_cursor": "my air cursor",
    "holographic_hud_v2": "my holographic HUD",
    "arc_reactor_status_hud": "my status HUD",
    "tray": "my tray icon",
    "kinect_bridge": "my Kinect bridge",
    "web_interface": "my web interface",
    "settings_window": "my settings window",
    "clone_tts_server": "my voice server",
    "run_tests": "the test runner",
    "run_tests_ci_sim": "the test runner",
    "unittest": "the test runner",
    "pytest": "the test runner",
}
_PY_ROLE_VOICE_SERVER = "my voice server"
# Interpreter options that take the NEXT argument as their value.
_PY_OPTS_WITH_VALUE = frozenset({"-W", "-X", "-Q"})
# At most this many Python processes have their command line read per table
# (biggest first): a psutil cmdline read is ~1 ms each.
MEM_PY_CMDLINE_MAX = 32
MEM_HOGS_LOG_TOP = 3


def _turn_words() -> str:
    """The owner's words this turn ("" outside a turn, a proactive dispatch,
    or with no monolith loaded), as skills/face_id.py reads them. Never
    raises."""
    try:
        bc = sys.modules.get("__main__") or sys.modules.get("bobert_companion")
        said = getattr(bc, "_turn_user_text")()
    except Exception:
        return ""
    return said.strip() if isinstance(said, str) else ""


def _asks_about_memory(text: str) -> bool:
    """Do his words ask about the system's memory? A video-memory phrasing
    ("gpu memory", "vram") is not one while SYSTEM_PULSE_MEMORY_ANSWER is on
    (off = the 3.0.6 bare word search). Never raises."""
    try:
        text = text or ""
        if _memory_answer_enabled():
            text = _VIDEO_MEMORY_RE.sub(" ", text)
        return bool(_ASKS_ABOUT_MEMORY_RE.search(text))
    except Exception:
        return False


def _nt_process_memory() -> list | None:
    """[(pid, image_name, working_set_bytes)] for EVERY process from ONE
    NtQuerySystemInformation(SystemProcessInformation) call (~6 ms), or None
    when that is unavailable (not 64-bit Windows, an error). psutil cannot be
    the fast path here: from JARVIS's unelevated process memory_info() is
    AccessDenied for ~half the processes (services, Backblaze's bztransmit
    among them), and psutil's fallback re-snapshots the whole system for EACH
    one - 740 ms for 378 processes measured 2026-10-28, on the voice thread.
    The struct is winternl.h's SYSTEM_PROCESS_INFORMATION (x64 offsets:
    ImageName 56, UniqueProcessId 80, WorkingSetSize 144); checked against
    psutil rss on 381 processes. Never raises."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import struct
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            return None
        fn = ctypes.WinDLL("ntdll").NtQuerySystemInformation
        fn.restype = ctypes.c_long
        fn.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                       ctypes.POINTER(ctypes.c_ulong)]
        size = 1 << 20
        buf = None
        for _ in range(6):
            buf = ctypes.create_string_buffer(size)
            need = ctypes.c_ulong(0)
            status = fn(5, buf, size, ctypes.byref(need))   # SystemProcessInformation
            if status == 0:
                break
            if (status & 0xFFFFFFFF) != 0xC0000004:          # not "buffer too small"
                return None
            size = max(size * 2, int(need.value) + 65536)
        else:
            return None
        raw = buf.raw
        base = ctypes.addressof(buf)
        out: list = []
        off = 0
        for _ in range(100_000):
            if off + 152 > len(raw):
                break
            nxt = struct.unpack_from("<I", raw, off)[0]
            name_len = struct.unpack_from("<H", raw, off + 56)[0]
            name_ptr = struct.unpack_from("<Q", raw, off + 64)[0]
            pid = struct.unpack_from("<Q", raw, off + 80)[0]
            wset = struct.unpack_from("<Q", raw, off + 144)[0]
            name = ""
            start = name_ptr - base
            if name_len and 0 <= start and start + name_len <= len(raw):
                name = raw[start:start + name_len].decode("utf-16-le", "replace")
            out.append((int(pid), name, int(wset)))
            if not nxt:
                break
            off += nxt
        return out or None
    except Exception:
        return None


def _psutil_process_memory() -> list:
    """[(pid, name, working_set_bytes)] via psutil (the slow, portable path;
    processes it cannot read are skipped). [] when unavailable. Never raises."""
    if not _HAS_PSUTIL:
        return []
    out: list = []
    try:
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                info = p.info or {}
                mi = info.get("memory_info")
                if mi is None:            # AccessDenied -> ad_value None
                    continue
                out.append((int(p.pid), str(info.get("name") or ""),
                            int(mi.rss)))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            except Exception:
                continue
    except Exception:
        return out
    return out


def _read_process_memory() -> list:
    """Every process's (pid, name, working_set_bytes): the one-call NT
    snapshot, else psutil. Never raises."""
    rows = _nt_process_memory()
    return rows if rows else _psutil_process_memory()


def _image_stem(name) -> str:
    """'C:\\...\\pythonw.exe' / 'pythonw.exe' -> 'pythonw' (lower case)."""
    stem = os.path.basename(str(name or "").strip().replace("\\", "/"))
    if stem.lower().endswith(".exe"):
        stem = stem[:-4]
    return stem.lower()


def _is_python_image(name) -> bool:
    return _image_stem(name) in _PY_IMAGES


# The top-level packages of JARVIS's own -m modules (python -m skills.x).
_PY_OWN_PACKAGES = frozenset({"skills", "core", "tools", "hud", "audio"})


# MEM-1 (n20, 2026-11-21): a relative script path is resolved against the
# TARGET process's working directory, not JARVIS's own - live 11-20 a bare
# 'python peel_v3.py' run from another folder was reported as "my peel v3".
# A relative path whose cwd could not be read is not JARVIS's own, and a -m
# module of a generic package name ('tools') counts as own only when its cwd
# (when readable) is under _PROJECT_DIR. False = v3.0.26.
MEM_PY_TARGET_CWD = True


def _under_project(path: str) -> bool:
    try:
        full = os.path.normcase(os.path.abspath(path))
        root = os.path.normcase(os.path.abspath(_PROJECT_DIR))
        return full == root or full.startswith(root + os.sep)
    except Exception:
        return False


def _python_target(argv, cwd=None) -> tuple:
    """What a Python command line runs, as (stem, own): the script's stem
    ('.../clone_tts_server.py' -> 'clone_tts_server') or the last part of a
    -m module ('tools.settings_window' -> 'settings_window'), and whether it
    is one of JARVIS's own (a script under _PROJECT_DIR, or a module of one
    of its packages). ('', False) for -c code, a bare interpreter or
    anything unreadable. `cwd`: the target process's working directory
    (None = not read / unreadable; see MEM_PY_TARGET_CWD). Never raises."""
    try:
        use_cwd = bool(MEM_PY_TARGET_CWD)
        cwd = str(cwd) if (use_cwd and cwd) else None
        args = [str(a) for a in (argv or ())]
        i = 1
        while i < len(args):
            a = args[i]
            if a == "-c":
                return "", False
            mod = ""
            if a == "-m":
                mod = args[i + 1] if i + 1 < len(args) else ""
            elif a.startswith("-m") and len(a) > 2:
                mod = a[2:]
            if a.startswith("-m"):
                own = mod.split(".", 1)[0].strip() in _PY_OWN_PACKAGES
                if own and cwd is not None and not _under_project(cwd):
                    own = False
                return mod.rsplit(".", 1)[-1].strip().lower(), own
            if a in _PY_OPTS_WITH_VALUE:
                i += 2
                continue
            if a.startswith("-"):
                i += 1
                continue
            stem = os.path.basename(a.replace("\\", "/"))
            for ext in (".pyw", ".py"):
                if stem.lower().endswith(ext):
                    stem = stem[:-len(ext)]
                    break
            try:
                if use_cwd and not os.path.isabs(a):
                    own = (cwd is not None
                           and _under_project(os.path.join(cwd, a)))
                else:
                    full = os.path.normcase(os.path.abspath(a))
                    root = os.path.normcase(os.path.abspath(_PROJECT_DIR))
                    own = full.startswith(root + os.sep)
            except Exception:
                own = False
            return stem.strip().lower(), own
        return "", False
    except Exception:
        return "", False


def _python_script(argv) -> str:
    """The stem _python_target reads from a command line ('' for none).
    Never raises."""
    return _python_target(argv)[0]


def _voice_server_stem() -> str:
    """The script stem of VOICE_CLONE_SERVER_CMD (the clone voice server this
    box runs, whatever its file is called), '' when unset or unreadable.
    Never raises."""
    try:
        import core.config as _cfg
        raw = getattr(_cfg, "VOICE_CLONE_SERVER_CMD", "") or ""
        if isinstance(raw, (list, tuple)):
            parts = [str(p) for p in raw]
        else:
            text = str(raw).strip()
            if text.startswith("["):
                import json as _json
                parts = [str(p) for p in _json.loads(text)]
            else:
                import shlex
                parts = shlex.split(text, posix=False)
        for p in parts:
            p = p.strip().strip('"').strip("'")
            if p.lower().endswith((".py", ".pyw")):
                return _python_script(["python", p])
        return ""
    except Exception:
        return ""


def _python_role(argv, voice_server: str = "", cwd=None) -> str:
    """The spoken name of a Python process from its command line: a JARVIS
    role (_PY_ROLE_NAMES, or the configured voice server's script), "my
    <name>" for any other script of JARVIS's own folder or packages (ovh-f,
    2026-11-17: "my demo helper"), "the Python script <name>" for anything
    else that runs a script, "" when nothing can be read from it. Never
    raises."""
    try:
        stem, own = _python_target(argv, cwd)
        if not stem:
            return ""
        if voice_server and stem == voice_server:
            return _PY_ROLE_VOICE_SERVER
        if stem in _PY_ROLE_NAMES:
            return _PY_ROLE_NAMES[stem]
        words = " ".join(stem.replace("_", " ").replace("-", " ")
                         .replace(".", " ").split())
        if not words:
            return ""
        return f"my {words}" if own else f"the Python script {words}"
    except Exception:
        return ""


def _python_cmdlines(rows, limit: int = MEM_PY_CMDLINE_MAX,
                     cwds: "dict | None" = None) -> dict:
    """{pid: argv} for the Python processes in a process table (the
    ``limit`` biggest by working set), read with psutil. A process that is
    gone or denied is simply absent. `cwds` (a dict) also gets {pid: cwd}
    from the same process handle (MEM-1; absent when denied). Never
    raises."""
    out: dict = {}
    if not _HAS_PSUTIL:
        return out
    try:
        py = []
        for row in rows or ():
            try:
                pid, name, wset = int(row[0]), row[1], float(row[2])
            except Exception:
                continue
            if _is_python_image(name):
                py.append((wset, pid))
        py.sort(reverse=True)
        for _wset, pid in py[:max(0, int(limit))]:
            try:
                proc = psutil.Process(pid)
                argv = proc.cmdline()
            except Exception:
                continue
            if argv:
                out[pid] = list(argv)
            if cwds is not None and MEM_PY_TARGET_CWD:
                try:
                    cwd = proc.cwd()
                    if cwd:
                        cwds[pid] = str(cwd)
                except Exception:
                    pass
    except Exception:
        return out
    return out


def _mem_app_name(name: str, argv=None, voice_server: str = "",
                  cwd=None) -> str:
    """The spoken app name for a process image, "" for one to leave out. A
    Python process with a readable command line (``argv``) is named by what
    it runs (_python_role), else it is "Python"."""
    stem = (name or "").strip()
    if stem.lower().endswith(".exe"):
        stem = stem[:-4]
    key = stem.lower()
    if key in _MEM_SKIP:
        return ""
    if argv and key in _PY_IMAGES:
        role = _python_role(argv, voice_server, cwd)
        if role:
            return role
    if key in _MEM_APP_NAMES:
        return _MEM_APP_NAMES[key]
    if stem.islower():
        stem = stem[:1].upper() + stem[1:]
    return stem


def _memory_users(procs=None, *, own_pid: int | None = None,
                  top: int = MEM_USERS_TOP, cmdlines=None) -> list:
    """[(spoken app name, GB)] for the `top` apps holding the most RAM,
    biggest first, each at least MEM_USER_MIN_GB. `procs` is an injected
    [(pid, name, working_set_bytes)] (tests); None reads the live table.
    `cmdlines` ({pid: argv}) names each Python process by what it runs
    (v3.0.26); None reads them for the live table only (an injected table's
    pids are not this box's), so an injected table without them keeps the
    plain "Python" group.

    The metric is the WORKING SET (psutil rss): the pages actually in RAM,
    which is what the memory percent measures and what Task Manager's Memory
    column shows. Private bytes is commit - what an app has promised, much of
    it paged out or never touched (llama-server 26 GB private against 8 GB
    resident at 15:59) - so it answers "why is the commit charge high", not
    "why is the RAM high". Summed working sets double-count pages an app's
    processes share; fine for ranking, and the sizes are spoken rounded.
    JARVIS's own pid is "my own process", apart from other Python. Never
    raises."""
    try:
        rows = _read_process_memory() if procs is None else procs
        own = os.getpid() if own_pid is None else int(own_pid)
        cwds: dict = {}
        if cmdlines is None:
            cmdlines = (_python_cmdlines(rows, cwds=cwds) if procs is None
                        else {})
        voice_server = _voice_server_stem() if cmdlines else ""
        totals: dict = {}
        for row in rows or ():
            try:
                pid, name, wset = int(row[0]), str(row[1] or ""), float(row[2])
            except Exception:
                continue
            label = (_MEM_SELF_NAME if pid == own else
                     _mem_app_name(name, cmdlines.get(pid), voice_server,
                                   cwds.get(pid)))
            if not label or wset <= 0:
                continue
            totals[label] = totals.get(label, 0.0) + wset
        ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
        out = [(label, b / (1024 ** 3)) for label, b in ranked]
        return [(label, gb) for label, gb in out
                if gb >= MEM_USER_MIN_GB][:max(0, int(top))]
    except Exception:
        return []


def _speak_gb(gb: float) -> str:
    """A size said aloud: the nearest half gigabyte under 10 ("6.5", "8"),
    whole gigabytes from 10."""
    if gb >= 9.75:
        return f"{gb:.0f}"
    half = round(gb * 2) / 2
    return f"{half:.0f}" if half == int(half) else f"{half:.1f}"


def _memory_users_sentence(users) -> str:
    """"The biggest memory users are my local brain model at 8 gigabytes,
    Claude at 6.5 and Chrome at 4.5." ("" for none). Never raises."""
    try:
        bits = []
        for i, (label, gb) in enumerate(users or ()):
            size = _speak_gb(float(gb))
            if i == 0:
                size += " gigabyte" if size == "1" else " gigabytes"
            bits.append(f"{label} at {size}")
        if not bits:
            return ""
        if len(bits) == 1:
            return f"The biggest memory user is {bits[0]}."
        listed = ", ".join(bits[:-1]) + " and " + bits[-1]
        return f"The biggest memory users are {listed}."
    except Exception:
        return ""


def _short_cmd(name, argv) -> str:
    """A short, secret-free command for the log: the image, plus for Python
    the script / -m module it runs ('pythonw clone_tts_server.py',
    'python -m unittest'); never the rest of the arguments (a command line
    can carry tokens or private paths). Never raises."""
    try:
        image = _image_stem(name) or "?"
        if not (argv and image in _PY_IMAGES):
            return image
        args = [str(a) for a in argv]
        if "-m" in args[1:]:
            j = args.index("-m", 1)
            if j + 1 < len(args):
                return f"{image} -m {args[j + 1][:60]}"
        stem = _python_script(args)
        if not stem:
            return image
        for a in args[1:]:
            base = os.path.basename(a.replace("\\", "/"))
            if base.lower().startswith(stem) and base.lower().endswith(
                    (".py", ".pyw")):
                return f"{image} {base[:60]}"
        return f"{image} {stem[:60]}"
    except Exception:
        return "?"


def _memory_hogs_line(ram_pct, procs=None, *, own_pid: int | None = None,
                      cmdlines=None, top: int = MEM_HOGS_LOG_TOP) -> str:
    """One log line naming the ``top`` single processes by working set -
    pid, GB, spoken name and short command - so a 22 GB process the RAM
    alert names can be found afterwards:
    '[mem-users] RAM 91%: pid 58684 22.1 GB my voice server (pythonw
    clone_tts_server.py); pid 9001 8.0 GB my local brain model
    (llama-server); ...'. '' when there is nothing to say. Never raises."""
    try:
        rows = _read_process_memory() if procs is None else procs
        own = os.getpid() if own_pid is None else int(own_pid)
        cwds: dict = {}
        if cmdlines is None:
            cmdlines = (_python_cmdlines(rows, cwds=cwds) if procs is None
                        else {})
        voice_server = _voice_server_stem() if cmdlines else ""
        ranked = []
        for row in rows or ():
            try:
                pid, name, wset = int(row[0]), str(row[1] or ""), float(row[2])
            except Exception:
                continue
            if wset <= 0 or _image_stem(name) in _MEM_SKIP:
                continue
            ranked.append((wset, pid, name))
        ranked.sort(reverse=True)
        bits = []
        for wset, pid, name in ranked[:max(0, int(top))]:
            argv = cmdlines.get(pid)
            label = (_MEM_SELF_NAME if pid == own else
                     _mem_app_name(name, argv, voice_server,
                                   cwds.get(pid))) or name
            bits.append(f"pid {pid} {wset / (1024 ** 3):.1f} GB {label} "
                        f"({_short_cmd(name, argv)})")
        if not bits:
            return ""
        return (f"  [mem-users] RAM {float(ram_pct):.0f}%: "
                + "; ".join(bits))
    except Exception:
        return ""


def _log_memory_hogs(ram_pct) -> str:
    """Print _memory_hogs_line for the live process table (the RAM alert
    calls this when it fires, so the culprit's pid is on record even when
    the spoken alert is held and dropped). Returns the line. Never
    raises."""
    try:
        line = _memory_hogs_line(ram_pct)
        if line:
            print(line)
        return line
    except Exception:
        return ""


def _on_demand_report(pulse: dict, said: str = "", *, procs=None,
                      own_pid: int | None = None, own_busy=None,
                      gpu_procs=None) -> str:
    """The asked-for pulse. With an abnormal reading (by _abnormal_reasons)
    it opens with that reading's own line instead of "All systems nominal" -
    a reading of this PC first, the memory one when he asked about memory -
    and the body leaves that metric out. High RAM, or `said` (his words plus
    the action argument) asking about memory, adds the biggest memory users.
    Keeps the closing offer: he asked. Never raises (falls back to the plain
    report)."""
    try:
        # Never the 'gpu' reason: during an asked-for turn JARVIS's own model
        # is by definition busy (transcribing / answering this very turn), and
        # "GPU pinned at 99 percent" is the 09-29/10-02 false alarm below. The
        # body still says "GPU working hard at N percent", as in 3.0.4.
        all_reasons = _abnormal_reasons(pulse)
        reasons = [r for r in all_reasons if r[0] != "gpu"]
        gpu_hit = len(reasons) != len(all_reasons)
        asked_memory = _asks_about_memory(said)
        lead_key, lead = "", ""
        extra_keys: tuple = ()
        # Another PC reading only outranks the memory lead while the RAM
        # itself is not abnormal: with RAM over RAM_ABNORMAL_PCT the memory
        # question IS the abnormal reading (the 3.0.6 order, kept).
        pc_others = ([] if any(r[0] == "ram" for r in reasons) else
                     [r for r in reasons
                      if r[0] not in _NEWS_LEADS and r[0] != "ram"])
        if asked_memory and _memory_answer_enabled():
            # v3.0.7 (live 2026-10-28 18:53 "Why is the RAM so high?" at 82 %,
            # under RAM_ABNORMAL_PCT): the reply opened with the all-nominal
            # line and any users came last, behind every other reading. He
            # asked about the memory: its number leads, the users follow it.
            # Review: unless another reading of this PC is abnormal (CPU,
            # disk, battery ...): "why is the CPU so high, is it a memory
            # leak?" must still open with the CPU line, the memory sentence
            # right after it.
            mem_line = _memory_lead(pulse.get("ram_pct", 0.0))
            if pc_others:
                lead_key, lead = pc_others[0]
                lead = f"{lead} {mem_line}"
                extra_keys = ("ram",)
            else:
                lead_key, lead = "ram", mem_line
        elif reasons:
            by_key = dict(reasons)
            pc = [r for r in reasons if r[0] not in _NEWS_LEADS]
            if asked_memory and "ram" in by_key:
                lead_key, lead = "ram", by_key["ram"]
            else:
                lead_key, lead = (pc or reasons)[0]
        gpu_mine = False
        if gpu_hit and _gpu_explained():
            # Live 2026-10-28 17:54:26 "how's the computer doing?" -> "All
            # systems nominal, sir. ... GPU working hard at 97 percent" (over
            # GPU_UTIL_ABNORMAL_PCT, said as fine and never explained). Ours
            # (the local model ran within OWN_INFERENCE_GRACE_S - it just
            # answered this turn): said as "that's me thinking". Not ours:
            # "nominal" would be wrong, so the GPU is named as the exception -
            # in plain words, not the proactive "pinned" alarm (3.0.5: an
            # asked-for pulse never opens with that).
            # Review F4: recency alone is always True on a voice turn (the
            # local brain's own POST ended moments ago), so a game pinning the
            # card at 97 % was called "me thinking". "Mine" now also needs the
            # per-process reading (as the proactive path has had since
            # 2026-10-01): every busy process is the local model server or
            # JARVIS. A game among them, nobody busy (the POST is over), or no
            # reading at all -> no cause is claimed; the GPU is just the
            # exception.
            if _gpu_is_mine(own_busy, gpu_procs, own_pid=own_pid):
                gpu_mine = True
            elif not lead:
                lead_key, lead = "gpu", _gpu_exception_lead(pulse)
        users = None
        if asked_memory or pulse.get("ram_pct", 0.0) >= RAM_ABNORMAL_PCT:
            users = _memory_users(procs, own_pid=own_pid)
        return _format_report(pulse, lead=lead, lead_key=lead_key,
                              mem_users=users, gpu_mine=gpu_mine,
                              also_said=extra_keys)
    except Exception:
        return _format_report(pulse)


def _memory_lead(ram_pct) -> str:
    """The memory reading said plainly: "Memory at 82 percent, sir." and, at
    RAM_ABNORMAL_PCT or over, the proactive wording "Memory at 92 percent,
    sir — getting tight." (one string for both paths). Never raises."""
    try:
        ram = float(ram_pct)
    except Exception:
        ram = 0.0
    if ram >= RAM_ABNORMAL_PCT:
        return f"Memory at {ram:.0f} percent, sir — getting tight."
    return f"Memory at {ram:.0f} percent, sir."


def _memory_answer_enabled() -> bool:
    """core.config.SYSTEM_PULSE_MEMORY_ANSWER, read live (default True)."""
    try:
        import core.config as _cfg
        return bool(getattr(_cfg, "SYSTEM_PULSE_MEMORY_ANSWER", True))
    except Exception:
        return True


def _gpu_is_mine(own_busy=None, gpu_procs=None, *,
                 own_pid: int | None = None) -> bool:
    """Is a high GPU reading JARVIS's own inference? Both checks of review
    F4: the local model ran within OWN_INFERENCE_GRACE_S AND every busy GPU
    process is the local model server or JARVIS (_gpu_load_is_ours). Never
    raises."""
    try:
        return bool((own_busy or _own_inference_recent)()
                    and _gpu_load_is_ours(gpu_procs, own_pid=own_pid))
    except Exception:
        return False


def _gpu_mine_line(pulse: dict) -> str:
    """"The GPU's busy at 97 percent - that's me thinking." (or "warm at N
    degrees" when only the temperature is read); "" with no GPU reading.
    Pure; never raises."""
    try:
        util = pulse.get("gpu_util_pct")
        if util is not None:
            return f"The GPU's busy at {util:.0f} percent - that's me thinking."
        temp = pulse.get("gpu_temp_c")
        if temp is not None:
            return f"The GPU's warm at {spoken_temp_f(temp)} - that's me thinking."
    except Exception:
        pass
    return ""


def _current_pulse() -> dict:
    """The HUD loop's pulse when it is at most PULSE_CACHE_MAX_AGE_SECONDS
    old (no nvidia-smi / net sample on the voice thread), else a live
    gather (cache empty or stale: the first call before the loop ran)."""
    pulse = None
    with _pulse_cache_lock:
        cached = _pulse_cache
    if (cached
            and (time.time() - cached.get("ts", 0.0))
            <= PULSE_CACHE_MAX_AGE_SECONDS):
        pulse = cached.get("pulse")
    if not pulse:
        pulse = _gather_pulse()
    return pulse


# Said when no app holds MEM_USER_MIN_GB or the process table could not be
# read: the honest "I can't name one", never a guess.
_MEM_USERS_NONE = "I can't single out one app holding much of it just now."


def memory_answer(said: str = "", *, pulse=None, procs=None,
                  own_pid: int | None = None, own_busy=None,
                  gpu_procs=None) -> str:
    """The spoken answer to an explicit memory question (v3.0.7; the
    core/fast_paths.py memory grammar calls it before the LLM).

    Live 2026-10-28 18:53 "Why is the RAM so high?" at 82 %, under
    RAM_ABNORMAL_PCT, went through the model to system_pulse, which opened
    with the all-nominal line, said JARVIS's own inference load on the GPU
    as unexplained hard work, and left any memory users to the very end.
    Now: the percent
    plainly (_memory_lead), then the biggest users (_memory_users), then,
    when the GPU is high AND it is JARVIS's own inference (_gpu_is_mine, the
    F4 rule, under SYSTEM_PULSE_GPU_EXPLAINED), "that's me thinking". A high
    GPU that is not his own is left out: he asked about memory.

    `said` is his words (unused by the wording today; the caller passes
    them so a later grammar can); the keyword-only arguments are test seams
    (None = live). "" when SYSTEM_PULSE_MEMORY_ANSWER is off or there is no
    memory reading, so the caller falls through to the model. Never
    raises."""
    try:
        if not _memory_answer_enabled():
            return ""
        pulse = pulse if pulse is not None else _current_pulse()
        ram = float((pulse or {}).get("ram_pct") or 0.0)
        if ram <= 0.0:
            return ""
        parts = [_memory_lead(ram)]
        users = _memory_users(procs, own_pid=own_pid)
        parts.append(_memory_users_sentence(users) or _MEM_USERS_NONE)
        gpu_high = any(k == "gpu" for k, _ in _abnormal_reasons(pulse))
        if (gpu_high and _gpu_explained()
                and _gpu_is_mine(own_busy, gpu_procs, own_pid=own_pid)):
            mine = _gpu_mine_line(pulse)
            if mine:
                parts.append(mine)
        return " ".join(p for p in parts if p)
    except Exception:
        return ""


# The only users "clear the RAM" offers to close: apps of his with a window
# whose title "close <name>" matches (core/actions._act_close_window, the
# window's own X button). Never JARVIS, his helpers or his brain, never
# Windows' own processes, and never a name the close would not find ("VS
# Code": its windows say "Visual Studio Code"; an unknown image name such
# as a service host) - the offer must be one sentence that works.
_MEM_CLOSABLE = frozenset({
    "Chrome", "Edge", "Firefox", "Claude", "Bambu Studio", "OBS", "Discord",
    "Spotify", "Fortnite",
})
# No failure marker in either line (core/failure_markers: "can't", "could
# not" ...): a result carrying one goes to the failure follow-up, where the
# model invented the 11-16 "I don't have the permissions" line.
FREE_MEMORY_CANT = ("Memory another program holds only comes back when that "
                    "program closes, and closing one is your call.")
_FREE_MEMORY_NO_USERS = "No one app is holding much of it just now."


def _closable(label: str) -> bool:
    return label in _MEM_CLOSABLE


def free_memory_answer(said: str = "", *, pulse=None, procs=None,
                       own_pid: int | None = None) -> str:
    """The answer to "clear the RAM" / "free up some memory" (the
    free_memory action and the core/fast_paths.py grammar).

    Live 2026-11-16 12:11:36 "Jarvis, try to clear the ram." ran the
    invented [ACTION: clear_ram] ("[router-miss] clear_ram unknown"), and
    the reply was "I don't have the permissions to reach into the system
    core like that" - false: there was no handler at all. The honest answer:
    the reading, the biggest users, and that memory another program holds
    is freed only by closing it, which is his call - with the biggest one
    he can close named, so "close Chrome" is one sentence away. Nothing is
    closed, unloaded or trimmed here: unloading the brain model would only
    make the next answer slower. Never raises."""
    try:
        pulse = pulse if pulse is not None else _current_pulse()
        ram = float((pulse or {}).get("ram_pct") or 0.0)
        users = _memory_users(procs, own_pid=own_pid)
        parts = [_memory_lead(ram)] if ram > 0.0 else []
        parts.append(_memory_users_sentence(users) or _FREE_MEMORY_NO_USERS)
        parts.append(FREE_MEMORY_CANT)
        target = next((label for label, _gb in users if _closable(label)), "")
        if target:
            parts.append(f"Say 'close {target}' and I'll close it.")
        if any(label == "my local brain model" for label, _gb in users):
            parts.append("Unloading my brain model would only make my next "
                         "answer slower.")
        return " ".join(p for p in parts if p)
    except Exception:
        return FREE_MEMORY_CANT


def _gpu_load_is_ours(gpu_procs=None, *, own_pid: int | None = None) -> bool:
    """True only when the per-process GPU reading (``gpu_procs`` or one
    _gpu_busy_processes() call) shows busy processes and every one of them is
    the local model server or JARVIS itself. False for any other busy process
    (a game), for nobody busy, and for no reading (None). Never raises."""
    try:
        rows = (gpu_procs or _gpu_busy_processes)()
        if not rows:
            return False
        own = os.getpid() if own_pid is None else own_pid
        return all(_is_local_model_server(r[0]) or r[1] == own for r in rows)
    except Exception:
        return False


def _gpu_explained() -> bool:
    """core.config.SYSTEM_PULSE_GPU_EXPLAINED, read live (default True)."""
    try:
        import core.config as _cfg
        return bool(getattr(_cfg, "SYSTEM_PULSE_GPU_EXPLAINED", True))
    except Exception:
        return True


def _gpu_exception_lead(pulse: dict) -> str:
    """"All nominal apart from the GPU, sir: it's working hard at 97 percent."
    (or running hot at N degrees, the temperature fallback). Pure; never
    raises."""
    try:
        util = pulse.get("gpu_util_pct")
        if util is not None:
            return (f"All nominal apart from the GPU, sir: it's working hard "
                    f"at {util:.0f} percent.")
        return (f"All nominal apart from the GPU, sir: it's running hot at "
                f"{spoken_temp_f(pulse.get('gpu_temp_c', 0.0))}.")
    except Exception:
        return "All nominal apart from the GPU, sir."


# ─── JARVIS's own GPU load (2026-09-29) ─────────────────────────────────
# The pulse read "GPU pinned at 99 percent" while the load was JARVIS's OWN
# local model answering a turn / reading a screenshot / re-priming, and spoke
# it as an abnormal event. core.local_traffic tracks every local-model POST
# the monolith makes; while one is in flight or finished within
# OWN_INFERENCE_GRACE_S, a high GPU reading is presumed ours. The pulse then
# waits (bounded) for our inference to settle and samples again, so genuine
# sustained external load (a game, a render) is still reported.
OWN_INFERENCE_GRACE_S   = 10.0
OWN_INFERENCE_SETTLE_S  = 60.0    # max wait for our own inference to stop


def _own_inference_recent(window_s: float = OWN_INFERENCE_GRACE_S) -> bool:
    """Is JARVIS's own local model running, or did it finish < window_s ago?
    False when the tracker is unavailable. Never raises."""
    try:
        from core import local_traffic as _lt
        return bool(_lt.own_inference_recent(window_s))
    except Exception:
        return False


def _drop_self_inflicted_gpu(pulse: dict, reasons: list, *,
                             own_busy=None, regather=None, sleep=None,
                             clock=None, settle_s: float | None = None
                             ) -> tuple[dict, list]:
    """Return (pulse, reasons) with a 'gpu' reason removed when the GPU load
    is JARVIS's own inference. Other reasons are untouched.

    When the gpu reason fires while our own inference is recent: wait (up to
    settle_s, polling) until it has been idle for OWN_INFERENCE_GRACE_S, then
    re-gather ONCE. Still pinned with our inference idle -> it is someone
    else's load: keep a fresh gpu reason (and the fresh pulse). Otherwise, or
    if ours never settled, drop it -- a later tick re-checks (the cooldown is
    only stamped for reasons actually spoken). Never raises."""
    try:
        if not any(k == "gpu" for k, _ in reasons):
            return pulse, reasons
        own_busy = own_busy or _own_inference_recent
        if not own_busy():
            return pulse, reasons
        regather = regather or _gather_pulse
        sleep = sleep or time.sleep
        clock = clock or time.monotonic
        limit = OWN_INFERENCE_SETTLE_S if settle_s is None else settle_s
        deadline = clock() + max(0.0, limit)
        while own_busy() and clock() < deadline:
            sleep(1.0)
        others = [(k, lead) for (k, lead) in reasons if k != "gpu"]
        if not own_busy():
            fresh = regather()
            fresh_gpu = [(k, lead) for (k, lead) in _abnormal_reasons(fresh)
                         if k == "gpu"]
            if fresh_gpu:
                return fresh, fresh_gpu + others
        print("  [pulse] gpu reading suppressed (JARVIS's own local model)")
        return pulse, others
    except Exception:
        return pulse, reasons


# ─── is a pinned GPU news? (2026-10-02) ─────────────────────────────────
# Live 2026-10-01 19:36:35: "GPU pinned at 100 percent" from ONE nvidia-smi
# sample, while the load was the shared local model server (llama-server on
# the 3090, serving another client) - not JARVIS's own traffic, which is all
# _drop_self_inflicted_gpu knows about. A gpu reason now survives only when
# GPU_HIGH_SAMPLES_REQUIRED samples agree AND the busy processes are not just
# the local model server and JARVIS itself.

def _gpu_busy_processes() -> list | None:
    """[(image_lower, pid, sm_pct, gpu_index)] for every process using a GPU's
    SMs at or above GPU_PROC_BUSY_SM_PCT, from one `nvidia-smi pmon -c 1 -s u`
    sample. None when the per-process reading is unavailable (no nvidia-smi,
    an error, no header): the caller then cannot attribute the load and keeps
    the reason. Never raises."""
    try:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        out = subprocess.run(
            [exe, "pmon", "-c", "1", "-s", "u"],
            capture_output=True, text=True, timeout=6.0,
            creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0),
        )
        return _parse_pmon(out.stdout or "", with_gpu=True)
    except Exception:
        return None


def _read_pinned_gpus() -> set | None:
    """The indices of the GPUs at or over GPU_UTIL_ABNORMAL_PCT right now
    (`nvidia-smi --query-gpu=index,utilization.gpu`), or None when that
    cannot be read. Never raises. v3.0.26: from core.gpu_sampler's per-card
    NVML reading first (NVML numbers the cards in PCI order, as nvidia-smi
    and its pmon do); nvidia-smi only without NVML."""
    shared = _shared_gpu_sample()
    if shared is not None:
        try:
            pinned_nvml: set = set()
            seen_nvml = False
            for g in shared.get("gpus") or ():
                util = g.get("util_pct")
                if util is None or g.get("index") is None:
                    continue
                seen_nvml = True
                if float(util) >= GPU_UTIL_ABNORMAL_PCT:
                    pinned_nvml.add(int(g["index"]))
            if seen_nvml:
                return pinned_nvml
        except Exception:
            pass
    try:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        out = subprocess.run(
            [exe, "--query-gpu=index,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0,
            creationflags=(subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0),
        )
        pinned: set = set()
        seen = False
        for line in (out.stdout or "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            seen = True
            if int(parts[1]) >= GPU_UTIL_ABNORMAL_PCT:
                pinned.add(int(parts[0]))
        return pinned if seen else None
    except Exception:
        return None


def _parse_pmon(text: str, with_gpu: bool = False) -> list | None:
    """Parse `nvidia-smi pmon -s u` output (see _gpu_busy_processes). The
    column layout differs by driver, so it is read from the '# gpu pid ...'
    header. None when there is no header. ``with_gpu`` adds each row's GPU
    index (None when the column is unreadable). Never raises."""
    try:
        cols = None
        busy: list = []
        for line in (text or "").splitlines():
            raw = line.strip()
            if not raw:
                continue
            if raw.startswith("#"):
                names = raw.lstrip("#").split()
                if cols is None and "pid" in names and "sm" in names:
                    cols = names
                continue
            if cols is None:
                continue
            fields = raw.split()
            if len(fields) < len(cols):
                continue
            row = dict(zip(cols, fields))
            try:
                pid = int(row.get("pid", "-"))
            except ValueError:
                continue
            sm_raw = row.get("sm", "-")
            sm = int(sm_raw) if sm_raw.isdigit() else 0
            if sm < GPU_PROC_BUSY_SM_PCT:
                continue
            # The image name is the LAST column and may itself hold spaces.
            image = " ".join(fields[len(cols) - 1:]).strip().lower()
            if with_gpu:
                gpu_raw = row.get("gpu", "-")
                gpu = int(gpu_raw) if gpu_raw.isdigit() else None
                busy.append((image, pid, sm, gpu))
            else:
                busy.append((image, pid, sm))
        return busy if cols is not None else None
    except Exception:
        return None


def _is_local_model_server(image: str) -> bool:
    name = (image or "").strip().lower()
    return any(name.startswith(p) for p in LOCAL_MODEL_SERVER_IMAGES)


def _qualify_gpu_reason(pulse: dict, reasons: list, *, sample=None,
                        sleep=None, busy_procs=None, own_pid=None,
                        pinned_gpus=None) -> tuple[dict, list]:
    """Return (pulse, reasons) with the 'gpu' reason removed unless the GPU is
    genuinely and unexpectedly busy:
      1. GPU_HIGH_SAMPLES_REQUIRED samples (this one + fresh reads
         GPU_RESAMPLE_GAP_S apart) must all be pinned;
      2. on the PINNED GPU(s) (per-GPU utilisation; every GPU when that is
         unknown), the load must be someone else's: processes other than the
         local model server and JARVIS's own, carrying more of it than the
         model server does. Unattributable load (pmon unavailable, nobody
         busy on the pinned GPU) is kept.
    Review repair (2026-10-02): any process at 10 % on EITHER GPU used to
    count, so the branch's own captured sample (llama-server 99 %, chrome
    16 % on the 3090) kept the alert, and an idle claude.exe reads 11 %.
    Other reasons are untouched. Never raises (on an error: unchanged)."""
    try:
        if not any(k == "gpu" for k, _ in reasons):
            return pulse, reasons
        first = pulse.get("gpu_util_pct")
        if first is None:
            return pulse, reasons        # the temperature fallback path
        sample = sample or _read_gpu_util_pct
        sleep = sleep or time.sleep
        busy_procs = busy_procs or _gpu_busy_processes
        own = os.getpid() if own_pid is None else own_pid
        others = [(k, lead) for (k, lead) in reasons if k != "gpu"]
        for _ in range(max(0, int(GPU_HIGH_SAMPLES_REQUIRED) - 1)):
            sleep(GPU_RESAMPLE_GAP_S)
            util = sample()
            if util is None or util < GPU_UTIL_ABNORMAL_PCT:
                then = "n/a" if util is None else f"{util:.0f} %"
                print(f"  [pulse] gpu reading suppressed (not sustained: "
                      f"{first:.0f} % then {then})")
                return pulse, others
        procs = busy_procs()
        if procs:
            rows = [(p[0], p[1], p[2], p[3] if len(p) > 3 else None)
                    for p in procs]
            if any(r[3] is not None for r in rows):
                pinned = (pinned_gpus or _read_pinned_gpus)()
                if pinned:
                    rows = [r for r in rows if r[3] is None or r[3] in pinned]
            if not rows:
                return pulse, reasons     # nobody busy on the pinned GPU
            server_sm = sum(r[2] for r in rows if _is_local_model_server(r[0]))
            foreign = [r for r in rows
                       if not _is_local_model_server(r[0]) and r[1] != own]
            foreign_sm = sum(r[2] for r in foreign)
            if not foreign or server_sm > foreign_sm:
                who = ("the local model server" if server_sm
                       else "JARVIS's own processing")
                names = ", ".join(sorted({r[0] for r in rows}))
                print(f"  [pulse] gpu reading suppressed ({who} is busy: "
                      f"{names})")
                return pulse, others
        return pulse, reasons
    except Exception:
        return pulse, reasons


# ─── background threads ──────────────────────────────────────────────────

def _hud_publish_loop() -> None:
    while True:
        try:
            pulse = _gather_pulse()
            # Cache the gathered pulse so the voice action can format from it
            # instead of re-running the blocking collect on the main thread.
            global _pulse_cache
            with _pulse_cache_lock:
                _pulse_cache = {"pulse": pulse, "ts": time.time()}
            strip = _format_hud_strip(pulse)
            if strip:
                _publish_hud_strip(strip)
        except Exception as e:
            print(f"  [pulse] hud publish error: {e}")
        time.sleep(PULSE_HUD_REFRESH_SECONDS)


def _battery_monitor_owns() -> bool:
    """True while skills/battery.py's monitor is running (v3.0.28). It owns
    the spoken low-battery warning then - its lines are per threshold, carry
    the time left and are dropped when he plugs in - so this loop's own
    "Battery at N percent" reason would be a second copy of the same news.
    False when the skill is absent, its monitor is off (BATTERY_MONITOR_
    ENABLED, no battery) or anything goes wrong: then this loop warns as
    before."""
    try:
        mod = sys.modules.get("skill_battery")
        owns = getattr(mod, "battery_monitor_owns", None) if mod is not None else None
        return bool(owns()) if callable(owns) else False
    except Exception:
        return False


def _drop_owned_battery_reason(reasons):
    """The proactive reasons without "battery" while the battery monitor owns
    it. Only the proactive line: an asked-for pulse still reports the
    battery."""
    if not any(k == "battery" for k, _ in reasons) or not _battery_monitor_owns():
        return reasons
    return [(k, lead) for k, lead in reasons if k != "battery"]


def _status_quiet_reason() -> str:
    """Why the companion says an unprompted status line must wait (bobert_
    companion.status_speech_quiet_reason: he spoke within PROACTIVE_STATUS_
    IDLE_S, or he sounds stressed), '' = speak. Only an already-loaded
    companion is asked (never imported here). Never raises ('')."""
    try:
        bc = sys.modules.get("bobert_companion")
        fn = getattr(bc, "status_speech_quiet_reason", None) if bc else None
        return str(fn() or "") if callable(fn) else ""
    except Exception:
        return ""


# Abnormal reasons that are never held for PROACTIVE_STATUS_IDLE_S and are
# queued urgent (review 2026-12-11): the C drive nearly full and a failed
# print; "ram" only at RAM_REALERT_CRITICAL_PCT or over (_urgent_reason).
_URGENT_REASON_KEYS = frozenset({"disk", "bambu_fail"})


def _urgent_reason(key: str, pulse) -> bool:
    """True for an abnormal reason that must not wait for him to go idle.
    Never raises (False)."""
    try:
        if key in _URGENT_REASON_KEYS:
            return True
        if key == "ram":
            from core import config as _cfg
            crit = float(getattr(_cfg, "RAM_REALERT_CRITICAL_PCT", 0) or 0)
            return crit > 0 and float((pulse or {}).get("ram_pct") or 0) >= crit
        return False
    except Exception:
        return False


def _proactive_loop() -> None:
    time.sleep(INITIAL_PROACTIVE_DELAY_SECONDS)
    while True:
        try:
            pulse = _gather_pulse()
            reasons = _drop_owned_battery_reason(_abnormal_reasons(pulse))
            # A pinned GPU during JARVIS's own inference is not news.
            pulse, reasons = _drop_self_inflicted_gpu(pulse, reasons)
            # ...nor one sample, nor the shared local model server's load.
            pulse, reasons = _qualify_gpu_reason(pulse, reasons)
            now = time.time()
            with _alert_lock:
                fresh_reasons = [
                    (k, lead) for (k, lead) in reasons
                    if (now - _last_abnormal_alert.get(k, 0.0)) > PROACTIVE_COOLDOWN_SECONDS
                ]
            _quiet = _status_quiet_reason() if fresh_reasons else ""
            if _quiet:
                # PROACTIVE_STATUS_IDLE_S (2026-12-11): not now, and the
                # cool-down is NOT stamped, so a later tick can say it once
                # he has been idle long enough - except the news that cannot
                # wait (review 2026-12-11: the disk nearly full, a failed
                # print, memory heading for out-of-memory).
                urgent_only = [(k, lead) for k, lead in fresh_reasons
                               if _urgent_reason(k, pulse)]
                if len(urgent_only) < len(fresh_reasons):
                    print(f"  [pulse] proactive held: {_quiet}")
                fresh_reasons = urgent_only
            if fresh_reasons:
                # Lead the report with the first abnormal item, then drop the
                # full pulse sentence behind it so the user gets context.
                key, lead = fresh_reasons[0]
                if key in _NEWS_LEADS:
                    # ...unless the news is not a reading of this PC: then the
                    # leads alone, no numbers behind them.
                    message = " ".join(text for _k, text in fresh_reasons)
                else:
                    message = _format_report(pulse, lead=lead, lead_key=key,
                                             proactive=True)
                if any(_urgent_reason(k, pulse) for k, _ in fresh_reasons):
                    # Urgent: the drain's status gate never drops it.
                    _enqueue_speech(message, urgent=True)
                else:
                    _enqueue_speech(message)
                with _alert_lock:
                    for k, _ in fresh_reasons:
                        _last_abnormal_alert[k] = now
                print(f"  [pulse] proactive fired (reasons: {[k for k,_ in fresh_reasons]})")
        except Exception:
            logging.exception("  [pulse] proactive loop error")
        time.sleep(PULSE_PROACTIVE_INTERVAL_SECONDS)


# ─── focused answers (v3.0.36) ───────────────────────────────────────────
# Live 2026-12-11 (daily test): system_pulse was the catch-all for every PC
# question and always spoke the same CPU/RAM/GPU readout. "how much space do
# I have left on D" (3 of 3), "how long has the PC been on" (2 of 2) and
# "what's the CPU temp right now" were never answered, although the pulse
# already reads uptime. The turn's words (and the action argument) now pick
# a focused answer; anything else is the full report, as before.

_DRIVE_WORD = r"(?:drive|disk|ssd|hdd|storage)"
_SPACE_WORD = r"(?:space|free|room|full|left|storage|capacity)"
# A drive letter: "the D drive", "drive D", "D:", "on D", "what about C".
# 'a' is never read as a letter on its own ("a drive" is an article).
# Strong forms name the drive outright; the weak ones ("on D", "what about
# C") are just a trailing letter, so "turn on x" / "focus on b" are NOT a
# drive: "on D" counts only beside a space or drive word, and a bare "what
# about C" only when C is one of this PC's fixed drives.
_DRIVE_LETTER_RES = (
    re.compile(r"\b([b-z])\s*(?::|\s+drive\b)"),
    re.compile(r"\bdrive\s+([b-z])\b"),
)
_DRIVE_ON_LETTER_RE = re.compile(
    r"\bon\s+(?:my\s+|the\s+)?([b-z])\b\s*(?:[?.!,]|$)")
_DRIVE_ABOUT_LETTER_RE = re.compile(
    r"^(?:and\s+)?(?:what|how)\s+about\s+(?:my\s+|the\s+)?"
    r"([b-z])\b\s*[?.!]*$")
_DRIVE_CONTEXT_RE = re.compile(
    r"\b(?:" + _SPACE_WORD[3:-1] + r"|" + _DRIVE_WORD[3:-1] + r")s?\b")
_DRIVE_Q_RE = re.compile(
    r"\b" + _SPACE_WORD + r"\b.*\b" + _DRIVE_WORD + r"s?\b|\b" + _DRIVE_WORD
    + r"s?\b.*\b" + _SPACE_WORD + r"\b|\bdisk\s+space\b|\bhow\s+much\s+"
    r"(?:space|storage|room)\b")
_PC_WORD = r"(?:pc|computer|machine|system|desktop|rig|box)"
_UPTIME_Q_RE = re.compile(
    r"\bup\s*-?\s*time\b"
    r"|\bhow\s+long\b.*\b" + _PC_WORD + r"\b.*\b(?:on|up|running)\b"
    r"|\bwhen\s+did\s+(?:i|you|the\s+" + _PC_WORD + r"|my\s+" + _PC_WORD
    + r"|it)\s+(?:last\s+)?(?:re)?(?:boot|start)(?:ed)?\b"
    r"|\b(?:last|since\s+the\s+last)\s+(?:re)?boot\b"
    r"|\blast\s+restart\b")
_TEMP_WORD_RE = re.compile(
    r"\b(?:temps?|temperatures?|hot|warm|cool|cold|degrees|heat|"
    r"overheat\w*|thermals?)\b")
_CPU_WORD_RE = re.compile(r"\b(?:cpu|processor|chip)\b")
_GPU_WORD_RE = re.compile(r"\b(?:gpu|graphics(?:\s+card)?|video\s+card)\b")
_PC_WORD_RE = re.compile(r"\b" + _PC_WORD + r"\b")


def _drive_usage(letter: str):
    """(free_gb, total_gb) for one drive letter, None when it cannot be read
    (no such drive, no psutil). The seam tests fake. Never raises."""
    if not _HAS_PSUTIL:
        return None
    try:
        u = psutil.disk_usage(f"{letter.upper()}:\\")
        return u.free / (1024 ** 3), u.total / (1024 ** 3)
    except Exception:
        return None


def _fixed_drive_letters() -> list:
    """Letters of the PC's fixed drives ("C", "D" ...), [] when unreadable.
    The seam tests fake. Never raises."""
    if not _HAS_PSUTIL:
        return []
    out = []
    try:
        for p in psutil.disk_partitions(all=False):
            opts = (getattr(p, "opts", "") or "").lower()
            if "cdrom" in opts or "removable" in opts:
                continue
            dev = (getattr(p, "device", "") or "").strip()
            if len(dev) >= 2 and dev[1] == ":" and dev[0].isalpha():
                out.append(dev[0].upper())
    except Exception:
        return []
    return sorted(set(out))


def _speak_size(gb: float) -> str:
    """1534.2 -> "1.5 terabytes", 212.4 -> "212 gigabytes"."""
    if gb >= 1000.0:
        return f"{gb / 1024.0:.1f} terabytes"
    if gb >= 10.0:
        return f"{gb:.0f} gigabytes"
    return f"{gb:.1f} gigabytes"


def _drive_letter_in(text: str, letters=None) -> str:
    """The drive letter the turn names, "" when none. `letters` is the
    fixed-drive seam (_fixed_drive_letters), read only for a bare
    "what about C"."""
    for rx in _DRIVE_LETTER_RES:
        m = rx.search(text)
        if m:
            return m.group(1).upper()
    m = _DRIVE_ON_LETTER_RE.search(text)
    if m and _DRIVE_CONTEXT_RE.search(text):
        return m.group(1).upper()
    m = _DRIVE_ABOUT_LETTER_RE.search(text)
    if m:
        letter = m.group(1).upper()
        try:
            known = list((letters or _fixed_drive_letters)())
        except Exception:
            known = []
        if letter in known:
            return letter
    return ""


def _drive_answer(text: str, *, usage=None, letters=None) -> str:
    usage = usage or _drive_usage
    letter = _drive_letter_in(text, letters)
    wanted = [letter] if letter else list((letters or _fixed_drive_letters)())
    if not wanted:
        return "I'm not able to read the drives just now, sir."
    bits, missing = [], []
    for L in wanted:
        u = usage(L)
        if not u:
            missing.append(L)
            continue
        free, total = u
        bits.append(f"the {L} drive has {_speak_size(free)} free of "
                    f"{_speak_size(total)}")
    if not bits:
        if letter:
            return f"There's no {letter} drive on this PC that I can read, sir."
        return "I'm not able to read the drives just now, sir."
    line = "; ".join(bits)
    line = line[0].upper() + line[1:] + ", sir."
    if missing:
        line += (" The " + ", ".join(f"{m}" for m in missing)
                 + " drive was not readable.")
    return line


def _uptime_answer(uptime_s: float, now: float | None = None) -> str:
    if not uptime_s or uptime_s <= 0:
        return "I'm not able to read how long the PC has been on, sir."
    import datetime as _dt
    now = time.time() if now is None else now
    boot = _dt.datetime.fromtimestamp(now - uptime_s)
    today = _dt.datetime.fromtimestamp(now).date()
    clock = boot.strftime("%I:%M %p").lstrip("0")
    if boot.date() == today:
        since = f"since {clock} today"
    elif (today - boot.date()).days == 1:
        since = f"since yesterday at {clock}"
    elif (today - boot.date()).days < 7:
        since = f"since {boot.strftime('%A')} at {clock}"
    else:
        since = f"since {boot.strftime('%B')} {boot.day}"
    return f"The PC has been on for {_fmt_uptime(uptime_s)}, sir - {since}."


def _temp_answer(text: str, pulse: dict) -> str:
    want_cpu = bool(_CPU_WORD_RE.search(text))
    want_gpu = bool(_GPU_WORD_RE.search(text))
    if not (want_cpu or want_gpu):
        want_cpu = want_gpu = True
    bits = []
    if want_cpu:
        t = spoken_temp_f(pulse.get("cpu_temp_c"))
        bits.append(f"the CPU is at {t}" if t
                    else "the CPU temperature is not readable right now")
    if want_gpu:
        t = spoken_temp_f(pulse.get("gpu_temp_c"))
        bits.append(f"the GPU is at {t}" if t
                    else "the GPU temperature is not readable right now")
    line = " and ".join(bits)
    return line[0].upper() + line[1:] + ", sir."


def _focused_answer(said: str, pulse_fn=None, *, usage=None, letters=None,
                    now: float | None = None) -> str:
    """The answer to the one thing a PC question asked - a drive's free
    space, how long the PC has been on, the CPU/GPU temperature - or "" when
    it asked for the general state (the full report answers that).
    `pulse_fn` returns the pulse dict (read only when a temperature or the
    uptime is asked). Never raises ("" on any error)."""
    try:
        text = " ".join(str(said or "").lower().replace("'", "").split())
        if not text:
            return ""
        pulse_fn = pulse_fn or _current_pulse
        if _DRIVE_Q_RE.search(text) or _drive_letter_in(text, letters):
            return _drive_answer(text, usage=usage, letters=letters)
        if _UPTIME_Q_RE.search(text):
            up = (pulse_fn() or {}).get("uptime_seconds") or 0.0
            return _uptime_answer(up, now=now)
        if _TEMP_WORD_RE.search(text) and (
                _CPU_WORD_RE.search(text) or _GPU_WORD_RE.search(text)
                or _PC_WORD_RE.search(text)):
            return _temp_answer(text, pulse_fn() or {})
    except Exception:
        return ""
    return ""


# ─── action registration ─────────────────────────────────────────────────

def register(actions):
    def system_pulse(arg: str = "") -> str:
        try:
            # The loop's recent pulse (no nvidia-smi + 0.6 s net sample on the
            # main voice thread), else a live gather (_current_pulse).
            pulse = _current_pulse()
            # Not _format_report(pulse): that opened "All systems nominal"
            # at 92 % memory (live 2026-10-28 15:59:28, see _on_demand_report).
            said = f"{_turn_words()} {arg if isinstance(arg, str) else ''}"
            # v3.0.36: a drive / uptime / temperature question gets that
            # answer, not the whole readout.
            focused = _focused_answer(said, lambda: pulse)
            if focused:
                return focused
            return _on_demand_report(pulse, said)
        except Exception as e:
            return f"system pulse failed: {e}"

    actions["system_pulse"] = system_pulse
    # Common aliases the LLM may emit for "JARVIS, status report"
    actions["status_report"] = system_pulse

    def free_memory(arg: str = "") -> str:
        # "Clear the RAM" (live 2026-11-16 12:11:36): read-only - the
        # reading, the biggest users, and an offer he answers by name.
        return free_memory_answer(
            f"{_turn_words()} {arg if isinstance(arg, str) else ''}")

    actions["free_memory"] = free_memory

    if not _HAS_PSUTIL:
        print("  [pulse] psutil missing — actions registered but threads disabled. "
              "pip install psutil to enable proactive + HUD widget.")
        return

    # Guard against duplicate loops on skill reload (load_skills re-execs the
    # module → fresh globals, so only an OS-thread name check survives).
    if not any(t.name == "pulse-hud" and t.is_alive()
               for t in threading.enumerate()):
        threading.Thread(target=_hud_publish_loop, daemon=True,
                         name="pulse-hud").start()
    if not any(t.name == "pulse-proactive" and t.is_alive()
               for t in threading.enumerate()):
        threading.Thread(target=_proactive_loop, daemon=True,
                         name="pulse-proactive").start()
    print(
        f"  [pulse] proactive every {PULSE_PROACTIVE_INTERVAL_SECONDS // 60} min; "
        f"HUD strip refresh every {PULSE_HUD_REFRESH_SECONDS}s"
    )
