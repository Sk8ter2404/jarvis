"""Voice/HUD access to the full HWiNFO sensor set -- CPU/GPU temperatures, fan
speeds, package power, clocks and voltages -- via the shared-memory reader.

Action:
  hardware_sensors                 -> spoken systems snapshot (temps + fans + power)
  hardware_sensors, <fragment>     -> the single sensor whose label contains
                                      <fragment> (e.g. "VRM", "GPU Hot Spot")

Requires HWiNFO running with Settings -> Shared Memory Support enabled; degrades
to a clear, actionable message otherwise and never raises. Unlike system_pulse
(which only has the nvidia-smi GPU temp), this surfaces EVERY sensor HWiNFO polls.
"""
from __future__ import annotations

import re

from core.units import spoken_temp_f

_SM_OFF = ("HWiNFO shared memory is off, sir -- enable HWiNFO Settings, "
           "Shared Memory Support and it activates live, no restart.")


# v3.0.36 (live 2026-12-11, 2 of 2): "909 watts package power" - the
# snapshot spoke the LARGEST of every HWiNFO power sensor (GPU board power,
# PSU totals, a bogus accumulator ...) as the CPU package power. Only a
# sensor whose label names the CPU package is that reading.
_PKG_LABEL_RE = re.compile(r"\b(?:cpu\s+)?package\s+power\b|\bcpu\s+package\b",
                           re.IGNORECASE)
_NOT_CPU_RE = re.compile(r"\b(?:gpu|graphics|board|total|psu|system|"
                         r"memory|dram|ia\s+cores?|gt\s+cores?)\b",
                         re.IGNORECASE)
# No desktop CPU package draws this much: a reading above it is a broken
# sensor, never said.
PKG_POWER_MAX_W = 500.0


def cpu_package_watts(power) -> float | None:
    """The CPU package power from HWiNFO's [(label, watts)] power sensors,
    picked by its label; None when no sensor is the CPU package (or its
    reading is impossible). Never raises."""
    try:
        for label, watts in power or []:
            lab = str(label or "")
            if not _PKG_LABEL_RE.search(lab) or _NOT_CPU_RE.search(lab):
                continue
            w = float(watts)
            if 0.0 <= w <= PKG_POWER_MAX_W:
                return w
    except Exception:
        return None
    return None


def _is_celsius(unit) -> bool:
    u = str(unit or "").strip().lower().replace("\u00b0", "")
    return u in ("c", "celsius")


def register(actions: dict) -> None:
    def hardware_sensors(arg: str = "") -> str:
        try:
            from audio import hwinfo
        except Exception:
            return "Hardware sensor access isn't wired up on this machine, sir."

        q = (arg or "").strip()
        if q:
            try:
                hit = hwinfo.find(q)
            except Exception:
                hit = None
            if hit:
                label, value, unit = hit
                if _is_celsius(unit):
                    # v3.0.36: temperatures are said in Fahrenheit.
                    return f"{label}: {spoken_temp_f(value)}, sir."
                return f"{label}: {value:g} {unit}, sir."
            try:
                up = hwinfo.available()
            except Exception:
                up = False
            return f"I couldn't find a sensor matching '{q}', sir." if up else _SM_OFF

        try:
            s = hwinfo.summary()
        except Exception:
            s = {"available": False}
        if not s.get("available"):
            return _SM_OFF

        parts: list[str] = []
        if s.get("cpu_temp_c") is not None:
            parts.append(f"CPU {spoken_temp_f(s['cpu_temp_c'])}")
        if s.get("gpu_temp_c") is not None:
            parts.append(f"GPU {spoken_temp_f(s['gpu_temp_c'])}")
        if s.get("cpu_load_pct") is not None:
            parts.append(f"CPU load {s['cpu_load_pct']:.0f} percent")
        fans = s.get("fans_rpm") or []
        if fans:
            avg = sum(v for _, v in fans) / len(fans)
            parts.append(f"{len(fans)} fans averaging {avg:.0f} RPM")
        pkg = cpu_package_watts(s.get("power_w") or [])
        if pkg is not None:
            parts.append(f"{pkg:.0f} watts CPU package power")
        if not parts:
            return (f"HWiNFO is up with {s.get('count', 0)} sensors, sir, but none "
                    "matched the usual temperature or fan labels.")
        return "Systems check, sir -- " + ", ".join(parts) + "."

    actions["hardware_sensors"] = hardware_sensors
