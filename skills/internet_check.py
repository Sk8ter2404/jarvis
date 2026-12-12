"""Is the internet itself working? A read-only yes/no with the round trip.

Action:
  internet_status   -> "Yes, sir, the internet is working - about 29
                        milliseconds to the outside." / "No, sir ..." /
                        "The link is up but name lookups are failing ..."

v3.0.36 (live 2026-12-11, 2 of 2 plus 'internet working ok'): the brain had
no internet action, so "is the internet working" ran is_device_online 'deco'
("I don't see anything matching deco on the network" - it sounded like the
router was missing) or deco_status (the home mesh line). Neither says whether
the OUTSIDE link is up. This one does, from two reads:

  * a TCP connect to well-known public resolvers (no ICMP, no admin rights,
    no subprocess window) - the first that answers gives the round trip;
  * a DNS lookup of a well-known name - the link can be up while lookups
    fail, which looks like "the internet is down" in a browser.

Both reads go through module-level seams (_connect_ms, _resolves) that the
tests replace; nothing here changes any setting.
"""
from __future__ import annotations

import socket
import time

SPEAK_VERBATIM_ACTIONS = ("internet_status",)

PROMPT_EXAMPLES = (
    "INTERNET (skills/internet_check.py - READ-ONLY):\n"
    "  internet_status - is the internet itself working: reaches public servers\n"
    "                    and checks name lookups, then says yes or no with the\n"
    "                    round trip. Fire on 'is the internet working', 'is the\n"
    "                    internet down', 'is the wifi working', 'are we online'.\n"
    "                    Not is_device_online or deco_status: those read the\n"
    "                    devices on the home WiFi, never the outside link.\n"
    "  'is the internet working' -> [ACTION: internet_status]\n"
)

# Public anycast resolvers: (address, port). Port 53 over TCP answers on all
# of them; 443 is the fallback for networks that block outbound DNS.
_TARGETS = (("1.1.1.1", 443), ("8.8.8.8", 53), ("9.9.9.9", 443))
_LOOKUP_NAMES = ("www.google.com", "cloudflare.com")
CONNECT_TIMEOUT_S = 2.0
SLOW_MS = 250.0


def _connect_ms(addr: str, port: int,
                timeout: float = CONNECT_TIMEOUT_S) -> float | None:
    """Milliseconds to open a TCP connection, None when it fails. Seam."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((addr, port), timeout=timeout):
            pass
    except OSError:
        return None
    return (time.perf_counter() - t0) * 1000.0


def _resolves(name: str) -> bool:
    """Does a DNS lookup of ``name`` succeed? Seam."""
    try:
        return bool(socket.getaddrinfo(name, 443))
    except OSError:
        return False


def check(connect=None, resolve=None) -> dict:
    """{"link": bool, "ms": float|None, "dns": bool}. Never raises."""
    connect = connect or _connect_ms
    resolve = resolve or _resolves
    ms = None
    try:
        for addr, port in _TARGETS:
            ms = connect(addr, port)
            if ms is not None:
                break
    except Exception:
        ms = None
    dns = False
    try:
        dns = any(resolve(n) for n in _LOOKUP_NAMES)
    except Exception:
        dns = False
    return {"link": ms is not None, "ms": ms, "dns": dns}


def describe(r: dict) -> str:
    """The spoken answer, built only from ``check``'s reads."""
    link, dns, ms = r.get("link"), r.get("dns"), r.get("ms")
    if link and dns:
        rt = f"about {ms:.0f} milliseconds to the outside"
        if ms is not None and ms >= SLOW_MS:
            return (f"Yes, sir, the internet is working, but it's slow - "
                    f"{rt}.")
        return f"Yes, sir, the internet is working - {rt}."
    if link and not dns:
        return ("The internet link is up, sir, but name lookups are failing, "
                "so websites won't load by name - it's a DNS problem.")
    if dns and not link:
        return ("I'm not sure, sir: name lookups answer but no outside server "
                "answers, so the internet may be down.")
    return ("No, sir, the internet looks down - no outside server answers "
            "and name lookups are failing.")


def internet_status(_: str = "") -> str:
    try:
        return describe(check())
    except Exception as e:   # pragma: no cover - check/describe never raise
        return f"The internet check failed, sir ({type(e).__name__})."


def register(actions: dict) -> None:
    actions["internet_status"] = internet_status
