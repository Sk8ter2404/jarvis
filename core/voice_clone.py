"""
Local voice-cloning TTS backend for JARVIS — Resemble AI **Chatterbox**.

WHAT THIS IS
------------
A LAZY, degrade-cleanly wrapper around the optional ``chatterbox-tts`` model
(Resemble AI, MIT-licensed) so JARVIS can synthesise replies in a *cloned*
voice on the owner's RTX 3090. Chatterbox clones a voice from a short (~5 s)
consented reference clip and renders roughly real-time on a 3090.

It slots in FRONT of the existing edge-tts → pyttsx3 → SAPI5 ladder in
``bobert_companion.synthesise()``: when the clone is enabled + a profile is
selected + the package/model/GPU are all present, we render the sentence
through Chatterbox and hand back a full ``(np.ndarray float32 mono, sample_rate)``
waveform. On ANY failure (package missing, no CUDA, no profile, model load
crash, render error) ``synthesize()`` returns ``None`` so the caller falls
straight through to the normal ladder — a missed dep or an over-eager toggle
must NEVER silence JARVIS. This mirrors how ``skills/local_vision.py`` /
``LOCAL_VISION_FALLBACK`` treat an absent heavy model.

The waveform is returned WHOLE per sentence, so the v1.94.0 streaming-TTS and
v1.96.0 barge-in paths (which call ``_speak`` → ``synthesise`` once per
sentence) keep working unchanged — they never see a partial buffer.

═══════════════════════════════════════════════════════════════════════════
ETHICS / SCOPE  (read before extending this module)
═══════════════════════════════════════════════════════════════════════════
This feature supports EXACTLY TWO kinds of voice profile, both consented:

  (a) OWNER  — the owner's OWN voice, enrolled from his OWN reference
               recording that he explicitly consented to (source="owner").
  (b) CHARACTER — a "JARVIS" in-character British-butler voice built from a
               reference clip the owner provides, OR a bundled *non-celebrity*
               voice (source="character").

It DOES NOT and MUST NOT grow a path that clones a NAMED REAL PERSON — no
celebrity presets, no "the real voice actor", no scraping reference audio off
the internet. Enrollment REQUIRES an explicit ``consent: true`` flag written
into the profile's ``meta.json`` (see ``tools/enroll_voice.py``); a profile
WITHOUT that flag is refused here at load/selection time. Audio + profiles live
under a GITIGNORED directory and are NEVER committed.

═══════════════════════════════════════════════════════════════════════════
TESTABILITY
═══════════════════════════════════════════════════════════════════════════
The pure/stdlib-testable surface — the profile registry (``list_profiles`` /
``load_profile``), selection logic (``resolve_active_profile``), the consent
gate (``profile_is_usable``), and the fallback decision (``is_available``) —
is all separate small functions unit-tested WITHOUT importing chatterbox,
torch, or touching a GPU. The single heavy seam is ``_load_engine()`` (the only
place ``import chatterbox`` happens); tests mock it or its import failure.

Config knobs (core/config.py, all user_settings-overridable):
  VOICE_CLONE_ENABLED   bool  — master switch (default False / OFF)
  VOICE_CLONE_PROFILE   str   — active profile name ("" = none selected)
  VOICE_CLONE_MODEL     str   — engine id: "chatterbox" (this module loads it
                                in-process) or "chatterbox_turbo_server" (the
                                model runs in its own process; see
                                core/clone_voice_client.py). With the server
                                engine selected this module never loads a
                                model: is_available() asks the client and
                                synthesize() returns None.

Latency note: the FIRST call pays a multi-second cold-start (model download on
the very first run, then load onto CUDA). After that a one-sentence reply is
~real-time on a 3090. The model is loaded once and cached for the process.
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional, Tuple

# numpy is present wherever real synthesis runs (the monolith imports it at top
# level) and on the CI runner's light-dep set (pre-imported by the sim). Import
# defensively anyway so a bare-stdlib import of THIS module for the pure-logic
# tests never hard-fails on a box without numpy — the type is only needed on the
# heavy render path, which is mocked in tests.
try:
    import numpy as np           # type: ignore
except Exception:                # pragma: no cover - numpy is effectively always present
    np = None                    # type: ignore


# ─── profile storage layout ────────────────────────────────────────────────
# data/voice_profiles/<name>/reference.wav + meta.json. The directory is
# GITIGNORED (see .gitignore) so no audio and no owner-identifying profile
# metadata is ever committed. tools/enroll_voice.py is the ONLY writer.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILES_DIR = os.path.join(_PROJECT_ROOT, "data", "voice_profiles")

REFERENCE_WAV_NAME = "reference.wav"
META_NAME = "meta.json"

# The only sources we accept — mirrors the ETHICS scope above. A profile whose
# meta.json declares any other source is treated as not-usable (defensive: an
# unknown source is a profile we can't vouch for the provenance of).
_ALLOWED_SOURCES = ("owner", "character")

# Cached engine handle + which (model, profile) it was built for, so a profile
# switch rebuilds rather than serving the previous voice. Module-level single
# element lists follow the codebase's mutable-singleton pattern so a test (or a
# live profile switch) can reset them without rebinding the name.
_engine_cache: list = [None]          # the loaded chatterbox model, or None
_engine_key: list = [None]            # (model_id, profile_name) the cache is for


# ═══════════════════════════════════════════════════════════════════════════
# PURE / STDLIB-TESTABLE SURFACE  (no chatterbox, no torch, no GPU)
# ═══════════════════════════════════════════════════════════════════════════

def _meta_path(name: str) -> str:
    return os.path.join(PROFILES_DIR, name, META_NAME)


def _reference_path(name: str) -> str:
    return os.path.join(PROFILES_DIR, name, REFERENCE_WAV_NAME)


def load_profile(name: str) -> Optional[dict]:
    """Read ``data/voice_profiles/<name>/meta.json`` and return it as a dict,
    with the resolved reference-wav path folded in under ``reference_wav``.

    Returns ``None`` — never raises — when the profile dir/meta is missing or
    unreadable, so every caller can treat "no such profile" and "broken
    profile" identically (a defensive read; a corrupt meta must not crash the
    hot synth path). The consent/source GATE lives in ``profile_is_usable`` so
    this stays a dumb reader.
    """
    if not name or not isinstance(name, str):
        return None
    meta_path = _meta_path(name)
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    # Fold in the on-disk name + reference path so downstream code doesn't
    # re-derive them. Trust the dir name over any stale ``name`` in the file.
    meta = dict(meta)
    meta["name"] = name
    meta["reference_wav"] = _reference_path(name)
    return meta


def list_profiles() -> list[dict]:
    """Return every enrolled profile as a meta-dict (see ``load_profile``),
    sorted by name. Missing dir → ``[]``. Sub-entries that fail to parse are
    silently skipped rather than aborting the whole listing — one broken
    profile must not hide the others.
    """
    out: list[dict] = []
    try:
        entries = sorted(os.listdir(PROFILES_DIR))
    except Exception:
        return out
    for entry in entries:
        if entry.startswith(".") or entry.startswith("_"):
            continue
        if not os.path.isdir(os.path.join(PROFILES_DIR, entry)):
            continue
        meta = load_profile(entry)
        if meta is not None:
            out.append(meta)
    return out


def profile_is_usable(meta: Optional[dict]) -> bool:
    """THE CONSENT GATE. A profile is usable ONLY if its meta declares
    ``consent == true`` AND an allowed ``source`` ("owner" | "character") AND
    its reference wav actually exists on disk.

    This is the single chokepoint that enforces the ethics scope: no consent
    flag → not usable, unknown/celebrity source → not usable. Kept pure +
    boolean so it's trivially unit-testable without the model.
    """
    if not isinstance(meta, dict):
        return False
    if meta.get("consent") is not True:          # must be a literal True, not truthy
        return False
    if meta.get("source") not in _ALLOWED_SOURCES:
        return False
    ref = meta.get("reference_wav")
    if not ref or not os.path.isfile(ref):
        return False
    return True


def resolve_active_profile(
    enabled: bool,
    profile_name: str,
) -> Optional[dict]:
    """Selection logic: given the master switch + the configured active-profile
    name, return the usable profile meta-dict to render with, or ``None``.

    ``None`` (→ fall back to the normal ladder) when: the feature is disabled,
    no profile name is set, the named profile doesn't exist, or it fails the
    consent gate. Pure — no model, no CUDA, no import of chatterbox.
    """
    if not enabled:
        return None
    if not profile_name:
        return None
    meta = load_profile(profile_name)
    if not profile_is_usable(meta):
        return None
    return meta


# ═══════════════════════════════════════════════════════════════════════════
# CONFIG SNAPSHOT  (read live so a user_settings flip / voice toggle applies)
# ═══════════════════════════════════════════════════════════════════════════

def _config():
    """Return core.config (or None). Imported lazily so this module stays
    importable in the pure-logic tests even if config's import chain isn't
    wanted; every consumer treats a None config as 'feature off'."""
    try:
        from core import config  # type: ignore
        return config
    except Exception:             # pragma: no cover - config is in-tree
        return None


def _cfg_enabled() -> bool:
    cfg = _config()
    return bool(getattr(cfg, "VOICE_CLONE_ENABLED", False)) if cfg else False


def _cfg_profile() -> str:
    cfg = _config()
    return str(getattr(cfg, "VOICE_CLONE_PROFILE", "") or "") if cfg else ""


def _cfg_model() -> str:
    cfg = _config()
    return str(getattr(cfg, "VOICE_CLONE_MODEL", "chatterbox") or "chatterbox") if cfg else "chatterbox"


def _cfg_device() -> str:
    """Optional torch device override for the clone engine. "" (default/unset)
    preserves the historical behaviour of ``"cuda"`` (device 0) when CUDA is
    present else ``"cpu"``. Set e.g. ``"cuda:1"`` to run the clone on a second,
    idle GPU instead of hard-pinning cuda:0 and fighting gemma for its last
    ~1GB. 2026-07-08."""
    cfg = _config()
    return str(getattr(cfg, "VOICE_CLONE_DEVICE", "") or "") if cfg else ""


# ═══════════════════════════════════════════════════════════════════════════
# HEAVY SEAM  (the ONLY place chatterbox / torch / CUDA are touched)
# ═══════════════════════════════════════════════════════════════════════════

# Minimum free VRAM we require on an EXPLICITLY chosen CUDA device before we
# load Chatterbox onto it. Below this we degrade to the normal TTS ladder (now
# Kokoro-on-CPU) rather than OOM-contend for the brain's headroom. Raised 2GB→6GB
# on 2026-07-15 (P2 phase B): Chatterbox needs ~5GB, and the default brain is now
# gemma4:26b-a4b (18.8GB resident → only ~5.8GB free), so a 6GB gate makes the
# clone REFUSE to co-load beside the 26B (5.8 < 6 → degrade to Kokoro) instead of
# squeezing into ~0.8GB and risking an OOM brick under a synthesis/compositor
# spike. With the smaller gemma4:12b resident (~13GB free) the clone still loads.
# Now consulted on BOTH paths — the unset-knob default path too (was ungated, the
# owner's box; a runtime 'use my cloned voice' beside the 26B would otherwise OOM).
_MIN_FREE_VRAM_BYTES = 6 * 1024 * 1024 * 1024


def _device_index(device: str) -> int:
    """Parse a torch CUDA device string ("cuda" | "cuda:1") to its integer
    CUDA index. Bare "cuda" → 0. Never raises."""
    try:
        if ":" in device:
            return int(device.split(":", 1)[1])
    except Exception:
        pass
    return 0


def _free_vram_ok(device: str) -> bool:
    """True if ``device`` reports at least ``_MIN_FREE_VRAM_BYTES`` free VRAM.
    Read from NVML (core/gpu_probe.py), NOT torch.cuda.mem_get_info: that
    call creates a CUDA context on the card it asks about (2026-10-04: +59 MB
    that stays for the life of the process), so ASKING about the brain's 3090
    took room there. Fails OPEN (returns True) when the free VRAM cannot be
    read — the probe must not wrongly suppress the feature; a real OOM at load
    is still caught downstream and falls back cleanly."""
    try:
        from core import gpu_probe as _gp
        mem = _gp.cuda_memory_mb(_device_index(device))
    except Exception:
        return True
    if mem is None:
        return True
    return int(mem[0]) * 1024 * 1024 >= _MIN_FREE_VRAM_BYTES


def _resolve_device() -> Optional[str]:
    """Decide which torch device to load Chatterbox onto.

    Unset ``VOICE_CLONE_DEVICE`` → exactly the previous behaviour ("cuda" when
    available else "cpu") with NO VRAM gating, so the happy path is unchanged.
    A knob that names a CUDA device is honoured AND free-VRAM checked; if that
    device is too full (or CUDA isn't available) we return ``None`` so the
    caller degrades to the normal ladder instead of OOM-contending. A "cpu"
    override always passes. 2026-07-08."""
    want = _cfg_device().strip()
    if not want:
        # Unset knob (the owner's box): default to CUDA, but VRAM-GATE it now that
        # the big brain lives on the same card — arming the clone beside a resident
        # gemma4:26b (only ~5.8GB free) must degrade to the Kokoro ladder, not OOM.
        # (2026-07-15, P2 phase B.) Falls to CPU if CUDA is present but too full is
        # not desirable for Chatterbox — return None so the caller uses the ladder.
        if not _cuda_available():
            return "cpu"
        return "cuda" if _free_vram_ok("cuda") else None
    if want.lower().startswith("cpu"):
        return want
    if not _cuda_available():
        return None
    if not _free_vram_ok(want):
        return None
    return want

def _cuda_available() -> bool:
    """True only if torch is importable AND reports a CUDA device. Defensive:
    any import/attribute error → False (→ no clone → normal ladder). Never
    raises. Tests either mock this or mock the import failure it wraps."""
    try:
        import torch  # type: ignore
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _chatterbox_importable() -> bool:
    """True if the ``chatterbox`` package can be imported. Isolated so tests can
    mock JUST the import decision (via find_spec) without a real install. Uses
    importlib.util.find_spec so we don't pay the (heavy) import just to probe.
    """
    try:
        import importlib.util
        return importlib.util.find_spec("chatterbox") is not None
    except Exception:
        return False


def _load_engine(profile: dict):
    """Load + cache the Chatterbox model for ``profile``. The SINGLE heavy
    import site. Returns the model handle (opaque) or raises on any failure so
    ``synthesize`` can convert that into a clean ``None`` fallback.

    Cached by (model_id, profile_name): a profile switch rebuilds so we never
    serve the previous voice. Cold start is several seconds; subsequent calls
    reuse the handle.

    NOTE: the exact Chatterbox load/generate API is intentionally wrapped
    thinly here and fully mocked in tests — CI never imports chatterbox. The
    call shape below matches the documented ``ChatterboxTTS.from_pretrained``
    entrypoint; if the upstream signature drifts, this is the one function to
    adjust and it fails closed (→ fallback) rather than crashing JARVIS.
    """
    model_id = _cfg_model()
    key = (model_id, profile.get("name"))
    if _engine_cache[0] is not None and _engine_key[0] == key:
        return _engine_cache[0]

    # Heavy import — deliberately local so importing core.voice_clone stays
    # cheap and the pure-logic tests never need chatterbox on the path.
    from chatterbox.tts import ChatterboxTTS  # type: ignore

    # Device selection honours the optional VOICE_CLONE_DEVICE knob (+ a
    # free-VRAM check on an explicitly chosen CUDA device) so we don't hard-pin
    # cuda:0. None → the device is too full / unusable: raise so synthesize()
    # converts it into a clean None fallback rather than OOM-contending. Unset
    # knob keeps the historical "cuda"/"cpu" pick. 2026-07-08.
    device = _resolve_device()
    if device is None:
        raise RuntimeError("voice-clone: chosen CUDA device lacks free VRAM")
    model = ChatterboxTTS.from_pretrained(device=device)

    _engine_cache[0] = model
    _engine_key[0] = key
    return model


def _reset_engine_cache() -> None:
    """Drop the cached model so the next synth reloads (used by a profile
    switch and by tests). Cheap; never raises."""
    _engine_cache[0] = None
    _engine_key[0] = None


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC API  (called from bobert_companion.synthesise())
# ═══════════════════════════════════════════════════════════════════════════

def _server_model_selected() -> bool:
    """VOICE_CLONE_MODEL names the clone voice server (its own process)."""
    try:
        from core import clone_voice_client as _cvc
        return _cvc.is_server_model(_cfg_model())
    except Exception:
        return False


def engine_hint() -> str:
    """What the selected engine needs, for an honest 'not ready' sentence."""
    if _server_model_selected():
        try:
            from core import clone_voice_client as _cvc
            left = _cvc.CLIENT.cooldown_left_s()
            why = str(_cvc.CLIENT.status()[1] or "")
        except Exception:
            left, why = 0.0, ""
        if left > 0.0:
            mins = max(1, int(round(left / 60.0)))
            # Say what went wrong: the last miss's reason (a cool-down starts
            # from refused connections as well as from slow lines).
            if "timed out" in why:
                what = "was too slow for several lines"
            elif "Connection" in why or "connect" in why:
                what = "stopped answering"
            else:
                what = "kept failing"
            return (f"the clone voice server {what}, so it is resting for "
                    f"about {mins} more minute{'s' if mins != 1 else ''}")
        try:
            other = _cvc.CLIENT.voice_mismatch(_cfg_profile())
        except Exception:
            other = False
        if other:
            # Its reference.wav was replaced (or the server restarted with
            # another one): the server is used again by itself once the two
            # match (2026-10-09).
            return ("the clone voice server is speaking a different "
                    "reference than the selected profile's, so I'll switch "
                    "over once it is running with that one")
        return "the clone voice server isn't running or isn't ready"
    return "needs chatterbox-tts and a CUDA GPU"


def rearm() -> bool:
    """An explicit 'use the clone voice' from the owner: with the server
    engine, let a server that was down (or cooling down after missed lines)
    be tried again at once. True if it changed anything. Never raises."""
    try:
        if not _server_model_selected():
            return False
        from core import clone_voice_client as _cvc
        return _cvc.CLIENT.rearm()
    except Exception:
        return False


def is_available() -> bool:
    """Cheap, defensive gate the synth hot-path calls every utterance:

        chatterbox importable  AND  a usable profile is selected  AND  CUDA.

    With the clone voice SERVER engine selected it means instead: the server
    is up, not cooling down, and speaking the active consented profile's voice
    (core.clone_voice_client.CloneVoiceClient.usable_for).

    Every clause fails CLOSED (any exception → False → normal ladder). Ordered
    cheapest-first: config flags, then find_spec, then the CUDA probe last.
    Safe to call on a headless / no-GPU box (returns False) and safe to call
    with chatterbox absent (returns False).
    """
    try:
        if not _cfg_enabled():
            return False
        if _server_model_selected():
            from core import clone_voice_client as _cvc
            return _cvc.CLIENT.usable_for(_cfg_profile())
        if resolve_active_profile(_cfg_enabled(), _cfg_profile()) is None:
            return False
        if not _chatterbox_importable():
            return False
        if not _cuda_available():
            return False
        return True
    except Exception:
        return False


# ─── Spoken-number normalisation (chatterbox has NO text normaliser) ────────
#
# edge-tts runs Microsoft's text normalisation, so "2:07 PM" / "20.07" / "87%"
# read correctly there. Chatterbox (the clone engine) reads raw tokens — the
# owner heard "20.07" spoken as "two thousand seven" and clock times mangled
# (reported 2026-07-10). Convert times/decimals/versions/percents into
# unambiguous spoken words BEFORE the clone renders.
#
# Big integers too (2026-12-11): 2^32 = "4,294,967,296" was read as "four
# thousand two hundred ninety-four thousand nine hundred sixty-seven three
# hundred ninety-six" -- chatterbox reads each comma group on its own. Every
# comma-grouped integer and every plain integer of five digits or more is
# spelled out (thousand / million / billion / trillion), as are ordinals
# ("21st", "1,000,000th"), a leading minus sign and "2^32". Plain integers
# up to four digits stay digits: "2026" is read as a year and "42" reads
# fine. Pure + unit-testable.

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty",
         "sixty", "seventy", "eighty", "ninety")
# (value, name), largest first. Past the last scale numbers are read digit
# by digit (nothing JARVIS says is that big; a long id reads better so).
_SCALES = ((10 ** 15, "quadrillion"), (10 ** 12, "trillion"),
           (10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand"))
_WORDS_MAX = 10 ** 18


def _int_to_words(n: int) -> str:
    """An integer -> English words, through the quadrillions ('4294967296' ->
    'four billion two hundred ninety four million ...'); 10**18 and up is
    read digit by digit."""
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n >= _WORDS_MAX:
        return " ".join(_ONES[int(d)] for d in str(n))
    for value, name in _SCALES:
        if n >= value:
            q, r = divmod(n, value)
            return (f"{_int_to_words(q)} {name}"
                    + (f" {_int_to_words(r)}" if r else ""))
    return str(n)  # pragma: no cover - every n >= 1000 matches a scale


_ORDINAL_WORDS = {"one": "first", "two": "second", "three": "third",
                  "five": "fifth", "eight": "eighth", "nine": "ninth",
                  "twelve": "twelfth"}


def _ordinal_words(n: int) -> str:
    """21 -> 'twenty first', 1_000_000 -> 'one millionth'."""
    words = _int_to_words(n)
    head, _sp, last = words.rpartition(" ")
    if last in _ORDINAL_WORDS:
        last = _ORDINAL_WORDS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head} {last}" if head else last


def _digits_to_words(digits: str) -> str:
    """'07' → 'zero seven' — decimal fractions are read digit-by-digit."""
    return " ".join(_ONES[int(d)] for d in digits)


# NB: the am/pm group must NOT consume a sentence-final dot ("2:07 PM." keeps
# its full stop for TTS pausing) — hence `m\b` with no trailing `\.?`. The
# whitespace lives INSIDE the optional group so a bare "10:00 sharp" doesn't
# lose the space after the time.
_TIME_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})(?::\d{2})?(?:\s*((?:a|p)\.?m\b))?(?![\d:])",
    re.IGNORECASE)
_VERSION_RE = re.compile(r"\b(\d+)\.(\d+)\.(\d+)\b")
_DECIMAL_RE = re.compile(r"\b(\d{1,6})\.(\d{1,4})\b")
# An integer written with thousands commas: "1,234", "4,294,967,296".
_GROUPED = r"\d{1,3}(?:,\d{3})+"
_PERCENT_RE = re.compile(r"(?<![\w.,])(" + _GROUPED + r"|\d+)(?:\.(\d+))?\s*%")
# A minus sign that starts a number: after the start or a space / bracket,
# straight before a digit ("-40", "(-3.5"), never inside "2026-12-11" or
# "5-10" and never a dash with a space after it.
_NEG_RE = re.compile(r"(^|[\s(\[])[-\u2212](?=\d)")
_POWER_RE = re.compile(r"(?<![\w.,^])(\d+)\s*\^\s*(\d+)(?![\w.^])")
# Not part of a longer token on either side: "RTX3090", "v3036", "26b" and
# the groups of a date like "2026-12-11" never match.
_GROUPED_RE = re.compile(r"(?<![\w.,])(" + _GROUPED + r")(?:\.(\d+))?"
                         r"(?![\w]|[.,]\d)")
_ORDINAL_RE = re.compile(r"(?<![\w.,])(" + _GROUPED + r"|\d+)(st|nd|rd|th)\b",
                         re.IGNORECASE)
# Five digits or more, no leading zero (a code like "00123" stays digits).
_BIG_PLAIN_RE = re.compile(r"(?<![\w.,])([1-9]\d{4,})(?![\w]|[.,]\d)")


def _normalize_numbers_for_speech(text: str) -> str:
    """Times / decimals / versions / percents / big numbers → spoken words
    for chatterbox (and Kokoro, which shares this pre-pass).

    '2:07 PM'  → 'two oh seven p m'      '14:07' → 'fourteen oh seven'
    '20.07'    → 'twenty point zero seven'
    '2.0.33'   → 'two point zero point thirty three'
    '87%'      → 'eighty seven percent'
    '4,294,967,296' / '4294967296' → 'four billion two hundred ninety four
                  million nine hundred sixty seven thousand two hundred
                  ninety six'
    '21st'     → 'twenty first'          '-1,500' → 'minus one thousand
                  five hundred'          '2^32' → 'two to the power of
                  thirty two'            '2026' / '42' → unchanged
    Never raises — on any surprise the original text is returned unchanged."""
    if not text:
        return text
    try:
        out = str(text)

        out = _NEG_RE.sub(lambda m: f"{m.group(1)}minus ", out)

        def _pct(m):
            whole = int(m.group(1).replace(",", ""))
            if m.group(2):
                return (f"{_int_to_words(whole)} point "
                        f"{_digits_to_words(m.group(2))} percent")
            return f"{_int_to_words(whole)} percent"
        out = _PERCENT_RE.sub(_pct, out)

        def _time(m):
            hour, minute, ampm = int(m.group(1)), m.group(2), m.group(3)
            if not (0 <= hour <= 23) or not (0 <= int(minute) <= 59):
                return m.group(0)          # not a real clock time — leave it
            h = _int_to_words(hour)
            mi = int(minute)
            if mi == 0:
                spoken = h if ampm else f"{h} o'clock"
            elif mi < 10:
                spoken = f"{h} oh {_ONES[mi]}"
            else:
                spoken = f"{h} {_int_to_words(mi)}"
            if ampm:
                spoken += " p m" if ampm.lower().startswith("p") else " a m"
            return spoken
        out = _TIME_RE.sub(_time, out)

        def _ver(m):
            return " point ".join(_int_to_words(int(g)) for g in m.groups())
        out = _VERSION_RE.sub(_ver, out)

        def _pow(m):
            return (f"{_int_to_words(int(m.group(1)))} to the power of "
                    f"{_int_to_words(int(m.group(2)))}")
        out = _POWER_RE.sub(_pow, out)

        def _grouped(m):
            spoken = _int_to_words(int(m.group(1).replace(",", "")))
            if m.group(2):
                spoken += f" point {_digits_to_words(m.group(2))}"
            return spoken
        out = _GROUPED_RE.sub(_grouped, out)

        def _dec(m):
            return f"{_int_to_words(int(m.group(1)))} point {_digits_to_words(m.group(2))}"
        out = _DECIMAL_RE.sub(_dec, out)

        out = _ORDINAL_RE.sub(
            lambda m: _ordinal_words(int(m.group(1).replace(",", ""))), out)
        out = _BIG_PLAIN_RE.sub(lambda m: _int_to_words(int(m.group(1))), out)

        return out
    except Exception:
        return text


_ANY_INT_RE = re.compile(r"\d+")


def spoken_length_text(text) -> str:
    """The text as it will be HEARD, for measuring a take's length against
    it (core.clone_render_cache's take gate): the speech pre-pass above, then
    every digit run still left ('2026', '42') as the words it is read as -- a
    four-digit run the year way ('twenty twenty six'). Not sent to any
    engine. Never raises ('' for no text)."""
    try:
        if not text:
            return ""
        out = _normalize_numbers_for_speech(str(text))

        def _words(m):
            d = m.group(0)
            if len(d) == 4 and d[0] != "0":
                hi, lo = divmod(int(d), 100)
                if lo == 0:
                    return f"{_int_to_words(hi)} hundred"
                return f"{_int_to_words(hi)} {_int_to_words(lo)}"
            if d[0] == "0" and len(d) > 1:
                return _digits_to_words(d)
            return _int_to_words(int(d))
        return _ANY_INT_RE.sub(_words, out)
    except Exception:
        return str(text or "")


def synthesize(text: str, profile: Optional[dict] = None) -> Optional[Tuple["np.ndarray", int]]:
    """Render ``text`` through the cloned voice and return
    ``(np.ndarray float32 mono, sample_rate)``, or ``None`` on ANY failure so
    the caller falls back to the normal edge-tts → pyttsx3 → SAPI5 ladder.

    ``profile`` may be passed explicitly (tests / callers that already resolved
    it); when omitted we resolve it from config. A ``None`` here is the
    contract the whole feature rests on: it must be impossible for a voice-clone
    problem to silence JARVIS.
    """
    try:
        if not text or not str(text).strip():
            return None
        if np is None:            # no numpy → can't produce the waveform contract
            return None
        if _server_model_selected():
            # The server engine renders in its own process; never load the
            # in-process model (a CUDA context in JARVIS) for it.
            return None
        if profile is None:
            profile = resolve_active_profile(_cfg_enabled(), _cfg_profile())
        # Re-check the consent gate even for a caller-supplied profile — never
        # render from a profile that isn't consented/usable.
        if not profile_is_usable(profile):
            return None
        if not _chatterbox_importable() or not _cuda_available():
            return None

        model = _load_engine(profile)
        ref_wav = profile.get("reference_wav")
        # Chatterbox: generate a waveform conditioned on the reference clip.
        # Return shape is a torch tensor / array-like; normalise to a mono
        # float32 numpy buffer + its sample rate. Wrapped thin + mocked in CI.
        # Numbers FIRST: chatterbox has no text normaliser, so times/decimals
        # must be pre-spelled ("20.07" was heard as "two thousand seven").
        wav = model.generate(_normalize_numbers_for_speech(str(text)),
                             audio_prompt_path=ref_wav)
        audio, sr = _to_mono_float32(wav, model)
        if audio is None or sr <= 0 or getattr(audio, "size", 0) == 0:
            return None
        return audio, sr
    except Exception as e:  # pragma: no cover - defensive; exercised via mocks
        print(f"  [voice-clone] render failed ({type(e).__name__}: {e}); "
              f"falling back to the normal TTS ladder")
        return None


def _to_mono_float32(wav, model) -> Tuple[Optional["np.ndarray"], int]:
    """Coerce whatever Chatterbox hands back (torch tensor / ndarray, possibly
    2-D) into a contiguous mono float32 numpy array + an int sample rate.

    Sample rate is read off the model (``model.sr``) with a 24 kHz fallback —
    24 kHz mirrors edge-tts' native rate so the downstream resample path is
    unchanged. Kept separate so the normalisation is unit-testable with a fake
    tensor and a fake model, no real chatterbox needed.
    """
    if np is None:
        return None, 0
    try:
        arr = wav
        # torch tensor → numpy (detach/cpu if those attrs exist; a plain
        # ndarray or list falls straight through to np.asarray).
        if hasattr(arr, "detach"):
            arr = arr.detach()
        if hasattr(arr, "cpu"):
            arr = arr.cpu()
        if hasattr(arr, "numpy"):
            arr = arr.numpy()
        arr = np.asarray(arr, dtype=np.float32)
        # Chatterbox returns (1, N) or (N,) — squeeze to mono 1-D.
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            # Unexpected multi-channel: average down to mono rather than error.
            arr = arr.mean(axis=0).astype(np.float32)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        return None, 0
    sr = 24000
    try:
        sr = int(getattr(model, "sr", 24000) or 24000)
    except Exception:
        sr = 24000
    return arr, sr


def unload() -> None:
    """Best-effort GPU release for the shutdown/restart teardown. Drops the
    cached Chatterbox model and empties the CUDA cache so no thread is left
    holding a live CUDA context at process termination — TerminateProcess
    cannot reap a thread parked in the GPU driver, and a terminated-away
    instance with an active CUDA allocation becomes a kernel-stuck
    'terminating forever' corpse that PINS its VRAM until Windows reboots
    (live 2026-07-13: two same-day restarts left two corpses holding ~11GB
    of the 3090, starving the local brain into 50s timeouts). Never raises;
    the next synthesize() simply reloads the model."""
    try:
        _engine_cache[0] = None
        _engine_key[0] = None
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            # synchronize() drains work ALREADY QUEUED. It cannot help with a
            # model still STREAMING WEIGHTS to the GPU on another thread — that
            # thread keeps issuing new work and stays parked in the driver, and
            # TerminateProcess then corpses the process (live 2026-07-14: a
            # restart 83s into boot, mid-chatterbox-warm, corpsed even with this
            # release; a settled instance released 4.5GB cleanly). The caller
            # (core.actions._release_native_resources) therefore WAITS for the
            # voice-clone single-flight guard to clear before calling us. Bound
            # our own wait too, so a wedged driver can't hang the teardown.
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            torch.cuda.empty_cache()
    except Exception:
        pass
