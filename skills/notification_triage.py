"""
Notification triage center.

Hooks the Windows ``UserNotificationListener`` API (``winsdk`` /
``winrt-runtime``) to capture every toast notification the system pops —
Teams DMs, Outlook arrivals, Slack mentions, calendar reminders, Steam
friend chatter, Github / build / CI alerts, all of it — and routes each
one through a tunable rules engine. Each rule fires one of four actions:

  read_aloud   — proactive_announce() the toast verbatim (or via a
                 lightly cleaned-up "<app> notification: <text>" form)
  log          — capture in data/notifications/<date>.jsonl, no audio
  drop         — silent, not even logged (used for marketing / steam
                 friend online / generic OS upgrade nags)
  classify     — defer to the triage classifier (the fallthrough
                 default when no explicit rule matches)

Rules live in ``notification_rules.json`` at the project root (created on
first boot from DEFAULT_RULES if missing). Each rule is a dict with:
  - id          short slug, must be unique
  - match       {app_pattern, title_pattern, body_pattern}   regex, all opt
  - action      one of read_aloud | log | drop | classify
  - priority    optional integer; higher wins when multiple rules match
  - reason      free-text describing why the rule exists (read by the
                voice action list_notification_rules)

The classifier is invoked only when no rule matches AND
``ENABLE_LLM_CLASSIFIER`` is True. Since 2026-10-02 it asks the LOCAL brain
first and Claude (core.config.CLAUDE_FAST_MODEL) only when the local brain is
unavailable or its answer is unusable, and only where the cloud gate allows
(key set, AI_BACKEND claude, chat not routed local);
``NOTIFY_SORTER_BACKEND = "claude"`` restores the old Claude-first order. It
returns a single token (``urgent`` / ``fyi`` / ``newsletter`` / ``spam``)
which is mapped to read_aloud / log / log / drop respectively. A
positive classification gets cached for SNOOZE_SECONDS so a Slack
channel that just pinged 4 times in a row doesn't burn 4 API calls.

When ``dnd_focus_mode.is_focus_mode_active()`` returns True we
SUPPRESS read_aloud — the toast still lands in the log but JARVIS keeps
quiet. Critical rules (priority >= 100) bypass focus mode so "Sir, the
build failed" still cuts through.

Actions registered (voice triggers via the dispatcher):
  triage_status                 — summary of subsystem health, rule
                                  count, recent activity, focus state.
  list_notification_rules       — speak the active rules.
  add_notification_rule <json>  — append a rule. JSON arg shape:
                                  {"id":"slack_general","match":{...},
                                   "action":"drop","reason":"too noisy"}
  remove_notification_rule <id> — delete by id.
  recent_notifications_summary [N]
                                — read back the last N captured toasts
                                  (default 5, max 20). Alias:
                                  list_recent_notifications.
  pause_notification_triage     — stop the listener until resumed.
  resume_notification_triage    — restart polling.

Module-level helper for other skills:
  recent_notifications(n=10) -> list[dict]   for HUDs / status_panel.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import sys
import threading
import time
import traceback

# Project-root onto sys.path so `core.atomic_io` resolves whether this
# module is loaded as `skills.notification_triage` or run standalone.
_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

try:
    from core.atomic_io import _atomic_write_json
except Exception:  # pragma: no cover — core may be mid-import at boot
    import tempfile

    def _atomic_write_json(path, data, *, indent=2):
        dir_ = os.path.dirname(os.path.abspath(path)) or "."
        fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=indent)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except Exception:
                pass
            raise

_log = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────
POLL_INTERVAL_SECONDS = 4.0          # how often we sweep UserNotificationListener
INITIAL_DELAY_SECONDS = 20.0         # let the rest of JARVIS settle before listening
ASYNC_OP_TIMEOUT_SECONDS = 5.0       # ceiling for the manual IAsyncOperation poll — a
                                     # wedged WinRT op must not spin the daemon forever
SNOOZE_SECONDS        = 300          # don't re-speak / re-classify identical toast within 5 min
MAX_NOTIFICATION_LOG  = 250          # recent_notifications ring buffer size in memory
MAX_SPOKEN_BODY_CHARS = 220          # truncate long bodies before TTS
ENABLE_LLM_CLASSIFIER = True         # set False to skip the classifier and just `log` unmatched
LLM_MODEL             = ""           # Claude leg's model; blank = core.config.CLAUDE_FAST_MODEL
LLM_TIMEOUT_SECONDS   = 6.0
HIGH_PRIORITY_FLOOR   = 100          # rules with priority >= this bypass focus mode
# Speed plan R5 (2026-10-02): the classifier's local-model fallback is
# background work. With BACKGROUND_TAG_STRICT on it waits (bounded) while the
# owner is talking to the local brain, but never longer than this for a quiet
# gap -- an urgent toast must not sit out two minutes of conversation; the
# gate's hard grace still covers a sentence or turn in progress.
LLM_LOCAL_MAX_DEFER_S = 15.0

_RULES_FILE     = os.path.join(_PROJECT_DIR, "notification_rules.json")
_DATA_DIR       = os.path.join(_PROJECT_DIR, "data", "notifications")

DEFAULT_RULES: list[dict] = [
    # ── HIGH-priority — always read aloud, even in focus mode ──────────
    {
        "id": "build_or_ci_failure",
        "match": {
            "title_pattern": r"(?i)\b(build|deploy|pipeline|ci|workflow|job)\b.*\b(fail|error|broken|red)\b"
                             r"|\b(fail|error)\b.*\b(build|deploy|pipeline|ci|workflow|job)\b",
        },
        "action": "read_aloud",
        "priority": 120,
        "reason": "Build / CI failures cut through focus mode.",
    },
    {
        "id": "calendar_reminder",
        "match": {
            "app_pattern": r"(?i)(outlook|teams|calendar)",
            "title_pattern": r"(?i)\b(reminder|upcoming|starting|in \d+ min)\b",
        },
        "action": "read_aloud",
        "priority": 110,
        "reason": "Meeting reminders are time-sensitive.",
    },
    {
        "id": "bambu_print_event",
        "match": {
            "app_pattern": r"(?i)(bambu|bambustudio)",
        },
        "action": "read_aloud",
        "priority": 105,
        "reason": "Print finished / failed events should always interrupt.",
    },
    # ── Normal priority — read aloud, but quiet during focus mode ──────
    {
        "id": "teams_dm",
        "match": {
            "app_pattern": r"(?i)teams",
            "title_pattern": r"(?i)^(?!.*\bchannel\b).+",   # exclude channel pings
        },
        "action": "read_aloud",
        "priority": 50,
        "reason": "Direct messages on Teams.",
    },
    {
        "id": "outlook_new_mail",
        "match": {
            "app_pattern": r"(?i)outlook",
        },
        "action": "classify",
        "priority": 40,
        "reason": "Hand new mail to the triage classifier (urgent/fyi/newsletter).",
    },
    # ── Silent log ─────────────────────────────────────────────────────
    {
        "id": "slack_channel",
        "match": {
            "app_pattern": r"(?i)slack",
            "title_pattern": r"(?i)#",
        },
        "action": "log",
        "priority": 30,
        "reason": "Slack channel pings: logged but not spoken.",
    },
    # ── Drop entirely (silent) ─────────────────────────────────────────
    {
        "id": "steam_friend_online",
        "match": {
            "app_pattern": r"(?i)steam",
            "title_pattern": r"(?i)(now playing|online|just logged|achievement)",
        },
        "action": "drop",
        "priority": 20,
        "reason": "Steam friend online / achievement spam.",
    },
    {
        "id": "marketing",
        "match": {
            "body_pattern": r"(?i)\b(unsubscribe|sale|promo|% off|deal of the day|"
                             r"limited time|sign up now|free trial|coupon)\b",
        },
        "action": "drop",
        "priority": 15,
        "reason": "Marketing toasts.",
    },
    {
        "id": "windows_upgrade_nag",
        "match": {
            "app_pattern": r"(?i)(windows\s*update|microsoft store|edge|onedrive)",
            "title_pattern": r"(?i)(restart|update|upgrade|sign in|try .*free|recommend)",
        },
        "action": "drop",
        "priority": 10,
        "reason": "Generic OS / Edge / Store nags.",
    },
]

LLM_VERDICTS_TO_ACTION = {
    "urgent":     "read_aloud",
    "fyi":        "log",
    "newsletter": "log",
    "spam":       "drop",
}

# ─── State ───────────────────────────────────────────────────────────────
_state_lock           = threading.RLock()
_rules: list[dict]    = []
_seen_ids: set[int]   = set()                       # WinRT notification ids we've processed
_recent: list[dict]   = []                          # in-memory ring buffer
_recent_since         = time.time()                 # when it began (a reload empties it too)
_snooze: dict[str, float] = {}                      # dedupe key → last-fire ts

# task-75: persist _seen_ids and _snooze across bounces so a fresh JARVIS
# doesn't replay every Windows notification that arrived in the last few
# minutes (the WinRT listener catches the unread backlog on connect).
import os as _os, json as _json, tempfile as _tempfile, time as _time
_PROJECT_DIR_NT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_DEDUPE_FILE    = _os.path.join(_PROJECT_DIR_NT, "data", "notification_dedup.json")
_DEDUPE_TTL_SEC = 6 * 3600   # 6h — long enough to survive a bounce, short
                             #     enough to recover if a stuck id is poisoned


def _load_dedupe_state() -> None:
    """At import: hydrate _seen_ids + _snooze from disk if recent enough."""
    if not _os.path.exists(_DEDUPE_FILE):
        return
    try:
        with open(_DEDUPE_FILE, "r", encoding="utf-8") as f:
            d = _json.load(f)
        if not isinstance(d, dict):
            return
        cutoff = _time.time() - _DEDUPE_TTL_SEC
        if d.get("ts", 0) < cutoff:
            return
        sids = d.get("seen_ids") or []
        with _state_lock:
            for s in sids:
                try: _seen_ids.add(int(s))
                except Exception: pass
            snz = d.get("snooze") or {}
            if isinstance(snz, dict):
                for k, v in snz.items():
                    try:
                        if float(v) >= cutoff:
                            _snooze[str(k)] = float(v)
                    except Exception: pass
    except Exception:
        pass


def _save_dedupe_state() -> None:
    """Atomic write of dedupe state. Best-effort — a failed write just
    means the next bounce might re-announce up to a few minutes of
    notifications, which is much better than the current 'every bounce'."""
    try:
        d = _os.path.dirname(_DEDUPE_FILE)
        _os.makedirs(d, exist_ok=True)
        with _state_lock:
            payload = {
                "ts":       _time.time(),
                "seen_ids": list(_seen_ids)[-2000:],   # cap at 2000 ids
                # cap at the 2000 most-recent stamps (already pruned to <=5min old)
                "snooze":   dict(sorted(_snooze.items(), key=lambda kv: kv[1])[-2000:]),
            }
        fd, tmp = _tempfile.mkstemp(dir=d, prefix=".notif_", suffix=".tmp")
        try:
            with _os.fdopen(fd, "w", encoding="utf-8") as f:
                _json.dump(payload, f)
            _os.replace(tmp, _DEDUPE_FILE)
        except Exception:
            try: _os.remove(tmp)
            except Exception: pass
    except Exception:
        pass


_load_dedupe_state()
_last_dedupe_save = [0.0]


# ─── Content-based dedupe (survives WinRT-ID regeneration) ───────────────
#
# WinRT reissues notification ids after a watchdog stall/restart, so the
# id-based set above misses backlog repeats. A second cache keyed on
# (sender, content_hash, app) catches "a DM alerting on every session
# restart" — same body text, same sender, same app, suppressed for 4h.
_CONTENT_DEDUPE_FILE    = _os.path.join(_PROJECT_DIR_NT, "data",
                                        "notification_content_dedup.json")
_CONTENT_DEDUPE_TTL_SEC = 4 * 3600   # 4h

_content_dedupe: dict[str, float] = {}    # content_key → last-seen ts


def _content_dedupe_key(app: str, title: str, body: str) -> str:
    """Stable key for content-based dedup. Sender = first word of title
    (Teams/Slack DM titles lead with sender). Hash covers title+body so
    same-sender, different-message cases (calendar reminders, repeated
    digests) don't collide."""
    title_norm = " ".join((title or "").split())
    body_norm  = " ".join((body or "").split())
    sender = title_norm.split(maxsplit=1)[0].lower() if title_norm else ""
    content_hash = hashlib.md5(
        f"{title_norm.lower()}\n{body_norm.lower()}".encode("utf-8")
    ).hexdigest()
    app_norm = (app or "").strip().lower()
    return f"{app_norm}|{sender}|{content_hash}"


def _prune_content_dedupe(now: float | None = None) -> None:
    if now is None:
        now = _time.time()
    cutoff = now - _CONTENT_DEDUPE_TTL_SEC
    with _state_lock:
        stale = [k for k, ts in _content_dedupe.items() if ts < cutoff]
        for k in stale:
            _content_dedupe.pop(k, None)


def _load_content_dedupe() -> None:
    """Hydrate the content cache from disk. Prunes stale entries on load
    so a long-idle restart doesn't suppress fresh notifications."""
    if not _os.path.exists(_CONTENT_DEDUPE_FILE):
        return
    try:
        with open(_CONTENT_DEDUPE_FILE, "r", encoding="utf-8") as f:
            d = _json.load(f)
        if not isinstance(d, dict):
            return
        entries = d.get("entries")
        if not isinstance(entries, dict):
            return
        cutoff = _time.time() - _CONTENT_DEDUPE_TTL_SEC
        with _state_lock:
            for k, v in entries.items():
                try:
                    ts = float(v)
                except Exception:
                    continue
                if ts >= cutoff:
                    _content_dedupe[str(k)] = ts
    except Exception:
        pass


def _save_content_dedupe() -> None:
    """Atomic write of the content dedupe cache. Best-effort — a failed
    write costs at most one re-announce of the same toast after the next
    restart."""
    try:
        d = _os.path.dirname(_CONTENT_DEDUPE_FILE)
        _os.makedirs(d, exist_ok=True)
        _prune_content_dedupe()
        with _state_lock:
            payload = {
                "ts":      _time.time(),
                "entries": dict(_content_dedupe),
            }
        fd, tmp = _tempfile.mkstemp(dir=d, prefix=".notif_content_",
                                    suffix=".tmp")
        try:
            with _os.fdopen(fd, "w", encoding="utf-8") as f:
                _json.dump(payload, f)
            _os.replace(tmp, _CONTENT_DEDUPE_FILE)
        except Exception:
            try: _os.remove(tmp)
            except Exception: pass
    except Exception:
        pass


_load_content_dedupe()


# ─── Timestamp-bucket dedupe (catches rapid Teams/Windows retries) ───────
#
# Teams and the Windows toast subsystem occasionally resend the same
# notification multiple times within seconds (network blip, focus-mode
# toggle, app or watchdog restart). The 4-hour _content_dedupe above
# handles the long-horizon "a DM after every session restart" case
# but uses app-name normalization that misses Teams' inconsistent display
# names ("Microsoft Teams" vs "Teams classic" vs "Teams (work or school)").
# This tighter cache keys on (sender, body_snippet, timestamp_bucket) so
# a rapid retry burst collapses to a single announcement without
# depending on app identity.
_NOTIF_TS_DEDUPE_FILE     = _os.path.join(_PROJECT_DIR_NT, "data",
                                          "notification_timestamp_dedup.json")
_NOTIF_TS_DEDUPE_TTL_SEC  = 10 * 60   # 10 minutes
_NOTIF_TS_BUCKET_SECONDS  = 60        # 1-minute bucket — catches rapid retries
_NOTIF_TS_BODY_SNIPPET_CH = 120       # first 120 chars of normalized body

_notification_timestamp_dedup: dict[str, float] = {}    # key → first-seen ts


def _timestamp_bucket(ts: float) -> int:
    """Convert a Unix timestamp into a coarse bucket index. Same-bucket
    notifications fall into the same dedup key; cross-bucket ones are
    treated as fresh announcements (the existing 4-hour content cache
    still suppresses sender-level cross-window repeats)."""
    return int(ts // _NOTIF_TS_BUCKET_SECONDS)


def _body_snippet(body: str, title: str = "") -> str:
    """Normalize the first ~120 chars of the body for stable hashing.
    Falls back to the title when the body is empty so empty-body toasts
    from different senders don't collide on the empty-string hash."""
    text = (body or "").strip()
    if not text:
        text = (title or "").strip()
    norm = " ".join(text.split()).lower()
    return norm[:_NOTIF_TS_BODY_SNIPPET_CH]


def _notification_timestamp_dedupe_key(title: str, body: str,
                                       bucket: int) -> str:
    """Stable dedup key. Sender is the first word of the title (Teams /
    Outlook / Slack DM titles lead with the sender name). Snippet is
    hashed so the key length stays bounded and the on-disk cache is
    cheap to serialize."""
    title_norm = " ".join((title or "").split())
    sender = title_norm.split(maxsplit=1)[0].lower() if title_norm else ""
    snippet = _body_snippet(body, title)
    snippet_hash = hashlib.md5(snippet.encode("utf-8")).hexdigest()
    return f"{sender}|{snippet_hash}|{bucket}"


def _prune_notification_timestamp_dedup(now: float | None = None) -> None:
    if now is None:
        now = _time.time()
    cutoff = now - _NOTIF_TS_DEDUPE_TTL_SEC
    with _state_lock:
        stale = [k for k, ts in _notification_timestamp_dedup.items()
                 if ts < cutoff]
        for k in stale:
            _notification_timestamp_dedup.pop(k, None)


def _load_notification_timestamp_dedup() -> None:
    """Hydrate the timestamp-bucket cache from disk. Prunes stale entries
    on load so a long-idle restart doesn't suppress fresh notifications."""
    if not _os.path.exists(_NOTIF_TS_DEDUPE_FILE):
        return
    try:
        with open(_NOTIF_TS_DEDUPE_FILE, "r", encoding="utf-8") as f:
            d = _json.load(f)
        if not isinstance(d, dict):
            return
        entries = d.get("entries")
        if not isinstance(entries, dict):
            return
        cutoff = _time.time() - _NOTIF_TS_DEDUPE_TTL_SEC
        with _state_lock:
            for k, v in entries.items():
                try:
                    ts = float(v)
                except Exception:
                    continue
                if ts >= cutoff:
                    _notification_timestamp_dedup[str(k)] = ts
    except Exception:
        pass


def _save_notification_timestamp_dedup() -> None:
    """Atomic write of the timestamp-bucket dedup cache. Best-effort — a
    failed write costs at most one re-announce of the same toast after
    the next restart."""
    try:
        d = _os.path.dirname(_NOTIF_TS_DEDUPE_FILE)
        _os.makedirs(d, exist_ok=True)
        _prune_notification_timestamp_dedup()
        with _state_lock:
            payload = {
                "ts":      _time.time(),
                "entries": dict(_notification_timestamp_dedup),
            }
        fd, tmp = _tempfile.mkstemp(dir=d, prefix=".notif_ts_",
                                    suffix=".tmp")
        try:
            with _os.fdopen(fd, "w", encoding="utf-8") as f:
                _json.dump(payload, f)
            _os.replace(tmp, _NOTIF_TS_DEDUPE_FILE)
        except Exception:
            try: _os.remove(tmp)
            except Exception: pass
    except Exception:
        pass


_load_notification_timestamp_dedup()


# ─── Announce-specific dedupe (SHA-1, 10-min TTL) ────────────────────────
#
# Even with the WinRT-id set, the content cache, and the timestamp-bucket
# cache, JARVIS was still re-announcing the same Teams/email ping every
# poll cycle. The earlier caches all suppress at the listener-entry layer
# and depend on either app-name normalization, sender heuristics, or
# bucket alignment — any one of them can miss, and the read_aloud branch
# below trusts that everything upstream already deduped.
#
# This cache sits directly in front of _proactive_announce(): a SHA-1
# hash of (source, sender, normalized_body), 10-minute TTL, persisted
# atomically. If the same announcement fires twice within the window
# we skip the speak call regardless of what the upstream caches did.
_ANNOUNCE_DEDUPE_FILE    = _os.path.join(_PROJECT_DIR_NT, "data",
                                         "notification_announce_dedup.json")
_ANNOUNCE_DEDUPE_TTL_SEC = 10 * 60   # 10 minutes

_announce_dedup: dict[str, float] = {}    # sha1 hex → last-announce ts


def _announce_dedup_key(source: str, sender: str, body: str) -> str:
    """SHA-1 hash of normalized (source, sender, body). SHA-1 (not MD5)
    so we don't collide with the MD5-based _content_dedupe / _notification_
    timestamp_dedup keyspaces during troubleshooting."""
    source_norm = " ".join((source or "").split()).lower()
    sender_norm = " ".join((sender or "").split()).lower()
    body_norm   = " ".join((body or "").split()).lower()
    payload = f"{source_norm}\x1f{sender_norm}\x1f{body_norm}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _prune_announce_dedup(now: float | None = None) -> None:
    if now is None:
        now = _time.time()
    cutoff = now - _ANNOUNCE_DEDUPE_TTL_SEC
    with _state_lock:
        stale = [k for k, ts in _announce_dedup.items() if ts < cutoff]
        for k in stale:
            _announce_dedup.pop(k, None)


def _prune_snooze(now: float | None = None) -> None:
    """Drop snooze stamps older than SNOOZE_SECONDS. Once a stamp is that old the
    gate `now - last < SNOOZE_SECONDS` can never suppress again, so keeping it
    only grows _snooze (and the persisted file) without bound. This is the pruner
    the four sibling dedupe dicts already have; _snooze was the one missed — its
    key is `app|title[:80]`, so highly-variable notification titles accumulate one
    permanent entry each over a long-running session. 2026-07-08."""
    if now is None:
        now = _time.time()
    cutoff = now - SNOOZE_SECONDS
    with _state_lock:
        stale = [k for k, ts in _snooze.items() if ts < cutoff]
        for k in stale:
            _snooze.pop(k, None)


def _load_announce_dedup() -> None:
    """Hydrate the announce-dedup cache from disk. Prunes stale entries on
    load so a long-idle restart doesn't suppress fresh announcements."""
    if not _os.path.exists(_ANNOUNCE_DEDUPE_FILE):
        return
    try:
        with open(_ANNOUNCE_DEDUPE_FILE, "r", encoding="utf-8") as f:
            d = _json.load(f)
        if not isinstance(d, dict):
            return
        entries = d.get("entries")
        if not isinstance(entries, dict):
            return
        cutoff = _time.time() - _ANNOUNCE_DEDUPE_TTL_SEC
        with _state_lock:
            for k, v in entries.items():
                try:
                    ts = float(v)
                except Exception:
                    continue
                if ts >= cutoff:
                    _announce_dedup[str(k)] = ts
    except Exception:
        pass


def _save_announce_dedup() -> None:
    """Atomic write of the announce-dedup cache. Best-effort — a failed
    write costs at most one re-announce of the same toast after the next
    restart."""
    try:
        d = _os.path.dirname(_ANNOUNCE_DEDUPE_FILE)
        _os.makedirs(d, exist_ok=True)
        _prune_announce_dedup()
        with _state_lock:
            payload = {
                "ts":      _time.time(),
                "entries": dict(_announce_dedup),
            }
        fd, tmp = _tempfile.mkstemp(dir=d, prefix=".notif_announce_",
                                    suffix=".tmp")
        try:
            with _os.fdopen(fd, "w", encoding="utf-8") as f:
                _json.dump(payload, f)
            _os.replace(tmp, _ANNOUNCE_DEDUPE_FILE)
        except Exception:
            try: _os.remove(tmp)
            except Exception: pass
    except Exception:
        pass


_load_announce_dedup()


# ─── Announce-specific SHA-256 dedupe (window-scoped, 30-min TTL) ────────
#
# Logs showed JARVIS still re-announcing the same Teams/Windows toast on
# every poll cycle in cases where the SHA-1 announce_dedup above missed —
# typically when the upstream caches mutated their normalization (focus
# mode toggling app names, Teams reissuing ids) so the SHA-1 key drifted
# while the toast was effectively the same.
#
# This cache hashes (sender, body, window_id) with SHA-256 — a different
# keyspace and hash algorithm from every upstream cache, so a collision
# in one cannot poison the other. window_id is the WinRT notification id
# (the closest analog the UserNotificationListener API exposes; the
# planner flagged this as a clarification point and id is the only
# stable per-window identifier available). 30-min TTL is intentionally
# longer than the SHA-1 cache's 10 min: this is the last line of defense
# specifically against the "every poll cycle" bug.
_ANNOUNCE_SHA256_DEDUPE_FILE    = _os.path.join(_PROJECT_DIR_NT, "data",
                                                "notification_announce_sha256_dedup.json")
_ANNOUNCE_SHA256_DEDUPE_TTL_SEC = 30 * 60   # 30 minutes

_announce_sha256_dedup: dict[str, float] = {}    # sha256 hex → last-announce ts


def _announce_sha256_dedupe_key(sender: str, body: str,
                                window_id: object) -> str:
    """SHA-256 of (sender, body, window_id). Distinct from the SHA-1
    announce_dedup and the MD5 content/timestamp caches so collisions
    are independent. window_id may be int, str, or 0/None — coerced to
    str for stable hashing."""
    sender_norm = " ".join((sender or "").split()).lower()
    body_norm   = " ".join((body or "").split()).lower()
    win_norm    = str(window_id if window_id is not None else "")
    payload = f"{sender_norm}\x1f{body_norm}\x1f{win_norm}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prune_announce_sha256_dedup(now: float | None = None) -> None:
    if now is None:
        now = _time.time()
    cutoff = now - _ANNOUNCE_SHA256_DEDUPE_TTL_SEC
    with _state_lock:
        stale = [k for k, ts in _announce_sha256_dedup.items() if ts < cutoff]
        for k in stale:
            _announce_sha256_dedup.pop(k, None)


def _load_announce_sha256_dedup() -> None:
    """Hydrate the SHA-256 announce-dedup cache from disk. Prunes stale
    entries on load so a long-idle restart doesn't suppress fresh
    announcements."""
    if not _os.path.exists(_ANNOUNCE_SHA256_DEDUPE_FILE):
        return
    try:
        with open(_ANNOUNCE_SHA256_DEDUPE_FILE, "r", encoding="utf-8") as f:
            d = _json.load(f)
        if not isinstance(d, dict):
            return
        entries = d.get("entries")
        if not isinstance(entries, dict):
            return
        cutoff = _time.time() - _ANNOUNCE_SHA256_DEDUPE_TTL_SEC
        with _state_lock:
            for k, v in entries.items():
                try:
                    ts = float(v)
                except Exception:
                    continue
                if ts >= cutoff:
                    _announce_sha256_dedup[str(k)] = ts
    except Exception:
        pass


def _save_announce_sha256_dedup() -> None:
    """Atomic write of the SHA-256 announce-dedup cache. Best-effort — a
    failed write costs at most one re-announce of the same toast after
    the next restart."""
    try:
        d = _os.path.dirname(_ANNOUNCE_SHA256_DEDUPE_FILE)
        _os.makedirs(d, exist_ok=True)
        _prune_announce_sha256_dedup()
        with _state_lock:
            payload = {
                "ts":      _time.time(),
                "entries": dict(_announce_sha256_dedup),
            }
        fd, tmp = _tempfile.mkstemp(dir=d, prefix=".notif_announce_sha256_",
                                    suffix=".tmp")
        try:
            with _os.fdopen(fd, "w", encoding="utf-8") as f:
                _json.dump(payload, f)
            _os.replace(tmp, _ANNOUNCE_SHA256_DEDUPE_FILE)
        except Exception:
            try: _os.remove(tmp)
            except Exception: pass
    except Exception:
        pass


_load_announce_sha256_dedup()


def _maybe_save_dedupe_state() -> None:
    """Save dedupe state on every change. The original 30s throttle meant
    a bounce inside the throttle window dropped fresh _seen_ids and let the
    listener re-announce the backlog. Atomic-rename writes are cheap; the
    FS hit per notification is acceptable to keep the persisted set in
    lockstep with memory across bounces."""
    _last_dedupe_save[0] = _time.time()
    _save_dedupe_state()
_listener_thread: list = [None]
_pause_flag           = [False]
_subsystem_status     = {
    "winsdk_available": False,
    "listener_access":  None,    # None / "Allowed" / "Denied" / "Unspecified"
    "listening":        False,
    "errors":           [],
    "started_at":       None,
    "last_poll_at":     None,
    "last_error":       None,
}


# ─── winsdk import dance ─────────────────────────────────────────────────
#
# winsdk re-exports the WinRT modules under several package layouts
# depending on version (winsdk 1.x vs winrt-runtime 2.x), and old code
# sometimes still imports `winrt.windows.*`. Probe each candidate path
# so the skill works against whatever the user actually has installed.

_winsdk_modules: dict[str, object] = {}


def _probe_winsdk() -> bool:
    """Try every known import path. Populates `_winsdk_modules` on
    success. Returns True if both UserNotificationListener and the
    notification-kind enum loaded."""
    candidates = [
        # (module_path, attr_name, key)
        ("winsdk.windows.ui.notifications.management",
         "UserNotificationListener", "Listener"),
        ("winsdk.windows.ui.notifications",
         "NotificationKinds", "NotificationKinds"),
        ("winsdk.windows.ui.notifications",
         "KnownNotificationBindings", "KnownNotificationBindings"),
    ]
    # Fallbacks for older winrt-runtime exposing the same surface under
    # the `winrt` namespace.
    fallback_pairs = [
        ("winrt.windows.ui.notifications.management",
         "UserNotificationListener", "Listener"),
        ("winrt.windows.ui.notifications",
         "NotificationKinds", "NotificationKinds"),
        ("winrt.windows.ui.notifications",
         "KnownNotificationBindings", "KnownNotificationBindings"),
    ]

    def _try(pairs):
        ok = True
        for mod_path, attr, key in pairs:
            try:
                m = importlib.import_module(mod_path)
                obj = getattr(m, attr)
                _winsdk_modules[key] = obj
            except Exception:
                ok = False
                break
        return ok

    if _try(candidates):
        return True
    _winsdk_modules.clear()
    return _try(fallback_pairs)


# ─── Rule storage ────────────────────────────────────────────────────────

def _load_rules() -> list[dict]:
    """Read notification_rules.json. Seed with DEFAULT_RULES on first
    boot. Returns an in-memory copy of the rule list, sorted by priority
    descending so the first match wins on the hot path."""
    if not os.path.exists(_RULES_FILE):
        try:
            _atomic_write_json(_RULES_FILE, DEFAULT_RULES)
        except Exception as e:
            _log.warning("[triage] could not seed default rules: %s", e)
        return _sort_rules(list(DEFAULT_RULES))
    try:
        with open(_RULES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            cleaned = [r for r in data if _validate_rule(r)]
            return _sort_rules(cleaned)
    except Exception as e:
        _log.warning("[triage] rules file unreadable, falling back to defaults: %s", e)
    return _sort_rules(list(DEFAULT_RULES))


def _save_rules() -> None:
    with _state_lock:
        snapshot = [dict(r) for r in _rules]
    try:
        _atomic_write_json(_RULES_FILE, snapshot)
    except Exception as e:
        _log.warning("[triage] rules persist failed: %s", e)


def _validate_rule(r: object) -> bool:
    """Light schema check. Silently drop invalid entries rather than
    crashing the whole skill."""
    if not isinstance(r, dict):
        return False
    if not r.get("id") or not r.get("action"):
        return False
    if r["action"] not in ("read_aloud", "log", "drop", "classify"):
        return False
    if "match" in r and not isinstance(r["match"], dict):
        return False
    return True


def _sort_rules(rules: list[dict]) -> list[dict]:
    return sorted(rules, key=lambda r: -int(r.get("priority", 0)))


# ─── Rule evaluation ─────────────────────────────────────────────────────

def _rule_matches(rule: dict, app: str, title: str, body: str) -> bool:
    match = rule.get("match") or {}
    if not match:
        # Empty match = catch-all. Treat as "matches" so users can write a
        # final fallback rule with priority 0.
        return True
    for field, value in (("app_pattern", app), ("title_pattern", title),
                         ("body_pattern", body)):
        pattern = match.get(field)
        if pattern is None:
            continue
        try:
            if not re.search(pattern, value or ""):
                return False
        except re.error as e:
            _log.warning("[triage] rule %s has invalid regex on %s: %s",
                         rule.get("id"), field, e)
            return False
    return True


def _select_action(app: str, title: str, body: str) -> tuple[str, dict | None]:
    """Walk the rule list in priority order, return (action, rule). If
    no rule matches, defer to `classify` with rule=None so the caller can
    decide whether to invoke the LLM."""
    with _state_lock:
        rules_snapshot = list(_rules)
    for rule in rules_snapshot:
        if _rule_matches(rule, app, title, body):
            return rule.get("action", "classify"), rule
    return "classify", None


# ─── Triage classifier (local brain first, Claude fallback) ──────────────

def _cloud_allowed() -> bool:
    """core.cloud_gate's answer (2026-10-01): may toast text go to Claude?
    The classifier used to try Haiku whenever ANTHROPIC_API_KEY was set, so a
    local-only install (AI_BACKEND=ollama / chat routed local) still sent
    every notification's app, title and body to the cloud. Unknown = no."""
    try:
        from core.cloud_gate import chat_cloud_allowed
        return chat_cloud_allowed()
    except Exception:
        return False


def _background_work(tag: str, **kw):
    """core.local_traffic.background_work(tag, opt_in=True, ...) -- a speed
    plan R5 tag, which waits only while BACKGROUND_TAG_STRICT is on -- or a
    no-op context when core can't be imported. Never raises."""
    try:
        from core import local_traffic as _lt
        return _lt.background_work(tag, opt_in=True, **kw)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


# The sorter's backend (2026-10-02): core.config.NOTIFY_SORTER_BACKEND, read
# at call time. _DEFAULT_SORTER_BACKEND is used only when core.config cannot be
# read or holds an unknown value; it must equal core.config's shipped default
# (pinned by tests/skills/test_notification_triage.py).
_SORTER_BACKENDS = ("local_first", "claude")
_DEFAULT_SORTER_BACKEND = "local_first"

# Words that flip a label's meaning ("non-urgent", "not spam"): a reply that
# carries one is unusable unless it OPENS with a label.
_NEGATIONS = frozenset({"not", "non", "no", "never"})


def _sorter_backend() -> str:
    """"local_first" or "claude" (see core.config.NOTIFY_SORTER_BACKEND)."""
    try:
        from core import config as _cfg
        v = str(getattr(_cfg, "NOTIFY_SORTER_BACKEND", "") or "").strip().lower()
    except Exception:
        v = ""
    return v if v in _SORTER_BACKENDS else _DEFAULT_SORTER_BACKEND


def _claude_model() -> str:
    """LLM_MODEL when set, else core.config.CLAUDE_FAST_MODEL (the one place
    the Haiku id lives, 2026-10-02). '' when neither is readable — the Claude
    leg is then skipped."""
    if LLM_MODEL:
        return LLM_MODEL
    try:
        from core import config as _cfg
        return str(getattr(_cfg, "CLAUDE_FAST_MODEL", "") or "").strip()
    except Exception:
        return ""


def _parse_verdict(text) -> str | None:
    """One of the four labels from a model reply, or None when the reply is
    unusable. Accepted: the label as the FIRST word, in any case and wrapping
    ("Urgent.", "**fyi**", "spam - marketing"), or a short reply (at most four
    words) naming exactly ONE label and no negation ("Label: newsletter").
    Rejected: empty / non-text, two different labels ("urgent or fyi"), a
    negated label ("non-urgent", "not spam"), anything longer. A rejected
    reply makes the caller try the next backend instead of guessing."""
    if not isinstance(text, str):
        return None
    t = text.strip().lower()
    if t.startswith("[local]"):
        t = t[len("[local]"):]
    words = re.findall(r"[a-z]+", t)
    if not words:
        return None
    if words[0] in LLM_VERDICTS_TO_ACTION:
        return words[0]
    if len(words) > 4 or _NEGATIONS.intersection(words):
        return None
    found = {w for w in words if w in LLM_VERDICTS_TO_ACTION}
    return found.pop() if len(found) == 1 else None


def _classify_local(system: str, prompt: str) -> str | None:
    """The local brain's label, or None when it is unavailable or its answer
    is unusable. Uses the RUNNING monolith only (it aliases itself into
    sys.modules as bobert_companion before any skill runs); it never imports
    one — importing the monolith from a skill thread would boot its
    import-time machinery a second time."""
    try:
        bc = sys.modules.get("bobert_companion")
        call = getattr(bc, "_call_local_llm", None) if bc is not None else None
        if not callable(call):
            return None
        # Background work for the one-slot local model (speed plan R5): see
        # LLM_LOCAL_MAX_DEFER_S.
        with _background_work("notification-triage",
                              max_defer_s=LLM_LOCAL_MAX_DEFER_S):
            local = call(system, [{"role": "user", "content": prompt}],
                         max_tokens=8, caller="notification_triage",
                         background=True)
        return _parse_verdict(local) if local else None
    except Exception as e:
        _log.debug("[triage] local classifier failed: %s", e)
        return None


def _classify_claude(system: str, prompt: str) -> str | None:
    """Claude's label (CLAUDE_FAST_MODEL), or None. Attempted only when an API
    key is present, the cloud gate allows it and the SDK imports. A retired
    model is handled by core.llm_client's guard: one log line per session,
    then None here without another network call (or its configured
    successor answers)."""
    if not (os.environ.get("ANTHROPIC_API_KEY") and _cloud_allowed()):
        return None
    model = _claude_model()
    if not model:
        return None
    try:
        import anthropic  # type: ignore
        from core import llm_client
        client = anthropic.Anthropic()
        msg = llm_client.create_message(
            client, purpose="classify",
            caller="notification_triage", background=True,
            model=model,
            max_tokens=8,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            timeout=LLM_TIMEOUT_SECONDS,
        )
        # Text blocks by TYPE; a refusal / text-less reply raises into the
        # except below -> None -> the other backend / log.
        return _parse_verdict(llm_client.response_text(msg))
    except Exception as e:
        _log.debug("[triage] Claude classifier failed: %s", e)
        return None


def _classify_with_llm(app: str, title: str, body: str) -> str | None:
    """Returns one of {urgent, fyi, newsletter, spam} or None on error.
    Side-effect free; safe to call from the listener thread.

    Order per NOTIFY_SORTER_BACKEND (2026-10-02): "local_first" asks the local
    brain and falls back to Claude only when the local brain is unavailable or
    its answer is unusable; "claude" is the old order (Claude, then local).
    Either way Claude sees the toast only where the cloud gate allows it."""
    if not ENABLE_LLM_CLASSIFIER:
        return None

    prompt = (
        "You triage Windows desktop notifications for a personal assistant. "
        "Classify the toast into EXACTLY one of these labels (no extra text):\n"
        "  urgent     — needs the user's attention now (DM from a person, "
        "meeting starting, alert from a tool the user cares about, "
        "build/deploy/CI failure, security/2FA prompt).\n"
        "  fyi        — informational, useful to log but not interrupt "
        "(channel mentions, automated reports, status updates).\n"
        "  newsletter — bulk email or recurring digest the user opted into.\n"
        "  spam       — marketing, generic OS/Store nags, achievement "
        "popups, advertising.\n\n"
        f"App: {app or '(unknown)'}\n"
        f"Title: {title or '(empty)'}\n"
        f"Body: {body[:400] or '(empty)'}\n\n"
        "Answer with only the single label, lowercase."
    )
    _system = ("You are a precise notification triage classifier. "
               "Respond with one of: urgent, fyi, newsletter, spam.")

    # Brain offline: the notification is logged unsorted (the caller's path
    # for "no verdict"), counted for the line JARVIS says when it is back, and
    # NOT sent to Claude instead.
    from core import brain_offline
    if brain_offline.blocked("sorting", "notification_triage"):
        brain_offline.note_held()
        return None

    if _sorter_backend() == "claude":
        return (_classify_claude(_system, prompt)
                or _classify_local(_system, prompt))
    return (_classify_local(_system, prompt)
            or _classify_claude(_system, prompt))


# ─── Speech queue + focus-mode integration ───────────────────────────────

def _proactive_announce(message: str, source: str = "notification_triage") -> None:
    try:
        bc = importlib.import_module("bobert_companion")
        announcer = getattr(bc, "proactive_announce", None)
        if callable(announcer):
            announcer(message, source=source)
            return
    except Exception:
        pass
    print(f"  [triage] (no announcer) message: {message}")


def _focus_mode_active() -> bool:
    """Best-effort check — if the skill isn't loaded, always returns False."""
    mod = sys.modules.get("skill_dnd_focus_mode")
    if mod is None:
        return False
    try:
        fn = getattr(mod, "is_focus_mode_active", None)
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


# ─── Notification capture ────────────────────────────────────────────────

def _format_for_speech(app: str, title: str, body: str) -> str:
    """Compose a short, JARVIS-voice sentence. Examples:
      'Sir, Teams notification from Sam: are you around?'
      'Sir, Outlook reminder: standup in five minutes.'"""
    if not (title or body):
        return f"Sir, a notification from {app or 'your system'}."
    head = app.strip() if app else ""
    pieces = []
    if title:
        pieces.append(title.strip())
    if body and body.strip() and body.strip() != (title or "").strip():
        snippet = body.strip()
        if len(snippet) > MAX_SPOKEN_BODY_CHARS:
            snippet = snippet[: MAX_SPOKEN_BODY_CHARS - 1].rstrip() + "…"
        pieces.append(snippet)
    payload = " — ".join(pieces)
    if head:
        return f"Sir, {head} notification: {payload}"
    return f"Sir, notification: {payload}"


# NOTIFY_PLAIN_SERVER_SUMMARY (core/config, 2026-12-11): live 12-11 14:04:37 a
# server's job-output mail toast was read aloud with its job number,
# "Terminated", "bash" and a script path. The standard at/cron job-mail wording
# becomes one plain sentence; any other toast that reads like shell output
# says only who sent it. The record and the jsonl log keep the raw text.
SERVER_JOB_SOURCE = "notification_triage:server"
SERVER_JOB_LINE = "Sir, the server finished a job."
# Review 2026-12-11: a killed or failed job (the live mail said
# "Terminated") is not "finished" - it says there was a problem, under the
# plain notification_triage source (not a status line the idle gate drops).
SERVER_JOB_PROBLEM_LINE = ("Sir, a server job reported a problem; the "
                           "details are in the log.")
_SERVER_JOB_RE = re.compile(r"\bOutput from your job\b|^\s*Cron <",
                            re.IGNORECASE | re.MULTILINE)
_SERVER_JOB_FAILED_RE = re.compile(
    r"\b(?:terminated|killed|errors?|fail(?:ed|ure|s)?|abort(?:ed)?|"
    r"segmentation fault|exit (?:status|code)\s*[1-9]\d*|"
    r"exited with (?:status|code)\s*[1-9]\d*)\b",
    re.IGNORECASE)
_SHELLISH_RE = re.compile(
    r"(?:^|[\s\"'(=:])/(?:boot|mnt|usr|etc|var|root|tmp)/"
    r"|[\w.-]+\.sh\b"
    r"|^\s*(?:bash|sh)(?:\s|:)",
    re.IGNORECASE | re.MULTILINE)


def _plain_server_summary_on() -> bool:
    """core.config.NOTIFY_PLAIN_SERVER_SUMMARY, read live (default True)."""
    try:
        from core import config as _cfg
        return bool(getattr(_cfg, "NOTIFY_PLAIN_SERVER_SUMMARY", True))
    except Exception:
        return True


def _server_job_failed(title: str, body: str) -> bool:
    """True when a job-output mail's text says the job was killed or failed
    (terminated, killed, error, failed, a non-zero exit status). Never
    raises (True: an unreadable mail is not called a success)."""
    try:
        return any(isinstance(t, str) and _SERVER_JOB_FAILED_RE.search(t)
                   for t in (title, body))
    except Exception:
        return True


def _server_job_summary(app: str, title: str, body: str) -> str:
    """SERVER_JOB_LINE when the toast is a server's at/cron job-output mail
    that reports no failure, SERVER_JOB_PROBLEM_LINE when it does, else ''.
    Pure; never raises."""
    try:
        for text in (title, body):
            if isinstance(text, str) and _SERVER_JOB_RE.search(text):
                if _server_job_failed(title, body):
                    return SERVER_JOB_PROBLEM_LINE
                return SERVER_JOB_LINE
    except Exception:
        pass
    return ""


def _looks_shellish(title: str, body: str) -> bool:
    """True when the toast's text reads like shell output (an absolute Unix
    path, a .sh script, a leading 'bash '). Never raises (False)."""
    try:
        return any(isinstance(t, str) and _SHELLISH_RE.search(t)
                   for t in (title, body))
    except Exception:
        return False


def _spoken_line(app: str, title: str, body: str) -> "tuple[str, str]":
    """(the sentence to speak, the queue source) for a read_aloud toast. With
    NOTIFY_PLAIN_SERVER_SUMMARY off: _format_for_speech, as before."""
    if _plain_server_summary_on():
        summary = _server_job_summary(app, title, body)
        if summary == SERVER_JOB_PROBLEM_LINE:
            return summary, "notification_triage"
        if summary:
            return summary, SERVER_JOB_SOURCE
        if _looks_shellish(title, body):
            who = (app or "").strip() or "the server"
            return (f"Sir, a notification from {who}; the details are in "
                    f"the log."), "notification_triage"
    return _format_for_speech(app, title, body), "notification_triage"


def _persist_to_log(record: dict) -> None:
    """Append a single notification record to today's jsonl. Cheap and
    crash-safe — append-mode + utf-8."""
    try:
        os.makedirs(_DATA_DIR, exist_ok=True)
        day = time.strftime("%Y-%m-%d", time.localtime(record.get("ts", time.time())))
        path = os.path.join(_DATA_DIR, f"{day}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        _log.debug("[triage] log write failed: %s", e)


def _handle_notification(notification) -> None:
    """Process one UserNotification object from the listener queue."""
    try:
        nid = int(getattr(notification, "id", 0))
    except Exception:
        nid = 0
    if nid:
        with _state_lock:
            if nid in _seen_ids:
                return
            _seen_ids.add(nid)
            # Keep the seen set bounded — Windows reuses ids slowly so
            # 4000 is plenty of headroom but stops unbounded growth.
            if len(_seen_ids) > 4000:
                # Drop the oldest 1000 ids — set has no ordering so this
                # is approximate, but acceptable for dedupe purposes.
                for x in list(_seen_ids)[:1000]:
                    _seen_ids.discard(x)
        # task-75: persist so the next bounce doesn't see a fresh empty
        # set and re-announce. Persisted on every change (the old 30s throttle
        # was intentionally dropped — see _maybe_save_dedupe_state's docstring).
        _maybe_save_dedupe_state()

    app = ""
    title = ""
    body = ""
    try:
        info = getattr(notification, "app_info", None)
        if info is not None:
            disp = getattr(info, "display_info", None)
            if disp is not None:
                app = getattr(disp, "display_name", "") or ""
    except Exception:
        pass

    try:
        toast = notification.notification
        visual = toast.visual
        bindings = visual.bindings
        for binding in bindings:
            for txt in binding.get_text_elements():
                t = getattr(txt, "text", "") or ""
                if not title:
                    title = t
                elif not body:
                    body = t
                else:
                    body += " " + t
    except Exception as e:
        _log.debug("[triage] text extraction failed: %s", e)

    title = (title or "").strip()
    body = (body or "").strip()
    app = (app or "").strip()

    # Timestamp-bucket dedupe — catches rapid Teams/Windows retries where
    # the same (sender, body) arrives multiple times within a minute.
    # Runs before the broader 4-hour content_dedupe so the targeted Teams
    # case doesn't depend on app-name normalization (Teams flips between
    # "Microsoft Teams" / "Teams classic" / "Teams (work or school)").
    # Only engages when we actually have content; an all-empty toast
    # can't be meaningfully deduped.
    if title or body:
        now_ts = _time.time()
        _prune_notification_timestamp_dedup(now_ts)
        bucket = _timestamp_bucket(now_ts)
        ts_key = _notification_timestamp_dedupe_key(title, body, bucket)
        with _state_lock:
            prev_ts = _notification_timestamp_dedup.get(ts_key, 0.0)
            already_within_window = (
                prev_ts > 0.0
                and (now_ts - prev_ts) < _NOTIF_TS_DEDUPE_TTL_SEC
            )
            if already_within_window:
                return
            _notification_timestamp_dedup[ts_key] = now_ts
        _save_notification_timestamp_dedup()

    # Content-based dedupe — guards against WinRT-id regeneration after a
    # watchdog stall/restart, which the integer-id set above misses
    # because Windows hands out fresh ids for the same backlog toast.
    # Only engage when we actually have content; an all-empty toast can't
    # be meaningfully deduped and we'd rather let it through than collapse
    # unrelated empty notifications.
    if title or body:
        content_key = _content_dedupe_key(app, title, body)
        now_ts = _time.time()
        # Read-check-write the content dedupe in ONE critical section. The split
        # version (read under lock, RELEASE, test, re-acquire to write) let two
        # listener threads processing the same backlog toast -- WinRT hands out
        # fresh ids after a watchdog stall, so the id-set above misses it -- both
        # observe prev_ts as stale, both pass the TTL test, and both announce.
        # Holding _state_lock across get + test + set makes it atomic; the loser
        # sees the winner's write and suppresses. (return exits the with-block,
        # releasing the RLock.)
        with _state_lock:
            prev_ts = _content_dedupe.get(content_key, 0.0)
            if now_ts - prev_ts < _CONTENT_DEDUPE_TTL_SEC:
                return
            _content_dedupe[content_key] = now_ts
        _save_content_dedupe()

    action, rule = _select_action(app, title, body)
    verdict_label = None

    if action == "classify":
        verdict_label = _classify_with_llm(app, title, body)
        if verdict_label:
            action = LLM_VERDICTS_TO_ACTION[verdict_label]
        else:
            # LLM unavailable or failed — log silently so nothing is lost.
            action = "log"

    record = {
        "ts": time.time(),
        "app": app,
        "title": title,
        "body": body,
        "action": action,
        "rule_id": (rule or {}).get("id"),
        "llm_verdict": verdict_label,
    }

    with _state_lock:
        _recent.append(record)
        if len(_recent) > MAX_NOTIFICATION_LOG:
            del _recent[0:len(_recent) - MAX_NOTIFICATION_LOG]

    if action == "drop":
        return

    _persist_to_log(record)

    if action == "log":
        return

    if action == "read_aloud":
        priority = int((rule or {}).get("priority", 0))
        focus_blocks = _focus_mode_active() and priority < HIGH_PRIORITY_FLOOR
        if focus_blocks:
            return
        # Dedupe / snooze
        dedupe_key = f"{app}|{title[:80]}"
        now = time.time()
        with _state_lock:
            last = _snooze.get(dedupe_key, 0.0)
        if now - last < SNOOZE_SECONDS:
            return
        _prune_snooze(now)   # evict expired stamps so _snooze can't grow unbounded
        with _state_lock:
            _snooze[dedupe_key] = now
        # Persist the snooze stamp before we announce so a bounce mid-TTS
        # doesn't lose the dedupe key and replay the same toast on restart.
        _maybe_save_dedupe_state()
        # Announce-specific SHA-1 dedup gate: even if every upstream cache
        # let this through, suppress when the same (source, sender, body)
        # was announced inside the last 10 minutes.
        sender_norm = title.split(maxsplit=1)[0] if title else ""
        announce_key = _announce_dedup_key(app, sender_norm, body or title)
        _prune_announce_dedup(now)
        with _state_lock:
            prev_announce_ts = _announce_dedup.get(announce_key, 0.0)
            if (prev_announce_ts > 0.0
                    and (now - prev_announce_ts) < _ANNOUNCE_DEDUPE_TTL_SEC):
                return
            _announce_dedup[announce_key] = now
        _save_announce_dedup()
        # Final SHA-256 dedup gate keyed on (sender, body, window_id).
        # window_id is the WinRT notification id captured at handler entry
        # — the closest stable per-window identifier the UserNotification
        # API exposes. 30-min TTL is the longest of any dedup cache and
        # exists specifically to suppress the "every poll cycle" repeat
        # bug that the SHA-1 / MD5 caches were occasionally missing.
        sha256_key = _announce_sha256_dedupe_key(
            sender_norm, body or title, nid
        )
        _prune_announce_sha256_dedup(now)
        with _state_lock:
            prev_sha256_ts = _announce_sha256_dedup.get(sha256_key, 0.0)
            if (prev_sha256_ts > 0.0
                    and (now - prev_sha256_ts) < _ANNOUNCE_SHA256_DEDUPE_TTL_SEC):
                return
            _announce_sha256_dedup[sha256_key] = now
        _save_announce_sha256_dedup()
        message, source = _spoken_line(app, title, body)
        if source == "notification_triage":
            _proactive_announce(message)
        else:
            _proactive_announce(message, source=source)


# ─── Background poll loop ────────────────────────────────────────────────

def _request_access(listener) -> str:
    """Wraps RequestAccessAsync and waits on the resulting IAsyncOperation.
    Returns the access-status name ('Allowed', 'Denied', 'Unspecified')."""
    try:
        op = listener.request_access_async()
    except AttributeError:
        # winsdk < 1.0 used PascalCase; try the camelCase too.
        op = listener.RequestAccessAsync()
    try:
        result = op.get()
    except Exception:
        # winsdk awaitable -> use the asyncio integration via .get_results()
        # after waiting. Fall through to a manual poll.
        try:
            # 2026-07-08: bound the manual poll with a deadline — an op that
            # never flips .completed would otherwise busy-wait forever.
            _deadline = time.monotonic() + ASYNC_OP_TIMEOUT_SECONDS
            while not op.completed:
                if time.monotonic() >= _deadline:
                    raise TimeoutError("RequestAccessAsync did not complete in "
                                       f"{ASYNC_OP_TIMEOUT_SECONDS:.0f}s")
                time.sleep(0.05)
            result = op.get_results()
        except Exception as e:
            raise RuntimeError(f"RequestAccessAsync wait failed: {e}") from e
    try:
        raw = result.name  # winsdk enum exposes .name
    except Exception:
        raw = str(result)
    return _normalise_access_name(raw)


def _normalise_access_name(raw) -> str:
    """2026-10-01: winsdk enum names are UPPER-case ("ALLOWED", "DENIED",
    "UNSPECIFIED"), not the PascalCase this module was written against, so the
    listener loop's `access != "Allowed"` bailed on every boot even though
    Windows had granted access -- toast capture never started once (47/47 live
    session logs: "notification access = ALLOWED; capture disabled until
    granted"). Normalise once here to the documented 'Allowed'/'Denied'/
    'Unspecified' spelling; a str(enum) fallback such as
    "UserNotificationListenerAccessStatus.ALLOWED" keeps only the member."""
    s = str(raw if raw is not None else "").strip()
    s = s.rsplit(".", 1)[-1]
    return s.capitalize() if s else s


def _get_notifications(listener):
    NotificationKinds = _winsdk_modules.get("NotificationKinds")
    if NotificationKinds is None:
        raise RuntimeError("NotificationKinds enum not loaded")
    try:
        op = listener.get_notifications_async(NotificationKinds.TOAST)
    except AttributeError:
        op = listener.GetNotificationsAsync(NotificationKinds.TOAST)
    try:
        return op.get()
    except Exception:
        try:
            # 2026-07-08: bound the manual poll with a deadline so a wedged
            # WinRT op can't spin the triage daemon forever — the loop's except
            # recovers on the next poll cycle.
            _deadline = time.monotonic() + ASYNC_OP_TIMEOUT_SECONDS
            while not op.completed:
                if time.monotonic() >= _deadline:
                    raise TimeoutError("GetNotificationsAsync did not complete "
                                       f"in {ASYNC_OP_TIMEOUT_SECONDS:.0f}s")
                time.sleep(0.05)
            return op.get_results()
        except Exception as e:
            raise RuntimeError(f"GetNotificationsAsync wait failed: {e}") from e


def _baseline_backlog(notifications) -> bool:
    """2026-10-01 (review): GetNotificationsAsync returns EVERY toast still in
    the Action Center, not just new ones. With no fresh dedupe state (first
    live boot -- capture had never run, so data/notification_dedup.json never
    existed -- or downtime past _DEDUPE_TTL_SEC) the first poll would have
    triaged the whole backlog back to back: read-aloud rules speaking old
    toasts and every unmatched one sent to _classify_with_llm. So when
    nothing was hydrated, mark the first poll's ids seen (and save them)
    WITHOUT handling them; only toasts that arrive afterwards are triaged.
    A short bounce inside the TTL keeps its hydrated ids and still triages
    what arrived meanwhile. Returns True when the batch was baselined."""
    with _state_lock:
        if _seen_ids:
            return False
        seeded = 0
        for n in notifications or []:
            try:
                nid = int(getattr(n, "id", 0))
            except Exception:
                nid = 0
            if nid:
                _seen_ids.add(nid)
                seeded += 1
    _maybe_save_dedupe_state()
    print(f"  [triage] baseline: {seeded} toast(s) already in the Action "
          f"Center marked seen, not announced.")
    return True


def _listener_loop() -> None:
    """Background poll thread. Reconnects to the listener on transient
    errors and surfaces fatal errors via subsystem_status."""
    time.sleep(INITIAL_DELAY_SECONDS)

    if not _probe_winsdk():
        _subsystem_status["winsdk_available"] = False
        _subsystem_status["last_error"] = (
            "winsdk not installed — pip install winsdk (Windows only)"
        )
        print("  [triage] winsdk not available; notification capture offline.")
        return
    _subsystem_status["winsdk_available"] = True

    Listener = _winsdk_modules["Listener"]
    try:
        listener = Listener.current
    except Exception:
        try:
            listener = Listener.Current
        except Exception as e:
            _subsystem_status["last_error"] = f"could not obtain listener: {e}"
            print(f"  [triage] could not obtain UserNotificationListener: {e}")
            return

    try:
        access = _request_access(listener)
    except Exception as e:
        _subsystem_status["last_error"] = f"RequestAccessAsync failed: {e}"
        print(f"  [triage] RequestAccessAsync failed: {e}")
        return
    _subsystem_status["listener_access"] = access
    # 2026-10-01: case-insensitive on purpose -- the real winsdk spelling is
    # "ALLOWED"; an exact "Allowed" match left capture dead on every boot.
    if str(access).strip().lower() != "allowed":
        # The user can still grant it via Settings → Privacy → Notifications.
        print(f"  [triage] notification access = {access}; capture disabled until granted.")
        return

    _subsystem_status["listening"] = True
    _subsystem_status["started_at"] = time.time()
    print("  [triage] UserNotificationListener active — toast capture live.")

    consecutive_errors = 0
    baseline_pending = True
    while True:
        if _pause_flag[0]:
            time.sleep(POLL_INTERVAL_SECONDS)
            continue
        try:
            notifications = _get_notifications(listener)
            _subsystem_status["last_poll_at"] = time.time()
            consecutive_errors = 0
            if baseline_pending:
                if _baseline_backlog(notifications):
                    notifications = []
                baseline_pending = False
            for n in notifications:
                try:
                    _handle_notification(n)
                except Exception as e:
                    _log.debug("[triage] notification handler crashed: %s\n%s",
                               e, traceback.format_exc())
        except Exception as e:
            consecutive_errors += 1
            _subsystem_status["last_error"] = str(e)
            if consecutive_errors <= 3 or consecutive_errors % 20 == 0:
                _log.warning("[triage] poll iteration failed (%d): %s",
                             consecutive_errors, e)
            # Back off briefly on repeated failures — usually a transient
            # WinRT marshalling hiccup.
            if consecutive_errors > 5:
                time.sleep(min(60.0, POLL_INTERVAL_SECONDS * 5))
                continue
        time.sleep(POLL_INTERVAL_SECONDS)


def _start_listener() -> None:
    if _listener_thread[0] is not None and _listener_thread[0].is_alive():
        return
    t = threading.Thread(target=_listener_loop, name="notification-triage",
                         daemon=True)
    t.start()
    _listener_thread[0] = t


# ─── Public helper for other skills ──────────────────────────────────────

def recent_notifications(n: int = 10) -> list[dict]:
    """Snapshot of the last `n` triaged toasts. Returns a list of dicts
    (shape matches the records in data/notifications/<date>.jsonl)."""
    with _state_lock:
        return list(_recent[-max(1, int(n)):])


def recent_since() -> float:
    """When recent_notifications' memory began: nothing older is in it."""
    return _recent_since


# ─── Action handlers ─────────────────────────────────────────────────────

def _format_rule_for_voice(r: dict) -> str:
    match = r.get("match") or {}
    bits = []
    if "app_pattern" in match:
        bits.append(f"app~{match['app_pattern']}")
    if "title_pattern" in match:
        bits.append(f"title~{match['title_pattern'][:40]}")
    if "body_pattern" in match:
        bits.append(f"body~{match['body_pattern'][:40]}")
    spec = ", ".join(bits) or "*"
    return f"{r.get('id')} [p={r.get('priority', 0)}] {r.get('action')} when {spec}"


def register(actions):

    def triage_status(_: str = "") -> str:
        with _state_lock:
            rule_count = len(_rules)
            recent_count = len(_recent)
        last_record = recent_notifications(1)
        bits = []
        if not _subsystem_status["winsdk_available"]:
            bits.append("winsdk not installed")
        else:
            bits.append(f"access={_subsystem_status['listener_access']}")
            bits.append("listening" if _subsystem_status["listening"] else "idle")
        bits.append(f"{rule_count} rules")
        bits.append(f"{recent_count} recent")
        if _focus_mode_active():
            bits.append("focus mode engaged")
        if _pause_flag[0]:
            bits.append("paused")
        if _subsystem_status["last_error"]:
            bits.append(f"last error: {_subsystem_status['last_error'][:100]}")
        if last_record:
            r = last_record[0]
            bits.append(
                f"last: {r.get('app') or '?'} → {r.get('action')}"
            )
        return "Notification triage — " + "; ".join(bits) + ", sir."

    def list_notification_rules(_: str = "") -> str:
        with _state_lock:
            snapshot = list(_rules)
        if not snapshot:
            return "No notification rules configured, sir."
        lines = [_format_rule_for_voice(r) for r in snapshot[:25]]
        more = "" if len(snapshot) <= 25 else f" (and {len(snapshot) - 25} more)"
        return "Active rules, sir:\n" + "\n".join(lines) + more

    def add_notification_rule(arg: str) -> str:
        if not arg.strip():
            return ("Pass the rule as JSON, sir — e.g. "
                    "{\"id\":\"slack_general\",\"match\":{\"app_pattern\":"
                    "\"(?i)slack\",\"title_pattern\":\"#general\"},"
                    "\"action\":\"drop\",\"priority\":25,\"reason\":\"too noisy\"}.")
        try:
            rule = json.loads(arg)
        except Exception as e:
            return f"Could not parse the rule, sir — JSON error: {e}"
        if not _validate_rule(rule):
            return ("That rule is missing required fields, sir — needs id and "
                    "action (read_aloud|log|drop|classify).")
        with _state_lock:
            # Replace by id if already present, otherwise append.
            global _rules
            others = [r for r in _rules if r.get("id") != rule["id"]]
            others.append(rule)
            _rules = _sort_rules(others)
        _save_rules()
        return f"Rule {rule['id']} saved, sir."

    def remove_notification_rule(arg: str) -> str:
        rid = arg.strip()
        if not rid:
            return "Tell me which rule id to remove, sir."
        with _state_lock:
            global _rules
            before = len(_rules)
            _rules = [r for r in _rules if r.get("id") != rid]
            removed = before - len(_rules)
        if removed:
            _save_rules()
            return f"Removed rule {rid}, sir."
        return f"No rule with id {rid}, sir."

    def recent_notifications_action(arg: str = "") -> str:
        try:
            n = int(arg.strip()) if arg.strip() else 5
        except Exception:
            n = 5
        n = max(1, min(20, n))
        snapshot = recent_notifications(n)
        if not snapshot:
            return "Nothing in the notification log yet, sir."
        lines = []
        for r in snapshot:
            ago = max(0, int(time.time() - float(r.get("ts", time.time()))))
            head = r.get("app") or "?"
            title = (r.get("title") or "").strip() or "(no title)"
            tag = r.get("action", "?")
            lines.append(f"{ago}s ago — {head} — {title[:80]} [{tag}]")
        return "Recent notifications, sir:\n" + "\n".join(lines)

    def pause_notification_triage(_: str = "") -> str:
        _pause_flag[0] = True
        return "Notification triage paused, sir."

    def resume_notification_triage(_: str = "") -> str:
        _pause_flag[0] = False
        if _listener_thread[0] is None or not _listener_thread[0].is_alive():
            _start_listener()
        return "Notification triage resumed, sir."

    actions["triage_status"]                = triage_status
    actions["notification_triage_status"]   = triage_status
    actions["list_notification_rules"]      = list_notification_rules
    actions["add_notification_rule"]        = add_notification_rule
    actions["remove_notification_rule"]     = remove_notification_rule
    # NOTE: action key intentionally distinct from the module-level
    # `recent_notifications()` helper above (which returns list[dict]) so
    # `from skills.notification_triage import recent_notifications` and
    # `ACTIONS["recent_notifications_summary"]` don't fight over the same name.
    actions["recent_notifications_summary"] = recent_notifications_action
    actions["list_recent_notifications"]    = recent_notifications_action
    actions["pause_notification_triage"]    = pause_notification_triage
    actions["resume_notification_triage"]   = resume_notification_triage

    # Load rules (creates default file on first boot) and kick off the
    # listener thread. The thread sleeps INITIAL_DELAY_SECONDS before
    # probing winsdk so a fresh boot isn't slowed down.
    global _rules
    _rules = _load_rules()
    _start_listener()

    print("  [triage] notification_triage ready — actions: triage_status, "
          "list_notification_rules, add_notification_rule, "
          "remove_notification_rule, recent_notifications_summary, "
          "pause_notification_triage, resume_notification_triage")
