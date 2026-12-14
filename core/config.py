"""JARVIS module-level configuration constants.

Extracted from bobert_companion.py on 2026-05-29 as Phase 1 of the
modularisation refactor. The parent module pulls these via `from
core.config import *` at the top of its own constant block so existing
code keeps working unchanged.

Add new top-level config knobs HERE, not in bobert_companion.py. The
reviewer's context budget and the implementer's diff size both shrink
every time we move a stable group of constants out of the monolith.

Almost nothing that does I/O or non-trivial computation at import time
belongs in this file. The single exception is RAG_INDEX_PATHS, which
calls os.path.expanduser("~") so the per-user paths resolve at the
moment of import. Everything else is dumb-values-only so import stays
microsecond-fast and side-effect-free. Helpers that *consume* these
values live in their respective modules (audio, vision, etc.).
"""
import json
import os

# ─── Location / device role ────────────────────────────────────────────
# Used by multiple skills to gate behaviour by physical location.
LOCATION   = "desk"            # e.g. "desk", "bedroom", "office", "laptop"
# MACHINE_NAME - what this machine is called when JARVIS moves between the
#   owner's machines (core/peer_handoff): "desktop", "Dell laptop". It names
#   the machine in the system prompt ("Right now you are running on the
#   desktop"). Machine-local: never shared by core/peer_settings. Blank =
#   "this machine".
MACHINE_NAME = ""


# ─── User identity ─────────────────────────────────────────────────────
# The assistant addresses its user by this name and recognises them as the
# owner (calendar "is this me?" checks, voice-ID default, briefing
# personalisation). Set JARVIS_USER_NAME in your environment (or .env).
# Blank => a generic "User"; no personal name is ever committed to the repo.
USER_NAME = os.getenv("JARVIS_USER_NAME", "")


# ─── Robot (physical) ──────────────────────────────────────────────────
# Set ROBOT_ENABLED = False for voice-only mode (current production).
ROBOT_ENABLED = False
ROBOT_IP      = "192.168.1.XXX"   # printed on Serial at boot
ROBOT_PORT    = 80


# ─── Smart home ────────────────────────────────────────────────────────
# Direct LAN control of Magic Home / Flux LED strips (flux_led). It only acts
# on owner commands, so it defaults ON; the router falls back to Alexa.
MAGICHOME_ENABLED = True


# ─── PC control ────────────────────────────────────────────────────────
# Master switch — let the LLM launch apps, open URLs, etc.
PC_CONTROL_ENABLED = True


# ─── Screen vision ─────────────────────────────────────────────────────
# JARVIS can see and reason about what's on the screen via Claude's
# vision-capable model.
SCREEN_VISION_ENABLED = True
SCREEN_VISION_MODEL   = "claude-sonnet-5-5"


# ─── UI automation ─────────────────────────────────────────────────────
# Click, type, navigate apps autonomously (needs: pip install pyautogui pillow).
UI_AUTOMATION_ENABLED = True


# ─── Skills system ─────────────────────────────────────────────────────
# JARVIS can write new Python modules under skills/ to teach himself
# new tasks. Loaded at startup by load_skills().
SKILLS_ENABLED = True

# ─── Tiered long-term memory ───────────────────────────────────────────
# Wires core/long_term_memory.py into the conversation loop: every turn is
# recorded on a background thread and the top-k relevant semantic facts are
# injected into the volatile system-prompt tail (budget-bounded, never
# blocks the voice loop). Overridable via data/user_settings.json.
LTM_ENABLED = True
# How long a turn may wait for its long-term-memory recall, in seconds,
# counted from when the recall STARTS - at the top of the turn, so the prompt
# routing runs alongside it and the voice thread waits only for what is left
# (2026-11-17). A recall that misses it puts no memories in that turn's
# prompt and logs "[ltm] recall timeout"; one that finishes later logs
# "[ltm] recall finished late ms=..." so the budget can be tuned from real
# numbers. Every turn logs one "[ltm] recall n=K ms=T" line, the turn trace
# carries ltm={hit, n, ms, outcome}, and boot logs one "[ltm] warm recall
# ms=..." line. Clamped to 0.05-3.0. Overridable via data/user_settings.json.
LTM_RECALL_BUDGET_S = 0.6
# Torch device for the LTM sentence-transformer embedder (bge-small, ~0.4GB).
# "cpu" (default 2026-07-15): keep the embedder OFF the GPU — encoding a short
# utterance on the 14900K is a few ms (well inside LTM_RECALL_BUDGET_S), and
# the freed VRAM goes to the local LLM (now the 26B), the tenant that actually
# needs it. The old "" auto-default silently loaded it on CUDA on this box. Set
# "" to restore auto (cuda if available), or a specific device to override.
LTM_EMBED_DEVICE = "cpu"
# Which model embeds long-term memory for search (2026-10-02, opt-in).
#   "BAAI/bge-small-en-v1.5" (default) -> today's index, untouched.
#   "voyage-4-nano" -> voyageai/voyage-4-nano on the CPU, 512-d. On the
#     owner's 236 real facts it ranked the right one first 49/50 vs 39/50 for
#     bge-small, at +33 ms per recall; about 0.7 GB downloaded on first use.
# Switching rebuilds the index from the stored fact texts on a background
# thread: the old index keeps answering until the new one is complete, and
# is then kept as a .bak, never deleted. If the model cannot load, JARVIS
# logs one line and stays on bge-small. Applies on the next start.
MEMORY_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# The shipped value, captured before _apply_user_settings() can overwrite the
# public constant (same idiom as _SHIPPED_LOCAL_LLM_MODEL): lets a test pin
# "the default is today's model" on a box whose user_settings.json opted in.
_SHIPPED_MEMORY_EMBED_MODEL = MEMORY_EMBED_MODEL

# ─── The conversation across a quick restart ───────────────────────────
# CONVERSATION_RESUME_ON_RESTART (bool, 2026-11-17; core/conversation_resume)
# - a restart ("restart yourself", the tray's Restart) saves the newest
# CONVERSATION_RESUME_MAX_MESSAGES messages of the conversation, credential-
# looking ones left out, and the next start puts them back when the owner's
# last turn was at most CONVERSATION_RESUME_MAX_AGE_S ago (900 s: the window
# the welcome-back greeting already treats as the same session). Live
# 2026-11-17: three restarts in six minutes each started from an empty
# conversation. Never across a long gap; never in guest mode; the blue/green
# upgrade swap keeps its own handoff. Boot logs one "[conversation-resume]"
# line either way. False = every restart starts from zero, as before.
CONVERSATION_RESUME_ON_RESTART = True
CONVERSATION_RESUME_MAX_AGE_S = 900
CONVERSATION_RESUME_MAX_MESSAGES = 10

# ─── Streaming TTS (sentence-flush) ────────────────────────────────────
# Speak the first complete, action-free sentence(s) of a Claude reply WHILE
# the rest is still streaming, instead of waiting for the full completion —
# the perceived-latency win core/llm_client.stream_text() was built for.
# Conservative by design (see bobert_companion._SentenceFlushBuffer): early
# speech hard-stops at the first '[' (possible [ACTION:]/tag marker), is
# capped at 2 sentences, and the downstream speaker skips whatever was
# already voiced. When False, the Claude turn uses the blocking complete()
# exactly as before. Overridable via data/user_settings.json.
STREAMING_TTS_ENABLED = True

# ─── Streaming auto-fullscreen ─────────────────────────────────────────
# After JARVIS starts a TV show / movie stream and playback is CONFIRMED
# started, send the player fullscreen ('f' works on YouTube / Netflix /
# Disney+ / Prime / Hulu / Max) so the show fills the screen without the user
# reaching for the keyboard. The per-service key lives in the streaming config
# (bobert_companion._STREAMING_SERVICES[…]["fullscreen_key"], default 'f',
# None disables for that one service); THIS flag is the master switch across
# every service. When False, JARVIS starts playback and leaves the player
# windowed. Read live at play time (mirrors the STREAMING_TTS_ENABLED fresh-
# import pattern in bobert_companion._streaming_go_fullscreen) so the current
# value is honoured at each play. 2026-07-08: corrected an overpromise — a
# Settings-GUI / user_settings.json flip takes effect on the NEXT start, not
# live: _apply_user_settings() runs once at import, and a fresh `import
# core.config` returns the already-cached module without re-reading the file.
# Overridable via data/user_settings.json.
STREAMING_AUTO_FULLSCREEN = True

# ─── Barge-in (wake-word interrupt during TTS) ─────────────────────────
# When True, a wake-word ENGINE hit (openwakeword/porcupine via
# skills/wake_listener.py — NOT loose transcript matching) that lands while
# JARVIS is actively speaking cuts TTS playback immediately so the user never
# has to wait out a long reply. The wake announcement is swallowed on a
# barge-in: JARVIS simply goes quiet and listens. Echo-safety lives in
# bobert_companion.request_tts_interrupt(): if the sentence currently being
# spoken contains "jarvis" the interrupt is refused, so the speakers saying
# his own name can never self-interrupt through the mic.
#
# NOTE: this is intentionally a SEPARATE knob from the legacy module-level
# BARGE_IN_ENABLED constant inside bobert_companion.py (the RMS/headset
# InputStream path, hard-disabled there after the 0xc0000374 PortAudio
# use-after-free). This knob only gates the new wake-word interrupt path,
# which opens NO extra stream — the wake listener already owns its own mic.
# Read live via `core.config` at interrupt time (mirrors the
# STREAMING_TTS_ENABLED fresh-import pattern) so the current value is honoured
# at each interrupt. 2026-07-08: corrected an overpromise — a Settings-GUI /
# user_settings.json flip takes effect on the NEXT start, not live:
# _apply_user_settings() runs once at import and a fresh `import core.config`
# returns the already-cached module without re-reading the file. When False the
# behaviour is byte-identical to pre-barge-in builds.
# Overridable via data/user_settings.json.
BARGE_IN_ENABLED = True


# ─── Safety: hard confirmation keywords ────────────────────────────────
# Actions matching these always require spoken confirmation ("yes" or
# "confirm" as the next utterance) before executing. user_settings.json can
# ADD keywords but never remove these (see _SAFETY_LIST_BASELINE, 2026-10-01).
CONFIRM_KEYWORDS = ["purchase", "buy", "pay", "checkout", "delete", "format", "transfer"]


# ─── Safety: JARVIS-style pushback (soft layer) ────────────────────────
# Triggers an in-character objection ("If I may, sir — that will close
# 14 windows including your unsaved Bambu Studio project. Are you
# certain?") for gray-zone actions and defers them onto the same
# _pending_confirmation queue that CONFIRM_KEYWORDS uses. Lower = more
# cautious.
PUSHBACK_ENABLED              = True
PUSHBACK_MAX_CLOSE_WINDOWS    = 5    # >N matched windows triggers pushback
PUSHBACK_MAX_QUEUE_TASKS_BULK = 10   # >N items in a single queue_task call
PUSHBACK_MAX_CLEAR_PENDING    = 10   # >N pending tasks before clear_tasks asks


# ─── Primary LLM backend ───────────────────────────────────────────────
# AI_BACKEND="claude" means: PREFER Claude when it's reachable, but the
# LOCAL Ollama model is the always-on baseline brain — JARVIS is fully
# functional with NO Claude API key / NO credits at all. Claude is a BONUS
# that sharpens replies when available, not a requirement (see CLAUDE_OPTIONAL).
AI_BACKEND   = "claude"           # "claude" | "ollama"
# claude-sonnet-5-5 (owner decision 2026-10-01): the current Sonnet, $2/$10 per
# MTok — the same price as Sonnet 5 and stronger. It thinks by default (effort
# `high` → ~13 s to the first answer token), so every call is shaped by
# core.llm_client.request_options (voice = effort low, ~1.2 s; max_tokens
# floor 2048). Chat stays LOCAL-first per MODEL_ROUTING; this is the
# cloud fallback / cloud route. Unattended deep jobs (deep code audit, overnight
# ideas) use claude-opus-5-5 ($4/$20) — never a voice path, it always thinks.
# The ceiling, claude-fable-5-1 ($10/$50), is selectable in the Settings GUI.
CLAUDE_MODEL = "claude-sonnet-5-5"
OLLAMA_MODEL = "llama3"

# The small, fast Claude model (2026-10-02): the ONE place its id is written.
# The notification sorter's and email triage's Claude leg, the briefing
# orchestrator's per-source workers (ORCHESTRATOR_WORKER_MODEL blank) and the
# self-diagnostic's API probe (when CLAUDE_MODEL is unset) all read it, so a
# swap is one line in user_settings.json: "CLAUDE_FAST_MODEL": "<model id>".
# Haiku 4.5 ($1/$5 per MTok). Anthropic's deprecations page (checked
# 2026-10-02) lists claude-haiku-4-5-20251001 Active, deprecated N/A,
# tentative retirement "Not sooner than October 15, 2026", with at least 60
# days' notice before any retirement.
CLAUDE_FAST_MODEL = "claude-haiku-4-5"

# Retired-model successors (2026-10-02). When Anthropic answers not_found for
# a Claude model (retired, or not available to this key), core.llm_client logs
# ONE line per model per session and, if this maps the model to a replacement,
# retries on it and keeps using it for the session; with no entry the feature
# falls back to its local path (the local brain / local vision / raw data) or
# says honestly that the model is gone. Keys and values are model ids; a
# snapshot id (…-20251001) also matches its alias entry. Empty by default —
# Anthropic names a replacement only when it deprecates a model. Example:
#   "CLAUDE_MODEL_SUCCESSORS": {"claude-haiku-4-5": "claude-sonnet-5-5"}
CLAUDE_MODEL_SUCCESSORS = {}

# Claude API is an OPTIONAL ENHANCEMENT, never a hard dependency. When True
# (the default), a missing/capped/errored Claude backend is NOT treated as a
# failure: startup does not abort, the self-diagnostic does not raise a
# high-severity alarm or queue a "fix", and JARVIS simply runs on the local
# model. Set False only if you want JARVIS to insist on a working Claude key.
# 2026-05-30, per user: "I don't want to NEED API credits — it's a bonus."
CLAUDE_OPTIONAL = True


# ─── Local-LLM baseline (3090 Ollama is the always-on brain) ───────────
# The LOCAL model is JARVIS's baseline — it serves every turn when Claude
# is unavailable (no key, capped credits, rate-limit, network glitch, 5xx)
# and the experience is meant to be good on its own. The baseline brain is
# gemma4:26b-a4b-it-qat (2026-07): a 26B MoE with 4B ACTIVE params, so it
# generates at small-model speed with big-model quality, is MULTIMODAL
# (text + image — the same resident model can serve local vision, no second
# VLM co-load), and its 16 GB QAT quant leaves real headroom next to whisper
# on a 24 GB card. The call path still picks num_ctx per-model (see
# _local_num_ctx: 30B-class tags get 12k, everything else 16k). For local
# calls the giant Claude-tuned PC_CONTROL_PROMPT is swapped for a compact
# action cheatsheet (see _local_cheatsheet). The runtime selector
# `_get_local_llm_model()` resolves in this order: JARVIS_LOCAL_LLM_MODEL, then
# the owner's persisted pick (LOCAL_LLM_MODEL when it differs from
# _SHIPPED_LOCAL_LLM_MODEL below AND is installed), then the first installed
# entry of bobert_companion._LOCAL_LLM_PREFERENCE, then the first installed tag.
# Do NOT re-list the chain's tags here — read that tuple; its one sanctioned
# mirror is core.model_catalog._LOCAL_FAILOVER_TAGS. (An earlier copy of this
# comment named qwen3:30b-a3b as a chain member; it never was — the note under
# LOCAL_LLM_MODEL below calls it a text-only opt-in "max brain". That stale list
# is exactly what deferring to the tuple prevents.)
# The old dense qwen2.5:32b default
# (~22 GB resident) was retired — it left no headroom and bricked the GPU
# whenever vision or whisper co-loaded.
LOCAL_LLM_FALLBACK = True
# 2026-07-15 (P2 phase B): PROMOTED to gemma4:26b-a4b-it-qat now that TTS moved
# OFF the 3090 (Kokoro-on-CPU) freed ~13GB. The old "26b-a4b returns EMPTY output
# (ollama #15428/#16456)" claim is STALE — a fresh on-box measurement proved it
# fixed on the current ollama: 0 empties across 5 real >7k-token-prompt turns,
# 94-110 tok/s, and 18794MiB resident with the brain alone → ~5.8GB free (vs the
# old ~1.8GB beside the resident clone). It's a 26B MoE (4B active) so it's both
# smarter and fast, and — critically — MULTIMODAL, so chat+vision keep sharing ONE
# resident model (no chat<->VLM swap thrash). Thinking disabled via think:false
# (_local_think_param: gemma4* → false). gemma4:12b is retained as the graceful
# lower-VRAM fallback (_LOCAL_LLM_PREFERENCE[1] + the empty-response failover).
# The on-demand voice clone is now VRAM-GATED (core/voice_clone._resolve_device):
# 26B leaves 5.8GB free < the clone's ~6GB gate, so arming the clone degrades to
# Kokoro instead of OOM-contending the card. qwen3:30b-a3b stays a text-only opt-in
# "max brain" (breaks the shared-vision property). Override via JARVIS_LOCAL_LLM_MODEL.
LOCAL_LLM_MODEL    = "gemma4:26b-a4b-it-qat"
# The SHIPPED default, captured BEFORE _apply_user_settings() (bottom of this
# file) can overwrite the public constant from data/user_settings.json. The
# resolver (bobert_companion._get_local_llm_model) compares LOCAL_LLM_MODEL
# against this to tell "the owner picked a model" from "still the default" —
# capturing it HERE, once, avoids hard-coding the tag a second time anywhere
# else (the stale-duplicate bug class). The underscore prefix keeps it out of
# `from core.config import *` AND makes it un-overridable: the settings
# apply-loop skips `_`-prefixed keys. 2026-07-21 audit.
_SHIPPED_LOCAL_LLM_MODEL = LOCAL_LLM_MODEL
# 127.0.0.1, NEVER "localhost" (2026-07-12): Windows resolves localhost to
# ::1 first, and when Ollama listens only on IPv4 the ::1 attempt eats a
# measured, rock-steady ~2.05s before falling back — pushing every request
# just past _ollama_alive()'s 2s probe. Result: Ollama up and healthy while
# EVERY availability check said dead ("local vision unavailable"), and the
# self-heal kept restarting a server that was never down. Same pin applied
# to every other 11434 reference in the tree.
LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434"

# ─── One JARVIS across the owner's machines (2026-10-19) ───────────────
# The laptop is only a body: its brain is the desktop's GPU (the setting
# above, pointed over Tailscale), so two running copies fight over one card
# and both answer "Jarvis". See core/peer_handoff.py.
# PEER_HANDOFF_SSH — "user@host" of the OTHER machine; JARVIS starting here
#   asks the JARVIS there to stand down. "" (default) = off. Set only in
#   data/user_settings.json: the peer's address is private, never in git.
# PEER_HANDOFF_NAME — what to call that machine out loud ("laptop").
# HANDOFF_RESUME_WHEN_PEER_STOPS — this machine boots JARVIS again by itself
#   once the other machine's copy stops (laptop shut, asleep, JARVIS quit),
#   but only when it stood down for it. The desktop's setting, not the laptop's.
PEER_HANDOFF_SSH = ""
PEER_HANDOFF_NAME = ""
HANDOFF_RESUME_WHEN_PEER_STOPS = False

# ─── Home server watch (skills/server_watch.py, 2026-10-19) ────────────
# READ-ONLY: JARVIS checks whether the home server answers and, with
# SERVER_WATCH_SSH, reads its array state with one `mdcmd status`. Nothing on
# the server is ever changed. SERVER_WATCH_HOST "" (default) = off; set it in
# data/user_settings.json (the address stays out of git).
SERVER_WATCH_HOST = ""
SERVER_WATCH_NAME = "server"
SERVER_WATCH_SSH = ""
SERVER_WATCH_POLL_S = 300.0
# SERVER_WATCH_SSH_KEY (3.0.6) - path of the restricted read-only key (forced
# command /boot/config/jarvis-ro.sh on the server). When set, ssh gets
# `-i <key> -o IdentitiesOnly=yes` so it can never fall back to the default
# full-root key. "" (default) = today's behaviour, so the switch is a
# settings change only (data/user_settings.json; the path stays out of git).
SERVER_WATCH_SSH_KEY = ""
# SERVER_WATCH_HEALTH_READS (3.0.6) - with SERVER_WATCH_SSH set, also read
# disks.ini, `apcaccess -u` and `docker ps -a` (read-only, fixed commands) and
# speak only on the Home Lab hub's rules: disk errors rising / temp >= 50 C,
# UPS on battery and back, a container stopping (silent while a server:unraid
# board claim is held). Default True: the rules were approved 2026-10-28 and
# nothing runs unless SERVER_WATCH_HOST + SERVER_WATCH_SSH are set anyway.
SERVER_WATCH_HEALTH_READS = True

# ─── Laptop battery (skills/battery.py, v3.0.28) ─────────────────────────
# The PC's own battery and charger. Machine-local (core/peer_settings.py):
# only a machine with a battery uses them, and a desktop never starts the
# monitor at all. Read live by the skill; poll and check times apply at once.
# BATTERY_MONITOR_ENABLED - the background monitor that speaks about plug /
#   unplug, low charge, full charge, a charger that cannot keep up and a
#   heavy draw. False = no monitor (the actions still answer), and
#   skills/system_pulse speaks its own low-battery line again. Turning it
#   off applies at the next poll; False at boot starts no monitor thread, so
#   turning it back on then takes a restart.
# BATTERY_POLL_S - seconds between battery reads (in-process, cheap).
# BATTERY_LOW_PCTS - warn once at each of these percentages per discharge
#   cycle (re-armed by charging); the lowest is urgent ("save your work").
# BATTERY_ANNOUNCE_PLUG - say plugged in / unplugged (and the charger verdict
#   and time left that follow).
# BATTERY_CHARGER_CHECK_S - still draining on the charger this long = "this
#   power source may not suffice"; also when the plug-in verdict is given.
# BATTERY_FULL_ANNOUNCE - say "fully charged" (or "charged to the limit")
#   once per plug session, only after it really charged from below 95 %.
# POWER_BROKER_TASK - the SYSTEM scheduled task that applies Dell charge
#   settings for charge_mode (installed once, elevated, by
#   tools/power_broker_setup.ps1; JARVIS never elevates).
BATTERY_MONITOR_ENABLED = True
BATTERY_POLL_S = 15.0
BATTERY_LOW_PCTS = [20, 10, 5]
BATTERY_ANNOUNCE_PLUG = True
BATTERY_CHARGER_CHECK_S = 45.0
BATTERY_FULL_ANNOUNCE = True
POWER_BROKER_TASK = "JARVIS-PowerBroker"

# ─── File moves (skills/file_move.py, v3 W15) ──────────────────────────
# move_file / undo_last_move: move ONE file between the owner's folders (the
# user profile and D:\Nextcloud), only after a spoken yes, never overwriting
# and never deleting. False = neither action is registered (today's
# behaviour: no file-move action at all).
FILE_MOVE_ENABLED = True

# ─── Link reader (v3 overhaul W18, skills/link_reader.py, 2026-10-27) ─────
# LINK_READER_ENABLED (bool, default OFF; off = the read_link action is not
# registered): "what does this say / what's this video about" for a YouTube,
# Reddit or web link given aloud, on the clipboard or in the focused tab.
# JARVIS fetches the real text with core/url_guard.py (http(s) only; loopback,
# the home LAN, Tailscale 100.64/10, link-local, CGNAT and
# their IPv6 equivalents refused; the resolved IP of EVERY redirect hop is
# re-checked and the connection is pinned to the checked IP; 5 MB and 15 s
# caps; no cookies, no login, a plain User-Agent) and the LOCAL brain
# summarises it as DATA - a page's own words never reach the action parser.
# YouTube goes through yt-dlp --skip-download (captions only). Read at load.
LINK_READER_ENABLED = False

# ─── Agent desk (skills/agent_desk.py, v3 W19) ─────────────────────────
# "What are my agents doing / anything waiting on me?" JARVIS READS the Agent
# Office (the owner's live view of every Claude chat) with one GET of
# AGENT_OFFICE_URL/api/state (2 s timeout); no Claude Code hook, nothing
# written. Office text is spoken only, never run as an action.
# AGENT_DESK_ENABLED — registers the agents_status action. AGENT_DESK_ANNOUNCE
# — also say one line when a NEW chat starts waiting on you (debounced, held
# in the PHONE_PING quiet hours; needs a restart to start the poll).
# AGENT_OFFICE_URL is per machine (use 127.0.0.1, never "localhost").
AGENT_DESK_ENABLED = True
AGENT_DESK_ANNOUNCE = False
AGENT_DESK_POLL_S = 60.0
AGENT_OFFICE_URL = "http://127.0.0.1:8795"

# ─── Agent mode (core/agent_mode.py + skills/agent_mode.py, P3a 2026-12-10) ─
# "Jarvis, have Claude research ..." hands a hard job to Claude Code headless
# on your Claude PLAN, in the background: research (web), inspect (JARVIS's
# own read-only status tools, no web) or draft (a file in its job folder). It
# never acts: sends / buys / deletes / desktop come back as proposals for your
# yes. OFF by default. Before a job can run it also needs (see
# JARVIS-Research/brain_overhaul_20261210/agent_mode_build.md):
#   * your one-time Claude sign-in in AGENT_CLAUDE_CONFIG_DIR ("" =
#     ~/.claude-jarvis), done by you in your own terminal;
#   * no ANTHROPIC_API_KEY in your environment (it would bill the API);
#   * the CLI version listed in AGENT_CLI_VERIFIED (comma list) after the P3b
#     live checks - a CLI update pauses jobs until it is re-checked.
# AGENT_CLAUDE_BIN — full path to claude.exe ("" = claude on PATH; never a
#   .cmd shim). AGENT_JOBS_DIR — "" = <repo drive>\JARVIS-agent (jobs\<id>
#   empty folders + conf\<id>). AGENT_PLAN_AUTH_SOURCES — the system/init
#   apiKeySource values that mean "plan login" (verify in P3b).
# Brakes: AGENT_MAX_TURNS, AGENT_MAX_BUDGET_USD (an estimate per job),
#   AGENT_TIMEOUT_S, AGENT_MAX_CONCURRENT, AGENT_DAILY_JOBS, AGENT_DAILY_USD.
#   data/automation_off stops new jobs.
# AGENT_INSPECT_CALENDAR — inspect jobs may read your calendar (your yes).
# AGENT_SPEAK_RESULTS — say results when done (held in the quiet hours);
#   AGENT_PHONE_PING — a content-free "job N finished" phone ping.
# AGENT_PLAIN_PHRASES — "Jarvis, research / look into / figure out / work
#   on this ..." also hand off, only with your name leading the line (False,
#   the default = only phrases naming Claude or the agent; a TV line in the
#   follow-up window must never start a cloud job).
# AGENT_WEB_DENY_EXTRA — comma list of extra WebFetch domain deny patterns
#   (your own reverse-proxy or LAN names), on top of loopback / LAN / tailnet.
# AGENT_LOG_TITLE_WORDS — words of the ask kept as the job log's title.
AGENT_MODE = False
AGENT_CLAUDE_BIN = ""
AGENT_CLAUDE_CONFIG_DIR = ""
AGENT_JOBS_DIR = ""
AGENT_CLI_VERIFIED = ""
AGENT_PLAN_AUTH_SOURCES = "none"
AGENT_MODEL = "sonnet"
AGENT_EFFORT = "medium"
AGENT_MAX_TURNS = 25
AGENT_MAX_BUDGET_USD = 3.0
AGENT_TIMEOUT_S = 600.0
AGENT_MAX_CONCURRENT = 2
AGENT_DAILY_JOBS = 8
AGENT_DAILY_USD = 12.0
AGENT_INSPECT_CALENDAR = False
AGENT_SPEAK_RESULTS = True
AGENT_PHONE_PING = False
AGENT_PLAIN_PHRASES = False
AGENT_WEB_DENY_EXTRA = ""
AGENT_LOG_TITLE_WORDS = 6

# ─── Local prompt-prefix stability (2026-09-29) ────────────────────────
# The local model re-evaluates the WHOLE prompt (~3 s for ~12k tokens,
# measured) whenever the system prompt changes between turns; an unchanged
# prefix costs only the new turn (~1.25 s). LOCAL chat route only — the cloud
# route is unaffected.
# PROMPT_FREEZE_QUIET_S — while you and JARVIS are talking (a turn or reply
#   within this many seconds), the post-turn system-prompt rebuild (newly
#   learned facts / topics) is held back and applied ONCE after this much
#   quiet. Float; 0.0 applies every rebuild immediately (the old behaviour).
# LOCAL_PREFIX_REPRIME — after such a held-back rebuild changed the prompt,
#   send the model the new prefix while you are quiet (one tiny request,
#   only if the model is already loaded, never in game mode or mid-turn), so
#   your next turn starts warm.
# LOCAL_REPRIME_AT_BOOT_S — this many seconds after JARVIS starts, send
#   the model the conversation's prompt once (the same small re-prime, same
#   safeguards: only if the model is already loaded, never in game mode or
#   mid-turn), so your FIRST turn after a restart is as quick as the rest
#   (it re-read the whole ~13k-token prompt, ~3.3 s, measured 2026-09-29).
#   Float; 0.0 turns it off.
# Changes apply on the next start.
PROMPT_FREEZE_QUIET_S = 30.0
# PROMPT_SLIM_MODE — "on" | "off" (2026-10-12). LOCAL chat route only. "on"
#   makes the brain's cached system prompt smaller and steadier: its index
#   names every ACTION (not just each capability), skill routing examples ride
#   only the turns that mention them, and auto-learned topics / projects ride
#   only the turns that share a word with them instead of sitting in the
#   cached prompt. "off" = the previous layout. Changes apply on the next start.
PROMPT_SLIM_MODE = "on"
LOCAL_PREFIX_REPRIME = True
LOCAL_REPRIME_AT_BOOT_S = 20.0

# ─── Local background traffic (2026-09-29) ─────────────────────────────
# The local model keeps only its most recent request warm, so ANY background
# request (memory extraction after a turn, the ambient extractor, a Teams
# screenshot read by the vision model) between two of your turns makes the
# next turn re-read the whole ~12k-token prompt (~2.2 s measured). LOCAL chat
# route only.
# LOCAL_BACKGROUND_MAX_DEFER_S — while you and JARVIS are talking (the
#   PROMPT_FREEZE_QUIET_S window), non-urgent background local work waits,
#   queued in order, until you go quiet — but never longer than this many
#   seconds (then it runs between turns). Your own requests never wait.
#   Float; 0.0 turns the waiting off (the old behaviour).
# LOCAL_REPRIME_AFTER_BACKGROUND_WINDOW_S — after such background work ran,
#   quietly re-send your conversation's prompt to the already-loaded model
#   (the same small re-prime as above, same safeguards) if you spoke within
#   this many seconds, so your next turn starts warm. Float; 0.0 turns it off.
# BACKGROUND_TAG_STRICT (speed plan R5, 2026-10-02) — the background callers
#   found later (the notification classifier's local fallback, Chappie's
#   daemon, the credits monitor, the scheduled evening briefing, the morning
#   chain's briefing / handoff) wait the same way only when this is True. False (the default) keeps today's timing: they
#   run at once and the log says "[bg-local] shadow <job> would defer" when
#   they would have waited. The first-tagged jobs (memory extraction, the
#   ambient extractor, the Teams check, ...) always wait.
# Changes apply on the next start.
LOCAL_BACKGROUND_MAX_DEFER_S = 120.0
LOCAL_REPRIME_AFTER_BACKGROUND_WINDOW_S = 600.0
BACKGROUND_TAG_STRICT = False

# ─── Brain-wedge recovery (D7, 2026-12-10) ─────────────────────────────
# Live 2026-11-16 the local brain wedged for about 13 minutes with RAM above
# 90 %: every turn waited the full 50 s read timeout, a reap did not cure it,
# and he heard "my local model isn't responding" again and again. Healthy
# turns never need that long (p99 5.7 s; 1 of 254 over 20 s).
# LOCAL_GENERATE_WARM_TIMEOUT_S — a VOICE turn of yours whose model Ollama
#   already holds loaded (/api/ps) gives up after this many seconds instead
#   of 50. A cold or unknown model keeps the 50 s, so a first load is never
#   cut. Background jobs and other requests (a long draft, a summary) keep
#   the 50 s. 0 = off (always 50 s).
# LOCAL_WEDGE_PROBE — after a timed-out turn, and after a wedge reap, send a
#   1-token request (10 s limit) to see at once whether the brain answers; a
#   pass means no shed is needed. It never cancels the wedge count: two real
#   turns that time out still restart the brain, as before.
#   Log: "[wedge] probe ok|fail ms=". False = off.
# LOCAL_WEDGE_SHED_RAM_PCT — when that probe fails AND memory use is at or
#   above this percent: background brain jobs pause for 10 minutes, a loaded
#   separate vision model is asked to unload once, the probe runs again, and
#   one line tells you why (at most once per 10 minutes). 0 = off.
LOCAL_GENERATE_WARM_TIMEOUT_S = 20.0
LOCAL_WEDGE_PROBE = True
LOCAL_WEDGE_SHED_RAM_PCT = 90.0

# ─── Batched ambient learning (2026-10-12) ─────────────────────────────
# Background learning used to send ~60 separate little requests to the local
# brain a session (a memory extraction per turn of yours, a "is this the TV?"
# check per overheard line, the ambient extractor), and each one made your
# next reply re-read the whole prompt. With this on they are queued and sent
# as ONE request every few minutes, and only while you have been quiet for a
# while (nothing being said, no turn running); if you start talking the batch
# waits for the next quiet moment. Facts you teach it by talking are learned a
# few minutes later instead of at once.
# LEARN_BATCH_ENABLED — False = the old behaviour (each job runs by itself).
# LEARN_BATCH_INTERVAL_S — a queued job waits at least this long before it is
#   sent, so more of them ride together. Float seconds (0 = send at the next
#   quiet moment).
# LEARN_BATCH_QUIET_S — how long you must have been silent (no turn, no
#   reply) before a batch may go out. Float seconds.
# LEARN_BATCH_MAX_JOBS — most jobs in one request (the rest wait for the next).
# Changes apply on the next start.
LEARN_BATCH_ENABLED = True
LEARN_BATCH_INTERVAL_S = 300.0
LEARN_BATCH_QUIET_S = 90.0
LEARN_BATCH_MAX_JOBS = 20

# BG_SKIP_IF_OWNER_SPOKE (v3.0.27, core/bg_delivery.py) — a background brain
# call that ends in something said aloud (a proactive remark, a screen remark,
# a spoken learning-batch job) cannot be stopped once it is out. If you speak
# (or type a command) while it is still running, its line is dropped instead
# of being said over your turn or right after it ("[bg-skip] <caller>: ..." in
# the log). The boot release-notes summary is said only once, so it is held
# until the conversation is quiet instead ("[bg-hold] ..."), never dropped.
# Learning records are still written. False = the v3.0.26 behaviour (the line
# is spoken anyway). Read live.
BG_SKIP_IF_OWNER_SPOKE = True

# LEARN_PREFILTER (v3 W09) — which of YOUR turns are sent to the background
# memory extractor at all. Most turns ("open Chrome", "thanks", "what time is
# it", "pause the music") cannot teach it anything, yet each one used to ride
# the next extraction request, and every request pushes your cached prompt out
# of the one local-model slot (the next reply then re-reads it, +2 to +4 s).
# core/learn_prefilter.py keeps anything that states something about you
# ("I'm ...", "I like ...", "my ... is ...", "remember ...", "call me ...",
# preferences, corrections) and skips commands, thanks, questions to JARVIS and
# one-to-three-word turns. Overheard speech keeps its own gates.
#   'off'    — every turn is queued as before.
#   'shadow' — (default) logs "[learn-prefilter] would skip (<why>)" and
#              changes nothing; measure, then switch to 'on'.
#   'on'     — a skipped turn is never queued for extraction (a batch whose
#              turns were all skipped is not sent).
# Changes apply on the next start.
LEARN_PREFILTER = "shadow"

# When True, every ambient/background one-shot LLM call (memory extraction,
# proactive comments, the ambient extractor — everything routed through
# `_llm_quick`) runs on the LOCAL model ONLY and never touches Claude, so
# ambient learning costs $0. Foreground conversation and user-invoked briefings
# are unaffected. Default False (Claude-first with local fallback) so a
# cloud-only install still learns; set True (Settings GUI / user_settings.json)
# when a local model is available and you want ambient learning to be free.
AMBIENT_LEARNING_FORCE_LOCAL = False

# ─── Per-function model routing ────────────────────────────────────────
# Choose, PER FUNCTION, which brain answers — so e.g. screen vision can run on
# the free local VLM while chat stays on Claude. Each value is one of:
#   "auto"  — Claude when available, local model on failure (the default)
#   "local" — local Ollama model ONLY ($0, never Claude)
#   "cloud" — Claude (today same as auto; reserved for a future no-fallback mode)
# Override individual keys via user_settings.json (partial dicts MERGE over these
# defaults) or the Settings GUI, e.g. {"MODEL_ROUTING": {"vision": "local"}}.
MODEL_ROUTING = {
    "chat":    "auto",    # foreground conversation (_call_llm)
    "vision":  "auto",    # screen / camera vision (ask_vision / ask_vision_multi)
    "ambient": "auto",    # background learning (_llm_quick); AMBIENT_LEARNING_FORCE_LOCAL also forces this local
}


def model_route(function: str) -> str:
    """The configured backend route for a JARVIS function: 'auto' | 'local' |
    'cloud'. Unknown functions default to 'auto'."""
    return MODEL_ROUTING.get(function, "auto")


# ─── Local-first for the Claude-only features (2026-10-02) ─────────────
# Features that build their own Claude call outside the chat path. Screen
# vision needs no key here: MODEL_ROUTING["vision"] = "local" already keeps it
# (and everything that looks through ask_vision) on the local vision model.
# The briefing orchestrator's switch is ORCHESTRATOR_BACKEND (its section).
#
# NOTIFY_SORTER_BACKEND — who classifies a toast no rule matched
#   (skills/notification_triage.py): "local_first" | "claude".
#   "local_first" (default): a one-word classification on the local brain;
#     Claude (CLAUDE_FAST_MODEL) only when the local brain is unavailable or
#     its answer is not one of the four labels — and only where the cloud gate
#     allows (AI_BACKEND claude + a key + chat not routed local), as before.
#   "claude": Claude first, the local brain as the fallback (the order before
#     2026-10-02).
#   On a local-only setup both answer identically: the cloud gate is closed,
#   so only the local brain ever sees the toast.
NOTIFY_SORTER_BACKEND = "local_first"
# NOTIFY_PLAIN_SERVER_SUMMARY (bool, 2026-12-11; skills/notification_triage) -
# live 12-11 14:04:37 a server's job-output mail toast was read aloud word for
# word: its job number, "Terminated", "bash" and a script path. True (default):
# a toast carrying the standard at/cron job-mail wording is spoken as "Sir, the
# server finished a job." (queued as a status line, source
# notification_triage:server, so PROACTIVE_STATUS_IDLE_S applies) - or, when
# its text says terminated / killed / error / failed / a non-zero exit status,
# "Sir, a server job reported a problem; the details are in the log." (a plain
# notification, never held as a status line), and any
# other spoken toast that reads like shell output (an absolute Unix path, a .sh
# script, a leading "bash ") says only who sent it and that the details are in
# the log. The notification log keeps the full text. False: the toast's title
# and body are read as before. Read live.
NOTIFY_PLAIN_SERVER_SUMMARY = True
# BROWSER_AGENT_BACKEND — skills/browser_agent.py: "claude" | "local".
#   "claude" (default): browser tasks are driven by Claude whenever a key is
#     set (unchanged). "local": never send page content to Claude. There is no
#     local browser-driving model, so browser tasks then decline with an
#     honest line instead of running.
BROWSER_AGENT_BACKEND = "claude"
# CREDITS_CHECK_BACKEND — how check_credits (skills/credits_monitor.py) reads
#   the billing-page screenshot: "auto" | "local".
#   "auto" (default): through screen vision, routed by MODEL_ROUTING["vision"]
#     (unchanged). "local": always the local vision model, so the billing page
#     never goes to Claude; needs local vision to be usable
#     (LOCAL_VISION_FALLBACK on, or MODEL_ROUTING["vision"] "local").
CREDITS_CHECK_BACKEND = "auto"


# ─── Ambient passive-learning toggles (skills/ambient_listen.py) ───────
# Settings-GUI / user_settings.json knobs for the passive multimodal
# daemons. These live here (not as literals in bobert_companion.py) so a
# saved override flows through `from core.config import *` to the
# skills/ambient_listen.py autostart and _get_config() reads.
#
# AMBIENT_LISTEN_ENABLED — autostart the mic-only ambient transcription
#   daemon. False by default because it competes with record_speech for
#   the input device (Windows WASAPI rejects two opens on the same mic).
# AMBIENT_SCREEN_ENABLED — SCREEN MEMORY (2026-10-05): a text-only,
#   continuous record of what is on the screen (core/screen_memory.py: window
#   titles, page addresses, page text read through UI Automation / OCR on
#   change). NO AI / vision calls, no stored images, no GPU, <= 1% of one CPU
#   core (self-governed); pauses for games, a locked screen, a busy CPU and
#   "stop watching". Kept 7 days / 200 MB in data/screen_timeline.db.
#   ON by default since 2026-10-12 (the owner asked for it; it is text only,
#   local, skips private / sign-in windows and has a tray / settings /
#   dashboard / voice off switch). Set False to keep it off.
# AMBIENT_SCREEN_VLM_ENABLED — the OLD screen loop (skills/ambient_listen):
#   a vision-model call on every changed minute, on the GPU the brain uses.
#   False; it no longer rides on AMBIENT_SCREEN_ENABLED.
AMBIENT_LISTEN_ENABLED = False
AMBIENT_SCREEN_ENABLED = True
AMBIENT_SCREEN_VLM_ENABLED = False
# AMBIENT_STT_YIELD — the ambient mic and system-audio daemons hold a batch
#   back (instead of transcribing it) while you are speaking to JARVIS, so
#   they never make your own transcription wait behind them; held batches are
#   transcribed and kept, in order, once your sentence is done. False by
#   default. Set via user_settings.json; applies on the next daemon start.
AMBIENT_STT_YIELD = False
# AMBIENT_MAIN_DEDUPE (v3.0.26) — on the record_speech tap path the ambient
#   mic daemon hears the SAME frames as the main loop, and the main loop
#   already decodes every capture (asleep too): the 11-16 overnight session
#   transcribed TV around the clock twice (12,505 kept batches, 881 in one
#   hour while he slept). 'on' (default): a 2.5 s batch mostly inside a
#   main-loop capture is not decoded again; the main loop hands the daemon its
#   own transcript of that capture (same gates, the same transcript log; no
#   wake nudge - the main loop heard it). Audio between captures is decoded
#   as before. 'off' = every batch is decoded, as before. Applies on the
#   next daemon start.
AMBIENT_MAIN_DEDUPE = "on"
# AMBIENT_LEARN_FROM_EVERYONE — overheard speech from a voice that is NOT the
#   enrolled owner (a lecture, a meeting whose people agreed to it) still
#   teaches facts, through the same media / short-fragment / speech-validity /
#   content-judge gates used when voice-ID is unavailable. It never makes
#   JARVIS answer: replies still need the wake word. False by default (only
#   the owner's voice teaches); ignored while LEARN_ONLY_FROM_OWNER is on.
#   Set via user_settings.json; applies on the next start.
AMBIENT_LEARN_FROM_EVERYONE = False

# CHAPPIE_ENABLED — autostart the continuous self-learning daemon
#   (skills/chappie_consciousness.py). False by default because the daemon
#   spends Claude budget (up to DAILY_BUDGET_USD/day) the moment it runs.
#   The skill's recall actions register regardless; only the spending
#   background thread is gated by this flag. Flip via the Settings GUI /
#   user_settings.json to opt in.
CHAPPIE_ENABLED = False

# ─── Screenshot privacy blocklist (vision capture guard) ───────────────
# Case-insensitive substring patterns checked against the FOCUSED window
# title before ANY screen capture for vision (see_screen / ask_vision) or
# a saved screenshot. If the active window's title contains any entry,
# JARVIS refuses the capture instead of sending/saving the screen. Empty
# default = no change (opt-in); add e.g. "1password", "bitwarden",
# "banking" via the Settings GUI / user_settings.json to enforce.
SCREENSHOT_PRIVACY_BLOCKLIST: list = []

# ─── Screen vision: grounded clicks, the vision trace, screen memory ───
# (2026-10-05; core/grounded_click.py, core/vision_trace.py,
# core/screen_memory.py, core/screen_timeline.py)
# VISION_TRACE — the owner-approved record of what JARVIS's eyes were given
#   and answered (images as sent + prompt + answer + outcome), for Claude to
#   debug with. "on" | "text" (no images) | "off". LOCAL ONLY, in the
#   gitignored data/vision_trace/; private / sign-in windows are text-only
#   "skipped: private" entries. A STRING (the LOCAL_KEEP_ALIVE lesson).
VISION_TRACE = "on"
# Retention, rotated out oldest-first by the trace writer itself.
VISION_TRACE_DAYS = 7
VISION_TRACE_MAX_ENTRIES = 300
VISION_TRACE_MAX_MB = 300
# Read windows through Windows UI Automation (link names, titles, rects,
# page addresses) for clicks, "what's on my screen" and screen memory. The
# kill switch: False stops EVERY UI Automation read (core.uia_host).
SCREEN_UIA_ENABLED = True
# ARG_FIXES (v3 W05) - bool. True: grounded_click._clean_desc strips "that/the/
# this", "for me", "on the X monitor" and the "that says," wrapper from a click
# target, and open_on_monitor accepts "secondary/second/other" when exactly two
# monitors exist. False: the old behaviour, unchanged.
ARG_FIXES = True
# UI Automation on NON-browser windows: "off" | "on_demand" (the window in
# front, or the app the owner's words name) | "always". Electron apps may
# switch to screen-reader mode when read.
SCREEN_UIA_NONBROWSER = "on_demand"
# Image-token cap for every image sent to the local vision model (one
# 1024-token ubatch on this build; ceil(w/48) * ceil(h/48)).
VLM_MAX_IMAGE_TOKENS = 960
# The click executor's vision tiers: "box2d" (set-of-mark + gemma box_2d),
# "pixel" (the legacy two-pass X,Y pinned to one monitor) or "off".
VISION_GROUNDING_FORMAT = "box2d"
# How long a click waits for its effect (URL / title / new tab / state).
CLICK_VERIFY_TIMEOUT_S = 2.5
# The built-in "click that X" route (no brain round for a whole request).
CLICK_ROUTE_ENABLED = True
# OCR backend: "auto" (in-process WinRT when its wheels are installed, else
# the PowerShell worker) | "powershell" | "winrt" | "off".
SCREEN_OCR_BACKEND = "auto"
# Screen memory (AMBIENT_SCREEN_ENABLED): tick interval, the CPU % above
# which it pauses, and its own budget in % of ONE core (over it the interval
# doubles; over 3x it pauses five minutes).
SCREEN_MEMORY_INTERVAL_S = 5.0
SCREEN_MEMORY_CPU_PAUSE_PCT = 60.0
SCREEN_MEMORY_MAX_CORE_PCT = 1.0
# SCREEN REMARKS (2026-10-12; core/screen_remarks.py): with screen memory on,
# JARVIS may make ONE short dry-wit remark about the video the owner has just
# started (a "new item" he has watched for SCREEN_REMARKS_DWELL_S), built only
# from the title / text screen memory actually read. Never while either of
# you is speaking, in a call or meeting, in a full-screen game, on a private /
# sign-in / incognito / adult page, in guest or focus mode, during night-quiet
# hours or while "stop watching" is in force. Voice: "stop commenting" /
# "start commenting" / "comment less" / "comment more"; also the tray, the
# Settings window and the web dashboard.
# SCREEN_REMARKS_ENABLED     — the switch (live: read on every check).
# SCREEN_REMARKS_MIN_GAP_S   — at most one remark per this many seconds
#   (900 = 15 min; 300..7200).
# SCREEN_REMARKS_DWELL_S     — how long an item must stay in front first.
# SCREEN_REMARKS_PAGES       — also remark on ordinary web pages / articles
#   (default False: videos only; mail, chat, school and work sites never).
SCREEN_REMARKS_ENABLED = True
SCREEN_REMARKS_MIN_GAP_S = 900
SCREEN_REMARKS_DWELL_S = 25.0
SCREEN_REMARKS_PAGES = False
# The screen timeline's retention.
SCREEN_TIMELINE_DAYS = 7.0
SCREEN_TIMELINE_MAX_MB = 200.0
# A second file the developer notes are appended to (e.g. a synced folder);
# empty = data/notes_for_claude.jsonl only.
NOTES_FOR_CLAUDE_MIRROR = ""

# ─── Spend ceilings (Settings GUI exposes both) ────────────────────────
# DAILY_BUDGET_USD — hard cap on Claude spend per UTC day for the Chappie
#   continuous-learning loop (skills/chappie_consciousness.py). Default
#   1.0 to match that module's prior literal.
# DEEP_AUDIT_BUDGET_USD — default daily ceiling for the background
#   deep-audit diagnostic (core/diagnostic_daemons.py). The env var
#   JARVIS_DEEP_AUDIT_BUDGET_USD still overrides this when set. Default
#   5.0 to match the daemon's prior DEEP_AUDIT_DEFAULT_BUDGET_USD.
DAILY_BUDGET_USD      = 1.0
DEEP_AUDIT_BUDGET_USD = 5.0

# ELECTRICITY_RATE_PER_KWH — what the owner pays per kilowatt-hour, used by
#   the running_costs action (core/running_costs.py) to turn the measured GPU
#   draw + estimated CPU draw x hours running into an electricity ESTIMATE.
#   A float so a user_settings.json override like 0.3 keeps its decimals.
ELECTRICITY_RATE_PER_KWH = 0.14


# ─── Sub-agent orchestrator (core/orchestrator.py) ─────────────────────
# Decompose complex requests into parallel sub-tasks dispatched to
# cheaper workers (Haiku or local Ollama) with restricted tool subsets.
# The planner reads sub-agent specs from skills/sub_agents/*.json and
# emits a JSON plan; workers run in parallel via asyncio.gather; a
# merger Claude call synthesises results into one TTS-ready reply.
#
# WIRED + VALIDATED 2026-05-31: bobert_companion._maybe_orchestrate routes
# standing-briefing requests ("morning briefing", "summarise my day", "system
# status brief", "orchestrate …" — see _ORCHESTRATE_RE) through orchestrate();
# workers fetch REAL data via the sub-agent's first registered read action and
# the LLM only summarises that (no fabrication — a sub-agent with no registered
# action returns empty and is omitted). Sub-agent specs were reconciled to
# JARVIS's real actions: email_reader→email_briefing, news_fetcher→news_briefing,
# weather_scout→weather_briefing, system_inspector→system_pulse. Live-verified
# end-to-end producing a real multi-source brief (real inbox status + current
# news headlines + weather + system). calendar_scanner gracefully omits until a
# calendar skill registers calendar_today/ms_graph_calendar.
#
# ON by default: the trigger is narrow (only standing morning/daily/system
# briefs, never an arbitrary "brief me on X"), so normal turns are untouched;
# each fired brief costs a planner + parallel-worker + merger LLM fan-out.
# Set False (or it's also gateable via JARVIS_ENABLE_ORCHESTRATOR) to disable.
ENABLE_ORCHESTRATOR             = True
# Planner + merger on Claude Sonnet 5.5 at effort low (core.llm_client); the
# per-source workers are tiny summarisers (Claude Haiku 4.5). Not Opus 5.5:
# the brief is spoken, the planner has a 20 s timeout, and Opus 5.5 always
# thinks (~13-22 s to the first answer token). 2026-10-01.
# ORCHESTRATOR_WORKER_MODEL blank = CLAUDE_FAST_MODEL (2026-10-02), so the
# Haiku id lives in one place; set it to pin the workers to another model.
ORCHESTRATOR_PLANNER_MODEL      = "claude-sonnet-5-5"
ORCHESTRATOR_WORKER_MODEL       = ""
ORCHESTRATOR_MERGER_MODEL       = "claude-sonnet-5-5"
# ORCHESTRATOR_BACKEND (2026-10-02) — "claude" | "local".
#   "claude" (default): planner, workers and merger call Claude first and fall
#     back to the local model only when a Claude call fails (unchanged).
#   "local": they never call Claude — every stage takes its existing local
#     path (local Ollama planner / workers / merger, then the raw tool data),
#     so briefing data (inbox senders, news, system state) stays on this PC.
#     Slower: the stages queue on the one local GPU. Only matters where the
#     orchestrator runs at all — on a local-only backend (AI_BACKEND=ollama or
#     chat routed local) there is no fan-out and the normal local turn
#     answers the briefing either way.
ORCHESTRATOR_BACKEND            = "claude"
ORCHESTRATOR_MAX_PARALLEL       = 4
ORCHESTRATOR_WORKER_TIMEOUT_S   = 30.0
ORCHESTRATOR_PLANNER_TIMEOUT_S  = 20.0
ORCHESTRATOR_MERGER_TIMEOUT_S   = 20.0


# ─── Local vision fallback ─────────────────────────────────────────────
# When the cloud Claude vision call fails or the Claude backend is off,
# retry against the local VLM served by the same Ollama instance.
# Local-vision replies are prefixed `[local-vision] `.
#
# 2026-07: the default LOCAL_VISION_MODEL is now the SAME multimodal tag as
# the chat baseline (gemma4:26b-a4b-it-qat handles text + images). When the
# vision model equals the resident chat model, a vision fallback re-uses it
# — no second model is loaded and the historical over-commit can't happen.
# The flag still ships False (2026-06-06 rationale below) so a box whose
# user PINNED a separate VLM (e.g. qwen2.5vl:7b next to a ~21 GB dense chat
# model) can't brick on a transient Claude APIStatusError / network blip:
# the fallback fires on those too, not just explicit local requests. Flip
# True (Settings GUI / user_settings.json) when the vision tag matches the
# chat tag, or when there is VRAM headroom for both models at once.
# Set LOCAL_VISION_MODEL to "off" to disable local vision entirely.
LOCAL_VISION_FALLBACK = False
# Same tag as LOCAL_LLM_MODEL: gemma4:26b-a4b is multimodal, so vision re-uses the
# RESIDENT chat model — no eviction/swap, no over-commit (the chat<->VLM swap
# was wedging llama-server mid-eviction, live outage 2026-07-10 09:13). Kept in
# lockstep with LOCAL_LLM_MODEL so promoting the brain never forks vision onto a
# second VLM. Vision verified on-box with think:false.
LOCAL_VISION_MODEL    = "gemma4:26b-a4b-it-qat"


# ─── Local image generation (skills/image_gen.py) ──────────────────────
# Render text-to-image on the 3090 via ComfyUI's HTTP API or HF
# `diffusers`. Default 'off' so the skill registers cleanly but won't
# allocate ~6 GB of VRAM until flipped on. SDXL-Turbo finishes a
# 1024×1024 image in ~1-2 s on the 3090. Generated images land in
# ./screenshots/JARVIS_generated/ and auto-open in the default viewer.
IMAGE_GEN_BACKEND     = "off"            # 'comfyui' | 'diffusers' | 'off'
IMAGE_GEN_MODEL       = ""               # blank → backend-specific default
IMAGE_GEN_COMFYUI_URL = "http://localhost:8188"
IMAGE_GEN_STEPS       = 4                # SDXL-Turbo's sweet spot


# ─── TTS voice + legacy whisper ────────────────────────────────────────
TTS_VOICE     = "en-GB-RyanNeural"   # British male — closest to JARVIS (Paul Bettany)
WHISPER_MODEL = "base"               # legacy fallback name (tiny|base|small|medium|large)

# TTS_TURN_CONTEXT_TTL_S (v3.0.10, bobert_companion _turn_ctx_fresh): how long
# the owner's last turn still colours the voice of what JARVIS says. Live
# 2026-10-28 22:33:59 his last turn of the night carried a swear word; every
# proactive line until his next turn at 09:52 the next morning (the print-bed
# line, the memory recap, four memory alerts) was voiced brisk_alert (+15 %
# rate, raised pitch, louder) off that stale sentence, and logged
# tone=stressed. Older than this many seconds, his last words, tone, voice
# mood and emotion no longer pick the preset: the line's own intent, the hour
# and neutral do. 0 = the 3.0.9 behaviour (the last turn colours every line
# until the next one). Set via user_settings.json; applies on the next start.
TTS_TURN_CONTEXT_TTL_S = 300


# ─── TTS backend selector ──────────────────────────────────────────────
# synthesise() consults this on every utterance so 'use my voice' /
# 'switch to edge voice' takes effect immediately.
#   'edge'    → Microsoft Edge neural voice (current default, needs network)
#   'pyttsx3' → offline Windows SAPI / espeak (legacy fallback, robotic)
#   'xtts'    → local Coqui XTTS-v2 voice clone via skills/custom_voice.py
#                (~3 GB VRAM on the 3090; needs XTTS_VOICE_SAMPLE pointing
#                at a ~10 s WAV of the voice to clone). Falls back to edge
#                on any load / render error so a missed dep never silences
#                JARVIS.
TTS_BACKEND       = "edge"
XTTS_VOICE_SAMPLE = ""           # absolute path to a ~10 s WAV (mono, 24 kHz)
XTTS_LANGUAGE     = "en"         # ISO-639-1 hint for XTTS-v2

# ─── Per-sentence speech (Kokoro) ──────────────────────────────────────
# When True and TTS_BACKEND is 'kokoro' (voice clone off), a long reply with
# more than one sentence starts playing its first sentence as soon as that
# sentence is rendered, while the rest renders in the background -- instead of
# rendering the whole reply before the first word. Same voice, speed and
# prosody preset for every sentence; an interrupt stops the remaining
# sentences; muted stays silent. Short replies (under ~120 characters), single
# sentences, 'wry' deliveries and every other backend are voiced whole, exactly
# as before. Splitting is conservative (never inside "3.5", "e.g.", "Mr.",
# "2:30 p.m." or an ellipsis) -- see core/sentence_tts.py. Changes apply on
# the next start.
SENTENCE_TTS_ENABLED = True

# ─── Kokoro engine speed (speed plan R4, core/kokoro_tts.py) ───────────
# KOKORO_PERSISTENT_PHONEMIZER: phonemize every line on ONE espeak backend
# built with the engine, instead of kokoro_onnx's stock call, which builds a
# fresh backend per line (~115 ms) and leaves four copies of the espeak-ng dll
# in %TEMP% each time (measured 2026-10-02). With it on, the whole process
# leaves one copy. Phonemizing and rendering are each one-at-a-time; a
# render that cannot start within the Kokoro synth timeout falls back to the
# edge voice. Any error switches back to the stock call for the session.
# KOKORO_RENDER_CACHE: keep finished renders in memory, keyed by a hash of
# model, voice, language, speed and text (the text itself is never stored).
#   'off'    → no cache (today's behaviour)
#   'shadow' → fill the cache and log would-hit / would-miss, serve nothing
#   'on'     → a repeated line plays from the cache instead of re-rendering
# KOKORO_RENDER_CACHE_MB caps the memory (least recently used goes first);
# KOKORO_RENDER_CACHE_PERSIST also keeps renders as .npy files under
# data/tts_cache/ (same cap) so they survive a restart. All OFF until proven.
# Changes apply on the next start.
KOKORO_PERSISTENT_PHONEMIZER = False
KOKORO_RENDER_CACHE          = "off"   # 'off' | 'shadow' | 'on'
KOKORO_RENDER_CACHE_MB       = 64
KOKORO_RENDER_CACHE_PERSIST  = False


# ─── Local voice-cloning backend (Chatterbox) ──────────────────────────
# A SEPARATE, opt-in path from the XTTS backend above: Resemble AI's
# Chatterbox (MIT) clones a voice from a ~5 s consented reference clip and
# renders on the RTX 3090. core.voice_clone.is_available() gates it and it
# ALWAYS falls back to the edge-tts → pyttsx3 → SAPI5 ladder on any failure —
# a missing dep / no-GPU box / unselected profile never silences JARVIS.
#
# ETHICS: only the owner's OWN consented voice or a JARVIS in-character
# (non-celebrity) voice — enrollment requires an explicit consent flag and
# profiles/audio live under a gitignored dir (never committed). See
# core/voice_clone.py's module docstring.
#
# Read live by synthesise() every utterance so a 'switch to my voice' voice
# action / a user_settings.json flip takes effect immediately. Default OFF.
VOICE_CLONE_ENABLED = False      # master switch (OFF by default)
VOICE_CLONE_PROFILE = ""         # active profile name under data/voice_profiles/
# Engine id: "chatterbox" (in-process, below) or "chatterbox_turbo_server"
# (its own process; see the clone voice server block below).
VOICE_CLONE_MODEL   = "chatterbox"
# Torch device for the clone engine. "" = historical default (cuda:0 if present
# else cpu). Set "cuda:1" to run chatterbox on a SECOND, idle GPU so it stops
# eating the primary card's VRAM (frees ~3GB on the 3090 for the LLM). Gated by
# a free-VRAM check in core/voice_clone (degrades to the edge-tts ladder if the
# chosen device lacks room), so a bad value never OOMs. 2026-07-09.
VOICE_CLONE_DEVICE  = ""

# ─── Clone voice SERVER (VOICE_CLONE_MODEL = "chatterbox_turbo_server") ──
# 2026-10-03. The clone model runs in its OWN process and venv (CUDA torch on
# the RTX 3090) and JARVIS talks to it over the loopback
# (core/clone_voice_client.py), so nothing heavy loads inside JARVIS. Used
# when VOICE_CLONE_ENABLED is on, VOICE_CLONE_MODEL is
# "chatterbox_turbo_server" and VOICE_CLONE_PROFILE names a consented profile:
#   * boot: JARVIS reuses a server already answering at VOICE_CLONE_SERVER_URL,
#     else starts VOICE_CLONE_SERVER_CMD detached and waits for it (bounded,
#     off the boot path). If it never comes up: one log line, Kokoro speaks.
#   * each sentence is one POST /tts bounded by VOICE_CLONE_TIMEOUT_S (plus
#     0.03 s per character past 80) -- the budget of a line the listener is
#     waiting for. A sentence rendered ahead while earlier ones still play
#     may take until it is needed, and once a reply speaks in the clone
#     voice, up to its budget past that moment (a pause, not a change of
#     voice; 2026-10-04). A failed or slow line is voiced by Kokoro at once;
#     3 latency-critical misses in a row rest the clone for 5 minutes
#     (doubling each time, up to 30), then it is tried again, and one more
#     miss right after a rest starts the next one. A long first sentence is
#     split at a clause so the first word comes sooner.
#   * the server is used only while its voice prompt is the active consented
#     profile's reference.wav (compared by hash).
#   * per-sentence speech, the processing filler and the R3 pre-render work
#     with it as they do with Kokoro (TTS_BACKEND 'kokoro' is the fallback).
#     Prosody presets: the gain and the wry pause are honoured; rate and pitch
#     are not (the model has no speed or pitch control).
# VOICE_CLONE_SERVER_CMD is a command line (or a JSON array of arguments) and
# is the owner's to set, because it names his own paths. {ref} becomes the
# active profile's reference.wav and {port} the URL's port, e.g.
#   <venv>\Scripts\python.exe -u <dir>\clone_tts_server.py --ref {ref} --port {port}
# Empty = JARVIS never starts a server, but uses one that is already running.
# The server keeps running across a restart, a crash or a blue-green handoff
# (the next boot reuses it); an INTENTIONAL stop (voice / tray shut down, the
# peer stand-down, Ctrl-C) asks it to stop (POST /shutdown), since it holds
# ~3 GB of RAM and VRAM on the 3090 (2026-12-11). Changes apply on the next
# start.
VOICE_CLONE_SERVER_URL = "http://127.0.0.1:8767"
VOICE_CLONE_SERVER_CMD = ""
VOICE_CLONE_TIMEOUT_S  = 2.5
# Voice server first (2026-12-11, the owner: "make the voice server start
# first, then start him"): the launcher runs tools/voice_server_first.py
# BEFORE it spawns JARVIS, and a self-restart whose server is not up does the
# same, so his first words are in the clone voice. This is the longest that
# tool waits for the server to be ready (seconds); JARVIS starts anyway when
# it runs out, and a server still loading is left to finish. 0 = no wait:
# JARVIS starts the server itself, as before. Applies on the next start.
VOICE_SERVER_FIRST_WAIT_S = 90.0
# The clone voice's render cache (core/clone_render_cache.py, 2026-10-05):
# finished takes keyed by the server's voice hash, model, T3 precision,
# sample rate and the exact text, kept in memory (16 MB) and -- with 'shadow'
# or 'on' -- as int16 .npy files under data/clone_cache/ (gitignored) so they
# survive a restart.
#   'off'    → memory only, for this run (the cache as it was before)
#   'shadow' → memory serves; every take is also written to disk and each
#              line logs whether the disk WOULD have served it
#   'on'     → memory, then disk, then the server. A reply whose first
#              sentence is cached starts with that sentence whole (a
#              first line the plan would split anyway is split there).
#              Lines that recur in JARVIS's history are rendered into the
#              cache one at a time while you've been quiet for a minute,
#              each at most once, within VOICE_CLONE_SEED_GPU_S of server
#              time per voice IN TOTAL (the owner approved <= 60 s once,
#              2026-10-04; 0 = no seeding).
# A cached take plays only while the clone voice server is up and speaking
# the selected consented profile's voice; one that would OPEN a reply also
# needs the clone healthy (no miss pending, fast decoder on) and /health
# answering ready from the same server process. A take is kept on disk only
# once /health confirms the server that made it. Takes of a voice whose
# consent is withdrawn, whose reference.wav is replaced, or whose profiles
# folder is deleted are deleted in every mode.
# "Forget that line" drops the takes of the reply you just heard.
# VOICE_CLONE_CACHE_MB caps the folder (least recently used goes first).
# Rollback: 'shadow' (writes, never serves or seeds) or 'off' (the files
# stay on disk, unused; delete data/clone_cache/ by hand if wanted).
# Changes apply on the next start.
VOICE_CLONE_CACHE      = "on"    # 'off' | 'shadow' | 'on'
VOICE_CLONE_CACHE_MB   = 64
VOICE_CLONE_SEED_GPU_S = 60.0

# CPU priority (core/process_priority.py, 2026-12-11). JARVIS raises itself
# to ABOVE NORMAL at boot, and the clone voice server (plus its venv
# launcher) when it is spawned or reused, so a build or a test run cannot
# starve the voice past its deadline (live: three missed clone deadlines, then
# five minutes of Kokoro). Only by PID, only upward. False = leave both at
# whatever Windows gave them.
PROCESS_ABOVE_NORMAL = True


# ─── Voice pipeline selector ───────────────────────────────────────────
# Picks which speech loop drives the main UX.
#   'turn_based' → record_speech() → transcribe() → synthesise() → play
#                  (default; historical pipeline). Latency ~3-5 s.
#   'realtime'   → core.realtime_voice.RealtimeVoicePipeline streams
#                  partial transcripts in and synthesised audio out with
#                  single-queue barge-in. Drops perceived latency to
#                  <500 ms but requires the optional RealtimeSTT +
#                  RealtimeTTS deps. Falls back to 'turn_based' when
#                  those deps are missing — see is_available().
#
# Read in the hot path by core/voice_pipeline.realtime_enabled(); the monolith
# branches on it and ALWAYS falls back to turn_based on any error so an
# uninstalled optional dep never breaks the default loop. Override per-machine
# with the JARVIS_VOICE_MODE env var (it wins over this constant — see
# voice_pipeline._cfg).
VOICE_MODE = "turn_based"

# ─── Neural wake-word in standby (experimental) ────────────────────────
# When True, bobert_companion._handle_sleep_standby uses the neural detector in
# core/wake_word.py (openWakeWord / Porcupine) to spot the wake phrase in the
# captured audio buffer INSTEAD of running a full Whisper transcription of every
# overheard utterance just to substring-match WAKE_PHRASES. Default False keeps
# the historical Whisper-substring standby path byte-for-byte. On ANY detector
# error the monolith falls back to that Whisper path for the rest of the
# session. Read in the hot path by core/voice_pipeline.wake_word_autostart_-
# enabled(); override with the JARVIS_WAKE_WORD_AUTOSTART env var.
#
# NOTE: this is INDEPENDENT of skills/wake_listener.py's own WAKE_WORD_AUTOSTART
# constant, which governs that skill's separate always-on background detector
# (the one that nudges a sleeping main loop awake via proactive_announce). This
# flag only swaps the in-loop standby transcription strategy.
WAKE_WORD_AUTOSTART = False

# Alexa-style wake-word mode: when True, JARVIS BOOTS into wake-word standby —
# silent until you say "JARVIS", then it answers one turn and (in ambient mode)
# returns to standby — instead of always-listening. Seeds the sleep/standby
# latches at startup (a persisted crash-survival sleep state still wins). Pairs
# well with WAKE_WORD_AUTOSTART=True (neural detection vs Whisper-on-noise).
# Env override JARVIS_START_IN_STANDBY.
START_IN_STANDBY = False

# When True (default), JARVIS ignores spoken commands while music is playing -
# media the PC itself is playing (the Windows media session: Spotify, Apple
# Music, Chrome...) or SUSTAINED room music heard through the mic - UNLESS they
# start with the wake word "JARVIS", so it doesn't reply to song lyrics it
# overhears. Set False if it keeps cutting YOU off while your own music plays;
# you can then talk to it normally over the music. (Covers both since
# 2026-10-01; the media-session check used to ignore this switch.)
AMBIENT_MUSIC_REFUSE_WAKE = True

# Manual "wake-word mode" (Alexa-style): when True, JARVIS ignores EVERY spoken
# command that doesn't start with the wake word "JARVIS" — one utterance, one
# command. Off by default; the user flips it on by voice (e.g. for an external
# TV the OS media session can't see). _apply_user_settings() overrides this from
# user_settings.json, and the voice action toggles it live at runtime.
REQUIRE_WAKE_MODE = False

# Guest mode (2026-10-02): visitors are in the room. JARVIS answers every turn
# as usual but writes NOTHING to long-term memory -- no learned facts,
# projects, topics, episodes, session summaries or voice-command log entries
# -- until it is turned off. Off by default; flipped by voice ("guest mode
# on", "we have guests", "the guests have left") or the web dashboard, and
# the flip is saved here through user_settings.json like REQUIRE_WAKE_MODE,
# so it stays on across restarts until turned off. The live flag is
# core/guest_mode.py, seeded from this at boot (bobert_companion
# _guest_mode_boot).
GUEST_MODE = False

# Follow-up window for wake-word mode, in seconds. After the user addresses
# JARVIS by its wake word, follow-ups inside this window need no wake word, and
# each admitted one extends it. 0 (default) = strict wake-word mode, unchanged.
# Ported 2026-09-28 from the Dell edge node, which ran it at 45. CAUTION: every
# admitted utterance extends the window, so in a noisy room (the reason to use
# wake-word mode at all) steady crosstalk such as a TV can hold it open; see
# core/followup_window.py. Set via user_settings.json.
FOLLOWUP_WINDOW_S = 0.0
# FOLLOWUP_MEDIA_NO_EXTEND (3.0.6) - a no-wake-word follow-up heard while the
# PC plays audio, whose voice the media gate could not confirm as yours
# ("unsure", or dropped as not yours), still runs but does NOT extend the
# follow-up window (live 2026-10-28 17:28: a video's narration was admitted
# inside a window that a line over the same video had extended). Default True:
# your own follow-up over media still runs; at worst the window closes on its
# original deadline and the next line needs "Jarvis". False = the old
# behaviour (every admitted line extends). Wake-word turns are unchanged.
FOLLOWUP_MEDIA_NO_EXTEND = True
# FOLLOWUP_UNSURE_NO_EXTEND (3.0.7) - the same, with or without PC audio: a
# no-wake-word follow-up extends the window only when its voice matched an
# enrolled speaker (or nobody is enrolled), and a line the window admitted
# that was then dropped unanswered (noise, filter) never extends it. Live
# 2026-10-28 19:08-19:12 room speech at 0.61-0.67 held the window open with
# the PC muted. Your own follow-up still runs; the window just closes on its
# deadline and the next line needs "Jarvis". False = the 3.0.6 behaviour.
FOLLOWUP_UNSURE_NO_EXTEND = True
# FOLLOWUP_UNSURE_COMMANDS_ONLY (3.0.7) - with the above on, a follow-up in an
# unconfirmed voice that is neither a command nor a question to JARVIS
# (an imperative first, a "?", a wh-word, "I need you to", the name, a media
# control) is dropped silently, unless JARVIS just asked a question or a
# prompt waits for your answer. False = such lines are answered as before.
FOLLOWUP_UNSURE_COMMANDS_ONLY = True
# FOLLOWUP_WINDOW_FROM_REPLY_END (3.0.26) - the follow-up window runs
# FOLLOWUP_WINDOW_S from the END of JARVIS's reply, not from the moment you
# stopped talking (the wake gate, before the brain and the reply). Live
# 11-16..11-17 the median voice turn ended 9.8 s after you stopped, so a 20 s
# window often had 12 s or less left, and 5 of 55 had closed before JARVIS
# finished speaking. Only a turn that opened the window (the wake word) or
# extended it with a confirmed voice re-arms it; an extension the rules above
# took back never does. Logs "[follow-up] window re-armed after the reply".
# Nothing changes while FOLLOWUP_WINDOW_S is 0. False = the old clock.
FOLLOWUP_WINDOW_FROM_REPLY_END = True

# Owner speech vocabulary (core/stt_vocab.py). STT_HOTWORDS: comma-separated names
# Whisper should expect (faster-whisper "hotwords"). STT_REPLACEMENTS: phrases Whisper
# keeps mishearing -> what was said ({"a cello": "Zorblat"}), whole words, every
# transcript. SITE_SHORTCUTS: {"name": "https://..."} so "open <name>" (also on a
# monitor) opens that page. Set in user_settings.json; empty by default except
# STT_REPLACEMENTS' built-in name fixes below (2026-11-17).
# STT_HOTWORDS also applies LIVE: an edit to user_settings.json after start reaches
# the next transcription (core/stt_vocab.live_hotwords); the other two need a restart.
STT_HOTWORDS = ""
# 2026-11-17 built-in entries (both engines; user_settings.json MERGES into this
# dict, so the owner's own entries are kept, and private names live only there):
# live 11-16 23:57:51 "how's the Yetsi pace doing?" (the Etsy page) ->
# project_status.
# v3.0.26: live 11-16 02:02:35 "turn off lakework mode" (wake-word mode) - the
# brain guessed, claimed "I've disabled wake-word listening" and ran nothing.
# "lakework" / "lakeword" are no English words; the two-word forms only before
# "mode", so "lake work" on its own is left alone.
# v3.0.26: "holo HUD" (his name for the hologram window, holo_mode_on) as
# Parakeet heard it on 11-17 - 16:53:44 "a hollow hood", 16:53:58 "hologram hot
# hood", 16:11:01 "holographic hug", 17:12:41 / 17:12:54 "hollow hood / hud" -
# every one failed. WHOLE PHRASES only: the word "hollow" (or "hot", "hood")
# on its own is never rewritten, so "Hollow Knight" and "a hollow log" stay.
# A user_settings.json entry mapping a phrase to itself turns one off.
STT_REPLACEMENTS: dict = {
    "yetsi": "Etsy", "yetsy": "Etsy", "etsey": "Etsy",
    "yetsi pace": "Etsy page", "yetsy pace": "Etsy page",
    "lakework": "wake word", "lakeword": "wake word",
    "lake work mode": "wake word mode", "lake word mode": "wake word mode",
    "hollow hood": "holo HUD", "hollow hud": "holo HUD",
    "hollow hug": "holo HUD", "hollow h u d": "holo HUD",
    "holo hood": "holo HUD", "holo hug": "holo HUD",
    "hologram hot hood": "hologram HUD", "hologram hood": "hologram HUD",
    "holographic hug": "holographic HUD", "holographic hood": "holographic HUD",
}
SITE_SHORTCUTS: dict = {}

# Owner-only learning (core/learn_gate.py). When True, JARVIS learns facts,
# topics and projects only from turns that were clearly the owner's: typed,
# led by the wake word (or right after a standby wake), matched to the
# owner's enrolled voiceprint, or a follow-up within LEARN_FOLLOWUP_S of one
# of those. A voice that scores below LEARN_VOICE_REJECT_BELOW against the
# enrolled voiceprint never teaches -- a MATCHED one too, the owner's own
# voice included (2026-10-01), so keep it under the owner's usual match
# score (voice_id names a speaker from 0.72). Overheard speech teaches only
# with a matched voiceprint, and the background ambient extractor stops. Off by
# default: without an enrolled voiceprint or the wake word, almost nothing
# would teach. Set via user_settings.json; applies on the next start.
LEARN_ONLY_FROM_OWNER = False
LEARN_FOLLOWUP_S = 90.0
LEARN_VOICE_REJECT_BELOW = 0.60

# Media gate (core/media_gate.py, 2026-10-01). Live 22:28:50 an Instagram reel
# playing on this PC said "Jarvis, find me a restaurant ... build a website" and
# JARVIS ran it. While another app on the PC is producing sound (an active
# playback session's peak meter at or above MEDIA_VOICE_GATE_PEAK, 0..1; the OS
# media session's "playing" when the meter can't be read), a mic turn whose
# voice scores below MEDIA_VOICE_GATE_REJECT_BELOW against the enrolled owner
# voiceprint is dropped ("[media-gate] PC audio playing and not the owner's
# voice"). The reel scored 0.43. The owner's own commands OVER media scored
# 0.48-0.52 on the same buffer (21:43:17, 22:59:47, 13:57:08 - 2026-10-02
# review repair), so the floor is 0.45, a short media control ("pause", "next
# song", "turn it down") always runs, a long capture is scored again on its
# leading speech, and a dropped "Jarvis, ..." gets one short spoken cue.
# Nobody enrolled / voice-ID unavailable -> allowed and logged. Typed turns, a
# stop word and guest mode always pass. Set via user_settings.json (Settings,
# Hearing); applies on the next start.
MEDIA_VOICE_GATE_ENABLED = True
MEDIA_VOICE_GATE_PEAK = 0.01
MEDIA_VOICE_GATE_REJECT_BELOW = 0.45

# Room-TV gate (2026-10-19, owner: "stop answering the TV"). Live 12:53 a video
# on the ROOM TV said "Jarvis, you worry too much..." and was answered: the TV
# is not PC audio, so the media gate above never looked, and its voice scored
# 0.53 - above that gate's 0.45 floor. What set it apart: the camera's TV
# detector saw the TV on AND the capture ran the full MAX_RECORDING_SECS of
# nonstop sound (a command ends when he stops talking). With both, a turn is
# dropped (with the media gate's spoken cue) unless the whole capture or its
# leading speech scores at least ROOM_TV_GATE_REJECT_BELOW against an enrolled
# voice (his own voice close to the mic scores ~0.65). Stop words, guest mode
# and typed turns always pass.
ROOM_TV_GATE_ENABLED = True
ROOM_TV_GATE_REJECT_BELOW = 0.60

# Known-device speech filter (core/device_speech_filter.py). When True, an
# utterance that matches a line a known device speaks (phrase lists in the
# gitignored data/device_phrases/*.json) is ignored before the wake gate, the
# LLM and any learning, and can never wake JARVIS. A stop word always gets
# through. No phrase files = no filtering. Set via user_settings.json; applies
# on the next start.
DEVICE_SPEECH_FILTER_ENABLED = True

# Self-echo filter (core/self_echo.py): JARVIS never answers his own voice.
# A mic transcript captured while one of his own lines was playing (a line
# spoken from another thread — tray, timer, background announcement — while
# the main loop was listening), or whose speech began within SELF_ECHO_TAIL_S
# seconds after such a line ended, is ignored; so is a transcript that matches
# a line he spoke in the last SELF_ECHO_WINDOW_S seconds. A stop word always
# gets through, and so does the wake word unless his own line said it. Typed
# commands are never checked. Set via user_settings.json; applies on the next
# start.
SELF_ECHO_FILTER_ENABLED = True
SELF_ECHO_WINDOW_S       = 20.0
SELF_ECHO_TAIL_S         = 0.8

# Presence hold for queued proactive speech (core/owner_presence.py). Live
# 2026-10-01 the wellness nudge, the credits nag and a GPU pulse were spoken
# into an empty room (he left at 18:27), and a wellness nudge talked over
# people mid-conversation (21:16). The speech-queue drain now holds every line
# except his own reminders (timer / schedule / promise) and the guard alert
# while he is away or the room is talking. "Here" = an owner MIC turn within
# OWNER_PRESENT_VOICE_WINDOW_S, a sustained face within
# OWNER_PRESENT_FACE_WINDOW_S, or PHYSICAL keyboard / mouse input (injected
# input never counts) within OWNER_PRESENT_INPUT_WINDOW_S. Non-wake speech
# captured within ROOM_TALK_HOLD_S holds the queue too. When he is back, a
# held status line older than PRESENCE_STALE_STATUS_S is folded into one short
# "While you were away" recap instead of being read out on its own.
# PRESENCE_HOLD_ENABLED False = the drain speaks everything at once, as
# before. Set via user_settings.json; applies on the next start.
PRESENCE_HOLD_ENABLED        = True
OWNER_PRESENT_VOICE_WINDOW_S = 600
OWNER_PRESENT_FACE_WINDOW_S  = 120
OWNER_PRESENT_INPUT_WINDOW_S = 300
# The input watcher's polling fallback (the low-level hook is off by default,
# AIR_MOUSE_LL_HOOK_ENABLED) counts injected input - an automation driving the
# PC - like his. Polled input is presence only when his voice or a face was
# seen within this many seconds (2026-10-02).
OWNER_PRESENT_POLLED_INPUT_BACKUP_S = 900
ROOM_TALK_HOLD_S             = 45
PRESENCE_STALE_STATUS_S      = 600

# Media hold for queued proactive speech (v3.0.10, bobert_companion
# _presence_hold_reason / _media_hold_signal). Live 2026-10-29 18:45-18:53 he
# watched a movie in Chrome: the room-talk hold lapsed and a queued "you
# typically check Claude around now" offer was spoken over the film at
# 18:48:33; at 10:21:53 a credits alert and at 15:24:37 a memory alert were
# spoken over playing media too. The presence hold knew only "gaming", "room
# talk" and "owner away".
# MEDIA_HOLD_ENABLED True (default): while a VIDEO plays - the Windows media
#   session reports a browser or video player playing that is not his music
#   (the Apple Music web player, the Apple Music / Spotify / iTunes apps), or
#   the camera TV detector sees the TV on - the drain holds the queue as it
#   does for room talk: his own reminders, the guard alert and urgent lines
#   still speak; everything else waits, and a status line that waited longer
#   than PRESENCE_STALE_STATUS_S comes out folded into the one-line "Earlier,
#   sir" recap. His own music never holds the queue.
# MEDIA_HOLD_LINGER_S: a signal seen this many seconds ago still holds (the
#   camera detector flips ON / OFF every few seconds during a film).
# MEDIA_HOLD_MAX_S: a hold longer than this releases, so a show that runs for
#   hours cannot hold the queue for ever; it re-arms once the media stops.
#   (v3.0.10 review: a signal after a gap of more than the linger with no
#   check - the queue was empty, or he was away - starts a new hold, so the
#   cap is per backlog, not once a day.)
# False = the 3.0.9 hold exactly (no media reason). Set via
# user_settings.json; applies on the next start.
# Known gap: music played in a browser tab on YouTube ("play X on YouTube")
#   publishes no album, so it reads as a video and holds the queue.
MEDIA_HOLD_ENABLED  = True
MEDIA_HOLD_LINGER_S = 30
MEDIA_HOLD_MAX_S    = 1800
# v3.0.10 review of the media hold (live log 2026-10-28/29):
# MEDIA_HOLD_TV_NEEDS_REGION True (default): the camera TV detector counts
#   only once a TV rectangle is calibrated (data/tv_region.json). There is
#   none live, so it watched the whole webcam view and turned ON 123 times
#   in a day while he worked at the desk (12:12-12:20, 14:18-14:37) - about
#   163 minutes of false "media playing". False: it counts uncalibrated too.
# MEDIA_HOLD_PASS_ASKED True (default): a result he asked for (a background
#   browser answer: it carries history_text) speaks through the media hold
#   as in 3.0.9, instead of waiting up to 30 min and coming out as a recap
#   fragment. False: it waits like any status line.
# MEDIA_HOLD_ALBUM_IS_MUSIC True (default): a session that publishes an
#   artist AND an album is music in any player (Groove / Amazon Music read
#   as "Media Player", VLC, TIDAL), not only the Apple Music / Spotify /
#   iTunes apps. False: only those apps and the web player are music.
# MEDIA_HOLD_SIGNAL_CACHE_S: the video signal (a media-session read plus a
#   window scan) is re-read at most this often while a line is held; it was
#   read on every drain pass. 0 = every pass.
MEDIA_HOLD_TV_NEEDS_REGION = True
MEDIA_HOLD_PASS_ASKED      = True
MEDIA_HOLD_ALBUM_IS_MUSIC  = True
MEDIA_HOLD_SIGNAL_CACHE_S  = 5

# PENDING_SOURCE_POLICY (bool, v3.0.11; core/pending_policy) - live 2026-11-05
# 10:54:24-10:55:06: the queue survives a restart and nothing limited how old a
# queued line could be, so the evening briefing and recap of 2026-10-29 22:30, a
# clap "You rang, sir?" and a mic-change line waited seven days on disk and were
# spoken in the morning, with a week-old forecast and headlines. True: one table
# (core/pending_policy.QUEUE_RULES) says per kind of line how old it may be and
# whether it may go into the "While you were away" recap: a clap acknowledgement
# 10 s, a mic change 5 min, a RAM alert 3 min (none of them ever folded; live
# 12:55:14 and 14:44:19 for RAM), a briefing or digest 6 h (never cut to a
# fragment), a weather line 2 h, a "mic is silent / down" alert 5 min and the
# ambient listener's "Yes, listening, sir." 1 min (2026-11-17, live 11-16
# 23:50:09: a 6 PM forecast and two false mic lines in the night's recap),
# anything else 24 h; "Good evening" is not spoken between 04:00 and
# 17:00 unless it was queued in the last 2 minutes (he asked for it). His own
# timers, schedules, promises, the guard alert and urgent lines are untouched.
# False: every queued line waits as long as it takes, as before. Applies on the
# next start.
PENDING_SOURCE_POLICY = True
# PENDING_GREETING_FIRST (bool, v3.0.11; core/pending_policy.greeting_first) -
# live 2026-11-05: "Good morning, sir." queued 10:54:24 was spoken at 10:55:11,
# last, behind the recap, because the queue is first in, first out. True: a
# queued greeting goes ahead of everything but his own reminders and urgent
# lines. False: strict queue order. Applies on the next start.
PENDING_GREETING_FIRST = True
# PENDING_DEFER_GAP_S (seconds, 2026-11-17; bobert_companion._speak_pending) -
# live 11-16 23:50:09 "[pending] drain budget (25s) reached - deferring 2" and
# the next pass ran in the same second: the per-pass budget meant to let him
# get a word in never did (a new queued line ended the idle listen at once).
# After a budget deferral, the rest of the queue waits this long, or until his
# next turn, whichever is first; his own timers, schedules, promises, the guard
# alert and urgent lines still speak. 0 = the next pass speaks it at once, as
# before. Applies on the next start.
PENDING_DEFER_GAP_S = 20
# PROACTIVE_STATUS_IDLE_S (seconds, 2026-12-11; bobert_companion._speak_pending
# and skills/system_pulse) - live 12-11 13:37:40 a "network / CPU / memory /
# windows" pulse rundown was spoken 10 s after a weather answer, and the next
# ask waited behind it; 13:39:45 a RAM alert followed straight after a turn,
# both inside a "stressed" quiet window. An unprompted status line (the system
# pulse, the RAM alert, a non-critical server line, a server job summary) is
# said only once his last turn (voice or typed) is at least this many seconds
# old and no stressed window is open; otherwise it is dropped (a figure that
# waited is stale) and "what did I miss" can still name it. The pulse and the
# CPU / RAM monitor HOLD their alerts while this applies (nothing queued, no
# cooldown spent) and say them once he is idle; a nearly full C drive, a failed
# print and RAM at RAM_REALERT_CRITICAL_PCT or over are never held (queued
# urgent). Asking for a status always answers. The server's offline / on-
# battery / disk-error / disabled-disk lines are not held. 0 = speak them right
# away, as before. Applies on the next start.
PROACTIVE_STATUS_IDLE_S = 1200.0

# ARRIVAL_NEWS_WAIT_FOR_BRAIN (bool, v3.0.11; skills/daily_briefing/arrival_v2) -
# live 2026-11-05: the arrival's news section timed out at 10:54:24 under its 8 s
# limit, the brain's boot warm-up finished at 10:54:26 and the three headline
# summaries then ran for nothing. True: while the warm-up is still running the
# news section gets up to ARRIVAL_NEWS_WARMUP_TIMEOUT_S from the start of the
# gathering (the hard cap; every other section keeps its 8 s). False: 8 s always.
ARRIVAL_NEWS_WAIT_FOR_BRAIN = True
ARRIVAL_NEWS_WARMUP_TIMEOUT_S = 45.0
# ARRIVAL_NEWS_WINDOW_AFTER_WARMUP (bool, v3.0.11; arrival_v2._await_news) - same
# boot: the gathering began about 10:54:16, the warm-up ended 10:54:26 and the
# last headline summary landed 10:54:44, 28 s in and 18 s after the warm-up ended,
# so a flat 25 s from the start would still have dropped it. True: once the
# warm-up ends the news gets ARRIVAL_NEWS_AFTER_WARMUP_S from that moment, never
# past the hard cap above, so the arrival is not held longer than the summaries
# need. False: the news may use the whole hard cap.
ARRIVAL_NEWS_WINDOW_AFTER_WARMUP = True
ARRIVAL_NEWS_AFTER_WARMUP_S = 25.0
# ARRIVAL_SAY_WHAT_FAILED (bool, v3.0.11; arrival_v2._compose_briefing) - same
# moment: "Nothing of note overnight." was said although a section had been
# dropped, not found empty. True: when nothing can be said and a section timed
# out or crashed, the line says which ("I couldn't get the news just now.").
# False: "Nothing of note overnight." as before.
ARRIVAL_SAY_WHAT_FAILED = True

# Arrival spacing (v3.0.10, core/arrival_quiet.py). Live 2026-10-29 07:21-07:23
# he walked in to a "while you were away" recap, the morning briefing, a
# pattern offer and a stretch nudge inside 90 s; the nudge ("You've been on
# this for a while, sir") counted the 65 minutes the screen sat unattended.
# ARRIVAL_QUIET_MINUTES: after the arrival briefing is queued, the screen-watch
#   stretch nudge and the anticipation engine's offers wait this many minutes.
#   0 = the 3.0.9 behaviour (no quiet period).
# SCREEN_WATCH_RESET_ON_AWAY True (default): the stretch nudge's stare timer
#   restarts on every poll while JARVIS is asleep / in standby or the face
#   tracker sees him away, and the nudge stays quiet when his last keyboard /
#   mouse input is older than the stare itself (nothing shows he was there).
#   False = the 3.0.9 stare timer exactly.
# Set via user_settings.json; read live.
ARRIVAL_QUIET_MINUTES     = 10
SCREEN_WATCH_RESET_ON_AWAY = True
# ARRIVAL_QUIET_ALL_MOMENTS True (default, v3.0.10 review): the quiet period
#   also covers the other moment-lines (wellness, posture, banter, greet,
#   night owl, screen remarks: proactive_announce does not queue them; the
#   skill may try again later) and the idle proactive remark
#   (should_be_proactive). Urgent lines are never held. False: only the
#   stretch nudge and the anticipation offers wait. Applies on the next start.
ARRIVAL_QUIET_ALL_MOMENTS = True
# ARRIVAL_PASS_HOLDS_S (seconds, 2026-11-17; skills/daily_briefing/arrival_v2,
#   core/owner_presence.SUMMONED_RULES) - live 11-17 06:35:30 the presence-
#   triggered morning briefing was queued as his face appeared and held behind
#   his video ("media playing") and the room talk it made while he got ready;
#   at 06:53 the face had been gone 5 min ("owner away"), and it was dropped
#   unheard at 16:02:41 after 34,031 s. For this long after it is queued, the
#   arrival briefing passes the ROOM-TALK and MEDIA holds while he is present
#   (presence_verdict: his voice, a face or physical input). Never "owner
#   away", "gaming" or a speech hold. A briefing dropped unheard no longer
#   counts the morning as briefed, and his "did anything happen while I was
#   away" names it. 0 = it waits for a clear room, as before. Applies on the
#   next start.
ARRIVAL_PASS_HOLDS_S = 600

# Device dialogues (core/dialogue.py): a skill that owns a talking device can
# run a short scripted back-and-forth between JARVIS and it through the
# skill_utils "dialogue_session" / "speak_line" / "listen_for_stop" hooks.
#   DIALOGUE_ENABLED     False refuses every dialogue ("disabled").
#   DIALOGUE_MAX_S       hard cap on one dialogue's length, seconds.
#   DIALOGUE_STOP_LISTEN False = no stop-listen capture after device lines
#                        (the tray, the wake word and the device still stop).
#   DIALOGUE_BEAT_S      pause after each device line: comic timing, and the
#                        window in which the owner's "stop" is heard.
#   DIALOGUE_LOST_HOLD_S how long proactive speech and non-wake mic turns are
#                        held after a dialogue ends because the device went
#                        away (the owner is probably talking to the device).
#                        Read by the monolith's _dialogue_session at each
#                        dialogue's end (0 = no hold, capped at 120).
# Set via user_settings.json; applies on the next start.
DIALOGUE_ENABLED = True
DIALOGUE_MAX_S = 40
DIALOGUE_STOP_LISTEN = True
DIALOGUE_BEAT_S = 0.6
DIALOGUE_LOST_HOLD_S = 12.0

# Skill utterance routes (bobert_companion._UTTERANCE_ROUTES): a skill can
# claim an exact request ("talk to the <device> about pizza") BEFORE the LLM,
# so the action runs instead of the model answering with chat. False sends
# every request to the LLM again. Set via user_settings.json; applies on the
# next start.
SKILL_ROUTES_ENABLED = True

# Noise heard as speech (core/speech_filter.hallucination_verdict, R10). When
# True, a mic transcript that is ONLY a classic Whisper hallucination ("Bye.",
# "Thank you.", "You", "Thanks for watching") is ignored as noise — logged
# "[noise] ignored", never the text — when Whisper's own confidence is poor,
# the capture was barely above the VAD threshold, or the owner has not spoken
# for a while and it is not an answer to something JARVIS just asked. A real
# short reply ("thank you" right after JARVIS answered, "bye" ending a
# conversation) is kept. Typed commands are never checked. Thresholds:
# SPEECH_FILTER_OVERRIDES (NOISE_*). Set via user_settings.json; applies on
# the next start.
NOISE_FILTER_ENABLED = True


# ─── Whisper STT (faster-whisper preferred, GPU when present) ──────────
# `WHISPER_DEVICE = 'auto'` lets ctranslate2 + torch decide; 'cuda'
# forces GPU 0; 'cuda:N' pins STT to a specific GPU (e.g. 'cuda:1' to run
# Whisper on a second card and keep the primary free for the LLM/voice);
# 'cpu' forces the legacy path. large-v3-turbo on the 3090 runs ~15× real-time
# at near-identical accuracy to large-v3. 'listen' = the listen card
# (LISTEN_GPU below). bobert_companion numbers GPUs by PCI bus
# (CUDA_DEVICE_ORDER=PCI_BUS_ID, NVML's order). An index is NOT an identity: a
# card added on a LOWER bus number than the 1650 (bus 8 here — any CPU-attached
# slot) takes 'cuda:1' and the 1650 becomes 'cuda:2'. To keep a model on the
# 1650 whatever is added, use 'listen' with LISTEN_GPU = its UUID or '1650'.
WHISPER_DEVICE      = "auto"            # "auto" | "cuda" | "cuda:N" | "cpu" | "listen"
WHISPER_MODEL_CUDA  = "large-v3-turbo"  # ~1.5 GB VRAM (the ~3.1 GB figure is the non-turbo large-v3), 8x faster
WHISPER_MODEL_CPU   = "small"           # CPU-friendly default when no GPU

# Speed plan R11 - decode knobs for the owner's turns (faster-whisper path).
# no_speech_prob is always 0.0 here, so faster-whisper's silence exit never
# fires and a low-logprob decode walks all six temperatures: the 4-10 s tails.
# WHISPER_TEMPERATURES None = faster-whisper's own ladder (unchanged); e.g.
# [0.0, 0.2, 0.4] caps it. WHISPER_BEAM_SIZE 1-10 (5 = unchanged). A bad value
# falls back to the default. The bounded no-VAD retry keeps beam 1 / temp 0.
WHISPER_TEMPERATURES = None
WHISPER_BEAM_SIZE    = 5


# ─── Parakeet STT on the CPU (speed plan R6, core/stt_parakeet.py) ─────
# STT_ENGINE: which engine decodes YOUR spoken commands (the owner's captures
#   only; ambient listening and in-turn captures always use Whisper, which
#   stays loaded as the fallback).
#   'whisper'  → today's behaviour
#   'parakeet' → NVIDIA Parakeet TDT 0.6B v2 (int8 ONNX, CPU only): roughly
#                0.15-0.3 s per command instead of ~1.7 s. It ignores
#                STT_HOTWORDS; a transcript that comes back empty, or that
#                the wake-word gates would drop for want of "JARVIS"
#                (wake-word mode, music, the post-dialogue hold, standby or
#                sleep) while the owner started talking at once, is decoded
#                again by Whisper.
#                Any error switches back to Whisper for the session.
#   The JARVIS_STT_ENGINE environment variable overrides this setting.
# STT_SHADOW: '' (off) | 'parakeet' → Whisper keeps transcribing; Parakeet
#   re-decodes each command (and each standby wake check) afterwards, while
#   JARVIS is idle, and the speech gates' verdicts on both go to the
#   gitignored data/stt_ab.jsonl. The words are written there only — never
#   to the log — and only for a line JARVIS would act on (a line no gate
#   would pass keeps its numbers, never its words); nothing is recorded
#   while the mic is muted; audio is never saved. Use it to compare the two
#   before switching.
# PARAKEET_MODEL_DIR: the downloaded model folder. PARAKEET_THREADS: CPU
#   threads for one decode. PARAKEET_CONF_ANCHORS: [[parakeet token
#   log-probability mean, Whisper-scale avg_logprob], ...] — how Parakeet's
#   confidence is mapped onto the scale the speech filter's thresholds use
#   (empty = the built-in calibration). STT_REPLACEMENTS_PARAKEET: like
#   STT_REPLACEMENTS ({"misheard": "meant"}), applied after it, to Parakeet's
#   transcripts only. All OFF by default; changes apply on the next start.
STT_ENGINE                 = "whisper"   # 'whisper' | 'parakeet'
# STT_RESCUE_NO_WAKE (2026-11-12): when Parakeet's text has no wake word and
# the wake gates would drop the line, Whisper used to decode the clip again in
# case "Jarvis" was misheard. Measured since v3.0.11: 88 % of all decodes were
# rescued this way, each costing 2-3 s before listening resumed, and 0 of 671
# produced a line the gates would admit.
#   'hint'   (default) only when a word of Parakeet's line sounds like the
#            name ("Jervis", "Travis", "Jerry", "Gary", "Jersey")
#   'always' the old behaviour      'off' never
STT_RESCUE_NO_WAKE         = "hint"
# STT_RESCUE_EMPTY (v3.0.26): when Parakeet hears NOTHING, Whisper used to
# decode the clip again every time. 11-13..11-17: 1,686 such rescues made 6
# usable lines; on noise Whisper hallucinates "you" / "Thank you." and the
# turns a rescue landed in paid 1.5-2.4 s.
#   'speech' (default) only when the speech detector (Silero, the rescue's
#            own head check) finds at least STT_RESCUE_EMPTY_MIN_SPEECH_S of
#            speech anywhere in the clip, pre-roll included - or cannot tell (then it
#            rescues: a slower turn, never a lost one)
#   'speech_awake' as 'speech' while awake; asleep (sleep mode) never: the
#            quiet-name rescue is given up for no TV rescues. Not shipped;
#            decide after a day of the "[stt] empty rescue skipped" counts.
#   'always' the old behaviour      'off' never
STT_RESCUE_EMPTY           = "speech"
STT_RESCUE_EMPTY_MIN_SPEECH_S = 0.25
# ALARM_SET_FAST_PATH (2026-11-12): a plain "set an alarm for <time>" / "wake
# me up at <time>" is set by the alarm skill with no brain call
# (core/alarm_intent.py). The same line was passed through by the brain once
# and answered with "422 what?" the next time. False = every alarm ask goes
# through the brain again. FAST_PATHS_ENABLED off turns this off too.
ALARM_SET_FAST_PATH        = True
# ALARM_INPUT_NEEDS_WITNESS (2026-11-17, skills/alarm.py _input_is_his): a
# ringing alarm stops on a key or the mouse only when that input is his. The
# low-level input hook is off by default (AIR_MOUSE_LL_HOOK_ENABLED) and was
# off at every boot of 11-16/17, so the only reading was the OS input timer,
# which counts injected input too: AFK-Helper, an automation or the Kinect
# air-mouse could end a wake-up alarm with nobody awake. Polled input now
# counts only with his voice or a face in the last 3 minutes (all three live
# input stops on 11-16 had his voice under 30 s before them, so those still
# stop it); with the hook, injected input never counts. "Stop" by voice
# always works. False = any input stops it, the old way. Grep the log for
# "[alarm] #N input not counted".
ALARM_INPUT_NEEDS_WITNESS  = True
# PROJECT_STATUS_LEARNED_FALLBACK (2026-11-17, skills/project_status.py):
# with no data/projects_status.json, a general "what am I working on" names up
# to 3 projects learned from past conversations and says they are unconfirmed
# (live 11-16 23:58: "I don't have a project list yet" with 12 learned ones in
# memory). Garbled labels are skipped; a question naming a project never uses
# them. False = "no project list" only. Grep the log for "[project_status]
# no project list; named".
PROJECT_STATUS_LEARNED_FALLBACK = True
STT_SHADOW                 = ""          # '' | 'parakeet'
PARAKEET_MODEL_DIR         = r"C:\JARVIS-models\parakeet-tdt-0.6b-v2-onnx"
PARAKEET_THREADS           = 8
PARAKEET_CONF_ANCHORS: list = []
STT_REPLACEMENTS_PARAKEET: dict = {}

# ─── Boot: dependency check + Whisper load off the critical path (v3 W10) ──
# BOOT_PARALLEL_LOAD: False (default) = today's boot order, unchanged: the
#   Whisper model loads on the boot thread and check_dependencies() imports
#   every requirements.txt package before the greeting.
#   True →
#     * the dependency check does a fast find_spec pass on the boot thread
#       (a package that is not installed is still named, and spoken, before
#       the greeting, in the same words), then the full import check runs on
#       a daemon thread once the main loop starts ("Listening"); a package
#       that is installed but fails to import is reported then (spoken via
#       the proactive queue, same words);
#     * with STT_ENGINE = 'parakeet' only: the CUDA driver still starts on
#       the boot thread first, then Whisper loads on a daemon thread under
#       _stt_lock. Until it is ready a Parakeet -> Whisper rescue is skipped
#       ("[stt] rescue skipped (whisper loading)") and ambient listening
#       waits for the lock. With STT_ENGINE = 'whisper' Whisper still loads
#       on the boot thread;
#     * faster_whisper's per-decode INFO log lines are silenced (its logger
#       is set to WARNING; they were 41% of the session log).
#   Changes apply on the next start.
BOOT_PARALLEL_LOAD         = False
# BOOT_CHANGELOG_BACKGROUND (3.0.26, reliability-11): after a version bump the
# boot summarises CHANGELOG.md with an LLM call and speaks it before the main
# loop starts, so JARVIS was deaf for as long as the brain took (a busy GPU:
# tens of seconds) on exactly the boots that follow a release. True (default)
# = the summary is made on a daemon thread and queued through the proactive
# speech queue (spoken at the next idle pass; focus mode, the presence hold
# and standby apply as for any unprompted line; log line "[boot] changelog
# summary runs in the background"). False = made and spoken on the boot
# thread before "Listening", as before. Changes apply on the next start.
BOOT_CHANGELOG_BACKGROUND  = True
# BOOT_AUDIO_PROC_PREWARM (2026-11-21, reliability-11 BOOT-3): the audio
# processor (noisereduce -> torch + scipy; 7.4 s on the 11-20 boot thread) is
# built before the face tracker so scipy's DLL load never overlaps a camera's
# first open (the 11-16 Dell freeze). True (default) = it builds on a daemon
# thread while the skills load and the boot joins it right after
# load_skills(), before the camera probe or the face tracker can open a
# camera; a failed thread falls back to the old synchronous build. Log line
# "[boot] audio processor ready ... (built on a thread ...)". False = built
# on the boot thread just before the face tracker, as in v3.0.26.
# Changes apply on the next start.
BOOT_AUDIO_PROC_PREWARM    = True
# BROWSER_AGENT_LAZY_IMPORT (2026-11-21, reliability-11): skills/browser_agent
# register() imported browser-use (about 1.3 s warm, more under boot
# contention) only to decide whether to print its "ready" line. True
# (default) = register() checks that the package is installed without
# importing it; the actions import it when they run, as they always did.
# False = the full import at register, as in v3.0.26. Next start.
BROWSER_AGENT_LAZY_IMPORT  = True
# BOOT_PATTERN_VIA_QUEUE (2026-11-21, n20-F6): at boot the day/hour pattern remark
# and the habit offer ("You typically check Claude around now...") used to be
# spoken straight to the speaker, before listening was ready and with no regard
# for room talk, presence or a game (live 11-17 19:51:29, into a room of
# talk, then the question could not be answered because JARVIS boots asleep).
# True (default) = both go through the proactive speech queue (source
# "pattern_offer": spoken at the next idle pass, focus mode / the presence and
# room-talk holds / standby apply, a stale one is dropped quietly), and an
# offer with no action behind a "yes" (the app-usage "anything you'd like me to
# peek at?") is not made. False = spoken on the boot thread, as before.
# Changes apply on the next start.
BOOT_PATTERN_VIA_QUEUE     = True

# ─── Where the listening models run (core/listen_devices.py, 2026-10-04) ──
# PARAKEET_DEVICE / SMART_TURN_DEVICE / VOICE_ID_DEVICE: 'cpu' | 'listen' |
#   'cuda:N' (Whisper's is WHISPER_DEVICE above). 'listen' = the card
#   LISTEN_GPU names. A card that is missing, lacks the model's GPU runtime
#   (onnxruntime-gpu for Parakeet / Smart Turn; it is not installed) or has
#   less than the model's need + LISTEN_GPU_RESERVE_MB free puts the model on
#   the CPU with one "[listen]" log line. The defaults are what measured best
#   here: Parakeet 106-194 ms a command and Smart Turn 25 ms on the CPU;
#   voice-ID 10-75 ms on the CPU (on the 3090 it had taken a CUDA context and
#   up to 441 MB beside the brain).
# LISTEN_GPU: which card 'listen' means — 'cuda:N', a GPU UUID ('GPU-...',
#   printed on the boot "[listen] devices:" line; a unique prefix will do) or
#   a piece of its name ('1650'); '' = no listen card. 'cuda:1' is an index,
#   not a card: a card added on a lower PCI bus takes it. Name the card (its
#   UUID) to pin it. When a second RTX 3090 arrives, set this to its UUID to
#   move every 'listen' model there.
# All apply on the next start.
LISTEN_GPU                 = "cuda:1"
LISTEN_GPU_RESERVE_MB      = 512
PARAKEET_DEVICE            = "cpu"
SMART_TURN_DEVICE          = "cpu"
VOICE_ID_DEVICE            = "cpu"

# ─── Music gate (core/music_gate.py, 2026-10-04) ───────────────────────
# With music playing in wake-word mode every capture runs to 30 s and was
# transcribed twice (Parakeet, then a Whisper "rescue"), and the ambient
# listener ran Whisper on every 2.5 s of lyrics: ~35 % of the 1650 and ~39
# CPU-s a minute. MUSIC_GATE_MODE:
#   'off'    today's behaviour, nothing measured;
#   'shadow' (default since v3.0.26: the 11-16 overnight session transcribed
#            TV/music around the clock with the gate off - 1,342 "media/music
#            playing" skips AFTER the decode - so one live day of the shadow
#            count decides 'on') today's behaviour, plus one "[music-gate]"
#            counter line per minute with music: what 'on' would have
#            skipped and whether any of it would have been an owner turn
#            ("lost");
#   'on'     over music: the ambient listener transcribes nothing, and
#            Parakeet's rescue runs only with a "Jarvis"-like word or the
#            owner's voice behind it (which also shortens the deaf gap
#            between captures: ~2 s instead of 5-6 s after a lyric capture).
# Wake-word and owner-voice detection (Parakeet on every capture, the media
# gate's voice check) keep running in every mode. No mode shortens a capture:
# nothing is recorded between captures, so more, shorter captures over music
# would mean more deaf gaps (core/music_gate.py).
MUSIC_GATE_MODE            = "shadow"

# ─── Default music service (2026-12-12) ─────────────────────────────────
# Which player a plain "play <song>" uses (core.actions._music_default_service;
# a request that names a service - "on YouTube Music", "on Apple Music" -
# goes there whatever this says, and Spotify always gets the honest "you
# don't use Spotify" line). Values:
#   'youtube_music' (code default) the quiet background player: a window
#       that is never focused, maximized or full screen, confirmed by the
#       media session, then minimized. "on Apple Music" also plays here and
#       says so, because the Apple Music web player is signed out and only
#       drivable by mouse clicks until the Apple Music app path lands;
#   'apple_music' the Apple Music web player (music.apple.com) - it comes to
#       the front, may go full screen and is driven by clicks.
# An unknown value falls back to 'youtube_music' with one boot line. Settings
# > Hearing > Music > "Default music service"; applies on the next start.
# Replaces the code-only MUSIC_PHASE_A_YOUTUBE flag (True = 'youtube_music').
MUSIC_DEFAULT_SERVICE      = "youtube_music"
_MUSIC_SERVICE_CHOICES = ("youtube_music", "apple_music")

# ─── Music by name through UI Automation (v3.0.38, 2026-12-13) ──────────
# True (default): Apple Music (a song, a mood / search, one of his library
# playlists), YouTube Music and YouTube video are played by pressing the
# page's own named control ("Play <title> by <artist>", the sidebar's
# playlist, "Play <title> - <artist>", "Play (k)") through Windows UI
# Automation (core/media_uia.py) - no mouse, no keys, no focus, no vision.
# Only play / shuffle / transport controls may be pressed (an allow-list;
# "Delete From Library", "Add to Playlist", "Play Next" and the like never).
# The Apple Music playlists seen in any page's sidebar are kept in
# data/apple_playlists.json (git-ignored) so the spoken name can be matched.
# The Windows media session decides whether it plays. False: the older
# keyboard / vision strategies only. SCREEN_UIA_ENABLED = False stops this
# path too (no UI Automation at all). Read on every play.
MUSIC_UIA_ENABLED          = True


def normalize_music_service(value) -> "str | None":
    """A saved / spoken music service -> 'youtube_music' | 'apple_music', or
    None when it is neither ("YouTube Music", "apple", "youtube-music" are
    accepted). Never raises."""
    try:
        s = "_".join(str(value or "").replace("-", " ").lower().split())
    except Exception:
        return None
    s = {"youtube": "youtube_music", "yt_music": "youtube_music",
         "ytmusic": "youtube_music", "youtubemusic": "youtube_music",
         "apple": "apple_music", "applemusic": "apple_music",
         "itunes": "apple_music"}.get(s, s)
    return s if s in _MUSIC_SERVICE_CHOICES else None

# ─── Listening over videos (core/listen_media.py, 2026-10-05) ───────────
# Over a video in wake-word mode his "Jarvis, ..." landed inside a capture
# full of the video's words and was refused, the mic was closed between
# captures and nothing cancelled what the PC played. Each stage has its own
# switch ('off' | 'shadow' | 'on'; shadow = no change, numbers-only log
# lines saying what 'on' would do):
# WAKE_REANCHOR_MODE  a refused line is re-anchored at a later sentence led
#   by the name; 'on' first cuts the audio at the name (its STT timing),
#   checks it is not someone else's voice and re-decodes it.
# WAKE_PREGATE_MODE   openWakeWord scores the mic: 'shadow' logs its scores
#   (one line per accepted wake turn, one per media minute); 'on' (needs
#   MIC_BUS_MODE) lets the name START a capture, confirmed by Parakeet.
#   Ships 'off' (2026-10-09 review): 'shadow' loads openWakeWord into the
#   live process (+~100 MB, sklearn and a second OpenMP runtime) - a native
#   change that needs its own live canary before it runs at boot.
#   WAKE_PREGATE_THRESHOLD is its trigger score (0.10-0.50).
# MIC_BUS_MODE        'on' = one always-open mic stream with a 30 s ring
#   instead of a stream per capture (no deaf gap between captures).
# MEDIA_AEC_MODE      echo cancellation of what the PC plays (a loopback of
#   the default speakers, held in RAM only, never saved): 'shadow' measures,
#   'on' captures read the cancelled mic - only with MIC_BUS_MODE 'on' (a
#   stream per capture re-anchors the canceller at every open, and its first
#   frames still carry the video; without the bus 'on' measures only).
# WAKE_LOOPBACK_VETO  a wake the video itself said ("Jarvis" in the PC's own
#   audio within 1 s) is dropped ('on') or counted (needs MEDIA_AEC_MODE).
#   Never dropped while the PC plays into a headset (no acoustic path, and a
#   sidetone / monitor there can carry the owner's own voice).
# WAKE_DUCK_MODE      'on' = after a confirmed wake, other apps duck to
#   AUDIO_DUCKING_LEVEL for at most 8 s while he speaks.
# WAKE_BARGEIN_MODE   'on' = saying "Jarvis" / "stop" over his own speech
#   stops it (needs MIC_BUS_MODE; it runs the pre-gate detector on the bus
#   even with WAKE_PREGATE_MODE 'off'). 3.0.26: a heard name / stop word
#   that his own recent line also says is his echo and never cuts him (the
#   media canceller is not relied on). 'shadow' = the same listening and
#   confirm, but it only logs "[barge-in] shadow: would cut JARVIS ..." (or
#   "... his echo, not cut"); nothing is cut. Run 'shadow' for an evening
#   before 'on' (OD-7). The legacy headset RMS barge-in is BARGE_IN_ENABLED.
# MEDIA_AEC_DRM_FALLBACK  protected video (HBO / Netflix) is silent in the
#   loopback, so the canceller has no reference ("reference MISSING" in the
#   log) while the speakers play loud. When the reference is missing AND
#   media is known to play (media session / playback meter), 'on' = the
#   wake duck applies to a confirmed wake even with WAKE_DUCK_MODE off, and
#   the pre-gate threshold rises 0.10; both end 5 s after either clears.
#   'shadow' = the same state change is logged ("[aec-fallback] ..." with
#   the playing app's id, never the title) and nothing changes. Needs
#   MEDIA_AEC_MODE 'shadow' or 'on' (that is what opens the loopback).
WAKE_REANCHOR_MODE         = "shadow"
WAKE_PREGATE_MODE          = "off"
WAKE_PREGATE_THRESHOLD     = 0.15
MIC_BUS_MODE               = "off"
MEDIA_AEC_MODE             = "off"
WAKE_LOOPBACK_VETO         = "shadow"
WAKE_DUCK_MODE             = "off"
WAKE_BARGEIN_MODE          = "off"
MEDIA_AEC_DRM_FALLBACK     = "shadow"
# Constants, not in the Settings GUI. MEDIA_SEGMENT_S: with the bus on and
# the echo not cancelled, a capture over media is cut every this many
# seconds and the next starts 2 s earlier from the ring (0 = never).
# MEDIA_AEC_BACKEND: 'nlms' (the built canceller); env
# JARVIS_MEDIA_AEC_BACKEND overrides ('windows_comms' is an experiment this
# build does not carry).
MEDIA_SEGMENT_S            = 12.0
MEDIA_AEC_BACKEND          = "nlms"
# MEDIA_AEC_DELAY_BOUNDS (bool, core/audio_processor.MediaEchoCanceller, read
# when the canceller is built): live 2026-10-29 the canceller's delay walked
# from the 40 ms prior to -1485 ms in ~100 ms steps (one realign per single
# spurious PHAT peak, never bounded) and it sat in pass-through, removing
# nothing. True (default): the delay stays within MEDIA_AEC_DELAY_MIN_S ..
# MEDIA_AEC_DELAY_MAX_S (-300 .. +600 ms), a realign that would leave that
# range is rejected and counted, a drift correction is clipped into it, and
# an echo "out of the filter's reach" needs two agreeing measurements like
# any other realign; the confirming measure runs one 4 s window later (not at
# the slow 10 s cadence), and three rejections in a row log one
# "[media-aec] echo path outside the bounds" line (a speaker path over
# 600 ms). False: the old unbounded path exactly. Applies on the next start.
MEDIA_AEC_DELAY_BOUNDS     = True
# skills/wake_listener.py's own detector autostart (its own InputStream; off:
# it collides with record_speech on the same WASAPI device). Its ONE default
# (2026-10-05) - distinct from WAKE_WORD_AUTOSTART, the standby wake latch.
WAKE_LISTENER_AUTOSTART    = False

# Per-install speech-filter tuning. The Whisper gate thresholds depend on the
# MICROPHONE, so an install whose mic differs from the desktop's overrides them
# here (via user_settings.json) instead of editing core/speech_filter.py and
# carrying a local patch. Allowed keys: WHISPER_MIN_WORDS, WHISPER_TRUST_RMS,
# WHISPER_MIN_AVG_LOGPROB, WHISPER_MAX_NO_SPEECH_PROB, and the noise gate's
# NOISE_RMS_MARGIN, NOISE_OWNER_IDLE_S, NOISE_REPLY_WINDOW_S (R10); anything
# else is ignored.
# Empty (default) = the built-in thresholds. Example for a laptop mic:
#   {"WHISPER_MIN_WORDS": 3, "WHISPER_MIN_AVG_LOGPROB": -1.15, "WHISPER_TRUST_RMS": 0.15}
SPEECH_FILTER_OVERRIDES = {}


# ─── Audio ducking (WASAPI session volume during JARVIS speech) ────────
# While JARVIS speaks, drop matching processes' WASAPI session volume to
# AUDIO_DUCKING_LEVEL, then fade back up on completion. Uses pycaw
# (Windows only); silently no-ops if pycaw isn't installed. AUDIO_-
# DUCKING_TARGETS lives near _duck_session() so the case-insensitive
# substring match stays close to the matching code.
AUDIO_DUCKING_ENABLED = True
AUDIO_DUCKING_LEVEL   = 0.25       # target scalar 0.0–1.0 (25% of current)
AUDIO_DUCKING_FADE_MS = 200        # fade duration each way


# ─── Mission narration (multi-action chain announcement) ──────────────
# When the LLM plans MISSION_NARRATION_THRESHOLD or more chained
# `[ACTION:]` tokens in one reply, speak an opening line and a one-line
# cue before each step. Suppresses the trailing prose so JARVIS doesn't
# double-speak.
MISSION_NARRATION_ENABLED   = True
MISSION_NARRATION_THRESHOLD = 3    # minimum action count to trigger narration


# ─── Mid-task status (anti-freeze single dry status line) ─────────────
# When a long-running action (auto-play streaming, upgrade pipeline,
# overnight ideas, dossier compile) hasn't returned by MID_TASK_-
# STATUS_DELAY seconds, speak a single dry status line so JARVIS
# doesn't feel frozen. Allow-list lives in LONG_RUNNING_ACTIONS, phrase
# bank in _MID_TASK_STATUS_LINES.
MID_TASK_STATUS_ENABLED = True
MID_TASK_STATUS_DELAY   = 8.0      # seconds before the dry status line fires


# ─── Music progress line (v3.0.38) ─────────────────────────────────────
# A music / video play (play_music, play_playlist, apple_music, YouTube,
# the streaming services ...) still running MUSIC_PROGRESS_LINE_DELAY_S
# seconds after it started (a cold Chrome, a slow playlist page, a retry)
# says ONE short "Still working on it, sir." style line
# (core/music_progress.py): never twice per request, never after the play
# returned, never over the owner's voice or another line, never muted /
# standby / focus / do-not-disturb / night-owl / game mode. A busy moment
# waits for a gap of up to 20 s, then the line is dropped. False: no line.
MUSIC_PROGRESS_LINE_ENABLED = True
MUSIC_PROGRESS_LINE_DELAY_S = 13.0   # seconds into the play before the line


# ─── Processing filler ("Just a moment, sir." while a voice turn thinks) ──
# Owner request 2026-09-06. When a SPOKEN command is still being processed
# PROCESSING_FILLER_DELAY seconds after the transcript was accepted and
# nothing has been said yet, JARVIS says one short pre-rendered butler line.
# After PROCESSING_FILLER_STILL_DELAY seconds of turn silence he says one
# "still working" line (once per turn). Typed / web / injected turns never get
# one; nor do muted, standby, focus / DND, night-owl or game mode, stop /
# cancel commands, a live in-turn mic capture or a running wake-word
# barge-in listener. Clips are rendered on the CPU Kokoro backend only
# (TTS_BACKEND='kokoro', voice clone off); on any other backend the filler is
# simply unavailable. The first voice turn after a start renders the clips.
# All logic: core/processing_filler.py. OFF by default until proven by ear.
# Delays are floats (an int default would make _apply_user_settings truncate
# a saved 2.5 to 2) and are clamped in processing_filler.sanitize_delays; a
# STILL_DELAY at or below the DELAY turns the "still working" line off.
# Changes apply on the next start.
PROCESSING_FILLER_ENABLED     = False
PROCESSING_FILLER_DELAY       = 2.5    # s after the transcript before stage 1
PROCESSING_FILLER_STILL_DELAY = 12.0   # s of turn silence before stage 2

# Filler handoff (speed plan R3, 2026-10-02). Every default below is today's
# behaviour; the owner flips them in user_settings.json (next start).
# PROCESSING_FILLER_LATE_START_S — stage 1 retries this long past its delay
# while a capture holds it off, and never STARTS later than that (nor later
# than the fixed 1 s cap from 2026-10-02, so only values under 1.0 change
# anything). 0.6 is the plan's pick; clamped to 0.1-60.
# PROCESSING_FILLER_SKIP_PLEASANTRIES — no filler for a turn that is only
# "thank you" / "hello" / "okay" / "good night" ... (owner's choice).
# FILLER_DUCK_HOLD — keep the music ducked from the filler clip through the
# answer to the end of the turn (one session scan, no swell in between).
# PROCESSING_FILLER_PRERENDER — while the filler clip plays, render the
# answer's first audio on the turn's own thread (Kokoro only, never under the
# speech lock); it plays only if it is exactly what the normal path would
# render, else the normal path runs. The turn line then shows pre=1.
PROCESSING_FILLER_LATE_START_S      = 3.0
PROCESSING_FILLER_SKIP_PLEASANTRIES = False
FILLER_DUCK_HOLD                    = False
PROCESSING_FILLER_PRERENDER         = False


# ─── Answer first (skip the model's short lead-in before a spoken answer) ──
# 2026-09-29. A reply like "One moment, sir. [ACTION: get_time]" used to speak
# "One moment, sir." in full and only THEN the action's real answer, so the
# answer arrived 1.5-2.5 s later (and a lead-in such as "I'll have to check on
# that" could contradict it). With this on, a SHORT lead-in that is pure
# acknowledgement (15 words or less, no digits, no question, nothing but
# "one moment" / "on it" / "let me check" style words) is not spoken when every
# action in the reply speaks a real answer: a verbatim-result action produced a
# short one, or an informative action runs a follow-up round while the
# processing filler covers the wait. A lead-in that carries content, or that
# confirms a side-effect action, is always spoken. The lead-in stays in the
# conversation history. Pushback / confirmation / hallucination replacements
# are never touched. Changes apply on the next start.
ANSWER_FIRST_ENABLED = True

# ─── Turn-timing telemetry (speed plan R1, 2026-10-01) ────────────────────
# Print-only fields on each turn's [turn-timing] line; neither changes what
# JARVIS hears, says or when (field meanings: core/turn_timing.py).
# TURN_TAIL_PROBE — measure where the owner's speech really ended: a Silero
# speech detector (core/endpointing.py, its own ~2 MB CPU session) runs over
# the last few seconds of each captured clip on a background thread and the
# line gets tail_ms. Latches off for the session on the first failure (one
# log line). TURN_PLAY_OPEN_PROBE — time the answer's first playback from
# entering the playback body to the started stream (play_open_ms) and note
# that stream's reported output latency (out_lat_ms). Set via
# user_settings.json; apply on the next start.
TURN_TAIL_PROBE = True
TURN_PLAY_OPEN_PROBE = True

# ─── Playback keeper (2026-10-05) ─────────────────────────────────────────
# Opening the speaker for a clip took ~350 ms on most of the owner's turns
# (play_open_ms p50 ~377) and under 50 ms whenever other audio was playing on
# the same speaker. Silent check on his speaker, 2026-10-05: 10/10 sd.play()
# opens 320-346 ms with nothing else open, 10/10 at 3.6-9.7 ms with a
# zero-filled stream held open on it. PLAYBACK_KEEPER 'on' plays SILENCE on
# the speaker JARVIS uses for the length of one reply: a zero-filled stream
# opened when a turn is answered or a line is about to be spoken, closed
# LINGER_S (2 s) after the last line; so the first line and every sentence
# after it open fast. Never permanent (it yields to the hotplug
# re-enumeration, and one holder counts for 60 s at most); see
# core/playback_keeper.py. 'on' also polls the playback reaper every 10 ms
# instead of 50 (the gap after each sentence and the barge-in cut). 'off' =
# exactly the old path. Applies on the next start.
PLAYBACK_KEEPER = "on"
# PLAYBACK_PRIMED_STREAM — each line plays on JARVIS's own stream instead of
# sd.play()'s: the line itself fills the speaker's ~0.2 s start-up buffer
# (sd.play() fills it with silence, so every line starts ~0.2 s late), and
# the stream ends by playing out what is queued (sd.play() discards the last
# ~0.15 s of each line: mostly its own trailing quiet or the pause after a
# sentence, plus ~50-70 ms of the final syllable's decay).
# Same reaper, barge-in and device rules (bobert_companion._open_primed_
# stream). It changes what you hear, so it is OFF until judged by ear.
# out_lat_ms on the turn line stays the stream's reported latency; with this
# on the first sample is not behind it. Applies on the next start.
PLAYBACK_PRIMED_STREAM = False

# ─── Smart Turn end of turn (speed plan R7, 2026-10-02) ───────────────────
# record_speech ends every turn after the same 21 silent chunks (1,344 ms),
# finished sentence or mid-thought pause alike. Smart Turn v3.2 (an ~9 MB
# audio model, pipecat-ai/smart-turn-v3) hears the capture's last 8 s and says
# whether the owner has finished. core/endpointing.EotDecider asks it only in
# a real pause — at least SMART_TURN_MIN_SILENCE_S of RMS silence, a Silero
# silence run, and SMART_TURN_MIN_SPEECH_S of Silero speech so far — and a p
# of SMART_TURN_THRESHOLD or more ends the turn there. The 21 chunks stay the
# ceiling; Silero or Smart Turn missing, failing or too slow = today's turn.
#   SMART_TURN_MODE   'off'    no models are loaded;
#                     'shadow' (default, 3.0.26) the models run but nothing
#                              changes: each owner turn JARVIS accepts
#                              gets an [eot-shadow] line saying when Smart
#                              Turn WOULD have ended it (resumed=1: a
#                              sound above the RMS gate came after that
#                              point) and pause_ms, the longest pause
#                              inside the turn;
#                     'on'     Smart Turn ends turns.
#                     Env JARVIS_SMART_TURN, or user_settings.json.
#   NOT 'on' YET: the 10-02..10-12 shadow run (105 owner turns) would have
#   ended 81 turns early, but 13 of those 81 were followed by more sound and
#   8 by over a second of it - his mid-sentence pauses, at p 0.82-0.99, so
#   no threshold separates them. Read a few days of the new pause_ms first:
#   'on' is safe only with SMART_TURN_MIN_SILENCE_S above nearly all of his
#   pauses, and the saving per turn is the 1,344 ms hangover minus that.
#   Lower SILENCE_SECS only with 'on' (it is the backstop).
#   SMART_TURN_MODEL  the ONNX file (smart-turn-v3.2-cpu.onnx), kept OUTSIDE
#                     the repo: never commit a model. Missing = Smart Turn
#                     latched off (one log line), i.e. 'rms' turns.
# Set via user_settings.json; applies on the next start.
SMART_TURN_MODE = (os.getenv("JARVIS_SMART_TURN", "shadow").strip().lower()
                   or "shadow")
SMART_TURN_THRESHOLD = 0.7
SMART_TURN_MIN_SILENCE_S = 0.256
SMART_TURN_MIN_SPEECH_S = 1.0
SMART_TURN_MODEL = r"C:\JARVIS-models\smart-turn-v3\smart-turn-v3.2-cpu.onnx"
#   SMART_TURN_SHADOW_GRACE  (n20 2026-11-21) in 'shadow' ONLY: no Smart Turn
#                     check at all for SMART_TURN_SHADOW_GRACE_S after
#                     '[boot] ready to listen' (or while the boot warmers or
#                     the boot Whisper load still run); after it a check is
#                     slow only over SMART_TURN_SHADOW_BUDGET_X x one 64 ms
#                     chunk, and SMART_TURN_SHADOW_SLOW_LIMIT in a row latch
#                     it off. The 11-20 boot latched shadow off 8 s after
#                     ready on two 65 ms checks: no shadow data all session.
#                     'on' keeps 64 ms / 2 in a row. False = v3.0.26.
SMART_TURN_SHADOW_GRACE = True
SMART_TURN_SHADOW_GRACE_S = 120.0
SMART_TURN_SHADOW_BUDGET_X = 1.5
SMART_TURN_SHADOW_SLOW_LIMIT = 5

# ─── Shadow summary (n20 shadow F5, 2026-11-21) ───────────────────────────
#   SHADOW_SUMMARY  one numbers-only "[shadow-summary]" line at shutdown and
#                   every SHADOW_SUMMARY_EVERY_S, with per-feature counts
#                   (checks / would-act / latched) for each shadow feature
#                   whose mode is not 'off', plus owner turns accepted, so
#                   "never ran" differs from "0 events". False = v3.0.26.
SHADOW_SUMMARY = True
SHADOW_SUMMARY_EVERY_S = 1800.0

# ─── Game mode: ambient decode pause (n20 GAME-2 / shadow F4, 2026-11-21) ──
#   GAME_MODE_AMBIENT_DECODE_PAUSE  while game mode is engaged, skills/
#                   ambient_listen hands no batch to Whisper / Parakeet /
#                   voice-ID (the listener and its streams keep running; the
#                   main loop's wake-word path is untouched), and the music
#                   gate's ambient decision is 'skip' over music in 'shadow'
#                   too. False = v3.0.26.
GAME_MODE_AMBIENT_DECODE_PAUSE = True

# ─── Turn checker (core/turn_checker.py, 2026-10-02) ──────────────────────
# After every LLM turn (spoken or typed) the checker asks whether the reply
# failed in a way a retry on Claude would fix: it claimed an action that never
# ran ("Done, sir." and nothing happened), ran nothing for a clear command, or
# named an action that does not exist. Route, glance, barged and self-voiced
# turns are never checked.
#   TURN_CHECK_MODE   'off'    (default) no check at all;
#                     'shadow' check only: a "[turn-check]" log line for a
#                              failed turn and one row per checked turn in
#                              data/turn_check.jsonl (kind, confidence and
#                              action names - never the words);
#                     'on'     a failed turn at or above the checker's bar is
#                              retried ONCE on Claude, after "One moment,
#                              sir.", when the cloud is allowed for chat
#                              (backend claude, a key, chat not routed local)
#                              and the model is not one Anthropic already
#                              answered not_found for this session (then its
#                              CLAUDE_MODEL_SUCCESSORS entry, or no retry).
#                     Any other value reads as 'off'.
#   TURN_CHECK_ESCALATE_MODEL  the Claude model that retry runs on.
# Set via user_settings.json; applies on the next start.
TURN_CHECK_MODE = "off"
TURN_CHECK_ESCALATE_MODEL = "claude-sonnet-5-5"
# TURN_CHECK_CLOUD_ALWAYS  True = the 'on' retry may go to Claude whenever an
#   API key exists, even with chat routed local and no Claude boost
#   (CLOUD_BOOST_UNTIL) running - the safety net outlives the boost. Each
#   caught turn is one paid Claude call and sends that turn to the cloud,
#   so it ships False (the retry then needs the chat cloud or the boost,
#   exactly as before).
TURN_CHECK_CLOUD_ALWAYS = False
# TURN_CHECK_LOCAL_CORRECTION (v3.0.26)  True = with TURN_CHECK_MODE 'on', a
#   turn whose reply claimed an action that never ran, where that claim was
#   actually SPOKEN (not withheld by the in-turn claim check, and not followed
#   by an honest "I couldn't" line), and no Claude retry follows (the cloud is
#   not allowed for chat, or the model is retired), ends with core.
#   turn_checker.LOCAL_CORRECTION_LINE ("Correction, sir - I haven't actually
#   done that yet."). Live 11-16 02:02:44 the checker saw a false claim and
#   could only log it. Log line: "[turn-check] ... correcting it locally".
#   'shadow' only logs "would correct locally". False = log only, as before.
TURN_CHECK_LOCAL_CORRECTION = True

# ─── Head hold (core/speech_plan.py, v3 W02, 2026-10-27) ─────────────────
# The prose a reply writes BEFORE an action token whose result will still
# speak (an informative look-up, a verbatim read-out, a failed action) was
# always voiced, guesses included: "it appears the video hasn't loaded"
# before the screen was read, "I've no way to check" before the check ran,
# "Shall I run the numbers, sir?" while they ran. hold_head judges each of
# those sentences and drops claims, readings, findings (only while no
# look-up result has come back this turn), inabilities the same reply
# contradicts and offers for the action that ran. Acknowledgements, progress
# lines and questions are kept. Owner turns only; never text already voiced.
#   SPEECH_PLAN_HEAD_HOLD  'off'    the old behaviour, byte for byte;
#                          'shadow' (default) nothing changes, each sentence
#                                   it WOULD drop is logged as
#                                   "[head-hold] would drop ...";
#                          'on'     those sentences are not spoken (the full
#                                   reply stays in conversation_history).
#                          Any other value reads as 'off'.
# Set via user_settings.json; applies on the next start.
SPEECH_PLAN_HEAD_HOLD = "shadow"

# ─── Time-boxed Claude boost (core/cloud_boost.py, 2026-10-12) ───────────
# CLOUD_BOOST_UNTIL — an ISO date ("2026-11-05"). Through the end of that day
#   HARD questions (an explicit "think hard"/"look it up"/"step by step" ask,
#   or a long multi-part question) and screen-reading / vision questions are
#   answered by CLAUDE_MODEL instead of the local model, and a local answer
#   that fails falls to Claude even when AI_BACKEND is "ollama". It needs an
#   ANTHROPIC_API_KEY; the next day it switches itself off with one log line.
#   "" (default) = off = nothing changes. Applies on the next start.
CLOUD_BOOST_UNTIL = ""

# ─── Deterministic fast paths (core/fast_paths.py + core/date_math.py) ──
# When True, relative-date questions ("what's the date tomorrow", "how many
# days until Christmas", "how long until Friday"), "what did I just ask you"
# and "what's my name" (from USER_NAME) are answered right before the LLM,
# from the clock, this conversation and the config: correct and instant where
# the local model guessed. Voice and typed turns alike; no processing filler.
# Anything they don't fully understand still goes to the LLM. Set via
# user_settings.json; applies on the next start.
FAST_PATHS_ENABLED = True

# WHATS_NEW_VERSION_FIRST (bool, v3.0.6, core/actions.py _act_read_changelog):
# live 2026-10-28 17:58 "what's new with you?" waited 8.3 s for the summariser
# before a word was said. True (default): "I'm on version X, sir." (from the
# release history's newest header, no model) is voiced while the summary is
# written - one short line through the normal speech path, the summary
# follows as before. Default on: it only moves a line that is said anyway
# earlier. False: nothing is voiced early; the version line leads the reply.
WHATS_NEW_VERSION_FIRST = True

# SYSTEM_PULSE_GPU_EXPLAINED (bool, v3.0.6, skills/system_pulse.py
# _on_demand_report): live 2026-10-28 17:54:26 "how's the computer doing?" ->
# "All systems nominal, sir. ... GPU working hard at 97 percent" (over the 95 %
# line, never explained). True (default): an asked-for pulse says JARVIS's own
# inference load as "that's me thinking", and a high GPU that is not his own
# makes the opener "All nominal apart from the GPU" instead of "All systems
# nominal". Default on: wording only, no new reads (the proactive alert is
# untouched). False: the 3.0.5 wording exactly.
SYSTEM_PULSE_GPU_EXPLAINED = True

# SYSTEM_PULSE_MEMORY_ANSWER (bool, v3.0.7, skills/system_pulse.py
# memory_answer / _on_demand_report, core/fast_paths.py, skills/
# system_monitor.py): live 2026-10-28 18:53 "Why is the RAM so high?" at 82 %
# (under the 88 % abnormal mark) opened with the all-nominal line, the GPU
# (JARVIS's own inference) unexplained, and any memory users last.
# True (default): an explicit memory question ("why is the RAM so high", "what's
# using all my memory") is answered before the LLM with the percent, the
# biggest memory users and, when the GPU load is JARVIS's own, "that's me
# thinking"; a system_pulse / check_system reply to a memory question opens
# with the memory reading, never "nominal". False: the 3.0.6 path exactly
# (the model answers; the pulse opens as before).
SYSTEM_PULSE_MEMORY_ANSWER = True

# The proactive high-RAM alert (v3.0.10, skills/system_monitor.py). Live
# 2026-10-28 21:17 -> 2026-10-29 21:13 "Sir, memory usage is at 91 percent.
# Things may start swapping shortly." was spoken or folded into a recap every
# hour (8 copies overnight), the same bare percentage each time, while the PC
# sat at 87-92 %.
# RAM_ALERT_NAME_USERS True (default): the alert names the biggest memory
#   users (the system_pulse helper an asked-for pulse uses) instead of
#   "Things may start swapping shortly". False: the 3.0.9 wording.
# RAM_ALERT_ESCALATE_ONLY True (default): after one alert the monitor speaks
#   again only when the reading has risen RAM_REALERT_RISE_PTS points above
#   the last spoken one, or after it fell below RAM_REARM_BELOW_PCT and
#   crossed the threshold again; meanwhile the pulse's own hourly RAM line is
#   held too. False: one alert an hour while it stays high (3.0.9).
# RAM_ALERT_BOOT_QUIET_S: no RAM alert for this many seconds after the
#   monitor starts (the brain model loading fills memory). 0 = only the
#   monitor's own start-up delay, as in 3.0.9.
# Read live.
RAM_ALERT_NAME_USERS    = True
RAM_ALERT_ESCALATE_ONLY = True
RAM_REALERT_RISE_PTS    = 3.0
RAM_REARM_BELOW_PCT     = 85.0
RAM_ALERT_BOOT_QUIET_S  = 600

# VOICE_SERVER_RSS_WARN_MB (v3.0.27, core/voice_server_mem.py) — JARVIS reads
# the clone voice server's memory (the process it reports in /health) about
# once a minute and puts it in the RAM alert's "[mem-users]" log line. When it
# grows past this many megabytes ONE warning line is logged (and the HUD
# status strip shows it) per server process. Report only: the server is never
# restarted or stopped for it. 0 = no warning (the reading is still logged).
VOICE_SERVER_RSS_WARN_MB = 6000
# v3.0.10 review (replaying data/self_diagnostic.json, 2026-10-29): the live
# hourly bump dips to 84.7 % right after it peaks, so the latch re-armed after
# almost every bump; and from 96.6 % at 20:09 the climb to 99.2 % by 20:19
# stayed silent (a 2.6-point rise).
# RAM_REARM_HOLD_S: the reading must stay under RAM_REARM_BELOW_PCT this many
#   seconds before the alert re-arms; a re-armed alert also waits out the
#   shared hourly slot again. 0 = re-arm on the first reading under it.
# RAM_REALERT_CRITICAL_PCT: once per latch, the first reading at or over this
#   speaks again whatever the rise (the 10-min cooldown does not apply).
#   0 = no critical tier.
RAM_REARM_HOLD_S         = 900
RAM_REALERT_CRITICAL_PCT = 98.0

# ─── Two-sentence shutdown asks the overnight question (v3 W08) ─────────
# "Jarvis, shut down. No overnight protocol." (live 2026-10-19 20:26:04) is
# two sentences, so the one-request shutdown grammar rejects it on purpose
# ("No, overnight protocol." could mean the opposite) and it went to the
# model, which claimed a shutdown it never ran. When True, exactly two
# sentences - one a shutdown of JARVIS, the other only an overnight-protocol
# clause - arm the existing overnight prompt and ask its question
# (core/action_risk.shutdown_with_overnight_clause). It NEVER shuts down on
# its own: the existing yes/no handler answers the next reply. Skipped while
# the overnight prompt was open moments ago (its own answer stays its own).
# False = exactly the old routing (the phrase goes to the model). Set via
# user_settings.json; applies on the next start.
SHUTDOWN_TWO_SENTENCE_ASK = True

# ─── Turn trace (core/turn_trace.py, v3 W20) ────────────────────────────
# One JSON line per owner turn in data/turns/turns-YYYY-MM-DD.jsonl (kept
# 30 days, rotated by size): the owner's words (first 200 chars, secrets
# redacted), the routed sections, the actions run and whether each failed,
# why a chain stopped, the validators and the shadow-mode "would ..." lines
# that fired, the model, the prefill state and the stage latencies. It is
# what tools/turn_trace_report.py reads, so a shadow setting is judged from
# one file instead of regex over session logs. Append-only, local, written
# off the voice thread, and never shared with the other machine (LOCAL_KEYS).
#   TURN_TRACE  True  (default) record every turn;
#               False nothing is collected or written.
# Set via user_settings.json; applies on the next start.
TURN_TRACE = True

# ─── Instant actions (core/instant_actions.py, 2026-10-02) ──────────────
# A basic command — volume up / down / mute / unmute, pause / resume / next /
# previous track, lights on / off, pause the print — matched by anchored,
# precision-first rules. Never a question, a "can you ...?" ask, two commands
# in one sentence, a pronoun ("turn it up") or anything that needs a yes.
# INSTANT_ACTIONS_MODE:
#   "shadow" the brain still answers every turn. The action that
#            WOULD have run and whether the brain ran the same one go to
#            data/instant_actions.jsonl (time + action names only, never the
#            owner's words). Score it: python tools/instant_actions_report.py
#   "on"     the action runs at once with a short spoken line; no LLM call.
#   "off"    (default) nothing is matched or logged.
# INSTANT_ACTIONS_ALLOW: the registered action names it may run. It can only
# narrow core/instant_actions.RULE_ACTIONS (a name no rule produces is
# ignored). Set via user_settings.json; applies on the next start.
INSTANT_ACTIONS_MODE = "off"

# PROACTIVE_NO_ACTION_CLAIMS (v3 W06): a proactive remark runs nothing, so it
# must not claim it did. True = the remark prompt says so, and a remark whose
# unverified-claim phrase is first person ("I've taken the liberty of pulling
# up your schedule") is logged and dropped instead of voiced; passive
# observations still speak. False = the old behaviour, byte for byte.
PROACTIVE_NO_ACTION_CLAIMS = True
INSTANT_ACTIONS_ALLOW = [
    "volume_up", "volume_down", "volume_mute", "volume_unmute",
    "pause_music", "resume_music", "next_song", "previous_song",
    "smart_home_control", "pause_print",
]

# ─── Spoken-text hygiene (core/speech_hygiene.py, v3 W01) ───────────────
# SPEECH_HYGIENE (bool, default True): small fixes to what the owner hears.
#   - a mid-reply [intent:x] / [mood:x] / [wry] is removed before synthesis
#     (only a LEADING tag was parsed; the rest was read out as words), and
#     the intent names "concern" / "observation" route to an existing preset;
#   - the weather-from-memory injector no longer runs weather_briefing on a
#     printer / appliance / CPU temperature, and a bare "64 degrees" needs a
#     weather cue in the reply or a temperature ask in the owner's words;
#   - a leading "A bold choice, ..." is dropped unless the owner's words state
#     a plan or choice for it to answer.
# False restores the old behaviour exactly. Applies on the next start.
SPEECH_HYGIENE = True

# ─── Action aliases (v3 W04, 2026-10-27; core/action_aliases.py) ─────────
# ACTION_ALIASES — True: an invented action name the model emits that has a
# row in core/action_aliases.ALIASES (read_screen -> see_screen, pause ->
# media_playpause, open_app -> launch_app, ...) is rewritten EXACTLY before
# the fuzzy autocorrect runs ("[alias] x -> y" in the log); the autocorrect's
# silent route is refused when it would change the job (send_email ->
# read_email, quit -> quiet_mode, play_video -> play_vibe: the verb-clash
# guard, command_autocorrect._verb_clash), so it takes the "unknown action"
# path instead; and the "Interpreting that as ..." / "Did you mean ... ?"
# lines say the action in words, not as a backticked internal name.
# False: the v2.0.231 path, unchanged. Every gate after the rewrite
# (self-termination, confirmation, pushback) still runs on the new name.
ACTION_ALIASES = True

# ─── Think parameter from the model's own capabilities (v3 W16) ──────────
# THINK_CAPABILITY_PROBE — True: _local_think_param keeps its name table
# (qwen3 / gemma4 / deepseek-r1 / magistral -> False, gpt-oss -> "low") as the
# fast path, and for any OTHER model asks the server once (/api/show, cached per
# server+model, the probe timeout from core.ollama_opts) whether its
# `capabilities` include "thinking"; if so `think: false` is sent so a
# thinking-by-default model (bonsai-2, nemotron-3.5-bolt) does not spend its
# whole token budget reasoning and return an EMPTY reply. A model without
# "thinking" (llama3.1, qwen2.5) still gets no param (a `think` on it is an
# Ollama 400), and any probe failure keeps that answer. Also covers the
# background endpoint's model (BACKGROUND_LLM_MODEL).
# False: the name table only, as in v2.0.231.
THINK_CAPABILITY_PROBE = True

# ─── Action-fit guard (v3 W11, 2026-10-27; core/action_fit.py) ───────────
# A real, allowed action that does not fit what sir asked: game_mode_on for
# "get out of the way", list_smart_home_devices for "turn on all smart home
# devices", the same which_mic_is_active again right after "the headset is
# on though". Three rules (core.action_fit.check): a list / status action
# for an on / off / set / dim command; a game-mode swap with no game / mode /
# play / power word; a read-only check repeated after an owner correction.
# Checked in _runner after the alias step and after every confirmation /
# pushback / self-termination gate (none of them changes), right before the
# handler runs.
#   ACTION_FIT_MODE  'off'    the old behaviour, byte for byte;
#                    'shadow' (default) the action runs; each misfit is
#                             logged as "[action-fit] would block ...";
#                    'on'     the action does not run; its result is
#                             "refused (action-fit): not run - ..." so the
#                             follow-up round chooses again.
#                    Any other value reads as 'off'.
# Flip to 'on' after 50+ live turns of shadow lines with no false flag.
# Set via user_settings.json; applies on the next start.
ACTION_FIT_MODE = "shadow"
# ACTION_FIT_ROBOT_SPEAK_ENFORCE (bool, v3.0.9; core/action_fit rule 6) -
# live 2026-10-29 18:54:35 and 18:55:16 "Jarvis, say <line>." and 18:55:35
# "I just want to say it, sir. Or if it's say <line>." each ran the robot's
# speak action, so the robot said it, not JARVIS ("Wait, what? They sent it
# over to the robot?"). True (default): the robot's speak action fits only
# when sir's words make the ROBOT the speaker (a robot word, or "make him /
# have it / let him / get him to / tell him to / can he ... say"); "say X",
# "can you say X", "I want you to say X" are JARVIS's to say, and the
# follow-up round is told so; so are "say hi to the robot" (the robot only
# addressed) and a robot word inside the quoted line, while "Try it again."
# right after the robot spoke fits (live 18:57:07). Rule 6 is ENFORCED even
# while ACTION_FIT_MODE is 'shadow' (the action does not run; ACTION_FIT_MODE
# 'off' still turns every rule off). False: the v3.0.8 rule 6 (any speech word fits), logged
# or enforced per ACTION_FIT_MODE (the old behaviour). Applies on the next
# start.
ACTION_FIT_ROBOT_SPEAK_ENFORCE = True
# ACTION_FIT_ACK_REPEAT_ENFORCE (bool, v3.0.9; core/action_fit rule 7) -
# live 2026-10-29 18:55:26 "All right." ran the robot's speak action again
# with the same line (rule 6 only logged it, in shadow). True (default):
# when sir's WHOLE line is a bare acknowledgement or decline ("all right",
# "okay", "thanks", "no, not right now", "never mind" ...) and he accepted
# no open offer, an action whose name and argument ran in the 2 minutes
# before the turn is not run again - enforced even while ACTION_FIT_MODE is
# 'shadow' ('off' still turns it off). "Yes", "sure", "again" or any line
# with a request in it never count; while JARVIS's offer was open ("Shall I
# try again?") only a decline counts - "All right." may accept it. False:
# no rule 7 (the old behaviour). Applies on the next start.
ACTION_FIT_ACK_REPEAT_ENFORCE = True
# ACTION_TOPIC_GATE (bool, v3.0.10; core/action_fit.action_topic_missing) -
# live 2026-10-29 18:55:45 a misheard short line ("Much more percentage, so
# I've got") got server_status and 10 s of a server read-out nobody asked
# for. True (default): a read-only status check of the home server or the
# printer (server_status, check_print, how_is_the_print, print_details) runs
# only when sir's line or the turns just before it name its subject
# ("server", "unraid", "disks", "parity" ...; "print", "printer", "bambu",
# "percent", "how long" ...); otherwise it does not run, JARVIS says "Sorry,
# sir, I didn't catch that." and his repeat needs no wake word. Never while a
# prompt or JARVIS's offer waits for his answer; never a control action.
# "Is the server up?", "how's the print?", "check the printer" all run. Works
# whatever ACTION_FIT_MODE says. False: no such check (the old behaviour).
# Read live.
ACTION_TOPIC_GATE = True
# ACTION_TOPIC_SHARED_SKIP (bool, v3.0.10 review) - a check ACTION_TOPIC_GATE
# drops in a reply that holds other actions too ("[ACTION: weather]
# [ACTION: server_status]" for "what's the weather and give me a status
# update"). True (default): it is a plain skip, not a terminal "didn't catch
# that", so the other results are still read back and the chain runs on;
# a lone dropped check still asks him to repeat. False: always the terminal
# line (the first v3.0.10 behaviour; the weather result was never read).
# Read live.
ACTION_TOPIC_SHARED_SKIP = True

# --- Chain loop guard (v3 W21, 2026-10-27; core/loop_guard.py) ---------
# LOOP_GUARD_MODE - the follow-up loop already stops a chain on a repeated
# failure, "no new progress" and a once-per-chain action coming round again.
# This adds what those miss: ping-pong (web_search, see_screen, web_search,
# see_screen ... live 2026-10-19: 6 calls in 35 s), the same action + argument
# a third time, and more than 3 screen looks in one chain. Click / type /
# press / scroll steps are exempt (filling a form is not a loop).
#   'off'    the old behaviour, byte for byte;
#   'shadow' (default) nothing changes; the verdict is logged once per turn
#            as "[loop-guard] would stop (ping-pong web_search/see_screen)";
#   'on'     the chain stops there (cut "ping-pong") and the usual honest
#            close-out line is spoken.
# Any other value reads as 'off'. Never touches confirmation, action_risk or
# shutdown. Applies on the next start.
LOOP_GUARD_MODE = "shadow"

# CHAIN_PROMISE_CHECK (bool, v3.0.6) - the "ended on a promise" chain cut.
# Live 10-27/10-28: 4 of the 5 such cuts were plain spoken answers and the
# fifth an offer (the label only asked "did the last follow-up run no
# action?"). True (default): the cut needs the last follow-up's words,
# tokens and tags removed, to be progress or promises only ("One moment, sir. I'll have those results
# shortly."), and then the honest close-out is spoken even after an earlier
# round said something - that promise was never kept. Default on: it only
# narrows a label and speaks one honest line where a promise hung. False:
# the old rule exactly. Applies on the next start.
CHAIN_PROMISE_CHECK = True

# NOTE_CLAIM_CHECK (bool, v3.0.7, core/claim_validator.find_note_claim) - live
# 2026-10-28 19:12: a remark not meant for JARVIS got "Certainly, sir. I've
# noted that for your presentation." and nothing was noted. True (default):
# during your turn a sentence saying JARVIS noted / remembered / saved
# something or added it to a list is not spoken unless a note, memory, list
# or save action really ran this turn (or you asked him to remember it); when
# nothing else is left he says plainly he hasn't (e.g. "I haven't made a note
# of that, sir."). A bare "Noted, sir." is untouched, and so is a true claim.
# False: such sentences are spoken as before. Applies on the next start.
NOTE_CLAIM_CHECK = True
# ACK_CLAIM_NO_FOLLOWUP (bool, v3.0.9; bobert_companion parse_and_run_actions,
# the unverified-claim check) - live 2026-10-29 18:53:47 "No, not right now."
# declined JARVIS's offer "Shall I note that for Claude to add, sir?"; the
# reply "Very good, sir. On it." was withheld as an unverified claim and the
# forced follow-up round ran the previous turn's pause_music twice ("Chrome
# is already paused"). True (default): when sir's WHOLE line is a bare
# acknowledgement or decline (core/action_fit.is_bare_ack) and he accepted no
# open offer (while an offer was open: only a decline - "All right." may
# accept it), the claim ("On it") is dropped and the rest is spoken ("Very
# good, sir."; that line alone when nothing else is left) - no synthetic
# result, so no follow-up round. False: the claim withholds the reply and
# forces the follow-up round (the old behaviour). Applies on the next start.
ACK_CLAIM_NO_FOLLOWUP = True
# SELF_CHANGE_PROMISE_CHECK (bool, v3.0.9; core/claim_validator.
# drop_self_change_promises) - live 2026-10-29 18:56:26 "Jarvis, when you make
# the robot talk, you need to put a little bit of delay in there ..." got
# "Very good, sir. I'll build in a slight pause before the robot speaks.",
# and 18:56:56 "you need to make him finish talking before you speak." got
# "I'll ensure the robot completes its delivery before I chime in." JARVIS
# cannot change his own code or timing, so sir believed it was fixed. True
# (default): in your turn a sentence promising a concrete change to JARVIS's
# own behaviour, timing, speech or code ("I'll build in a pause ...", "I'll
# make sure to wait ... before I speak", "from now on I'll ...") is not
# spoken when no action ran this turn; when sir's line was a directive ("you
# need to ...", "from now on ...", "make sure you ...") his sentence is noted
# for Claude (note_for_claude) and JARVIS says "I can't change that myself,
# sir - I've noted it for Claude."; otherwise "I can't change that myself,
# sir." Never touches a promise an action this turn keeps, "I'll be more
# careful", "I'll listen more carefully next time", "I'll save that for next
# time" (a going-forward promise needs a timing verb: wait, hold off, let
# him ...), memory claims (NOTE_CLAIM_CHECK) or offers. False: such promises
# are spoken as before. Applies on the next start.
SELF_CHANGE_PROMISE_CHECK = True
# SELF_CHANGE_RECORDS_CHECK (bool, v3.0.11; core/claim_validator._sc_records_
# phrase) - live 2026-11-05 14:58:44 "Jarvis, this is a coke can, dude." got
# "My apologies, sir; I'll update my visual database to include 'can' instead
# of 'smartphone'." He has no such database and nothing ran. True (default): a
# sentence promising to update, retrain, add to or correct his own database,
# model, recognition or records ("my visual memory" included) is not spoken
# when no action ran; "my apologies" stays and JARVIS says "I've no database of
# my own to update, sir, so I can only go by what you tell me." "I'll check my
# records" and "your records" are untouched. Needs SELF_CHANGE_PROMISE_CHECK.
# False: such promises are spoken as before. Applies on the next start.
SELF_CHANGE_RECORDS_CHECK = True
# CAMERA_ASK_ROUTE (bool, v3.0.11; core/camera_ask.route_token, wired in the
# monolith's _utterance_route_reply) - live 2026-11-05 14:58:03 "Jarvis, what
# am I holding?" got "You're holding a box of Tic Tacs", and 14:58:31 "a
# smartphone", with NO action run: the brain made it up. True (default): a whole
# question about the physical world in front of the camera ("what am I holding
# / wearing / doing", "what's in my hand", "what's this I've got", "how do I
# look"; "what is this", "look at this", "can you see this", "what colour is
# this" unless another action just ran or the front window just changed) runs
# [ACTION: see_user, <his words>] before the brain, and the vision answer is
# what gets spoken. "What's on my screen", "what is this page / error / song"
# never match. False: the brain answers, as before (CAMERA_CLAIM_CHECK still
# guards it). Applies on the next start.
CAMERA_ASK_ROUTE = True
# LOOK_RETRY_ROUTE (bool, v3.0.11; core/camera_ask.look_retry_token) - live
# 2026-11-05 14:58:14 "Jarvis, look again." right after a camera ask ran
# recall_screen, then see_screen twice, reading the monitors. True (default):
# "look again / harder / closer", "take another look" within 2 minutes (and
# "try again", "check again" within 1, when the look was his previous turn) of a
# look re-run it: see_user with the earlier question after a camera look, the
# same screen action after a screen look. Any other action since then leaves the
# line to the brain. False: the brain decides, as before. Applies on the next
# start.
LOOK_RETRY_ROUTE = True
# ACTION_FIT_CAMERA_ASK_ENFORCE (bool, v3.0.11; core/action_fit rule 8) - the
# same live turn: [ACTION: see_screen, what am I holding?]. True (default): a
# look at the monitors does not run when sir's words, or its own question, can
# only be about the physical world, even while ACTION_FIT_MODE is 'shadow' (the
# follow-up round is told to use see_user; ACTION_FIT_MODE 'off' still turns
# every rule off). "What is this" may be the screen and never counts. False: no
# rule 8. Applies on the next start.
ACTION_FIT_CAMERA_ASK_ENFORCE = True
# ACTION_FIT_GAME_MODE_ENFORCE (bool, 2026-11-17; core/action_fit rule 2) -
# live on the Dell 11-17 12:46: "Jarvis is running on Quinn36B" ran
# game_mode_on (brain swapped down, cameras stopped) while action-fit only
# logged "would block". True (default): game_mode_on (and its alias
# low_power_mode) does not run when sir's words have no game / gaming / play /
# Fortnite / mode / power / performance word, even while ACTION_FIT_MODE is
# 'shadow'; JARVIS says he skipped it and why (bobert_companion.
# _game_mode_fit_refusal). game_mode_off is unchanged. ACTION_FIT_MODE 'off'
# still turns every rule off. False: rule 2 as before. Applies on the next start.
ACTION_FIT_GAME_MODE_ENFORCE = True
# ACTION_FIT_ROBOT_MOTION_ENFORCE (bool, 2026-12-11; core/action_fit rule 9) -
# live 13:56:14 a bare "stop" (meant to cut JARVIS off) ran the desk robot's
# stop action and latched it. True (default): a robot / rover move, explore
# or reset action (by name shape, "<...>bot_move" ...) does not run when
# sir's words name no robot and no robot action ran on his previous turn,
# even while ACTION_FIT_MODE is 'shadow'; the follow-up round is told why.
# A robot stop / e-stop / halt is NEVER refused by this rule. ACTION_FIT_MODE
# 'off' still turns every rule off. False: no rule 9. Applies on the next start.
ACTION_FIT_ROBOT_MOTION_ENFORCE = True
# ACTION_FIT_RECALL_ANCHOR_ENFORCE (bool, 2026-12-11; core/action_fit rule 10)
# - live 14:02:40 "the other one i mean", a follow-up to the reply just given,
# ran session_memory_recall on the literal phrase; with no time named the
# index fell back to the last 7 days and an unrelated session was read out.
# True (default): session_memory_recall does not run when neither sir's words
# nor its argument name a time or a recall / recap ask, even while
# ACTION_FIT_MODE is 'shadow'; the follow-up round answers from the
# conversation. ACTION_FIT_MODE 'off' still turns every rule off. False: no
# rule 10. Applies on the next start.
ACTION_FIT_RECALL_ANCHOR_ENFORCE = True
# ACTION_FIT_OWNER_MEMORY_ENFORCE (bool, 2026-12-11; core/action_fit rule 11)
# - live "what do you know about me" ran the dossier on sir's first name: the
# name went to an outside web lookup and a town's blurb came back as his bio.
# True (default): on a question about sir himself (core.prompt_router.
# is_owner_memory_request) the dossier, a web search, session_resume and a
# session recall that names no time do not run, even while ACTION_FIT_MODE is
# 'shadow'; the follow-up round answers from the stored facts. The dossier
# itself never looks sir up on the web either way (skills/dossier.
# is_owner_subject). ACTION_FIT_MODE 'off' still turns every rule off.
# False: no rule 11. Applies on the next start.
ACTION_FIT_OWNER_MEMORY_ENFORCE = True
# BARE_STOP_SHORTCUT (bool, 2026-12-11; core/stop_undo.is_bare_stop) - the same
# live turn. True (default): a WHOLE line that is only a stop ("stop", "stop
# it", "shut up", "quiet", "that's enough") never reaches the brain: it cuts
# JARVIS's speech, pauses media that is playing, and otherwise says "Stopped,
# sir." (bobert_companion._bare_stop_shortcut). A ringing alarm and a
# background browser task still take "stop" first; "stop the music" and "stop
# the <robot>" are not bare and route as before. False: the brain decides.
BARE_STOP_SHORTCUT = True
# UNDO_LAST_CHANGE_ROUTE (bool, 2026-12-11; core/stop_undo.plan_undo) - live
# 14:00:26 "actually put it back" after "turn the volume down a little" ran
# undo_last_move (the FILE-move undo) twice. True (default): "put it back" /
# "change it back" / "undo that" within 2 minutes of a simple change runs its
# inverse with no brain call (volume_down -> volume_up, mute -> unmute, pause
# -> resume; bobert_companion.maybe_undo_last_change); a second one says it is
# already back. After a file move, or with file / folder / move words, it
# routes to undo_last_move (which still asks first). Anything else goes to the
# brain as before. False: the brain decides.
UNDO_LAST_CHANGE_ROUTE = True
# ACTION_FIT_FILE_UNDO_ENFORCE (bool, 2026-12-11) - the same live turn. True
# (default): undo_last_move does not run (and its move-back question is not
# asked) when sir's words name no file / folder / move and no file was moved
# on the turn before (bobert_companion._file_undo_fit_refusal, checked before
# the pushback). No owner words (a proactive dispatch) is never judged.
# False: undo_last_move runs whenever the brain picks it.
ACTION_FIT_FILE_UNDO_ENFORCE = True
# AWAY_RECAP_ROUTE (bool, 2026-11-17; core/owner_presence.is_away_recap_ask) -
# live 16:02:13 "did you log anything while I was at school today?" got a
# false "I've checked the logs, sir" and then the Claude-chats status; the real
# "While you were away" recap waited in the queue until 16:02:41. True
# (default): "did anything happen / did you log anything / what happened while
# I was away / at school / gone" drains the speech queue at once with no brain
# call (bobert_companion._away_recap_shortcut); with nothing queued he repeats
# the recap he gave in the last 3 hours, or says nothing was waiting. A
# question naming its own subject (Teams, email, a print...) is not routed.
# False: the brain answers, as before. Applies on the next start.
AWAY_RECAP_ROUTE = True
# CAMERA_CLAIM_CHECK (bool, v3.0.11; core/claim_validator.find_camera_claim) -
# live 2026-11-05 14:58:04 and 14:58:33: what sir was holding, stated as fact
# with no look. True (default): in your turn a sentence saying what he is
# holding, wearing, eating or drinking, with no camera look before it and
# nothing in his words or a recent look to back it, is not spoken: when his
# line was about it the look runs instead (through the normal action gates; a
# look that fails says "I couldn't get a look just now, sir, so I won't guess."),
# otherwise JARVIS says "I haven't actually looked, sir. Ask me to look and I
# will." Unless his line was about it, only a thing a camera could see counts
# ("a phone", not "a conversation", "a ticket" or "a total of 14 tabs"), and only
# a noun in his words backs it ("a can", not "can you see me?"). "You're holding
# up well" and "you are holding a meeting at 3" pass. False: spoken as before.
# Applies on the next start.
CAMERA_CLAIM_CHECK = True
# CHAIN_LEAD_DEDUPE (bool, v3.0.11; core/chain_lines) - live 2026-11-05 14:58:15,
# :20 and :23: "Apologies, sir." three times in one turn, once per follow-up
# round. True (default): a follow-up round's lead sentence identical to one
# already spoken this turn is not spoken again (the history keeps it). False:
# each round says its whole reply, as before. Applies on the next start.
CHAIN_LEAD_DEDUPE = True
# REPEAT_LAST_LINE (bool, v3.0.11; core/repeat_line) - live 2026-11-05 14:57:42
# "Jarvis, what did you say?" got a retelling of an earlier action result (the
# v3.0.10 recall grounding steered it) instead of the sentence he last spoke.
# True (default): a repeat request (core.tone_detector.is_repeat_request, but
# not "what is that") speaks the last voiced line word for word with no brain
# call, within 10 minutes of it (45 s for "what was that", which may be a
# noise), and recall grounding never fires on one. False: the brain answers, as
# before. Applies on the next start.
REPEAT_LAST_LINE = True
# TONE_PLAIN_RETRY_EXEMPT (bool, v3.0.11; core/tone_detector.is_plain_retry) -
# live 2026-11-05 14:58:14 "Jarvis, look again." was tagged frustrated, then
# voice-mood stressed, then 15 minutes of proactive suppression and a stressed
# voice, on the one word 'again'. True (default): a whole line that is only a
# plain retry ("look again", "try again", "check that again", with courtesy)
# carries no mood. "No, look again", "I said try again", "try again!!" and the
# same retry twice running are classified as before. False: 'again' counts, as
# before. Applies on the next start.
TONE_PLAIN_RETRY_EXEMPT = True
# TONE_WEAK_CUE_MAX_WORDS (int, 2026-12-11; core/tone_detector.weak_cue_counts,
# core/emotion_tracker) - live 12-11 13:57:05 a calm 30-word typed line that
# said "running again" was tagged frustrated, then stressed, then 15 minutes of
# proactive suppression and a concerned voice; "no wait i meant 5 minutes" was
# tagged stressed on 'wait' three times. A line longer than this many words
# whose only mood cue is a bare 'again' carries no mood; short lines ("do it
# again") and any line with a second cue (a '!', a swear, a real urgency word,
# a repeat of the last line, "I said") are classified as before. The emotion
# tracker's lone 'wait' / 'stop' (any length) is stress only with a '!', a
# clipped command, a loud or fast voice or a second intensifier or swear.
# 0 = one weak word counts, as before (both rules). Read live.
TONE_WEAK_CUE_MAX_WORDS = 10
# BANTER_REPEAT_RETRY_SUPPRESS (bool, v3.0.11; skills/banter._detect_repeat_
# question) - live 2026-11-05 15:01:08 "That's the 2nd time you've asked me that
# today, sir." fired right after he retried an answer that had been wrong. True
# (default): the same question again within 10 minutes is a retry, not a tell,
# and neither is one whose earlier answer he corrected ("no", "this is a ...",
# "look again"); the tell now means two asks more than 10 minutes apart today.
# False: two asks within 10 minutes fire it, as before. Applies on the next
# start.
BANTER_REPEAT_RETRY_SUPPRESS = True
# RECALL_ACTION_GROUNDING (bool, v3.0.10, core/recall_actions) - live
# 2026-10-29 18:54:51: 14 s after the robot's speak action ran ("The robot
# said it, sir."), sir asked, surprised, whether it had been sent to the
# robot, and JARVIS called it "a bit of a misinterpretation". True (default):
# when his line asks about, or reacts with surprise to, what just happened
# ("did you ...", "wait, what?", "huh", "was that ...", "... sent it to the
# robot?"), that turn's prompt lists the actions that ran in the last 60 s
# (up to 3, about 300 characters) with what they answered, and tells the
# model to say plainly what ran and never deny it. Nothing changes on any
# other turn. False: no such note (the old behaviour). Read live.
RECALL_ACTION_GROUNDING = True
# STT_TEAMS_FIX (bool, v3.0.11, core/stt_vocab.fix_teams_mishearing) - live
# 2026-11-05 14:43:36 "Jarvis, any messages I missed on Teams while I was gone?"
# came out of speech-to-text as "on TV". True (default): "on TV" / "in TV" (also
# "teens", "team's") becomes "on Teams" when the same sentence asks about the
# owner's messages, chats, pings, unread or replies and says nothing about a
# programme; the log says "[stt] teams-fix". "what's on TV" and "I missed the game
# on TV" stay. False: transcripts as before. Read live.
STT_TEAMS_FIX = True
# STT_TEAMS_HOTWORD (bool, v3.0.11) - same evidence. False (default): STT_HOTWORDS
# alone, which the owner keeps empty: measured 2026-10-01, five hotwords were read
# back from room noise 21 times in 18 minutes. The hotword-echo guard needs three
# mentions (core.stt_vocab._ECHO_MIN_HITS), so a lone "Teams." read from noise would
# pass as a turn. STT_TEAMS_FIX does the correcting, and Parakeet, the primary
# engine, has no hotwords anyway. True: Whisper also gets "Teams" as a hotword,
# added to whatever STT_HOTWORDS holds. Read live.
STT_TEAMS_HOTWORD = False
# TEAMS_UNREAD_ACTION (bool, v3.0.11, core/teams_unread + skills/ms_graph) - live
# 2026-11-05 14:43:39 "any messages I missed ..." got "I've no way to check that,
# sir ... Incidentally, you have 24 unread messages waiting for you on Teams.": no
# action could answer, and no code had read that number. True (default): the
# read-only teams_unread action exists and the prompt lists it; whole-line asks
# ("any messages I missed", "any Teams messages", "did anyone message me", "who
# messaged me") go straight to it with no model call. It speaks the unread chat
# count, the newest sender and what notification triage holds (counts, names, how
# long ago), and says why when Graph cannot be read. "any email?" stays with the
# email actions. False: no such action, no such route, the prompt as before.
# Applies on the next start.
TEAMS_UNREAD_ACTION = True
# PROACTIVE_GROUNDED_ONLY (bool, v3.0.11; generate_proactive_comment and
# core/proactive_guard.ungrounded_remark) - live 2026-11-05 11:35:27 "it's a
# remarkably productive morning so far", 13:07:48 "You've been quite still for
# some time, sir", 14:56:48 "I couldn't help but notice the silence, sir". He knows
# nothing about the owner's productivity, and the silence is what triggered the
# prompt. True (default): the idle prompt asks for one short interesting fact or
# SKIP, never a check-in, and a remark about the silence, the quiet, stillness, how
# productive or busy the owner is, or what JARVIS has "noticed" is dropped and
# logged. False: the old prompt and no such drop. Read live.
PROACTIVE_GROUNDED_ONLY = True
# SCREEN_REMARK_TITLE_PRECHECK (bool, v3.0.11, core/screen_remarks.Remarker._remark)
# - live 2026-11-05 12:06, 12:12 and 12:20: a hashtag-laden video title took a full
# brain call and the remark was then dropped. True (default): a title carrying
# #hashtags gets no remark and is dropped BEFORE the brain is asked, with its own log
# line. False: the title is sent to the brain as before. Read live.
SCREEN_REMARK_TITLE_PRECHECK = True
# SCREEN_REMARK_STRIP_INTENT (bool, v3.0.11, core/screen_remarks.strip_intent_lead) -
# every screen remark in the logs to 2026-11-05 (38 of 38) was dropped as "carries a
# tag", none spoken: the persona leads every reply with [intent:xxx] and validate
# refuses any bracket, whatever the title. True: that one leading tag is removed
# before validate, so remarks start being SPOKEN, for the first time, at most one per
# SCREEN_REMARKS_MIN_GAP_S. Any other bracket still drops. False (default, the one
# flag here that ships off, since turning a voice on is the owner's decision): no
# screen remark is spoken; see SCREEN_REMARK_SKIP_DOOMED_CALL for the brain call.
# Read live.
SCREEN_REMARK_STRIP_INTENT = False
# SCREEN_REMARK_SKIP_DOOMED_CALL (bool, v3.0.11, core/screen_remarks.Remarker._remark)
# - live 2026-11-05 12:18:34: a video title with no hashtag took a full brain call and
# was still dropped as "carries a tag", because the persona's leading [intent:xxx] is
# refused while SCREEN_REMARK_STRIP_INTENT is off. True (default): while that flag is
# off nothing is sent to the brain for a screen remark and the title is dropped with
# its own log line, so nothing changes aloud and the call is saved. False: the brain
# is asked and the reply dropped as before. Turning SCREEN_REMARK_STRIP_INTENT on
# brings the call back. Read live.
SCREEN_REMARK_SKIP_DOOMED_CALL = True
# VERBATIM_CONTENT_RESULTS (bool, v3.0.8, bobert_companion
# _action_result_failed): live 2026-10-28 19:47 "what's new" - the changelog
# summary said fixes as fixes ("no longer fails"), its words read as a failed
# action, so the summary was not spoken, the acknowledgement was dropped as
# "an action in this reply failed" and a second model round re-summarised it.
# True (default): read_changelog and its aliases fail only when the result
# opens with their own failure words; a summary is spoken word for word with
# no read-back round. False: the old word test. Applies on the next start.
VERBATIM_CONTENT_RESULTS = True
# CAPABILITIES_SHORT_OVERVIEW (bool, v3.0.8, core/fast_paths
# capability_short_reply): "what can you do" was spoken with every skill
# (about 20 items). True (default): the 7 most useful, then "Want the full
# list, sir?" - a yes, or "what else can you do" right after, gives the rest.
# False: the whole list at once (the old behaviour). Read live.
CAPABILITIES_SHORT_OVERVIEW = True
# BROWSER_TASK_BACKGROUND (bool, v3.0.8, skills/browser_agent.py): a browser
# task (browser_task, browse_for, find_cheapest, book_appointment, fill_form)
# held the voice loop for up to 90 s (live 10-28: 77 s). True (default): the
# task runs in the background, JARVIS says "Working on it, sir" at once and
# tells you the result when it is done; "stop" / "never mind" / "cancel the
# browser task" while it runs cancels it (and then nothing is announced). The
# browser agent still uses paid Claude calls either way. False: wait for the
# result as before. Read live.
BROWSER_TASK_BACKGROUND = True
# PLAY_MUSIC_TRANSPORT_WORDS (bool, v3.0.9, core/actions._act_play_music +
# core/dispatcher.video_transport_route) - live 2026-10-29 19:12 "Jarvis
# Resume movie." with a movie paused in Chrome: the brain chose play_music,
# resume; Apple Music opened a song called "Resume", 45 s went by and the
# movie stayed paused. True (default): a play_music argument that is only a
# transport word ("resume", "continue the movie", "unpause it", "play",
# "pause", "stop") runs resume_music / pause_music (the Windows media session
# first) and speaks that handler's own line - never a search for the word; a
# whole "resume / unpause / continue the movie / video / show / episode /
# film" (or "pause the movie") goes straight to resume_music / pause_music
# with no brain round. A real query ("Resume by <artist>", "song:Resume")
# is still a search. False: the old path exactly. Read live.
PLAY_MUSIC_TRANSPORT_WORDS = True
# MEDIA_RESUME_ROUTE (bool, 2026-12-11; core/dispatcher.media_resume_route,
# bobert_companion._media_resume_route_reply / _session_resume_media_alias) -
# live 14:07:16 "ok resume it" right after "pause the music" ran session_resume
# (the conversation recall) and the song stayed paused. True (default): a
# whole bare "resume" / "resume it" / "unpause" / "keep playing" / "play it
# again" while media is paused (pause_music in the last 10 minutes, or the
# Windows media session reads paused) runs resume_music with no brain round,
# and a brain's session_resume then is resume_music unless his words name the
# conversation. Nothing paused: the brain decides as before. False: the old
# path exactly. Read live.
MEDIA_RESUME_ROUTE = True
# VOLUME_NUDGE_PCT (int 1-50, 2026-12-11; core/actions._nudge_volume) - live
# 14:00-14:01 "turn the volume down a little" then "up a little" did not land
# where it started: both pressed the Windows volume KEYS, whose step is the
# driver's and never read back. volume_up / volume_down now set the master
# volume exactly this many percent up / down from the level read back (down
# then up returns to the start) and say the new level. 2 = one Windows key
# step (the old feel). The key press is only the fallback when the audio
# endpoint is unreadable. Read live.
VOLUME_NUDGE_PCT = 2
# MEDIA_TOGGLE_NO_FOLLOWUP (bool, v3.0.10, bobert_companion
# _media_toggle_done) - live 2026-10-29 18:53:21 "pause movie": pause_music
# answered "paused Chrome, sir", the reply was held for a second model round
# and "Understood, sir. I've paused Chrome, sir." played 7.3 s after he
# spoke. True (default): a pause_music / resume_music that plainly worked
# ("paused <app>, sir", "resumed <app>, sir", "<app> is already paused /
# playing, sir") goes to no second round; the reply's own words are spoken,
# or that result line when the reply had none. A failure or "nothing seems
# to be playing" still goes back to the model. False: the old path exactly
# (every pause / resume result read back by a second round). Read live.
MEDIA_TOGGLE_NO_FOLLOWUP = True

# ─── v3.0.9 lane B (live 2026-10-28 on 3.0.7) ─────────────────────────────
# SITE_NAME_SPOKEN_FORMS (bool, core/actions._website_name_url and
# _act_launch_app): live 21:12 "open Makers World on main monitor" ran
# open_on_monitor "main | Makers World", which tried to launch a program
# ("could not launch Makers World: [WinError 2]") and JARVIS offered a web
# search. True (default): a spoken plural / possessive form of a known site
# ("makers world", "maker's world", "makerworld") finds it in the site table,
# launch_app (open_app) opens a known site in the browser once no program,
# known app or Start-menu app has the name (an installed "YouTube" app still
# opens as the app), and a name that is still not found says "not found as an
# app on this PC". Nothing is guessed: an unknown name is never made into a URL.
# False: only the exact table spelling, launch_app never checks the site
# table and the raw launch error is returned (the old behaviour). Read live.
SITE_NAME_SPOKEN_FORMS = True
# OFFER_YES_ONE_ACTION (bool, bobert_companion._once_per_turn_refusal): live
# 21:12:56 "Yes, go ahead." to "Shall I search for it on the web instead?"
# ran web_search (Google opened) AND the follow-up round then ran browse_for -
# a paid browser agent on top of the search: two actions for one yes. True
# (default): once a web_search / open_url ran this turn, a browse_for /
# browser_task (or an alias) is refused unless his words, or the offer he said
# yes to (or that was open as his turn began: "All right." may accept it),
# asked to read, summarise, compare, research or buy. False: both run
# (the old behaviour). Applies on the next start.
OFFER_YES_ONE_ACTION = True
# BAMBU_PUSHALL_ON_CONNECT (bool, skills/bambu_monitor._start_mqtt): the
# printer only pushes the fields that CHANGE, and the monitor asked for a
# full status (the read-only "pushall" request) only after 5 silent minutes,
# so after a restart the layer / percent / time left could stay unknown for
# a whole print. True (default): one pushall right after every (re)connect.
# Nothing else is ever sent to the printer. False: no request on connect
# (the old behaviour). Read live.
BAMBU_PUSHALL_ON_CONNECT = True
# PRINT_STATUS_HONEST (bool, skills/bambu_monitor check_print /
# how_is_the_print / _on_message): live 21:18 "how much longer [on my] print?"
# got "Printing '<name>', sir." (no layer, percent or time) and then "I can't
# see the time remaining". The printer reports the time left as
# mc_remaining_time and the layer count as total_layer_num; the monitor only
# read mc_remaining / total_layer, so neither ever arrived (every milestone
# line on file lacks its "Estimated ..." tail). True (default): those field
# names are read too; check_print and how_is_the_print give percent, layer and
# time left, say FINISH / FAILED / PAUSE / PREPARE plainly, and when a figure
# is missing say why ("the printer hasn't sent its time estimate yet, sir").
# False: the old field names and replies exactly. Read live.
PRINT_STATUS_HONEST = True
# FINISH_LINE_KEEP (bool, skills/bambu_monitor.speech_still_valid /
# _handle_state_change, skills/proactive_print_companion, and the speech-queue
# drain in bobert_companion.py): live 2026-10-28 22:26:44 "[pending] dropped
# stale announcement: Print complete, sir - '<name>' is finished" and two
# seconds later the companion's "Shall I queue a cooldown timer for you, sir?"
# was spoken on its own. The drain asked `import skills.bambu_monitor`, a
# SECOND never-started copy of the skill (the loader registers the live one as
# sys.modules["skill_bambu_monitor"]), whose state is empty, so EVERY queued
# finish line was judged stale (10-14 18:02, 10-28 12:04 and 22:26 too).
# True (default): the drain asks the live module (no live module = keep the
# line); a finish line is stale only when a new job is running (RUNNING /
# PREPARE / PAUSE) or the printer's job id changed, never for a file-name
# change alone; every drop is logged with its reason; and the companion's
# follow-on offer is spoken only right after its finish line was. Review
# 10-29: a job id is compared only with one from the same report key (a push
# carrying only subtask_id is not a new job); a finish line passed but not
# spoken (duplicate, TTS failure) and a new print both clear the offer's
# stamp; when bambu_monitor queued no finish line at all the companion waits
# 20 s and then speaks the full announcement itself; and the companion leaves
# out its "queue a cooldown timer" offer when the monitor's head already asks
# about the bed cooling. False: the old check exactly (a second module copy;
# FINISH and the same file name, or drop), unlogged, and the offer queued on
# its own. Read live.
FINISH_LINE_KEEP = True
# PRINT_MILESTONE_SUPERSEDE (bool, skills/bambu_monitor milestones,
# skills/proactive_print_companion milestone line): live 2026-10-28 21:58:39
# the owner-away hold released "Print is 25% complete" next to "Print is 50%
# complete" (both still queued). True (default): every milestone line joins
# the queue's "bambu_milestone" supersede family, so a newer milestone
# replaces an older one that was never spoken. False: each line queues on its
# own (the old behaviour). Read live.
PRINT_MILESTONE_SUPERSEDE = True
# PENDING_REQUEUE_SUPERSEDE (bool, bobert_companion._requeue_pending_speech):
# v3.0.10 review of the 10-28 21:58 case - while a drain holds the claimed
# queue (the owner-away hold speaking an exempt timer line), a newer 50 %
# milestone lands in a fresh queue file and cannot remove the held 25 %; the
# requeue merged both back. True (default): a requeued entry whose supersede
# family is also on a newer queued entry is dropped and logged ("[pending]
# replaced ..."), for every supersede family. False: the old merge exactly.
# Read live.
PENDING_REQUEUE_SUPERSEDE = True
# PRINT_MILESTONE_ONE_LINE (bool, skills/proactive_print_companion,
# skills/bambu_h2d_voice_companion): live 2026-10-28 21:58 four lines in 11 s
# for two milestones, the companion's ending in made-up faults ("a hiccup in
# the cooling fans", "a wobble in the filament tension") with no ETA at all.
# True (default): the companion's milestone line is spoken only when it adds
# the finish time the plain line lacked (a clock ETA is known), never while
# focus / do-not-disturb is on, and never with a hedge tail; the H2D voice
# companion leaves 25/50/75/100% to bambu_monitor when that skill is loaded.
# False: the old lines exactly (hedged commentary 45 s after every milestone,
# the H2D "Print at N%" variant). Read live.
PRINT_MILESTONE_ONE_LINE = True

# ─── Routing fixes (v3.0.6, 2026-10-28 human test + misroutes report) ─────
# TIMER_LABEL_GROUNDING (skills/timer.py grounded_label): live 2026-10-28
# 17:53 "set a timer for three minutes" became "3 minutes | check the oven"
# (the prompt's only example). True (default): during an owner turn a timer
# label none of whose content words he said is dropped, so the timer says the
# generic "your timer is up" instead of an invented task - the drop can only
# lose a label he never gave. Scheduled / restored calls are untouched.
# False: any label the model passes is kept (the old behaviour).
TIMER_LABEL_GROUNDING = True
# TIMER_CANCEL_GROUNDING (skills/timer.py cancel_timer / set_timer): live
# 2026-12-11 "cancel that timer" right after a 3-minute timer cancelled "#3"
# (the minutes read as an id), "never mind cancel that" after a 20-minute
# reminder tried "#20", and "no wait I meant 5 minutes" cancelled a made-up
# "#1" while both timers kept running. True (default): during an owner turn
# a number he never said as an id, a duration, or "all" he never said is not
# an id - "that" / "it" / "never mind" / a correction cancel the timer set
# MOST RECENTLY; a correction ("no wait, I meant 5 minutes") that reaches only
# set_timer replaces the timer just set; a label matches by its words ("the
# laundry one"), and the remove_reminder_item list action tries a running
# timer's label first. Outside an owner turn (scheduler, tests) ids stand.
# False: the old behaviour (bare numbers are ids, any stray digit is an id).
TIMER_CANCEL_GROUNDING = True
# DEV_TODO_NOTES (core/onscreen_refs.dev_todo_note): live 2026-10-28 17:26
# "We need to give the robot more voice lines." (said with the owner's robot's
# name) ran the robot's speak action (it said an invented line); at 17:57 the same words got note_for_claude -
# a coin toss in the brain. True (default): a turn that is WHOLLY a "we need
# to / we should" plan for JARVIS or the robot to gain a feature (or "you
# need to stop saying ...") is noted for Claude before the brain, like "tell
# Claude ...". The rule is narrow on purpose (a question, a real command,
# "update you", or no JARVIS / robot feature never matches), and the worst
# miss is a note instead of an action, said aloud as "Noted for Claude".
# False: only turns naming Claude are claimed (the old behaviour).
DEV_TODO_NOTES = True
# DEV_TODO_ROBOT_STRICT (v3.0.8, core/onscreen_refs._ROBOT_WORD): the 3.0.6
# robot word was any word ending in "bot", so "we need to fix the chatbot",
# "make the Talbot more reliable" and "the abbot needs more lines" were noted
# for Claude. True (default): only "robot", "bot" on its own, a two-word
# "<word> bot" / "<word>-bot", or a one-word "<word>bot" that is not a common
# English word (chatbot, abbot, sabot, turbot ...), and never a "robot vacuum"
# / "robot mower". False: the 3.0.6 pattern (the old behaviour).
DEV_TODO_ROBOT_STRICT = True
# PASS_FUTURE_REFERS_BACK (v3.0.8, core/onscreen_refs._claude_named_note):
# "I'll hand it to Claude" made a note reading "I'll". True (default): a
# future-tense hand-off ("I'll / I will / I'm going to / let me ... hand it to
# Claude") is the hand-off of the previous request, so the note refers back;
# with a task before it ("find the manual, I'll pass it to Claude") the task is
# the note. False: the old behaviour.
PASS_FUTURE_REFERS_BACK = True
# BRIEFING_SIR_ONCE (v3.0.8, skills/daily_briefing/light._drop_repeat_sir):
# the morning briefing opens "Good morning, sir." and the umbrella alert /
# robot remark that ride along say "Sir, ..." again. True (default): the
# appended line drops its own "sir" (the weather skill's 3.0.6 join rule).
# False: every piece keeps its "sir" (the old behaviour).
BRIEFING_SIR_ONCE = True
# HOME_LAT / HOME_LON (float|None, 2026-12-11; skills/briefing_sources.
# _resolve_location) - the home coordinates every weather answer, the morning
# briefing and the HUD weather tile use. Set them ONLY in the untracked
# data/user_settings.json (never commit values: the repo is public). When both
# are set they win over the 30-day IP geo cache (geo_cache.json), which is then
# neither read nor rewritten. None (default): locate by internet address
# (ipapi, cached 30 days). The old OPEN_METEO_LAT / OPEN_METEO_LON keys still
# apply (aliases in _apply_user_settings). No Settings-window row: a float that
# can be blank or negative has no row type there (HAND_MOUSE_MIN_SCORE too).
HOME_LAT = None
HOME_LON = None
# WEATHER_JACKET_BELOW_F (int, 2026-12-11; skills/weather_briefing.
# _advice_line) - "do I need a jacket" answers yes when the forecast for the
# window asked about dips below this many degrees Fahrenheit, or when its rain
# chance reaches the umbrella threshold (a rain jacket). Otherwise no.
WEATHER_JACKET_BELOW_F = 60
# UNRESOLVED_OPEN_ASK (core/onscreen_refs.unresolved_open, checked in
# core/actions._act_launch_app): live 2026-10-28 17:25:16 "can you open it up
# so I can help you?" launched PowerShell - nothing said had named it. True
# (default): when his WHOLE turn is "open it / that (up) ..." and the app is
# named neither in his words nor in the last few lines of the conversation,
# launch_app says "Open what, sir?" (a terminal line: no retry) and opens
# nothing. A question back costs one turn; a wrong app costs a window to
# close. False: launch whatever the brain named (the old behaviour).
UNRESOLVED_OPEN_ASK = True
# LAUNCH_NOT_FOUND_SUGGEST (v3.0.26, core/misheard_names.py, checked in
# core/actions._act_launch_app): live 2026-11-17 17:12:41 / 17:12:54 "open
# hollow hood / hud" (the holo HUD, misheard) ran launch_app "Hollow Hood",
# which no app is called, and the follow-up round offered "Hollow Knight" -
# not installed either. True (default): a name nothing could launch is first
# checked against JARVIS's own windows (the holo HUD, the hand menu, the
# holographic overlay; their exact voice words, then a bounded sound-alike
# match); a fit is OFFERED as a terminal line ("I've no app called Hollow
# Hood, sir. Shall I open the holo HUD instead?", log "[launch-feature]"),
# never run, and a yes opens it. Otherwise the failure line names the closest
# installed Start-menu apps (or says none is close) and any SITE_SHORTCUTS name
# that sounds like it, and the follow-up round may offer only those, the
# website or a web search. False: the 3.0.25 line
# and follow-up exactly. Read live.
LAUNCH_NOT_FOUND_SUGGEST = True
# DECLINE_RECHECK_MODE (core/prompt_router.decline_recheck, applied in
# bobert_companion._decline_recheck_apply): live 2026-10-28 17:26:00 "How's
# the master sheet looking?" got a bare "I'm afraid I've no way to check that,
# sir." and nothing more. 'on' (default): a FLAT decline (no action, <= 20
# words) of the brain's first reply gets one question - "Shall I try <the
# nearest action by name> instead, sir?" when exactly one registered action's
# name matches his words strongly, else "Shall I note that for Claude to
# add, sir?". Nothing runs until he says yes, so the cost of a poor match
# is one "no". 'shadow' logs "[decline-recheck] would offer ..." only; 'off'
# (any other value) is the old behaviour.
DECLINE_RECHECK_MODE = "on"
# YOUTUBE_MONITOR_ARG (core/actions.youtube_monitor_arg / _act_youtube_play):
# live 2026-10-28 17:28:11 [ACTION: youtube_play, vision quest | monitor:left]
# searched YouTube for "vision quest | monitor:left" and played on the middle
# monitor. 'honor' (default): the monitor piece comes off the search and,
# once the video plays, the window JARVIS opened (its recorded handle only,
# never one of his) is moved to that monitor and maximized - the same
# SetWindowPos step move_window_to_monitor runs, which is what he asked for.
# 'strip': the search is cleaned, the window stays where it opened.
# 'off' (any other value): the whole argument is searched (the old behaviour).
YOUTUBE_MONITOR_ARG = "honor"

# ─── Prompt v3 core (v3 overhaul W03, 2026-10-27) ────────────────────────
# PROMPT_DIRECTIVE_V3 (bool): the wording of the prompt rules the local
# model obeys, as one switch. True: an [ACTION] token is a REQUEST, not a
# result (nothing after a reading token, no "done" before the result is
# in); the model SEARCHES when a fact is volatile or sir says look up; it
# looks down the ACTION INDEX before saying "I can't" / "no way to check";
# the few-shot examples carry their tokens and no invented figures; the
# guard header gets its blank line; the print-status example names
# how_is_the_print. False: the previous text, byte for byte
# (bobert_companion._LOCAL_MODE_DIRECTIVE_V2 and core/prompts.py with its v3
# swaps skipped). Read once at import, so a
# flip applies on the next start; the stable prefix then prefills cold once.
# Default ON since 3.0.0: the fair prompt gate (PLAN.md "FAIR PROMPT GATE
# RESULT", gemma4:26b, 134 items, seeds 42/43/44) with all three prompt
# flags on: mean golden 90.1% -> 94.0%, better on all 3 seeds, unverified
# claims 3 -> 0, stable prompt 43,875 -> 40,815 chars.
PROMPT_DIRECTIVE_V3 = True

# ─── Prompt v3 routed sections (v3 overhaul W07, 2026-10-27) ─────────────
# PROMPT_ROUTED_V3 (bool): fixes the wrong-but-registered choices the prompt
# itself teaches. True: click targets are the distinctive words only (UI
# AUTOMATION); "the verb decides" and "turn on all ..." in SMART HOME;
# open_url only for a URL sir said or a site you are sure of; the MULTI-MONITOR
# section leads with PLAY = youtube_play then move_window_to_monitor; one
# teaching line each for "pause the video" and "read the results"; the ACTION
# INDEX names search_my_files and whats_using_bandwidth (they were dropped as
# aliases of rag_search / network_usage); the session-summaries block is
# framed as background. False: the previous text, byte for byte. Read once
# at import, so a flip applies on the next start.
# Default ON since 3.0.0: the fair prompt gate (PLAN.md "FAIR PROMPT GATE
# RESULT", gemma4:26b, 134 items, seeds 42/43/44) with all three prompt
# flags on: mean golden 90.1% -> 94.0%, better on all 3 seeds, unverified
# claims 3 -> 0, stable prompt 43,875 -> 40,815 chars.
PROMPT_ROUTED_V3 = True

# ─── Prompt diet and canonical index (v3 overhaul W12, 2026-10-27) ───────
# PROMPT_INDEX_CANON (bool): the stable prompt was 45.5k characters: the
# "Signature phrases" list repeated what the 20-line pool and the phrasebook
# already carry, the ACTION INDEX named every near-duplicate (8 pause / next
# names, 11 play / video, 12 smart-home lists, `list_schedule` next to
# `list_schedules`, ...) and ~39 rare or setup lines, and voice turns reached
# 15.5k of 16.4k tokens, so the prompt-budget dropped long-term memory five
# times. True: (1) the "Signature phrases" block is cut (the "Minimal
# acknowledgements" lines stay); (2) the ACTION INDEX shows one visible name
# per job - the duplicates in core/action_aliases.HIDDEN_DUPLICATES stay
# registered, keep their risk tiers and still run when the model says them,
# they are only not listed; (3) rare / setup capability lines collapse into a
# few routed lines that name the capability, not each action (the full lines
# arrive with the turn that names it). False: the previous prompt, byte for
# byte. Read once at import, so a
# flip applies on the next start; the stable prefix then prefills cold once.
# Default ON since 3.0.0: the fair prompt gate (PLAN.md "FAIR PROMPT GATE
# RESULT", gemma4:26b, 134 items, seeds 42/43/44) with all three prompt
# flags on: mean golden 90.1% -> 94.0%, better on all 3 seeds, unverified
# claims 3 -> 0, stable prompt 43,875 -> 40,815 chars.
PROMPT_INDEX_CANON = True

# ─── Night quieting (core/night_quiet.py) ────────────────────────────────
# NIGHT_QUIET_ENABLED — the master switch for everything that changes how
# JARVIS sounds at night because of the CLOCK alone: the 'hushed_late' voice
# from 23:00 (gain 0.55), the late-night tone and mood from 22:00 (a quieter,
# slower voice and one-sentence replies), the time-only 'tired' read, the
# prompt's "a late hour means quietly stressed" rule, the "we've been at this
# a while" late-hour nudge, the 23:00-07:00 hold on his other proactive lines
# once you have been silent for 30 minutes, the softer wake greeting and its
# 01:00-04:59 "Still up, sir?", the 01:00-04:59 spoken remark about the hour,
# and night-owl mode switching itself on at 23:00. False = his voice, reply
# length and proactive speech at night are the same as in the daytime. What
# you ask for still works: "night owl on", or telling him you are tired. Set
# via user_settings.json; applies on the next start.
NIGHT_QUIET_ENABLED = True

# HUMOR_MODE — how much edge JARVIS's wit carries. "dry" (default) = the
# existing understated butler wit. "sarcastic" = adds a prompt block that lets
# roughly one casual reply in three carry a light, affectionate jab at sir (never
# in extra-calm mode, when he sounds stressed, on bad news/safety/health/money/
# family/grades/deadlines, or with guests listening) and raises the [wry] cadence
# to about one casual reply in four. Anything else is treated as "dry". Set via
# user_settings.json; applies to the next prompt build.
HUMOR_MODE = "dry"

# ─── Stressed-mood reflex (core/tone_detector, core/emotion_tracker,
#     adapters/voice_mood_response; v3.0.10) ─────────────────────────────
# Live 2026-10-28 22:33:59 and 2026-10-29 18:53:36-18:57:07: six turns were
# labelled 'stressed' on one swear word alone ("[emotion] stressed
# (phrase=<swear> excl=0 clipped=False)"), two of them "Jarvis, say <a
# swear>". Each one muted his proactive lines for 15 min, sent "dim all
# lights to 15% warm 2700K" (the plugs cannot dim: 20-41 s later it came back
# as a "Status, sir - ..." read of every device) and told the model "dimming
# is already in motion" and to open with "Understood, sir. I'll keep it
# brief." A real 'stressed' label still mutes proactive lines for 15 min.
# VOICE_MOOD_SWEAR_ALONE_STRESSED (bool) - False (default): one swear word
#   with no other stress sign (no '!', not a clipped command, no stress word
#   such as "stop" / "ugh", no loud or fast voice) is not stress. True: it is
#   (the old rule).
VOICE_MOOD_SWEAR_ALONE_STRESSED = False
# VOICE_MOOD_QUOTED_WORDS_IGNORED (bool) - True (default): in a "say /
#   repeat / quote X" request ("Jarvis, say <X>", "repeat after me <X>",
#   "have him say <X>") the words are the line to say and carry no mood, the
#   same as "say that again". False: they count like any other words (the
#   old behaviour).
VOICE_MOOD_QUOTED_WORDS_IGNORED = True
# VOICE_MOOD_CALMING_LIGHTS - the lights reflex on a 'stressed' label.
#   'off'      (default) no smart-home call at all;
#   'dimmable' a dim is sent only when the device catalog lists a light that
#              can dim and something can reach it (a controller skill and a
#              LAN address or Alexa entity), at most once per 15 min. NOT
#              yet proven on this hardware: it still sends the generic "dim
#              all lights" (which can end in a status read), so the prompt
#              never claims the lights are dimming;
#   'legacy'   the old path exactly: a dim on every stressed turn whenever
#              the catalog has any device.
#   Anything else reads as 'off'. Applies on the next stressed turn.
VOICE_MOOD_CALMING_LIGHTS = "off"
# VOICE_MOOD_HONEST_ADDENDUM (bool) - True (default): the stressed prompt
#   note asks for a short, calm reply with no canned opener, and mentions the
#   lights only when a dim was really sent this turn. False: the old note
#   exactly (the "Understood, sir. I'll keep it brief." opener and "dimming
#   is already in motion").
VOICE_MOOD_HONEST_ADDENDUM = True

# ─── Timesheet-hours reminder (skills/hours_reminder.py) ─────────────────
# Pay periods run Monday-Sunday, two weeks at a time, and the hours for a
# period can only be entered once it has ended. On the Monday a period ends
# JARVIS says "time to put in your hours for <Monday> to <Sunday>", and
# "is it hours week?" / "when do I put in my hours" are answered from the same
# calendar.
# HOURS_REMINDER_ENABLED — False = no Monday reminder (the questions still
#   answer). Applies on the next start.
# HOURS_REMINDER_ANCHOR — "YYYY-MM-DD": the first day (a Monday) of ANY one
#   pay period; every period is a whole number of 14-day steps from it. A
#   date that is not a Monday counts as the Monday of its own week.
# HOURS_REMINDER_TIME — "HH:MM" local time of the Monday reminder.
HOURS_REMINDER_ENABLED = True
HOURS_REMINDER_ANCHOR = "2026-09-28"
HOURS_REMINDER_TIME = "09:00"

# ─── Night-owl mode (skills/night_owl_mode.py) ───────────────────────────
# NIGHT_OWL_AUTO — at 23:00 JARVIS switches night-owl mode on by himself
# until 06:00: a voice about 15% quieter and about 5% slower, replies kept to
# one short sentence, no "thinking" filler clip, non-essential announcements
# (weather, news, banter, wellness, anticipation, screen-watch) held, and the
# overlay dimmed. False stops the AUTOMATIC switch-on only; "night owl on" /
# "night owl off" by voice still work. NIGHT_QUIET_ENABLED = False stops it
# too. Set via user_settings.json; applies on the next start.
NIGHT_OWL_AUTO = True


# ─── Focus mode / do-not-disturb (skills/focus_mode.py) ────────────────
# FOCUS_MODE_ENABLED — makes the do-not-disturb "focus mode" FEATURE available
#   (the voice actions focus_mode_on / focus_mode_off / whats_missed and the
#   proactive_announce gate that holds unsolicited announcements while focused).
#   The FEATURE being available does NOT mean the mode is engaged: focus mode
#   always starts OFF at boot and is only turned on by an explicit command
#   ("focus mode on", "do not disturb", "quiet mode"). This knob is a global
#   kill-switch — set False and the gate in bobert_companion.proactive_announce
#   short-circuits to a no-op (announcements are never held) so a bad focus
#   state can never silence JARVIS. When focus mode is active, ONLY unsolicited
#   proactive speech is held; wake-word + direct command responses (which call
#   _speak, not proactive_announce) are never affected. Overridable via
#   data/user_settings.json like every other flag.
FOCUS_MODE_ENABLED = True


# ─── Audio capture (VAD + sample rate) ─────────────────────────────────
# 2026-05-30 [self-heal]: lowered 0.010 → 0.008 so VAD still trips after
# AEC's duck gain (now 0.7) shaves the input by ~30% during JARVIS's own
# playback. Was previously catching live speech post-AEC-attn at 0.007 and
# falling under the 0.010 floor, producing the "VAD never tripped" stall.
VAD_THRESHOLD = 0.008              # mic RMS for speech; raise to ignore noise
SILENCE_SECS  = 1.4                # seconds of quiet before processing
SAMPLE_RATE   = 16000              # mic capture sample rate (Hz)
# VAD floor (v3.0.26, core/capture_chain.py). VAD_THRESHOLD sat on the room's
# own floor (idle chunks 0.004-0.008 in the 11-13..11-17 logs), so ~5,800
# noise captures in two days were decoded. The START of a main-loop listen's
# capture (never an in-turn capture, never its end-of-speech silence count)
# now needs max(VAD_THRESHOLD, min(VAD_THRESHOLD x VAD_FLOOR_MAX_RATIO,
# VAD_FLOOR_FACTOR x the 20th-percentile RMS of the last ~60 s of idle
# chunks)) - VAD_THRESHOLD itself until ~10 s of idle audio was measured, and
# around JARVIS's own playback (the AEC duck note above). The cap: the
# quietest of 76 logged owner turns peaked at 0.0104; 1.25 x 0.008 = 0.010.
#   VAD_FLOOR_MODE  'on' | 'shadow' (default until one live day shows 0
#                   "of them turns" on the line: VAD_THRESHOLD starts every
#                   capture; the 10-minute "[vad-floor]" line counts the
#                   captures 'on' would not have started and how many became
#                   turns) | 'off' (no floor, no counting)
# VAD_START_CONFIRM_CHUNKS: chunks in a row over the start threshold before a
#   capture starts (the pre-roll keeps the onset). 1 = today's (default; the
#   "[vad-floor]" line counts one-chunk trips and how many became turns); 2 =
#   a lone click or knock no longer starts a capture.
VAD_FLOOR_MODE           = "shadow"
VAD_FLOOR_FACTOR         = 2.5
VAD_FLOOR_MAX_RATIO      = 1.25
VAD_START_CONFIRM_CHUNKS = 1


# ─── Double-clap trigger (skills/clap_trigger.py, core/clap_detector.py) ─
# CLAP_TRIGGER_ENABLED — when True, two sharp claps ~0.15-0.7 s apart with
#   nothing else loud around them run the clap routine. It listens through the
#   main loop's mic fan-out (add_record_tap) — never a second stream — so it
#   only hears while JARVIS is listening, never while he speaks (his own
#   playback is gated out too), never on staging. ON by default since
#   2026-10-12 (owner decision; the default routine is only "You rang, sir?");
#   "clap trigger off" / "turn on the clap trigger" toggle it live and persist it.
# CLAP_TRIGGER_ACTION — what a double clap runs. Default "acknowledge" = just
#   "You rang, sir?" (2026-10-02 review: a mechanical key's click can pass for a
#   clap, so until you have heard it answer only your claps a false trigger
#   costs one line). "predictive_morning_setup" = the morning workspace setup
#   (Chrome + Apple Music, Teams, master volume ~30%); "morning_briefing" = the
#   briefing. Those are the ONLY routines a clap runs (an allow-list): any other
#   name is refused out loud. "Clap trigger runs the morning setup" by voice
#   sets it too.
# CLAP_TRIGGER_WAKE — "clap to wake": a double clap while asleep / in standby
#   wakes JARVIS and runs the routine. Off = claps are ignored while asleep.
#   Claps are ignored during the quiet hours (PHONE_PING_QUIET_START-END), in
#   focus mode, in game mode, while the camera sees the TV on, and while music,
#   a video or anything else is playing on the speakers.
# CLAP_TRIGGER_COOLDOWN_S — minimum gap between two routines.
# CLAP_TRIGGER_MIN_PEAK — how loud a clap must be at the mic (peak sample,
#   0..1 full scale). Lower it if "clap trigger status" says your claps peak
#   below it; raise it if knocks across the room fire it.
CLAP_TRIGGER_ENABLED = True
CLAP_TRIGGER_ACTION = "acknowledge"
CLAP_TRIGGER_WAKE = False
CLAP_TRIGGER_COOLDOWN_S = 60.0
CLAP_TRIGGER_MIN_PEAK = 0.12
# CLAP_MEDIA_WIDE (bool, v3.0.11; skills/clap_trigger, bobert_companion.
#   _clap_media_recent) - live 2026-11-05 11:05:19: a double clap fired 25 s
#   after the room-music detector said "music ended" (it came back at 11:05:55),
#   in a gap the media checks could not see. True: a clap is also ignored while
#   the music gate's PC-audio reading says playing, while the media hold is on,
#   and for CLAP_MEDIA_LINGER_S after that reading last said playing. With nothing
#   playing a clap still fires. False: only the checks at the moment of the clap.
CLAP_MEDIA_WIDE = True
CLAP_MEDIA_LINGER_S = 30.0
# CLAP_ACK_PASS_HOLDS_S (seconds, 2026-11-17; core/owner_presence.SUMMONED_RULES,
#   bobert_companion._summoned_pass) - live 11-16/11-17: 15 claps ran the
#   routine, 4 got "You rang, sir?"; 11 answers waited behind the 45 s room-talk
#   hold and were dropped at their 10 s age ("too old to say (clap; clap_ack").
#   For this long after it is queued, a clap's answer passes the ROOM-TALK hold
#   only, and only while a face or his voice says he is here and no music or
#   media is playing or played in the last 10 s (re-read when it is spoken: the
#   room-music detector lags a clap). Never "owner away", "media playing" or
#   "gaming". 0 = it waits like any line (and expires), as before. Applies on
#   the next start.
CLAP_ACK_PASS_HOLDS_S = 10.0


# ─── Phone pings (core/phone_ping.py, skills/phone_bridge.py) ──────────
# JARVIS texts your phone ONLY when something needs you, through the phone
# bridge (Telegram / ntfy / Pushover in .env). With no bridge configured every
# ping is a no-op and the boot log says so once; "how do I connect my phone"
# walks you through the @BotFather steps.
# PHONE_PING_ENABLED — the master switch for print / confirmation / robot
#   pings and the summary. On by default, but it does nothing until a backend
#   can send an unsolicited message (a Telegram token AND your
#   TELEGRAM_USER_ID, or an ntfy topic, or Pushover). "turn off phone pings" /
#   "turn on phone pings" flip it live and save it. Guard alerts are NOT under
#   it: they have their own switch, PHONE_PING_SECURITY.
# PHONE_PING_PRINT — a print finished, failed (not one you cancelled), or
#   paused with an error.
# PHONE_PING_CONFIRM — OFF by default: a confirmation YOU asked for and left
#   unanswered while away. A confirmation lapses after 45 s (nothing runs), so
#   this is a heads-up that it did not happen, not a question (the action's
#   NAME only, never its argument).
# PHONE_PING_SECURITY — a guard-mode alert. Its own switch: "phone pings off"
#   does not stop it. Critical: it ignores quiet hours, focus mode and the
#   hourly cap (it has its own ceiling of 20 an hour).
# PHONE_PING_ROBOT — a robot event a skill reports with
#   skill_utils["ping_phone"]("robot", ...).
# PHONE_PING_SUMMARY — a once-a-day digest at PHONE_PING_SUMMARY_TIME ("07:30"
#   = a morning summary, "22:00" = a nightly one). Off by default. While it is
#   on it also carries what quiet hours held back.
# PHONE_PING_MAX_PER_HOUR — ordinary pings in any rolling hour.
# PHONE_PING_QUIET_START / _END — "HH:MM", local time; ordinary pings are held
#   and sent as one message when quiet hours end. Equal values = no quiet hours.
#   Overnight mode ("goodnight", while its flag is set) counts as quiet hours
#   too. The double-clap trigger ignores claps in this window as well.
# PHONE_PING_AWAY_MIN — an ordinary ping waits until you have said nothing to
#   JARVIS — and, while he is awake and talking, typed or moved the mouse —
#   for this many minutes (he already told you out loud); 0 = ping even while
#   you are talking to him.
# PHONE_PING_CONFIRM_AFTER_MIN — how old an unanswered confirmation must be
#   before it may ping (it also needs you away, above).
PHONE_PING_ENABLED = True
PHONE_PING_PRINT = True
PHONE_PING_CONFIRM = False
PHONE_PING_SECURITY = True
PHONE_PING_ROBOT = True
PHONE_PING_SUMMARY = False
PHONE_PING_SUMMARY_TIME = "07:30"
PHONE_PING_MAX_PER_HOUR = 6
PHONE_PING_QUIET_START = "23:00"
PHONE_PING_QUIET_END = "07:00"
PHONE_PING_AWAY_MIN = 10.0
PHONE_PING_CONFIRM_AFTER_MIN = 2.0


# ─── Discord bridge (core/discord_bridge.py, skills/phone_bridge.py) ────
# JARVIS DMs you on Discord and you DM the bot to talk to him (each DM is
# handled like a typed command and answered in the same DM). The bot token and
# YOUR Discord user id come ONLY from the environment (DISCORD_BOT_TOKEN,
# DISCORD_OWNER_ID), never from this file; with either missing everything
# here is inert. Only DMs from your id are acted on. Walk-through:
# docs/DISCORD_SETUP.md.
# DISCORD_ENABLED — master switch for sending AND listening.
# DISCORD_INBOUND — listen for your DMs (off = alerts out only).
# DISCORD_NTFY_FALLBACK_ONLY — alerts go to Discord first and ntfy only when
#   the Discord send fails. Off = send to both.
DISCORD_ENABLED = True
DISCORD_INBOUND = True
DISCORD_NTFY_FALLBACK_ONLY = True


# ─── Capture auto-gain (quiet-mic normalization before Whisper) ────────
# CONSERVATIVE input normalization applied to the recorded float32 buffer
# right BEFORE faster-whisper sees it, on BOTH the normal turn and the
# standby/wake path. A quiet mic records speech at a low peak RMS
# (~0.01–0.06) where Whisper returns an EMPTY string, so the wake word
# "JARVIS" is never heard. This boosts such audio toward a usable level
# WITHOUT touching already-good audio.
#
# The helper apply_capture_auto_gain() is a pure no-op unless the captured
# peak RMS sits in the band (NOISE_FLOOR, TARGET_PEAK):
#   • peak ≥ TARGET_PEAK            → already loud enough, gain 1.0 (untouched)
#   • peak ≤ NOISE_FLOOR            → pure silence/room hiss, gain 1.0 (so we
#                                     never amplify noise into Whisper
#                                     hallucinations)
#   • NOISE_FLOOR < peak < TARGET   → gain = min(MAX, TARGET/peak), hard-clipped
#                                     to [-1, 1] to prevent overflow distortion.
# Read live via `core.config` so the Settings GUI / user_settings.json
# override path reaches them.
CAPTURE_AUTO_GAIN_ENABLED     = True
CAPTURE_AUTO_GAIN_TARGET_PEAK = 0.25   # boost quiet audio up toward this peak
CAPTURE_AUTO_GAIN_MAX         = 10.0   # never multiply by more than this
CAPTURE_AUTO_GAIN_NOISE_FLOOR = 0.005  # peak ≤ this = silence; never amplify
# CAPTURE_AUTO_GAIN_BASIS (v3.0.26): what the gain is computed FROM.
#   'clip' (default) the loudest 64 ms chunk of the clip being boosted (the
#          noise-suppressed, AGC'd clip STT hears); the raw peak still guards
#          silence (NOISE_FLOOR above). Then a soft limiter, not a hard clip.
#   'raw'  the old rule: TARGET / the RAW capture peak, applied to the
#          already AGC'd clip (up to 8x), then hard-clipped - 3,725 of 5,773
#          logged decisions sat at x10 (11-13..11-17).
CAPTURE_AUTO_GAIN_BASIS       = "clip"
# VOICE_ID_CLIP (v3.0.26): the audio voice-ID scores for a turn (follow-up
# window, learn gate, media / room-TV / music gates, the ambient learner).
#   'raw' (default) the capture's frames BEFORE noise suppression / AGC - the
#         form the voiceprint was enrolled from (get_mic_buffer is raw);
#         the echo-cancelled copy while MEDIA_AEC_MODE cancels;
#   'processed' the old clip: STT's noise-suppressed, AGC'd copy (his own
#         wake turns scored a median 0.69 against the 0.72 match line).
# STT always hears the processed clip; only the voice check changes.
VOICE_ID_CLIP                 = "raw"


# ─── Audio processor tuning (AEC fallback + AGC flatness gate) ─────────
# 2026-05-30 [self-heal]: extracted from core/audio_processor.py defaults
# so they can be tuned without editing the module. The diagnostic that
# raised this fix flagged the prior 0.4 duck-gain as the most likely
# culprit — ducking 60% of the mic on every TTS spillover knocked normal
# speech below VAD_THRESHOLD whenever JARVIS had recently spoken.
#
# AEC_DUCK_GAIN — fallback echo-suppression gain applied when JARVIS
# played audio within the last 150 ms and the WebRTC APM isn't available.
# 0.7 = 30% attenuation (preserves user speech); 0.4 was too aggressive.
AEC_DUCK_GAIN = 0.7

# AGC_FLATNESS_{MIN,MAX} — bounds on the AGC's spectral-flatness gate.
# The smoothed flatness drifts under long silence-then-noise patterns and
# can eventually pin the gate closed (no gain applied → VAD never trips).
# Clamping keeps it inside the sigmoid's usable band so gain recovers.
AGC_FLATNESS_MIN = 0.20
AGC_FLATNESS_MAX = 0.80

# MIC_SILENT_WARN_SECONDS — how long record_speech can poll chunks where
# the raw mic RMS is effectively zero before emitting a one-time silent-
# mic warning. Distinguishes "user is silent" from "mic is hardware-dead".
MIC_SILENT_WARN_SECONDS = 30.0

# MIC_SILENT_REOPEN_FIRST (2026-11-21, overhaul speech-mic-silent-rearm point
# d): before the silent-mic warning is spoken, record_speech asks for ONE
# automatic reopen of the microphone stream (the mic bus reopens on the same
# device; a per-capture stream ends the idle listen so the next one opens
# fresh) and warns only if the mic is still silent for
# MIC_SILENT_REOPEN_GRACE_S of LISTENED time after it. Never while JARVIS is
# speaking or during a capture; at most one automatic reopen per device per
# re-warn window. False = the v3.0.26 behaviour exactly (warn at once).
MIC_SILENT_REOPEN_FIRST = True
MIC_SILENT_REOPEN_GRACE_S = 20.0


# ─── Cameras (multi-camera attention tracking) ─────────────────────────
# "primary" camera tracks face position precisely (eyes follow you).
# Side cameras only fire when ONLY they see the face — the robot looks
# toward that camera's direction, so when you turn to a different
# monitor the robot's eyes turn with you. look_x / look_y are where
# the robot should aim its eyes (0.0–1.0) when this camera is the only
# one that can see your face. Ignored for primary.
#
# "name" (OPTIONAL) — a case-insensitive substring of the DirectShow device
# friendly name (as `python bobert_companion.py --list-cameras` prints it).
# When present, _open_capture resolves the LIVE index by that name at open time
# (via pygrabber) and PREFERS it over the static "index" — so a USB
# re-enumeration that shuffles the indices (the mic-shuffle bug class) can't
# silently point the face tracker at the WRONG camera. The static "index" is the
# FALLBACK used only when the name doesn't resolve (pygrabber missing / device
# unplugged). Omit "name" to keep the historical pure-index behaviour. Set it to
# the owner's two webcams so a re-plug keeps tracking the right one.
CAMERAS = [
    # Shipped default: one generic webcam at the first capture index. Set the
    # real list in data/user_settings.json (CAMERAS) - give each entry a "name"
    # (lower-case substring of its DirectShow name) so a USB re-plug that
    # shuffles the indices still resolves to the right device; the "index" is
    # only the fallback when the name does not resolve. Kinect is handled
    # separately (KINECT_AS_CAMERA/presence) and is not listed here.
    # `python bobert_companion.py --list-cameras` prints the names and indices.
    {"index": 0, "label": "Webcam", "primary": True, "look_x": 0.5, "look_y": 0.5},
]

# CAMERA_BACKEND — which OpenCV capture backend actually opens a camera:
# "msmf" (Media Foundation, the default since 2026-09-05) or "dshow"
# (DirectShow, the historical behaviour). Override for one run with the env var
# JARVIS_CAMERA_BACKEND.
#
# DirectShow LEAKS. Measured on this rig 2026-09-05, 25 open/read/release
# cycles per figure, each in a fresh process, 1280x720 requested:
#     Example Webcam C960   CAP_DSHOW  +4.58 OS threads  +479 handles  per cycle
#     Example Webcam C960   CAP_MSMF   -0.21 OS threads    +0.97       per cycle
#     USB 2.0 Cam  CAP_DSHOW  +4.55 OS threads  +479 handles  per cycle
#     USB 2.0 Cam  CAP_MSMF   -0.18 OS threads    +1.06       per cycle
# The DirectShow threads are owned by mfksproxy.dll and are never reclaimed —
# the same leak v2.0.101 gated in the ENUMERATION path, reappearing in the OPEN
# path where no gate can help. A DEAD index costs +103 handles under DirectShow
# and +0 under Media Foundation, so index sweeps pay it too.
#
# The indices below are still DIRECTSHOW indices: the two backends enumerate
# DIFFERENT lists (DirectShow 0=USB 2.0 Camera 1=Kinect 2=ExampleCam 3=OBS Virtual
# Camera; Media Foundation 0=Kinect 1=USB 2.0 Camera 2=ExampleCam, no OBS at all),
# so core/camera_backend.py TRANSLATES at open time — by device NAME where
# CAMERAS supplies one. Do NOT hand a raw CAMERAS index to CAP_MSMF; on this
# rig that repoints index 0 from the USB webcam to the Kinect.
CAMERA_BACKEND            = "msmf"

# Camera probe — if CAMERAS fails to open, sweep indices 0..MAX-1 and
# rewrite CAMERAS with whatever's actually plugged in. cv2.CAP_DSHOW
# retries internally for ~26s on a missing index, so each probe is
# capped by CAMERA_PROBE_TIMEOUT_SEC.
CAMERA_PROBE_ENABLED      = True
CAMERA_PROBE_MAX          = 12     # probe indices 0..MAX-1
CAMERA_PROBE_TIMEOUT_SEC  = 3.0    # per-index hard timeout

# THE CAMERA OPEN GATE (core/camera_gate.py, 2026-09-29). Every camera and
# Kinect open in JARVIS asks one gate first. Measured live 2026-09-29: the
# owner's chained USB hubs reset ~once a minute while JARVIS kept reopening
# cameras after failures, and not once while nothing opened a camera or after
# JARVIS stopped. All three are floats on purpose (an int default would make
# _apply_user_settings truncate a saved 12.5 to 12). Apply on the next start.
#
# CAMERA_REOPEN_MAX_BACKOFF_S — ceiling of the per-camera retry ladder after a
#   failed open or a read-failure recovery: 30 -> 60 -> 120 -> 300 -> 600 s.
#   The ladder resets only after 60 s of uninterrupted healthy frames.
#   0 disables the ladder (not recommended).
CAMERA_REOPEN_MAX_BACKOFF_S = 600.0
# USB_STORM_COOLDOWN_S — the circuit breaker. When >=2 cameras (or a camera and
#   an audio device) drop within ~10 s, or >=3 camera opens fail across >=2
#   devices within 60 s, JARVIS treats it as a USB bus event and opens NO
#   camera and NO Kinect for this long (doubling on a repeat within the hour,
#   capped at 60 min). Streams already running are left alone. 0 disables it.
USB_STORM_COOLDOWN_S        = 600.0
# CAMERA_STORM_PROBATION_S — (v2.0.132) for this long after a cool-down ends
#   (and for 60 s after any reopen while that storm chain is live), ONE camera
#   drop - gone from the device list, a read-failure burst, or an audio device
#   vanishing - re-trips the breaker at once with the doubled cool-down.
#   Measured 2026-09-29: a webcam reopened 18 s after the first cool-down reset
#   the hub twice and nothing re-tripped. 0 disables the probation.
CAMERA_STORM_PROBATION_S    = 180.0
# CAMERA_CULPRIT_WINDOW_S / CAMERA_CULPRIT_THRESHOLD — (v2.0.132) a USB bus
#   event that begins within CAMERA_CULPRIT_WINDOW_S of ONE device's stream
#   start is a strike against that device; CAMERA_CULPRIT_THRESHOLD strikes
#   within an hour QUARANTINE it for the rest of the session (JARVIS says so
#   once and never opens it on its own again; "use the left webcam again"
#   lifts it). Measured 2026-09-29: one webcam's stream starts reset the hub
#   8 of 10 times, its sibling on the same hub 0 of 10. Either one at 0
#   disables the quarantine. The threshold is a count, so it is an int.
CAMERA_CULPRIT_WINDOW_S     = 5.0
CAMERA_CULPRIT_THRESHOLD    = 2
# CAMERA_DIES_ON_OPEN_RETRY_S — (R11) a camera or Kinect whose stream dies
#   within 15 s of each of 3 opens in a row (it drops out a few seconds after
#   each start - when it leaves the bus, usually its power supply) is retried
#   only this often, doubling to at most an hour, instead of every 10
#   minutes. JARVIS says so once per session; a reopen that streams normally,
#   or "use the Kinect again", puts it back at once. Measured 2026-10-02: the
#   Kinect streams ~6 s, then drops off USB ~7.5 s after it is switched on,
#   whatever reads it and on any port. 0 disables it.
CAMERA_DIES_ON_OPEN_RETRY_S = 1800.0
# CAMERA_OPEN_MIN_GAP_S — two different JARVIS components (face tracker, boot
#   probe, self-diagnostic, side tiles, Kinect bridge) never open the same
#   device less than this far apart. 0 disables the gap.
CAMERA_OPEN_MIN_GAP_S       = 10.0
# CAMERA_FIRST_OPEN_WAIT_S — the face tracker's FIRST camera open waits until
#   the boot has settled: the main loop is listening and the microphone stream
#   is open (2026-11-16). Measured on the Dell, both first v3 boots (11-06 and
#   11-16): the webcam's first open sat ~3.5 min inside the camera driver, and
#   for exactly that long the main thread could not get through the boot line
#   (11-16: stuck inside the DLL load of scipy, imported by noisereduce for the
#   TTS preset; 11-06: inside the boot line's playback), so the voice, the mic
#   and the hand tracking all waited. With the camera second he can talk at
#   once and the camera joins when its driver is ready. Never waits longer than
#   this many seconds in all; 0 = open at once (the old order).
CAMERA_FIRST_OPEN_WAIT_S    = 45.0
# FACE_TRACK_IDLE_AFTER_S / FACE_TRACK_IDLE_HZ — the face detector's idle
#   cadence (2026-10-28). The Haar cascade passes cost ~1 CPU-second per
#   1280x720 frame with nobody in it (measured: 3.5 of the process's 4.1
#   idle cores were this, at night, owner asleep). Once no camera has seen a
#   face for FACE_TRACK_IDLE_AFTER_S the detector runs FACE_TRACK_IDLE_HZ
#   times a second on each camera instead of on every frame; the first hit restores every-
#   frame detection. Camera reads and the HUD preview are unchanged. 0 for
#   either value = never back off (today's behaviour).
FACE_TRACK_IDLE_AFTER_S     = 15.0
FACE_TRACK_IDLE_HZ          = 1.0
# FACE_DETECT_FAST_* — the cheaper at-desk face detector (2026-10-28,
#   core/face_detect_fast.py): the same Haar passes on a frame shrunk to
#   FACE_DETECT_FAST_WIDTH px, searching only for faces at least
#   FACE_DETECT_FAST_MIN_FRAC of the width (presence needs 0.07).
#   MODE "off" = full resolution only (the old path); "shadow" = full
#   resolution decides and 1 in FACE_DETECT_SHADOW_EVERY_N detections also
#   runs the cheap path, logging agreement (counts + ms, no images) every
#   FACE_DETECT_SHADOW_REPORT_N samples; "on" = the cheap path decides.
#   "off" by default since v3.0.26: the shadow run is over (1,123 reports,
#   33,690 samples 11-13..11-17: the cheap path agreed on presence only 76 %
#   of the time, mostly missing faces, and was barely faster - 44.7 vs 46.7
#   ms mean of the medians), so it only cost CPU and log lines.
FACE_DETECT_FAST_MODE       = "off"
FACE_DETECT_FAST_WIDTH      = 640
FACE_DETECT_FAST_MIN_FRAC   = 0.05
FACE_DETECT_SHADOW_EVERY_N  = 20
FACE_DETECT_SHADOW_REPORT_N = 30
# HAND_TRACK_FACE_DETECT_HZ / HAND_TRACK_FACE_BUSY_S — face detection slows
#   while the hand tracker sees a hand (2026-11-16, his "hand tracking's not
#   working ... it's spotty" on the Dell). Measured live there: with his face in
#   view the every-frame detector kept the JARVIS process at 6.2 of the Dell's
#   12 threads (CPU 82 %), the hand tracker got 0.8, and the hand mouse kept
#   letting go ("the hand left the view"). While a hand was seen within the last
#   HAND_TRACK_FACE_BUSY_S seconds, the detector runs at most
#   HAND_TRACK_FACE_DETECT_HZ times a second per camera (he is plainly there);
#   the idle back-off above still applies when it is slower. 0 for either value
#   = every frame (the old behaviour). Machine-local (HAND_ prefix).
HAND_TRACK_FACE_DETECT_HZ   = 1.0
HAND_TRACK_FACE_BUSY_S      = 3.0

# Processes that commonly hold exclusive locks on webcams. If the probe
# finds zero cameras, we scan for these and surface them so the user
# knows what to close.
CAMERA_LOCK_PROCESSES = {
    "teams.exe", "ms-teams.exe", "msteams.exe",
    "zoom.exe", "cpthost.exe",
    "obs64.exe", "obs32.exe", "obs.exe",
    "skype.exe", "skypeapp.exe",
    "discord.exe", "discordcanary.exe", "discordptb.exe",
    "webex.exe", "webexmta.exe", "atmgr.exe",
    "slack.exe",
    "googlemeet.exe", "meet.exe",
    "manycam.exe", "snapcamera.exe", "facerig.exe", "vmix.exe",
    "logi capture.exe", "logitune.exe", "logioptionsplus.exe",
    "windowscamera.exe", "cameraapp.exe",
    "nvbroadcast.exe", "nvidia broadcast.exe",
}


# ─── Xbox Kinect v2 sensor (opt-in; all default False) ─────────────────
# The Kinect v2 adds true skeleton-based room presence, head-position gaze,
# a 1080p color camera, plus depth + infrared (night-vision) streams. It is
# OFF by default — it's a camera + microphone array pointed at the room, so
# every Kinect capability is opt-in and privacy-conscious. The bridge
# (audio/kinect_bridge.py) never opens the sensor unless KINECT_ENABLED is
# True. Flip these here (or via the matching JARVIS_* env override) to use it.
#
# KINECT_ENABLED — master switch. When False the bridge short-circuits every
#   accessor and never touches pykinect2 / the Kinect Runtime. Set True to let
#   the bridge open the sensor (Color | Body | Depth | Infrared).
KINECT_ENABLED = False
# KINECT_AS_CAMERA — when True, the face-tracking loop uses the Kinect's 1080p
#   color stream as a face-tracking camera (a KinectCapture stands in for
#   cv2.VideoCapture). Leave False to keep using the configured USB webcams; an
#   explicit CAMERAS entry with {"type": "kinect"} also opts a slot in.
KINECT_AS_CAMERA = False
# KINECT_PRESENCE_ENABLED — when True, the face-tracker skill merges real
#   skeleton presence (body count + head-facing) from the Kinect into its
#   gaze/presence state, beating the Haar-cascade guesswork when the sensor
#   can see the room.
KINECT_PRESENCE_ENABLED = False
# KINECT_PRESENCE_STANDBY — when True (and presence is enabled), JARVIS drops
#   to standby after the room has been empty for a sustained window. Off by
#   default so the sensor never silences JARVIS unless you ask it to.
KINECT_PRESENCE_STANDBY = False
# KINECT_PRESENCE_WAKE — when True (and presence is enabled), JARVIS clears
#   standby the moment a person reappears in the Kinect's view. Off by default.
KINECT_PRESENCE_WAKE = False
# KINECT_GAZE_ENABLED — when True, the Kinect becomes the PRIMARY "which monitor
#   am I looking at" signal: the face-tracker skill reads the nearest body's
#   head/shoulder facing YAW from the Kinect (audio.kinect_bridge.get_head_yaw)
#   and maps it to a monitor via the MONITORS layout, so which-monitor works with
#   BOTH WEBCAMS OFF. The legacy two-webcam look_x heuristic stays as a graceful
#   FALLBACK for when the Kinect has no body in view. Independent of
#   KINECT_PRESENCE_ENABLED (you can have gaze without the standby/wake
#   automations), but like every Kinect feature it needs KINECT_ENABLED so the
#   bridge actually opens the sensor. A sensible built-in yaw→monitor mapping
#   ships by default; per-desk tuning is optional via the 'calibrate gaze' voice
#   action (look at each monitor in turn), persisted to a SEPARATE gitignored
#   data/kinect_gaze_calibration.json — never user_settings.json. Off by default.
KINECT_GAZE_ENABLED = False
# KINECT_GESTURES_ENABLED — when True, a background poller reads the Kinect
#   skeleton stream (~18 Hz) and maps discrete gestures to actions: WAVE wakes
#   JARVIS from standby and a SWIPE dismisses/cancels (stop speech + clear the
#   pending confirmation) or, when nothing is pending, skips a track (see
#   KINECT_SWIPE_MODE, KINECT_TWO_HAND_CLOSE_ENABLED,
#   KINECT_POINT_MONITOR_ENABLED). RAISE_HAND never confirms (2026-10-01: a
#   stretch or a guest's raised hand ran destructive actions) - it only reminds you that a
#   pending action needs a spoken "yes". Off by default; never runs in
#   staging/test. See
#   audio/kinect_gestures.py (recognizer) + skills/kinect_gestures.py (wiring).
KINECT_GESTURES_ENABLED = False
# KINECT_POINT_CONTROL_ENABLED — when True, "point-to-control": the owner points
#   an arm at a real device (a desk lamp, a fan) and says "turn that on/off" and
#   JARVIS controls the right smart-home device. First calibrate each device
#   ("calibrate pointing for the desk lamp" while pointing at it) — the pointing
#   DIRECTION is stored in a separate gitignored data/kinect_pointing.json
#   (never user_settings.json) bound to the real device; then a pointed "turn
#   that on" resolves the live arm ray to the closest calibrated target within
#   ~18° and fires the EXISTING smart-home on/off path. Off by default; never
#   drives a device in staging/test. See audio/kinect_pointing.py (geometry +
#   store) + skills/kinect_pointing.py (wiring).
KINECT_POINT_CONTROL_ENABLED = False
# KINECT_AIR_MOUSE_ENABLED — when True, "air-mouse": RAISE a hand above the
#   shoulder to take the cursor (the SMART-ENGAGE block right below is the single
#   source for the exact gate — don't restate it here); LOWERING the hand releases
#   it. Clicking is HAND-SPECIFIC: closing the LEFT hand presses the LEFT mouse
#   button, closing the RIGHT hand presses the RIGHT one, and holding either
#   closed while moving drags with that button. Either hand can click regardless
#   of which one drives the cursor (skills/kinect_air_mouse.py :: engage_decision
#   → _apply_decision → _mouse_button).
#   A background poller (~30 Hz) maps the driving hand's position within a
#   calibrated reach-box onto the WHOLE VIRTUAL DESKTOP — every monitor, incl.
#   any left of / above the primary, so target pixels may be negative
#   (_reach_box_for_virtual_desktop) — smoothed by the shared hand
#   stabiliser's One Euro filter (KINECT_HAND_FILTER_* below) to fight
#   jitter, and drives the cursor via win32api (pyautogui fallback). A glowing
#   JARVIS reticle (hud/jarvis_air_cursor.py) follows the cursor — cyan while
#   tracking an open hand, gold-locked on grab/drag. Off by default; never runs
#   in staging/test; a dead-man releases any held button the instant the hand
#   isn't tracked. See audio/kinect_bridge.get_hand_states() (grip) +
#   skills/kinect_air_mouse.py (wiring) + hud/jarvis_air_cursor.py (overlay).
KINECT_AIR_MOUSE_ENABLED = False
# AIR_MOUSE_LL_HOOK_ENABLED — install the low-level mouse/keyboard hook the
# air-mouse uses to tell real input from its own (skills/_air_mouse_yield.py).
# OFF: a Python LL hook puts every input event on the PC behind this process's
# GIL (~15.6 ms per event measured under JARVIS's load, 311 ms per 20-event
# burst — games included). The GetLastInputInfo fallback does the job.
AIR_MOUSE_LL_HOOK_ENABLED = False
# ─── AIR-MOUSE SMART-ENGAGE knobs (2026-07, feat/smart-engage) ───────────────
#   The owner's complaint: "hand tracking triggers when it shouldn't; I need a
#   foolproof way to make it trigger every time I want it but with FEWER false
#   triggers." The fix is a HYBRID engage model with two modes (skills/
#   kinect_air_mouse.py :: engage_decision):
#     • PASSIVE (default): a STRICT smart-pose gate — the cursor is taken only on
#       an OPEN PALM, raised above the shoulder, FACING the sensor, held STILL for
#       a brief DWELL (~0.30 s). A natural fast reach passes through the zone
#       quicker than the dwell and never engages, so gesturing/stretching/reaching
#       no longer grabs the cursor.
#     • ARMED (opt-in via voice: "mouse control on" / "take the cursor"): a RELAXED
#       gate — height-only, held for a short debounce; grip/facing/stillness are
#       NOT required, because the owner explicitly asked for control so it should
#       be responsive. "mouse control off" disarms back to PASSIVE (it does NOT
#       disable the feature — KINECT_AIR_MOUSE_ENABLED above is the real master off).
#   DISENGAGE stays snappy in BOTH modes (drop below the down-margin, a sustained
#   closed fist while engaged, tracking-loss grace, real-input yield, or voice
#   disarm) — never harder to release than before.
# AIR_MOUSE_REQUIRE_OPEN_PALM — PASSIVE mode requires the debounced-stable grip to
#   be OPEN ("open palm") to engage. This is the headline false-trigger fix: a
#   closed/pointing hand reaching or gesturing no longer takes the cursor. True.
AIR_MOUSE_REQUIRE_OPEN_PALM = True
# AIR_MOUSE_ENGAGE_DWELL_SEC — the PASSIVE "brief hold": the full smart pose
#   (raised + open + facing + still) must be SUSTAINED this long before the cursor
#   is taken. A fast natural reach crosses the zone quicker than this and never
#   engages; a deliberate hold-to-grab does. ~0.30 s. The HUD priming ring fills
#   0→1 over this window (see the overlay `prime` key).
AIR_MOUSE_ENGAGE_DWELL_SEC = 0.30
# AIR_MOUSE_ENGAGE_STILL_M — the PASSIVE stillness bar: total hand travel (summed
#   3D displacement) across the dwell window must stay UNDER this to keep priming.
#   A hand that is still mid-reach (settling to point) primes; a hand sweeping
#   past does not. ~6 cm.
AIR_MOUSE_ENGAGE_STILL_M = 0.06
# AIR_MOUSE_FACING_MAX_DEG — the PASSIVE facing bar: the body must face the sensor
#   within this many degrees of square (|facing_yaw_deg| <= this) to engage. If the
#   bridge doesn't provide facing (older build / not measurable) this signal is
#   skipped GRACEFULLY — missing facing is treated as "facing OK" so it never
#   becomes an un-passable gate. ~40°.
AIR_MOUSE_FACING_MAX_DEG = 40.0
# AIR_MOUSE_ARM_RELAXES_GATE — when ARMED, use the RELAXED height-only gate (a
#   short debounce, no grip/facing/stillness/dwell). The owner said "be responsive
#   when I explicitly ask for control." True. Set False to keep the full smart
#   pose even when armed (armed then only skips the dwell-hold vs passive).
AIR_MOUSE_ARM_RELAXES_GATE = True
# AIR_MOUSE_ARM_ENGAGE_DEBOUNCE_SEC — the short hold the ARMED (relaxed) gate uses
#   before engaging, so a 1-frame height spike still can't grab it while a quick
#   deliberate raise engages almost instantly. ~0.15 s.
AIR_MOUSE_ARM_ENGAGE_DEBOUNCE_SEC = 0.15
# AIR_MOUSE_ARM_TIMEOUT_SEC — how long the ARMED (relaxed) window lasts, refreshed
#   for as long as the owner is actually driving the cursor. ARMED used to LATCH
#   for the whole session: after one "take the cursor" every later raised hand
#   could re-grab it on height alone, with no open-palm / facing / stillness /
#   reach test. It now lapses back to the strict PASSIVE gate once he stops using
#   it. ~120 s. 0 restores the old latch-forever behaviour.
AIR_MOUSE_ARM_TIMEOUT_SEC = 120.0
# ─── PASSIVE ACQUIRE REACH CONJUNCT (2026-09-04) ──────────────────────────────
# 2026-10-12: ALL THREE bars below now default to 0 (OFF). The owner no longer
# wants to push an arm OUT to take the cursor: the passive gate is a hand raised
# above the shoulder + an OPEN palm + a brief hold (+ facing + still). Set a bar
# above 0 to bring that half of the conjunct back.
# The PASSIVE gate's other tests (open palm, facing, still) are all satisfied MORE
# easily by someone sitting motionless than by someone reaching, so a raised hand
# above the shoulder line was effectively the ONLY requirement — and any relaxed
# posture that parks a hand high (hand on the head, arm on an armrest or the back
# of the couch, a stretch) took the cursor. These two bars add the one thing a
# resting arm does NOT do: REACH. Fresh PASSIVE acquisition only — never a
# stay-engaged veto (no stutter), never in ARMED mode.
# AIR_MOUSE_ENGAGE_REACH_RATIO — forward reach ÷ body scale (shoulder span). Used
#   whenever a body scale is measurable, because an absolute metre bar is NOT
#   position-independent (the same gesture measures less forward reach the farther
#   away the owner sits). RAISE if a resting posture still takes the cursor; LOWER
#   if a genuine reach fails to; 0 disables the forward half.
AIR_MOUSE_ENGAGE_REACH_RATIO = 0.0
# AIR_MOUSE_ENGAGE_REACH_M — absolute forward-reach fallback in metres, used only
#   when no shoulder span / torso height is measurable this frame.
AIR_MOUSE_ENGAGE_REACH_M = 0.0
# AIR_MOUSE_ENGAGE_STRAIGHT — arm straightness (shoulder→hand chord ÷ arm length,
#   0..1) required to engage. A pure ratio of the owner's own arm, so it is immune
#   to distance AND to torso lean — unlike forward reach, whose spine reference
#   shifts when he sits back. A reach extends the elbow; a resting arm is folded.
#   0 disables the elbow half.
AIR_MOUSE_ENGAGE_STRAIGHT = 0.0
# AIR_MOUSE_GRIP_CLOSE_FRAMES — LEGACY, used only when the bridge has no shared
#   hand stabiliser; the live press rule is KINECT_GRIP_CLOSE_SEC +
#   KINECT_GRIP_CLOSE_MIN_VOTES below (High-confidence REAL frames, not polls).
#   Consecutive polls a CLOSED hand must be seen
#   before it presses a button. Deliberately STRICTER than the open/release
#   debounce: a spurious release only drops a drag, a spurious press is a click the
#   owner never made (one closed his browser tabs). ~4 frames ≈ 133 ms at 30 Hz —
#   past the correlated 2-3-frame misreads the Kinect hand classifier produces at
#   range, which a 2-frame bar did not cover. NB "lasso" also votes CLOSED.
AIR_MOUSE_GRIP_CLOSE_FRAMES = 4
# AIR_MOUSE_OFFHAND_CLICK_MIN_LIFT_M — clicks are per hand (left hand = left
#   button, right hand = right button) whichever hand drives the cursor, but the
#   hand that is NOT driving may only press while it is held up at least this
#   high relative to the shoulder line (metres; -0.10 = upper-chest height).
#   A fist resting on the desk (~-0.30) never clicks, and a held button is let
#   go the moment that hand drops below it. -1.0 = click from anywhere (the
#   pre-2026-10-04 behaviour); 1.0 = only the driving hand clicks. -0.10 m.
AIR_MOUSE_OFFHAND_CLICK_MIN_LIFT_M = -0.10
# AIR_MOUSE_FIST_RELEASES — a SUSTAINED closed fist while engaged force-disengages
#   (an extra, optional snappy release to "let go" without lowering the hand).
#   DEFAULT OFF (2026-07-07 owner report): it FOUGHT the click/drag gesture — a
#   normal close to click/drag, held ~0.6 s, tripped the release and STOPPED
#   tracking ("when I close my hand it stops tracking"). With it off, closing the
#   hand clicks/drags and the cursor keeps tracking; you let go by LOWERING your
#   hand. Re-enable via the Settings panel if you want fist-to-release back.
AIR_MOUSE_FIST_RELEASES = False
# AIR_MOUSE_FIST_RELEASE_SEC — how long the fist must stay closed (while engaged)
#   before it counts as a release, so a normal click/drag (close→open, or a short
#   held drag) never trips it — only a deliberate sustained fist. ~0.60 s.
AIR_MOUSE_FIST_RELEASE_SEC = 0.60
# AIR_MOUSE_PER_APP_DISABLE — when True, the air-mouse STANDS DOWN (and force-
#   disengages if already engaged) whenever the FOREGROUND window's title/class
#   matches any AIR_MOUSE_DISABLED_APP_HINTS substring — e.g. a fullscreen game or
#   video where a stray cursor grab would be disruptive. Defensive: any win32
#   failure is treated as "not disabled" so it never accidentally kills the mouse.
AIR_MOUSE_PER_APP_DISABLE = True
# AIR_MOUSE_DISABLED_APP_HINTS — lower-case substrings matched against the
#   foreground window TITLE and CLASS name. Sensible defaults: common fullscreen
#   games / video players where the air-mouse should stay out of the way. Editable
#   in data/user_settings.json.
AIR_MOUSE_DISABLED_APP_HINTS = [
    "full screen", "fullscreen",           # generic fullscreen markers
    "netflix", "youtube - ", "prime video",  # streaming players
    "vlc media player", "mpc-hc", "kodi",  # desktop video players
    "steam big picture", "moonlight",      # game launchers / streaming
    "unrealwindow", "unitywndclass",       # common game engine window classes
]
# AIR_CONTROL_ENABLED — movie-style AIR CONTROL (skills/air_control.py, engine
#   core/air_control.py): reach a hand OUT toward the sensor + above the waist
#   to take the cursor across the WHOLE virtual desktop; a closed FIST grabs and
#   drags, a quick close→open is a click, a LASSO (pointing) hand scrolls, and
#   dropping/retracting the hand releases everything. Distinct from the
#   raise-above-shoulder KINECT_AIR_MOUSE above (different engagement model +
#   grab/scroll semantics); don't run both at once.
#   SAFETY — DEFAULT False: a Kinect hand-state glitch must NEVER drive the real
#   mouse uninvited, so nothing moves at boot. The SKILL still LOADS when this is
#   False (so the voice actions exist); the knob only controls whether the
#   control LOOP auto-starts at load. "Air control on" starts the loop
#   explicitly at runtime regardless of the knob (an explicit voice command IS
#   the owner's consent); "air control off" stops it and releases any held
#   button. Overridable via data/user_settings.json like every other flag.
AIR_CONTROL_ENABLED = False
# KINECT_HAND_MIRROR — the Kinect color/skeleton stream is MIRRORED (selfie view),
#   so the owner's REAL left hand appears on the RIGHT of the image. When True
#   (the default) the air-mouse SWAPS the bridge's left↔right hands so the owner's
#   REAL left hand = LEFT-click + left-side circle and their REAL right hand =
#   RIGHT-click. Flip False only if a future build un-mirrors the stream. See
#   skills/kinect_air_mouse.py (_hand_mirror_enabled / _mirror_sample).
KINECT_HAND_MIRROR = True
# KINECT_TWO_HAND_ENABLED — when True (the default), raising BOTH hands above the
#   shoulder (the same raise-to-engage lift gate the air-mouse uses) enters TWO-HAND
#   pinch-to-resize: GRAB the foreground window with both hands (held ~0.2 s), SPREAD
#   to grow / PINCH to shrink it about its centre (proportional to the 3D hand-
#   distance, EMA-smoothed), and move both hands together to translate it. Release a
#   hand to finish. While two-hand mode is active the single-hand air-mouse cursor
#   STANDS DOWN (so the two don't fight the cursor) and the HUD draws TWO reticle
#   circles (blue, purple while resizing). Targets only a normal foreground window;
#   the shell/desktop/taskbar are skipped. Never runs in staging/test. A ~30 Hz
#   background poller self-gates on this flag each tick (cheap to leave running when
#   off). See skills/kinect_two_hand.py (+ skills/kinect_air_mouse.set_two_hand_active
#   / two_hand_active for the hand-off, hud/jarvis_air_cursor.py for the reticles).
KINECT_TWO_HAND_ENABLED = True
# ─── HAND TRACKING v2 (2026-10-14, MediaPipe) ────────────────────────────────
# A separate tracker process (tools/hand_tracker_service.py, run with its OWN
# venv: MediaPipe pulls OpenCV 5, which must not enter JARVIS's environment)
# reads the camera frames JARVIS already captures (core/handtrack_frames.py,
# shared memory "jarvis_handtrack_frame") and serves hands + gestures on
# ws://127.0.0.1:8793 for the holo page. JARVIS starts and stops it
# (core/hand_tracker_launcher.py); it never outlives JARVIS. It never moves the
# cursor or sends OS input. OFF by default - "hand tracking on" by voice turns
# it on for the session, this setting at every boot.
#   HAND_TRACKING_ENABLED  start the tracker at boot / keep it running.
#   HAND_MENU_ENABLED      an open palm held ~1.5 s facing the camera opens the
#                          desktop holo window (at most once per 10 s; never in
#                          game mode, over a fullscreen app or in a call).
#   HAND_TRACK_CAMERA      which camera feeds it: "primary" (the primary
#                          webcam), "left" / "right" (the preview key of a
#                          webcam entry in CAMERAS), a camera index ("0") or
#                          "kinect" (the Kinect v2 COLOUR stream, published by
#                          the face-tracking loop from the frames the bridge
#                          already holds; needs KINECT_ENABLED; core/
#                          handtrack_depth.py). Applies at the next start
#                          (v3.0.29: this used to say "at once", but nothing
#                          changes it in a running JARVIS - user_settings is
#                          read once at boot and there is no voice setter).
#   HOLO_DEPTH_ENABLED     with "kinect" selected: also publish a 160x90 depth
#                          plane registered to that colour frame so the /holo
#                          page can hide the hologram behind nearer real objects
#                          and push / pull it with a fist. OFF by default.
#   HAND_TRACK_PYTHON / HAND_TRACK_MODEL / HAND_TRACK_PORT  where the tracker
#                          venv's python, the HandLandmarker .task file and the
#                          websocket port are.
HAND_TRACKING_ENABLED = False
HAND_MENU_ENABLED = False
HAND_TRACK_CAMERA = "primary"
HOLO_DEPTH_ENABLED = False
HAND_TRACK_PYTHON = r"C:\JARVIS-models\handtrack\venv\Scripts\python.exe"
HAND_TRACK_MODEL = r"C:\JARVIS-models\handtrack\hand_landmarker.task"
HAND_TRACK_PORT = 8793
# HAND_TRACK_STALE_S (v3.0.29): the tracker (and the Kinect colour publisher
#   below) exits when JARVIS stops touching its lifeline file for this many
#   seconds (--stale-s; JARVIS's pid being gone still ends it at once). Was a
#   hard-coded 15 s: any 15 s stall of the busy JARVIS process killed the
#   tracker, the keeper restarted it and the hand was lost - three of those in
#   10 min and it gave up. 120 rides out a stall; a JARVIS that has really
#   gone is caught by the pid check, not this. Applies at the next tracker
#   start. (Values under 5 s are raised to 5.)
HAND_TRACK_STALE_S = 120.0
# ─── Out-of-process Kinect colour publisher (v3.0.29) ───────────────────────
# With HAND_TRACK_CAMERA = "kinect" the tracker's colour frames normally come
# from JARVIS's own Kinect pump (core/handtrack_depth.py), on pykinect2's ONE
# frame thread inside the busy monolith; 11-17 that measured ~12 fps with
# 270-416 ms gaps against a 30 fps sensor. This starts a small child process
# instead (tools/kinect_color_publisher.py, on JARVIS's own Python) that opens
# a COLOUR-ONLY Kinect runtime of its own and writes 640x360 frames straight
# into the tracker's frame segment; JARVIS's pump then skips the colour (one
# writer only, decided by the child's heartbeat file) and keeps the depth.
# OFF by default: it is a SECOND client of the Kinect service on a sensor that
# drops off USB, untested live. Turn it on only after the '[kinect] colour
# 30s' log lines show a 33.3 ms sensor interval with fewer than ~30 frames
# delivered (software loss; a 66.7 ms interval means the room is too dark and
# this cannot help). Applies when the tracker next starts.
#   HAND_TRACK_KINECT_PUBLISHER         True = use the child publisher.
#   HAND_TRACK_KINECT_PUBLISHER_PYTHON  its interpreter; "" = JARVIS's own
#                                       (the one with pykinect2 + cv2).
HAND_TRACK_KINECT_PUBLISHER = False
HAND_TRACK_KINECT_PUBLISHER_PYTHON = ""
# ─── HAND MOUSE / AIR MOUSE v2 (2026-10-15) ─────────────────────────────────
# Drive the cursor with a pinch, seen by the webcam hand tracker above (so it
# needs the tracker running). OFF by default; the owner turned the Kinect air
# mouse off on 2026-10-13 because it kept stealing the cursor, so this one only
# engages on a deliberate gesture. core/hand_mouse.py has the full contract.
#   HAND_MOUSE_ENABLED  True = on whenever the tracker is (boot start included).
#                       "hand mouse on" / "hand mouse off" flip it for the session.
#                       Engage = pinch held still ~0.6 s (never in game mode,
#                       over a fullscreen app or in a call); tap = left click;
#                       second pinch held = drag; open palm held still 0.4 s,
#                       hand out of view 1 s, tracker stop, or moving the real
#                       mouse = let go.
#   AIR_MOUSE_ENGINE    "kinect" (default) | "hands": which engine the existing
#                       "air mouse on / off / status" (and "take the cursor")
#                       voice words drive. "hands" -> the hand mouse above; the
#                       Kinect air mouse is then left alone.
#   HAND_MOUSE_BOX      the central part of the camera view that maps to the
#                       whole screen: (left, top, right, bottom), 0-1 of the
#                       mirrored frame.
#   HAND_MOUSE_SCREEN_RECT  None (or "span") = HAND_MOUSE_MONITOR decides (v3.0.32:
#                       every monitor by default; before, the primary). A set
#                       area wins: (left, top, width, height) in virtual-desktop
#                       pixels, e.g. (-1920, 0, 1920, 1080) for one left of the
#                       primary.
#   HAND_MOUSE_PALM_RELEASE_S  how long a still open palm must be held to let go
#                       (0.4; 0 turns the open-palm release off).
#   HAND_MOUSE_CUE_SOUND  a short beep on engage / disengage (no popups).
# 2026-10-20 (webcam hand mouse catches up with the Kinect air mouse; owner:
# "I also need a way to scroll", "I don't want false triggers"):
#   HAND_MOUSE_RETICLE  show the Kinect air mouse's on-screen reticle at the
#                       hand-mouse cursor (hud/jarvis_air_cursor.py) while it is
#                       engaged. Never in staging.
#   HAND_MOUSE_SCROLL_ENABLED  while engaged, a FIST held 0.2 s then moved up /
#                       down scrolls the page under the cursor (it follows the
#                       hand like grabbing it); open the hand to stop.
#   HAND_TWO_HAND_ENABLED  (AIR_MOUSE_ENGINE = "hands" only) two FISTS held
#                       0.5 s grab the window between the hands: move both to
#                       move it, spread / close them to resize, open a hand to
#                       let go (core/hand_two_hand.py). OFF until the owner
#                       turns it on. The single-hand cursor stands down meanwhile.
#   Recognition (core/hand_mouse.py Params; every gesture, both engines' webcam
#   features): a hand counts only at tracker score >= HAND_MOUSE_MIN_SCORE and
#   size >= HAND_MOUSE_MIN_HAND_SIZE (hand size / frame height; 0.10 ~ 1.2 m from
#   a laptop webcam - lower it to use the mouse from farther away), after being
#   in view HAND_MOUSE_SETTLE_S; no engage within HAND_MOUSE_INPUT_QUIET_S of
#   keyboard / mouse use. (Staying-usable thresholds are 3/4 of these.)
# v3.0.29 (the Kinect as the main camera):
#   HAND_MOUSE_MIN_SCORE / HAND_MOUSE_MIN_HAND_SIZE  None (the default) = the
#                       CAMERA's own limits (tools/handtrack_gestures.py
#                       CAMERA_LIMITS, the same ones the tracker's gesture
#                       engine uses): webcam 0.80 / 0.10 (exactly the old
#                       defaults), Kinect 0.70 / 0.06 (its wide view makes a
#                       hand at desk distance ~0.065-0.09 of the frame height,
#                       under the webcam floor - 21 of 31 engagements on 10-16
#                       ended "hand too small" / "the hand left the view"). The
#                       camera is the one each "hands" message names (the
#                       tracker follows each frame's header), else
#                       core/hand_tracker_launcher.camera_kind(). A number set
#                       here wins for every camera (staying-usable = 3/4 of it).
#   HAND_MOUSE_SIDE     "any" (default, as before) | "Right" | "Left": only the
#                       hand the TRACKER labels so may ENGAGE the hand mouse.
#                       Anything else counts as "any". UNVERIFIED which real
#                       hand each label is: the 2026-11-27 Kinect log suggests
#                       this MediaPipe build labels the owner's right hand
#                       "Left" (core/hand_mouse.Params.side), so leave "any"
#                       until a live check (right hand only, read the
#                       tracker's gesture label) confirms the mapping.
#   HAND_MOUSE_ENGAGE_HOLD_S  on top of the tracker's 0.6 s pinch_hold, the
#                       pinch must also be confirmed here this long before it
#                       engages (core/hand_mouse.Params.engage_pinch_s). 0.30 =
#                       the behaviour before this key existed.
# v3.0.32 INTENT GATES (2026-11-28; live Kinect session: 44 engages, ~35 of
# them his hand resting on the REAL mouse read as a still pinch, a curled hand
# on the keys read as a fist, 0 "you moved the mouse"). core/hand_mouse.py
# Params / GATE_KEYS (a test pins these defaults equal to the shipped values
# there; a plain hand_mouse.Params() keeps every gate off). Numbers-only log
# lines tagged "gate:" show every refusal.
#   HAND_MOUSE_YIELD_EVERY_FRAME  True = the real cursor is compared with where
#                       the hand mouse left it on EVERY frame, in every phase
#                       (while the engaging pinch is still held, while
#                       scrolling, with the hand clamped at the box edge):
#                       moved by more than 40 px = let go "you moved the mouse".
#   HAND_MOUSE_REAL_INPUT_PAUSE_S  a key or a real click while engaged (input
#                       newer than the hand mouse's own) pauses air clicks,
#                       drags and scroll this long (1.0 s) and ends a scroll;
#                       0 = off. A key alone never lets go.
#   HAND_MOUSE_REAL_INPUT_LETGO_S / HAND_MOUSE_REAL_INPUT_WINDOW_S  real input
#                       in 3 distinct seconds of the last 5 lets go "you are
#                       using the keyboard or mouse"; 0 = never. The seconds
#                       count from the oldest input in the window, so a
#                       continuous burst needs 2 s (typing a word or holding
#                       Shift for a second never lets go).
#   HAND_MOUSE_ENGAGE_RELEASE_MAX_S  the engaging pinch still closed 1.5 s after
#                       "engaged" is a grip, not a gesture: the engage is
#                       cancelled before the cursor moves, and that hand cannot
#                       engage again until the pinch ends. 0 = off.
#   HAND_MOUSE_DESK_BAND  "log" (default: logs "gate: would refuse engage (desk
#                       band ...)" and refuses nothing) | "on" (a pinch lower in
#                       the frame than HAND_MOUSE_ENGAGE_MAX_Y does not engage
#                       and a fist there does not start a scroll) | "off".
#   HAND_MOUSE_ENGAGE_MAX_Y  None (default) = per camera: the Kinect's band is
#                       the box top + 0.55 of the box height; a webcam has no
#                       band. A number (0-1 of the frame, 1 = the bottom) wins.
#   HAND_MOUSE_SCROLL_ARM_S  no scroll in the first 1.5 s of following.
#   HAND_MOUSE_SCROLL_HOLD_S  the fist must be held this long (0.40 s; the
#                       behaviour before this key was 0.20) ...
#   HAND_MOUSE_SCROLL_STILL_HS  ... still within 0.35 hand sizes (0 = any) ...
#   HAND_MOUSE_SCROLL_EDGE  ... its palm not within 0.08 of the frame edge ...
#   HAND_MOUSE_SCROLL_QUIET_S  ... with no real input in the last 2.0 s ...
#   HAND_MOUSE_SCROLL_NOT_FROM_PINCH  ... and a pinch that turns straight into
#                       a fist never scrolls until the hand opens once.
#   HAND_MOUSE_INPUT_QUIET_KINECT_S  on the Kinect the engage quiet window is at
#                       least 2.5 s (HAND_MOUSE_INPUT_QUIET_S for any camera).
#   HAND_MOUSE_ENGAGE_RETRY_S  a pinch hold refused by the quiet window or the
#                       desk band is retried on each frame of that same pinch
#                       for 1.5 s (the tracker sends one pinch hold per pinch).
#                       0 = off.
#   HAND_MOUSE_CLICK_ARM_S  no air click or drag in the first 0.5 s of following.
#   HAND_MOUSE_EPISODE_LOG  numbers-only log lines: the engage's pinch x / y,
#                       size, score and idle; one per episode end (time, follow
#                       time, clicks, drags, scroll starts, wheel, travel, exit
#                       reason); one per injected click / press / release; one
#                       per scroll end with its wheel total.
# v3.0.32 MULTI-MONITOR REACH (2026-11-28; owner: "stretch over all for now and
# we'll tune it"; live, every engage yanked the cursor onto the primary and
# kept it there). core/hand_mouse.py Params / REACH_KEYS (a test pins these
# defaults equal to the shipped values there; a plain hand_mouse.Params()
# keeps "primary" with the rest off). The monitors are read from Windows at
# each engage; no layout is written anywhere.
#   HAND_MOUSE_MONITOR  "span" (default): the box maps to the box around every
#                       monitor, those above / below the primary included;
#                       a point in a gap between monitors goes to the nearest
#                       point on a real one (so a gap never reads as "you
#                       moved the mouse") | "cursor": the monitor the cursor is
#                       on at the engage | "primary": exactly the behaviour
#                       before v3.0.32 (the primary only, the cursor jumps to
#                       where the hand points, none of the keys below).
#                       HAND_MOUSE_SCREEN_RECT set to an area still wins.
#   HAND_MOUSE_START_AT_CURSOR  True = engaging never moves the cursor: it starts
#                       where it already is, and the difference to where the
#                       hand points fades as the hand moves (below).
#   HAND_MOUSE_OFFSET_BLEED  how fast that difference fades: this fraction of
#                       the hand's travel (0.5: the cursor moves at 0.5-1.5x
#                       the hand until it is gone; pushing past the edge uses it
#                       up too; a still hand's tracking noise never fades it,
#                       so it never drifts). 0 = it never fades; at most 1.
#                       The same goes for the difference a drag or a scroll
#                       leaves (the cursor stays put while the hand moves): it
#                       joins this offset and fades the same way (a hand
#                       pointing into a gap adds only the dead-zone lag).
#   HAND_MOUSE_SCALE_DEADZONE  True = over a span the dead zone and the
#                       smoothing work in one-monitor units (three monitors side
#                       by side map the same hand motion to 3x the pixels), so a
#                       still hand stays as still as on one monitor; a hand
#                       pushed past the edge puts the cursor exactly on it.
#                       That edge is reached at once (no smoothing lag), and a
#                       monitor's edge beside a gap counts as an edge too.
# All of these apply at the next start (Params are built once per process).
HAND_MOUSE_ENABLED = False
AIR_MOUSE_ENGINE = "kinect"
HAND_MOUSE_BOX = (0.20, 0.15, 0.80, 0.75)
HAND_MOUSE_SCREEN_RECT = None
HAND_MOUSE_PALM_RELEASE_S = 0.4
HAND_MOUSE_CUE_SOUND = True
HAND_MOUSE_RETICLE = True
HAND_MOUSE_SCROLL_ENABLED = True
HAND_TWO_HAND_ENABLED = False
HAND_MOUSE_MIN_SCORE = None          # None = the camera's own (see above)
HAND_MOUSE_MIN_HAND_SIZE = None      # None = the camera's own (see above)
HAND_MOUSE_SETTLE_S = 0.40
HAND_MOUSE_INPUT_QUIET_S = 1.0
HAND_MOUSE_SIDE = "any"
HAND_MOUSE_ENGAGE_HOLD_S = 0.30
HAND_MOUSE_YIELD_EVERY_FRAME = True
HAND_MOUSE_REAL_INPUT_PAUSE_S = 1.0
HAND_MOUSE_REAL_INPUT_LETGO_S = 3
HAND_MOUSE_REAL_INPUT_WINDOW_S = 5.0
HAND_MOUSE_ENGAGE_RELEASE_MAX_S = 1.5
HAND_MOUSE_DESK_BAND = "log"
HAND_MOUSE_ENGAGE_MAX_Y = None       # None = per camera (see above)
HAND_MOUSE_SCROLL_ARM_S = 1.5
HAND_MOUSE_SCROLL_HOLD_S = 0.40
HAND_MOUSE_SCROLL_STILL_HS = 0.35
HAND_MOUSE_SCROLL_EDGE = 0.08
HAND_MOUSE_SCROLL_QUIET_S = 2.0
HAND_MOUSE_SCROLL_NOT_FROM_PINCH = True
HAND_MOUSE_INPUT_QUIET_KINECT_S = 2.5
HAND_MOUSE_ENGAGE_RETRY_S = 1.5
HAND_MOUSE_CLICK_ARM_S = 0.5
HAND_MOUSE_EPISODE_LOG = True
HAND_MOUSE_MONITOR = "span"
HAND_MOUSE_START_AT_CURSOR = True
HAND_MOUSE_OFFSET_BLEED = 0.5
HAND_MOUSE_SCALE_DEADZONE = True
# ─── KINECT HAND STABILISER (2026-10-04, "hand tracking is unstable") ─────────
# One shared stabiliser (audio/kinect_stabilizer.py) runs ONCE per real Kinect
# body frame inside the bridge pump; the air-mouse, two-hand, gestures and
# pointing all read its snapshot (audio.kinect_bridge.get_tracked_frame), so
# they agree on the owner body, the active hand, raised / grip state and
# two-hand mode. Every value below is also the module's own default
# (kinect_stabilizer.DEFAULTS - a test pins the two equal). Override any of them
# in data/user_settings.json; they are read live every frame.
# Measured basis (2026-10-04 desk recording, scratchpad kinect_tracking/): hand
# joint Tracked only 29-35% of frames vs the WRIST 50-94%; still-hand jitter
# 3.6-4.8 mm RMS (p90 24-36 mm); single-frame steps up to 186 mm; the grip
# classifier LOW-confidence on 80% of left-hand frames at rest.
# KINECT_HAND_FILTER_MIN_CUTOFF_HZ — One Euro filter cutoff for a hand at REST.
#   Lower = steadier cursor at rest, more lag on very slow moves. 0.7 Hz.
KINECT_HAND_FILTER_MIN_CUTOFF_HZ = 0.7
# KINECT_HAND_FILTER_BETA — how fast the cutoff opens with hand SPEED (Hz per
#   m/s). Higher = less lag when moving, more jitter on slow moves. 12.0 keeps
#   the added lag under 40 ms from ~0.25 m/s up.
KINECT_HAND_FILTER_BETA = 12.0
# KINECT_HAND_FILTER_D_CUTOFF_HZ — cutoff of the speed estimate the filter
#   adapts on. 1.0 Hz (the One Euro paper's default).
KINECT_HAND_FILTER_D_CUTOFF_HZ = 1.0
# KINECT_HAND_JUMP_REJECT_M — a hand that jumps further than this in ONE frame
#   (scaled by frames elapsed; ~7.5 m/s, faster than a real hand) is a glitch:
#   the frame is dropped. 0.25 m.
KINECT_HAND_JUMP_REJECT_M = 0.25
# KINECT_HAND_JUMP_REJECT_FRAMES — at most this many consecutive jump frames are
#   dropped; if the hand is still "there" after that it is real and the filter
#   re-seeds at the new place. 2.
KINECT_HAND_JUMP_REJECT_FRAMES = 2
# KINECT_HAND_LOSS_GRACE_SEC — when the hand (and wrist) stop being measured,
#   HOLD the last good position / lift / grip this long before reporting the
#   hand as gone (which releases the cursor). One Inferred frame used to drop
#   the lift to None and release instantly. 0.30 s.
KINECT_HAND_LOSS_GRACE_SEC = 0.30
# KINECT_HAND_OFFSET_CUTOFF_HZ — the hand-wrist offset is low-pass filtered at
#   this cutoff, and a Tracked WRIST + that offset is the PREFERRED hand position
#   (the wrist is steadier, and closing the hand moves the hand joint but not
#   the wrist). The last offset is kept however long the hand joint stays
#   un-Tracked, and re-learned smoothly - never a step. Measured on the desk
#   recording: still-hand jitter p90 22 mm (old cursor path) -> 10 mm. Higher =
#   follows wrist-only flexion faster, with more hand-joint noise. 1.0 Hz.
KINECT_HAND_OFFSET_CUTOFF_HZ = 1.0
# KINECT_GRIP_REQUIRE_HIGH_CONFIDENCE — a closed hand PRESSES a button only on
#   frames where the Kinect's own classifier is HIGH confidence and the hand
#   joint is Tracked; a LOW-confidence fist is "no vote" for a press. (Opening
#   the hand RELEASES at any confidence.) Set False only if clicks stop
#   registering at all (the SDK then never reports High for your hands).
KINECT_GRIP_REQUIRE_HIGH_CONFIDENCE = True
# KINECT_GRIP_CLOSE_SEC — a closed hand must be seen (High confidence, real
#   frames, no open vote in between) across at least this span... 0.09 s.
KINECT_GRIP_CLOSE_SEC = 0.09
# KINECT_GRIP_CLOSE_MIN_VOTES — ...on at least this many REAL frames before it
#   PRESSES a button. 4 frames = a closed hand seen for 133 ms; a flicker of 3
#   frames (100 ms) or less can never click, whatever its timestamps say. 4.
KINECT_GRIP_CLOSE_MIN_VOTES = 4
# KINECT_GRIP_OPEN_SEC — the same for opening (RELEASE): span... 0.03 s.
KINECT_GRIP_OPEN_SEC = 0.03
# KINECT_GRIP_OPEN_MIN_VOTES — ...and frames. Looser than the press: a spurious
#   release only drops a drag, a spurious press is a click you never made. 2.
KINECT_GRIP_OPEN_MIN_VOTES = 2
# KINECT_GRIP_VOTE_GAP_SEC — a run of grip votes is broken when no vote arrives
#   for longer than this (the run must start again). 0.10 s.
KINECT_GRIP_VOTE_GAP_SEC = 0.10
# KINECT_GRIP_LASSO_AS — what a LASSO (two-finger point) reading counts as for
#   a click: "none" (no vote - the default: a pointing hand is not a click),
#   "closed" (the pre-2026-10-04 behaviour) or "open". Whatever the setting, a
#   pointing hand is never an OPEN PALM for AIR_MOUSE_REQUIRE_OPEN_PALM.
KINECT_GRIP_LASSO_AS = "none"
# KINECT_GRIP_CLOSED_HOLD_MAX_SEC — a held fist (button down) with NO closed
#   reading at all for this long (the SDK says Unknown / the hand joint is only
#   Inferred) lets the button go, so a drag can't outlive the evidence for it.
#   0 = hold until the hand is seen open or lost. 1.0 s.
KINECT_GRIP_CLOSED_HOLD_MAX_SEC = 1.0
# KINECT_LIFT_UP_MARGIN — a hand counts as RAISED once its height above the
#   shoulder line passes this (metres). Same key the 'calibrate air mouse'
#   action persists, so a calibration moves the shared gate and the air-mouse
#   together. 0.07 m.
KINECT_LIFT_UP_MARGIN = 0.07
# KINECT_LIFT_DOWN_MARGIN — ...and stays raised until it drops below this
#   (hysteresis: DOWN < UP, so a hand at the line can't flap). -0.10 m.
KINECT_LIFT_DOWN_MARGIN = -0.10
# KINECT_RAISE_ENTER_SEC — the hand must stay above UP this long to count as
#   raised (a one-frame height spike doesn't). 0.10 s.
KINECT_RAISE_ENTER_SEC = 0.10
# KINECT_RAISE_EXIT_SEC — ...and below DOWN this long to count as lowered. 0.10 s.
KINECT_RAISE_EXIT_SEC = 0.10
# KINECT_ACTIVE_HAND_SWITCH_LEAD_M — with both hands raised, the cursor moves to
#   the other hand only when that hand is this much HIGHER... 0.15 m.
KINECT_ACTIVE_HAND_SWITCH_LEAD_M = 0.15
# KINECT_ACTIVE_HAND_SWITCH_SEC — ...for this long (or at once if you lower the
#   driving hand). 0.40 s.
KINECT_ACTIVE_HAND_SWITCH_SEC = 0.40
# KINECT_TWO_HAND_ENTER_SEC — both hands must stay raised this long before
#   two-hand (pinch-to-resize) mode engages and the single-hand cursor stands
#   down. 0.25 s.
KINECT_TWO_HAND_ENTER_SEC = 0.25
# KINECT_TWO_HAND_EXIT_SEC — two-hand mode ends only after "not both raised"
#   has lasted this long. 0.20 s.
KINECT_TWO_HAND_EXIT_SEC = 0.20
# KINECT_TWO_HAND_REARM_SEC — after two-hand mode ends it can't re-engage for
#   this long, so engage edges are >= EXIT + REARM + ENTER (1.05 s) apart and it
#   cannot flap within a second. 0.60 s.
KINECT_TWO_HAND_REARM_SEC = 0.60
# KINECT_TWO_HAND_ENTER_ABOVE_M — to ENTER two-hand mode both hands must be at
#   least this far ABOVE the raise line (KINECT_LIFT_UP_MARGIN). Raise it (e.g.
#   0.05) if two-hand mode takes over while your second hand only hovers near
#   your chin and you wanted the cursor. 0.0 m.
KINECT_TWO_HAND_ENTER_ABOVE_M = 0.0
# KINECT_TWO_HAND_EXIT_BELOW_M — two-hand mode ENDS once either hand drops this
#   far below the raise line (for KINECT_TWO_HAND_EXIT_SEC). Its own narrow band,
#   not the single-hand stay line: a second hand resting at chin / chest height
#   gives the cursor back. 0.04 m.
KINECT_TWO_HAND_EXIT_BELOW_M = 0.04
# KINECT_OWNER_LOSS_GRACE_SEC — if the tracked owner body vanishes for a frame,
#   hold it this long before treating it as gone. 0.30 s.
KINECT_OWNER_LOSS_GRACE_SEC = 0.30
# KINECT_OWNER_SWITCH_NEARER_M — another body takes over as the owner only when
#   it is at least this much nearer the sensor... 0.25 m.
KINECT_OWNER_SWITCH_NEARER_M = 0.25
# KINECT_OWNER_SWITCH_SEC — ...for this long. 1.0 s.
KINECT_OWNER_SWITCH_SEC = 1.0
# KINECT_OWNER_CLAIM_SEC — a body at least as near the sensor as the current
#   owner that holds a hand RAISED this long, while the owner has no hand
#   raised, becomes the owner: you can always take the cursor back by raising a
#   hand, even if someone farther away was picked first. 0.30 s.
KINECT_OWNER_CLAIM_SEC = 0.30
# KINECT_SNAPSHOT_STALE_SEC — with NO new body frame for this long (the pump
#   starved, the sensor stopped) the hand state reads as not tracked and the
#   cursor / any held button is let go. A shorter stall just holds. 0.60 s.
KINECT_SNAPSHOT_STALE_SEC = 0.60
# KINECT_GESTURE_RELEASE_MUTE_SEC — gestures (wave / swipe / raise) stay muted
#   this long after the air-mouse or two-hand mode lets go, so the arm coming
#   down can't fire a SWIPE (which cancels speech and a pending confirmation).
#   0.5 s.
KINECT_GESTURE_RELEASE_MUTE_SEC = 0.5
# ─── Per-gesture settings (2026-10-12; all need KINECT_GESTURES_ENABLED) ─────
# Every recognised gesture is logged as "[gesture] <name> ..." so the unused ones
# can be dropped later. Each gesture below has its OWN switch.
# KINECT_SWIPE_MODE — what a swipe does. Facing the sensor, a swipe to YOUR right
#   is "next" and to your left is "previous".
#     "media"   (default) next / previous track (the media keys)
#     "desktop" switch virtual desktop right / left (Win+Ctrl+Arrow)
#     "dismiss" the old "never mind" only (stop speech, clear a pending yes)
#     "off"     swipes are ignored
#   In "media" and "desktop" a swipe made while JARVIS is speaking, or while a
#   confirmation is pending, is still the "never mind" and does nothing else.
KINECT_SWIPE_MODE = "media"
# KINECT_TWO_HAND_CLOSE_ENABLED — hold both wrists CROSSED in front of the upper
#   chest (an X) for ~0.8 s to close the focused window, once per pose. Same
#   safety rules as the close_window action: the window gets the X-button close
#   (an app may ask to save), a browser window closes only its active tab, and a
#   terminal, JARVIS's own window, the desktop/taskbar and a fullscreen window are
#   never closed. Ignored while the real mouse/keyboard is in use. True.
KINECT_TWO_HAND_CLOSE_ENABLED = True
# KINECT_POINT_MONITOR_ENABLED — hold one arm out, pointing with two fingers (the
#   Kinect "lasso" hand state), at a monitor for ~0.8 s to pick it.
KINECT_POINT_MONITOR_ENABLED = True
# KINECT_POINT_MONITOR_ACTION — what picking a monitor does: "cursor" (default,
#   move the mouse pointer to the middle of that monitor), "focus" (bring the top
#   window on that monitor to the front) or "both".
KINECT_POINT_MONITOR_ACTION = "cursor"
# KINECT_POINT_REQUIRE_LASSO — the point must read the Kinect two-finger "lasso"
#   hand state. True (default): a reach for the keyboard can never pick a monitor.
#   False: any arm held out and aimed steady counts (the lasso read is flaky).
KINECT_POINT_REQUIRE_LASSO = True
# KINECT_POINT_MONITOR_BIN_DEG — how wide, in degrees of arm swing, one monitor
#   in the row is. 24 puts three side-by-side monitors at left < -12 deg < middle
#   < +12 deg < right, matching the gaze mapping. Widen if you must swing too far.
KINECT_POINT_MONITOR_BIN_DEG = 24.0
# KINECT_GREET_ON_ENTRY — when True (and presence is enabled), JARVIS speaks a
#   brief varied greeting when you enter a room that had been empty for a while.
#   Hard rate-limited (≤ once/min) and skipped mid-conversation. Off by default.
KINECT_GREET_ON_ENTRY = False
# KINECT_POSTURE_NUDGE — when True (and presence is enabled), JARVIS estimates
#   slouch from the Kinect spine joints and tracks seated time, emitting ONE
#   gentle posture/stand nudge after a sustained hunch (~10 min) or long seated
#   stretch (~45 min), then cooling down (~20 min). Off by default; never nags.
KINECT_POSTURE_NUDGE = False
# KINECT_GUARD_ENABLED — when True, the owner may ARM guard mode (the multi-angle
#   security array in skills/guard_mode.py): an armed background daemon watches
#   every camera (both webcams via frame differencing + the Kinect's skeleton
#   presence) and, on detected motion/intrusion, snapshots the frame to a
#   gitignored data/guard_snapshots/ folder and fires ONE rate-limited proactive
#   alert (spoken + phone-push if configured). This flag only decides whether
#   arming is ALLOWED — arming is always an explicit voice action ('guard the
#   room' / 'stand down'), never automatic. Off by default.
KINECT_GUARD_ENABLED = False
# KINECT_GHOST_FILTER_ENABLED — when True, the body pump drops a skeleton that
#   cannot be a person in the room before anything sees it (presence, gestures,
#   the air-mouse, the HUD): impossible limb lengths, every joint at one depth,
#   or (rechecked per body every KINECT_GHOST_DEPTH_RECHECK_SEC, 0 = never) a
#   depth frame that shows no body there, a body framed by nearer geometry (a
#   mirror / TV reflection) or a flat depth blob. Known false positives: a
#   person in a doorway or flat against a wall. See audio/kinect_bridge.py
#   filter_ghost_bodies. Off by default until tested live.
KINECT_GHOST_FILTER_ENABLED = False
KINECT_GHOST_DEPTH_RECHECK_SEC = 1.0


# ─── Camera-based "is the TV on?" detector (suppression signal) ─────────
# TV_DETECT_ENABLED — when True, a lightweight background detector periodically
#   samples the cached face-tracking camera frame and decides whether a TV/
#   monitor screen is visibly ON — a bright, FLICKERING (high frame-to-frame
#   temporal variance) rectangle — in a calibrated region (whole frame if not
#   calibrated). When it sees a live screen it contributes ONE MORE veto signal
#   to ambient-learning suppression: _ambient_media_is_playing() OR's it in, so a
#   TV the AUDIO gates miss (a muted TV, an unrecognised stream, a show the
#   content judge can't place) still stops JARVIS ingesting on-screen chatter as
#   the owner's facts. It is PURELY a SUPPRESSION signal — it can only veto
#   learning, never trigger anything — and reads a frame the face-tracker already
#   captured (no extra camera open). Calibrate the rectangle once with "calibrate
#   the tv region" (stored normalised in a SEPARATE gitignored data/tv_region.json
#   via JARVIS_TV_REGION_PATH — never user_settings.json). ON by default since
#   2026-10-12: a daemon sampler reads the cached frame about once a second and
#   logs every TV ON/OFF change with its numbers ("[tv-detect] ..."); the verdict
#   also holds the double-clap trigger off. With it off NO frame is read.
#   Staging-safe (never drives anything regardless). Voice: 'turn on/off tv
#   detection', 'tv detection status', 'calibrate the tv region'. See
#   audio/tv_detect.py (pure stats + region store) + skills/tv_detect.py (wiring).
TV_DETECT_ENABLED = True
# TV_DETECT_ADAPTIVE_BASELINE (bool, audio/tv_detect.decider_for, read when
# the decider is built): live 2026-10-28/29 the UNCALIBRATED detector still
# flipped about 236 times in 25 h (58 of 118 ON spells under 30 s; idle
# motion 3.1-3.9 just under the fixed 4.0 floor, the "ON" bursts 4.2-6: a
# person moving at the desk). True (default): with no TV rectangle the
# decider learns the room's idle motion (the median of its last 120 readings
# that did not qualify) and a reading must beat it by 3.0 to count, half that
# while ON (hysteresis); a calibrated region is untouched. Only truly idle
# readings are learned (verdict OFF, motion under 4.0) and the floor is capped
# at 7.0, so a playing TV's quiet scenes cannot ratchet it up until the TV
# never reads ON. Residual, stated honestly: replaying the 122 logged ON
# motions as 25 s bursts cuts the flips about 54 % (205 -> 94), not to zero;
# about 40 % of those bursts move harder than the learned ~6.45 floor. The
# real cure is still his "calibrate the tv region". False: the fixed 4.0
# floor exactly.
TV_DETECT_ADAPTIVE_BASELINE = True


# ─── Face recognition (identity, opt-in; all default off) ──────────────
# JARVIS can recognise WHO is at the desk — pairing the Kinect's body COUNT
# with an actual identity from the two monitor webcams (the cameras closest to
# the user's face). It uses OpenCV's built-in face modules (YuNet detector +
# SFace recognizer, ONNX) — no dlib, no extra pip dependency. The ~38 MB SFace
# model and the ~232 KB YuNet model download once to a gitignored data/models/
# folder; the engine never raises if the download fails, it just stays off.
#
# PRIVACY: this is FACE BIOMETRICS. It is OFF by default and fully opt-in. The
# face embeddings live ONLY in a gitignored data/face_enroll.json (biometric
# PII — never committed, never shipped) and never leave the machine. Nothing is
# captured or stored unless you explicitly enroll ("learn my face").
#
# FACE_ID_ENABLED — master switch. When False (default) the face_id skill
#   refuses every action with an honest line and no camera/model work happens;
#   situational_awareness keeps its existing webcam+Kinect behaviour unchanged.
#   Set True to allow enrollment + recognition from the monitor webcams.
FACE_ID_ENABLED = False
# FACE_ID_MATCH_THRESHOLD — SFace cosine-similarity floor for a positive match.
#   rec.match(..., FR_COSINE) returns HIGHER for more-similar faces; OpenCV's
#   own SFace reference uses 0.363 as the same-person cutoff (a feature whose
#   best cosine vs an enrolled person is >= this is named, else "unknown").
#   Raise it to be stricter (fewer false matches), lower it to be more lenient.
FACE_ID_MATCH_THRESHOLD = 0.363
# GREET_NEW_PEOPLE_ENABLED — proactive "who are all these new people?" greeting.
#   When True (and FACE_ID_ENABLED is on so the webcams can actually recognise
#   faces), the face-tracker poller watches the primary webcam for MULTIPLE
#   UNRECOGNISED faces (people NOT enrolled in face-ID) held for a few seconds
#   and, once per gathering, fires ONE short varied proactive line — for when
#   the owner has friends over. The owner's own enrolled face never counts as
#   "new". Hard rate-limited (≤ once per ~10 min) and skipped mid-conversation,
#   exactly like KINECT_GREET_ON_ENTRY. OFF by default: with it off NO extra
#   recognition runs and behaviour is byte-identical to today. Flip on by voice
#   ('notice when people arrive' / 'say hi to guests') or here.
GREET_NEW_PEOPLE_ENABLED = False


# ─── Monitor layout ────────────────────────────────────────────────────
# Friendly names for each monitor. Each entry is (x, y, w, h). JARVIS
# uses this for "open Google on my left monitor"-style requests and for
# gaze direction reporting.
MONITORS = {
    "left":   (-2560, 0,     2560, 1440),
    "middle": (0,     0,     2560, 1440),
    "right":  (2560,  0,     2560, 1440),
    "top":    (0,     -1440, 2560, 1440),
}

# Which monitor to move the JARVIS console window to at startup.
# Must match a key in MONITORS above; "" / None = leave wherever it is.
CONSOLE_MONITOR = "top"


# ─── On-screen overlays + tray ─────────────────────────────────────────
# THE HUD. As of 2026-05-30 the single unified HUD (hud/jarvis_unified_hud.py)
# is the one and only on-screen status surface — draggable, resizable, and
# remembers its position/size. It REPLACES the old sprawl of overlapping
# overlays (workshop HUD, workshop canvas, workshop print monitor, bambu
# corner overlay, arc-reactor status ring, holographic fullscreen + holo HUD
# v2, briefing card). All of those are retired below by turning their
# auto-launch flags OFF. User: "too many huds … i want a fully upgraded one
# fully feature packed."
HUD_ENABLED = True                 # drives the unified HUD at boot
HUD_MONITOR = "top"                # which monitor in MONITORS to anchor to

# ─── Brain glow (core/brain_glow.py) ─────────────────────────────────────
# BRAIN_GLOW_ENABLED — a glowing ring around the HUD orb / arc reactor takes
#   the colour of the brain that is answering: local model = blue, Claude
#   Sonnet = gold, Opus = violet, Haiku = teal, Fable = rose, any other cloud
#   model = silver. It changes the moment you switch brains (set_model /
#   set_brain / switch_llm) and per turn when a turn is really answered by the
#   other brain (a local turn the cloud had to answer, a cloud turn that fell
#   back to local). The halo and core keep the state colours (listening /
#   thinking / speaking), so Sonnet's gold never reads as "thinking"; asleep /
#   in standby there is no ring. Off = the HUDs look exactly as before. Read
#   live on every publish; one hud_state.json write per brain CHANGE, never
#   per turn.
# BRAIN_GLOW_LABEL_S — seconds the brain's name shows under the reactor after
#   a change (0 = colour only, never a label).
# BRAIN_GLOW_COLORS — per-tier colour overrides, e.g. {"opus": "#FF3B3B"}.
#   Tiers: local, haiku, sonnet, opus, fable, cloud. Merged over the defaults
#   in core/brain_glow.DEFAULT_COLORS; a bad hex or unknown tier is ignored.
#   Not in the Settings window (no colour picker) — set it in
#   data/user_settings.json.
BRAIN_GLOW_ENABLED = True
BRAIN_GLOW_LABEL_S = 4.0
BRAIN_GLOW_COLORS = {}

# Live camera preview in the HUD — a small downscaled mirror of what JARVIS
# actually sees (the primary face-tracking frame; with KINECT_AS_CAMERA this is
# the Kinect 1080p color stream). The main process writes ONE overwriting,
# downscaled (~240px) JPEG to data/.hud_camera_preview.jpg a few times a second
# and the (separate-process) unified HUD loads + displays it in a corner.
# Privacy: exactly one temp file (never a growing folder); the main process
# STOPS writing it — and removes it — whenever the camera is off or face-
# tracking is paused, so the HUD falls back to a "CAMERA OFF" placeholder and no
# stale frame lingers on disk. Set False to disable the preview entirely (no
# JPEG is ever written).
HUD_CAMERA_PREVIEW = True

# Kinect SKELETON OVERLAY in the HUD camera preview (PART A). When True AND the
# Kinect is enabled + streaming, the HUD camera tile shows the KINECT COLOR frame
# with the LIVE tracked SKELETON drawn over it (bones between adjacent joints +
# dots at joints), composited with two small webcam tiles ('Fullhan Webcam' =
# left, 'USB 2.0 Camera' = right, resolved by name). This REPLACES the plain
# primary-webcam mirror in the preview JPEG with the richer Kinect+skeleton view;
# the same single .hud_camera_preview.jpg pipeline (atomic write + stale-file
# guard) carries it, so the separate-process HUD needs no Kinect / pygrabber of
# its own. It doubles as the owner's diagnostic that the body stream is live.
#
# Default False (staging-safe): with it off NOTHING changes — the preview stays
# the plain primary-camera mirror and no Kinect color/body frame is read for the
# HUD. Needs KINECT_ENABLED so the bridge actually opens the sensor; with the
# Kinect off it silently degrades to the normal webcam preview. Flip True here
# (or via the Settings GUI / user_settings.json) to see the skeleton.
KINECT_SKELETON_OVERLAY_ENABLED = False

# Full-virtual-screen translucent target reticle that flashes for ~2s wherever
# JARVIS performs a UI-automation action. KEPT ON — it is click-feedback, not
# an info widget, so it isn't part of the HUD clutter and is invisible except
# during the brief flash. It is click-through and never needs repositioning.
RETICLE_OVERLAY_ENABLED = True

# System-tray applet (tray.py at project root, pystray + Pillow).
TRAY_ENABLED = True

# ─── Live web interface (tools/web_interface.py + skills/web_interface.py) ──
# A local-LAN web dashboard to SEE what JARVIS is doing (live session-log tail,
# version / awake state / model routing / VRAM) and to TALK TO HIM BY TEXT — a
# typed command is fed through the EXACT SAME file-based inject channel a spoken
# command uses (injected_commands.json), so it behaves identically to voice.
#
# Default OFF: the server never binds a socket unless the owner opts in, so a
# fresh install exposes no new attack surface. When True, skills/web_interface.py
# auto-starts a daemon-thread http.server at boot on WEB_INTERFACE_BIND:PORT.
#
# SECURITY — LAN-EXPOSURE RISK. This endpoint can INJECT COMMANDS JARVIS EXECUTES
# (open apps, control the smart home, read the screen). Anyone who can reach the
# bound socket can drive JARVIS. Therefore:
#   • WEB_INTERFACE_BIND defaults to 127.0.0.1 (localhost only — nothing off-box
#     can reach it, no token needed).
#   • To expose it on the LAN (bind 0.0.0.0 or a LAN IP) you MUST set a non-empty
#     WEB_INTERFACE_TOKEN. The server REFUSES TO START on a non-local bind with an
#     empty token (it logs a clear reason and stays down), and when a token is set
#     it is required on EVERY request (Authorization: Bearer <token>, an
#     X-Auth-Token header, or ?token=… on the URL). Treat the token like a
#     password; anyone with it can command JARVIS from any device on your network.
# All four knobs are overridable via data/user_settings.json (the Settings GUI).
WEB_INTERFACE_ENABLED = False       # master switch — server only starts when True
WEB_INTERFACE_PORT    = 8766        # TCP port (8443 is the AirTag tracker — do NOT reuse)
WEB_INTERFACE_BIND    = "127.0.0.1" # bind address; non-local REQUIRES a token
WEB_INTERFACE_TOKEN   = ""          # shared secret; MANDATORY for a non-local bind
# HOLO_MODE_ENABLED — the hand-tracked hologram page (skills/holo_mode.py,
# tools/holo_web.py, hud/holo/): webcam + MediaPipe hand landmarks + a three.js
# arc reactor you can pinch, move, spin and explode, served by the web
# interface at /holo. True only means the voice actions exist; it does NOTHING
# until asked ("holo mode"), and it never moves the Windows cursor or sends any
# OS input (the page only draws). Opens http://127.0.0.1:<WEB_INTERFACE_PORT>/holo
# and starts the web interface first if it is down. False: every holo_* action
# answers that it is off.
HOLO_MODE_ENABLED = True
# HOLO_MODEL_DIRS — extra folders whose .stl / .3mf / .obj files the hologram can
# show as the owner's OWN models ("show me the tiger pendant in the hologram").
# data/holo_models is always searched too (created on first use; data/ is
# git-ignored). Searched two folders deep; nothing outside these folders is ever
# served. Empty: only data/holo_models. HOLO_MODEL_MAX_MB: a larger file is left
# out of the list (and refused with a 413 if asked for directly).
HOLO_MODEL_DIRS = []
HOLO_MODEL_MAX_MB = 64
# HOLO_XR_HINT_HOST — the hologram on a Quest 3 (page /holo/xr, WebXR). WebXR only
# runs on HTTPS or localhost, so over plain http the page shows instructions
# instead of a dead button. Set this to the LAN name you put a certificate on
# (e.g. a Cloudflare-issued one) and the instructions name it and the voice
# ("open the hologram on the Quest") gives https://<name>/holo/xr as the address.
# "" (default): the instructions stay generic. It changes NOTHING about what the
# web interface binds to: exposing it on the LAN (WEB_INTERFACE_BIND + a token)
# stays your call.
HOLO_XR_HINT_HOST = ""
# DASHBOARD_SHOW_TRANSCRIPTS — the dashboard's "What JARVIS did" timeline shows
# what was SAID on each turn (the owner's words, JARVIS's reply) only when this
# is True AND the browser is on this PC (a loopback request). A LAN client never
# gets the text, token or not. Off: the timeline shows times, sources, actions
# and latencies only. Read at boot (applies on the next start).
DASHBOARD_SHOW_TRANSCRIPTS = False

# ── Retired overlays (all superseded by the unified HUD) ────────────────
# Each of these used to auto-spawn its own frameless, non-movable widget.
# Their data (system vitals, JARVIS state reactor, Bambu print progress) now
# lives in the unified HUD, so they are all forced OFF. Flip any back to True
# only if you specifically want that standalone surface again.
HOLOGRAPHIC_OVERLAY_AUTO_LAUNCH   = False   # fullscreen holo overlay
HOLO_WORKSHOP_AUTO_ON_THINK       = False   # compact rotating arc-reactor canvas
WORKSHOP_HUD_AUTO_LAUNCH          = False   # top-right CPU/RAM/bambu widget
WORKSHOP_PRINT_MONITOR_AUTO_LAUNCH = False  # top-center Stark print panel
BAMBU_OVERLAY_AUTO_WHILE_PRINTING = False   # top-right bambu corner overlay
# These three were read by skills/holographic_overlay (getattr default False) but
# never defined here, and _apply_user_settings only applies keys that exist in
# this module, so no user_settings.json could ever switch them on. Defined now
# (2026-10-12), same retired group, same default: the unified HUD shows the same
# data. The on-demand voice commands (holo_hud_v2, status_ring_v2,
# arc_reactor_status) work regardless.
HOLO_HUD_V2_AUTO_LAUNCH           = False   # holo HUD v2 (reactor + transcript)
HOLO_ARC_REACTOR_STATUS_AUTO_LAUNCH = False  # four-quadrant CPU/RAM/GPU/NET ring
HOLO_STARK_STATUS_RING_AUTO_LAUNCH = False  # top-centre Stark status ring

# ── Bambu chamber-camera HUD (hud/bambu_camera_hud.py) ──────────────────
# Master switch for the live printer-camera surface. When True, JARVIS can
# show the H2D's built-in camera in a movable HUD panel (voice: "show the
# printer camera"), and the frame grabber (core/bambu_camera.py) is allowed
# to pull frames over the LAN. The camera is fetched via the printer's
# authenticated LOCAL stream — RTSPS on port 322 for the H2D/X-class
# (requires "LAN Only Liveview" enabled on the printer screen), with a
# port-6000 JPEG-stills fallback for P1/A1-class printers. No Bambu Cloud
# round-trip. Reuses the existing BAMBU_PRINTER_IP / BAMBU_ACCESS_CODE
# credentials. Set False to disable the feature entirely (grabber + widget).
# Unlike the retired overlays above this is NOT auto-launched at boot — it's
# summoned on demand and (optionally) auto-shown while a print is active via
# BAMBU_CAMERA_AUTO_WHILE_PRINTING below.
HUD_BAMBU_CAMERA = True
# When True (and HUD_BAMBU_CAMERA is on), the camera panel auto-shows while a
# print is RUNNING/PAUSE/PREPARE and retires shortly after — same watcher
# pattern as the retired bambu corner overlay. Default False so the camera is
# opt-in / on-demand and never pops up unbidden.
BAMBU_CAMERA_AUTO_WHILE_PRINTING = False


# ─── Auto-switch default audio on headset power (audio/audio_switch.py) ──
# A USB-dongle wireless headset (e.g. a ExampleBrand ELITE) keeps its dongle
# plugged in whether the headset is ON or off, so plug/unplug detection misses
# the power state.
#
# CORRECTED 2026-09-05. The sentence that stood here until now said "Windows
# flips the headset's audio ENDPOINT Active<->NotPresent instead; this watcher
# polls that". That is FALSE and was never measured. Measured 2026-09-04 with
# the ExampleBrand ELITE POWERED OFF, Windows reported BOTH of its endpoints
# Status=OK / Active, because the endpoint belongs to the DONGLE. The watcher
# reads the dongle's Corsair vendor HID report (audio/void_link.py) instead,
# which is three-valued (on / off / genuinely unknown), and unknown HOLDS.
#
#   PLAYBACK  headset ON  -> default = the headset (remembers the prior default)
#             headset OFF -> prior default, else AUDIO_AUTOSWITCH_FALLBACK
#   RECORDING (AUDIO_AUTOSWITCH_MIC only)
#             headset ON  -> default mic = the headset's microphone
#             headset OFF -> remembered mic, else AUDIO_AUTOSWITCH_MIC_FALLBACK
#
# Opt-in. HEADSET/FALLBACK are case-insensitive substrings of the Windows
# device friendly name (see `python -m audio.audio_switch --list`).
AUDIO_AUTOSWITCH_ENABLED  = os.getenv("JARVIS_AUDIO_AUTOSWITCH", "").lower() in ("1", "true", "yes", "on")
AUDIO_AUTOSWITCH_HEADSET  = os.getenv("JARVIS_AUDIO_HEADSET", "")    # e.g. "ExampleBrand ELITE"
AUDIO_AUTOSWITCH_FALLBACK = os.getenv("JARVIS_AUDIO_FALLBACK", "")   # e.g. "Realtek USB2.0 Audio"


def _env_float(name: str, default: float) -> float:
    """float(os.getenv(name)), or `default` when it is unset or blank. A value
    that is not a finite number also gets `default`, plus ONE warning line on
    stderr: this runs at import, and the monolith imports core.config at module
    top level, so a bare float("abc") here stopped JARVIS from booting at all
    (audit A86)."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("not finite")
        return value
    except (TypeError, ValueError):
        try:
            import sys
            print(f"[config] WARNING: {name}={raw[:40]!r} is not a number; "
                  f"using the default {default}", file=sys.stderr, flush=True)
        except Exception:
            pass
        return default


AUDIO_AUTOSWITCH_POLL_S   = _env_float("JARVIS_AUDIO_POLL_S", 3.0)

# The INPUT half — make the MICROPHONE follow the headset's power too.
# Separate from AUDIO_AUTOSWITCH_ENABLED and OFF by default: it writes the
# default RECORDING endpoint, and getting that wrong is how JARVIS goes deaf
# (measured 2026-09-05 00:48-00:52 — the output moved to the speakers, the
# input stayed on the powered-off headset, and the VAD read peak RMS 0.0000).
AUDIO_AUTOSWITCH_MIC = os.getenv("JARVIS_AUDIO_MIC_FOLLOW", "").lower() in ("1", "true", "yes", "on")

# The desk microphone to fall back to when the headset powers off. It needs its
# OWN setting and must NOT borrow AUDIO_AUTOSWITCH_FALLBACK: measured
# 2026-09-05, that setting's value on this machine ("Realtek USB2.0 Audio") has
# ZERO Active RECORDING endpoints — Line In and Microphone both Unplugged,
# Internal AUX Jack Disabled — so reusing it would resolve to nothing and
# silently no-op, which is the exact failure shape (a device of the wrong
# direction sitting in a fallback slot, saying nothing) that this module was
# rewritten to eliminate. Blank = the input half has nothing to fall back to
# and will say so loudly rather than move the microphone somewhere unverified.
# Check a candidate with `python -m audio.audio_switch --list-mics`.
AUDIO_AUTOSWITCH_MIC_FALLBACK = os.getenv("JARVIS_AUDIO_MIC_FALLBACK", "")  # e.g. "Example Desk Mic"

# How long the SELECTED headset microphone may produce literal digital silence,
# while the capture loop is demonstrably running, before the watcher moves off
# it. This is the ON side's only signal test and the only place in the audio
# auto-switch that measures HEARING rather than SELECTION.
#
# WHY IT EXISTS. The ON side fired once, on the power-up transition, and then
# never looked again: `if was_on is True: return None` was the whole
# steady-state branch. So a headset that is powered ON but hearing nothing —
# boom mic flipped up (its own hardware mute), the endpoint muted in Windows,
# the owner in another room — got the default recording endpoint moved onto it
# and kept it, for hours. The OFF rescue cannot help there, because the headset
# MEASURES powered on, and nothing consulted the microphone's actual signal.
#
# 60 s, not 30. core.audio_processor already WARNS at MIC_SILENT_WARN_SECONDS
# = 30 s; this MOVES a device, so it wants a longer, more confident window and
# deliberately sits behind that warning rather than racing it.
# <= 0 switches the watchdog off entirely (the ON side then behaves as it did
# before 2026-09-05, i.e. fire-once-and-never-re-check).
AUDIO_AUTOSWITCH_MIC_SILENT_S = _env_float("JARVIS_AUDIO_MIC_SILENT_S", 60.0)

# While any media session is Playing, the OUTPUT switch (headset on/off) waits:
# a video pauses when its output device changes (10-09 census: ~16 switches in
# 10 days, each paused HBO). The switch happens once playback has been quiet
# for a few seconds, or after a bounded wait. Mic switching is never deferred.
AUDIO_AUTOSWITCH_DEFER_DURING_MEDIA = True


# ─── Audio-device flap damping (bobert_companion + core/audio_flap.py) ─
# 2026-09-29: a desk mic's Windows endpoint went Active <-> NotPresent every
# ~20-40 s (USB still connected), Windows bounced the default recording device
# between it and a powered-off headset, and JARVIS spoke 17 audio-device
# sentences in ~10 minutes to an empty room. Every audio-device sentence
# ("Switched to ...", "I may not be able to hear you ...", its recovery line,
# speaker switches) now goes through one governor:
#   * a device that changes AUDIO_FLAP_THRESHOLD times inside
#     AUDIO_FLAP_WINDOW_S is FLAPPING: ONE plain sentence, then quiet until it
#     has gone twice that window (10 min at the defaults) without a change,
#     which is also said once. AUDIO_FLAP_THRESHOLD below 2 turns it off.
#   * at most one audio-device sentence per AUDIO_ANNOUNCE_MIN_GAP_S; a newer
#     one replaces a held or still-queued older one. 0 turns the gap off.
#   * the capture device follows a moved Windows default only once the new
#     default has held for AUDIO_REPICK_STABLE_S, unless the current device is
#     gone (no longer an Active endpoint). 0 = follow on the first pass.
# Floats are float literals (an int default would make _apply_user_settings
# truncate a saved 7.5 to 7). Changes apply on the next start.
AUDIO_FLAP_WINDOW_S      = 300.0   # s: window the changes are counted in
AUDIO_FLAP_THRESHOLD     = 3       # changes inside the window = flapping
AUDIO_ANNOUNCE_MIN_GAP_S = 60.0    # s: at most one audio-device sentence per
AUDIO_REPICK_STABLE_S    = 8.0     # s a new default must hold before JARVIS follows it
# AUDIO_PERIODIC_REENUM (2026-11-17, overhaul reliability-01): False = PortAudio
# is re-enumerated only on a real device change (the live Windows endpoint list
# changed, a default move, a failed open), plus the old 300 s sweep on a host
# where that list cannot be read. True = the old forced re-enumeration every
# 300 s as well, which closes and reopens the always-open microphone, the wake
# stream and the loopback. Live 11-16/11-17: 209 forced re-enumerations, every
# ~5 min all night, against 10 real default moves the watch had already caught.
# Log: "[audio] re-enumeration mode: ...". Read at each refresh pass.
AUDIO_PERIODIC_REENUM    = False
# AUDIO_FOLLOW_NEW_MIC (2026-11-17, overhaul speech-mic-announce): True (default,
# unchanged behaviour) = a new Windows default microphone is followed after
# AUDIO_REPICK_STABLE_S, as always (a mic he picks on the Stream Deck that was off
# at boot must work). False (opt-in) = a microphone that was NOT there when JARVIS
# started (or that he never chose this session) and is not the headset /
# AUDIO_AUTOSWITCH_MIC_FALLBACK / a PREFERRED_INPUT_DEVICES entry does NOT take
# the microphone over: JARVIS keeps the mic it is on, SAYS once that a new one
# appeared, and switches only on "use the new microphone". Only while the mic
# JARVIS is on is still present (a gone mic is always left). Log:
# "[audio] new microphone". Read at each refresh pass.
AUDIO_FOLLOW_NEW_MIC     = True


# ─── Mic / speaker device selection (bobert_companion _refresh_devices) ─
# These live HERE (not in bobert_companion.py) so the Settings GUI mic-device
# picker -> data/user_settings.json -> _apply_user_settings() override path
# reaches them; bobert_companion.py consumes them via `from core.config import *`.
# Moved out of the monolith 2026-06 to fix the blocker where a written
# MICROPHONE_INDEX never reached the runtime (it was redeclared in the monolith
# AFTER the wildcard import, so the override was silently shadowed).
#
# PREFERRED_*_DEVICES — ordered lists of device-name substrings. Bobert picks
# the first connected match and auto-switches as devices come/go. Seeded from
# the JARVIS_PREFERRED_INPUT_DEVICES / _OUTPUT_DEVICES env vars (comma-separated
# substrings); empty default => use whatever the OS reports as default.
PREFERRED_INPUT_DEVICES  = [s.strip() for s in os.getenv("JARVIS_PREFERRED_INPUT_DEVICES", "").split(",") if s.strip()]
PREFERRED_OUTPUT_DEVICES = [s.strip() for s in os.getenv("JARVIS_PREFERRED_OUTPUT_DEVICES", "").split(",") if s.strip()]

# Manual overrides — set to an integer index to FORCE a specific device and
# disable auto-switching. None = use the PREFERRED_*_DEVICES lookup above. A
# NEGATIVE MICROPHONE_INDEX is the "hard-off / no mic" contract (staging green
# candidate, or the GUI's "Off (no mic)" choice): _mic_input_disabled() reads it
# so no capture stream is ever opened (it must NOT fall through to the system
# default mic). The picker persists the int (or null) — see settings_window.py.
MICROPHONE_INDEX = None
SPEAKER_INDEX    = None


# ─── Bambu H2D 3D printer credentials ──────────────────────────────────
# Leave blank to disable monitoring. Pull from the printer's touchscreen
# → LAN Only (IP + access code) and Bambu Handy → Firmware Version (SN).
BAMBU_PRINTER_IP  = os.getenv("BAMBU_PRINTER_IP",  "")   # env/.env only - never commit
BAMBU_ACCESS_CODE = os.getenv("BAMBU_ACCESS_CODE", "")   # env/.env only - never commit
BAMBU_SERIAL      = os.getenv("BAMBU_SERIAL",      "")   # env/.env only - never commit


# ─── iTunes auto-launch (Apple Music COM bridge) ───────────────────────
# When True, `_get_itunes()` will spawn iTunes.exe if the COM Dispatch
# can't find a running instance. When False (default), the music
# actions return a friendly error and do NOT pop iTunes open. Apple
# Music / Spotify / YouTube streaming actions are unaffected — those
# use the browser auto-play pipeline, not iTunes COM. NOTE: the parent
# module still calls _itunes_bridge.set_auto_launch(ITUNES_AUTO_LAUNCH)
# right after the import so the bridge picks the live value at boot.
ITUNES_AUTO_LAUNCH = False


# ─── Apple Music app (UWP) autostart + keep-alive ──────────────────────
# The Microsoft-Store Apple Music app (process AppleMusic.exe) has NO COM
# automation surface and NO system tray of its own, so JARVIS hosts the
# controls in ITS tray and drives playback only the LEGITIMATE way: launch
# the app via its AUMID and send OS media keys. These two opt-in flags let
# the user keep the app permanently running so those tray controls always
# have something to talk to. The keeper (audio/apple_music_keeper.py) reads
# them; it NEVER launches anything in staging/test. Both default False so a
# fresh install never pops the app open uninvited.
#
# APPLE_MUSIC_AUTOSTART — launch the Apple Music app once when JARVIS starts.
# APPLE_MUSIC_KEEP_OPEN — keep-alive: a background loop re-launches the app if
#   it gets closed (only ever (re)launches when it is NOT already running, so
#   it never steals focus on a tick where the app is already up).
APPLE_MUSIC_AUTOSTART = False
APPLE_MUSIC_KEEP_OPEN = False

# APPLE_MUSIC_PLAYLIST_LINKS — direct links for "play my X playlist", as
# {"playlist name": "https://music.apple.com/..."}: the playlist page's address
# (https://music.apple.com/library/playlist/p.XXXX) or its Share > Copy Link.
# A named playlist opens straight on its own page, so nothing has to find its
# tile on screen first. Names match case- and apostrophe-insensitively; only
# https://music.apple.com/ links are used. Empty = the Library > Playlists
# route (keyboard first, vision last).
APPLE_MUSIC_PLAYLIST_LINKS: dict = {}


# ─── Which Claude subscription runs JARVIS's Claude Code jobs (2026-10-14) ──
# core/claude_accounts.py. Every Claude Code job JARVIS spawns (upgrade loop,
# multi-agent pipeline, dry audit, overnight ideas) bills a signed-in Claude
# subscription, never API credits. With a date here, jobs run on a SECOND
# Claude Code profile first - its own config folder, signed in once by the
# owner - through that date (inclusive), and on the default profile whenever
# that one is at its 5-hour or weekly limit (back to it when the limit
# resets). Empty = off: the default profile only, as before.
#   CLAUDE_PRO_FIRST_UNTIL  "YYYY-MM-DD", the second account's last day.
#   CLAUDE_PRO_CONFIG_DIR   its Claude Code config folder ("" = ~/.claude-pro).
# The sign-in lives in that folder; JARVIS never reads or stores a token.
CLAUDE_PRO_FIRST_UNTIL = ""
CLAUDE_PRO_CONFIG_DIR = ""


# ─── Overnight self-improvement engine ─────────────────────────────────
# OVERNIGHT_UPGRADE_ENABLED = True starts the background IDEA thread (it polls
# for idle + gap thresholds and writes proposals to jarvis_todo_proposed.md -
# it never runs an upgrade on its own) and lets the owner's explicit `upgrade`
# request / tray "Run Upgrade Now" start a SAFE run (separate git worktree, the
# approved queue in jarvis_todo.md, one commit per task, branch left for
# review: tools/selfup_runner.py). False = both are off. Redesigned 2026-10-15.
OVERNIGHT_UPGRADE_ENABLED  = False  # PAUSED 2026-05-30 pending post-fix stabilization (was True)
OVERNIGHT_IDLE_MINUTES     = 30    # minutes of silence before an idea cycle fires
OVERNIGHT_CYCLE_GAP_HOURS  = 0.5   # minimum hours between cycles
OVERNIGHT_MODE_HOURS       = 8     # how long .overnight_active persists

# ─── Update checker ────────────────────────────────────────────────────
# UPDATE_CHECK_ENABLED = True lets a running instance compare itself to the
# latest GitHub release on boot (once/day, cached in data/update_check.json)
# and queue a single spoken nudge when a newer version exists. Needs a token
# (JARVIS_GITHUB_TOKEN / GITHUB_TOKEN) for the private repo; degrades silently
# without one. See core/update_checker.py.
UPDATE_CHECK_ENABLED       = True


# ─── Personal-files RAG (Khoj-style second brain) ──────────────────────
# Watched folders, embed, semantic search. Read by skills/personal_rag.py
# at autostart. Every knob can be changed at runtime via the
# rag_configure action ('paths=…', 'embed_model=…', etc).
# RAG_ENABLED — master switch for the personal-RAG autostart. When False the
# skill still registers its actions (rag_status etc.) but never indexes or
# loads the embedding model, so it consumes no VRAM. Exposed in the Settings
# GUI so the VRAM-budget bar can account for the ~0.3 GB nomic-embed-text load.
# RAG_EMBED_MODEL — Ollama embedding model. 'nomic-embed-text' runs on
# the 3090 at 200+ docs/sec.
RAG_ENABLED         = True
RAG_INDEX_PATHS = [
    os.path.join(os.path.expanduser("~"), "Documents"),
    os.path.join(os.path.expanduser("~"), "Desktop"),
    os.path.join(os.path.expanduser("~"), "OneDrive"),
]
RAG_EMBED_MODEL     = "nomic-embed-text"
RAG_OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/embeddings"
RAG_RERANKER_MODEL  = "BAAI/bge-reranker-base"
# RAG_EXCLUDE_GLOBS — what file search must never read. fnmatch globs, matched
# case-insensitively, with / and \ treated alike. Two kinds:
#   * a pattern WITH a slash is matched against the whole path
#     ("*/node_modules/*" skips every node_modules folder);
#   * a pattern WITHOUT a slash is matched against the file's NAME and the
#     name of every folder between the watched root and the file, so
#     "*password*" skips "Router Passwords.txt" AND "Passwords/bank.md".
#     Folders at or above the watched root (your user folder, the root
#     itself) are never tested, so a root under ".../Compass/" still works.
# The first block is the indexer's structural skips. The second is the
# secret-shaped names: passwords, secrets, credentials, tokens, API and
# private keys, .env / id_rsa / .pem / .key / .pfx / .kdbx files, wallets,
# recovery and backup codes, BitLocker, 2FA, and device-inventory exports.
# The third is every .csv / .tsv export: they often hold credential or device
# dumps. "*pass*" also catches names like "compass" or "passport" on purpose:
# for secrets a missed search beats a leaked one.
# A file that is already indexed and later matches a pattern is DROPPED from
# the index on the next scan (the file itself is never touched), and search
# refuses its hits straight away, before that scan has finished.
# OVERRIDE = REPLACE: a RAG_EXCLUDE_GLOBS saved in data/user_settings.json
# REPLACES this whole list; it is NOT merged with it. To add a pattern, copy
# the full list into the settings file and add to the copy — a saved list
# without the secret patterns lets secret files be indexed again.
RAG_EXCLUDE_GLOBS = [
    # structural
    "*/.git/*", "*/node_modules/*", "*/__pycache__/*", "*/.venv/*",
    "*/venv/*", "*/dist/*", "*/build/*", "*/.cache/*", "*/.next/*",
    "*/Library/Caches/*", "*/AppData/Local/*", "*/AppData/Roaming/*",
    "*.tmp", "*.lock", "*.cache",
    # secret-shaped names
    "*pass*", "*password*", "*passwd*", "*secret*", "*credential*",
    "*creds*", "*token*", "*apikey*", "*api?key*", "*private?key*",
    "*privatekey*", "*.env*", "*id_rsa*", "*.pem*", "*.key*", "*.pfx*",
    "*.kdbx*", "*wallet*", "*recovery*", "*bitlocker*", "*2fa*",
    "*backup?codes*", "*backupcodes*", "*level?devices*",
    # spreadsheet exports
    "*.csv", "*.tsv",
]


# ─── Robot eye / mouth scaling (Phase 1E) ──────────────────────────────
# Robot-only tuning. Inert when ROBOT_ENABLED=False; kept here so
# core/state.py doesn't need a back-reference into bobert_companion for
# the audio_master + debug flag seeds below.
MIRROR_EYES_X = False
MIRROR_EYES_Y = False
MOUTH_SCALE   = 9.0     # RMS → mouth-open amount; raise if mouth barely moves


# ─── Audio processor (Phase 1E) ────────────────────────────────────────
# Real-time mic cleanup (core/audio_processor.py): echo-cancel JARVIS's
# own playback, suppress stationary background noise, AGC to a target
# RMS before STT. VAD still runs on the RAW signal so existing
# VAD_THRESHOLD tuning isn't invalidated — the processed chunks are
# what we feed to Whisper.
AUDIO_PROCESSING_ENABLED = True

# Per-stage switches under the AUDIO_PROCESSING_ENABLED master. Each seeds
# the matching runtime toggle in core/state.py (_audio_aec/ns/agc_enabled),
# which the tray's Audio Controls submenu flips at runtime. Default True =
# the prior hardcoded behaviour (all three stages on), so nothing changes
# unless the user turns one off in the Settings GUI / user_settings.json.
#   AUDIO_ECHO_CANCEL    — cancel JARVIS's own playback bleeding into the mic
#   AUDIO_NOISE_SUPPRESS — suppress stationary background noise
#   AUDIO_AGC            — auto-gain the mic to a target RMS before STT
AUDIO_ECHO_CANCEL    = True
AUDIO_NOISE_SUPPRESS = True
AUDIO_AGC            = True


# ─── VAD debug print (Phase 1E) ────────────────────────────────────────
# When True, "[vad] peak RMS = X" prints after each utterance so you can
# tune VAD_THRESHOLD precisely. Flipped at runtime via the tray Debug
# Mode toggle, which mirrors into _debug_mode[0] in core/state.py.
# False since v3.0.26: with it on, the per-capture [vad] / [auto-gain] lines
# were most of a 30,000-line day (11-16 18:55 session). The 10-minute
# "[vad-floor]" line (core/capture_chain.CaptureBook) keeps the counts.
VAD_DEBUG = False


# ─── Standby auto-engage loop (skills/standby_audio_detect) ────────────
# Independent background loop that runs whisper-tiny on a short rolling
# mic buffer to catch *vocal* music (intelligible lyrics) the spectral
# classifier alone can miss. When sustained-lyric content is detected
# for STANDBY_LOOP_MATCH_WINDOWS consecutive checks AND the headset is
# the active output, JARVIS auto-engages standby/wake-word-only mode and
# TTS "I'll wait until you call, sir". Off entirely without librosa.
STANDBY_LOOP_ENABLED              = True
STANDBY_LOOP_BUFFER_SECONDS       = 3.0     # rolling mic buffer fed to whisper
STANDBY_LOOP_CHECK_INTERVAL_SEC   = 5.0     # cadence between checks
STANDBY_LOOP_MATCH_WINDOWS        = 3       # consecutive windows to trip (3 × 5s = 15s)
STANDBY_LOOP_ONSET_ENERGY_MIN     = 0.30    # librosa onset_strength mean ≥ this = musical
STANDBY_LOOP_RHYME_RATIO_MIN      = 0.30    # share of word-pairs sharing 2-char suffix
STANDBY_LOOP_WHISPER_MODEL        = "tiny"  # whisper model name (kept small for latency)
# STANDBY_WHISPER_PREFER_GPU — load this loop's whisper-tiny on the GPU first.
# CPU by default to preserve VRAM for the local LLM: the resident 30B fills
# almost all of the 24GB, so a CUDA-resident whisper here competes for the last
# few hundred MB and has contributed to an OOM crash. Left False, the loop loads
# on CPU (int8 — whisper-tiny is cheap there). Set True only when there's VRAM
# headroom to opt back into the faster CUDA-first path (float16, frees a CPU
# core), which falls back to CPU/int8 if the GPU load fails. The card is the
# listen card (LISTEN_GPU), never cuda:0 = the brain's 3090 (2026-10-04).
STANDBY_WHISPER_PREFER_GPU        = False


# ─── User settings overrides (data/user_settings.json) ─────────────────
# The tray Settings GUI (tools/settings_window.py) writes data/user_settings.json
# (gitignored). Apply those overrides over the defaults above so a saved setting
# takes effect on the next start — and because bobert_companion.py does
# `from core.config import *` AFTER this module finishes importing, every
# consumer (the monolith, core.voice_pipeline, the skills) sees the overridden
# value with no extra wiring.
#
# Secrets are env/.env ONLY (see the BAMBU_* constants: "never commit"). The
# apply-loop below blindly overrides any config constant named in the settings
# file, so a credential written there — as the printer-reconnect flow once did —
# would defeat the env contract AND persist a secret into a settings file. These
# keys are therefore never sourced from user_settings.json. 2026-07-15.
_ENV_ONLY_KEYS = frozenset({"BAMBU_PRINTER_IP", "BAMBU_ACCESS_CODE", "BAMBU_SERIAL"})


# ─── Amazon order tracker (skills/amazon_order_tracker.py) ──────────────────
# AMAZON_TRACKING_ENABLED - polls the mailbox every 15 minutes for Amazon
#   shipment mail and announces shipped / out for delivery / delivered / delayed.
#   ON by default since 2026-10-12 because with no mailbox sign-in it does
#   nothing at all: the poller idles, nothing is spoken at boot, and "check my
#   orders" answers "I need a Google sign-in first, sir". The sign-in is a
#   one-time READ-ONLY Gmail grant made from a terminal:
#       python -m skills.amazon_order_tracker --auth-gmail
#   (needs gmail_credentials.json, the OAuth client file, at the project root).
#   Moved here from bobert_companion.py so it can be switched in Settings.
AMAZON_TRACKING_ENABLED = True
# AMAZON_TRACKER_DEFER_BACKEND_CHECK (2026-11-21, reliability-11 BOOT-1): the
#   tracker's "is a mailbox signed in" check imports the Google client
#   libraries (about 14 s cold; 16 s of the 11-20 boot). True (default) = the
#   check and its "[amazon] order tracker active/idle" line run on the poll
#   thread after its 45 s initial delay, so skill loading does not wait for
#   it. False = checked on the boot thread inside register(), as in v3.0.26.
#   Changes apply on the next start.
AMAZON_TRACKER_DEFER_BACKEND_CHECK = True

# ─── Game low-power mode (skills/game_mode.py) ─────────────────────────────
# JARVIS gets out of the way while a game runs: the local brain is repointed at
# a SMALLER tag (in process only — nothing here is persisted, so any restart
# undoes the whole mode with zero cleanup code), the big model is unloaded, and
# the camera/gesture/diagnostic luxuries pause. It never gates the LLM: there is
# no cloud on this box (AI_BACKEND=ollama, MODEL_ROUTING all-local), so
# suppressing local chat would MUTE JARVIS, not reroute him.
#
# These constants MUST be declared here even though the skill owns the logic:
# _apply_user_settings() below skips any key that is `not in globals()`, so an
# undeclared setting is silently dropped and the owner's saved value never
# reaches the runtime. That is this project's defining bug class.
#
# ON by default (2026-10-12, owner decision): the watcher starts at boot and the
# mode engages by itself when a game holds the foreground. Set false to use it
# by voice only ('game mode on' / 'low power mode').
GAME_MODE_ENABLED = True
# Also recognise a fullscreen game that is NOT in GAME_MODE_PROCESS_HINTS
# (2026-10-12): the foreground window must cover its whole monitor, must not be
# a browser / media player / meeting / remote-desktop / office app, and its
# executable must live under one of GAME_MODE_PATH_MARKERS (a game-store
# library folder). An unrecognised fullscreen app is only logged, never treated
# as a game; 'treat this as a game' adds it for the session.
GAME_MODE_DETECT_FULLSCREEN = True
GAME_MODE_PATH_MARKERS = [
    "\\steamapps\\common\\", "\\epic games\\", "\\riot games\\",
    "\\gog galaxy\\games\\", "\\gog games\\", "\\xboxgames\\",
    "\\battle.net\\", "\\blizzard\\", "\\ubisoft game launcher\\games\\",
    "\\ea games\\", "\\origin games\\", "\\rockstar games\\", "\\games\\",
]
# While game mode is engaged JARVIS stays quiet (2026-10-12): unsolicited
# speech (proactive remarks, queued status lines, nudges) is held in the speech
# queue, in order, and spoken after the game as one short "Earlier, sir"
# recap. Your own timers / reminders, the guard-mode alert and urgent lines
# (a print failure) are still spoken, and anything you say to him is answered.
GAME_MODE_QUIET = True
# EXACT executable basenames, lower-case. NOT substrings: measured live
# 2026-09-04 there are four Fortnite processes at once (FortniteBootstrapper,
# FortniteLauncher, FortniteClient-Win64-Shipping_EAC_EOS, and the real
# FortniteClient-Win64-Shipping), and a substring test matches the EAC wrapper
# too. Ships with exactly one entry because one is all that has been measured;
# "JARVIS, treat this as a game" adds more.
GAME_MODE_PROCESS_HINTS = ["fortniteclient-win64-shipping.exe"]
# The brain to run while gaming. gemma4:12b — 7.6 GB on disk, ~9 GB calibrated
# @16k, MULTIMODAL so see_screen keeps working. Do NOT "escalate" to
# gemma4:latest: core/vram_budget.py calls it 4 GB, but live `ollama list` on
# 2026-09-04 measures the installed blob at 9.6 GB — BIGGER than gemma4:12b.
# game_mode._pick_game_brain() re-checks this against live /api/tags and refuses
# any candidate that is not measurably smaller than the tag it replaces.
GAME_MODE_BRAIN = "gemma4:12b"
GAME_MODE_POLL_SECONDS = 5.0
# The game must hold the FOREGROUND continuously for this long before the mode
# engages — entry fails closed, so a game merely launching behind his work never
# trips it. Exit is owned by PROCESS LIFETIME, so alt-tab never exits.
GAME_MODE_ENTER_DWELL_SECONDS = 20.0
GAME_MODE_REQUIRE_FOREGROUND = True
# The game pid must be gone this long before restoring — a crash-and-relaunch
# must not thrash two big model loads back to back.
GAME_MODE_EXIT_GRACE_SECONDS = 45.0
# Deadman ceiling (L3). Past this with the game gone, the watcher force-exits
# regardless of internal state; past 2x it exits unconditionally.
GAME_MODE_MAX_SECONDS = 43200.0          # 12 h
# How long to wait after the unload before taking the 'after' sample.
GAME_MODE_VERIFY_DELAY_SECONDS = 8.0
# Below this MEASURED VRAM delta the mode reports FAILURE and shows a failure
# state. A mode that claims memory it did not free is the defect this whole
# feature is written against.
GAME_MODE_MIN_VRAM_DELTA_MB = 3000
# How long Ollama keeps the local brain loaded after a request (2026-10-02).
# Every local chat / warm / re-prime request sends this same value (a request
# without one resets the resident timer). "20m" = today's behaviour; -1 keeps
# it loaded until game mode or a restart unloads it - the owner chose that on
# 2026-10-02 after a 10 s reload on the first command after a 20 min break.
# Any Ollama duration string ("2h") or a number of seconds also works.
LOCAL_KEEP_ALIVE = "20m"

# ─── Background brain on a second Ollama (v3 W13) ───────────────────────
# Background jobs (learn_batch, session_checkpoint, ltm_reflect ...) share the
# 3090's ONE Ollama slot with the voice brain, and each evicts its cached
# ~12k-token prompt. With BACKGROUND_LLM_BASE_URL set, ONLY the non-spoken
# callers on core.background_llm.REMOTE_OK_CALLERS post to that CPU-only
# Ollama (the Unraid box, e.g. "http://203.0.113.9:11434") and fall back to
# the main brain when it fails (60 s health memo). "" (default) = every
# background call stays on the main brain exactly as before. Owner-facing
# calls never go remote. The URL is per-machine (core/peer_settings treats any
# *_URL as local), so the Dell is not silently pointed at it.
# BACKGROUND_LLM_MODEL: the tag pulled on that host. BACKGROUND_LLM_TIMEOUT_S:
# read timeout for one remote job (a CPU box is slow; the job is not waiting
# for the owner).
BACKGROUND_LLM_BASE_URL = ""
BACKGROUND_LLM_MODEL = "gemma4:e4b"
BACKGROUND_LLM_TIMEOUT_S = 120
# BACKGROUND_LLM_NUM_CTX: that host's context window, set SERVER-side (never
# sent: a per-request num_ctx would reload the model on a CPU box). Prompts
# larger than it stay on the main brain.
BACKGROUND_LLM_NUM_CTX = 8192
# Re-ping the small model this often so it does not evict on Ollama's clock.
# `keep_alive: "20m"` is HARDCODED in the chat payload (bobert_companion.py:
# 11148), so a long keep_alive cannot be pinned from outside — but the refresh
# only ever fires when the model is ALREADY RESIDENT, so it can never itself
# cause a load. 0 disables it.
GAME_MODE_KEEP_WARM_SECONDS = 600.0
# Say nothing on entry by default — he is mid-match.
GAME_MODE_ANNOUNCE = False


# ── settings-window fixes 2026-09-30: an unreadable file is LOUD ──────────
# A user_settings.json that exists but can't be applied used to be skipped in
# silence, so JARVIS ran on the built-in defaults with nothing said. Now it is
# printed at import (console) and kept here for bobert_companion.setup_logging
# to repeat into the session log, which doesn't exist yet at import time.
_USER_SETTINGS_ERROR = None


def _report_user_settings_failure(path: str, why: str) -> None:
    global _USER_SETTINGS_ERROR
    _USER_SETTINGS_ERROR = (
        f"{path} could not be applied ({why}) — EVERY saved setting is being "
        f"ignored and JARVIS is running on the built-in defaults. Fix the file "
        f"(the Settings window shows where) and restart.")
    try:
        import sys
        print(f"[config] WARNING: {_USER_SETTINGS_ERROR}", file=sys.stderr,
              flush=True)
    except Exception:
        pass


# ── Safety lists: a saved file may ADD entries, never remove shipped ones ──
# Audit P3-2, 2026-10-01. The list branch below REPLACES a list wholesale, so a
# saved "CONFIRM_KEYWORDS": [] (a bad hand edit, a half-written file) made
# bobert_companion._needs_confirmation return False for EVERY purchase, delete
# and format — with nothing said. The shipped entries, captured HERE before the
# apply at the bottom of this file, are a floor: a saved list is unioned onto
# them, and a save that leaves one out (or isn't a list at all) is reported on
# stderr and kept in _SAFETY_SETTINGS_WARNINGS for setup_logging to repeat into
# the session log. Underscore-prefixed, so the apply loop can't override the
# floor itself. SCREENSHOT_PRIVACY_BLOCKLIST ships empty (opt-in), so its floor
# is empty today; the entries the owner adds still apply unchanged.
_SAFETY_LIST_BASELINE = {
    "CONFIRM_KEYWORDS": tuple(CONFIRM_KEYWORDS),
    "SCREENSHOT_PRIVACY_BLOCKLIST": tuple(SCREENSHOT_PRIVACY_BLOCKLIST),
}
_SAFETY_SETTINGS_WARNINGS: list = []


def _warn_safety_setting(msg: str) -> None:
    _SAFETY_SETTINGS_WARNINGS.append(msg)
    try:
        import sys
        print(f"[config] WARNING: {msg}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _merge_safety_list(key: str, val, cur):
    """The value `key` gets from a saved `val`: the shipped floor plus every
    saved non-blank string not already in it (case-insensitive). A non-list
    `val` keeps `cur`. Either way a save that would shrink the list is
    reported, naming what it left out."""
    base = list(_SAFETY_LIST_BASELINE[key])
    if not isinstance(val, (list, tuple)):
        _warn_safety_setting(
            f"{key} in user_settings.json is a {type(val).__name__}, not a "
            f"list — ignored; the built-in safety list stays in force.")
        return cur
    saved = [v for v in val if isinstance(v, str) and v.strip()]
    seen = {b.strip().lower() for b in base}
    merged = list(base)
    for v in saved:
        if v.strip().lower() not in seen:
            seen.add(v.strip().lower())
            merged.append(v)
    wanted = {v.strip().lower() for v in saved}
    left_out = [b for b in base if b.strip().lower() not in wanted]
    if left_out:
        _warn_safety_setting(
            f"{key} in user_settings.json leaves out {', '.join(left_out)} — "
            f"built-in safety entries can't be removed, so they stay on.")
    return type(cur)(merged) if isinstance(cur, (list, tuple)) else merged


# Safe + best-effort (the second import-time I/O in this file, after
# RAG_INDEX_PATHS): we override ONLY a constant that already exists here — so the
# GUI's schema, which is curated FROM this file, is the allow-list — coerce to
# the existing constant's type, and leave the default on any error. A missing
# file (fresh install, before the GUI ever ran) is a silent no-op; a file that
# exists but can't be read is reported (above).
# One-time settings migration (v3.0.26). VAD_DEBUG used to ship True, and every
# Settings-GUI save before then froze that old default into the owner's file,
# so flipping the shipped default alone left the per-capture "[vad] peak" and
# "[auto-gain]" lines printing live. A VAD_DEBUG true found WITHOUT the marker
# below is that frozen default: it is turned off ONCE and the marker recorded
# in the file ("_migrated"), so a later deliberate true is kept for good.
# The write is best effort; the in-memory value is migrated either way, and a
# failed write just retries on the next start.
_SETTINGS_MIGRATIONS = (
    ("vad_debug_default_off_3.0.26", "VAD_DEBUG", True, False),
)


def _migrate_stale_default_overrides(path: str, data: dict) -> None:
    try:
        done = data.get("_migrated")
        if not isinstance(done, list):
            done = []
        changed = False
        for tag, key, stale, fresh in _SETTINGS_MIGRATIONS:
            if tag in done:
                continue
            if key in data and data[key] is stale:
                data[key] = fresh
                print(f"[settings] migrated {key}: {stale} was the old "
                      f"shipped default, now {fresh} (set it again to keep)")
            done = done + [tag]
            changed = True
        if not changed:
            return
        data["_migrated"] = done
        import tempfile
        d = os.path.dirname(path) or "."
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp", prefix="usettings_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(tmp, path)
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
    except Exception:
        pass


# None-default keys whose saved value is a FLOAT, not an int index (v3.0.29).
# _apply_user_settings() gives them float(val) / None instead of int(val).
_FLOAT_OR_NONE_KEYS = frozenset({"HAND_MOUSE_MIN_SCORE", "HAND_MOUSE_MIN_HAND_SIZE",
                                 "HAND_MOUSE_ENGAGE_MAX_Y",
                                 # 2026-12-11: home coordinates; int() would
                                 # cut 40.73 to 40 (tens of miles off).
                                 "HOME_LAT", "HOME_LON"})
# None-default keys whose saved value is a LIST (v3.0.29). Only these take one:
# a list saved on an int|None index (MICROPHONE_INDEX, SPEAKER_INDEX) is still
# dropped, as before - the audio code compares those numerically.
_LIST_OR_NONE_KEYS = frozenset({"HAND_MOUSE_SCREEN_RECT", "WHISPER_TEMPERATURES"})
# None-default keys that also take one of these WORDS (v3.0.32): a saved
# "span" on HAND_MOUSE_SCREEN_RECT means "no set area: span every monitor"
# (core/hand_mouse.Params.from_config). The int|None rung would drop it.
_WORD_OR_NONE_KEYS = {"HAND_MOUSE_SCREEN_RECT": ("span",)}


def _apply_user_settings() -> None:
    global _USER_SETTINGS_ERROR
    _USER_SETTINGS_ERROR = None
    _SAFETY_SETTINGS_WARNINGS[:] = []
    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "user_settings.json")
    # One set of settings across the owner's machines (2026-10-20): take the
    # other machine's newer SHARED settings from the bundle already on this
    # disk before the file is read, so this copy boots matching it. Local
    # files only; off without a handoff partner. core/peer_settings.py.
    try:
        from core import peer_settings as _peer_settings
        if path == _peer_settings.SETTINGS_PATH:
            _peer_settings.apply_pending(log=print)
    except Exception:
        pass
    try:
        if not os.path.exists(path):
            return
        # utf-8-sig: PowerShell 5.1's `Set-Content/Out-File -Encoding utf8`
        # writes a BOM, which plain utf-8 json.load rejects.
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as exc:
        _report_user_settings_failure(path, f"{type(exc).__name__}: {exc}")
        return
    if not isinstance(data, dict):
        _report_user_settings_failure(
            path, f"it holds a {type(data).__name__}, not a JSON object")
        return
    # Back-compat aliases: a config constant that was RENAMED still has saved
    # user_settings.json files (and Settings-GUI writes) carrying the OLD key.
    # Map the legacy name onto the current one so the user's override still
    # reaches the live constant instead of being silently dropped by the
    # `key not in g` guard below. 2026-06: AMBIENT_LISTENING_ENABLED was renamed
    # to AMBIENT_LISTEN_ENABLED in v1.20.0; the owner's file still had the old
    # key, so the mic-ambient daemon never autostarted ("not even learning").
    _LEGACY_KEY_ALIASES = {
        "AMBIENT_LISTENING_ENABLED": "AMBIENT_LISTEN_ENABLED",
        # 2026-12-11: the weather home location moved out of the monolith
        # (where a None assignment after the star import beat any setting).
        "OPEN_METEO_LAT": "HOME_LAT",
        "OPEN_METEO_LON": "HOME_LON",
    }
    _migrate_stale_default_overrides(path, data)
    g = globals()
    for key, val in data.items():
        key = _LEGACY_KEY_ALIASES.get(key, key)
        if key.startswith("_") or key not in g or key in _ENV_ONLY_KEYS:
            continue          # existing public, non-secret constants only
        cur = g[key]
        if key in _SAFETY_LIST_BASELINE:
            # Inside a try like every other key: this runs at import, so a
            # raise here would stop core.config importing and JARVIS booting.
            # On any error the shipped list stays (2026-10-02 review).
            try:
                g[key] = _merge_safety_list(key, val, cur)
            except Exception:
                pass
            continue
        # int|None knobs (current value None or a non-bool int) — e.g.
        # MICROPHONE_INDEX / SPEAKER_INDEX — accept an explicit null/blank as
        # "clear to None" (auto / system-default lookup). A None DEFAULT carries
        # no type for the isinstance ladder below to match, so without this the
        # saved value would be silently dropped: that was the MICROPHONE_INDEX
        # picker blocker (an int index written to user_settings.json never
        # reached the runtime). Numeric values coerce to int (a negative index
        # is the GUI's "Off (no mic)" hard-off contract); a non-numeric value
        # (e.g. "abc") raises and is skipped, leaving the default intact.
        _is_int_or_none = cur is None or (isinstance(cur, int)
                                          and not isinstance(cur, bool))
        try:
            if key in _FLOAT_OR_NONE_KEYS:
                # A None default that takes a FLOAT (v3.0.29: the hand mouse's
                # limits, None = the camera's own). The int|None rung below
                # would turn a saved 0.70 into int 0 - a score floor of zero.
                if val is None or (isinstance(val, str) and val.strip() == ""):
                    g[key] = None
                elif not isinstance(val, bool):
                    g[key] = float(val)
            elif cur is None and isinstance(val, (list, tuple)):
                # A None default that takes a LIST (v3.0.29): e.g.
                # HAND_MOUSE_SCREEN_RECT [left, top, width, height] or
                # WHISPER_TEMPERATURES [0.0, 0.2]. The int|None rung below did
                # int(list), raised, and the key was silently dropped, so a
                # saved two-monitor rect never applied. The consumers validate
                # the contents themselves (a bad list falls back there).
                # Only _LIST_OR_NONE_KEYS: a list on an int|None index such as
                # MICROPHONE_INDEX is still dropped (v3.0.29 review).
                if key in _LIST_OR_NONE_KEYS:
                    g[key] = list(val)
            elif (cur is None and isinstance(val, str)
                  and val.strip().lower() in _WORD_OR_NONE_KEYS.get(key, ())):
                g[key] = val.strip().lower()
            elif _is_int_or_none:
                if val is None or (isinstance(val, str) and val.strip() == ""):
                    # Only the genuinely-nullable knobs (None default) clear to
                    # None; a real int knob keeps its value rather than becoming
                    # None on a malformed null write.
                    if cur is None:
                        g[key] = None
                    # else: leave the int knob untouched (no valid override).
                else:
                    g[key] = int(val)
            elif isinstance(cur, bool):
                # A JSON *string* boolean ("true"/"false") — which the Settings
                # GUI's coerce_value accepts and can write — would be mis-read by
                # a bare bool(val): bool("false") is True. Parse string truthiness
                # the same way settings_window.coerce_value does so the runtime
                # constant and the GUI never disagree. 2026-07-08.
                if isinstance(val, str):
                    g[key] = val.strip().lower() in ("1", "true", "yes", "on", "y")
                else:
                    g[key] = bool(val)
            elif isinstance(cur, float):
                g[key] = float(val)
            elif isinstance(cur, str):
                g[key] = str(val)
            elif isinstance(cur, (list, tuple)) and isinstance(val, (list, tuple)):
                g[key] = type(cur)(val)
            elif isinstance(cur, dict) and isinstance(val, dict):
                g[key] = {**cur, **val}   # merge so a PARTIAL override keeps the other keys
            # other / mismatched types: keep the default rather than risk a bad value
        except Exception:
            continue
    # The camera normalization stays LAST (tests/test_camera_entries_v3029).
    _normalize_music_default_service()
    _normalize_cameras_setting()


def _normalize_music_default_service() -> None:
    """MUSIC_DEFAULT_SERVICE is one of _MUSIC_SERVICE_CHOICES after
    the saved settings apply: a spelling variant ("YouTube Music") is
    canonicalised, anything else falls back to 'youtube_music' (the quiet
    background player) with one line. Never raises."""
    global MUSIC_DEFAULT_SERVICE
    try:
        raw = MUSIC_DEFAULT_SERVICE
        canon = normalize_music_service(raw)
        if canon is None:
            MUSIC_DEFAULT_SERVICE = "youtube_music"
            import sys
            print(f"[config] MUSIC_DEFAULT_SERVICE {raw!r} is not one of "
                  f"{', '.join(_MUSIC_SERVICE_CHOICES)} - using "
                  f"'youtube_music'", file=sys.stderr, flush=True)
        else:
            MUSIC_DEFAULT_SERVICE = canon
    except Exception:
        MUSIC_DEFAULT_SERVICE = "youtube_music"


def _normalize_cameras_setting() -> None:
    """Give every saved CAMERAS entry the keys its readers index directly
    (v3.0.29, core/camera_tiles.normalize_cameras). A {"type": "kinect"}
    entry saved without an "index" crashed boot with a KeyError in the boot
    probe and then in the face-track poller. In place, so a module that
    already holds the list sees the fix. One line per change. Never raises."""
    try:
        from core import camera_tiles as _ct
        cams = globals().get("CAMERAS")
        if not isinstance(cams, list):
            return
        fixed, notes = _ct.normalize_cameras(cams)
        # Write back whenever anything was filled in, not only when a note
        # was made: a missing label/primary/look_x/look_y is filled silently
        # (no note) and the face loop reads cam["label"] directly.
        if fixed != list(cams):
            cams[:] = fixed
        for n in notes:
            print(f"  [config] CAMERAS: {n}")
    except Exception:
        pass


_apply_user_settings()


# ── Hand tracker: MediaPipe confidences (2026-11-17, hand-tracking builder) ──
# One block at the very end so parallel edits never collide. Live 11-17
# 16:03-16:11 (desktop, Kinect, dusk): 9 releases with Left/Right swapped and
# 38 re-grabs fit MediaPipe dropping its track whenever presence / tracking
# confidence dipped under its hard-coded 0.5 on dim, blurred frames.
# core/hand_tracker_launcher.py passes these to tools/hand_tracker_service.py
# (--det-conf / --presence-conf / --track-conf), clamped to 0.05-0.95; they
# apply when the tracker next starts. 0.5 = MediaPipe's own default (no change).
# Worth trying at dusk: 0.4 / 0.4 / 0.3 - false triggers stay guarded by the
# separate size / score limits in tools/handtrack_gestures.py.
#   HAND_TRACK_DET_CONF       palm detection (a NEW hand is found)
#   HAND_TRACK_PRESENCE_CONF  is the tracked hand still there
#   HAND_TRACK_TRACKING_CONF  landmark tracking (under it: re-run detection)
HAND_TRACK_DET_CONF = 0.5
HAND_TRACK_PRESENCE_CONF = 0.5
HAND_TRACK_TRACKING_CONF = 0.5
_HAND_TRACK_CONF_KEYS = ("HAND_TRACK_DET_CONF", "HAND_TRACK_PRESENCE_CONF",
                         "HAND_TRACK_TRACKING_CONF")


def _apply_hand_track_conf_settings() -> None:
    """These three sit AFTER the boot-time _apply_user_settings() call above, so
    a saved value in data/user_settings.json is applied here, for these keys
    only (same file, same utf-8-sig read; a value outside 0-1 or not a number
    is ignored). A later manual _apply_user_settings() covers them too. Never
    raises."""
    try:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "user_settings.json")
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return
        g = globals()
        for key in _HAND_TRACK_CONF_KEYS:
            if key in data:
                try:
                    v = float(data[key])
                except Exception:
                    continue
                if 0.0 < v <= 1.0:
                    g[key] = v
    except Exception:
        return


_apply_hand_track_conf_settings()
