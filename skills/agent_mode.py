"""Agent mode: "Jarvis, have Claude research ..." (brain overhaul P3a,
2026-12-10). The policy, the runner and the safety model live in
core/agent_mode.py; this skill is the voice side.

  * agent_task <template> | <task>  start a job (research / inspect / draft).
    Says a short line AT ONCE from code; the job runs on its own thread and
    its 1-3 sentence result is said later (proactive_announce, held in the
    quiet hours), the full answer kept in data/agent_jobs/.
  * job_status    what the agent is working on.
  * job_result    say a finished job's result again ("what did you find").
  * cancel_job    stop a running job (only its own process tree).
  * job_proposals read the actions a job proposed.
  * approve_proposal <n> [job <m>]  put ONE proposal on the existing spoken-yes
    gate (bobert_companion._pending_confirmation). Sends, spends, deletes and
    desktop actions never run by voice: dashboard typed confirm only.

All six are SPEAK_VERBATIM: their lines are finished sentences, spoken word
for word, and never handed to the follow-up brain round, whose reply would be
parsed for actions (NET-2). Job output is DATA: it is only ever spoken.

Off unless AGENT_MODE is on (read once, at import): then nothing is added to
the prompt or the speak sets and no action is registered. Voice phrases are
explicit only (core.agent_mode.explicit_request); when to hand off by itself
is the owner's call (PLAN.md 7.3).
"""
from __future__ import annotations

import importlib
import os
import sys
import threading

from core import agent_mode as _am

skill_utils = globals().get("skill_utils", {})

# A plain literal at module level (tests read it with ast), cleared when off.
PROMPT_EXAMPLES = (
    "AGENT MODE (skills/agent_mode.py - hands a hard job to Claude in the\n"
    "background; it researches, inspects or drafts and PROPOSES actions, it\n"
    "never acts):\n"
    "  agent_task <template> | <task> - template research (web), inspect (my\n"
    "               own status reads, no web) or draft (writes a file). Only\n"
    "               when he names Claude or the agent, or says research /\n"
    "               look into / figure out / work on this.\n"
    "  job_status / job_result / cancel_job / job_proposals /\n"
    "  approve_proposal <number>\n"
    "  'have Claude research quiet filament dryers' -> [ACTION: agent_task, research | quiet filament dryers]\n"
    "  'ask the agent to check whether the backup ran' -> [ACTION: agent_task, inspect | check whether the backup ran]\n"
    "  'what is the agent working on' -> [ACTION: job_status]\n"
    "  'what did the agent find' -> [ACTION: job_result]\n"
    "  'cancel the agent job' -> [ACTION: cancel_job]\n"
    "  'read the agent proposals' -> [ACTION: job_proposals]\n"
    "  'approve proposal one' -> [ACTION: approve_proposal, 1]\n"
)
SPEAK_VERBATIM_ACTIONS = ("agent_task", "job_status", "job_result", "cancel_job",
                          "job_proposals", "approve_proposal")
if not _am.enabled():
    SPEAK_VERBATIM_ACTIONS = ()
    PROMPT_EXAMPLES = ""

_registry: list = [None]
_configured = [False]


def _bc():
    return sys.modules.get("bobert_companion") or importlib.import_module("bobert_companion")


def _in_quiet_hours() -> bool:
    try:
        mod = sys.modules.get("skill_agent_desk")
        if mod is not None:
            return bool(mod.in_quiet_hours())
    except Exception:
        pass
    return False


def _announce(line: str, key: str) -> None:
    """The later result line. Held (HUD + job log only) when results are not
    to be spoken or in the quiet hours: "what did the agent find" says it."""
    if not bool(_am._cfg("AGENT_SPEAK_RESULTS", True)) or _in_quiet_hours():
        print(f"  [agent-mode] result held (ask 'what did the agent find'): {key}")
        return
    try:
        fn = getattr(_bc(), "proactive_announce", None)
        if callable(fn):
            fn(line, source="agent_job", dedupe_key=key)
            return
    except Exception:
        pass
    print("  [agent-mode] (no announcer) result held")


def _phone(text: str) -> None:
    """Content-free push ("job N has finished"), only with AGENT_PHONE_PING."""
    if not bool(_am._cfg("AGENT_PHONE_PING", False)):
        return
    try:
        from core import phone_ping
        phone_ping.ping("robot", text)
    except Exception:
        pass


def _board(card: dict) -> None:
    """Agent Office board hook: a stub until the board has a job route."""
    print(f"  [agent-mode] board: job {card.get('num')} {card.get('outcome')}")


def _guest_on() -> bool:
    try:
        from core import guest_mode
        return guest_mode.is_on()
    except Exception:
        return False


def configure(registry=None) -> _am.JobManager:
    """Build the process-wide manager with JARVIS's hooks (idempotent)."""
    if registry is not None:
        _registry[0] = registry
    if not _configured[0]:
        _am.set_manager(_am.JobManager(
            registry=lambda: _registry[0], announce=_announce, phone=_phone,
            board=_board, guest_on=_guest_on))
        _configured[0] = True
    return _am.manager()


def _mgr() -> _am.JobManager:
    return _am.manager() if _configured[0] else configure()


# ── actions (each returns one finished sentence, spoken verbatim) ──────────
def act_agent_task(arg: str = "") -> str:
    template, task = _am.parse_task_arg(arg)
    _ok, line, _jid = _mgr().start(template, task)
    return line


def act_job_status(arg: str = "") -> str:
    return _mgr().status(arg)


def act_job_result(arg: str = "") -> str:
    return _mgr().result(arg)


def act_cancel_job(arg: str = "") -> str:
    return _mgr().cancel(arg)


def act_job_proposals(arg: str = "") -> str:
    return _mgr().proposals_line(arg)


def act_approve_proposal(arg: str = "") -> str:
    def _queue(name: str, args: str) -> None:
        _bc()._queue_pending_confirmation(name, args)
    return _mgr().approve(arg, _queue)


def voice_shortcut(text: str):
    """The code route for an EXPLICIT hand-off phrase (no brain call): the
    line to say now, or None when this is not one. Only while AGENT_MODE is
    on. Never blocks: start() runs nothing slow on this thread."""
    try:
        if not _am.enabled():
            return None
        hit = _am.explicit_request(text)
        if not hit:
            return None
        _ok, line, _jid = _mgr().start(*hit)
        return line
    except Exception:
        return None


def _boot_probe() -> None:
    """Agent mode's boot check, off the boot path: the sign-in, the billing
    variables and the CLI's flags/version, one honest line each."""
    try:
        m = _mgr()
        st = _am.profile_status(m.profile())
        if st != "ok":
            print("  [agent-mode] not signed in: "
                  + _am.SIGN_IN_STEPS.format(dir=m.profile()))
            return
        env = _am.job_env(None, m.profile())
        p = _am.probe_cli(m.cli(), env=env)
        m._probe = p
        print("  [agent-mode] " + (f"ready (Claude {p.version})" if p.ok else _am.probe_line(p)))
    except Exception as e:
        print(f"  [agent-mode] boot check failed: {type(e).__name__}")


def register(actions):
    if not _am.enabled():
        return
    configure(actions)
    actions["agent_task"] = act_agent_task
    actions["job_status"] = act_job_status
    actions["job_result"] = act_job_result
    actions["cancel_job"] = act_cancel_job
    actions["job_proposals"] = act_job_proposals
    actions["approve_proposal"] = act_approve_proposal
    if os.environ.get("JARVIS_TEST_MODE") != "1":
        threading.Thread(target=_boot_probe, name="agent-mode-probe", daemon=True).start()
    print("  [agent-mode] on (explicit phrases only)")
