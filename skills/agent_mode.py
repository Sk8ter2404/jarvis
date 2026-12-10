"""Agent mode: "Jarvis, have Claude research ..." (brain overhaul P3a,
2026-12-10). The policy, the runner and the safety model live in
core/agent_mode.py; this skill is the voice side.

Code route only (voice_shortcut, from HIS OWN WORDS; not registered actions,
so the brain cannot dispatch them - security review 2026-12-10):
  * a hand-off ("have Claude research ...") starts a job (research / inspect /
    draft). A short line is said AT ONCE from code; the job runs on its own
    thread and its 1-3 sentence result is said later (proactive_announce,
    held in the quiet hours), the full answer kept in data/agent_jobs/.
  * "approve proposal <n> [of job <m>]" puts ONE voice-approvable proposal (a
    short list of local, reversible actions with plain args, read out in
    full) on the existing spoken-yes gate (bobert_companion.
    _pending_confirmation). Every other proposal is held for him to do
    himself (default deny).
act_agent_task / act_approve_proposal re-check the owner utterance of the
turn in progress (core/owner_turn) and take the task from it, never from an
argument (no history, no memory facts, no injected web text).

Registered actions (reads and cancel only; the brain is taught these):
  * job_status    what the agent is working on.
  * job_result    say a finished job's result again ("what did you find").
  * cancel_job    stop a running job (only its own process tree).
  * job_proposals read the actions a job proposed.

All four are SPEAK_VERBATIM: their lines are finished sentences, spoken word
for word, and never handed to the follow-up brain round, whose reply would be
parsed for actions (NET-2). Job output is DATA: it is only ever spoken, with
questions and offers removed, and recorded in the conversation only as a
neutral code line (never as JARVIS's own question).

Off unless AGENT_MODE is on (read once, at import): then nothing is added to
the prompt or the speak sets and no action is registered. Voice phrases are
explicit only (core.agent_mode.explicit_request); when to hand off by itself
is the owner's call (PLAN.md 7.3).
"""
from __future__ import annotations

import atexit
import importlib
import os
import sys
import threading

from core import agent_mode as _am

skill_utils = globals().get("skill_utils", {})

# A plain literal at module level (tests read it with ast), cleared when off.
# Only the READ / cancel actions are taught: a hand-off and an approval are
# his own words, routed by code, never something the brain decides to emit.
PROMPT_EXAMPLES = (
    "AGENT MODE (skills/agent_mode.py - my Claude agent researches, inspects\n"
    "or drafts in the background and PROPOSES actions, it never acts. He\n"
    "starts a job and approves a proposal in his own words; I never do):\n"
    "  job_status / job_result / cancel_job / job_proposals\n"
    "  'what is the agent working on' -> [ACTION: job_status]\n"
    "  'what did the agent find' -> [ACTION: job_result]\n"
    "  'cancel the agent job' -> [ACTION: cancel_job]\n"
    "  'read the agent proposals' -> [ACTION: job_proposals]\n"
)
SPEAK_VERBATIM_ACTIONS = ("job_status", "job_result", "cancel_job", "job_proposals")
if not _am.enabled():
    SPEAK_VERBATIM_ACTIONS = ()
    PROMPT_EXAMPLES = ""

_registry: list = [None]
_configured = [False]
_atexit_done = [False]

# What the conversation records when a job's result is spoken (instead of the
# job's own words): a statement from code, no question, no offer.
HISTORY_LINE = "I read out my Claude agent's job report; it was the job's report, not a question."
REFUSE_HAND_OFF = ("I hand a job to Claude only when you ask in so many words, sir: "
                   "say 'have Claude research' and the task.")
REFUSE_APPROVE = "Say 'approve proposal' and its number, sir, and I'll read it out."


def _owner_text() -> str:
    """The owner's own words for the turn in progress ("" outside a turn)."""
    try:
        from core.owner_turn import current_owner_utterance
        return current_owner_utterance()
    except Exception:
        return ""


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
            # offer=False and a neutral history_text: the drainer records a
            # queued line with "?" (or an offer) as JARVIS's own question, and
            # his "yes" would then reach the brain agreeing to web-written
            # text. The job's words are spoken, never recorded as ours.
            fn(line, source="agent_job", dedupe_key=key, offer=False,
               history_text=HISTORY_LINE)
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
    """Only when HIS line for the turn in progress is an explicit hand-off.
    The template and the task come from his words (explicit_request), never
    from ``arg``: the brain may have added history or memory facts, or been
    steered by injected text in a follow-up round."""
    hit = _am.explicit_request(_owner_text())
    if not hit:
        print("  [agent-mode] agent_task refused: not his explicit hand-off")
        return REFUSE_HAND_OFF
    _ok, line, _jid = _mgr().start(*hit)
    return line


def act_job_status(arg: str = "") -> str:
    return _mgr().status(arg)


def act_job_result(arg: str = "") -> str:
    return _mgr().result(arg)


def act_cancel_job(arg: str = "") -> str:
    return _mgr().cancel(arg)


def act_job_proposals(arg: str = "") -> str:
    return _mgr().proposals_line(arg)


def _queue(name: str, args: str) -> None:
    _bc()._queue_pending_confirmation(name, args)


def act_approve_proposal(arg: str = "") -> str:
    """Only when HIS line for the turn in progress is an approval; which
    proposal comes from his words, never from ``arg``."""
    which = _am.approve_request(_owner_text())
    if which is None:
        print("  [agent-mode] approve_proposal refused: not his own approval")
        return REFUSE_APPROVE
    return _mgr().approve(which, _queue)


def voice_shortcut(text: str):
    """The code route for an EXPLICIT hand-off phrase or an approval (no
    brain call): the line to say now, or None when this is neither. Only
    while AGENT_MODE is on. Never blocks: start() runs nothing slow on this
    thread."""
    try:
        if not _am.enabled():
            return None
        which = _am.approve_request(text)
        if which is not None:
            return _mgr().approve(which, _queue)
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
    # Starting a job and approving a proposal are NOT registered actions: the
    # brain cannot dispatch them at all (security review 2026-12-10, major
    # 2). They are reached only through voice_shortcut, from his own words;
    # act_agent_task / act_approve_proposal stay as owner-text-gated entry
    # points for that route and for a future, reviewed registration.
    actions["job_status"] = act_job_status
    actions["job_result"] = act_job_result
    actions["cancel_job"] = act_cancel_job
    actions["job_proposals"] = act_job_proposals
    if os.environ.get("JARVIS_TEST_MODE") != "1":
        threading.Thread(target=_boot_probe, name="agent-mode-probe", daemon=True).start()
        if not _atexit_done[0]:
            # No job outlives JARVIS unwatched: on exit, stop each running
            # job's own recorded process tree (never a process by name).
            atexit.register(lambda: _am.manager().stop_all())
            _atexit_done[0] = True
    print("  [agent-mode] on (explicit phrases only)")
