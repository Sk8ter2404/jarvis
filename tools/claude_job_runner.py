#!/usr/bin/env python3
"""tools/claude_job_runner.py - agent mode from a terminal (P3a / P3b).

Lets the owner (or Claude, on his word, in P3b) see exactly what an agent job
would run, check the CLI and the sign-in, and run ONE job by hand - with the
same policy code JARVIS uses (core/agent_mode.py). It never prints an
environment value, never opens the sign-in file and never signs in.

    python tools/claude_job_runner.py --probe [--claude PATH]
        the CLI version, missing flags, the JARVIS profile's sign-in state and
        any billing variable NAMES that would block jobs.
    python tools/claude_job_runner.py --dry-run --template research --task "..."
        the exact argv and the environment variable NAMES a job would get.
    python tools/claude_job_runner.py --run --template research --task "..." [--claude PATH]
        run ONE job in the foreground and print its outcome. With the real
        CLI this uses his Claude plan: P3b only, on his word.
    --fake  use tests/_fake_claude.py instead of claude (no plan, no network).

stdin is never read; the job's stdin is the null device.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import agent_mode as A  # noqa: E402

FAKE = [sys.executable, os.path.join(_ROOT, "tests", "_fake_claude.py")]


def _cli(a) -> list:
    if a.fake:
        return list(FAKE)
    if a.claude:
        return [a.claude]
    return A.resolve_cli()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Agent mode by hand (see the module docstring).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--claude", default="")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--template", default=A.DEFAULT_TEMPLATE, choices=sorted(A.TEMPLATES))
    ap.add_argument("--task", default="")
    ap.add_argument("--root", default="", help="jobs root (default: AGENT_JOBS_DIR)")
    a = ap.parse_args(argv)
    cli = _cli(a)
    profile = A.profile_dir()
    env = A.job_env(None, profile)

    if a.probe:
        p = A.probe_cli(cli, env=env)
        names = A.billing_key_names()
        print(json.dumps({
            "cli": cli[-1] if cli else "", "version": p.version, "ok": p.ok,
            "reason": p.reason, "missing_flags": list(p.missing),
            "verified_versions": A._csv("AGENT_CLI_VERIFIED", ""),
            "profile": profile, "profile_status": A.profile_status(profile),
            "billing_variable_names": names, "agent_mode_setting": A.enabled(),
        }, indent=1))
        if A.profile_status(profile) != "ok":
            print("\n" + A.SIGN_IN_STEPS.format(dir=profile))
        return 0 if p.ok else 1

    if not a.task.strip():
        print("--task is required", file=sys.stderr)
        return 2

    if a.dry_run:
        conf = os.path.join(a.root or A.default_root(), "conf", "<job-id>")
        t = A.TEMPLATES[a.template]
        names = tuple(A.tier_r_tools()) if t.jarvis_tools else ()
        argv_ = A.build_argv(cli or ["claude"], a.template, a.task, conf_dir=conf,
                             mcp_config=os.path.join(conf, "mcp.json") if t.jarvis_tools else None,
                             settings_file=os.path.join(conf, "settings.json"),
                             jarvis_names=names)
        print(json.dumps({"argv": argv_, "env_names": sorted(env),
                          "violations": A.argv_violations(argv_) + A.env_violations(env)
                          + A.template_violations(t, names)}, indent=1))
        return 0

    m = build_manager(cli, a.root, fake=a.fake)
    ok, line, jid = m.start(a.template, a.task)
    print("ACK:", line)
    if not ok:
        return 1
    job = m.jobs[jid]
    wait_or_stop(m, job, A.limits()["timeout_s"] + 60)
    o = job.outcome
    print(json.dumps({"job": job.id, "outcome": o.kind if o else "", "spoken": o.spoken if o else "",
                      "proposals": job.proposals, "log": job.log_path, "folder": job.folder},
                     indent=1))
    return 0 if o and o.kind in ("done", "done_unstructured") else 1


def build_manager(cli, root=None, *, fake: bool = False) -> "A.JobManager":
    """The tool's JobManager. Round 3: a --fake run keeps its meter, logs and
    profile under its own temp root, so it never uses up today's real job
    or dollar caps or writes fake jobs into data/agent_jobs."""
    root = root or (tempfile.mkdtemp(prefix="agent_fake_") if fake else A.default_root())
    kw = {}
    if fake:
        kw["logs_dir"] = os.path.join(root, "logs")
        kw["data_dir"] = os.path.join(root, "data")
        kw["profile"] = os.path.join(root, "profile")
        os.makedirs(kw["profile"], exist_ok=True)
        open(os.path.join(kw["profile"], A.SIGN_IN_FILE), "a").close()
    return A.JobManager(cli=cli, root=root, force_enabled=True,
                        announce=lambda line, key: print("SPOKEN:", line),
                        probe=(lambda c, e: A.probe_cli(c, env=e, verified=["9.9.9-fake"]))
                        if fake else None,
                        billing_check=(lambda: []) if fake else None, **kw)


def wait_or_stop(m, job, timeout_s: float) -> bool:
    """Wait for ``job``; on Ctrl-C, a wait that runs out or any error, stop
    every running job's own tree (round 3: the CLI runs in its own process
    group, so Ctrl-C never reaches it, and the job thread is a daemon - the
    job would outlive this tool unwatched). True when the job ended."""
    ended = False
    try:
        ended = bool(job.done.wait(timeout_s))
        return ended
    finally:
        if not ended:
            n = m.stop_all()
            print(f"stopped {n} running job(s)", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
