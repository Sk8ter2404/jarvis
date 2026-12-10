"""skills.agent_mode - the voice side of agent mode (P3a): off by default,
explicit phrases only, and the ack path never blocks a turn. Every job runs
the FAKE claude (tests/_fake_claude.py); no real CLI, profile or key.

    python -m unittest tests.skills.test_agent_mode_skill
"""
from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from core import agent_mode as A
from core import config as cfg

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_SKILL = os.path.join(_ROOT, "skills", "agent_mode.py")
FAKE = [sys.executable, os.path.join(_ROOT, "tests", "_fake_claude.py")]

# The ack must be heard at once. The budget is generous for a loaded CI box;
# the work it must NOT include (probe, PowerShell, CLI start) is seconds long.
ACK_BUDGET_S = 0.5


def _load(enabled: bool):
    with mock.patch.object(cfg, "AGENT_MODE", enabled, create=True):
        spec = importlib.util.spec_from_file_location(
            f"skill_agent_mode_test_{int(enabled)}_{time.monotonic_ns()}", _SKILL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def _src(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


class OffByDefaultTests(unittest.TestCase):
    def test_config_default_is_off(self):
        self.assertIn("\nAGENT_MODE = False\n", _src(os.path.join(_ROOT, "core", "config.py")))

    def test_off_adds_nothing(self):
        mod = _load(False)
        self.assertEqual(mod.SPEAK_VERBATIM_ACTIONS, ())
        self.assertEqual(mod.PROMPT_EXAMPLES, "")
        actions: dict = {}
        with mock.patch.object(cfg, "AGENT_MODE", False, create=True):
            mod.register(actions)
            self.assertIsNone(mod.voice_shortcut("have Claude research quiet filament dryers"))
        self.assertEqual(actions, {})

    def test_prompt_examples_literal_names_every_action(self):
        tree = ast.parse(_src(_SKILL))
        lit = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "PROMPT_EXAMPLES" for t in n.targets))
        for name in ("agent_task", "job_status", "job_result", "cancel_job",
                     "job_proposals", "approve_proposal"):
            self.assertIn(name, lit)

    def test_monolith_routes_explicit_phrases_through_the_skill(self):
        tree = ast.parse(_src(os.path.join(_ROOT, "bobert_companion.py")))
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("_agent_mode_shortcut", fns)
        calls = {c.func.id for c in ast.walk(fns["_run_voice_shortcuts"])
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        self.assertIn("_agent_mode_shortcut", calls)
        attrs = {c.func.attr for c in ast.walk(fns["_agent_mode_shortcut"])
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
        self.assertIn("voice_shortcut", attrs)
        self.assertNotIn("parse_and_run_actions", ast.unparse(fns["_agent_mode_shortcut"]))


class _On(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="agent_skill_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        prof = os.path.join(self.tmp, "profile")
        os.makedirs(prof)
        open(os.path.join(prof, A.SIGN_IN_FILE), "w").close()
        for k, v in (("AGENT_MODE", True), ("AGENT_SPEAK_RESULTS", True)):
            p = mock.patch.object(cfg, k, v, create=True)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.dict(os.environ, {"JARVIS_TEST_MODE": "1"})
        p.start()
        self.addCleanup(p.stop)
        self.mod = _load(True)
        self.probe_threads: list = []
        self.announced: list = []

        def slow_probe(cli, env):
            self.probe_threads.append(threading.current_thread().name)
            time.sleep(1.5)
            return A.Probe(True, "9.9.9-fake", at=time.time())

        def slow_billing():
            time.sleep(1.0)
            return []

        self.m = A.JobManager(
            cli=FAKE, root=os.path.join(self.tmp, "root"),
            logs_dir=os.path.join(self.tmp, "data", "agent_jobs"),
            data_dir=os.path.join(self.tmp, "data"), registry=lambda: {"set_volume": lambda a="": a, "send_email": lambda a="": a},
            announce=lambda line, key: self.announced.append(line), billing_check=slow_billing,
            probe=slow_probe, profile=prof, force_enabled=True, guest_on=lambda: False)
        prev = A._MANAGER[0]
        A.set_manager(self.m)
        self.addCleanup(A.set_manager, prev)
        self.mod._configured[0] = True

    def _wait_all(self):
        for j in list(self.m.jobs.values()):
            self.assertTrue(j.done.wait(40))


class VoiceLatencyTests(_On):
    def test_the_ack_path_never_blocks_a_turn(self):
        t0 = time.perf_counter()
        line = self.mod.voice_shortcut("Jarvis, have Claude research SCENARIO:slow quiet "
                                       "filament dryers under fifty dollars")
        dt = time.perf_counter() - t0
        self.assertTrue(line and line.startswith("On it, sir."), line)
        self.assertLess(dt, ACK_BUDGET_S, f"ack took {dt:.3f}s")
        self._wait_all()
        self.assertEqual(len(self.announced), 1)
        self.assertTrue(self.probe_threads)
        self.assertNotIn(threading.current_thread().name, self.probe_threads)

    def test_the_action_ack_is_as_fast(self):
        t0 = time.perf_counter()
        line = self.mod.act_agent_task("research | SCENARIO:slow compare two filament dryers")
        self.assertLess(time.perf_counter() - t0, ACK_BUDGET_S)
        self.assertIn("Job 1", line)
        self._wait_all()

    def test_a_non_hand_off_costs_nothing(self):
        t0 = time.perf_counter()
        for text in ("turn on the lights", "what time is it", "look into the camera"):
            self.assertIsNone(self.mod.voice_shortcut(text))
        self.assertLess(time.perf_counter() - t0, 0.05)
        self.assertEqual(self.m.jobs, {})


class SkillActionTests(_On):
    def test_register_on(self):
        actions: dict = {}
        self.mod.register(actions)
        self.assertEqual(set(actions), {"agent_task", "job_status", "job_result", "cancel_job",
                                        "job_proposals", "approve_proposal"})
        self.assertEqual(set(self.mod.SPEAK_VERBATIM_ACTIONS), set(actions))

    def test_status_result_proposals_and_approve_via_the_existing_gate(self):
        self.mod.act_agent_task("research | SCENARIO:proposals check two dryers")
        self._wait_all()
        self.assertIn("finished", self.mod.act_job_status(""))
        self.assertIn("quietest", self.mod.act_job_result(""))
        self.assertIn("from web content", self.mod.act_job_proposals(""))
        queued = []
        fake_bc = types.SimpleNamespace(_queue_pending_confirmation=lambda n, a: queued.append((n, a)))
        with mock.patch.object(self.mod, "_bc", return_value=fake_bc):
            self.assertIn("typed confirm", self.mod.act_approve_proposal("1"))
            self.assertEqual(queued, [])
            self.assertIn("Say yes", self.mod.act_approve_proposal("2"))
        self.assertEqual(queued, [("set_volume", "40")])

    def test_results_are_held_in_quiet_hours(self):
        calls = []
        fake_bc = types.SimpleNamespace(proactive_announce=lambda *a, **k: calls.append((a, k)))
        with mock.patch.object(self.mod, "_bc", return_value=fake_bc):
            with mock.patch.object(self.mod, "_in_quiet_hours", return_value=True):
                self.mod._announce("Job 1 is done, sir.", "agent_job:x")
            self.assertEqual(calls, [])
            self.mod._announce("Job 1 is done, sir.", "agent_job:x")
        self.assertEqual(calls[0][1]["source"], "agent_job")

    def test_phone_ping_is_content_free_and_off_by_default(self):
        with mock.patch("core.phone_ping.ping") as ping:
            self.mod._phone("JARVIS agent job 1 has finished.")
            ping.assert_not_called()
            with mock.patch.object(cfg, "AGENT_PHONE_PING", True, create=True):
                self.mod._phone("JARVIS agent job 1 has finished.")
            ping.assert_called_once_with("robot", "JARVIS agent job 1 has finished.")


if __name__ == "__main__":
    unittest.main()
