"""Brain-wedge recovery and memory-pressure shedding (D7, 2026-12-10).

THE INCIDENT (2026-11-16 23:59-00:12, tagged log lines only). The local brain
wedged with RAM above 90 %: four turns each waited the flat 50 s read
timeout, the TEXT WEDGE reap at 00:04 did not cure it, two more turns timed
out ("a reap ran recently - not thrashing"), then "BOTH local and cloud
unavailable": about 13 minutes of "my local model isn't responding".

These tests drive the REAL _call_local_llm / wedge detector against a
scripted fake Ollama HTTP server (tests/fakes/fake_ollama_server.py) on an
ephemeral loopback port. Time is SCALED (K below): every budget is multiplied
by K and every measured span divided by K, so "45 s" is 45 * K real seconds.
The reap and the restart are fakes (the fake server's restart()); the real
_reap_wedged_ollama is only ever called under the existing test-mode guard,
which is asserted never to reach taskkill.

    python -m unittest tests.test_wedge_recovery
"""
from __future__ import annotations

import ast
import os
import sys
import threading
import time
import unittest
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.fakes.fake_ollama_server import FakeOllama

K = 0.04                      # 1 real second of the scenario = K test seconds
BRAIN = "brain:test"
VISION = "vision:test"
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Clock:
    def __init__(self, t=10000.0):
        self.t = t

    def __call__(self):
        return self.t


@requires_monolith
class _WedgeBase(MonolithGlobalsTestCase):
    RAM = 50.0

    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.lines: list[str] = []
        self.spoken: list[str] = []
        self.reaps = 0
        self.fake = None
        import builtins
        self._p(builtins, "print", side_effect=lambda *a, **k: self.lines.append(
            " ".join(str(x) for x in a)))
        self._p(bc, "LOCAL_LLM_FALLBACK", True)
        self._p(bc, "LOCAL_LLM_MODEL", BRAIN)
        self._p(bc, "_RESOLVED_LOCAL_LLM_MODEL", [BRAIN])
        self._p(bc, "LOCAL_VISION_MODEL", VISION)
        self._p(bc, "BACKGROUND_LLM_BASE_URL", "", create=True)
        self._p(bc, "_get_local_llm_model", return_value=BRAIN)
        self._p(bc, "_ollama_has_model", return_value=True)
        self._p(bc, "_after_local_post", return_value=False)
        self._p(bc, "_ollama_selfheal_async")
        self._p(bc, "_wedge_recovery_armed", return_value=True)
        self._p(bc, "_ram_percent", side_effect=lambda: self.RAM)
        self._p(bc, "_count_llama_server_procs", return_value=1)
        self._p(bc, "proactive_announce",
                side_effect=lambda m, *a, **k: self.spoken.append(m) or True)
        # The reap and the restart, faked: what they do to the server.
        self._p(bc, "_reap_wedged_ollama", side_effect=self._fake_reap)
        self._p(bc, "_ensure_ollama_running", return_value=True)
        # Scaled budgets: 50 s cold, 20 s warm, 10 s probe, 300 s cooldown.
        self._p(bc, "_LOCAL_GENERATE_TIMEOUT", (1, 50 * K))
        self._p(bc, "LOCAL_GENERATE_WARM_TIMEOUT_S", 20 * K)
        self._p(bc, "_WEDGE_PROBE_TIMEOUT_S", 10 * K)
        self._p(bc, "_WEDGE_REAP_COOLDOWN_S", 300 * K)
        self._p(bc, "LOCAL_WEDGE_PROBE", True)
        self._p(bc, "LOCAL_WEDGE_SHED_RAM_PCT", 90.0)
        for st in bc._WEDGE_STATE.values():
            st["timeouts"] = 0
            st["last_reap"] = 0.0
        bc._wedge_rec.update({"probing": False, "said_at": None,
                              "unloaded": False})
        bc._lt.PAUSE.clear()
        self.addCleanup(bc._lt.PAUSE.clear)
        self.addCleanup(self._settle_threads)

    def _settle_threads(self):
        # Release every hung request, then let the probe / reap daemons end
        # before the patches above are undone.
        if self.fake is not None:
            self.fake.stop()
        self._wait_wedge_threads()

    def _wait_wedge_threads(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and any(
                t.name in ("wedge-probe", "text-wedge-reap") and t.is_alive()
                for t in threading.enumerate()):
            time.sleep(0.01)

    def _fake_reap(self):
        self.reaps += 1
        self.fake.restart()

    def _serve(self, **script):
        self.fake = FakeOllama(chat_model=BRAIN, vision_model=VISION,
                               **script).start()
        self._p(self.bc, "LOCAL_LLM_BASE_URL", self.fake.base_url)
        return self.fake

    def _today(self):
        """Every D7 knob off: exactly the v3.0.32 behaviour (flat 50 s read,
        no probe, no shed)."""
        self._p(self.bc, "LOCAL_GENERATE_WARM_TIMEOUT_S", 0)
        self._p(self.bc, "LOCAL_WEDGE_PROBE", False)
        self._p(self.bc, "LOCAL_WEDGE_SHED_RAM_PCT", 0)

    def _turn(self):
        return self.bc._call_local_llm(
            "You are a helpful assistant.",
            [{"role": "user", "content": "what time is it"}],
            max_tokens=40, caller="voice_turn")

    def _turns_until_answer(self, limit_s: float):
        """His turns, back to back (he hears the failure and asks again).
        Returns (start, first timeout, answer) in time.monotonic()."""
        t0 = time.monotonic()
        first = None
        while time.monotonic() - t0 < limit_s * K:
            text = self._turn()
            if text:
                done = time.monotonic()
                if os.environ.get("JARVIS_WEDGE_REPORT") == "1":
                    # Scenario numbers in real-equivalent seconds (stderr).
                    sys.__stderr__.write(
                        f"[wedge-report] {self._testMethodName}: start->answer "
                        f"{(done - t0) / K:.1f} s, first timeout->answer "
                        f"{(done - (first or done)) / K:.1f} s\n")
                return t0, first, done
            if first is None:
                first = time.monotonic()
            time.sleep(0.5 * K)
        self.fail(f"no working answer within {limit_s:.0f} s (scaled): "
                  + " | ".join(ln for ln in self.lines if "wedge" in ln))


class RecoveryTimeTests(_WedgeBase):
    """From the first timeout to a working answer."""

    RAM = 93.0

    def _memory_wedge(self):
        # The 11-16 shape: a loaded brain AND a separate vision model on a PC
        # short of memory. Requests hang until memory is freed - by the vision
        # model unloading, or on its own 150 s (scaled) after the hang began.
        self._serve(mode="hang", loaded={BRAIN, VISION},
                    relieve_on_unload=True, relieve_after_first_s=150 * K)

    def test_today_a_memory_wedge_costs_three_full_timeouts(self):
        self._today()
        self._memory_wedge()
        t0, first, done = self._turns_until_answer(400)
        self.assertGreaterEqual((done - t0) / K, 149.0)
        self.assertGreaterEqual((first - t0) / K, 45.0)
        self.assertEqual(self.fake.unloads(), [])

    def test_a_memory_wedge_recovers_within_45_s_of_the_first_timeout(self):
        self._memory_wedge()
        t0, first, done = self._turns_until_answer(400)
        self.assertLessEqual((done - first) / K, 45.0)
        self.assertLessEqual((first - t0) / K, 30.0)     # the warm deadline
        self._wait_wedge_threads()
        self.assertEqual(len(self.fake.unloads()), 1)
        self.assertEqual(self.spoken, [self.bc._WEDGE_SHED_LINE])
        self.assertTrue(any("[wedge] probe fail" in ln for ln in self.lines))
        self.assertTrue(any("[wedge] probe ok" in ln for ln in self.lines))

    def test_today_hang_then_recover_after_the_reap(self):
        self._today()
        self._serve(mode="hang", relieve_on_restart=True, cold_load_s=3 * K)
        t0, first, done = self._turns_until_answer(400)
        self.assertEqual(self.reaps, 1)
        self.assertGreaterEqual((done - first) / K, 50.0)
        self.assertGreaterEqual((done - t0) / K, 100.0)

    def test_hang_then_recover_after_the_reap_within_45_s(self):
        self.RAM = 50.0                 # no memory pressure: the reap cures it
        self._serve(mode="hang", relieve_on_restart=True, cold_load_s=3 * K)
        t0, first, done = self._turns_until_answer(400)
        self.assertEqual(self.reaps, 1)
        self.assertLessEqual((done - first) / K, 45.0)
        self._wait_wedge_threads()
        self.assertEqual(self.fake.unloads(), [])
        self.assertEqual(self.spoken, [])
        # The post-reap probe ran and counted what the reap left.
        self.assertTrue(any("why=reap" in ln for ln in self.lines), self.lines)
        self.assertTrue(any("[wedge] after reap: 1 llama-server" in ln
                            for ln in self.lines))

    def test_a_probe_that_answers_does_not_hide_a_wedge_from_the_reap(self):
        # Verifier, 2026-12-10: a runner that still answers a 1-token probe
        # while every real turn hangs until the reap. When a passing probe
        # cleared the 2-timeout count, nothing ever reaped (and nothing shed:
        # that needs a failed probe) - 400 s and no answer. Only a real turn
        # that answers may clear the count. RAM is short here on purpose: a
        # passing probe still never sheds.
        self._serve(mode="hang", relieve_on_restart=True, cold_load_s=3 * K,
                    probe_answers=True)
        t0, first, done = self._turns_until_answer(400)
        self.assertEqual(self.reaps, 1)
        self.assertLessEqual((done - first) / K, 45.0)
        self._wait_wedge_threads()
        self.assertTrue(any("[wedge] probe ok" in ln and "why=timeout" in ln
                            for ln in self.lines), self.lines)
        self.assertEqual(self.fake.unloads(), [])
        self.assertEqual(self.spoken, [])
        self.assertFalse(self.bc._lt.PAUSE.active())


class DeadlineTests(_WedgeBase):
    def _one_turn(self):
        t0 = time.monotonic()
        text = self._turn()
        return text, (time.monotonic() - t0) / K

    def test_a_warm_model_that_hangs_gives_up_at_20_s_not_50(self):
        self._serve(mode="hang")            # the brain is loaded, then wedges
        text, secs = self._one_turn()
        self.assertIsNone(text)
        self.assertGreaterEqual(secs, 19.0)
        self.assertLess(secs, 35.0)

    def test_with_the_knob_off_it_is_the_old_50_s(self):
        self._today()
        self._serve(mode="hang")
        text, secs = self._one_turn()
        self.assertIsNone(text)
        self.assertGreaterEqual(secs, 49.0)

    def test_a_cold_model_that_answers_in_35_s_still_answers(self):
        self._serve(mode="ok", loaded=set(), cold_load_s=35 * K)
        text, secs = self._one_turn()
        self.assertEqual(text, "Fine, sir.")
        self.assertGreaterEqual(secs, 34.0)

    def test_background_jobs_keep_the_flat_budget(self):
        self._serve(mode="ok")
        flat = self.bc._LOCAL_GENERATE_TIMEOUT
        self.assertEqual(self.bc._local_generate_timeout(BRAIN, True), flat)
        self.assertEqual(
            self.bc._local_generate_timeout(BRAIN, True, "voice_turn"), flat)
        for caller in ("voice_turn", "voice_followup"):
            self.assertEqual(
                self.bc._local_generate_timeout(BRAIN, False, caller),
                (1, 20 * K))
        self.assertEqual(
            self.bc._local_generate_timeout("other:tag", False, "voice_turn"),
            flat)

    def test_only_his_voice_turn_gets_the_warm_deadline(self):
        # A long foreground generation (a 1,500-token skill draft) can be
        # healthy past 20 s on a loaded model: it keeps the flat 50 s.
        self._serve(mode="ok")
        flat = self.bc._LOCAL_GENERATE_TIMEOUT
        for caller in ("skill_generator", "", "untagged", "boot_changelog_summary"):
            with self.subTest(caller=caller):
                self.assertEqual(
                    self.bc._local_generate_timeout(BRAIN, False, caller), flat)

    def test_a_long_foreground_generation_past_20_s_still_answers(self):
        self._serve(mode="slow", slow_s=30 * K)      # warm, healthy, slow
        t0 = time.monotonic()
        text = self.bc._call_local_llm(
            "You are a helpful assistant.",
            [{"role": "user", "content": "draft a skill"}],
            max_tokens=1500, caller="skill_generator")
        secs = (time.monotonic() - t0) / K
        self.assertEqual(text, "Fine, sir.")
        self.assertGreaterEqual(secs, 29.0)
        self.assertEqual(self.bc._WEDGE_STATE["text"]["timeouts"], 0)

    def test_a_runner_at_another_window_counts_as_cold(self):
        self._serve(mode="ok")
        rows = [{"name": BRAIN, "model": BRAIN, "context_length": 4096}]
        with mock.patch.object(self.bc, "_ollama_loaded_models",
                               return_value=rows), \
             mock.patch.object(self.bc, "_local_num_ctx", return_value=16384):
            self.assertFalse(self.bc._local_model_resident(BRAIN))
        rows[0]["context_length"] = 16384
        with mock.patch.object(self.bc, "_ollama_loaded_models",
                               return_value=rows), \
             mock.patch.object(self.bc, "_local_num_ctx", return_value=16384):
            self.assertTrue(self.bc._local_model_resident(BRAIN))

    def test_a_passing_probe_leaves_the_reap_count_to_real_turns(self):
        self._serve(mode="ok")
        self.bc._WEDGE_STATE["text"]["timeouts"] = 1
        self.assertTrue(self.bc._wedge_probe(BRAIN, "timeout"))
        # The probe proves a 1-token answer, not a working turn: the count
        # stays, so a second real timeout still reaps.
        self.assertEqual(self.bc._WEDGE_STATE["text"]["timeouts"], 1)
        self.assertTrue(any("real turns still watched (1/2" in ln
                            for ln in self.lines), self.lines)
        (post,) = self.fake.chat_posts()
        body = post[3]
        self.assertEqual(body["options"]["num_predict"], 1)
        self.assertEqual(body["model"], BRAIN)
        # A real turn that answers is what clears it.
        self.assertEqual(self._turn(), "Fine, sir.")
        self.assertEqual(self.bc._WEDGE_STATE["text"]["timeouts"], 0)

    def test_other_failures_are_a_failed_probe(self):
        for mode in ("http400", "oom"):
            with self.subTest(mode=mode):
                self._serve(mode=mode)
                self.assertFalse(self.bc._wedge_probe(BRAIN, "timeout"))
                self.fake.stop()


class ShedTests(_WedgeBase):
    """Probe fail + RAM 93 %: pause, one unload, one line - even across five
    failures in the ten-minute window."""

    RAM = 93.0

    def setUp(self):
        super().setUp()
        self.clock = _Clock()
        self._p(self.bc._lt.PAUSE, "_clock", self.clock)
        self._p(self.bc, "_wedge_clock", self.clock)
        self._p(self.bc, "_WEDGE_PROBE_TIMEOUT_S", 0.05)
        # Wedged for good: nothing relieves it in these tests.
        self._serve(mode="hang", loaded={BRAIN, VISION})

    def _generates(self, since):
        """/api/chat POSTs since `since` other than the 1-token probes (a
        probe the client already gave up on can reach the server late)."""
        return [r for r in self.fake.chat_posts(since)
                if (r[3].get("options") or {}).get("num_predict") != 1]

    def _fail_five_times(self):
        for _ in range(5):
            self.bc._wedge_probe_and_shed(BRAIN, "timeout")
            self.clock.t += 60.0            # five failures inside ten minutes

    def test_five_failures_one_unload_one_line(self):
        self._fail_five_times()
        self.assertEqual(len(self.fake.unloads()), 1)
        self.assertEqual(self.fake.unloads()[0][3]["model"], VISION)
        self.assertEqual(self.spoken, [self.bc._WEDGE_SHED_LINE])
        self.assertTrue(self.bc._lt.PAUSE.active())

    def test_no_background_generate_during_the_pause(self):
        bc = self.bc
        self._fail_five_times()
        self.fake.relieve()                 # even with the brain answering
        since = time.monotonic()
        self.assertIsNone(bc._call_local_llm(
            "S", [{"role": "user", "content": "x"}], caller="learn_batch",
            background=True))
        self.assertIsNone(bc._call_local_llm(
            "S", [{"role": "user", "content": "x"}],
            caller="briefing_headline_summary", background=True))
        self.assertIsNone(bc._local_complete(
            "S", [{"role": "user", "content": "x"}],
            caller="proactive_remark", background=True))
        self.assertIsNone(bc._call_local_vision_raw(
            "what is on screen", [b"png"], caller="credits_monitor",
            background=True))
        with self.assertRaises(RuntimeError):
            bc._ollama_chat_bounded(BRAIN, [{"role": "user", "content": "x"}],
                                    caller="session_checkpoint",
                                    background=True)
        self.assertEqual(self._generates(since), [])
        # His own turn is never paused.
        self.assertEqual(self._turn(), "Fine, sir.")
        self.assertEqual(len(self._generates(since)), 1)

    def test_the_pause_ends_on_its_own(self):
        self._fail_five_times()
        self.fake.relieve()
        self.clock.t += 601.0
        self.assertFalse(self.bc._lt.PAUSE.active())
        since = time.monotonic()
        self.assertEqual(self.bc._call_local_llm(
            "S", [{"role": "user", "content": "x"}], caller="learn_batch",
            background=True), "Fine, sir.")
        self.assertEqual(len(self._generates(since)), 1)

    def test_a_new_episode_after_ten_minutes_speaks_again(self):
        self._fail_five_times()
        self.fake.loaded.add(VISION)        # the vision model came back
        self.clock.t += 601.0
        self.bc._wedge_probe_and_shed(BRAIN, "timeout")
        self.assertEqual(len(self.spoken), 2)
        self.assertEqual(len(self.fake.unloads()), 2)

    def test_below_the_ram_line_nothing_is_shed(self):
        self.RAM = 70.0
        self._fail_five_times()
        self.assertEqual(self.fake.unloads(), [])
        self.assertEqual(self.spoken, [])
        self.assertFalse(self.bc._lt.PAUSE.active())

    def test_a_vision_model_shared_with_the_brain_is_never_unloaded(self):
        self._p(self.bc, "LOCAL_VISION_MODEL", BRAIN)
        self._fail_five_times()
        self.assertEqual(self.fake.unloads(), [])
        self.assertEqual(len(self.spoken), 1)


@requires_monolith
class NoNewKillPathTests(MonolithGlobalsTestCase):
    """D7 adds no way to stop a process: _reap_wedged_ollama stays the only
    taskkill, and it never runs in a test."""

    _KILL_WORDS = ("taskkill", "TerminateProcess", ".kill(", ".terminate(",
                   "os.kill", "Stop-Process", "subprocess")
    _D7_FUNCS = ("_local_model_resident", "_local_generate_timeout",
                 "_wedge_recovery_armed", "_bg_brain_paused", "_ram_percent",
                 "_count_llama_server_procs", "_wedge_probe",
                 "_wedge_unload_vision_once", "_wedge_say_once",
                 "_wedge_maybe_shed", "_wedge_probe_and_shed",
                 "_wedge_probe_async", "_wedge_after_reap")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with open(os.path.join(_ROOT, "bobert_companion.py"), "rb") as fh:
            cls.src = fh.read().decode("utf-8")
        cls.tree = ast.parse(cls.src)
        cls.funcs = {n.name: n for n in cls.tree.body
                     if isinstance(n, ast.FunctionDef)}

    def test_the_d7_functions_exist_and_stop_nothing(self):
        for name in self._D7_FUNCS:
            node = self.funcs.get(name)
            self.assertIsNotNone(node, name)
            body = ast.get_source_segment(self.src, node) or ""
            for word in self._KILL_WORDS:
                self.assertNotIn(word, body, f"{name} contains {word!r}")

    def test_taskkill_lives_only_where_it_already_did(self):
        sites = sorted(
            n.name for n in ast.walk(self.tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(isinstance(c, ast.Constant) and c.value == "taskkill"
                    for c in ast.walk(n)))
        self.assertIn("_reap_wedged_ollama", sites)
        self.assertEqual(sorted(set(sites) & set(self._D7_FUNCS)), [])

    # Process-kill sites in the tracked, non-test Python files at v3.0.32 (the
    # tree D7 was built on), counted by _kill_sites below. Only totals are
    # kept, never file names (the repo is public; some skills are private).
    # The files D7 touched are pinned one by one.
    _KILL_SITES_V3032_TOTAL = 88
    # Agent mode P3a (v3.0.33, merged beside D7, reviewed over four security
    # rounds): a job's own tree is stopped by its Job Object or its recorded
    # PID (taskkill /T /PID, a signal to its own process group), never a
    # process by name - plus the docstrings that describe that stop. Raised
    # here in review, as the total's comment below asks.
    _KILL_SITES_AGENT_MODE_P3A = 10
    # v3.0.34 voice-server-first: core/clone_voice_client._kill_tree ends
    # ONLY the clone voice server this client itself spawned, by its own PID
    # tree (taskkill /PID <pid> /T /F; proc.kill() off Windows and as the
    # fallback) - never a process by name. Raised here in review.
    _KILL_SITES_VOICE_FIRST_V3034 = 3
    _KILL_SITES_V3032_D7_FILES = {
        "bobert_companion.py": 15,
        "core/config.py": 0,
        "core/local_traffic.py": 0,
    }

    @staticmethod
    def _kill_sites(src: str) -> int:
        """Calls of .kill / .terminate / .TerminateProcess, and string
        constants naming taskkill or Stop-Process."""
        n = 0
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and f.attr in (
                        "kill", "terminate", "TerminateProcess"):
                    n += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                if "taskkill" in low or "stop-process" in low:
                    n += 1
        return n

    def _read(self, rel: str) -> str:
        with open(os.path.join(_ROOT, *rel.split("/")), "rb") as fh:
            return fh.read().decode("utf-8")

    def test_no_new_kill_sites_in_the_files_d7_touched(self):
        for rel, base in self._KILL_SITES_V3032_D7_FILES.items():
            with self.subTest(file=rel):
                self.assertLessEqual(self._kill_sites(self._read(rel)), base)

    def test_no_new_kill_sites_anywhere_in_the_tracked_tree(self):
        import subprocess
        if not os.path.exists(os.path.join(_ROOT, ".git")):
            self.skipTest("not a git checkout: the tracked tree is unknown")
        try:
            r = subprocess.run(["git", "-C", _ROOT, "ls-files", "-z", "--",
                                "*.py"], capture_output=True, timeout=60,
                               stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            self.skipTest("git is not available")
        if r.returncode != 0:
            self.skipTest("git ls-files failed")
        total = 0
        for rel in r.stdout.decode("utf-8", "replace").split("\0"):
            if not rel or rel.startswith("tests/"):
                continue
            try:
                total += self._kill_sites(self._read(rel))
            except (OSError, SyntaxError, ValueError):
                continue
        # A new legitimate kill site must raise this number in review.
        self.assertLessEqual(total, self._KILL_SITES_V3032_TOTAL
                             + self._KILL_SITES_AGENT_MODE_P3A
                             + self._KILL_SITES_VOICE_FIRST_V3034)

    def test_the_ci_guard_keeps_the_real_reap_from_killing_anything(self):
        bc = self.bc
        with mock.patch.dict(os.environ, {"JARVIS_TEST_MODE": "1"}), \
             mock.patch.object(bc.subprocess, "run") as run, \
             mock.patch.object(bc.time, "sleep"):
            bc._reap_wedged_ollama()
        run.assert_not_called()

    def test_recovery_is_disarmed_under_test_mode_and_staging(self):
        bc = self.bc
        for env in ({"JARVIS_TEST_MODE": "1"}, {"JARVIS_STAGING": "1"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertFalse(bc._wedge_recovery_armed())


if __name__ == "__main__":
    unittest.main()
