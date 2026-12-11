"""Voice server first (2026-12-11): the clone voice server starts BEFORE
JARVIS, a restart reuses it, an intentional stop stops it.

The owner: "make the voice server start first, then start him." The
launcher runs tools/voice_server_first.py and waits for it before it spawns
JARVIS; JARVIS holds no speech. Pinned here with a fake clock, fake HTTP (a
scripted /health) and a fake Popen -- no real server, no GPU, no process:

  * a server already up in the right voice: returns at once, spawns nothing;
  * not selected / test mode / staging / cap 0: returns at once, no request,
    no spawn;
  * spawned, then ready after N polls; spawned, then it exits or comes up in
    the wrong voice: stops early (the wrong-voice one is asked to stop);
  * the cap runs out: the server is left loading, main() still exits 0, and
    --then still launches JARVIS;
  * the server is spawned detached (hidden console, own process group, out
    of the caller's job when allowed; never DETACHED_PROCESS);
  * restart: core.actions._act_restart never stops the server, launches the
    successor directly when the server is up and through --then when not;
  * stop: _act_shutdown_jarvis asks the monolith to stop the server, and
    CloneVoiceClient.stop_for_exit stops only one JARVIS used or was
    starting;
  * the monolith's two helpers (gated like the boot kick).

    python -m unittest tests.test_voice_server_first
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import clone_voice_client as cvc  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_voice_server_first_under_test",
    os.path.join(_ROOT, "tools", "voice_server_first.py"))
vsf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vsf)

WANT = "a" * 64
OTHER = "b" * 64
CMD = "server.exe --ref {ref} --port {port}"


def settings(**kw):
    s = {"VOICE_CLONE_ENABLED": True, "VOICE_CLONE_MODEL": cvc.MODEL_ID,
         "VOICE_CLONE_PROFILE": "butler",
         "VOICE_CLONE_SERVER_URL": "http://127.0.0.1:8767",
         "VOICE_CLONE_SERVER_CMD": CMD, "VOICE_SERVER_FIRST_WAIT_S": 90.0}
    s.update(kw)
    return s


class FakeClock:
    """Time moves only when the code sleeps (or a /health costs time)."""

    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def ok(sha=WANT, pid=4321):
    return 200, {"ok": True, "ref_sha256": sha, "pid": pid}


LOADING = (503, {})
NOTHING = (None, {})


class FakeClient:
    """Scripted /health; the last answer repeats."""

    def __init__(self, answers, ref=("C:/p/reference.wav", WANT)):
        self.answers = list(answers)
        self.health_calls = 0
        self.stops = 0
        self.ref = ref
        self.profile_calls = 0

    def _profile_ref(self, profile):
        self.profile_calls += 1
        return self.ref

    def _health(self, budget_s=None):
        self.health_calls += 1
        if len(self.answers) > 1:
            return self.answers.pop(0)
        return self.answers[0]

    def stop_server(self):
        self.stops += 1
        return True


class FakeProc:
    def __init__(self, rc_after=None):
        self.polls = 0
        self.rc_after = rc_after
        self.pid = 999

    def poll(self):
        self.polls += 1
        if self.rc_after is not None and self.polls > self.rc_after:
            return 1
        return None


class FakePopen:
    def __init__(self, proc=None, raise_first=None):
        self.calls = []
        self.proc = proc or FakeProc()
        self.raise_first = raise_first

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if self.raise_first is not None and len(self.calls) == 1:
            raise self.raise_first
        return self.proc


class _Base(unittest.TestCase):
    def run_ensure(self, client, s=None, *, popen=None, argv=(), env=None):
        self.clock = FakeClock()
        self.lines = []
        self.popen = popen or FakePopen()
        out = vsf.ensure(s or settings(), client=client, popen=self.popen,
                         clock=self.clock, sleep=self.clock.sleep,
                         argv=list(argv), env=env or {},
                         log=self.lines.append, os_name="nt",
                         log_path=os.path.join(self.tmp, "server.log"))
        self.assertEqual(len(self.lines), 1, self.lines)
        return out

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)


class EnsureReturnsAtOnceTests(_Base):
    def test_already_running_in_the_right_voice(self):
        c = FakeClient([ok()])
        self.assertEqual(self.run_ensure(c), "running")
        self.assertEqual(c.health_calls, 1)
        self.assertEqual(self.popen.calls, [])
        self.assertEqual(self.clock.sleeps, [])
        self.assertIn("already running", self.lines[0])

    def test_running_in_another_voice_is_left_alone(self):
        c = FakeClient([ok(OTHER)])
        self.assertEqual(self.run_ensure(c), "other-voice")
        self.assertEqual(self.popen.calls, [])
        self.assertEqual(c.stops, 0)

    def test_not_selected(self):
        for s in (settings(VOICE_CLONE_ENABLED=False),
                  settings(VOICE_CLONE_MODEL="chatterbox")):
            c = FakeClient([NOTHING])
            self.assertEqual(self.run_ensure(c, s), "not-selected")
            self.assertEqual((c.health_calls, c.profile_calls), (0, 0))
            self.assertEqual(self.popen.calls, [])

    def test_test_mode_and_staging(self):
        for argv, env in (((), {"JARVIS_TEST_MODE": "1"}),
                          ((), {"JARVIS_STAGING": "1"}),
                          (("--staging",), {})):
            c = FakeClient([NOTHING])
            self.assertEqual(self.run_ensure(c, argv=argv, env=env),
                             "skipped")
            self.assertEqual(c.health_calls, 0)
            self.assertEqual(self.popen.calls, [])

    def test_cap_zero_disables(self):
        c = FakeClient([NOTHING])
        self.assertEqual(
            self.run_ensure(c, settings(VOICE_SERVER_FIRST_WAIT_S=0)),
            "disabled")
        self.assertEqual(c.health_calls, 0)
        self.assertEqual(self.popen.calls, [])

    def test_no_consented_profile_spawns_nothing(self):
        c = FakeClient([NOTHING], ref=None)
        self.assertEqual(self.run_ensure(c), "no-profile")
        self.assertEqual(self.popen.calls, [])

    def test_no_command(self):
        c = FakeClient([NOTHING])
        self.assertEqual(
            self.run_ensure(c, settings(VOICE_CLONE_SERVER_CMD="")),
            "no-command")
        self.assertEqual(self.popen.calls, [])


class EnsureSpawnTests(_Base):
    def test_spawn_then_ready_after_polls(self):
        c = FakeClient([NOTHING, LOADING, LOADING, LOADING, ok()])
        self.assertEqual(self.run_ensure(c), "started")
        self.assertEqual(len(self.popen.calls), 1)
        argv = self.popen.calls[0][0]
        self.assertIn("C:/p/reference.wav", str(argv))
        self.assertIn("8767", str(argv))
        self.assertEqual(c.health_calls, 5)
        self.assertEqual(len(self.clock.sleeps), 4)
        self.assertEqual(c.stops, 0)
        self.assertIn("ready", self.lines[0])

    def test_someone_else_loading_is_waited_for_not_spawned(self):
        c = FakeClient([LOADING, LOADING, ok()])
        self.assertEqual(self.run_ensure(c), "loaded")
        self.assertEqual(self.popen.calls, [])

    def test_spawned_server_exits_stops_early(self):
        c = FakeClient([NOTHING])
        popen = FakePopen(FakeProc(rc_after=2))
        self.assertEqual(self.run_ensure(c, popen=popen), "exited")
        self.assertLess(self.clock.t - 1000.0, 5.0)

    def test_wrong_voice_stops_early_and_stops_it(self):
        c = FakeClient([NOTHING, LOADING, ok(OTHER)])
        self.assertEqual(self.run_ensure(c), "wrong-voice")
        self.assertEqual(c.stops, 1)
        self.assertLess(self.clock.t - 1000.0, 5.0)

    def test_foreign_answer_stops_early(self):
        c = FakeClient([NOTHING, (404, {})])
        self.assertEqual(self.run_ensure(c), "foreign")

    def test_cap_reached_leaves_it_loading(self):
        c = FakeClient([NOTHING, LOADING])
        self.assertEqual(
            self.run_ensure(c, settings(VOICE_SERVER_FIRST_WAIT_S=30)),
            "timeout")
        self.assertAlmostEqual(self.clock.t - 1000.0, 30.0, delta=0.6)
        self.assertEqual(c.stops, 0)          # JARVIS's client waits for it

    def test_spawn_error_is_an_outcome_not_a_raise(self):
        c = FakeClient([NOTHING])

        def boom(*a, **k):
            raise FileNotFoundError("no such exe")
        self.assertEqual(self.run_ensure(c, popen=boom), "error")

    def test_wait_cap_clamped(self):
        self.assertEqual(vsf.wait_cap_s({"VOICE_SERVER_FIRST_WAIT_S": -5}), 0)
        self.assertEqual(vsf.wait_cap_s({"VOICE_SERVER_FIRST_WAIT_S": 1e9}),
                         vsf.MAX_WAIT_S)
        self.assertEqual(vsf.wait_cap_s({"VOICE_SERVER_FIRST_WAIT_S": "x"}),
                         vsf.DEFAULT_WAIT_S)
        self.assertEqual(vsf.wait_cap_s({}), vsf.DEFAULT_WAIT_S)


class DetachedSpawnTests(_Base):
    def test_server_flags_hidden_group_breakaway_not_detached(self):
        p = FakePopen()
        with mock.patch.dict(os.environ, {"PYTHONPATH": "x"}):
            vsf.spawn_server(["srv"], os.path.join(self.tmp, "s.log"),
                             popen=p, os_name="nt")
        kw = p.calls[0][1]
        flags = kw["creationflags"]
        self.assertTrue(flags & vsf.CREATE_NO_WINDOW)
        self.assertTrue(flags & vsf.CREATE_NEW_PROCESS_GROUP)
        self.assertTrue(flags & vsf.CREATE_BREAKAWAY_FROM_JOB)
        self.assertFalse(flags & vsf.DETACHED_PROCESS)
        self.assertNotIn("PYTHONPATH", kw["env"])
        self.assertTrue(kw["close_fds"])

    def test_breakaway_refused_falls_back_inside_the_job(self):
        p = FakePopen(raise_first=PermissionError(5, "Access is denied"))
        vsf.spawn_server(["srv"], None, popen=p, os_name="nt")
        self.assertEqual(len(p.calls), 2)
        self.assertFalse(p.calls[1][1]["creationflags"]
                         & vsf.CREATE_BREAKAWAY_FROM_JOB)
        self.assertTrue(p.calls[1][1]["creationflags"]
                        & vsf.CREATE_NO_WINDOW)

    def test_posix_new_session(self):
        p = FakePopen()
        vsf.spawn_server(["srv"], None, popen=p, os_name="posix")
        self.assertTrue(p.calls[0][1]["start_new_session"])

    def test_then_is_detached_like_a_restart(self):
        p = FakePopen()
        vsf.spawn_then(["py", "bobert_companion.py"], popen=p, os_name="nt")
        self.assertEqual(p.calls[0][1]["creationflags"],
                         vsf.DETACHED_PROCESS | vsf.CREATE_NEW_PROCESS_GROUP)


class MainTests(unittest.TestCase):
    def test_exit_zero_and_then_launches_even_when_settings_fail(self):
        with mock.patch.object(vsf, "load_settings",
                               side_effect=RuntimeError("bad")), \
                mock.patch.object(vsf, "spawn_then") as then, \
                mock.patch("builtins.print"):
            rc = vsf.main(["--then", "py", "bobert_companion.py"])
        self.assertEqual(rc, 0)
        then.assert_called_once_with(["py", "bobert_companion.py"])

    def test_then_ensures_the_server_before_launching_jarvis(self):
        # The restart chain: `voice_server_first.py --then <py> <script>`
        # must start / wait for the server FIRST, then launch JARVIS.
        order = []
        s = settings()
        with mock.patch.object(vsf, "load_settings", return_value=s), \
                mock.patch.object(vsf, "ensure",
                                  side_effect=lambda *a, **k:
                                  order.append("ensure") or "ready") as e, \
                mock.patch.object(vsf, "spawn_then",
                                  side_effect=lambda argv:
                                  order.append("then") or FakeProc()) as t, \
                mock.patch("builtins.print"):
            rc = vsf.main(["--then", "py", "b.py"])
        self.assertEqual(rc, 0)
        self.assertEqual(order, ["ensure", "then"])
        e.assert_called_once()
        self.assertIs(e.call_args[0][0], s)
        t.assert_called_once_with(["py", "b.py"])

    def test_exit_zero_on_timeout(self):
        with mock.patch.object(vsf, "load_settings", return_value=settings()), \
                mock.patch.object(vsf, "ensure", return_value="timeout") as e, \
                mock.patch("builtins.print"):
            self.assertEqual(vsf.main([]), 0)
        e.assert_called_once()

    def test_staging_flag_touches_nothing(self):
        with mock.patch.object(vsf, "load_settings") as ls, \
                mock.patch.object(vsf, "ensure") as e, \
                mock.patch("builtins.print"):
            self.assertEqual(vsf.main(["--staging"]), 0)
        ls.assert_not_called()
        e.assert_not_called()

    def test_stop_mode(self):
        clock = FakeClock()
        c = FakeClient([ok(), NOTHING])
        out = vsf.stop(settings(), client=c, clock=clock, sleep=clock.sleep,
                       log=lambda m: None)
        self.assertEqual(out, "stopped")
        self.assertEqual(c.stops, 1)
        c2 = FakeClient([NOTHING])
        self.assertEqual(vsf.stop(settings(), client=c2, clock=clock,
                                  sleep=clock.sleep, log=lambda m: None),
                         "none")
        self.assertEqual(c2.stops, 0)


# ── JARVIS's side: restart keeps it, an intentional stop stops it ─────────
from core import actions as A  # noqa: E402


class RestartKeepsServerTests(unittest.TestCase):
    def _run_restart(self, bc):
        import threading
        captured = {}

        def capture_thread(target=None, daemon=None):
            captured["target"] = target
            return mock.Mock()

        bc.__file__ = os.path.join(tempfile.gettempdir(), "bobert_companion.py")
        bc._hard_exit.side_effect = SystemExit
        with mock.patch.object(A, "_bc", return_value=bc), \
                mock.patch.object(threading, "Thread",
                                  side_effect=capture_thread):
            A._act_restart("")
        with mock.patch.object(A.time, "sleep"), \
                mock.patch("threading.Timer"), \
                mock.patch.object(A, "_release_native_resources"), \
                mock.patch.object(A, "_stop_web_interface_quietly"), \
                mock.patch.object(A.subprocess, "Popen") as popen, \
                mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                captured["target"]()
        return popen

    def test_restart_never_stops_a_reusable_server(self):
        bc = mock.Mock()
        bc._clone_server_successor_argv.return_value = None
        popen = self._run_restart(bc)
        bc._clone_server_stop_on_exit.assert_not_called()
        argv = popen.call_args[0][0]
        self.assertEqual(argv, [A.sys.executable,
                                os.path.abspath(bc.__file__)])

    def test_restart_prestarts_through_the_tool_when_not_up(self):
        bc = mock.Mock()
        chain = ["py", "tools/voice_server_first.py", "--then", "py", "b.py"]
        bc._clone_server_successor_argv.return_value = chain
        popen = self._run_restart(bc)
        bc._clone_server_stop_on_exit.assert_not_called()
        self.assertEqual(popen.call_args[0][0], chain)

    def test_successor_argv_rejects_non_lists(self):
        bc = mock.Mock()          # returns a Mock, not a list
        self.assertEqual(A._successor_argv(bc, "s.py"),
                         [A.sys.executable, "s.py"])
        bc._clone_server_successor_argv.side_effect = RuntimeError
        self.assertEqual(A._successor_argv(bc, "s.py"),
                         [A.sys.executable, "s.py"])


class ShutdownStopsServerTests(unittest.TestCase):
    def test_shutdown_asks_the_monolith_to_stop_it_first(self):
        import threading
        bc = mock.MagicMock()
        bc.SHUTDOWN_GOODBYE_LINES = ["Going dark, sir."]
        bc._sleep_mode = [False]
        bc._hard_exit.side_effect = SystemExit
        order = []
        bc._clone_server_stop_on_exit.side_effect = \
            lambda why: order.append(("clone", why))
        captured = {}

        def capture_thread(target=None, daemon=None, **k):
            captured.setdefault("target", target)
            return mock.Mock()

        with mock.patch.object(A, "_bc", return_value=bc), \
                mock.patch.object(threading, "Thread",
                                  side_effect=capture_thread), \
                mock.patch("builtins.print"):
            A._act_shutdown_jarvis("")
        with mock.patch.object(A.time, "sleep"), \
                mock.patch("threading.Timer"), \
                mock.patch("threading.Thread"), \
                mock.patch.object(A, "_stop_web_interface_quietly"), \
                mock.patch.object(A, "_release_native_resources",
                                  side_effect=lambda b: order.append(
                                      ("release",))), \
                mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                captured["target"]()
        self.assertEqual(order[0], ("clone", "shutdown"))
        self.assertIn(("release",), order)


class ClientStopForExitTests(unittest.TestCase):
    def client(self, status, *, voice_down=False, proc=None, accepted=True):
        c = cvc.CloneVoiceClient(log=lambda m: None)
        c._status = status
        c._voice_down = voice_down
        c._host, c._port = "127.0.0.1", 8767
        c._proc = proc
        self.requests = []

        def req(method, path, body, budget_s, cancel=None):
            self.requests.append((method, path))
            if not accepted:
                raise ConnectionError("refused")
            return 200, {}, b"{}"
        c._request = req
        return c

    def test_ready_server_is_stopped(self):
        for st in ("ready", "cooldown", "starting"):
            c = self.client(st)
            self.assertEqual(c.stop_for_exit(), "stopped")
            self.assertEqual(self.requests, [("POST", "/shutdown")])
            self.assertEqual(c.status()[0], "down")

    def test_not_ours_is_left(self):
        for st, vd in (("idle", False), ("down", True), ("down", False)):
            c = self.client(st, voice_down=vd)
            self.assertEqual(c.stop_for_exit(), "left")
            self.assertEqual(self.requests, [])

    def test_own_spawn_that_refuses_is_killed_as_a_tree(self):
        proc = FakeProc()
        c = self.client("starting", proc=proc, accepted=False)
        with mock.patch.object(cvc, "_kill_tree") as kill:
            self.assertEqual(c.stop_for_exit(), "killed")
        kill.assert_called_once_with(proc)


# ── The monolith's helpers ────────────────────────────────────────────────
from tests._monolith_harness import (MonolithGlobalsTestCase,  # noqa: E402
                                     requires_monolith)


@requires_monolith
class MonolithVoiceFirstTests(MonolithGlobalsTestCase):
    def setUp(self):
        bc = self.bc
        self.fake = mock.Mock()
        for name, val in (("VOICE_CLONE_ENABLED", True),
                          ("VOICE_CLONE_MODEL", cvc.MODEL_ID),
                          ("VOICE_SERVER_FIRST_WAIT_S", 90.0)):
            p = mock.patch.object(bc, name, val, create=True)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(cvc, "CLIENT", self.fake)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(bc, "_clone_server_may_start", return_value=True)
        self.may = p.start()
        self.addCleanup(p.stop)

    def test_successor_reuses_a_server_that_is_up(self):
        for st in ("ready", "cooldown"):
            self.fake.status.return_value = (st, "")
            self.assertIsNone(self.bc._clone_server_successor_argv("py", "b.py"))

    def test_successor_prestarts_when_not_up(self):
        for st in ("idle", "starting", "down"):
            self.fake.status.return_value = (st, "")
            argv = self.bc._clone_server_successor_argv("py", "b.py")
            self.assertEqual(argv[0], "py")
            self.assertTrue(argv[1].endswith("voice_server_first.py"))
            self.assertEqual(argv[2:], ["--then", "py", "b.py"])

    def test_successor_direct_when_disabled_or_test_run(self):
        self.fake.status.return_value = ("down", "")
        with mock.patch.object(self.bc, "VOICE_SERVER_FIRST_WAIT_S", 0):
            self.assertIsNone(self.bc._clone_server_successor_argv("p", "b"))
        self.may.return_value = False
        self.assertIsNone(self.bc._clone_server_successor_argv("p", "b"))

    def test_stop_on_exit_stops_the_clients_server(self):
        self.fake.stop_for_exit.return_value = "stopped"
        with mock.patch("builtins.print"):
            self.assertEqual(self.bc._clone_server_stop_on_exit("x"),
                             "stopped")
        self.fake.stop_for_exit.assert_called_once()

    def test_stop_on_exit_never_from_staging_or_test_runs(self):
        self.may.return_value = False
        self.assertEqual(self.bc._clone_server_stop_on_exit("x"), "left")
        self.fake.stop_for_exit.assert_not_called()

    def test_stop_on_exit_after_clone_switched_off_mid_session(self):
        # The server was used ('ready'), then "turn off voice cloning"
        # (VOICE_CLONE_ENABLED False, saved) or another engine was picked;
        # a later shut down must still stop it, or it keeps ~3 GB of RAM and
        # VRAM with nothing left to stop it on the next boot.
        for name, val in (("VOICE_CLONE_ENABLED", False),
                          ("VOICE_CLONE_MODEL", "kokoro")):
            self.fake.reset_mock()
            self.fake.stop_for_exit.return_value = "stopped"
            with mock.patch.object(self.bc, name, val), \
                    mock.patch("builtins.print"):
                self.assertEqual(self.bc._clone_server_stop_on_exit("x"),
                                 "stopped", name)
            self.fake.stop_for_exit.assert_called_once()

    def test_clone_switched_off_ready_client_sends_post_shutdown(self):
        # End to end through the real client: status 'ready' with the clone
        # off -> stop_for_exit -> stop_server (POST /shutdown).
        real = cvc.CloneVoiceClient(log=lambda m: None)
        real._status, real._host, real._port = "ready", "127.0.0.1", 8767
        sent = []

        def req(method, path, body, budget_s, cancel=None):
            sent.append((method, path))
            return 200, {}, b"{}"
        real._request = req
        with mock.patch.object(cvc, "CLIENT", real), \
                mock.patch.object(self.bc, "VOICE_CLONE_ENABLED", False), \
                mock.patch("builtins.print"):
            self.assertEqual(self.bc._clone_server_stop_on_exit("x"),
                             "stopped")
        self.assertEqual(sent, [("POST", "/shutdown")])


if __name__ == "__main__":
    unittest.main()
