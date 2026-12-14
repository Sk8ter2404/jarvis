"""core.peer_handoff - one JARVIS at a time across the owner's machines
(2026-10-19: the laptop's brain is the desktop's GPU, so two running copies
fight over one card and both answer the wake word).

No real ssh, WMI or process is ever touched: every runner is a fake.

    python -m unittest tests.test_peer_handoff
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from core import config as cfg
from core import peer_handoff as H


def _ran(stdout="", returncode=0):
    return types.SimpleNamespace(stdout=stdout, returncode=returncode)


class _Cfg(unittest.TestCase):
    def setUp(self):
        for key, val in (("PEER_HANDOFF_SSH", "owner@peer-host"),
                         ("PEER_HANDOFF_NAME", "laptop"),
                         ("HANDOFF_RESUME_WHEN_PEER_STOPS", False)):
            p = mock.patch.object(cfg, key, val, create=True)
            p.start()
            self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {"JARVIS_STAGING": "", "JARVIS_HEADLESS": ""})
        env.start()
        self.addCleanup(env.stop)
        # A shutdown / restart action run by another test sets the module's
        # stop event (review T3) - each test here starts with it clear.
        H._stop.clear()
        self.addCleanup(H._stop.clear)


class SwitchTests(_Cfg):
    def test_off_without_a_peer(self):
        with mock.patch.object(cfg, "PEER_HANDOFF_SSH", ""):
            self.assertFalse(H.enabled())
            self.assertEqual(H.ask_peer_to_stand_down(run=mock.Mock(), log=lambda m: None), "off")

    def test_on_with_a_peer(self):
        self.assertTrue(H.enabled())
        self.assertEqual(H.peer_target(), "owner@peer-host")

    def test_staging_and_headless_never_take_part(self):
        for var in ("JARVIS_STAGING", "JARVIS_HEADLESS"):
            with self.subTest(var=var), mock.patch.dict(os.environ, {var: "1"}):
                self.assertFalse(H.enabled())

    def test_a_target_that_is_not_user_at_host_is_refused(self):
        for bad in ("owner@host; calc", "-oProxyCommand=x", "host", "a b@c"):
            with self.subTest(bad=bad), mock.patch.object(cfg, "PEER_HANDOFF_SSH", bad):
                self.assertEqual(H.peer_target(), "")
                self.assertFalse(H.enabled())


class AskPeerTests(_Cfg):
    def test_the_peer_runs_stand_down_with_a_clean_from_name(self):
        run = mock.Mock(return_value=_ran("stood down\n"))
        with mock.patch.object(H.socket, "gethostname", return_value='DESK"; x'):
            out = H.ask_peer_to_stand_down(run=run, log=lambda m: None)
        self.assertEqual(out, "stood down")
        argv = run.call_args[0][0]
        self.assertEqual(argv[:2], ["ssh", "-n"])
        self.assertIn("BatchMode=yes", argv)
        self.assertEqual(argv[-2], "owner@peer-host")
        self.assertIn("stand_down.ps1", argv[-1])
        self.assertIn('-From "DESK x"', argv[-1])

    def test_an_unreachable_peer_is_normal(self):
        log = []
        out = H.ask_peer_to_stand_down(run=mock.Mock(return_value=_ran("", 255)), log=log.append)
        self.assertEqual(out, "unreachable (exit 255)")
        self.assertIn("laptop", log[0])
        out = H.ask_peer_to_stand_down(
            run=mock.Mock(side_effect=subprocess.TimeoutExpired("ssh", 75)), log=lambda m: None)
        self.assertEqual(out, "unreachable (TimeoutExpired)")


class RequestTests(_Cfg):
    def test_only_a_request_after_this_start_counts(self):
        self.assertTrue(H.request_is_for_me({"at": 200.0}, 100.0))
        self.assertFalse(H.request_is_for_me({"at": 50.0}, 100.0))
        self.assertFalse(H.request_is_for_me({"at": "junk"}, 100.0))
        self.assertFalse(H.request_is_for_me({}, 100.0))

    def test_goodbye_names_the_machine_only_for_a_handoff(self):
        self.assertEqual(H.goodbye_for(H.handoff_reason("laptop")),
                         "Handing over to the laptop, sir.")
        self.assertEqual(H.goodbye_for("handoff:"), "Handing over to the other machine, sir.")
        self.assertEqual(H.goodbye_for(""), "")
        self.assertEqual(H.goodbye_for("shut down"), "")
        self.assertEqual(H.goodbye_for(None), "")


class WatchTests(_Cfg):
    def setUp(self):
        super().setUp()
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "stand_down.json")

    def tearDown(self):
        try:
            os.remove(self.path)
        except OSError:
            pass
        os.rmdir(self.dir)

    def _write(self, at, who="DESK"):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"from": who, "at": at}, f)

    def _watch(self, started_at, resume_on=False, timeout=1.0):
        calls, resumed, stop = [], [], threading.Event()
        with mock.patch.object(cfg, "HANDOFF_RESUME_WHEN_PEER_STOPS", resume_on):
            t = threading.Thread(target=H.watch, args=(started_at, calls.append, stop),
                                 kwargs={"path": self.path, "poll_s": 0.01,
                                         "resume": lambda: resumed.append(1),
                                         "log": lambda m: None})
            t.start()
            t.join(timeout)
            stop.set()
            t.join(1.0)
        return calls, resumed

    def test_a_fresh_request_stands_this_copy_down(self):
        self._write(time.time() + 5)
        calls, resumed = self._watch(time.time())
        self.assertEqual(calls, ["handoff:laptop"])
        self.assertEqual(resumed, [])

    def test_with_resume_on_the_waiter_starts_before_the_shutdown(self):
        self._write(time.time() + 5)
        calls, resumed = self._watch(time.time(), resume_on=True)
        self.assertEqual((calls, resumed), (["handoff:laptop"], [1]))

    def test_a_request_from_before_this_boot_is_ignored(self):
        self._write(time.time() - 600)
        calls, resumed = self._watch(time.time(), resume_on=True, timeout=0.15)
        self.assertEqual((calls, resumed), ([], []))

    def test_no_request_file_is_quiet(self):
        calls, _ = self._watch(time.time(), timeout=0.1)
        self.assertEqual(calls, [])


class ResumeWaiterTests(_Cfg):
    def test_the_waiter_goes_through_wmi_with_the_peer_and_this_pid(self):
        run = mock.Mock(return_value=_ran("0\n"))
        with mock.patch.object(H.os.path, "exists", return_value=True):
            self.assertTrue(H.launch_resume_waiter(run=run, log=lambda m: None))
        ps = run.call_args[0][0][-1]
        self.assertIn("Invoke-CimMethod -ClassName Win32_Process -MethodName Create", ps)
        self.assertIn("handoff_resume.ps1", ps)
        self.assertIn("-Peer owner@peer-host", ps)
        self.assertIn(f"-StoodDownPid {os.getpid()}", ps)

    def test_a_failed_wmi_create_is_reported(self):
        log = []
        with mock.patch.object(H.os.path, "exists", return_value=True):
            self.assertFalse(H.launch_resume_waiter(run=mock.Mock(return_value=_ran("9\n")),
                                                    log=log.append))
        self.assertIn("FAILED", log[0])

    def test_no_peer_no_waiter(self):
        run = mock.Mock()
        with mock.patch.object(cfg, "PEER_HANDOFF_SSH", ""):
            self.assertFalse(H.launch_resume_waiter(run=run, log=lambda m: None))
        run.assert_not_called()


class StartTests(_Cfg):
    def test_start_is_a_no_op_when_off(self):
        with mock.patch.object(cfg, "PEER_HANDOFF_SSH", ""), \
                mock.patch.object(H.threading, "Thread") as thread:
            self.assertFalse(H.start(lambda r: None, log=lambda m: None))
        thread.assert_not_called()

    def test_start_runs_the_ask_and_the_watch_in_the_background(self):
        with mock.patch.object(H.threading, "Thread") as thread:
            self.assertTrue(H.start(lambda r: None, log=lambda m: None))
        names = [c.kwargs.get("name") for c in thread.call_args_list]
        self.assertEqual(names, ["peer-handoff-ask", "peer-handoff-watch"])
        self.assertTrue(all(c.kwargs.get("daemon") for c in thread.call_args_list))



class ArrivalTests(_Cfg):
    """2026-10-20: after the peer stood down, the arriving copy picks up what
    it handed over; any other outcome (not running, unreachable) does not."""

    def test_arrival_runs_only_after_a_real_stand_down(self):
        for outcome, expect in (("stood down", 1), ("not running", 0),
                                ("stopped (forced)", 0),
                                ("unreachable (exit 255)", 0)):
            with self.subTest(outcome=outcome):
                calls = []
                with mock.patch.object(H, "ask_peer_to_stand_down", return_value=outcome):
                    self.assertEqual(H._ask_then_arrive(lambda: calls.append(1),
                                                        log=lambda m: None,
                                                        stop_event=threading.Event(),
                                                        gaps=()), outcome)
                self.assertEqual(len(calls), expect)

    def test_a_peer_reached_on_a_retry_still_hands_over(self):
        calls = []
        outcomes = iter(["unreachable (exit 255)", "stood down"])
        out = H._ask_then_arrive(lambda: calls.append(1), log=lambda m: None,
                                 ask=lambda: next(outcomes),
                                 stop_event=threading.Event(), gaps=(0.0, 0.0))
        self.assertEqual((out, calls), ("stood down", [1]))

    def test_no_arrival_once_this_copy_is_shutting_down(self):
        calls = []
        stop = threading.Event()

        def ask():
            stop.set()                  # shutdown began during the ask
            return "stood down"
        out = H._ask_then_arrive(lambda: calls.append(1), log=lambda m: None,
                                 ask=ask, stop_event=stop, gaps=())
        self.assertEqual((out, calls), ("stood down", []))

    def test_a_failing_arrival_is_logged_not_raised(self):
        logs = []
        def boom():
            raise RuntimeError("nope")
        with mock.patch.object(H, "ask_peer_to_stand_down", return_value="stood down"):
            H._ask_then_arrive(boom, log=logs.append)
        self.assertTrue(any("arrival hand-over failed" in m for m in logs))


class AskRetryTests(_Cfg):
    """2026-12-13: the desktop's one boot ask got ssh exit 255 while the
    laptop ran, was never repeated, and two copies answered. An unreachable
    peer is asked again a few times over ~60 s; any real answer, this copy
    standing down, or a shutdown ends it."""

    def _asks(self, *outcomes):
        seq = list(outcomes)
        calls = []

        def ask():
            calls.append(1)
            return seq.pop(0) if len(seq) > 1 else seq[0]
        return ask, calls

    def test_the_default_schedule_is_a_few_tries_over_about_a_minute(self):
        gaps = H.ASK_RETRY_GAPS_S
        self.assertGreaterEqual(len(gaps), 2)
        self.assertLessEqual(len(gaps), 5)
        self.assertTrue(45.0 <= sum(gaps) <= 90.0, gaps)

    def test_unreachable_is_retried_until_the_peer_answers(self):
        logs = []
        waits = []

        class _Ev(threading.Event):
            def wait(self, timeout=None):
                waits.append(timeout)
                return False
        ask, calls = self._asks("unreachable (exit 255)",
                                "unreachable (TimeoutExpired)", "stood down")
        out = H.ask_with_retries(ask=ask, stop_event=_Ev(),
                                 gaps=(10.0, 20.0, 30.0), log=logs.append)
        self.assertEqual(out, "stood down")
        self.assertEqual(len(calls), 3)
        self.assertEqual(waits, [10.0, 20.0])
        retry_lines = [m for m in logs if "asking again" in m]
        self.assertEqual(len(retry_lines), 2)
        self.assertIn("try 2 of 4", retry_lines[0])
        self.assertIn("try 3 of 4", retry_lines[1])
        self.assertIn("laptop", retry_lines[0])

    def test_any_answer_from_the_peer_is_never_retried(self):
        for outcome in ("stood down", "not running", "stopped (forced)", "off"):
            with self.subTest(outcome=outcome):
                ask, calls = self._asks(outcome)
                out = H.ask_with_retries(ask=ask, stop_event=threading.Event(),
                                         gaps=(0.0, 0.0), log=lambda m: None)
                self.assertEqual((out, len(calls)), (outcome, 1))

    def test_a_peer_that_stays_unreachable_is_given_up_on_and_logged(self):
        logs = []
        ask, calls = self._asks("unreachable (exit 255)")
        out = H.ask_with_retries(ask=ask, stop_event=threading.Event(),
                                 gaps=(0.0, 0.0, 0.0), log=logs.append)
        self.assertEqual(out, "unreachable (exit 255)")
        self.assertEqual(len(calls), 4)
        self.assertTrue(any("gave up" in m and "4 tries" in m for m in logs))

    def test_a_shutdown_ends_the_retries_at_once(self):
        logs = []
        stop = threading.Event()
        ask, calls = self._asks("unreachable (exit 255)")
        t = threading.Thread(target=lambda: logs.append(H.ask_with_retries(
            ask=ask, stop_event=stop, gaps=(30.0, 30.0), log=logs.append)))
        t0 = time.monotonic()
        t.start()
        time.sleep(0.05)
        stop.set()
        t.join(2.0)
        self.assertFalse(t.is_alive())
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(any("stopped retrying" in m for m in logs[:-1]))
        self.assertEqual(logs[-1], "unreachable (exit 255)")

    def test_an_ask_that_raises_counts_as_unreachable(self):
        seq = [RuntimeError("boom"), "stood down"]

        def ask():
            v = seq.pop(0)
            if isinstance(v, Exception):
                raise v
            return v
        out = H.ask_with_retries(ask=ask, stop_event=threading.Event(),
                                 gaps=(0.0,), log=lambda m: None)
        self.assertEqual(out, "stood down")

    def test_each_real_try_logs_its_outcome(self):
        logs = []
        run = mock.Mock(side_effect=[_ran("", 255), _ran("stood down\n")])

        def ask():
            return H.ask_peer_to_stand_down(run=run, log=logs.append)
        out = H.ask_with_retries(ask=ask, stop_event=threading.Event(),
                                 gaps=(0.0,), log=logs.append)
        self.assertEqual(out, "stood down")
        asked = [m for m in logs if "asked the laptop to stand down" in m]
        self.assertEqual(len(asked), 2)
        self.assertIn("unreachable (exit 255)", asked[0])
        self.assertIn("stood down", asked[1])

    def test_standing_down_here_ends_the_retries(self):
        # The watch acts on the peer's request: it sets the stop event, so
        # the boot ask never asks the copy taking over to stand down.
        d = tempfile.mkdtemp()
        path = os.path.join(d, "stand_down.json")
        self.addCleanup(os.rmdir, d)
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"from": "DESK", "at": time.time() + 5}, f)
        stop = threading.Event()
        calls = []
        self.assertTrue(H.watch(time.time(), calls.append, stop, path=path,
                                poll_s=0.01, resume=lambda: None,
                                log=lambda m: None))
        self.assertTrue(stop.is_set())
        ask, asked = self._asks("unreachable (exit 255)")
        H.ask_with_retries(ask=ask, stop_event=stop, gaps=(30.0,),
                           log=lambda m: None)
        self.assertEqual(len(asked), 1)

    def test_stop_sets_the_module_event(self):
        self.addCleanup(H._stop.clear)
        self.assertFalse(H._stop.is_set())
        H.stop()
        H.stop()
        self.assertTrue(H._stop.is_set())

    def test_shutdown_and_restart_stop_the_retries_before_any_teardown(self):
        # Review T3: atexit never runs on these paths (TerminateProcess), and
        # a slow goodbye / summary must not leave a retry free to ask the
        # peer to stand down - stop() comes before the first teardown step.
        from core import actions as A

        class _Halt(Exception):
            pass

        seen = []

        class _Host:
            def __getattr__(self, name):
                seen.append((name, H._stop.is_set()))
                raise _Halt(name)

        for act in (A._act_shutdown_jarvis, A._act_restart):
            with self.subTest(act=act.__name__):
                H._stop.clear()
                seen.clear()
                with mock.patch.object(A, "_bc", return_value=_Host()), \
                        self.assertRaises(_Halt):
                    act("")
                self.assertTrue(seen)
                self.assertTrue(seen[0][1], seen)

    def test_start_hooks_stop_at_exit_once(self):
        with mock.patch.object(H.threading, "Thread"), \
                mock.patch.object(H, "_atexit_hooked", False), \
                mock.patch("atexit.register") as reg:
            self.assertTrue(H.start(lambda r: None, log=lambda m: None))
            self.assertTrue(H.start(lambda r: None, log=lambda m: None))
        reg.assert_called_once_with(H.stop)


if __name__ == "__main__":
    unittest.main()
