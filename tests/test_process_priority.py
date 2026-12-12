"""core/process_priority.py -- JARVIS and the clone voice server at ABOVE
NORMAL CPU priority (2026-12-11: after a restart both ran at NORMAL and a busy
CPU made the clone miss its 2.5 s deadline three times; Kokoro spoke for five
minutes).

Light tier. Every OS call goes through a FAKE api object: no real process is
ever read or changed.

    python -m unittest tests.test_process_priority
"""
from __future__ import annotations

import unittest
from unittest import mock

import core.config as cfg
from core import process_priority as pp


class FakeApi:
    """Processes by pid: {pid: priority class}; parents: {pid: (ppid, name,
    parent start, child start)}."""

    def __init__(self, classes=None, parents=None, refuse=()):
        self.classes = dict(classes or {})
        self.parents = dict(parents or {})
        self.refuse = set(refuse)
        self.sets: list = []

    def get_class(self, pid):
        return self.classes.get(pid)

    def set_class(self, pid, cls):
        self.sets.append((pid, cls))
        if pid in self.refuse or pid not in self.classes:
            return False
        self.classes[pid] = cls
        return True

    def parent(self, pid):
        return self.parents.get(pid)


class RaisePidTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(cfg, "PROCESS_ABOVE_NORMAL", True)
        p.start()
        self.addCleanup(p.stop)

    def test_normal_goes_to_above_normal(self):
        api = FakeApi({10: pp.NORMAL})
        self.assertEqual(pp.raise_pid(10, api=api), "raised")
        self.assertEqual(api.classes[10], pp.ABOVE_NORMAL)

    def test_idle_and_below_normal_are_raised_too(self):
        api = FakeApi({10: pp.IDLE, 11: pp.BELOW_NORMAL})
        self.assertEqual(pp.raise_pid(10, api=api), "raised")
        self.assertEqual(pp.raise_pid(11, api=api), "raised")

    def test_never_lowers_a_higher_class(self):
        api = FakeApi({10: pp.ABOVE_NORMAL, 11: pp.HIGH, 12: pp.REALTIME})
        for pid in (10, 11, 12):
            self.assertEqual(pp.raise_pid(pid, api=api), "already")
        self.assertEqual(api.sets, [])
        self.assertEqual(api.classes[11], pp.HIGH)

    def test_failures_are_reported_not_raised(self):
        api = FakeApi({10: pp.NORMAL}, refuse={10})
        self.assertEqual(pp.raise_pid(10, api=api), "failed")
        self.assertEqual(pp.raise_pid(99, api=api), "failed")   # gone
        self.assertEqual(pp.raise_pid(None, api=api), "bad pid")
        self.assertEqual(pp.raise_pid(0, api=api), "bad pid")
        self.assertEqual(pp.raise_pid("x", api=api), "bad pid")
        broken = mock.Mock()
        broken.get_class.side_effect = OSError("boom")
        self.assertEqual(pp.raise_pid(10, api=broken), "failed")

    def test_off_switch(self):
        api = FakeApi({10: pp.NORMAL})
        with mock.patch.object(cfg, "PROCESS_ABOVE_NORMAL", False):
            self.assertEqual(pp.raise_pid(10, api=api), "off")
            self.assertEqual(pp.raise_self(api=api, getpid=lambda: 10),
                             "off")
            self.assertEqual(pp.raise_clone_server(10, api=api), {})
        self.assertEqual(api.sets, [])

    def test_raise_self_uses_our_own_pid(self):
        api = FakeApi({77: pp.NORMAL, 78: pp.NORMAL})
        self.assertEqual(pp.raise_self(api=api, getpid=lambda: 77), "raised")
        self.assertEqual(api.classes, {77: pp.ABOVE_NORMAL, 78: pp.NORMAL})

    def test_unsupported_without_an_os_seam(self):
        with mock.patch.object(pp, "_api", return_value=None):
            self.assertEqual(pp.raise_pid(10), "unsupported")
            self.assertEqual(pp.raise_clone_server(10), {})


class RaiseCloneServerTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(cfg, "PROCESS_ABOVE_NORMAL", True)
        p.start()
        self.addCleanup(p.stop)

    def test_server_and_its_venv_launcher(self):
        api = FakeApi({200: pp.NORMAL, 100: pp.NORMAL},
                      {200: (100, "python.exe", 5.0, 5.2)})
        self.assertEqual(pp.raise_clone_server(200, api=api),
                         {200: "raised", 100: "raised"})
        self.assertEqual(api.classes, {200: pp.ABOVE_NORMAL,
                                       100: pp.ABOVE_NORMAL})

    def test_a_parent_that_is_not_a_python_launcher_is_left_alone(self):
        # Started by hand from a shell: the shell is not ours to lift.
        api = FakeApi({200: pp.NORMAL, 100: pp.NORMAL},
                      {200: (100, "cmd.exe", 5.0, 5.2)})
        self.assertEqual(pp.raise_clone_server(200, api=api),
                         {200: "raised"})
        self.assertEqual(api.classes[100], pp.NORMAL)

    def test_a_reused_parent_pid_is_left_alone(self):
        # The launcher exited and its pid now names a newer process.
        api = FakeApi({200: pp.NORMAL, 100: pp.NORMAL},
                      {200: (100, "python.exe", 9.0, 5.2)})
        self.assertEqual(pp.raise_clone_server(200, api=api),
                         {200: "raised"})
        self.assertEqual(api.classes[100], pp.NORMAL)

    def test_no_parent_bad_pid_and_errors(self):
        api = FakeApi({200: pp.NORMAL})
        self.assertEqual(pp.raise_clone_server(200, api=api),
                         {200: "raised"})
        self.assertEqual(pp.raise_clone_server(None, api=api), {})
        self.assertEqual(pp.raise_clone_server(-1, api=api), {})
        broken = mock.Mock()
        broken.get_class.return_value = pp.NORMAL
        broken.set_class.return_value = True
        broken.parent.side_effect = OSError("boom")
        self.assertIsInstance(pp.raise_clone_server(200, api=broken), dict)


class NoRealProcessTests(unittest.TestCase):
    def test_the_real_seam_is_built_lazily_and_only_on_windows(self):
        # Building the seam touches no process; the module never calls it at
        # import time.
        with mock.patch.object(pp, "_API_CACHE", []), \
                mock.patch.object(pp.os, "name", "posix"):
            self.assertIsNone(pp._api())


if __name__ == "__main__":
    unittest.main()
