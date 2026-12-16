"""core/brain_offline: the switch, its commands, and the rule that every place
that can load a local model asks it first (v3.0.40)."""
from __future__ import annotations

import ast
import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

from core import brain_offline as bo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Flag(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = mock.patch.object(bo, "FLAG_PATH",
                              os.path.join(d.name, "data", "flag.json"))
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(bo.take_held)
        out = contextlib.redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)


class SwitchTests(_Flag):
    def test_stays_offline_until_lifted(self):
        self.assertFalse(bo.blocked("chat", "x"))
        self.assertTrue(bo.set_offline("t"))
        for _ in range(3):
            self.assertTrue(bo.blocked("chat", "x"))
        self.assertTrue(bo.set_online())
        self.assertFalse(bo.is_offline())
        self.assertFalse(bo.set_online())

    def test_refusals_are_logged_once_a_minute(self):
        bo.set_offline()
        for _ in range(5):
            bo.blocked("sorting", "notification_triage")
        self.assertEqual(self.out.getvalue().count("refused"), 1)

    def test_an_unreadable_path_reads_as_online(self):
        with mock.patch.object(bo.os.path, "exists", side_effect=OSError):
            self.assertFalse(bo.is_offline())

    def test_held_count_is_taken_once_and_reset_by_a_new_offline(self):
        bo.set_offline()
        bo.note_held()
        bo.note_held()
        self.assertEqual((bo.take_held(), bo.take_held()), (2, 0))
        bo.note_held()
        bo.set_offline()
        self.assertEqual(bo.take_held(), 0)


class CommandTests(unittest.TestCase):
    def test_commands(self):
        for t in ("wake up", "Jarvis, wake up.", "hey Jarvis wake up please",
                  "wake your brain up", "wake up your brain", "wake up, Jarvis",
                  "turn your brain back on", "brain online"):
            self.assertEqual(bo.match_command(t), "online", t)
        for t in ("take your brain offline", "Jarvis, turn your brain off",
                  "shut down your brain", "brain offline", "unload your brain"):
            self.assertEqual(bo.match_command(t), "offline", t)

    def test_mentions_are_not_commands(self):
        for t in ("", None, "jarvis", "wake me up at seven",
                  "wake up the server", "set a wake up alarm",
                  "he said wake up and then it loaded again",
                  "nothing should wake it up until I tell it to wake up",
                  "why did your brain go offline", "go offline",
                  "is your brain offline"):
            self.assertIsNone(bo.match_command(t), t)


class UnloadTests(_Flag):
    def test_only_the_server_on_this_pc(self):
        with mock.patch.object(bo.urllib.request, "urlopen") as u:
            self.assertIsNone(bo.unload_models("http://192.0.2.5:11434"))
            u.assert_not_called()

    def test_every_loaded_model_gets_keep_alive_zero(self):
        sent = []

        def fake(req, timeout=0):
            body = b'{"models": [{"name": "a"}, {"name": "b"}]}'
            if not isinstance(req, str):
                sent.append(req.data)
                body = b"{}"
            m = mock.MagicMock()
            m.__enter__.return_value.read.return_value = body
            return m
        with mock.patch.object(bo.urllib.request, "urlopen", fake):
            self.assertEqual(bo.unload_models("http://127.0.0.1:11434"), 2)
        self.assertEqual(len(sent), 2)
        self.assertTrue(all(b'"keep_alive": 0' in s and b"prompt" not in s
                            for s in sent))


class EveryLoaderAsksTests(unittest.TestCase):
    """A new call site that posts to the local model without asking the switch
    would bring the bug back: the brain waking itself."""

    # file -> function -> why it does not ask itself.
    ELSEWHERE = {
        "core/background_llm.py": {"*": "a second server, never this PC"},
        "core/turn_timing.py": {"*": "reads counters only"},
    }

    @staticmethod
    def _asks(node) -> bool:
        return any(isinstance(n, ast.Attribute)
                   and n.attr in ("blocked", "is_offline")
                   for n in ast.walk(node))

    def test_every_post_is_behind_the_switch(self):
        files = ["bobert_companion.py"]
        for d in ("core", "skills"):
            files += [f"{d}/{f}" for f in sorted(os.listdir(
                os.path.join(ROOT, d))) if f.endswith(".py")]
        bad, seen = [], 0
        for rel in files:
            with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
                src = fh.read()
            if not any(k in src for k in ("/api/chat", "/api/embed",
                                          "client.chat(")):
                continue
            skip = self.ELSEWHERE.get(rel, {})
            if "*" in skip:
                continue
            lines = src.splitlines()
            for top in ast.parse(src).body:
                funcs = ([top] if isinstance(top, ast.FunctionDef) else
                         [n for n in getattr(top, "body", [])
                          if isinstance(n, ast.FunctionDef)]
                         if isinstance(top, ast.ClassDef) else [])
                for fn in funcs:
                    seg = "\n".join(lines[fn.lineno - 1:fn.end_lineno])
                    if not any(k in seg for k in (
                            "requests.post(", "urlopen(", "client.chat(")):
                        continue
                    if not any(k in seg for k in (
                            '/api/chat"', "client.chat(", "self.endpoint")):
                        continue
                    if '"keep_alive": 0' in seg:
                        continue            # an unload
                    seen += 1
                    if fn.name not in skip and not self._asks(fn):
                        bad.append(f"{rel}:{fn.lineno} {fn.name}")
        self.assertEqual(bad, [])
        self.assertGreaterEqual(seen, 8)


if __name__ == "__main__":
    unittest.main()
