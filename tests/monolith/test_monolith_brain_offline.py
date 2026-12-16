"""Brain offline stays offline (v3.0.40) - the monolith's call sites."""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
from unittest import mock

from core import brain_offline as bo
from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith


@requires_monolith
class BrainOfflineTests(MonolithGlobalsTestCase):
    def setUp(self):
        super().setUp()
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.patch(bo, "FLAG_PATH", os.path.join(d.name, "flag.json"))
        self.post = self.patch(self.bc.requests, "post")
        self.say = self.patch(self.bc, "_speak")
        self.unload = self.patch(bo, "unload_models", return_value=1)
        self.warm = self.patch(self.bc, "_warm_up_local_llm_async")
        out = contextlib.redirect_stdout(io.StringIO())
        self.out = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.addCleanup(bo.take_held)

    def patch(self, obj, name, *a, **k):
        p = mock.patch.object(obj, name, *a, **k)
        m = p.start()
        self.addCleanup(p.stop)
        return m

    def test_no_caller_reaches_the_model(self):
        bc = self.bc
        bo.set_offline()
        heal = self.patch(bc, "_ollama_selfheal_async")
        msgs = [{"role": "user", "content": "hi"}]
        with mock.patch.object(bc, "LOCAL_LLM_FALLBACK", True), \
                mock.patch.object(bc, "LOCAL_PREFIX_REPRIME", True), \
                mock.patch.object(bc, "_ollama_alive", return_value=True), \
                mock.patch.object(bc, "_ollama_has_model", return_value=True):
            for caller, bg in (("notification_triage", True),
                               ("learn_batch", True),
                               ("voice_turn", False), ("", None)):
                self.assertIsNone(bc._call_local_llm(
                    "s", msgs, caller=caller, background=bg))
                self.assertIsNone(bc._local_complete(
                    "s", msgs, caller=caller, background=bg))
                with self.assertRaises(bo.BrainOffline):
                    bc._ollama_chat_bounded("m", msgs, caller=caller,
                                            background=bg)
            self.assertFalse(bc._wedge_probe("m", "t"))
            self.assertIsNone(bc._call_local_vision_raw("q", [b"x"]))
            self.assertEqual(bc._reprime_skip_reason(), "brain-offline")
        self.post.assert_not_called()
        heal.assert_not_called()

    def test_his_turn_gets_the_line_and_never_goes_to_claude(self):
        bc = self.bc
        bo.set_offline()
        claude = self.patch(bc, "_claude_create")
        before = len(bc.conversation_history)
        with mock.patch.object(bc, "_chat_takes_local_branch",
                               return_value=True):
            self.assertEqual(bc._call_llm("what's the weather"),
                             bo.SPOKEN_OFFLINE)
        self.assertEqual(len(bc.conversation_history), before)
        claude.assert_not_called()
        self.post.assert_not_called()

    def test_wake_up_wakes_it_and_a_mention_does_not(self):
        bc = self.bc
        self.assertFalse(bc._handle_brain_power("wake up"))
        self.assertTrue(bc._handle_brain_power("take your brain offline"))
        self.assertTrue(bo.is_offline())
        for t in ("jarvis", "nothing should wake it up until I say so"):
            self.assertFalse(bc._handle_brain_power(t))
        self.warm.assert_not_called()
        bo.note_held()
        self.assertTrue(bc._handle_brain_power("Jarvis, wake up"))
        self.assertFalse(bo.is_offline())
        self.warm.assert_called_once_with()
        self.assertIn("1 notification came in", self.say.call_args[0][0])

    def test_tray_commands(self):
        bc = self.bc
        bc._dispatch_tray_command("brain_offline", {"source": "render job"})
        self.assertTrue(bo.is_offline())
        bc._dispatch_tray_command("brain_online", {})
        self.assertFalse(bo.is_offline())
        self.say.assert_not_called()

    def test_notification_is_logged_not_sent_to_claude(self):
        from skills import notification_triage as nt
        bo.set_offline()
        local = self.patch(nt, "_classify_local")
        claude = self.patch(nt, "_classify_claude")
        self.assertIsNone(nt._classify_with_llm("app", "t", "b"))
        local.assert_not_called()
        claude.assert_not_called()
        self.assertEqual(bo.take_held(), 1)

    def test_a_self_restart_carries_the_switch(self):
        from core import actions
        with mock.patch.dict(os.environ):
            os.environ.pop(bo.RESTART_ENV, None)
            actions._successor_env(self.bc)
            self.assertNotIn(bo.RESTART_ENV, os.environ)
            bo.set_offline()
            actions._successor_env(self.bc)
            self.assertEqual(os.environ.get(bo.RESTART_ENV), "1")
