"""Conversation slips through the REAL monolith paths (2026-12-11 live daily
test):

  * 14:02:40 "the other one i mean", a follow-up to the reply just given, ran
    session_memory_recall on the literal phrase and an unrelated session was
    read out. core/action_fit rule 10 refuses it (ACTION_FIT_RECALL_ANCHOR_
    ENFORCE), even while ACTION_FIT_MODE is 'shadow'.
  * 13:47:58 "ok one more but make it about computers" right after a joke
    got "There are no jokes about computers that I'd recommend". The joke
    fallback now sees his line before this one (_joke_prev_user_text).

No LLM, no audio.

    python -m unittest tests.monolith.test_monolith_convo_fixes
"""
from __future__ import annotations

import contextlib
import io
import random
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith

LIVE_JOKE_DODGE = ("There are no jokes about computers that I'd recommend, "
                   "as they tend to be a bit too hardware-oriented.")


@requires_monolith
class _Base(MonolithGlobalsTestCase):
    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def _in_turn(self, said, fn, *args):
        bc = self.bc
        prev = bc._begin_turn_grounding(said)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return fn(*args)
        finally:
            bc._end_turn_grounding(prev)


@requires_monolith
class RecallAnchorTests(_Base):
    def setUp(self):
        super().setUp()
        self._p(self.bc, "ACTION_FIT_MODE", "shadow")
        self._p(self.bc, "ACTION_FIT_RECALL_ANCHOR_ENFORCE", True,
                create=True)

    def test_follow_up_recall_refused_in_shadow(self):
        res = self._in_turn("the other one i mean",
                            self.bc._action_fit_refusal,
                            "session_memory_recall", "the other one i mean")
        self.assertIsNotNone(res)
        self.assertTrue(res.startswith("refused (action-fit)"), res)

    def test_real_recall_runs(self):
        self.assertIsNone(self._in_turn(
            "what did we do yesterday", self.bc._action_fit_refusal,
            "session_memory_recall", "what did we do yesterday"))

    def test_flag_off_only_logs_in_shadow(self):
        self._p(self.bc, "ACTION_FIT_RECALL_ANCHOR_ENFORCE", False)
        self.assertIsNone(self._in_turn(
            "the other one i mean", self.bc._action_fit_refusal,
            "session_memory_recall", "the other one i mean"))

    def test_shipped_default_and_turn_flag(self):
        from core import config
        self.assertIs(config.ACTION_FIT_RECALL_ANCHOR_ENFORCE, True)
        self.assertIn("ACTION_FIT_RECALL_ANCHOR_ENFORCE",
                      self.bc._TURN_FLAG_KEYS)


@requires_monolith
class JokeFollowupTests(_Base):
    def setUp(self):
        super().setUp()
        self.hist = []
        self._p(self.bc, "conversation_history", self.hist)
        from core import joke_fallback
        self._p(joke_fallback, "_last", [None])
        self._p(joke_fallback, "random", random.Random(0))

    def _turn(self, *pairs):
        for u, a in pairs:
            self.hist.append({"role": "user", "content": u})
            if a is not None:
                self.hist.append({"role": "assistant", "content": a})

    def test_prev_user_text_skips_the_recorded_turn(self):
        self._turn(("tell me a joke", "Why did the chicken ... sir."),
                   ("ok one more but make it about computers", None))
        self.assertEqual(self.bc._joke_prev_user_text(
            "ok one more but make it about computers"), "tell me a joke")
        # Not recorded yet: the newest entry is already the line before.
        self.hist.pop()
        self.assertEqual(self.bc._joke_prev_user_text(
            "ok one more but make it about computers"), "tell me a joke")

    def test_follow_up_dodge_gets_a_joke(self):
        from core import joke_fallback
        said = "ok one more but make it about computers"
        self._turn(("tell me a joke", "Why did the chicken ... sir."),
                   (said, LIVE_JOKE_DODGE))
        with contextlib.redirect_stdout(io.StringIO()):
            joke = self.bc._joke_fallback_line(LIVE_JOKE_DODGE, said,
                                               LIVE_JOKE_DODGE)
        self.assertIn(joke, joke_fallback.FALLBACK_JOKES)
        self.assertEqual(self.hist[-1]["content"], joke)

    def test_no_joke_thread_no_fallback(self):
        said = "ok one more but make it about computers"
        self._turn(("what's the weather", "Sunny, sir."),
                   (said, LIVE_JOKE_DODGE))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.bc._joke_fallback_line(
                LIVE_JOKE_DODGE, said, LIVE_JOKE_DODGE), "")
