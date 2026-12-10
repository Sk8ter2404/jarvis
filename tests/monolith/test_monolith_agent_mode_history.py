"""Agent mode: a job's report never lands in conversation_history as
JARVIS's own words (security review round 2, 2026-12-10, problem 2).

Job text is web-written. If it is recorded as JARVIS's turn, an offer in it
("I could book it for you if that works") reads to the brain as JARVIS's own
offer, and his "yes" agrees to web-written text. Through the REAL monolith
paths:

  * "what did the agent find" (job_result, SPEAK_VERBATIM): the brain turn
    records only its own reply, and "what did you say?" after it records the
    skill's neutral HISTORY_LINE, not the report;
  * the away recap drain (_away_recap_shortcut): a drained job report is
    recorded as its history_text, like the proactive drainer's own guard.

Every voice, clock, LLM and job is faked; no real Claude CLI runs (the job
manager is a stub). Synthetic lines only.

    python tools/run_tests.py monolith.test_monolith_agent_mode_history
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import time
import types
import unittest
from unittest import mock

from core import config as cfg
from core import queue_receipts as qr
from core import repeat_line as rl
from tests._monolith_harness import requires_monolith
from tests.monolith.test_monolith_claim_validation import _Base as _DispatchBase
from tests.monolith.test_monolith_presence_hold import _Base as _DrainBase

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SKILL = os.path.join(_ROOT, "skills", "agent_mode.py")

# Job-authored words (they must never be in the history) and a report that
# ends on a web-written offer.
JOB_WORDS = ("quietest", "book it", "deposit", "say the word")
JOB_REPORT = ("The quietest dryer in the tests was the second one, sir. "
              "I could book it for you if that works. Say the word.")
ASK_AWAY = "did you log anything while I was at school today?"


def _load_skill():
    with mock.patch.object(cfg, "AGENT_MODE", True, create=True):
        spec = importlib.util.spec_from_file_location(
            f"skill_agent_mode_hist_test_{time.monotonic_ns()}", _SKILL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def _job_text_in(history) -> list:
    out = []
    for m in history:
        if isinstance(m, dict) and m.get("role") == "assistant":
            low = str(m.get("content") or "").lower()
            out += [w for w in JOB_WORDS if w in low]
    return out


@requires_monolith
class JobResultHistoryTests(_DispatchBase):
    def setUp(self):
        super().setUp()
        bc = self.bc
        self.mod = _load_skill()
        self.mod._configured[0] = True
        self._p(self.mod, "_mgr", return_value=types.SimpleNamespace(
            result=lambda arg="": JOB_REPORT))
        self.history: list = []
        self._p(bc, "conversation_history", self.history)
        self._p(bc, "_UTTERANCE_ROUTES", [])
        self._p(bc, "SPEAK_RESULT_VERBATIM_ACTIONS",
                set(bc.SPEAK_RESULT_VERBATIM_ACTIONS) | {"job_result"})
        self._actions["job_result"] = self.mod.act_job_result
        self._p(bc, "REPEAT_LAST_LINE", True, create=True)
        self._p(bc, "_last_line", rl.LastLine())
        mods = mock.patch.dict("sys.modules", {"skill_agent_mode": self.mod})
        mods.start()
        self.addCleanup(mods.stop)
        hist = self.history

        def brain(user_text):
            # As _call_llm: the brain's own reply is what the history records.
            reply = "[ACTION: job_result]"
            hist.append({"role": "user", "content": user_text})
            hist.append({"role": "assistant", "content": reply})
            return reply
        self._p(bc, "get_response_with_animation", side_effect=brain)
        self._p(bc, "get_followup_response", side_effect=[None] * 8)

    def test_job_result_is_spoken_cleaned_and_never_recorded(self):
        self._quiet(self.bc._run_llm_dispatch, "what did the agent find")
        said = " ".join(self.spoken)
        self.assertIn("quietest", said)                       # he heard it
        self.assertNotIn("I could book it for you", said)     # the offer is gone
        self.assertNotIn("Say the word", said)
        self.assertEqual(_job_text_in(self.history), [])

    def test_saying_it_again_records_the_neutral_line(self):
        self._quiet(self.bc._run_llm_dispatch, "what did the agent find")
        for line in self.spoken:                              # as _speak notes it
            self.bc._last_line.note(line, turn="t1")
        self.assertTrue(self._quiet(self.bc._repeat_last_line_shortcut,
                                    "what did you say?"))
        self.assertIn("quietest", self.spoken[-1])
        self.assertEqual(self.history[-1],
                         {"role": "assistant", "content": self.mod.HISTORY_LINE})
        self.assertEqual(_job_text_in(self.history), [])

    def test_any_other_repeated_line_is_recorded_as_said(self):
        self.bc._last_line.note("The kettle is on, sir.", turn="t2")
        self.assertTrue(self._quiet(self.bc._repeat_last_line_shortcut,
                                    "what did you say?"))
        self.assertEqual(self.history[-1]["content"], "The kettle is on, sir.")


@requires_monolith
class AwayRecapHistoryTests(_DrainBase):
    def setUp(self):
        super().setUp()
        bc = self.bc
        self.mod = _load_skill()
        self._p(bc, "_summoned_room_quiet", return_value=True)
        self._p(bc, "AWAY_RECAP_ROUTE", True, create=True)
        self._p(bc, "_pending_drain_spoken", [None])
        self._p(bc, "_last_away_recap", [None])
        self._p(bc, "_last_turn_ctx_at", [0.0])
        self._p(bc, "set_state")
        self.history: list = [{"role": "user", "content": "hello"},
                              {"role": "assistant", "content": "Good evening, sir."}]
        self._p(bc, "conversation_history", self.history)
        qr.reset()
        self.addCleanup(qr.reset)

    def _queue_job_report(self):
        # Exactly what skills/agent_mode._announce hands the real announcer.
        fake_bc = self.bc
        with mock.patch.object(self.mod, "_bc", return_value=fake_bc), \
                mock.patch.object(self.mod, "_in_quiet_hours", return_value=False), \
                mock.patch.object(cfg, "AGENT_SPEAK_RESULTS", True, create=True):
            self.mod._announce(JOB_REPORT, "agent_job:j1")
        queued = self._read()
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0]["history_text"], self.mod.HISTORY_LINE)

    def test_a_drained_job_report_is_recorded_as_its_history_text(self):
        self._queue_job_report()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(self.bc._away_recap_shortcut(ASK_AWAY))
        self.assertIn(JOB_REPORT, self.spoke)                  # he heard it
        self.assertEqual(_job_text_in(self.history), [])
        self.assertIn(self.mod.HISTORY_LINE, self.history[-1]["content"])
        self.assertEqual(self.history[-2], {"role": "user", "content": ASK_AWAY})

    def test_a_plain_queued_line_is_still_recorded_as_said(self):
        self._write([self._e("The print finished, sir.", "bambu", 60)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(self.bc._away_recap_shortcut(ASK_AWAY))
        self.assertIn("The print finished, sir.", self.history[-1]["content"])


if __name__ == "__main__":
    unittest.main()
