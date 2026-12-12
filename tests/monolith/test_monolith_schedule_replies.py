"""What a timer / alarm turn says around its action (v3.0.36, live 2026-12-11).

  * "cancel the 6 am alarm": the brain wrote "Done, sir. [ACTION:
    cancel_alarm, at 6]" and he heard "Done, sir." before "Which alarm,
    sir?" - he would think the alarm was gone. A cancel that cancelled
    nothing now speaks none of the prose written before its token.
  * "set a timer for 5 minutes": only "Certainly, sir." was heard. The
    length and the time it goes off are now said when the reply named no
    length.

Drives the REAL parse_and_run_actions / _run_llm_dispatch_body with stub
actions and a recording _speak (the answer-first harness). No audio, no LLM.
"""
from __future__ import annotations

import contextlib
import io
from datetime import datetime
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests.monolith.test_monolith_answer_first import _Base


@requires_monolith
class _Case(_Base):
    def setUp(self):
        super().setUp()
        self._p(self.bc, "MISSION_NARRATION_ENABLED", False)

    def _parse(self, reply):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cleaned, results = self.bc.parse_and_run_actions(reply)
        return cleaned, results, buf.getvalue()


class CancelMissTests(_Case):
    def test_done_is_not_spoken_before_which_alarm(self):
        self.bc.ACTIONS["cancel_alarm"] = (
            lambda a="": "Which alarm, sir? #1 at 6:00 AM tomorrow. Say its "
                         "time or its number.")
        cleaned, _r, printed = self._parse(
            "[intent:confirmation] Done, sir. [ACTION: cancel_alarm, at 6]")
        self.assertNotIn("Done", cleaned)
        self.assertIn("cancelled nothing", printed)

    def test_done_is_not_spoken_before_no_such_timer(self):
        self.bc.ACTIONS["cancel_timer"] = lambda a="": "no timer #1, sir."
        cleaned, _r, _p = self._parse(
            "Cancelled, sir. [ACTION: cancel_timer, 1]")
        self.assertEqual(cleaned, "")

    def test_a_cancel_that_worked_keeps_its_prose(self):
        self.bc.ACTIONS["cancel_alarm"] = (
            lambda a="": "Cancelled the 6:00 AM tomorrow alarm, sir.")
        cleaned, _r, printed = self._parse(
            "Right away, sir. [ACTION: cancel_alarm, at 6]")
        self.assertEqual(cleaned, "Right away, sir.")
        self.assertNotIn("cancelled nothing", printed)

    def test_in_a_full_dispatch_only_the_question_is_heard(self):
        which = ("Which alarm, sir? #1 at 6:00 AM tomorrow. Say its time or "
                 "its number.")
        self.bc.ACTIONS["cancel_alarm"] = lambda a="": which
        self._run("Done, sir. [ACTION: cancel_alarm, at 6]",
                  text="Jarvis, cancel the 6 am alarm.")
        spoken = " ".join(str(s) for s in self.spoken)
        self.assertNotIn("Done", spoken)
        self.assertIn("Which alarm, sir?", spoken)


class TimerSetLineTests(_Case):
    _NOW = datetime(2026, 12, 11, 16, 38)

    def setUp(self):
        super().setUp()
        self._p(self.bc, "_fast_path_now", return_value=self._NOW)
        self.bc.ACTIONS["set_timer"] = (
            lambda a="": "timer #3 set — will remind you in 5m")

    def test_a_bare_certainly_gets_the_length_and_the_time(self):
        cleaned, _r, _p = self._parse(
            "Certainly, sir. [ACTION: set_timer, 5 minutes]")
        self.assertEqual(
            cleaned,
            "Certainly, sir. 5 minutes, sir - it goes off at 4:43 PM.")
        self.assertNotIn("5m", cleaned)

    def test_a_reply_that_names_the_length_is_left_alone(self):
        cleaned, _r, _p = self._parse(
            "A five-minute timer, sir. [ACTION: set_timer, 5 minutes]")
        self.assertEqual(cleaned, "A five-minute timer, sir.")

    def test_a_labelled_reminder_says_what_for(self):
        self.bc.ACTIONS["set_timer"] = (
            lambda a="": "timer #4 set — will remind you in 10m: "
                         "'check the mailbox'")
        cleaned, _r, _p = self._parse(
            "[ACTION: set_timer, 10 minutes | check the mailbox]")
        self.assertEqual(cleaned, "10 minutes, sir, for check the mailbox - "
                                  "it goes off at 4:48 PM.")

    def test_a_failed_set_adds_nothing(self):
        self.bc.ACTIONS["set_timer"] = (
            lambda a="": "How long should the timer be, sir?")
        with mock.patch.object(self.bc, "_fast_path_now",
                               return_value=self._NOW):
            cleaned, _r, _p = self._parse(
                "Certainly, sir. [ACTION: set_timer, soon]")
        self.assertNotIn("goes off", cleaned)




@requires_monolith
class ReminderAndHoursShortcutTests(MonolithGlobalsTestCase):
    """"what reminders do I have" reads every reminder store, not the timer
    list alone; "my hours are in" marks the period (v3.0.36)."""

    def setUp(self):
        super().setUp()
        bc = self.bc
        self.spoken: list[str] = []
        self.calls: dict = {}
        self._p(bc, "_speak",
                side_effect=lambda t, *a, **k: self.spoken.append(t))
        self._p(bc, "set_state")
        self._p(bc, "_append_turn", lambda *a, **k: None)
        self._p(bc, "FAST_PATHS_ENABLED", True)
        self._actions = dict(bc.ACTIONS)
        self._p(bc, "ACTIONS", self._actions)
        for name, reply in (
                ("list_reminders", "Your reminders, sir. Timed, and they "
                                   "ring: take the trash out at 9:00 PM."),
                ("list_timers", "No timers are running, sir."),
                ("hours_submitted", "Noted, sir: your hours are in."),
                ("hours_status", "Yes, sir, it's hours week.")):
            self._stub(name, reply)

    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def _stub(self, name, result):
        self.calls[name] = []

        def fn(arg=""):
            self.calls[name].append(arg)
            return result
        self._actions[name] = fn

    def _run(self, text):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.bc._run_voice_shortcuts(text)

    def test_live_what_reminders_do_i_have(self):
        for q in ("what reminders do i have",
                  "what did I ask you to remind me about"):
            with self.subTest(q=q):
                self.spoken.clear()
                self.assertTrue(self._run(q))
                self.assertIn("take the trash out", self.spoken[-1])
        self.assertEqual(self.calls["list_timers"], [])

    def test_what_timers_do_i_have_stays_the_timer_list(self):
        self.assertTrue(self._run("what timers do i have"))
        self.assertEqual(self.calls["list_reminders"], [])
        self.assertEqual(self.calls["list_timers"], [""])

    def test_live_my_hours_are_in(self):
        self.assertTrue(self._run("All my hours are in."))
        self.assertEqual(self.calls["hours_submitted"], [""])
        self.assertEqual(self.spoken, ["Noted, sir: your hours are in."])
        self.assertFalse(self.bc._run_hours_submitted_shortcut(
            "are my hours in?"))
