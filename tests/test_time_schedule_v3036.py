"""Clock, date, reminder and hours answers (v3.0.36, live 2026-12-11).

Pure core modules, no monolith, no clock of their own (``now`` is passed):

  * "how long till 5 o clock" - the brain used a stale clock (date_math).
  * "what's the time difference between here and california" - the brain
    said three hours (world_clock).
  * "what about new years" after the Christmas countdown, "and london" after
    a world-clock answer - the brain guessed (fast_paths follow-ups).
  * "what reminders do I have" read only the timers (fast_paths).
  * "my hours are in" - the period was still called due (hours_calendar).
  * A cancel that cancelled nothing, and the timer-set line
    (schedule_replies).
  * "set a timer for 5 minutes" was not a dispatcher intent.
"""
from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta, timezone

from core import (date_math, dispatcher, fast_paths, hours_calendar,
                  schedule_replies, world_clock)

# 4:38:27 PM Central on 2026-12-11 (a Friday in hours week: Monday Dec 7).
_CENTRAL = timezone(timedelta(hours=-6))
_NOW = datetime(2026, 12, 11, 16, 38, 27, tzinfo=_CENTRAL)
_ANCHOR = "2026-09-28"


def _hist(user, reply="Certainly, sir."):
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": reply}]


class TillClockTests(unittest.TestCase):
    def a(self, q):
        got = date_math.answer(q, _NOW)
        return got.reply if got else None

    def test_live_how_long_till_5_oclock(self):
        for q in ("how long till 5 o clock", "how long till 5 o'clock",
                  "Jarvis, how long until 5 o'clock?"):
            with self.subTest(q=q):
                self.assertEqual(
                    self.a(q),
                    "It's 4:38 PM, so 5 o'clock is 22 minutes away, sir.")

    def test_am_pm_minutes_and_hours(self):
        self.assertEqual(self.a("how long until 5:30 pm"),
                         "It's 4:38 PM, so 5:30 PM is 52 minutes away, sir.")
        self.assertEqual(self.a("how many minutes until 6 pm"),
                         "It's 4:38 PM, so 6:00 PM is 1 hour and 22 minutes "
                         "away, sir.")
        self.assertEqual(self.a("how long till 9 am"),
                         "It's 4:38 PM, so 9:00 AM tomorrow is 16 hours and "
                         "22 minutes away, sir.")
        self.assertEqual(self.a("how long until midnight"),
                         "It's 4:38 PM, so midnight is 7 hours and 22 "
                         "minutes away, sir.")

    def test_a_bare_number_and_dates_are_not_clock_times(self):
        self.assertIsNone(self.a("how long until 5"))
        self.assertIn("Christmas is 14 days away", self.a(
            "how long until christmas"))


class TimeDifferenceTests(unittest.TestCase):
    def test_live_here_and_california_is_two_hours(self):
        for q in ("whats the time difference between here and california",
                  "what's the time difference between California and here",
                  "how many hours behind is california"):
            with self.subTest(q=q):
                got = world_clock.answer(q, _NOW)
                self.assertEqual(got.kind, "world-clock-offset")
                self.assertEqual(got.reply, "California is 2 hours behind "
                                            "you, sir: it's 2:38 PM there.")

    def test_ahead_half_hours_and_same_zone(self):
        self.assertEqual(world_clock.answer("time difference with london",
                                            _NOW).reply,
                         "London is 6 hours ahead of you, sir: it's 10:38 PM "
                         "there.")
        self.assertIn("11 and a half hours ahead", world_clock.answer(
            "what's the time difference in india", _NOW).reply)
        self.assertIn("same time as you", world_clock.answer(
            "is chicago ahead of me", _NOW).reply)

    def test_the_time_there_is_unchanged(self):
        got = world_clock.answer("what time is it in london", _NOW)
        self.assertEqual(got.kind, "world-clock")


class FollowUpTests(unittest.TestCase):
    def m(self, text, history):
        return fast_paths.match(text, now=_NOW, history=history)

    def test_live_what_about_new_years_after_christmas(self):
        got = self.m("what about new years",
                     _hist("Jarvis, how many days until christmas?"))
        self.assertIsNotNone(got)
        self.assertEqual(got.reply, "New Year's Day is 21 days away, on "
                                    "Friday, January 1, 2027, sir.")

    def test_live_and_london_after_tokyo(self):
        for q in ("and london", "And London?", "what about in london"):
            with self.subTest(q=q):
                got = self.m(q, _hist("what time is it in tokyo"))
                self.assertEqual(got.reply, "It's 10:38 PM in London, sir.")

    def test_a_difference_follow_up_stays_a_difference(self):
        got = self.m("what about new york",
                     _hist("whats the time difference between here and "
                           "california"))
        self.assertEqual(got.kind, "world-clock-offset")
        self.assertIn("1 hour ahead", got.reply)

    def test_a_till_follow_up(self):
        got = self.m("how about 6 pm", _hist("how long till 5 o clock"))
        self.assertIn("6:00 PM is 1 hour and 22 minutes away", got.reply)

    def test_no_follow_up_without_a_clock_question_before(self):
        self.assertIsNone(self.m("and london", _hist("play some music")))
        self.assertIsNone(self.m("and london", []))
        # An unknown X goes to the brain.
        self.assertIsNone(self.m("what about tomorrow",
                                 _hist("what time is it in tokyo")))
        # Only right after JARVIS answered it.
        self.assertIsNone(self.m(
            "and london", [{"role": "user",
                            "content": "what time is it in tokyo"}]))


class ReminderListRequestTests(unittest.TestCase):
    def test_reminder_questions(self):
        for q in ("what reminders do i have", "do i have any reminders pending",
                  "what did i ask you to remind me about",
                  "Jarvis, what did I ask you to remind me about?",
                  "do i have any timers or reminders running",
                  "what are my reminders"):
            with self.subTest(q=q):
                self.assertTrue(fast_paths.is_reminder_list_request(q))

    def test_timer_questions_stay_with_the_timers(self):
        for q in ("what timers do i have", "how long is left on my reminder",
                  "remind me to buy milk", "set a reminder for 5 minutes"):
            with self.subTest(q=q):
                self.assertFalse(fast_paths.is_reminder_list_request(q))


class HoursSubmittedTests(unittest.TestCase):
    def test_statements(self):
        for s in ("All my hours are in.", "my hours are in",
                  "I put in my hours", "I already turned my hours in",
                  "I submitted my hours", "jarvis my timesheet is done",
                  "my hours are submitted"):
            with self.subTest(s=s):
                self.assertTrue(hours_calendar.is_hours_submitted(s))

    def test_questions_and_other_hours_do_not_match(self):
        for s in ("are my hours in?", "is it hours week",
                  "how many hours of battery are left",
                  "put in my hours", "my hours are long"):
            with self.subTest(s=s):
                self.assertFalse(hours_calendar.is_hours_submitted(s))

    def test_a_submitted_period_is_not_called_due(self):
        today = date(2026, 12, 11)
        self.assertIn("are due now",
                      hours_calendar.status_line(today, _ANCHOR))
        line = hours_calendar.status_line(today, _ANCHOR, "2026-12-07")
        self.assertNotIn("due now", line)
        self.assertTrue(line.startswith(
            "Your hours for Monday, November 23 to Sunday, December 6 are "
            "in, sir."), line)
        self.assertIn("next hours day is Monday, December 21", line)
        # An older period marked in: this one is still due.
        self.assertIn("are due now", hours_calendar.status_line(
            today, _ANCHOR, "2026-11-23"))

    def test_which_period_my_hours_are_in_means(self):
        f = hours_calendar.submitted_hours_day
        # Hours week (live 12-11, a Friday): the period due this week.
        self.assertEqual(f(date(2026, 12, 11), _ANCHOR), date(2026, 12, 7))
        # The other week, midweek: the one due most recently, turned in
        # late - unless that one is already in.
        self.assertEqual(f(date(2026, 12, 16), _ANCHOR), date(2026, 12, 7))
        self.assertEqual(f(date(2026, 12, 16), _ANCHOR, "2026-12-07"),
                         date(2026, 12, 21))
        # Friday to Sunday before an hours day: the period ending now.
        for d in (18, 19, 20):
            with self.subTest(d=d):
                self.assertEqual(f(date(2026, 12, d), _ANCHOR),
                                 date(2026, 12, 21))
        line = hours_calendar.status_line(date(2026, 12, 20), _ANCHOR,
                                          "2026-12-21")
        self.assertTrue(line.startswith(
            "Your hours for Monday, December 7 to Sunday, December 20 are "
            "in, sir."), line)
        self.assertIn("next hours day is Monday, January 4", line)

    def test_latest_hours_day(self):
        self.assertEqual(hours_calendar.latest_hours_day(
            date(2026, 12, 11), _ANCHOR), date(2026, 12, 7))
        self.assertEqual(hours_calendar.latest_hours_day(
            date(2026, 12, 7), _ANCHOR), date(2026, 12, 7))
        self.assertEqual(hours_calendar.latest_hours_day(
            date(2026, 12, 20), _ANCHOR), date(2026, 12, 7))


class ScheduleRepliesTests(unittest.TestCase):
    def test_cancel_misses(self):
        miss = schedule_replies.cancel_missed
        for r in ("Which alarm, sir? Say its time or its number.",
                  "There is no alarm #9, sir.", "No alarms are set, sir.",
                  "no timer #1, sir.", "there are no timers running, sir."):
            with self.subTest(r=r):
                self.assertTrue(miss("cancel_alarm", r) or
                                miss("cancel_timer", r))
        for r in ("Cancelled the 9:00 PM alarm, sir.", "Alarm stopped, sir.",
                  "cancelled timer #3, sir.", "cancelled 2 timer(s), sir."):
            with self.subTest(r=r):
                self.assertFalse(miss("cancel_alarm", r))
        self.assertFalse(miss("set_timer", "Which one?"))

    def test_timer_set_line(self):
        line = schedule_replies.timer_set_line
        now = datetime(2026, 12, 11, 16, 38)
        self.assertEqual(line("timer #3 set — will remind you in 5m",
                              "Certainly, sir.", now),
                         "5 minutes, sir - it goes off at 4:43 PM.")
        self.assertEqual(line("timer #3 set — will remind you in 1h 30m",
                              "", now),
                         "1 hour 30 minutes, sir - it goes off at 6:08 PM.")
        self.assertEqual(line("timer #3 set — will remind you in 5m",
                              "Five minutes it is, sir.", now), "")
        self.assertEqual(line("no duration given", "", now), "")


class DispatcherTimerTests(unittest.TestCase):
    def test_set_a_timer_for_5_minutes(self):
        step = dispatcher.match_single_intent("set a timer for 5 minutes",
                                              {"set_timer"})
        self.assertIsNotNone(step)
        self.assertEqual((step.action, step.arg),
                         ("set_timer", "5 minutes | timer"))
        step = dispatcher.match_single_intent(
            "set a timer for 10 minutes to check the oven", {"set_timer"})
        self.assertEqual(step.arg, "10 minutes | check the oven")


if __name__ == "__main__":
    unittest.main()
