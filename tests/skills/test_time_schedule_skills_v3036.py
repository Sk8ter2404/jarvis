"""Reminders, hours, timers, calendar and "rain later" in the skills (v3.0.36,
live 2026-12-11).

  * "remind me to buy zip ties" went on the SHOPPING list, but "what's on my
    reminders list" said it was empty and "take zip ties off my reminders"
    found nothing (shopping_list).
  * "what reminders do I have" must read the reminder alarms, the timers and
    the reminders list (list_reminders).
  * "my hours are in": the period was still called due (hours_reminder).
  * Cancelling an unlabelled timer read "('your timer is up')" aloud (timer).
  * "do I have anything tomorrow" ran calendar_today with no day (ms_graph).
  * "is it gonna rain later" read the current conditions (weather_briefing).

Every skill is its own isolated copy; data in a temp dir; no network, no
real clock (each test fixes it).
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from tests._skill_harness import load_skill_isolated
from tests.skills import test_weather_briefing_days as _wx


class _DataDir(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.get("JARVIS_DATA_DIR")
        self._dir = tempfile.mkdtemp(prefix="jarvis_v3036_test_")
        os.environ["JARVIS_DATA_DIR"] = self._dir

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("JARVIS_DATA_DIR", None)
        else:
            os.environ["JARVIS_DATA_DIR"] = self._saved
        shutil.rmtree(self._dir, ignore_errors=True)


class RemindersListTests(_DataDir):
    def setUp(self):
        super().setUp()
        self.timer_line = "No timers are running, sir."
        self.rings = []

        def list_alarms(_=""):
            return "No alarms are set, sir."
        list_alarms.reminder_items = lambda: list(self.rings)
        self.mod, self.actions = load_skill_isolated(
            "shopping_list", actions={
                "list_alarms": list_alarms,
                "list_timers": lambda _="": self.timer_line})

    def test_live_remind_me_to_buy_shows_on_the_reminders_list(self):
        out = self.actions["add_reminder"]("buy zip ties")
        self.assertIn("shopping list", out)
        shown = self.actions["show_reminders_list"]("")
        self.assertIn("zip ties", shown)
        self.assertIn("shopping list", shown)
        # A plain shopping item is not called a reminder.
        self.actions["add_shopping_item"]("milk")
        self.assertNotIn("milk", self.actions["show_reminders_list"](""))

    def test_live_take_it_off_my_reminders_falls_back_to_shopping(self):
        self.actions["add_reminder"]("buy zip ties")
        out = self.actions["remove_reminder_item"]("zip ties")
        self.assertIn("Took zip ties off your shopping list", out)
        self.assertEqual(self.actions["show_shopping_list"](""),
                         "Your shopping list is empty, sir.")
        self.assertIn("I don't see 'gravel'",
                      self.actions["remove_reminder_item"]("gravel"))

    def test_a_plain_shopping_item_is_not_a_reminder_to_remove(self):
        # Review 2026-12-11: "take milk off my reminders" must not take the
        # milk he put on the shopping list himself.
        self.actions["add_shopping_item"]("milk")
        out = self.actions["remove_reminder_item"]("milk")
        self.assertIn("I don't see 'milk'", out)
        self.assertIn("milk", self.actions["show_shopping_list"](""))

    def test_list_reminders_reads_every_store(self):
        self.assertIn("You have no reminders",
                      self.actions["list_reminders"](""))
        self.rings = ["take the trash out at 9:00 PM"]
        self.timer_line = ("One timer: #3 check the laundry, 4 minutes "
                           "left, sir.")
        self.actions["add_reminder"]("call the dentist")
        self.actions["add_reminder"]("buy zip ties")
        out = self.actions["list_reminders"]("")
        for part in ("take the trash out at 9:00 PM", "check the laundry",
                     "call the dentist", "zip ties"):
            self.assertIn(part, out)
        self.assertIn("list_reminders", self.mod.SPEAK_VERBATIM_ACTIONS)


class HoursSubmittedTests(_DataDir):
    def setUp(self):
        super().setUp()
        self.said = []

        def say_aloud(text):
            self.said.append(text)
            return "Queued to speak, sir."
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod, self.actions = load_skill_isolated(
                "hours_reminder", actions={"say_aloud": say_aloud})
        cfg = {"HOURS_REMINDER_ENABLED": True,
               "HOURS_REMINDER_ANCHOR": "2026-09-28",
               "HOURS_REMINDER_TIME": "09:00"}
        for target, new in (("_cfg", lambda n, d: cfg.get(n, d)),
                            ("_now", lambda: datetime(2026, 12, 11, 16, 52))):
            p = mock.patch.object(self.mod, target, new)
            p.start()
            self.addCleanup(p.stop)

    def test_live_my_hours_are_in(self):
        self.assertIn("due now", self.actions["hours_status"](""))
        out = self.actions["hours_submitted"]("")
        self.assertIn("November 23 to Sunday, December 6 are in", out)
        self.assertIn("Monday, December 21", out)
        status = self.actions["hours_status"]("")
        self.assertNotIn("due now", status)
        self.assertIn("are in", status)

    def test_the_reminder_skips_a_submitted_period(self):
        with mock.patch.object(self.mod, "_now",
                               lambda: datetime(2026, 12, 7, 9, 30)):
            self.actions["hours_submitted"]("")
            self.assertEqual(self.actions["hours_reminder_fire"](""), "")
        self.assertEqual(self.said, [])
        # The next period is reminded as usual, and the mark survives.
        with mock.patch.object(self.mod, "_now",
                               lambda: datetime(2026, 12, 21, 9, 30)):
            self.assertIn("Time to put in your hours",
                          self.actions["hours_reminder_fire"](""))
        self.assertEqual(self.mod._submitted(), "2026-12-07")

    def test_turned_in_on_the_sunday_before_the_hours_day(self):
        # Review 2026-12-11: on the period's last day, "my hours are in"
        # is the period ending today, and the next day's reminder is not
        # said.
        with mock.patch.object(self.mod, "_now",
                               lambda: datetime(2026, 12, 20, 18, 0)):
            out = self.actions["hours_submitted"]("")
            self.assertIn("December 7 to Sunday, December 20 are in", out)
            self.assertIn("Monday, January 4", out)
        self.assertEqual(self.mod._submitted(), "2026-12-21")
        with mock.patch.object(self.mod, "_now",
                               lambda: datetime(2026, 12, 21, 9, 30)):
            self.assertEqual(self.actions["hours_reminder_fire"](""), "")
            self.assertIn("are in", self.actions["hours_status"](""))
        self.assertEqual(self.said, [])


class TimerCancelLabelTests(_DataDir):
    def test_an_unlabelled_timer_is_not_read_as_your_timer_is_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            mod, actions = load_skill_isolated("timer")
            out = actions["set_timer"]("5 minutes")
            self.assertIn("timer #", out)
            tid = out.split("#", 1)[1].split()[0]
            cancelled = actions["cancel_timer"](tid)
        self.assertEqual(cancelled, f"cancelled timer #{tid}, sir.")


class CalendarWindowTests(unittest.TestCase):
    def test_live_anything_tomorrow_reads_tomorrow(self):
        mod, _ = load_skill_isolated("ms_graph")
        seen = []
        turn = mock.patch("core.owner_turn.current_owner_utterance",
                          return_value="do i have anything tomorrow")
        with turn, mock.patch.object(mod, "is_configured", return_value=True), \
                mock.patch.object(mod, "get_upcoming_events",
                                  side_effect=lambda top_n, when:
                                  seen.append(when) or []):
            out = mod.action_calendar_today("")
            mod.action_calendar_today("today")
        self.assertEqual(seen, ["tomorrow", "today"])
        self.assertEqual(out, "Nothing on the calendar for tomorrow, sir.")


class RainLaterTests(_wx._Base):
    _NOW = _wx._NOW              # 2:00 PM

    def _ask(self, utterance, arg="", probs=None):
        mod, actions = self._load(utterance)
        temps = [20] * 14
        hourly = _wx._hours(temps, probs or [5] * 14)
        with _wx._frozen_now(mod, self._NOW), \
                mock.patch.object(mod, "_resolve_location",
                                  return_value=(40.0, -75.0)), \
                mock.patch.object(mod, "_fetch_hourly_forecast",
                                  return_value=hourly), \
                mock.patch.object(mod, "_current_briefing",
                                  return_value="CURRENT") as cur:
            out = actions["weather_briefing"](arg)
        cur.assert_not_called()
        return out

    def test_later_is_its_own_window(self):
        mod, _ = self._load()
        for t in ("is it gonna rain later", "this afternoon",
                  "the rest of the day", "later today"):
            with self.subTest(t=t):
                self.assertEqual(mod._resolve_when(t, _wx._TODAY),
                                 ("later", None))

    def test_later_this_week_is_not_later_today(self):
        mod, _ = self._load()
        for t in ("is it gonna rain later this week",
                  "what's the weather later in the week",
                  "later next week"):
            with self.subTest(t=t):
                self.assertNotEqual(mod._resolve_when(t, _wx._TODAY),
                                    ("later", None))

    def test_live_is_it_gonna_rain_later_answers_yes_or_no(self):
        out = self._ask("is it gonna rain later")
        self.assertEqual(out, "No, sir — only a 5% chance of rain for the "
                              "rest of today.")
        # Rain at 5 PM today: yes.
        probs = [5, 5, 5, 70] + [5] * 10
        out = self._ask("is it gonna rain later", probs=probs)
        self.assertEqual(out, "Yes, sir — a 70% chance of rain around 5 PM "
                              "for the rest of today.")

    def test_rain_after_midnight_is_not_later_today(self):
        probs = [5] * 11 + [90, 90, 90]      # 1 AM onward
        out = self._ask("is it gonna rain later", probs=probs)
        self.assertTrue(out.startswith("No, sir"), out)

    def test_his_later_beats_a_bare_today_from_the_model(self):
        out = self._ask("is it gonna rain later", arg="today")
        self.assertIn("for the rest of today", out)

    def test_whats_the_weather_later(self):
        out = self._ask("what's the weather like later")
        self.assertTrue(out.startswith("Later today, sir:"), out)
        self.assertTrue(out.endswith("No rain expected, a 5% chance."), out)


if __name__ == "__main__":
    unittest.main()
