"""Alarm cancel by a bare hour, a grounded "all", and alarms made from a
reminder (v3.0.36, live 2026-12-11).

  * "cancel the 6 am alarm" / "cancel the 6 o'clock alarm" reached
    cancel_alarm as "at 6": not read as a time, "Which alarm, sir?".
  * "cancel the trash alarm" reached it as "9": "There is no alarm #9" while
    an alarm AT 9 PM was set.
  * "cancel an alarm" (singular) reached it as "all", which would have wiped
    his wake-up alarm.
  * Owner 16:29: an alarm made from a REMINDER rings at most ~5 minutes, then
    stops for good (no retry round); a wake-up alarm keeps its ten minutes
    and its retries. The kind is saved in alarms.json (old rows = alarm).

Drives the skill's private copy with the faked machine of test_alarm (no
sound, no volume, no input reads).
"""
from __future__ import annotations

import json
import os
import time
import unittest
from datetime import datetime, timedelta
from unittest import mock

from tests.skills import test_alarm as _base


def setUpModule() -> None:
    _base.setUpModule()


def tearDownModule() -> None:
    _base.tearDownModule()


def _next_at(hour: int, minute: int = 0) -> float:
    now = datetime.now()
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if at <= now:
        at += timedelta(days=1)
    return at.timestamp()


class _Case(_base._AlarmCase):
    def _add(self, hour, label="", minute=0, source="alarm"):
        at = _next_at(hour, minute)
        return self.mod._arm(at - time.time(), label, at=at, source=source)

    def _said(self, words):
        return mock.patch.object(self.mod, "_said_now", return_value=words)

    def _ids(self):
        return sorted(r["id"] for r in self.mod._snapshot())


class BareHourCancelTests(_Case):
    def test_at_6_is_the_6_am_alarm(self):
        six = self._add(6)
        nine = self._add(21, "trash")
        out = self._quiet(self.actions["cancel_alarm"], "at 6")
        self.assertIn("Cancelled the 6:00 AM", out)
        self.assertEqual(self._ids(), [nine])
        self.assertNotIn(six, self._ids())

    def test_for_9_and_the_9_one(self):
        for arg in ("for 9", "the 9 one", "at 9 tonight"):
            with self.subTest(arg=arg):
                self._add(21, "trash")
                out = self._quiet(self.actions["cancel_alarm"], arg)
                self.assertIn("Cancelled the 9:00 PM", out)
                self.assertEqual(self._ids(), [])

    def test_a_bare_number_that_is_no_id_but_an_alarm_hour(self):
        self._add(21, "trash")                       # alarm #1 at 9 PM
        out = self._quiet(self.actions["cancel_alarm"], "9")
        self.assertIn("Cancelled the 9:00 PM", out)
        self.assertEqual(self._ids(), [])

    def test_a_bare_number_that_is_a_live_id_stays_an_id(self):
        first = self._add(21, "trash")
        self._add(1, "late")
        out = self._quiet(self.actions["cancel_alarm"], str(first))
        self.assertIn("9:00 PM", out)

    def test_a_bare_number_matching_nothing_is_still_no_such_alarm(self):
        self._add(21, "trash")
        out = self._quiet(self.actions["cancel_alarm"], "7")
        self.assertEqual(out, "There is no alarm #7, sir.")
        self.assertEqual(len(self._ids()), 1)

    def test_a_spoken_three_digit_clock_is_a_time_not_an_id(self):
        # Review 2026-12-11: "730" fits the id pattern too, and was answered
        # "There is no alarm #730" with both alarms left set. set_alarm
        # reads "422" as 4:22, so the brain sends that form to cancel too.
        for arg, hour, minute, said in (("730", 7, 30, "7:30 AM"),
                                        ("422", 16, 22, "4:22 PM")):
            with self.subTest(arg=arg):
                hit = self._add(hour, minute=minute)
                other = self._add(21)
                out = self._quiet(self.actions["cancel_alarm"], arg)
                self.assertIn(f"Cancelled the {said}", out)
                self.assertNotIn(hit, self._ids())
                self.assertIn(other, self._ids())
                self._quiet(self.actions["cancel_alarm"], str(other))
                self.assertEqual(self._ids(), [])

    def test_an_hour_with_no_alarm_on_the_hour_takes_the_one_in_it(self):
        self._add(6, minute=15)
        out = self._quiet(self.actions["cancel_alarm"], "at 6")
        self.assertIn("Cancelled the 6:15 AM", out)

    def test_unknown_words_ask_which_and_name_the_alarms(self):
        self._add(6)
        self._add(21, "trash")
        out = self._quiet(self.actions["cancel_alarm"], "the purple one")
        self.assertTrue(out.startswith("Which alarm, sir?"), out)
        self.assertIn("6:00 AM", out)
        self.assertIn("for trash", out)
        self.assertEqual(len(self._ids()), 2)


class GroundedAllTests(_Case):
    def test_all_he_did_not_say_cancels_nothing_and_asks_which(self):
        self._add(6, "wake up")
        self._add(21, "trash")
        with self._said("cancel an alarm"):
            out = self._quiet(self.actions["cancel_alarm"], "all")
        self.assertTrue(out.startswith("Which alarm, sir?"), out)
        self.assertEqual(len(self._ids()), 2)

    def test_all_he_said_cancels_every_one(self):
        self._add(6)
        self._add(21)
        for words in ("cancel all my alarms", "cancel both alarms",
                      "get rid of every alarm"):
            with self.subTest(words=words):
                self._add(7)
                with self._said(words):
                    out = self._quiet(self.actions["cancel_alarm"], "all")
                self.assertIn("Cancelled", out)
                self.assertEqual(self._ids(), [])

    def test_outside_an_owner_turn_all_is_all(self):
        self._add(6)
        self._add(21)
        with self._said(""):
            out = self._quiet(self.actions["cancel_alarm"], "all")
        self.assertIn("Cancelled 2 alarms", out)


class ReminderAlarmTests(_Case):
    def _saved_rows(self):
        with open(os.path.join(_base._DATA_TMPDIR, "alarms.json"),
                  encoding="utf-8") as f:
            return json.load(f)

    def test_a_remind_me_ask_is_saved_as_a_reminder(self):
        with self._said("remind me at 9 tonight to take the trash out"):
            out = self._quiet(self.actions["set_alarm"],
                              "at 9 tonight | take the trash out")
        self.assertIn("Alarm #", out)
        self.assertEqual(self._saved_rows()[0].get("source"), "reminder")
        self.assertEqual(self.mod.reminder_items(),
                         [self.mod.reminder_items()[0]])
        self.assertIn("take the trash out at 9:00 PM",
                      self.mod.reminder_items()[0])

    def test_a_wake_up_ask_is_an_alarm_and_old_rows_are_alarms(self):
        with self._said("wake me up at 6"):
            self._quiet(self.actions["set_alarm"], "at 6")
        self.assertNotIn("source", self._saved_rows()[0])
        self.assertEqual(self.mod.reminder_items(), [])

    def test_the_kind_survives_a_restart(self):
        with self._said("remind me at 9 tonight to take the trash out"):
            self._quiet(self.actions["set_alarm"],
                        "at 9 tonight | take the trash out")
        self._cancel_all()
        # An old row with no source is a wake-up alarm.
        rows = self._saved_rows() + [{"id": 9, "at": _next_at(6),
                                      "label": ""}]
        with open(os.path.join(_base._DATA_TMPDIR, "alarms.json"), "w",
                  encoding="utf-8") as f:
            json.dump(rows, f)
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 2)
        with self.mod._lock:
            kinds = sorted(a["source"] for a in self.mod._alarms.values())
        self.assertEqual(kinds, ["alarm", "reminder"])

    def test_a_reminder_rings_its_limit_then_stops_for_good(self):
        with mock.patch.object(self.mod, "REMINDER_MAX_RING_S", 0.3):
            self._quiet(self.mod.ring, 7, "take the trash out", None, 0,
                        None, "reminder")
        self.assertEqual(self.mod._snapshot(), [], "no retry round")
        self.assertIn("your reminder to take the trash out rang",
                      self.rig.said[-1])
        self.assertIn("stopped it", self.rig.said[-1])

    def test_a_wake_up_alarm_still_rings_again(self):
        with mock.patch.object(self.mod, "ALARM_MAX_RING_S", 0.3), \
                mock.patch.object(self.mod, "REMINDER_MAX_RING_S", 0.3):
            self._quiet(self.mod.ring, 7, "work")
        self.assertEqual(len(self.mod._snapshot()), 1)
        self.assertIn("ring again", self.rig.said[-1])


if __name__ == "__main__":
    unittest.main()
