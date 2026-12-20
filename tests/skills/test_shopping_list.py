"""Logic tests for skills/shopping_list.py: the shopping list and the
reminders that name no time. Every reply must say where the item went."""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated


class _Base(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.get("JARVIS_DATA_DIR")
        self._dir = tempfile.mkdtemp(prefix="jarvis_shoplist_test_")
        os.environ["JARVIS_DATA_DIR"] = self._dir
        self.queued = []
        self.mod, self.actions = load_skill_isolated(
            "shopping_list", actions={"queue_task": self._queue})

    def _queue(self, arg):
        self.queued.append(arg)
        return f"queued: {arg}"

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("JARVIS_DATA_DIR", None)
        else:
            os.environ["JARVIS_DATA_DIR"] = self._saved
        shutil.rmtree(self._dir, ignore_errors=True)


class RegistrationTests(_Base):
    def test_actions_and_speak_set(self):
        for name in ("add_reminder", "add_shopping_item", "show_shopping_list",
                     "remove_shopping_item", "clear_shopping_list"):
            self.assertIn(name, self.actions)
            self.assertIn(name, self.mod.SPEAK_VERBATIM_ACTIONS)


class AddAndReadTests(_Base):
    def test_add_says_where_it_went(self):
        out = self.actions["add_shopping_item"]("milk, eggs")
        self.assertEqual(out, "Added milk and eggs to your shopping list, sir.")
        self.assertEqual(
            self.actions["show_shopping_list"](""),
            "Your shopping list has 2 items, sir: milk and eggs.")

    def test_empty_list(self):
        self.assertEqual(self.actions["show_shopping_list"](""),
                         "Your shopping list is empty, sir.")

    def test_one_item_grammar(self):
        self.actions["add_shopping_item"]("milk")
        self.assertEqual(self.actions["show_shopping_list"](""),
                         "Your shopping list has 1 item, sir: milk.")

    def test_duplicate_is_reported_not_added_twice(self):
        self.actions["add_shopping_item"]("milk")
        out = self.actions["add_shopping_item"]("Milk")
        self.assertEqual(out, "Milk is already on your shopping list, sir.")
        out = self.actions["add_shopping_item"]("milk, bread")
        self.assertEqual(
            out, "Added bread to your shopping list, sir. Milk was already "
                 "there.")

    def test_blank_add_asks(self):
        self.assertIn("What should I add", self.actions["add_shopping_item"](""))

    def test_failed_save_is_not_reported_as_success(self):
        with mock.patch("core.untimed_reminders._save",
                        side_effect=OSError("disk full")):
            out = self.actions["add_shopping_item"]("milk")
        self.assertIn("nothing was added", out)
        self.assertNotIn("Added", out)


class RemoveAndClearTests(_Base):
    def setUp(self):
        super().setUp()
        self.actions["add_shopping_item"]("whole milk, oat milk, eggs")

    def test_remove_one(self):
        self.assertEqual(self.actions["remove_shopping_item"]("eggs"),
                         "Took eggs off your shopping list, sir.")
        self.assertNotIn("eggs", self.actions["show_shopping_list"](""))

    def test_ambiguous_remove_asks_and_keeps_both(self):
        out = self.actions["remove_shopping_item"]("milk")
        self.assertIn("More than one item matches", out)
        self.assertIn("whole milk", out)
        self.assertIn("3 items", self.actions["show_shopping_list"](""))

    def test_remove_missing(self):
        self.assertIn("I don't see 'caviar'",
                      self.actions["remove_shopping_item"]("caviar"))

    def test_remove_everything_clears(self):
        out = self.actions["remove_shopping_item"]("everything")
        self.assertIn("Cleared your shopping list", out)
        self.assertEqual(self.actions["show_shopping_list"](""),
                         "Your shopping list is empty, sir.")

    def test_clear(self):
        self.assertEqual(self.actions["clear_shopping_list"](""),
                         "Cleared your shopping list, sir - 3 items removed.")
        self.assertEqual(self.actions["clear_shopping_list"](""),
                         "Your shopping list was already empty, sir.")


class AddReminderTests(_Base):
    """No-time reminders go to their OWN reminders list - never to the
    developer queue (queue_task / jarvis_todo.md), which the overnight
    upgrade pipeline reads as coding tasks."""

    def _reminders(self):
        from core import untimed_reminders as ur
        return [i["text"] for i in ur.load_items(ur.REMINDERS_LIST)]

    def test_purchase_goes_to_the_shopping_list(self):
        out = self.actions["add_reminder"]("buy milk")
        self.assertEqual(out, "Added milk to your shopping list, sir.")
        self.assertEqual(self.queued, [])
        self.assertEqual(self._reminders(), [])

    def test_other_reminder_goes_to_the_reminders_list(self):
        out = self.actions["add_reminder"]("call the dentist")
        self.assertEqual(self._reminders(), ["call the dentist"])
        self.assertEqual(self.queued, [], "must never reach the dev queue")
        self.assertIn("reminders list", out)
        self.assertIn("call the dentist", out)
        self.assertIn("no time", out)

    def test_duplicate_reminder_says_so(self):
        self.actions["add_reminder"]("call the dentist")
        out = self.actions["add_reminder"]("call the dentist")
        self.assertIn("already on your reminders list", out)
        self.assertEqual(self._reminders(), ["call the dentist"])

    def test_save_failure_is_an_honest_failure(self):
        with mock.patch.object(self.mod._ur, "add_items",
                               side_effect=OSError("disk")):
            out = self.actions["add_reminder"]("call the dentist")
        self.assertIn("nothing was saved", out)

    def test_blank_asks(self):
        self.assertIn("What should I remind you",
                      self.actions["add_reminder"](""))

    def test_never_schedules_a_timer_or_queues_a_task(self):
        self.assertNotIn("set_timer", self.actions)
        self.actions["add_reminder"]("buy milk")
        self.actions["add_reminder"]("call mom")
        self.assertEqual(self.queued, [])
        self.assertEqual(self._reminders(), ["call mom"])


class RemindersListTests(_Base):
    def test_registered_and_spoken_verbatim(self):
        for name in ("show_reminders_list", "remove_reminder_item",
                     "clear_reminders_list"):
            self.assertIn(name, self.actions)
            self.assertIn(name, self.mod.SPEAK_VERBATIM_ACTIONS)

    def test_show_empty_then_full(self):
        self.assertEqual(self.actions["show_reminders_list"](),
                         "Your reminders list is empty, sir.")
        self.actions["add_reminder"]("call the dentist")
        self.actions["add_reminder"]("renew the registration")
        out = self.actions["show_reminders_list"]()
        self.assertIn("2 items", out)
        self.assertIn("call the dentist and renew the registration", out)

    def test_remove_one(self):
        self.actions["add_reminder"]("call the dentist")
        out = self.actions["remove_reminder_item"]("dentist")
        self.assertIn("off your reminders list", out)
        self.assertEqual(self.actions["show_reminders_list"](),
                         "Your reminders list is empty, sir.")

    def test_remove_missing_says_so(self):
        out = self.actions["remove_reminder_item"]("the dentist")
        self.assertIn("I don't see", out)

    def test_clear_keeps_a_backup_and_leaves_shopping_alone(self):
        self.actions["add_reminder"]("call the dentist")
        self.actions["add_shopping_item"]("eggs")
        out = self.actions["clear_reminders_list"]()
        self.assertIn("1 item removed", out)
        self.assertIn("eggs", self.actions["show_shopping_list"]())
        self.assertTrue(os.path.exists(
            os.path.join(self._dir, "reminders_list.json.bak")))


class _WithTimers(_Base):
    """Both skills in ONE actions dict, as the live loader registers them."""

    def setUp(self):
        super().setUp()
        from tests._skill_harness import no_background_threads
        self._no_threads = no_background_threads
        self.timer_mod, _ = load_skill_isolated("timer", actions=self.actions)
        self.timer_mod._timers.clear()
        self.timer_mod._next_id[0] = 1

    def _turn(self, said):
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = [said]
        return mock.patch.dict("sys.modules", {"bobert_companion": bc})

    def _reminders(self):
        from core import untimed_reminders as ur
        return [i["text"] for i in ur.load_items(ur.REMINDERS_LIST)]

    def _call(self, name, arg, said=""):
        import contextlib
        import io
        with self._turn(said), self._no_threads(), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.actions[name](arg)


class RemoveReminderTriesTimersTests(_WithTimers):
    """Live 2026-12-11: "cancel the laundry reminder" reached
    remove_reminder_item while the laundry reminder was a TIMER; nothing was
    cancelled and JARVIS said "Done, sir"."""

    def test_a_running_labelled_timer_is_cancelled_first(self):
        self._call("set_timer", "20 minutes | check the laundry",
                   "remind me in 20 minutes to check the laundry")
        out = self._call("remove_reminder_item", "check the laundry",
                         "cancel the laundry reminder")
        self.assertIn("cancelled timer #1", out)
        self.assertEqual(self.timer_mod._timers, {})

    def test_no_matching_timer_falls_through_to_the_list(self):
        self._call("set_timer", "10 minutes | tea", "tea timer ten minutes")
        self.actions["add_reminder"]("call the dentist")
        out = self._call("remove_reminder_item", "call the dentist")
        self.assertIn("off your reminders list", out)
        self.assertEqual(list(self.timer_mod._timers), [1])

    def test_neither_says_nothing_matched(self):
        out = self._call("remove_reminder_item", "check the laundry")
        self.assertIn("I don't see", out)

    def test_without_the_timer_skill_it_is_the_list_only(self):
        del self.actions["cancel_timer"]
        self.actions["add_reminder"]("check the laundry")
        out = self.actions["remove_reminder_item"]("check the laundry")
        self.assertIn("off your reminders list", out)

    def test_a_cancel_timer_without_by_label_is_a_no_op(self):
        self.actions["cancel_timer"] = lambda a="": "cancelled timer #1"
        out = self.actions["remove_reminder_item"]("check the laundry")
        self.assertIn("I don't see", out)

    def test_both_match_the_list_item_goes_first(self):
        # Review 2026-12-11: a list item and a timer sharing words - the
        # list item is what "take it off my reminders" means.
        self._call("set_timer", "30 minutes | call mom back",
                   "remind me in 30 minutes to call mom back")
        self.actions["add_reminder"]("call mom")
        out = self._call("remove_reminder_item", "call mom",
                         "take call mom off my reminders")
        self.assertIn("off your reminders list", out)
        self.assertEqual(list(self.timer_mod._timers), [1])
        self.assertEqual(self._reminders(), [])

    def test_both_match_and_he_says_timer_the_timer_goes(self):
        self._call("set_timer", "30 minutes | call mom back",
                   "remind me in 30 minutes to call mom back")
        self.actions["add_reminder"]("call mom back")
        out = self._call("remove_reminder_item", "call mom back",
                         "cancel the call mom back timer")
        self.assertIn("cancelled timer #1", out)
        self.assertEqual(self._reminders(), ["call mom back"])


class TimedReminderStaysATimerTests(_WithTimers):
    """Owner decision 2026-12-11: timed reminders stay as timers. A live turn
    "remind me in 20 minutes to check the laundry" became an untimed list
    item (the model dropped the time from add_reminder)."""

    def test_a_time_he_said_makes_a_labelled_timer(self):
        out = self._call("add_reminder", "check the laundry",
                         "remind me in 20 minutes to check the laundry")
        self.assertEqual(
            out, "Timer 1 set, sir - I'll remind you in 20 minutes: "
                 "check the laundry.")
        self.assertEqual(self._reminders(), [])
        (_t, msg, fire_at), = self.timer_mod._timers.values()
        self.assertEqual(msg, "check the laundry")

    def test_no_time_still_goes_on_the_list(self):
        self._call("add_reminder", "call the dentist",
                   "remind me to call the dentist")
        self.assertEqual(self._reminders(), ["call the dentist"])
        self.assertEqual(self.timer_mod._timers, {})

    def test_a_time_the_timer_cannot_take_stays_on_the_list(self):
        self._call("add_reminder", "renew the registration",
                   "remind me next month to renew the registration")
        self.assertEqual(self._reminders(), ["renew the registration"])
        self.assertEqual(self.timer_mod._timers, {})

    def test_no_owner_turn_changes_nothing(self):
        self.actions["add_reminder"]("check the laundry")
        self.assertEqual(self._reminders(), ["check the laundry"])
        self.assertEqual(self.timer_mod._timers, {})

    def test_set_timer_and_add_reminder_never_loop(self):
        # set_timer with no duration hands the task to add_reminder, which
        # sees the time he said and hands it back once - never again.
        out = self._call("set_timer", "later | check the laundry",
                         "remind me in 20 minutes to check the laundry")
        self.assertIn("Timer 1 set", out)
        self.assertEqual(len(self.timer_mod._timers), 1)
        self.assertEqual(self._reminders(), [])


if __name__ == "__main__":
    unittest.main()
