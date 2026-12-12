"""skills/alarm.py - a wake-up alarm that rings until someone answers it.

Live 2026-11-12 11:32-11:34 four asks for "an actual alarm that will wake me
up" each became set_timer: one spoken line, then silence.

Nothing real is reached: the tone, the volume, the input tick, the speaker
switch and the speech queue are the module's hooks, replaced here.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime
from unittest import mock

from tests._skill_harness import load_skill_isolated

_SAVED_DATA_DIR_ENV = None
_DATA_TMPDIR = None


def setUpModule() -> None:
    global _SAVED_DATA_DIR_ENV, _DATA_TMPDIR
    _SAVED_DATA_DIR_ENV = os.environ.get("JARVIS_DATA_DIR")
    _DATA_TMPDIR = tempfile.mkdtemp(prefix="jarvis_alarm_test_")
    os.environ["JARVIS_DATA_DIR"] = _DATA_TMPDIR


def tearDownModule() -> None:
    if _SAVED_DATA_DIR_ENV is None:
        os.environ.pop("JARVIS_DATA_DIR", None)
    else:
        os.environ["JARVIS_DATA_DIR"] = _SAVED_DATA_DIR_ENV
    if _DATA_TMPDIR:
        shutil.rmtree(_DATA_TMPDIR, ignore_errors=True)


class _Rig:
    """The machine, faked: what the alarm did to it, in order."""

    def __init__(self):
        self.events = []
        self.volume = (0.30, True)       # quiet and muted, as at night
        self.tick = 1000
        self.said = []

    def install(self, mod, case):
        # Set for good, never un-patched: the module is this test's private
        # copy, and a ring thread still on its way out after a FAILED test
        # used to find the real hooks back in place (the real volume write,
        # the real PlaySound).
        def patch(name, fn):
            setattr(mod, name, fn)

        patch("_sound_start", lambda path: self.events.append(("start", os.path.basename(path))))
        patch("_sound_stop", lambda: self.events.append(("stop",)))
        patch("_volume_read", lambda: self.volume)
        patch("_volume_write", self._write)
        patch("_input_tick", lambda: self.tick)
        patch("_to_speakers", lambda: self.events.append(("speakers",)))
        patch("_say", lambda message, key=None: self.said.append(message))
        # No running monolith unless a test gives one (_input_is_his reads
        # the presence helpers through it): a monolith another test module
        # imported must not decide whether a key stops this ring.
        self.bc = None
        patch("_monolith", lambda: self.bc)
        # Never the real PC-speaker beep, never real COM, no real waiting.
        patch("_beep", self._beep)
        patch("_com_enter", lambda: self.events.append(("com",)))
        patch("ALARM_TONE_RETRY_S", 0.0)

    def _beep(self):
        self.events.append(("beep",))
        time.sleep(0.01)

    def _write(self, level, muted):
        self.volume = (float(level), bool(muted))
        self.events.append(("volume", round(float(level), 2), bool(muted)))
        return True


class _AlarmCase(unittest.TestCase):
    def setUp(self):
        for name in ("alarms.json",):
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(_DATA_TMPDIR, name))
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod, self.actions = load_skill_isolated("alarm")
        self.rig = _Rig()
        self.rig.install(self.mod, self)
        self.addCleanup(self._cancel_all)

    def _cancel_all(self):
        self.mod._stop_ringing("test over")
        with self.mod._lock:
            rows = list(self.mod._alarms.values())
            self.mod._alarms.clear()
        for a in rows:
            a["timer"].cancel()

    def _quiet(self, fn, *a, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a, **kw)

    def _ring_in_thread(self, label=""):
        t = threading.Thread(target=lambda: self._quiet(self.mod.ring, 7, label),
                             daemon=True)
        self.addCleanup(t.join, 5.0)       # after _cancel_all has stopped it
        t.start()
        deadline = time.monotonic() + 5.0
        # Ringing AND the tone started (the first ring writes the tone file).
        while time.monotonic() < deadline and not (
                self.mod.is_ringing()
                and any(e[0] == "start" for e in self.rig.events)):
            time.sleep(0.01)
        self.assertTrue(self.mod.is_ringing())
        return t


class ParseTests(_AlarmCase):
    def test_clock_times_and_durations(self):
        p = self.mod._parse_when
        self.assertEqual(p("20 minutes"), 1200)
        self.assertEqual(p("in an hour"), 3600)
        for text in ("7:00 am", "at 6:30 pm", "07:15"):
            with self.subTest(text=text):
                secs = p(text)
                self.assertIsNotNone(secs)
                self.assertTrue(0 < secs <= 86400)

    def test_a_bare_hour_is_the_next_time_the_clock_reads_it(self):
        now = datetime(2026, 11, 12, 22, 30).timestamp()       # 10:30 PM
        with mock.patch.object(self.mod.time, "time", return_value=now):
            self.assertEqual(self.mod._parse_when("at 7"), int(8.5 * 3600))
            self.assertEqual(self.mod._parse_when("at 11"), 1800)

    def test_a_clock_time_as_speech_to_text_writes_it(self):
        # Live 2026-11-12 16:21:15: "alarm for 4:22" arrived as "422" and was
        # set 422 minutes ahead (11:23 PM) instead of one minute ahead.
        now = datetime(2026, 11, 12, 16, 21).timestamp()        # 4:21 PM
        p = self.mod._parse_when
        with mock.patch.object(self.mod.time, "time", return_value=now):
            for text in ("422", "for 422", "4 22", "4:22", "4.22", "at 4 22",
                         "422 pm", "4 22 p.m."):
                with self.subTest(text=text):
                    self.assertEqual(p(text), 60)
            self.assertEqual(p("1030"), int(6.15 * 3600))        # 10:30 PM
            self.assertEqual(p("730"), int(3.15 * 3600))         # 7:30 PM
            self.assertEqual(p("7:30 am"), int(15.15 * 3600))
            self.assertEqual(p("0715"), int(14.9 * 3600))        # 24-hour
            self.assertEqual(p("1630"), 9 * 60)
            # One that has just passed is the next one, twelve hours on.
            self.assertEqual(p("4 20"), 12 * 3600 - 60)

    def test_the_half_of_the_day_in_words(self):
        # Live 2026-11-12 16:22:30: "5.30 in the morning".
        now = datetime(2026, 11, 12, 16, 21).timestamp()        # 4:21 PM
        p = self.mod._parse_when
        H = 3600
        with mock.patch.object(self.mod.time, "time", return_value=now):
            self.assertEqual(p("5.30 in the morning"), int(13.15 * H))
            self.assertEqual(p("530 tomorrow morning"), int(13.15 * H))
            self.assertEqual(p("7 in the morning"), int(14.65 * H))
            self.assertEqual(p("at 7 in the morning"), int(14.65 * H))
            self.assertEqual(p("6 in the evening"), int(1.65 * H))
            self.assertEqual(p("9 tonight"), int(4.65 * H))
            self.assertEqual(p("9:15 tonight"), int(4.9 * H))
            self.assertEqual(p("2 at night"), int(9.65 * H))
            self.assertEqual(p("12 tonight"), int(7.65 * H))
            self.assertEqual(p("midnight"), int(7.65 * H))
            self.assertEqual(p("noon"), int(19.65 * H))
            # Still durations.
            self.assertEqual(p("in 20 minutes tonight"), 1200)
            self.assertEqual(p("in 5 tonight"), 300)

    def test_times_said_in_words(self):
        now = datetime(2026, 11, 12, 16, 21).timestamp()        # Thu 4:21 PM
        p = self.mod._parse_when
        with mock.patch.object(self.mod.time, "time", return_value=now):
            for said, same_as in (
                    # They were minutes ("seven am" = 7 minutes) or nothing.
                    ("seven am", "7 am"), ("eleven pm", "11 pm"),
                    ("seven thirty", "7:30"), ("six thirty in the morning", "6:30 am"),
                    ("seven fifteen", "7:15"), ("five forty-five", "5:45"),
                    ("seven oh five", "7:05"), ("six-thirty", "6:30"),
                    ("half past six", "6:30"), ("half past 6 in the morning", "6:30 am"),
                    ("quarter to seven", "6:45"), ("a quarter after six", "6:15"),
                    ("ten to seven", "6:50"), ("20 minutes before 7", "6:40"),
                    ("at seven", "at 7"), ("six o'clock", "at 6"), ("7 o'clock", "at 7"),
                    ("7ish", "at 7"), ("around 7", "at 7"), ("by 7", "at 7"),
                    ("6 in the am", "6 am"), ("6 every morning", "6 am"),
                    ("morning alarm at 6", "6 am"), ("at one", "at 1"),
                    ("one o'clock", "at 1"), ("7:00:00 AM", "7 am"),
                    ("2026-11-13 07:00", "07:00"), ("7 oh 5 am", "7:05 am")):
                with self.subTest(said=said):
                    self.assertIsNotNone(p(same_as))
                    self.assertEqual(p(said), p(same_as))

    def test_lengths_of_time_keep_every_part(self):
        p = self.mod._parse_when
        for said, secs in (
                ("7 and a half hours", 27000), ("twenty five minutes", 1500),
                ("forty-five minutes", 2700), ("1 hour 30", 5400),
                ("8 hours 15", 29700), ("in a couple of hours", 7200),
                ("for 10 more minutes", 600), ("for 2 and a half hours", 9000),
                ("for 10 m", 600), ("for 8 h", 28800), ("five to ten minutes", 600),
                ("in ten", 600), ("one minute", 60), ("three minutes", 180),
                ("in one hour", 3600), ("in 20 minutes to take pills", 1200),
                ("in 1 hour after lunch", 3600)):
            with self.subTest(said=said):
                self.assertEqual(p(said), secs)

    def test_tomorrow_is_never_later_today(self):
        H = 3600
        p = self.mod._parse_when
        for hh, mm, said, want in (
                (16, 21, "tomorrow at 5 pm", 24 * H + 39 * 60),
                (16, 21, "tomorrow at 4:30 pm", 24 * H + 9 * 60),
                (16, 21, "at 7 tomorrow", int(14.65 * H)),
                (16, 21, "7 tomorrow", int(14.65 * H)),
                (16, 21, "8 pm tomorrow", int(27.65 * H)),
                (16, 21, "tomorrow at noon", int(19.65 * H)),
                (6, 10, "7 am tomorrow", 24 * H + 50 * 60),
                (6, 10, "tomorrow morning at 7", 24 * H + 50 * 60),
                # Before 4 AM "tomorrow" is the morning that is coming.
                (1, 0, "7 am tomorrow", 6 * H),
                # About something else: nothing moves.
                (6, 10, "wake me at 7 am, i have a test tomorrow", 50 * 60),
                (16, 21, "alarm at 9 tonight to remind me about the morning meeting",
                 int(4.65 * H))):
            now = datetime(2026, 11, 12, hh, mm).timestamp()
            with self.subTest(said=said, at=(hh, mm)), \
                    mock.patch.object(self.mod.time, "time", return_value=now):
                self.assertEqual(p(said), want)

    def test_the_first_time_in_the_ask_is_the_alarm(self):
        # v3.0.19 let a later number win: "7 am for the 9 30 lecture" rang
        # at 9:30 PM.
        now = datetime(2026, 11, 12, 16, 21).timestamp()
        p = self.mod._parse_when
        with mock.patch.object(self.mod.time, "time", return_value=now):
            seven_am, six_am = p("7 am"), p("6 am")
            for said, want in (
                    ("7 am for the 9 30 lecture", seven_am),
                    ("set an alarm for 7 am, i have a meeting at 9:30", seven_am),
                    ("i have a class at 9, wake me at 7 in the morning", seven_am),
                    ("wake me at 6 in the morning because i have class at 8 am", six_am),
                    ("i've got a 9 am class so wake me at 7 30", p("7:30")),
                    # A length of time said first is that length of time.
                    ("alarm in 30 minutes, my 9 am class", 1800),
                    ("wake me in 20 minutes for my 9 am class", 1200),
                    ("jarvis setting an alarm for 422. that's really good.", 60)):
                with self.subTest(said=said):
                    self.assertEqual(p(said), want)

    def test_words_about_other_things_do_not_move_the_alarm(self):
        H = 3600
        p = self.mod._parse_when
        for hh, mm, said, want in (
                # "tomorrow" / "tonight" in another clause moved it a day or
                # half a day.
                (16, 21, "wake me at 7 pm, i have a class tomorrow at 9 am", int(2.65 * H)),
                (16, 21, "alarm for 6 pm, meeting tomorrow at 8", int(1.65 * H)),
                (6, 10, "wake me at 7 am, i have class tomorrow at 9", 50 * 60),
                (23, 30, "wake me up at 6 i have a game tonight", int(6.5 * H)),
                # A time in the talk before the ask.
                (16, 21, "i have class at 9. set one for 7:30 am", int(15.15 * H)),
                (16, 21, "i have a meeting at 9 set it for 7 am", int(14.65 * H)),
                (16, 21, "class is at 9, make it 7 am", int(14.65 * H)),
                (16, 21, "meeting at 2 pm. alarm 7 am", int(14.65 * H)),
                # A length of time first, with or without "in".
                (16, 21, "20 minutes, i have class at 9", 1200),
                (16, 21, "20 minutes for my two o'clock", 1200),
                (16, 21, "wake me 20 minutes before my 8 am class", int(15.65 * H) - 1200),
                (16, 21, "wake me an hour before my 9 am class", int(15.65 * H)),
                # "tomorrow" with a comma or "about" before the time.
                (16, 21, "tomorrow, 5 pm", 24 * H + 39 * 60),
                (16, 21, "tomorrow at about 5 pm", 24 * H + 39 * 60),
                (16, 21, "tomorrow at 12", int(19.65 * H)),
                (16, 21, "early tomorrow at 5", int(12.65 * H)),
                (16, 21, "7 in the a.m.", int(14.65 * H)),
                (6, 10, "set an alarm for 6 30 a.m. tomorrow", 24 * H + 20 * 60),
                (16, 21, "good morning, set an alarm for 2 30", int(10.15 * H)),
                (16, 21, "0700 hours", int(14.65 * H))):
            now = datetime(2026, 11, 12, hh, mm).timestamp()
            with self.subTest(said=said, at=(hh, mm)), \
                    mock.patch.object(self.mod.time, "time", return_value=now):
                self.assertEqual(p(said), want)

    def test_tomorrow_keeps_the_hour_on_a_daylight_saving_night(self):
        for y, mo, d in ((2027, 3, 13), (2026, 10, 31), (2026, 11, 12)):
            now = datetime(y, mo, d, 6, 10).timestamp()
            with self.subTest(day=(y, mo, d)), \
                    mock.patch.object(self.mod.time, "time", return_value=now):
                secs = self.mod._parse_when("7 am tomorrow")
            ring = datetime.fromtimestamp(now + secs)
            self.assertEqual((ring.hour, ring.minute), (7, 0))
            self.assertEqual((ring.date() - datetime(y, mo, d).date()).days, 1)

    def test_number_words_in_lengths_of_time(self):
        p = self.mod._parse_when
        for said, secs in (("twenty one minutes", 1260), ("thirty-one minutes", 1860),
                           ("sixty five minutes", 3900), ("ninety minutes", 5400),
                           ("seventy minutes", 4200), ("one and a half hours", 5400),
                           ("quarter of an hour", 900),
                           ("three quarters of an hour", 2700)):
            with self.subTest(said=said):
                self.assertEqual(p(said), secs)

    def test_a_label_is_never_read_as_the_time(self):
        now = datetime(2026, 11, 12, 16, 21).timestamp()
        with mock.patch.object(self.mod.time, "time", return_value=now):
            sp = self.mod._split_args
            self.assertEqual(sp("7 am | take 2 pills"), (52740, "take 2 pills"))
            self.assertEqual(sp("6:30 am | 5k run at 8"), (50940, "5k run at 8"))
            self.assertEqual(sp("gym | 6:30"), (7740, "gym"))
            self.assertEqual(sp("| gym"), (None, "gym"))
            # The swap is for a label half that is nothing but a time.
            self.assertEqual(sp("lunch | take 2 pills"), (None, "take 2 pills"))
            self.assertEqual(sp("tomorrow | gym at 7"), (None, "gym at 7"))
            self.assertEqual(sp("gym | at 6 30 in the morning"), (50940, "gym"))

    def test_a_number_with_a_unit_or_after_in_stays_a_duration(self):
        p = self.mod._parse_when
        self.assertEqual(p("100 seconds"), 100)
        self.assertEqual(p("120 minutes"), 7200)
        self.assertEqual(p("in 422"), 422 * 60)
        self.assertEqual(p("1 hour 30 minutes"), 5400)
        self.assertEqual(p("45"), 45 * 60)
        self.assertEqual(p("90m"), 5400)

    def test_no_time_is_none_and_sets_nothing(self):
        self.assertIsNone(self.mod._parse_when("when I get tired"))
        out = self.actions["set_alarm"]("loud please")
        self.assertIn("What time should it ring", out)
        # No failure word: the line is spoken as written, not reworded.
        for word in ("couldn't", "can't", "unable", "failed", "sorry"):
            self.assertNotIn(word, out.lower())
        self.assertEqual(self.mod._snapshot(), [])


class SetListCancelTests(_AlarmCase):
    def test_set_alarm_arms_saves_and_says_when(self):
        out = self.actions["set_alarm"]("20 minutes")
        self.assertIn("Alarm #1 set", out)
        self.assertIn("20 minutes from now", out)
        rows = self.mod._snapshot()
        self.assertEqual(len(rows), 1)
        with open(os.path.join(_DATA_TMPDIR, "alarms.json"), encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved[0]["id"], 1)
        self.assertAlmostEqual(saved[0]["at"], time.time() + 1200, delta=5)
        self.assertIn("One alarm", self.actions["list_alarms"](""))

    def test_the_same_ask_twice_is_one_alarm(self):
        self.actions["set_alarm"]("20 minutes | work")
        out = self.actions["set_alarm"]("20 minutes | work")
        self.assertIn("already set", out)
        self.assertEqual(len(self.mod._snapshot()), 1)
        self.assertIn("Alarm #", self.actions["set_alarm"]("20 minutes | gym"))

    def test_the_time_confirmed_is_the_time_asked(self):
        # Seconds-until was rounded down, so now + that landed in the minute
        # before: "7:00 am" was confirmed as "6:59 AM".
        for frac in (0.0, 0.4, 0.999):
            now = datetime(2026, 11, 12, 16, 21).timestamp() + frac
            with self.subTest(frac=frac), \
                    mock.patch.object(self.mod.time, "time", return_value=now):
                with mock.patch.object(self.mod, "_arm", return_value=1), \
                        mock.patch.object(self.mod, "_persist"):
                    self.assertIn("set for 4:22 PM,", self.actions["set_alarm"]("at 4:22"))
                    self.assertIn("set for 7:00 AM tomorrow,",
                                  self.actions["set_alarm"]("7:00 am"))
                    self.assertIn("set for 12:00 PM tomorrow,",
                                  self.actions["set_alarm"]("noon"))

    def test_the_hour_asked_on_a_daylight_saving_night(self):
        for y, mo, d in ((2027, 3, 13), (2027, 11, 6), (2026, 11, 12)):
            now = datetime(y, mo, d, 23, 0).timestamp()
            with self.subTest(day=(y, mo, d)), \
                    mock.patch.object(self.mod.time, "time", return_value=now):
                secs = self.mod._parse_when("7 am")
            self.assertEqual(datetime.fromtimestamp(now + secs).hour, 7)

    def test_cancel_by_clock_time_and_what_is_left(self):
        now = datetime(2026, 11, 12, 16, 21).timestamp()
        with mock.patch.object(self.mod.time, "time", return_value=now):
            self.actions["set_alarm"]("7 am")
            self.actions["set_alarm"]("9 am")
            self.actions["set_alarm"]("6:30 pm")
            # It used to read "7 am" as alarm #7.
            self.assertEqual(self.actions["cancel_alarm"]("the 8 am alarm"),
                             "There is no alarm at that time, sir.")
            self.assertEqual(self.actions["cancel_alarm"]("the 7 am alarm"),
                             "Cancelled the 7:00 AM tomorrow alarm, sir. "
                             "2 others are still set.")
            self.assertEqual(self.actions["cancel_alarm"]("6 30"),
                             "Cancelled the 6:30 PM alarm, sir. "
                             "The 9:00 AM tomorrow one is still set.")
            self.assertEqual(self.actions["cancel_alarm"]("#9"),
                             "There is no alarm #9, sir.")
            self.assertEqual(self.actions["cancel_alarm"]("2"),
                             "Cancelled the 9:00 AM tomorrow alarm, sir.")

    def test_cancel_never_guesses(self):
        now = datetime(2026, 11, 12, 16, 21).timestamp()
        with mock.patch.object(self.mod.time, "time", return_value=now):
            self.actions["set_alarm"]("6:30 am | gym")
            self.actions["set_alarm"]("7 am")
            self.actions["set_alarm"]("7 pm | all hands")
            cancel = self.actions["cancel_alarm"]
            # Odd words from the brain used to cancel the next one due, and
            # a label with "all" in it cancelled everything.
            for arg in ("the morning one", "banana", "the loud one"):
                with self.subTest(arg=arg):
                    # v3.0.36: the question names what is set.
                    out = cancel(arg)
                    self.assertTrue(out.startswith("Which alarm, sir? "), out)
                    self.assertTrue(out.endswith(
                        "Say its time or its number."), out)
            self.assertEqual(len(self.mod._snapshot()), 3)
            self.assertIn("Cancelled the 7:00 PM alarm", cancel("the all hands one"))
            self.assertEqual(len(self.mod._snapshot()), 2)
            self.actions["set_alarm"]("7 pm")
            # "7:00" with a 7 AM and a 7 PM set: the next one due, not both.
            self.assertIn("Cancelled the 7:00 PM alarm", cancel("7:00"))
            self.assertIn("Cancelled the 6:30 AM tomorrow alarm", cancel("gym"))
            self.assertIn("Cancelled the 7:00 AM tomorrow alarm", cancel("seven am"))
            self.assertEqual(self.mod._snapshot(), [])

    def test_cancel_by_time_or_number_reaches_the_one_ringing(self):
        at = datetime(2026, 11, 13, 7, 0).timestamp()
        for arg in ("7 am", "7"):
            t = threading.Thread(
                target=lambda: self._quiet(self.mod.ring, 7, "", at), daemon=True)
            t.start()
            self.addCleanup(t.join, 5.0)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not self.mod.is_ringing():
                time.sleep(0.01)
            with self.subTest(arg=arg):
                self.assertEqual(self.actions["cancel_alarm"](arg),
                                 "Alarm stopped, sir.")
            t.join(5.0)
            self.assertFalse(self.mod.is_ringing())

    def test_the_list_names_the_one_ringing(self):
        t = self._ring_in_thread()
        self.assertEqual(self.actions["list_alarms"](""),
                         "Alarm #7 is ringing now, sir. Nothing else is set.")
        self.mod._stop_ringing("voice")
        t.join(5.0)

    def test_a_day_that_cannot_be_set_is_said_not_guessed(self):
        for arg in ("7 am on saturday", "monday at 7 am", "in 2 days at 7 am",
                    "the day after tomorrow at 7 am"):
            with self.subTest(arg=arg):
                self.assertIsNone(self.mod._parse_when(arg))
                self.assertIn("only set an alarm for today or tomorrow",
                              self.actions["set_alarm"](arg))
        self.assertFalse(self.mod.asked_when_recently())
        self.assertIn("What time should it ring", self.actions["set_alarm"]("loud"))
        self.assertTrue(self.mod.asked_when_recently())
        self.actions["set_alarm"]("20 minutes")
        self.assertFalse(self.mod.asked_when_recently())

    def test_no_question_is_open_on_a_machine_that_just_booted(self):
        # CI red on v3.0.29: "never asked" was the stamp 0.0, and with the
        # machine up 5 s, "now - 0.0" sat inside ALARM_ASKED_WHEN_S, so the
        # next bare time he said would answer a question never asked.
        clock = [5.0]
        with mock.patch.object(self.mod, "time", types.SimpleNamespace(
                monotonic=lambda: clock[0], time=time.time, sleep=time.sleep)):
            self.assertFalse(self.mod.asked_when_recently())
            self.assertIn("What time should it ring",
                          self.actions["set_alarm"]("loud"))
            self.assertTrue(self.mod.asked_when_recently())
            clock[0] = 5.0 + self.mod.ALARM_ASKED_WHEN_S + 1.0
            self.assertFalse(self.mod.asked_when_recently())
            clock[0] = 6.0
            self.actions["set_alarm"]("20 minutes")
            self.assertFalse(self.mod.asked_when_recently())

    def test_cancel_both_is_all_and_cancel_while_ringing_is_the_one_ringing(self):
        self.actions["set_alarm"]("20 minutes")
        self.actions["set_alarm"]("40 minutes")
        self.assertEqual(self.actions["cancel_alarm"]("both of them"),
                         "Cancelled 2 alarms, sir.")
        self.actions["set_alarm"]("20 minutes")
        t = self._ring_in_thread()
        self.assertEqual(self.actions["cancel_alarm"](""), "Alarm stopped, sir.")
        t.join(5.0)
        self.assertEqual(len(self.mod._snapshot()), 1, "the pending one is kept")

    def test_cancel_alarm_drops_it_and_the_saved_copy(self):
        self.actions["set_alarm"]("20 minutes")
        self.assertIn("Cancelled", self.actions["cancel_alarm"](""))
        self.assertEqual(self.mod._snapshot(), [])
        with open(os.path.join(_DATA_TMPDIR, "alarms.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), [])
        self.assertEqual(self.actions["cancel_alarm"](""), "No alarms are set, sir.")


class RingTests(_AlarmCase):
    def test_it_rings_on_the_speakers_starting_quiet_until_stopped_then_restores(self):
        t = self._ring_in_thread()
        # COM first (the volume and the speaker switch are COM calls and a
        # timer thread has none), then the speakers, then the volume: the
        # START level, unmuted - not the cap, never 100 % (live 2026-11-16).
        self.assertEqual(self.rig.events[:2], [("com",), ("speakers",)])
        self.assertIn(("volume", self.mod.ALARM_VOLUME_START, False), self.rig.events)
        self.assertEqual(self.mod.ALARM_VOLUME_START, 0.15)
        self.assertEqual(self.mod.ALARM_VOLUME, 0.50)
        self.assertIn(("start", "alarm_tone.wav"), self.rig.events)
        self.assertNotIn(("stop",), self.rig.events, "still ringing")
        self.assertEqual(self.actions["stop_alarm"](""), "Alarm off, sir.")
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertEqual(self.rig.events[-2:], [("stop",), ("volume", 0.3, True)],
                         "the tone stops and his own volume and mute come back")

    def _ramp_fast(self):
        for name, value in (("ALARM_RAMP_S", 0.6), ("ALARM_RAMP_STEP_S", 0.05)):
            p = mock.patch.object(self.mod, name, value)
            p.start()
            self.addCleanup(p.stop)

    def _wait_volume(self, want, secs=5.0):
        deadline = time.monotonic() + secs
        while time.monotonic() < deadline and self.rig.volume != want:
            time.sleep(0.02)

    def test_it_rises_step_by_step_to_the_cap_and_no_higher(self):
        # Live 2026-11-16: "start at like 15 and work your way up to maybe 50".
        self._ramp_fast()
        t = self._ring_in_thread()
        self._wait_volume((self.mod.ALARM_VOLUME, False))
        time.sleep(0.3)                     # held at the cap, not past it
        self.assertEqual(self.rig.volume, (self.mod.ALARM_VOLUME, False))
        self.mod._stop_ringing("voice")
        t.join(5.0)
        levels = [e[1] for e in self.rig.events if e[0] == "volume"][:-1]
        self.assertEqual(levels[0], self.mod.ALARM_VOLUME_START)
        self.assertEqual(levels, sorted(levels), "it only ever goes up")
        self.assertLessEqual(max(levels), self.mod.ALARM_VOLUME)
        self.assertGreaterEqual(len(set(levels)), 3, levels)
        self.assertEqual(self.rig.events[-2:], [("stop",), ("volume", 0.3, True)])

    def test_a_louder_volume_of_his_own_is_capped_then_given_back(self):
        # The cap holds even over his own level: 100 % clipped the speakers.
        self.rig.volume = (0.95, False)
        self._ramp_fast()
        t = self._ring_in_thread()
        self._wait_volume((self.mod.ALARM_VOLUME, False))
        self.mod._stop_ringing("voice")
        t.join(5.0)
        levels = [e[1] for e in self.rig.events if e[0] == "volume"][:-1]
        self.assertLessEqual(max(levels), self.mod.ALARM_VOLUME)
        self.assertEqual(self.rig.events[-1], ("volume", 0.95, False))

    def test_the_ramp_levels(self):
        r = self.mod._ramp_level
        self.assertEqual(r(0.0), 0.15)
        self.assertAlmostEqual(r(self.mod.ALARM_RAMP_S / 2), 0.325, places=3)
        self.assertEqual(r(self.mod.ALARM_RAMP_S), 0.5)
        self.assertEqual(r(10 * self.mod.ALARM_RAMP_S), 0.5)
        self.assertEqual(r(-5.0), 0.15)

    def test_a_hung_volume_step_never_keeps_it_from_stopping(self):
        # Review of v3.0.23 (2026-11-16): each ramp step is an audio-service
        # call with no time limit. One that hangs must not hold up "stop" (the
        # ring loop is where "stop" is seen), and his level still comes back
        # once it returns.
        gate = threading.Event()
        self.addCleanup(gate.set)
        entered = threading.Event()

        def write(level, muted):
            if not muted and level > self.mod.ALARM_VOLUME_START and not gate.is_set():
                entered.set()
                gate.wait(10)
            return self.rig._write(level, muted)
        with mock.patch.object(self.mod, "_volume_write", write), \
                mock.patch.object(self.mod, "ALARM_RAMP_S", 0.6), \
                mock.patch.object(self.mod, "ALARM_RAMP_STEP_S", 0.05), \
                mock.patch.object(self.mod, "ALARM_PREP_MAX_S", 0.2):
            t = self._ring_in_thread()
            self.assertTrue(entered.wait(5.0), "a ramp step is in flight")
            self.assertEqual(self.actions["stop_alarm"](""), "Alarm off, sir.")
            t.join(5.0)
            self.assertFalse(t.is_alive(), "stop is not held up by the hung write")
            self.assertFalse(self.mod.is_ringing())
            self.assertIn(("stop",), self.rig.events)
            gate.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and self.rig.volume != (0.30, True):
                time.sleep(0.02)
        self.assertEqual(self.rig.volume, (0.30, True),
                         "his level comes back when the hung write returns")

    def test_a_key_or_the_mouse_stops_it_after_the_grace(self):
        with mock.patch.object(self.mod, "ALARM_INPUT_GRACE_S", 0.0):
            t = self._ring_in_thread()
            time.sleep(0.6)                 # the loop reads its baseline tick
            self.assertTrue(self.mod.is_ringing())
            self.rig.tick += 50
            t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertIn("Alarm off, sir.", self.rig.said)

    def test_it_gives_up_after_the_limit_and_says_so(self):
        with mock.patch.object(self.mod, "ALARM_MAX_RING_S", 0.3):
            t = self._ring_in_thread()
            t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertEqual(self.rig.events[-2:], [("stop",), ("volume", 0.3, True)])
        self.assertTrue(any("no answer" in s for s in self.rig.said), self.rig.said)

    def test_he_talks_over_the_tone_and_keeps_at_it(self):
        with mock.patch.object(self.mod, "ALARM_SAY_FIRST_S", 0.0),                 mock.patch.object(self.mod, "ALARM_SAY_EVERY_S", 0.3):
            t = self._ring_in_thread("class")
            deadline = time.monotonic() + 5.0
            while len(self.rig.said) < 3 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.mod._stop_ringing("voice")
            t.join(5.0)
        self.assertGreaterEqual(len(self.rig.said), 3, self.rig.said)
        self.assertIn("Time to wake up.", self.rig.said[0])
        self.assertIn("You set this for class.", self.rig.said[0])
        self.assertEqual(self.rig.said[1], "Sir, you need to wake up.")

    def test_no_wake_line_can_answer_its_own_alarm(self):
        # The mic hears the speakers: a line that read as "stop" or "snooze"
        # would end the alarm it belongs to.
        t = self._ring_in_thread()
        try:
            for n in range(3 * len(self.mod.WAKE_LINES)):
                line = self.mod.wake_line(n, 60.0 * n, "work")
                with self.subTest(line=line):
                    self.assertEqual(self.mod.ringing_command(line), "")
                    self.assertNotIn("{", line)
        finally:
            self.mod._stop_ringing("voice")
            t.join(5.0)

    def test_the_lines_cycle_without_repeating_the_clock_line(self):
        first = self.mod.wake_line(0, 2.0, now=datetime(2026, 11, 13, 7, 0).timestamp())
        self.assertEqual(first, "Sir, it is 7:00 AM. Time to wake up.")
        n = len(self.mod.WAKE_LINES)
        self.assertEqual(self.mod.wake_line(n, 200.0), self.mod.wake_line(1, 20.0))
        self.assertIn("4 minutes", self.mod.wake_line(5, 240.0))

    def test_snooze_stops_it_and_arms_another(self):
        t = self._ring_in_thread("work")
        out = self.actions["snooze_alarm"]("")
        t.join(5.0)
        self.assertIn(f"{self.mod.ALARM_SNOOZE_MIN} minutes", out)
        rows = self.mod._snapshot()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "work")
        self.assertAlmostEqual(rows[0]["at"],
                               time.time() + self.mod.ALARM_SNOOZE_MIN * 60, delta=5)

    def test_a_tone_that_will_not_play_rings_with_beeps(self):
        # It used to be one spoken sentence at normal volume, then nothing.
        def boom(path):
            raise OSError("no audio device")
        with mock.patch.object(self.mod, "_sound_start", boom):
            t = threading.Thread(target=lambda: self._quiet(self.mod.ring, 3, ""),
                                 daemon=True)
            t.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and \
                    self.rig.events.count(("beep",)) < 2:
                time.sleep(0.02)
            self.assertTrue(self.mod.is_ringing())
            self.assertGreaterEqual(self.rig.events.count(("beep",)), 2)
            self.assertFalse(self.rig.volume[1], "unmuted while it beeps")
            self.assertGreaterEqual(self.rig.volume[0], self.mod.ALARM_VOLUME_START)
            self.mod._stop_ringing("voice")
            t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertEqual(self.rig.volume, (0.30, True))
        self.assertFalse(any("could not ring" in s for s in self.rig.said))

    def test_no_tone_and_no_beep_keeps_talking_and_tries_the_tone_again(self):
        # It ended after one spoken line, with the alarm gone for good.
        calls = []

        def tone(path):
            calls.append(path)
            if len(calls) < 3:
                raise OSError("no audio device")
            self.rig.events.append(("start", os.path.basename(path)))

        def boom(*a):
            raise OSError("no audio device")
        with mock.patch.object(self.mod, "_sound_start", tone), \
                mock.patch.object(self.mod, "_beep", boom), \
                mock.patch.object(self.mod, "ALARM_TONE_AGAIN_S", 0.3), \
                mock.patch.object(self.mod, "ALARM_SAY_FIRST_S", 0.0):
            t = threading.Thread(target=lambda: self._quiet(self.mod.ring, 3, ""),
                                 daemon=True)
            t.start()
            self.addCleanup(t.join, 5.0)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not any(
                    e[0] == "start" for e in self.rig.events):
                time.sleep(0.02)
            self.assertTrue(self.mod.is_ringing())
            self.assertIn(("start", "alarm_tone.wav"), self.rig.events)
            self.assertTrue(self.rig.said, "he is still being spoken to")
            self.mod._stop_ringing("voice")
            t.join(5.0)
        self.assertEqual(self.rig.volume, (0.30, True))
        self.assertFalse(any("could not ring" in s for s in self.rig.said))

    def test_a_ring_that_breaks_is_tried_again_not_dropped(self):
        def boom():
            raise RuntimeError("input read broke")
        with mock.patch.object(self.mod, "_input_tick", boom):
            self._quiet(self.mod.ring, 3, "work", 123.0)
            with self.mod._lock:
                rows = [(a["label"], a["at"], a["tries"])
                        for a in self.mod._alarms.values()]
            self.assertEqual(rows, [("work", 123.0, 1)])
            self.assertEqual(self.rig.said, [])
            self.assertEqual(self.rig.volume, (0.30, True))
            self._cancel_all()
            self._quiet(self.mod.ring, 4, "work", 123.0, self.mod.ALARM_MAX_RETRIES)
        self.assertEqual(self.mod._snapshot(), [])
        self.assertTrue(any("could not ring" in s for s in self.rig.said))

    def test_a_volume_write_that_fails_is_tried_again(self):
        writes = []

        def write(level, muted):
            writes.append(level)
            if len(writes) < 3:
                return False
            return self.rig._write(level, muted)
        with mock.patch.object(self.mod, "_volume_write", write), \
                mock.patch.object(self.mod, "ALARM_VOLUME_RETRY_S", 0.2), \
                mock.patch.object(self.mod, "ALARM_RAMP_S", 0.4), \
                mock.patch.object(self.mod, "ALARM_RAMP_STEP_S", 0.05):
            t = self._ring_in_thread()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and \
                    self.rig.volume != (self.mod.ALARM_VOLUME, False):
                time.sleep(0.02)
            self.assertEqual(self.rig.volume, (self.mod.ALARM_VOLUME, False))
            self.mod._stop_ringing("voice")
            t.join(5.0)

    def test_a_hung_speaker_switch_does_not_keep_it_silent(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        with mock.patch.object(self.mod, "_to_speakers", lambda: gate.wait(30)), \
                mock.patch.object(self.mod, "ALARM_PREP_MAX_S", 0.2):
            t = self._ring_in_thread()
            self.assertIn(("start", "alarm_tone.wav"), self.rig.events)
            self.mod._stop_ringing("voice")
            t.join(5.0)
        self.assertFalse(self.mod.is_ringing())

    def test_a_ring_that_never_ended_does_not_block_the_next_alarm(self):
        dead = {"id": 1, "label": "", "at": None, "stop": threading.Event(),
                "why": "", "since": time.monotonic() - self.mod.ALARM_MAX_RING_S - 300}
        self.mod._ringing[0] = dead
        t = self._ring_in_thread()
        self.assertIn(("start", "alarm_tone.wav"), self.rig.events)
        self.assertTrue(dead["stop"].is_set())
        self.mod._stop_ringing("voice")
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())

    def test_the_volume_is_raised_even_when_it_cannot_be_read(self):
        with mock.patch.object(self.mod, "_volume_read", lambda: None):
            t = self._ring_in_thread()
            self.assertIn(("volume", self.mod.ALARM_VOLUME_START, False), self.rig.events)
            n = len(self.rig.events)
            self.mod._stop_ringing("voice")
            t.join(5.0)
        self.assertNotIn("volume", [e[0] for e in self.rig.events[n:]],
                         "an unknown level is not 'restored'")

    def test_no_answer_rings_again_later_then_gives_up_for_good(self):
        with mock.patch.object(self.mod, "ALARM_MAX_RING_S", 0.3):
            self._quiet(self.mod.ring, 7, "work")
            rows = self.mod._snapshot()
            self.assertEqual([r["label"] for r in rows], ["work"])
            self.assertAlmostEqual(rows[0]["at"],
                                   time.time() + self.mod.ALARM_RETRY_GAP_S, delta=5)
            with self.mod._lock:
                self.assertEqual([a["tries"] for a in self.mod._alarms.values()], [1])
            self.assertIn("ring again", self.rig.said[-1])
            self._cancel_all()
            self._quiet(self.mod.ring, 8, "work", None, self.mod.ALARM_MAX_RETRIES)
        self.assertEqual(self.mod._snapshot(), [])
        self.assertIn("I have stopped it", self.rig.said[-1])

    def test_one_that_comes_due_during_a_ring_is_not_lost(self):
        now = time.time()
        t = threading.Thread(
            target=lambda: self._quiet(self.mod.ring, 1, "first", now), daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not self.mod.is_ringing():
            time.sleep(0.01)
        # A backup five minutes later: kept, tried again shortly.
        self._quiet(self.mod.ring, 2, "backup", now + 300)
        rows = self.mod._snapshot()
        self.assertEqual([(r["label"], r["at"]) for r in rows], [("backup", now + 300)])
        # The same row fired twice (same label, same moment): one alarm.
        self._quiet(self.mod.ring, 3, "first", now)
        self.assertEqual(len(self.mod._snapshot()), 1)
        # A backup one minute later with the same (empty) label is NOT a
        # duplicate: it was dropped inside a 90 s window.
        self._quiet(self.mod.ring, 4, "first", now + 61)
        self.assertEqual(len(self.mod._snapshot()), 2)
        self.assertEqual(self.rig.events.count(("start", "alarm_tone.wav")), 1)
        self.mod._stop_ringing("voice")
        t.join(5.0)

    def test_the_one_ringing_stays_saved_until_it_is_answered(self):
        # A crash or a restart mid-ring used to lose it: the file was already
        # empty.
        path = os.path.join(_DATA_TMPDIR, "alarms.json")
        at = time.time()
        t = threading.Thread(
            target=lambda: self._quiet(self.mod.ring, 5, "work", at), daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not any(
                e[0] == "start" for e in self.rig.events):
            time.sleep(0.01)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), [{"id": 5, "at": at, "label": "work"}])
        self.assertEqual(self.mod._snapshot(), [], "not listed as pending")
        self.mod._stop_ringing("voice")
        t.join(5.0)
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), [])

    def test_a_ring_that_raises_frees_the_slot_and_tries_again(self):
        self._quiet(self.actions["set_alarm"], "20 minutes | work")
        aid = self.mod._snapshot()[0]["id"]

        def boom(*a, **k):
            with self.mod._lock:
                self.mod._ringing[0] = {"id": aid, "label": "work", "at": None,
                                        "stop": threading.Event(), "why": ""}
            raise RuntimeError("boom")
        with mock.patch.object(self.mod, "ring", boom):
            self._quiet(self.mod._fire, aid)
        self.assertFalse(self.mod.is_ringing())
        rows = self.mod._snapshot()
        self.assertEqual([r["label"] for r in rows], ["work"])

    def test_a_label_that_reads_as_an_answer_is_not_said_aloud(self):
        self.assertNotIn("stop smoking", self.mod.wake_line(0, 2.0, "stop smoking"))
        self.assertIn("for the gym", self.mod.wake_line(0, 2.0, "the gym"))


class SameAskTests(_AlarmCase):
    """set_alarm's "the same ask heard twice" check (live 2026-11-16
    09:20:37: "at 921" was refused as "already set for 9:20 AM" because any
    alarm within 60 s matched, and nothing was set for 9:21)."""

    @staticmethod
    def _ts(h, m, s=0):
        return datetime(2026, 11, 16, h, m, s).timestamp()

    def _set(self, when, arg):
        with mock.patch.object(self.mod.time, "time", return_value=when):
            return self._quiet(self.actions["set_alarm"], arg)

    def test_the_kind_of_time_asked_for(self):
        k = self.mod._parse_when_kind
        with mock.patch.object(self.mod.time, "time",
                               return_value=self._ts(16, 21)):
            self.assertEqual(k("in 20 minutes"), (1200, "relative"))
            self.assertEqual(k("45"), (45 * 60, "relative"))
            self.assertEqual(k("at 9:21")[1], "clock")
            self.assertEqual(k("422")[1], "clock")
            self.assertEqual(k("20 minutes before my 8 am class")[1], "clock")
            self.assertEqual(k("when I get tired"), (None, ""))
        self.assertEqual(self.mod._split_when("gym | 6:30")[1:], ("gym", "clock"))

    def test_the_live_9_21_after_a_one_minute_alarm_is_set(self):
        # 09:19:49 "set an alarm for one minute from now" (fast path: "in 1
        # minutes") rang at 09:20:49; 09:20:37 "at 921".
        first = self._set(self._ts(9, 19, 49), "in 1 minutes")
        self.assertTrue(first.startswith("Alarm #1 set for 9:20 AM,"), first)
        out = self._set(self._ts(9, 20, 37), "at 921")
        self.assertTrue(out.startswith("Alarm #2 set for 9:21 AM,"), out)
        self.assertEqual(len(self.mod._snapshot()), 2)

    def test_never_already_set_for_a_minute_he_did_not_say(self):
        # One second apart, but 9:20:59 and 9:21:00 are different minutes.
        self._set(self._ts(9, 19, 59), "in 1 minutes")
        out = self._set(self._ts(9, 20, 0), "at 9:21")
        self.assertTrue(out.startswith("Alarm #2 set for 9:21 AM,"), out)

    def test_a_clock_time_asked_twice_is_one_alarm(self):
        self._set(self._ts(22, 0), "7 am")
        out = self._set(self._ts(22, 0, 20), "at 7 am")
        self.assertEqual(out, "That alarm is already set for 7:00 AM tomorrow, sir.")
        self.assertEqual(len(self.mod._snapshot()), 1)
        # A different label is a different alarm.
        self.assertIn("Alarm #2", self._set(self._ts(22, 1), "7 am | gym"))

    def test_a_length_of_time_heard_twice_is_one_alarm_across_a_minute(self):
        # Two captures of "in 20 minutes" 15 s apart land 9:39:50 / 9:40:05.
        self._set(self._ts(9, 19, 50), "in 20 minutes")
        out = self._set(self._ts(9, 20, 5), "in 20 minutes")
        self.assertEqual(out, "That alarm is already set for 9:39 AM, sir.")
        # Over a minute apart is another ask.
        self.assertIn("Alarm #2", self._set(self._ts(9, 21, 0), "in 20 minutes"))

    def test_a_length_of_time_beside_a_clock_alarm(self):
        self._set(self._ts(9, 19, 0), "at 9:40")
        # Lands 9:39:40: another minute, and he named no minute: not it.
        self.assertIn("Alarm #2", self._set(self._ts(9, 19, 40), "in 20 minutes"))
        # Lands 9:40:30, in the 9:40 alarm's own minute: the same alarm.
        self.assertEqual(self._set(self._ts(9, 20, 30), "in 20 minutes"),
                         "That alarm is already set for 9:40 AM, sir.")


class InputWitnessTests(_AlarmCase):
    """A key or the mouse stops the ring only when the input is his
    (_input_is_his). The monolith's presence helpers are faked here; the
    real ones are driven in tests/monolith/test_monolith_alarm_input.py."""

    def setUp(self):
        super().setUp()
        from skills import _air_mouse_yield as y
        self.y = y
        self.backed = [False]
        self.age = [float("inf")]
        self.calls = []

        def backed_fn(window_s=None):
            self.calls.append(("backed", window_s))
            return self.backed[0]

        def age_fn(backup_s=None):
            self.calls.append(("age", backup_s))
            return self.age[0]
        self.rig.bc = mock.Mock(spec=["_polled_input_backed",
                                      "_physical_input_age_s"])
        self.rig.bc._polled_input_backed = backed_fn
        self.rig.bc._physical_input_age_s = age_fn
        # The watcher on its polling fallback, as at every live boot of
        # 2026-11-16/17 ("LL hook unavailable ... falling back").
        self._source("poll")
        p = mock.patch.object(self.mod, "ALARM_INPUT_GRACE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)

    def _source(self, src):
        for name, val in (("_installed", src != "none"),
                          ("_hook_ok", src == "hook"),
                          ("_last_hook_event", time.monotonic() + 3600.0)):
            p = mock.patch.object(self.y, name, val)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(self.y, "_os_last_input_age_s", return_value=0.1)
        p.start()
        self.addCleanup(p.stop)
        self.assertEqual(self.y.input_source(), src)

    def _ring(self):
        self.buf = io.StringIO()

        def run():
            with contextlib.redirect_stdout(self.buf):
                self.mod.ring(7, "")
        t = threading.Thread(target=run, daemon=True)
        self.addCleanup(t.join, 5.0)
        t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not (
                self.mod.is_ringing()
                and any(e[0] == "start" for e in self.rig.events)):
            time.sleep(0.01)
        time.sleep(0.6)                     # the loop reads its baseline tick
        self.assertTrue(self.mod.is_ringing())
        return t

    def _touch(self, secs=1.0):
        self.rig.tick += 50
        time.sleep(secs)

    def test_polled_input_with_no_witness_does_not_stop_it(self):
        t = self._ring()
        self._touch()
        self.assertTrue(self.mod.is_ringing(), "an automation's input ended it")
        self._touch()
        self.assertTrue(self.mod.is_ringing())
        self.assertIn(("age", self.mod.ALARM_INPUT_WITNESS_S), self.calls)
        self.assertEqual(self.mod.ALARM_INPUT_WITNESS_S, 180.0)
        # Then he is seen (or heard) and touches a key: it stops.
        self.backed[0] = True
        self.age[0] = 0.1
        self._touch()
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertIn("Alarm off, sir.", self.rig.said)
        log = self.buf.getvalue()
        self.assertEqual(log.count("#7 input not counted"), 1, log)
        self.assertIn("#7 ignored 2 input change(s)", log)
        self.assertIn("#7 stopped (input)", log)

    def test_with_the_hook_only_real_input_counts(self):
        self._source("hook")
        t = self._ring()
        self.age[0] = 3600.0                # only injected input since the hook
        self._touch()
        self.assertTrue(self.mod.is_ringing())
        self.age[0] = 0.1                   # a real key
        self._touch()
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())

    def test_real_input_from_before_the_grace_is_not_the_answer(self):
        self._source("hook")
        with mock.patch.object(self.mod, "ALARM_INPUT_GRACE_S", 0.3):
            t = self._ring()
            self.age[0] = 30.0              # his last real key: before it rang
            self._touch()
            self.assertTrue(self.mod.is_ringing())
            self.mod._stop_ringing("voice")
            t.join(5.0)

    def test_no_watcher_falls_back_to_the_witness_alone(self):
        self._source("none")
        t = self._ring()
        self._touch()
        self.assertTrue(self.mod.is_ringing())
        self.backed[0] = True
        self._touch()
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())
        self.assertIn(("backed", self.mod.ALARM_INPUT_WITNESS_S), self.calls)

    def test_the_setting_off_is_any_input_as_before(self):
        self.rig.bc = mock.Mock(spec=["_polled_input_backed",
                                      "_physical_input_age_s",
                                      "ALARM_INPUT_NEEDS_WITNESS"])
        self.rig.bc.ALARM_INPUT_NEEDS_WITNESS = False
        self.rig.bc._polled_input_backed = lambda *a: False
        self.rig.bc._physical_input_age_s = lambda *a: float("inf")
        t = self._ring()
        self._touch()
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())

    def test_a_broken_presence_read_fails_open(self):
        def boom(*a):
            raise OSError("watcher gone")
        self.rig.bc._physical_input_age_s = boom
        t = self._ring()
        self._touch()
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())

    def test_voice_stop_always_works_with_no_witness(self):
        t = self._ring()
        self._touch()
        self.assertEqual(self.mod.handle_ringing("stop"), "Alarm off, sir.")
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())


class HeardWhileRingingTests(_AlarmCase):
    def test_nothing_rings_nothing_is_a_command(self):
        for text in ("stop", "snooze", "I'm up"):
            self.assertEqual(self.mod.ringing_command(text), "")
        self.assertIsNone(self.mod.handle_ringing("stop"))

    def test_stop_and_snooze_phrases_while_ringing(self):
        t = self._ring_in_thread()
        cmd = self.mod.ringing_command
        for text in ("Stop.", "okay okay", "I'm up, I'm up", "turn it off",
                     "Jarvis, shut up", "I am awake", "that's enough"):
            with self.subTest(text=text):
                self.assertEqual(cmd(text), "stop")
        for text in ("snooze", "Jarvis snooze it", "five more minutes"):
            with self.subTest(text=text):
                self.assertEqual(cmd(text), "snooze")
        for text in ("what time is it", "is this for medical or dental",
                     # Measured 2026-11-12: talk in the room and a video ended
                     # a ring. A lone word counts only in a short line.
                     "the tv is off", "Thanks for watching, and don't stop",
                     "I told him that was enough of that for one day",
                     "set an alarm to go off at 7 am",
                     "we should cancel the meeting on friday"):
            with self.subTest(text=text):
                self.assertEqual(cmd(text), "")
        for text in ("Jarvis, that is enough of that noise for today",
                     "okay I heard you now please stop the alarm already",
                     "alarm off", "cancel", "turn that off",
                     "for the love of god I'm up",
                     # As speech-to-text writes them: punctuated, repeated.
                     "Okay, okay.", "OK, OK.", "ok ok",
                     "Stop, stop, stop, stop, stop, stop!",
                     "Stop! Stop it! Stop it right now, stop!",
                     "would you please just stop already",
                     "I'm getting up.", "Im up"):
            with self.subTest(text=text):
                self.assertEqual(cmd(text), "stop")
        for text in ("5 more minutes", "give me 5 more minutes"):
            with self.subTest(text=text):
                self.assertEqual(cmd(text), "snooze")
        self.assertEqual(self.mod.handle_ringing("I'm up"), "Alarm off, sir.")
        t.join(5.0)
        self.assertFalse(self.mod.is_ringing())


class RestoreTests(_AlarmCase):
    def _save(self, rows):
        with open(os.path.join(_DATA_TMPDIR, "alarms.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f)

    def test_a_pending_alarm_is_re_armed_after_a_restart(self):
        at = time.time() + 3600
        self._save([{"id": 4, "at": at, "label": "class"}])
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 1)
        rows = self.mod._snapshot()
        self.assertEqual((rows[0]["label"], rows[0]["at"]), ("class", at))

    def test_he_is_told_a_saved_alarm_is_still_set(self):
        at = time.time() + 3600
        self._save([{"id": 4, "at": at, "label": ""}])
        self._quiet(self.mod.restore_persisted_alarms)
        self.assertEqual(len(self.rig.said), 1)
        self.assertIn("alarm is still set, sir.", self.rig.said[0])

    def test_one_already_due_waits_for_the_speakers_to_exist(self):
        # The skills are still loading when this runs: live 2026-11-12 the
        # speaker switch registered 8 s after this skill.
        at = time.time() - 600
        self._save([{"id": 4, "at": at, "label": "work"}])
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 1)
        with self.mod._lock:
            (row,) = self.mod._alarms.values()
        self.assertEqual(row["at"], at)
        self.assertAlmostEqual(row["timer"].interval,
                               self.mod.ALARM_RESTORE_LATE_S, delta=0.01)
        self.assertEqual(self.rig.said, [], "nothing said: it is about to ring")

    def test_a_damaged_row_never_rings(self):
        self._save([{"id": 1, "at": float("nan"), "label": "n"},
                    {"id": 2, "at": -5, "label": ""},
                    {"id": 3, "at": time.time() + 9e9, "label": ""}])
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 0)
        self.assertEqual(self.mod._snapshot(), [])

    def test_one_missed_by_hours_is_reported_not_rung(self):
        self._save([{"id": 4, "at": time.time() - 5 * 3600, "label": ""}])
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 0)
        self.assertEqual(self.mod._snapshot(), [])
        self.assertTrue(any("never rang" in s for s in self.rig.said))

    def test_an_old_format_row_loads_and_touches_no_volume(self):
        # Rows written before row 451 have no "before" / "ring_level".
        at = time.time() - 60
        self._save([{"id": 4, "at": at, "label": "work"},
                    {"id": 5, "at": at + 7200, "label": "",
                     "before": "damaged", "ring_level": 0.5}])
        self.assertEqual(self._quiet(self.mod.restore_persisted_alarms), 2)
        self.assertEqual([e for e in self.rig.events if e[0] == "volume"], [])
        with self.mod._lock:
            self.assertEqual([a["saved"] for a in self.mod._alarms.values()],
                             [None, None])
        with open(os.path.join(_DATA_TMPDIR, "alarms.json"), encoding="utf-8") as f:
            rows = json.load(f)
        self.assertEqual(len(rows), 2)
        self.assertFalse(any("before" in r for r in rows), rows)

    def test_the_tone_file_is_a_loopable_wav(self):
        import wave
        path = self.mod._tone_path()
        with wave.open(path, "rb") as w:
            secs = w.getnframes() / w.getframerate()
            self.assertEqual((w.getnchannels(), w.getsampwidth()), (1, 2))
        self.assertTrue(1.5 < secs < 3.5, secs)


class CutOffRingTests(_AlarmCase):
    """Row 451: an alarm killed mid-ring (a crash, a restart) left the PC at
    the ring's level, and the re-ring then read that level as his, so it
    "gave back" the loud level when it ended."""

    BEFORE = (0.22, True)          # his level at night: low and muted

    def _ramp_fast(self):
        for name, value in (("ALARM_RAMP_S", 0.6), ("ALARM_RAMP_STEP_S", 0.05)):
            p = mock.patch.object(self.mod, name, value)
            p.start()
            self.addCleanup(p.stop)

    def _file(self):
        try:
            with open(os.path.join(_DATA_TMPDIR, "alarms.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _rows_left_by_a_crash_mid_ring(self):
        """Ring for real (faked machine) from his 0.22 muted up to the cap,
        and take the file as it stands mid-ring: what a crash leaves."""
        self.rig.volume = self.BEFORE
        self._ramp_fast()
        at = time.time()
        t = threading.Thread(
            target=lambda: self._quiet(self.mod.ring, 7, "work", at=at),
            daemon=True)
        self.addCleanup(t.join, 5.0)
        t.start()
        cap = self.mod.ALARM_VOLUME
        # The ring writes its level to the file only when it moved by
        # ALARM_RESTORE_MATCH or more since the last write, so the file may
        # keep a last step just under the cap (0.483 for 0.50 on a slow run)
        # and the next start reads the level within that same tolerance.
        match = self.mod.ALARM_RESTORE_MATCH
        deadline = time.monotonic() + 5.0
        rows = None
        while time.monotonic() < deadline:
            rows = self._file()
            if (rows and rows[-1].get("ring_level") is not None
                    and abs(rows[-1]["ring_level"] - cap) <= match
                    and self.rig.volume == (cap, False)):
                break
            time.sleep(0.02)
        self.assertEqual(self.rig.volume, (cap, False))
        self.assertEqual(rows[-1]["before"], [0.22, True], rows)
        self.assertAlmostEqual(rows[-1]["ring_level"], cap, delta=match, msg=rows)
        self.mod._stop_ringing("test over")
        t.join(5.0)
        return rows

    def _fresh_start(self, rows, volume):
        """A new process: a fresh copy of the module, the machine as the
        crash left it, the file as the crash left it."""
        with open(os.path.join(_DATA_TMPDIR, "alarms.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f)
        with contextlib.redirect_stdout(io.StringIO()):
            mod, _ = load_skill_isolated("alarm", register=False)
        rig = _Rig()
        rig.volume = volume
        rig.install(mod, self)

        def cancel():
            mod._stop_ringing("test over")
            with mod._lock:
                rows_ = list(mod._alarms.values())
                mod._alarms.clear()
            for a in rows_:
                a["timer"].cancel()
        self.addCleanup(cancel)
        return mod, rig

    @staticmethod
    def _writes(rig):
        return [e[1:] for e in rig.events if e[0] == "volume"]

    def test_his_level_comes_back_at_the_next_start(self):
        rows = self._rows_left_by_a_crash_mid_ring()
        mod, rig = self._fresh_start(rows, (self.mod.ALARM_VOLUME, False))
        self.assertEqual(self._quiet(mod.restore_persisted_alarms), 1)
        self.assertEqual(self._writes(rig), [(0.22, True)])
        self.assertEqual(rig.volume, (0.22, True))

    def test_a_level_he_changed_since_wins(self):
        rows = self._rows_left_by_a_crash_mid_ring()
        for volume in ((0.35, False),                     # he turned it down
                       (self.mod.ALARM_VOLUME, True)):    # he muted it
            with self.subTest(volume=volume):
                mod, rig = self._fresh_start(rows, volume)
                self.assertEqual(self._quiet(mod.restore_persisted_alarms), 1)
                self.assertEqual(self._writes(rig), [])
                self.assertEqual(rig.volume, volume)

    def _re_ring(self, mod, rig):
        with mod._lock:
            (aid,) = list(mod._alarms)
            mod._alarms[aid]["timer"].cancel()
        for name, value in (("ALARM_RAMP_S", 0.6), ("ALARM_RAMP_STEP_S", 0.05)):
            p = mock.patch.object(mod, name, value)
            p.start()
            self.addCleanup(p.stop)
        t = threading.Thread(target=lambda: self._quiet(mod._fire, aid),
                             daemon=True)
        self.addCleanup(t.join, 5.0)
        t.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and rig.volume != (mod.ALARM_VOLUME, False):
            time.sleep(0.02)
        mod._stop_ringing("voice")
        t.join(5.0)
        self.assertFalse(t.is_alive())
        return rig.events[-1]

    def test_the_re_ring_closes_back_to_his_level_not_the_cap(self):
        # The volume could not be read at start-up, so nothing was put back
        # then; the re-ring finds the cut-off ring's level and must not call
        # it his.
        rows = self._rows_left_by_a_crash_mid_ring()
        mod, rig = self._fresh_start(rows, (self.mod.ALARM_VOLUME, False))
        mod._volume_read = lambda: None
        self.assertEqual(self._quiet(mod.restore_persisted_alarms), 1)
        self.assertEqual(self._writes(rig), [])
        mod._volume_read = lambda: rig.volume
        self.assertEqual(self._re_ring(mod, rig), ("volume", 0.22, True))

    def test_the_re_ring_gives_back_a_level_he_chose_after_the_crash(self):
        rows = self._rows_left_by_a_crash_mid_ring()
        mod, rig = self._fresh_start(rows, (0.35, False))
        self._quiet(mod.restore_persisted_alarms)
        self.assertEqual(self._re_ring(mod, rig), ("volume", 0.35, False))

    def test_a_damaged_row_never_moves_the_volume(self):
        # A row that will never ring (a time past a year out, or negative)
        # is not trusted for his volume either, even with a valid pair.
        cap = self.mod.ALARM_VOLUME
        rows = [{"id": 5, "at": time.time() + 400 * 86400.0, "label": "",
                 "before": [0.22, True], "ring_level": cap},
                {"id": 6, "at": -5.0, "label": "",
                 "before": [0.22, True], "ring_level": cap}]
        mod, rig = self._fresh_start(rows, (cap, False))
        self.assertEqual(self._quiet(mod.restore_persisted_alarms), 0)
        self.assertEqual(self._writes(rig), [])
        self.assertEqual(rig.volume, (cap, False))

    def test_a_cut_off_re_ring_that_waits_behind_another_keeps_his_level(self):
        # The cut-off ring's re-ring comes due while another alarm rings: it
        # waits and tries again, and must still carry his pre-ring level
        # (the saved pair), in memory and in the file.
        rows = self._rows_left_by_a_crash_mid_ring()
        cap = self.mod.ALARM_VOLUME
        mod, rig = self._fresh_start(rows, (cap, False))
        mod._volume_read = lambda: None      # nothing put back at start-up
        self.assertEqual(self._quiet(mod.restore_persisted_alarms), 1)
        mod._volume_read = lambda: rig.volume
        with mod._lock:
            (aid,) = list(mod._alarms)
            mod._alarms[aid]["timer"].cancel()
            want = mod._alarms[aid]["saved"]
        self.assertEqual(want, {"before": (0.22, True), "ring_level": cap})
        busy = {"id": 99, "label": "other", "at": time.time() - 3600.0,
                "since": time.monotonic(), "stop": threading.Event(),
                "why": "busy", "box": {}}
        with mod._lock:
            mod._ringing[0] = busy
        try:
            self._quiet(mod._fire, aid)
        finally:
            with mod._lock:
                mod._ringing[0] = None
        with mod._lock:
            waiting = list(mod._alarms.values())
        self.assertEqual(len(waiting), 1)
        self.assertEqual(waiting[0]["saved"], want)
        (row,) = self._file()
        self.assertEqual(row["before"], [0.22, True])
        self.assertEqual(row["ring_level"], cap)


if __name__ == "__main__":
    unittest.main()
