"""Logic tests for skills/timer.py.

Exemplar for per-skill logic tests: drive registered actions through the
isolation harness (no monolith), control threads so no real timers spawn, and
mock the cross-module speech enqueue. Covers pure functions, error paths,
happy paths + state, and the blue/green restore path.
"""
from __future__ import annotations

import contextlib
import io
import time
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated, no_background_threads


# The timer skill saves its timers to <data dir>/timers.json on every change
# (2026-10-01). Point the data dir at a throwaway folder for this whole module
# so no test can write the project's live data/ (core.paths resolves it at
# call time, so the redirect applies to every load of the skill).
_SAVED_DATA_DIR_ENV = None
_DATA_TMPDIR = None


def setUpModule() -> None:
    global _SAVED_DATA_DIR_ENV, _DATA_TMPDIR
    import os
    import tempfile
    _SAVED_DATA_DIR_ENV = os.environ.get("JARVIS_DATA_DIR")
    _DATA_TMPDIR = tempfile.mkdtemp(prefix="jarvis_timer_test_")
    os.environ["JARVIS_DATA_DIR"] = _DATA_TMPDIR


def tearDownModule() -> None:
    import os
    import shutil
    if _SAVED_DATA_DIR_ENV is None:
        os.environ.pop("JARVIS_DATA_DIR", None)
    else:
        os.environ["JARVIS_DATA_DIR"] = _SAVED_DATA_DIR_ENV
    if _DATA_TMPDIR:
        shutil.rmtree(_DATA_TMPDIR, ignore_errors=True)


def _call_silently(fn, *a, **kw):
    """Invoke fn with stdout swallowed — the _fire closures print a 🔔 line
    that crashes on a cp1252 console when called directly outside the loader."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


class TimerSkillTests(unittest.TestCase):
    def setUp(self):
        # Fresh module + actions per test; timer keeps module-global state, and
        # re-exec gives a clean _timers/_next_id, but reset defensively.
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.mod._next_id[0] = 1

    # ── _parse_duration (pure) ───────────────────────────────────────────
    def test_parse_duration_units(self):
        p = self.mod._parse_duration
        self.assertEqual(p("30 seconds"), 30)
        self.assertEqual(p("5 minutes"), 300)
        self.assertEqual(p("2 hours"), 7200)
        self.assertEqual(p("1 day"), 86400)
        self.assertEqual(p("90 secs"), 90)
        self.assertEqual(p("1 hour 30 minutes"), 5400)  # compound

    def test_parse_duration_natural_forms(self):
        # The shapes the local LLM actually emits — bug 1 root cause was that
        # only the pipe form was accepted. These must all parse.
        p = self.mod._parse_duration
        self.assertEqual(p("10 min"), 600)          # abbrev unit
        self.assertEqual(p("10m"), 600)             # bare-letter unit after digit
        self.assertEqual(p("1h"), 3600)
        self.assertEqual(p("30s"), 30)
        self.assertEqual(p("five minutes"), 300)    # spelled-out number
        self.assertEqual(p("ten min"), 600)
        self.assertEqual(p("an hour"), 3600)        # 'an'/'a' → 1
        self.assertEqual(p("half an hour"), 1800)   # 'half a <unit>'
        self.assertEqual(p("an hour and a half"), 5400)  # '<unit> and a half'
        self.assertEqual(p("5"), 300)               # bare number → minutes
        self.assertEqual(p("set a timer for 5"), 300)  # 'for' noise stripped

    def test_parse_duration_clock_times(self):
        # Regression (2026-06-05, live): "set a reminder for 8 pm" fell through
        # to the bare-number rule and became an 8-MINUTE timer (the 'pm' was
        # dropped). A clock time must instead schedule for that ABSOLUTE time
        # (seconds until it, today or tomorrow), never 8 minutes. Asserted as
        # ranges (not exact) so it's timezone-independent across dev/CI.
        p = self.mod._parse_duration
        for clock in ("8 pm", "set a reminder for 8 pm to call mom",
                      "remind me at 7:30 am", "at 20:00", "12 pm"):
            r = p(clock)
            self.assertIsNotNone(r, f"clock time should parse: {clock!r}")
            self.assertGreater(r, 0)
            self.assertLessEqual(r, 86400)               # within a day
            self.assertNotEqual(r, 8 * 60, f"{clock!r} must not be an 8-min timer")
        # Durations and bare numbers are UNAFFECTED (no am/pm, no HH:MM colon).
        self.assertEqual(p("8"), 480)                    # bare 8 -> 8 minutes
        self.assertEqual(p("5 minutes"), 300)
        self.assertEqual(p("90 secs"), 90)

    def test_parse_duration_invalid(self):
        self.assertIsNone(self.mod._parse_duration("soon"))
        self.assertIsNone(self.mod._parse_duration(""))
        self.assertIsNone(self.mod._parse_duration("whenever"))
        self.assertIsNone(self.mod._parse_duration("minutes"))  # unit, no number

    # ── set_timer: BUG 1 — natural args set a REAL timer + truthful reply ──
    def test_set_timer_bare_duration_creates_real_timer(self):
        # "set a timer for 5 minutes" → LLM emits [ACTION: set_timer, 5 minutes].
        # The bug: the bare duration was rejected (no timer) yet JARVIS claimed
        # success. Now it must actually create the timer and confirm honestly.
        with no_background_threads():
            out = self.actions["set_timer"]("5 minutes")
        self.assertEqual(len(self.mod._timers), 1)   # a REAL timer exists
        self.assertIn("#1", out)
        self.assertIn("5m", out)

    def test_set_timer_unparseable_returns_honest_error_no_timer(self):
        # Genuinely unparseable → HONEST error, and NO timer created (so JARVIS
        # never claims a false success).
        out = self.actions["set_timer"]("whenever")
        self.assertEqual(len(self.mod._timers), 0)
        low = out.lower()
        self.assertIn("couldn't tell how long", low)
        # Must NOT look like a success confirmation.
        self.assertNotIn("timer #", low)
        self.assertNotIn("will remind you", low)

    def test_set_timer_natural_label_after_duration(self):
        with no_background_threads():
            out = self.actions["set_timer"]("5 minutes for tea")
        self.assertEqual(len(self.mod._timers), 1)
        self.assertIn("tea", out)
        # the stored message carries the label
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "tea")

    def test_set_timer_label_then_duration(self):
        with no_background_threads():
            self.actions["set_timer"]("tea timer 5 minutes")
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "tea")

    def test_set_timer_unlabeled_reply_omits_placeholder(self):
        # A bare duration gets a generic stored message but the spoken reply
        # should NOT quote the placeholder back.
        with no_background_threads():
            out = self.actions["set_timer"]("5 minutes")
        self.assertNotIn("your timer is up", out)

    def test_set_timer_empty_label_pipe_still_works(self):
        # Legacy 'duration | ' with an empty message must still set a timer
        # (was previously rejected as "needs a message").
        with no_background_threads():
            out = self.actions["set_timer"]("5 minutes | ")
        self.assertEqual(len(self.mod._timers), 1)
        self.assertIn("#1", out)

    # ── set_timer happy path (threads neutered) ──────────────────────────
    def test_set_timer_happy(self):
        with no_background_threads():
            out = self.actions["set_timer"]("5 minutes | check the oven")
        self.assertIn("#1", out)
        self.assertIn("5m", out)
        self.assertIn("check the oven", out)
        self.assertEqual(len(self.mod._timers), 1)

    def test_list_and_cancel(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes | tea")
            self.actions["set_timer"]("20 minutes | walk")
        listed = self.actions["list_timers"]()
        self.assertIn("2 timers are running", listed)
        self.assertIn("tea", listed)

        self.assertIn("cancelled timer #1", self.actions["cancel_timer"]("1"))
        self.assertEqual(len(self.mod._timers), 1)
        self.assertIn("cancelled", self.actions["cancel_timer"]("all"))
        self.assertEqual(len(self.mod._timers), 0)

    def test_cancel_unknown(self):
        self.assertIn("no timer", self.actions["cancel_timer"]("999"))

    def test_list_empty(self):
        with mock.patch.object(self.mod, "_scheduled_reminder_count",
                               return_value=0):
            self.assertEqual(self.actions["list_timers"](),
                             "No timers are running, sir.")

    # ── restore_timers (blue/green handoff) ──────────────────────────────
    def test_restore_past_timer_fires_immediately(self):
        with mock.patch.object(self.mod, "_enqueue_speech") as enq:
            n = self.mod.restore_timers(
                [{"id": 5, "message": "stretch", "fire_at": 1.0}])
        self.assertEqual(n, 1)
        enq.assert_called_once()
        self.assertIn("stretch", enq.call_args[0][0])

    def test_restore_future_timer_rearms(self):
        with no_background_threads():
            n = self.mod.restore_timers(
                [{"id": 7, "message": "later", "fire_at": time.time() + 9999}])
        self.assertEqual(n, 1)
        self.assertIn(7, self.mod._timers)

    def test_restore_rejects_garbage(self):
        self.assertEqual(self.mod.restore_timers("not a list"), 0)
        self.assertEqual(self.mod.restore_timers([{"bad": "entry"}]), 0)

    def test_restore_skips_non_dict_and_dup_id(self):
        # non-dict entry skipped; duplicate of an already-present id skipped.
        with no_background_threads():
            self.actions["set_timer"]("99 minutes | existing")  # claims id #1
        future = time.time() + 9999
        n = self.mod.restore_timers([
            "not-a-dict",
            {"id": 1, "message": "dup", "fire_at": future},  # id already live
        ])
        self.assertEqual(n, 0)

    def test_restore_rejects_blank_message_and_bad_id(self):
        future = time.time() + 9999
        n = self.mod.restore_timers([
            {"id": 3, "message": "", "fire_at": future},   # blank msg
            {"id": 0, "message": "zero-id", "fire_at": future},  # tid <= 0
            {"id": "NaN", "message": "x", "fire_at": future},    # int() raises
        ])
        self.assertEqual(n, 0)

    def test_restore_future_fire_callback_enqueues_and_pops(self):
        # Rearm a future timer (no real thread), then invoke its fire callback
        # directly to cover the closure body (152-155).
        future = time.time() + 9999
        with no_background_threads():
            self.mod.restore_timers([{"id": 8, "message": "yoga", "fire_at": future}])
        timer_obj, msg, _ = self.mod._timers[8]
        with mock.patch.object(self.mod, "_enqueue_speech") as enq:
            _call_silently(timer_obj.function)  # the _fire closure
        enq.assert_called_once()
        self.assertIn("yoga", enq.call_args[0][0])
        self.assertNotIn(8, self.mod._timers)  # popped itself

    def test_restore_fire_on_restore_exception_is_swallowed(self):
        # _enqueue_speech raising during fire-on-restore must not abort the loop;
        # the entry still counts as restored.
        with mock.patch.object(self.mod, "_enqueue_speech",
                               side_effect=RuntimeError("boom")):
            n = _call_silently(self.mod.restore_timers,
                               [{"id": 4, "message": "past", "fire_at": 1.0}])
        self.assertEqual(n, 1)

    # ── set_timer fire closure + format branches ─────────────────────────
    def test_set_timer_fire_callback(self):
        with no_background_threads():
            self.actions["set_timer"]("5 minutes | call mom")
        timer_obj, msg, _ = self.mod._timers[1]
        with mock.patch.object(self.mod, "_enqueue_speech") as enq:
            _call_silently(timer_obj.function)  # the _fire closure (182-185)
        enq.assert_called_once()
        self.assertIn("call mom", enq.call_args[0][0])
        self.assertNotIn(1, self.mod._timers)

    def test_set_timer_seconds_format(self):
        with no_background_threads():
            out = self.actions["set_timer"]("45 seconds | quick")
        self.assertIn("45s", out)  # secs < 60 branch (195)

    def test_set_timer_hours_format(self):
        with no_background_threads():
            out = self.actions["set_timer"]("2 hours 15 minutes | long")
        self.assertIn("2h 15m", out)  # secs >= 3600 branch (199)

    def test_set_timer_minutes_exact(self):
        with no_background_threads():
            out = self.actions["set_timer"]("10 minutes | exact")
        self.assertIn("10m", out)  # no leftover seconds branch

    # ── list_timers remaining-string branches ────────────────────────────
    def test_list_timers_remaining_formats(self):
        now = 1_000_000.0
        sentinel = mock.MagicMock()
        # Inject timers directly so we control fire_at precisely without threads.
        self.mod._timers[1] = (sentinel, "soon", now + 30)        # <60 → Ns
        self.mod._timers[2] = (sentinel, "mid", now + 90)         # <3600 → Nm Ns
        self.mod._timers[3] = (sentinel, "far", now + 7200)       # >=3600 → Nh Nm
        # Freeze the clock so remaining-time math is exact, not flaky.
        with mock.patch.object(self.mod.time, "time", return_value=now):
            out = self.actions["list_timers"]()
        # Words, not "30s" / "1m 30s" (TTS read "4m" as "four metres").
        self.assertIn("'soon', in 30 seconds", out)
        self.assertIn("'mid', in 1 minute 30 seconds", out)
        self.assertIn("'far', in 2 hours", out)

    # ── cancel_timer: BUG 1 — natural args, honest "no timers" ───────────
    def test_cancel_no_arg_cancels_the_running_one(self):
        # "cancel my timer" with one running → cancel it and say which.
        with no_background_threads():
            self.actions["set_timer"]("10 minutes | tea")
        out = self.actions["cancel_timer"]("")
        self.assertEqual(len(self.mod._timers), 0)
        self.assertIn("cancelled timer #1", out.lower())

    def test_cancel_loose_phrase_cancels_running(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes | tea")
        out = self.actions["cancel_timer"]("my timer")
        self.assertEqual(len(self.mod._timers), 0)
        self.assertIn("cancelled", out.lower())

    def test_cancel_no_timers_is_honest(self):
        # No timers exist → honest message, NOT a false "cancelled".
        out = self.actions["cancel_timer"]("")
        low = out.lower()
        self.assertIn("no timers", low)
        self.assertNotIn("cancelled timer", low)

    def test_cancel_no_arg_multiple_cancels_soonest(self):
        # Several running, loose arg → cancel the soonest-to-fire and note
        # the rest remain.
        with no_background_threads():
            self.actions["set_timer"]("30 minutes | far")   # #1, later
            self.actions["set_timer"]("5 minutes | soon")   # #2, sooner
        out = self.actions["cancel_timer"]("the timer")
        self.assertIn("#2", out)                 # the soonest one
        self.assertIn(1, self.mod._timers)       # the later one survives
        self.assertNotIn(2, self.mod._timers)

    def test_cancel_by_label_substring(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes | tea")
            self.actions["set_timer"]("20 minutes | laundry")
        out = self.actions["cancel_timer"]("the tea timer")
        self.assertIn("cancelled timer #1", out.lower())
        self.assertIn(2, self.mod._timers)

    def test_cancel_unmatched_label_is_honest(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes | tea")
        out = self.actions["cancel_timer"]("the pizza timer")
        low = out.lower()
        self.assertIn("don't see a timer", low)
        self.assertEqual(len(self.mod._timers), 1)  # nothing cancelled


class TimerEnqueueSpeechTests(unittest.TestCase):
    """_enqueue_speech: proactive_announce route + atomic-file fallback."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")

    def test_enqueue_via_proactive_announce(self):
        fake_bc = mock.MagicMock()
        with mock.patch("importlib.import_module", return_value=fake_bc):
            self.mod._enqueue_speech("hello")
        fake_bc.proactive_announce.assert_called_once_with("hello", source="timer")

    def test_fired_timers_carry_their_own_dedupe_key(self):
        # 2026-10-01 regression: every unlabelled timer says the SAME text, and
        # the drainer dropped a line whose text was spoken in the last 60 s,
        # so a second "30 second timer" went silent. Each fire must hand the
        # announcer its own timer number as the dedupe key.
        from tests._skill_harness import no_background_threads
        self.mod._timers.clear()
        self.mod._next_id[0] = 1
        with no_background_threads():
            self.actions["set_timer"]("30 seconds")
            self.actions["set_timer"]("30 seconds")
        fake_bc = mock.MagicMock()
        with mock.patch("importlib.import_module", return_value=fake_bc):
            for tid in (1, 2):
                _call_silently(self.mod._timers[tid][0].function)
        calls = fake_bc.proactive_announce.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args[0], calls[1].args[0])   # same text …
        self.assertEqual([c.kwargs.get("dedupe_key") for c in calls],
                         ["timer#1", "timer#2"])               # … distinct keys
        self.assertTrue(all(c.kwargs.get("source") == "timer" for c in calls))

    def test_restore_fire_carries_dedupe_key(self):
        fake_bc = mock.MagicMock()
        with mock.patch("importlib.import_module", return_value=fake_bc):
            _call_silently(self.mod.restore_timers,
                           [{"id": 9, "message": "stretch", "fire_at": 1.0}])
        self.assertEqual(
            fake_bc.proactive_announce.call_args.kwargs.get("dedupe_key"),
            "timer#9")

    def test_fallback_file_entry_keeps_source_and_key(self):
        import json as _json
        import os as _os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            qpath = _os.path.join(d, "pending_speech.json")
            with mock.patch("importlib.import_module", side_effect=ImportError), \
                 mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath):
                self.mod._enqueue_speech("Reminder, sir — x", key="timer#4")
            with open(qpath, encoding="utf-8") as f:
                entry = _json.load(f)[-1]
        self.assertEqual(entry["source"], "timer")
        self.assertEqual(entry["dedupe_key"], "timer#4")

    def test_enqueue_falls_back_to_file_when_announcer_absent(self):
        import json as _json
        import os as _os
        import tempfile

        # import_module returns an object WITHOUT proactive_announce → fallback.
        bc_no_announce = mock.MagicMock(spec=[])
        with tempfile.TemporaryDirectory() as d:
            qpath = _os.path.join(d, "pending_speech.json")
            with mock.patch("importlib.import_module", return_value=bc_no_announce), \
                 mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath):
                self.mod._enqueue_speech("file-route")
            with open(qpath, encoding="utf-8") as f:
                data = _json.load(f)
        self.assertEqual(data[-1]["message"], "file-route")
        # Tagged like proactive_announce's entries (2026-10-01): standby
        # speaks only the owner's own reminders, keyed on "source".
        self.assertEqual(data[-1]["source"], "timer")

    def test_enqueue_appends_to_existing_and_ignores_corrupt(self):
        import json as _json
        import os as _os
        import tempfile

        with mock.patch("importlib.import_module", side_effect=ImportError):
            with tempfile.TemporaryDirectory() as d:
                qpath = _os.path.join(d, "pending_speech.json")
                # Pre-seed corrupt JSON → the read except resets data to [].
                with open(qpath, "w", encoding="utf-8") as f:
                    f.write("{not json")
                with mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath):
                    self.mod._enqueue_speech("after-corrupt")
                with open(qpath, encoding="utf-8") as f:
                    data = _json.load(f)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["message"], "after-corrupt")

    def test_enqueue_write_failure_falls_back_to_print(self):
        # import_module raises (parent not loaded) AND the atomic write fails →
        # the print fallback fires instead of losing the reminder.
        with mock.patch("importlib.import_module", side_effect=ImportError), \
             mock.patch.object(self.mod, "_atomic_write_json",
                               side_effect=OSError("disk full")), \
             mock.patch.object(self.mod, "os") as fake_os:
            fake_os.path.exists.return_value = False
            # Should not raise despite the write failing.
            _call_silently(self.mod._enqueue_speech, "doomed")


class TimerEnumerateTests(unittest.TestCase):
    """enumerate_timers snapshot for blue/green handoff."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.mod._next_id[0] = 1

    def test_enumerate_empty(self):
        self.assertEqual(self.mod.enumerate_timers(), [])

    def test_enumerate_snapshots_active(self):
        with no_background_threads():
            self.actions["set_timer"]("30 minutes | a")
            self.actions["set_timer"]("60 minutes | b")
        snap = self.mod.enumerate_timers()
        self.assertEqual(len(snap), 2)
        self.assertEqual(snap[0]["id"], 1)
        self.assertEqual(snap[0]["message"], "a")
        self.assertIsInstance(snap[0]["fire_at"], float)



class TimerLabelDoesNotChangeDurationTests(unittest.TestCase):
    """B037 (2026-10-01): the free-text form parsed the WHOLE argument, so a
    clock time or a number+unit inside the label changed when the timer fired
    - silently, since set_timer's result is never spoken."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")

    def test_label_never_changes_the_duration(self):
        split = self.mod._split_timer_args
        for arg, secs, label in (
                ("15 minutes to leave for the 6:30 pm game", 900,
                 "leave for the 6:30 pm game"),
                ("30 minutes to check the 3d print", 1800, "check the 3d print"),
                ("45 minutes for the 2 hour movie", 2700, "the 2 hour movie"),
                ("an hour to move the car before 5 pm", 3600,
                 "move the car before 5 pm"),
                ("half an hour to stretch", 1800, "stretch")):
            with self.subTest(arg=arg):
                self.assertEqual(split(arg), (secs, label))

    def test_compound_durations_still_sum(self):
        split = self.mod._split_timer_args
        self.assertEqual(split("1 hour 30 minutes for tea"), (5400, "tea"))
        self.assertEqual(split("1 hour, 30 minutes for tea"), (5400, "tea"))
        self.assertEqual(split("an hour and a half for tea"), (5400, "tea"))
        self.assertEqual(split("an hour and 10 minutes to bake"), (4200, "bake"))
        self.assertEqual(split("tea timer 5 minutes"), (300, "tea"))


class TimerPersistenceTests(unittest.TestCase):
    """B038 (2026-10-01): timers lived only in memory, so any restart other
    than a blue/green handoff silently dropped reminders JARVIS had already
    promised. They are now saved on every change and re-armed at boot."""

    def setUp(self):
        import os
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="jarvis_timer_persist_")
        env = mock.patch.dict(os.environ, {"JARVIS_DATA_DIR": self.dir})
        env.start()
        self.addCleanup(env.stop)
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.mod._next_id[0] = 1
        self.path = os.path.join(self.dir, "timers.json")

    def tearDown(self):
        import shutil
        for t, _m, _f in list(self.mod._timers.values()):
            t.cancel()
        shutil.rmtree(self.dir, ignore_errors=True)

    def _saved(self):
        import json
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def test_set_timer_is_saved_and_cancel_removes_it(self):
        with no_background_threads():
            self.actions["set_timer"]("45 minutes | move the laundry")
            self.actions["set_timer"]("2 hours | call the shop")
        saved = self._saved()
        self.assertEqual([e["message"] for e in saved],
                         ["move the laundry", "call the shop"])
        self.actions["cancel_timer"]("1")
        self.assertEqual([e["id"] for e in self._saved()], [2])
        self.actions["cancel_timer"]("all")
        self.assertEqual(self._saved(), [])

    def test_fired_timer_is_removed_from_the_file(self):
        with no_background_threads(), \
                mock.patch.object(self.mod, "_enqueue_speech"), \
                mock.patch.object(self.mod.threading, "Timer") as T:
            self.actions["set_timer"]("5 minutes | tea")
            fire = T.call_args.args[1]
            self.assertEqual(len(self._saved()), 1)
            _call_silently(fire)
        self.assertEqual(self._saved(), [])

    def test_a_restarted_process_re_arms_the_saved_timers(self):
        with no_background_threads():
            self.actions["set_timer"]("45 minutes | move the laundry")
        fire_at = self._saved()[0]["fire_at"]
        # A brand-new process: a fresh module with no timers in memory.
        fresh, _acts = load_skill_isolated("timer")
        fresh._timers.clear()
        fresh._next_id[0] = 1
        with no_background_threads():
            n = fresh.restore_persisted_timers()
        self.assertEqual(n, 1)
        self.assertEqual(fresh._timers[1][1], "move the laundry")
        self.assertAlmostEqual(fresh._timers[1][2], fire_at, places=3)
        self.assertGreaterEqual(fresh._next_id[0], 2)

    def test_overdue_saved_timer_fires_once_and_is_not_kept(self):
        import json
        import time as _t
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([{"id": 4, "message": "stretch",
                        "fire_at": _t.time() - 60}], f)
        with mock.patch.object(self.mod, "_enqueue_speech") as speak:
            n = self.mod.restore_persisted_timers()
        self.assertEqual(n, 1)
        speak.assert_called_once()
        self.assertIn("stretch", speak.call_args.args[0])
        # Saved without it, so the NEXT boot doesn't fire it again.
        self.assertEqual(self._saved(), [])

    def test_no_saved_file_restores_nothing(self):
        self.assertEqual(self.mod.restore_persisted_timers(), 0)

    def test_unwritable_store_never_breaks_set_timer(self):
        with no_background_threads(), \
                mock.patch.object(self.mod, "_atomic_write_json",
                                  side_effect=OSError("disk full")):
            out = _call_silently(self.actions["set_timer"], "5 minutes | tea")
        self.assertIn("#1", out)
        self.assertEqual(len(self.mod._timers), 1)


class ListTimersIsTheStoreTests(unittest.TestCase):
    """2026-10-01 (09-05 live diagnostic: "list_timers can make things up").
    The answer is built from the timer store alone, says plainly when it is
    empty, and points at the scheduler's spoken reminders instead of
    implying there are none. The monolith half (the model's own timer claims
    are refused) is tests/monolith/test_monolith_diag_fixes.py."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.addCleanup(self.mod._timers.clear)

    def _jobs(self, jobs):
        # Patch the attribute on the real module: `from core import
        # scheduler` reads core.scheduler off the package once it has been
        # imported, so a sys.modules stand-in is ignored in a full run.
        from core import scheduler as sched
        return mock.patch.object(sched, "list_jobs", lambda: jobs)

    def test_no_timers_is_said_plainly(self):
        with self._jobs([]):
            out = self.actions["list_timers"]("")
        self.assertEqual(out, "No timers are running, sir.")

    def test_spoken_scheduler_reminders_are_pointed_at(self):
        jobs = [{"action": "say_aloud", "arg": "vitamins", "chain": []},
                {"action": "launch_app", "arg": "x",
                 "chain": [{"action": "say_aloud", "arg": "done"}]},
                # JARVIS's own housekeeping is not a reminder
                {"action": "run_diagnostic", "arg": "", "chain": []},
                {"action": "hue_retry_connect", "arg": "", "chain": []}]
        with self._jobs(jobs):
            out = self.actions["list_timers"]("")
        self.assertTrue(out.startswith("No timers are running, sir."))
        self.assertIn("2 scheduled reminders", out)
        self.assertIn("list my schedules", out)

    def test_one_timer_is_named_with_words(self):
        now = 1_000_000.0
        self.mod._timers[4] = (mock.MagicMock(), "check the oven", now + 250)
        with self._jobs([]):
            out = self.mod.describe_timers(now=now)
        self.assertEqual(out, "One timer is running, sir: number 4, "
                              "'check the oven', in 4 minutes 10 seconds.")

    def test_an_unlabelled_timer_is_not_given_a_label(self):
        now = 1_000_000.0
        self.mod._timers[1] = (mock.MagicMock(), "your timer is up", now + 60)
        with self._jobs([]):
            out = self.mod.describe_timers(now=now)
        self.assertEqual(out, "One timer is running, sir: number 1, in "
                              "1 minute.")

    def test_success_lines_are_voiced_verbatim(self):
        from core.failure_markers import FAILURE_MARKERS
        now = 1_000_000.0
        with self._jobs([{"action": "say_aloud", "chain": []}]):
            empty = self.mod.describe_timers(now=now)
            self.mod._timers[1] = (mock.MagicMock(), "tea", now + 90000)
            one = self.mod.describe_timers(now=now)
        for line in (empty, one):
            low = line.lower()
            self.assertFalse([m for m in FAILURE_MARKERS if m in low], line)
        self.assertIn("1 day 1 hour", one)

    def test_an_error_is_never_reported_as_no_timers(self):
        with mock.patch.object(self.mod, "_spoken_remaining",
                               side_effect=RuntimeError("boom")):
            self.mod._timers[1] = (mock.MagicMock(), "tea", 1.0)
            out = self.mod.describe_timers(now=0.0)
        self.assertNotIn("No timers", out)
        self.assertIn("could not", out)


class TimerLabelGroundingTests(unittest.TestCase):
    """F1 (v3.0.6). Live 2026-10-28 17:53: "set a timer for three minutes" ->
    [ACTION: set_timer, 3 minutes | check the oven] - the model copied the
    prompt's only example and the timer would have fired "Reminder, sir -
    check the oven". During an owner turn a label he never said is dropped
    (current_owner_utterance, core/owner_turn.py); the timer still runs."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.mod._next_id[0] = 1

    def _turn(self, said):
        """The monolith's turn cells as main() sets them for a live turn."""
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = [said]
        return mock.patch.dict("sys.modules", {"bobert_companion": bc})

    def _set(self, args, said):
        with self._turn(said), no_background_threads():
            return _call_silently(self.actions["set_timer"], args)

    def test_live_invented_label_is_dropped(self):
        out = self._set("3 minutes | check the oven",
                        "set a timer for three minutes")
        self.assertEqual(len(self.mod._timers), 1)      # the timer still runs
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "your timer is up")
        self.assertNotIn("oven", out)
        self.assertEqual(out, "timer #1 set — will remind you in 3m")

    def test_a_label_he_said_is_kept(self):
        for args, said, label in (
                ("5 minutes | check the oven",
                 "set a timer for five minutes to check the oven", "check the oven"),
                ("10 minutes for tea", "tea timer, ten minutes", "tea"),
                ("20 minutes | pasta", "Jarvis, timer for the pasta's, 20 minutes",
                 "pasta"),
                ("half an hour to stretch",
                 "remind me in half an hour, I need stretching", "stretch")):
            with self.subTest(said=said):
                self.mod._timers.clear()
                self.mod._next_id[0] = 1
                out = self._set(args, said)
                _, msg, _ = self.mod._timers[1]
                self.assertEqual(msg, label)
                self.assertIn(label, out)

    def test_an_accepted_offer_keeps_the_label_it_named(self):
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = ["yes please"]
        bc.conversation_history = [
            {"role": "user", "content": "the bread is in"},
            {"role": "assistant", "content": "Shall I set a ten-minute timer "
                                             "to check the bread, sir?"},
            {"role": "user", "content": "yes please"}]
        with mock.patch.dict("sys.modules", {"bobert_companion": bc}),                 no_background_threads():
            _call_silently(self.actions["set_timer"],
                           "10 minutes | check the bread")
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "check the bread")

    def test_the_brains_own_reply_in_history_cannot_ground_its_label(self):
        # Review of F1: _call_llm appends the brain's reply (with the
        # [ACTION: set_timer, ... | check the oven] token) to
        # conversation_history BEFORE the action runs, so the live label
        # vouched for itself. A REAL list, as the monolith holds it.
        said = "Jarvis, set a timer for three minutes"
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = [said]
        bc.conversation_history = [
            {"role": "user", "content": said},
            {"role": "assistant", "content":
                "[intent:confirmation] Timer set, sir. "
                "[ACTION: set_timer, 3 minutes | check the oven]"}]
        with mock.patch.dict("sys.modules", {"bobert_companion": bc}),                 no_background_threads():
            out = _call_silently(self.actions["set_timer"],
                                 "3 minutes | check the oven")
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "your timer is up")
        self.assertNotIn("oven", out)
        with mock.patch.dict("sys.modules", {"bobert_companion": bc}):
            self.assertEqual(self.mod._owner_utterance(), said)

    def test_an_accepted_offer_survives_the_reply_in_history(self):
        # The offer he answered is the assistant line BEFORE his "yes"; the
        # reply after it (token and all) is ignored.
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = ["yes please"]
        bc.conversation_history = [
            {"role": "user", "content": "the bread is in"},
            {"role": "assistant", "content": "Shall I set a ten-minute timer "
                                             "to check the bread, sir?"},
            {"role": "user", "content": "yes please"},
            {"role": "assistant", "content": "Done, sir. [ACTION: set_timer, "
                                             "10 minutes | feed the cat]"}]
        with mock.patch.dict("sys.modules", {"bobert_companion": bc}),                 no_background_threads():
            _call_silently(self.actions["set_timer"],
                           "10 minutes | check the bread")
            _call_silently(self.actions["set_timer"],
                           "10 minutes | feed the cat")
        self.assertEqual(self.mod._timers[1][1], "check the bread")
        self.assertEqual(self.mod._timers[2][1], "your timer is up")

    def test_no_turn_in_progress_keeps_the_label(self):
        # A scheduled / restored / proactive call has no utterance to judge
        # by: today's behaviour (the label stands).
        bc = mock.MagicMock()
        bc._turn_in_progress = [False]
        bc._last_user_text = ["set a timer for three minutes"]
        with mock.patch.dict("sys.modules", {"bobert_companion": bc}),                 no_background_threads():
            _call_silently(self.actions["set_timer"], "3 minutes | check the oven")
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "check the oven")

    def test_setting_off_keeps_the_old_behaviour(self):
        from core import config as cfg
        with mock.patch.object(cfg, "TIMER_LABEL_GROUNDING", False):
            self._set("3 minutes | check the oven", "set a timer for three minutes")
        _, msg, _ = self.mod._timers[1]
        self.assertEqual(msg, "check the oven")

    def test_grounded_label_is_pure_and_never_raises(self):
        g = self.mod.grounded_label
        self.assertEqual(g("check the oven", "set a timer for three minutes"), "")
        self.assertEqual(g("check the oven", ""), "check the oven")
        self.assertEqual(g("", "anything"), "")
        self.assertEqual(g("it", "set a timer"), "it")       # no content words
        self.assertEqual(g(None, None), "")
        self.assertEqual(g("the 3d print", "timer for my 3d print"), "the 3d print")


class TimerCancelGroundingTests(unittest.TestCase):
    """TIMER_CANCEL_GROUNDING (live 2026-12-11). "cancel that timer" after a
    3-minute timer reached cancel_timer as "3" (no timer #3), "never mind
    cancel that" after a 20-minute reminder as "20 minutes | check the
    laundry" (no timer #20), "no wait I meant 5 minutes" as "1". The model's
    argument is checked against what he said this turn."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("timer")
        self.mod._timers.clear()
        self.mod._next_id[0] = 1

    def _turn(self, said):
        bc = mock.MagicMock()
        bc._turn_in_progress = [True]
        bc._last_user_text = [said]
        return mock.patch.dict("sys.modules", {"bobert_companion": bc})

    def _set(self, args, said):
        with self._turn(said), no_background_threads():
            return _call_silently(self.actions["set_timer"], args)

    def _cancel(self, args, said):
        with self._turn(said):
            return _call_silently(self.actions["cancel_timer"], args)

    # (1) "cancel that" = the one just set; minutes are never an id.
    def test_cancel_that_cancels_the_most_recent_not_the_minutes(self):
        self._set("10 minutes", "set a timer for ten minutes")          # #1
        self._set("3 minutes", "set a timer for three minutes")         # #2
        self.mod._next_id[0] = 9
        self._set("30 minutes", "set a timer for thirty minutes")       # #9
        out = self._cancel("3", "cancel that timer")
        self.assertIn("cancelled timer #9", out)
        self.assertNotIn("#3", out)
        self.assertEqual(sorted(self.mod._timers), [1, 2])

    def test_live_3_minute_timer_then_cancel_that(self):
        self._set("10 minutes", "set a timer for ten minutes")          # #1
        self._set("3 minutes", "set a timer for 3 minutes")             # #2
        out = self._cancel("3", "cancel that timer")
        self.assertIn("cancelled timer #2", out)
        self.assertIn(1, self.mod._timers)
        self.assertNotIn(2, self.mod._timers)

    def test_pipe_form_with_minutes_cancels_the_label(self):
        self._set("20 minutes | check the laundry",
                  "remind me in 20 minutes to check the laundry")       # #1
        out = self._cancel("20 minutes | check the laundry",
                           "actually never mind cancel that")
        self.assertIn("cancelled timer #1", out)
        self.assertNotIn("#20", out)
        self.assertEqual(self.mod._timers, {})

    def test_a_duration_argument_is_never_an_id(self):
        self._set("10 minutes", "set a timer for ten minutes")          # #1
        self._set("20 minutes", "set a timer for twenty minutes")       # #2
        out = self._cancel("20 minutes", "never mind cancel that")
        self.assertIn("cancelled timer #2", out)
        self.assertNotIn("#20", out)
        self.assertIn(1, self.mod._timers)

    def test_a_number_he_said_is_still_an_id(self):
        for said in ("cancel timer number 9", "cancel timer nine",
                     "cancel timer #9", "cancel 9"):
            with self.subTest(said=said):
                self.mod._timers.clear()
                self.mod._next_id[0] = 8
                self._set("5 minutes", "set a timer for five minutes")   # #8
                self._set("7 minutes", "set a timer for seven minutes")  # #9
                self._set("1 minute", "set a timer for one minute")      # #10
                out = self._cancel("9", said)
                self.assertIn("cancelled timer #9", out)
                self.assertEqual(sorted(self.mod._timers), [8, 10])

    def test_no_turn_keeps_the_old_behaviour(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes")                     # #1
            self.actions["set_timer"]("3 minutes")                      # #2
        self.assertEqual(self.actions["cancel_timer"]("3"),
                         "no timer #3, sir.")
        self.assertIn("cancelled timer #1", self.actions["cancel_timer"]("1"))

    def test_never_no_timer_minutes_when_he_said_no_number(self):
        for args in ("3", "20", "3 minutes", "20 minutes | check the laundry",
                     "#3"):
            with self.subTest(args=args):
                self.mod._timers.clear()
                self.mod._next_id[0] = 1
                self._set("20 minutes | check the laundry",
                          "remind me in 20 minutes to check the laundry")
                out = self._cancel(args, "cancel that")
                self.assertNotRegex(out, r"no timer #\d")
                self.assertEqual(self.mod._timers, {})

    def test_the_timer_with_several_still_cancels_soonest(self):
        self._set("30 minutes | far", "30 minute timer for far")       # #1
        self._set("5 minutes | soon", "5 minute timer for soon")       # #2
        self._set("20 minutes | mid", "20 minute timer for mid")       # #3
        out = self._cancel("", "cancel the timer")
        self.assertIn("#2", out)
        self.assertEqual(sorted(self.mod._timers), [1, 3])

    def test_stray_digit_fallback_is_gone(self):
        with no_background_threads():
            self.actions["set_timer"]("20 minutes | check the laundry")
        self.mod._next_id[0] = 20
        with no_background_threads():
            self.actions["set_timer"]("5 minutes | tea")                # #20
        out = self.actions["cancel_timer"]("20 minutes | the oven")
        self.assertIn("don't see a timer", out)
        self.assertEqual(sorted(self.mod._timers), [1, 20])

    def test_setting_off_keeps_the_stray_digit(self):
        from core import config as cfg
        self._set("20 minutes | check the laundry",
                  "remind me in 20 minutes to check the laundry")
        self.mod._next_id[0] = 20
        self._set("5 minutes", "set a timer for five minutes")          # #20
        with mock.patch.object(cfg, "TIMER_CANCEL_GROUNDING", False):
            out = self._cancel("20 minutes | check the laundry",
                               "never mind cancel that")
        self.assertIn("cancelled timer #20", out)    # the old (wrong) answer

    # (2) "no wait, I meant 5 minutes" replaces the timer just set.
    def _set_3_then_correct(self):
        self.mod._next_id[0] = 3
        self._set("10 minutes", "set a timer for 10 minutes")           # #3
        return "no wait i meant 5 minutes"

    def test_correction_with_an_invented_id_cancels_the_one_just_set(self):
        said = self._set_3_then_correct()
        out = self._cancel("1", said)
        self.assertIn("cancelled timer #3", out)
        set_out = self._set("5 minutes", said)
        self.assertTrue(set_out.startswith("timer #4 set"), set_out)
        self.assertEqual(list(self.mod._timers), [4])
        left = self.mod._timers[4][2] - time.time()
        self.assertTrue(290 < left <= 300, left)

    def test_correction_with_only_set_timer_replaces(self):
        said = self._set_3_then_correct()
        out = self._set("5 minutes", said)
        self.assertTrue(out.startswith("replaced timer #3 with timer #4"), out)
        self.assertEqual(list(self.mod._timers), [4])

    def test_correction_cancel_all_keeps_unrelated_timers(self):
        self._set("45 minutes | bread", "45 minute timer for the bread")  # #1
        said = self._set_3_then_correct()
        out = self._cancel("all", said)
        self.assertIn("cancelled timer #3", out)
        self.assertIn(1, self.mod._timers)
        self._set("5 minutes", said)
        self.assertEqual(sorted(self.mod._timers), [1, 4])

    def test_cancel_all_my_timers_still_clears_everything(self):
        self._set("45 minutes", "45 minute timer")
        self._set("10 minutes", "10 minute timer")
        out = self._cancel("all", "cancel all my timers")
        self.assertEqual(out, "cancelled 2 timer(s), sir.")
        self.assertEqual(self.mod._timers, {})

    def test_a_late_or_unprompted_correction_replaces_nothing(self):
        said = self._set_3_then_correct()
        self.mod._last_set[1] -= self.mod._REPLACE_WINDOW_S + 1
        out = self._set("5 minutes", said)
        self.assertTrue(out.startswith("timer #4 set"), out)
        self.assertEqual(sorted(self.mod._timers), [3, 4])
        # Nothing set in an owner turn before: nothing to replace.
        self.mod._timers.clear()
        self.mod._last_set[:] = [0, 0.0, ""]
        out = self._set("5 minutes", "actually make it 5 minutes")
        self.assertIn("set", out)
        self.assertEqual(len(self.mod._timers), 1)

    def test_another_timer_is_not_a_correction(self):
        self._set_3_then_correct()
        self._set("5 minutes | eggs",
                  "actually set another timer for 5 minutes for the eggs")
        self.assertEqual(sorted(self.mod._timers), [3, 4])

    def test_cancel_then_set_in_one_reply_cancels_once(self):
        self._set("45 minutes | bread", "45 minute timer for the bread")  # #1
        said = self._set_3_then_correct()
        self._cancel("", said)
        self._set("5 minutes", said)
        self.assertEqual(sorted(self.mod._timers), [1, 4])

    def test_two_sets_in_the_correction_turn_replace_only_once(self):
        said = self._set_3_then_correct()
        self._set("5 minutes", said)                                    # #4
        self._set("6 minutes", said)                                    # #5
        self.assertEqual(sorted(self.mod._timers), [4, 5])

    # (3) a label by its words.
    def test_cancel_by_label_words(self):
        for target in ("the laundry one", "laundry reminder",
                       "check the laundry"):
            with self.subTest(target=target):
                self.mod._timers.clear()
                self.mod._next_id[0] = 1
                self._set("10 minutes | tea", "tea timer ten minutes")
                self._set("20 minutes | check the laundry",
                          "remind me in 20 minutes to check the laundry")
                out = self._cancel(target, f"cancel {target}")
                self.assertIn("cancelled timer #2", out)
                self.assertEqual(list(self.mod._timers), [1])

    def test_unmatched_label_stays_honest(self):
        self._set("20 minutes | check the laundry",
                  "remind me in 20 minutes to check the laundry")
        out = self._cancel("the pizza timer", "cancel the pizza timer")
        self.assertIn("don't see a timer", out)
        self.assertEqual(len(self.mod._timers), 1)

    def test_his_label_wins_over_a_bare_cancel(self):
        self._set("20 minutes | check the laundry",
                  "remind me in 20 minutes to check the laundry")      # #1
        self._set("10 minutes | tea", "tea timer ten minutes")          # #2
        out = self._cancel("", "cancel the laundry one")
        self.assertIn("cancelled timer #1", out)
        self.assertEqual(list(self.mod._timers), [2])

    def test_by_label_helper(self):
        by_label = self.actions["cancel_timer"].by_label
        self._set("20 minutes | check the laundry",
                  "remind me in 20 minutes to check the laundry")
        self.assertIsNone(by_label("call the dentist"))
        self.assertIsNone(by_label(""))
        self.assertEqual(len(self.mod._timers), 1)
        self.assertIn("cancelled timer #1", by_label("check the laundry"))
        self.assertIsNone(by_label("check the laundry"))   # nothing left

    # Review 2026-12-11: a duration names the timer SET for that long.
    def test_cancel_the_10_minute_timer_cancels_that_one(self):
        for order in ("3 first", "10 first"):
            for args, said in (("10 minutes", "cancel the 10 minute timer"),
                               ("10", "cancel the 10 minute timer"),
                               ("", "cancel the ten minute one"),
                               ("10 minutes", "cancel the ten minute one")):
                with self.subTest(order=order, args=args, said=said):
                    self.mod._timers.clear()
                    self.mod._next_id[0] = 1
                    pair = [("3 minutes | eggs", "3 minute timer for eggs"),
                            ("10 minutes | pasta",
                             "10 minute timer for pasta")]
                    if order == "10 first":
                        pair.reverse()
                    for a, s in pair:
                        self._set(a, s)
                    ten = 2 if order == "3 first" else 1
                    out = self._cancel(args, said)
                    self.assertIn(f"cancelled timer #{ten}", out)
                    self.assertEqual(list(self.mod._timers), [3 - ten])

    def test_a_duration_no_timer_has_is_honest(self):
        self._set("3 minutes", "set a timer for 3 minutes")
        self._set("20 minutes", "set a timer for 20 minutes")
        out = self._cancel("10 minutes", "cancel the 10 minute timer")
        self.assertIn("don't see a timer matching '10 minutes'", out)
        self.assertEqual(sorted(self.mod._timers), [1, 2])

    def test_two_timers_of_that_length_ask_for_the_number(self):
        self._set("10 minutes | pasta", "10 minute timer for pasta")
        self._set("10 minutes | rice", "10 minute timer for rice")
        out = self._cancel("10 minutes", "cancel the 10 minute timer")
        self.assertIn("say the number: #1, #2", out)
        self.assertEqual(sorted(self.mod._timers), [1, 2])

    def test_no_turn_duration_argument_matches_the_length(self):
        with no_background_threads():
            self.actions["set_timer"]("10 minutes")                     # #1
            self.actions["set_timer"]("3 minutes")                      # #2
        out = _call_silently(self.actions["cancel_timer"], "10 minutes")
        self.assertIn("cancelled timer #1", out)
        self.assertEqual(list(self.mod._timers), [2])

    def test_a_restored_timer_matches_by_time_left(self):
        now = time.time()
        with no_background_threads():
            self.mod.restore_timers([
                {"id": 1, "message": "eggs", "fire_at": now + 170},
                {"id": 2, "message": "pasta", "fire_at": now + 590}])
        out = self._cancel("3 minutes", "cancel the 3 minute timer")
        self.assertIn("cancelled timer #1", out)

    # Review 2026-12-11: ordinals and "cancel three" name the id.
    def test_ordinals_and_number_words_name_the_id(self):
        for args, said in (("2", "cancel the second timer"),
                           ("2", "cancel the second one"),
                           ("3", "cancel three"),
                           ("3", "cancel the third reminder")):
            with self.subTest(said=said):
                self.mod._timers.clear()
                self.mod._next_id[0] = 1
                self._set("20 minutes", "set a timer for twenty minutes")
                self._set("30 minutes", "set a timer for thirty minutes")
                self._set("5 minutes", "set a timer for five minutes")
                out = self._cancel(args, said)
                self.assertIn(f"cancelled timer #{args}", out)

    def test_said_names_id_edges(self):
        f = self.mod._said_names_id
        self.assertTrue(f("cancel the second timer", 2))
        self.assertFalse(f("cancel the 30 second timer", 2))
        self.assertFalse(f("set a second timer", 2))
        self.assertFalse(f("cancel three minute timer", 3))

    def test_an_ungrounded_number_with_several_running_asks(self):
        self._set("20 minutes", "set a timer for twenty minutes")
        self._set("30 minutes", "set a timer for thirty minutes")
        self._set("5 minutes", "set a timer for five minutes")
        out = self._cancel("2", "cancel the timer for the oven")
        self.assertIn("say the number: #1, #2, #3", out)
        self.assertEqual(sorted(self.mod._timers), [1, 2, 3])

    # Review 2026-12-11: the correction backstop is not too eager.
    def test_a_new_labelled_timer_is_not_a_correction(self):
        for said, args in (
                ("nope, set a pasta timer for 10 minutes",
                 "10 minutes | pasta"),
                ("wait for it... set a timer for 9 minutes", "9 minutes"),
                ("i mean it, set an egg timer for 6 minutes",
                 "6 minutes | egg")):
            with self.subTest(said=said):
                self.mod._timers.clear()
                self.mod._next_id[0] = 1
                self.mod._last_set[:] = [0, 0.0, ""]
                self.mod._last_cancel_at[0] = 0.0
                self._set("3 minutes | tea", "set a tea timer for 3 minutes")
                out = self._set(args, said)
                self.assertTrue(out.startswith("timer #2 set"), out)
                self.assertEqual(sorted(self.mod._timers), [1, 2])

    def test_a_correction_naming_the_same_label_replaces(self):
        self._set("3 minutes | tea", "set a tea timer for 3 minutes")
        out = self._set("5 minutes | tea", "no wait, make the tea one 5 minutes")
        self.assertTrue(out.startswith("replaced timer #1 with timer #2"), out)
        self.assertEqual(list(self.mod._timers), [2])

    def test_i_mean_with_a_duration_is_still_a_correction(self):
        self.assertTrue(self.mod._is_correction("i mean 5 minutes"))
        self.assertFalse(self.mod._is_correction("i mean it, set an egg timer"))


if __name__ == "__main__":
    unittest.main()
