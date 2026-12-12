"""core/pending_policy: per-source age and fold rules of the speech queue, and
core/brain_warmup. Fixtures are the lines of the live morning of 2026-11-05: a
week-old evening briefing, recap, clap acknowledgement and mic change spoken at
10:54, and RAM recaps at 12:55 and 14:44."""
from __future__ import annotations

import unittest

from core import brain_warmup, owner_presence, pending_policy as pp

NOW = 1_800_000_000.0
DAY = 86400.0
WEEK = 7 * DAY
MORNING = 10   # 10:54
TAG = "[intent:briefing] "


def _e(message, source, age=0.0, **kw):
    return dict({"ts": NOW - age, "message": message, "source": source}, **kw)


class ClassTests(unittest.TestCase):
    def test_the_lines_of_the_live_morning(self):
        for msg, src, cls in (
            ("You rang, sir?", "clap", "clap_ack"),
            ("Switched to the Blue Snowball, sir.", "audio", "mic_change"),
            ("Switched to your headset, sir — the mic appears to have "
             "disconnected.", "audio", "mic_change"),
            ("headset off - audio back to the speakers", "audio",
             "mic_change"),
            ("Sir, memory usage is at 92 percent. The biggest memory users "
             "are ...", "system_monitor", "ram"),
            (TAG + "Good evening, sir. A quiet day.", "evening", "briefing"),
            (TAG + "Sir, today played 1 tracks.", "recap", "briefing"),
            (TAG + "Good morning, sir.", "arrival_v2", "briefing"),
            ("Your week so far, sir.", "weekly_digest_briefing", "briefing"),
        ):
            self.assertEqual(pp.line_class(_e(msg, src)), cls, msg)

    def test_a_similar_line_from_another_source_keeps_its_own_class(self):
        # The voice skill also says "Switched to ..."; a skill may say "you
        # rang"; only the source that means it gets the short limit.
        self.assertEqual(pp.line_class(_e("Switched to the 'x' voice, sir.",
                                          "voice_clone")), "other")
        self.assertEqual(pp.line_class(_e("You rang the bell.", "doorbell")),
                         "other")
        self.assertEqual(pp.line_class(_e("Your routine is done, sir.",
                                          "clap")), "other")

    def test_the_silent_mic_warning_is_its_own_class(self):
        # 2026-11-17: live 11-17 16:02:41 five copies were folded into a recap
        # read out right after a turn he spoke on that very mic.
        silent = ("Sir, the Synthetic Desk Mic has been completely silent for "
                  "30 seconds — I can hear nothing at all from it.")
        tagged = _e(silent, "audio",
                    still_valid=pp.MIC_SILENT_VALID_PREFIX + "Mic (Synthetic)")
        self.assertEqual(pp.line_class(tagged), "mic_silent")
        # ...and an untagged one an older build left in the queue file.
        self.assertEqual(pp.line_class(_e(silent, "audio")), "mic_silent")
        self.assertTrue(pp.never_fold(tagged))
        self.assertEqual(pp.too_old_reason(_e(silent, "audio", 600.0),
                                           now=NOW, local_hour=MORNING), "")
        self.assertIn("mic_silent:", pp.too_old_reason(
            _e(silent, "audio", 901.0), now=NOW, local_hour=MORNING))
        # Only the audio source means it.
        self.assertEqual(pp.line_class(_e(silent, "voice_clone")), "other")

    def test_only_an_untagged_silent_mic_line_is_untagged(self):
        # f27-a: an older build's line cannot be re-checked at drain time.
        silent = ("Sir, the Synthetic Desk Mic has been completely silent for "
                  "30 seconds.")
        self.assertTrue(pp.untagged_silent_mic(_e(silent, "audio")))
        self.assertFalse(pp.untagged_silent_mic(_e(
            silent, "audio",
            still_valid=pp.MIC_SILENT_VALID_PREFIX + "Mic (Synthetic)")))
        self.assertFalse(pp.untagged_silent_mic(_e(silent, "voice_clone")))
        self.assertFalse(pp.untagged_silent_mic(_e("Switched to X, sir.",
                                                   "audio")))
        self.assertFalse(pp.untagged_silent_mic("not an entry"))

    def test_the_new_mic_ask_is_a_mic_change_never_folded(self):
        # f27-a: a folded recap fragment is never re-checked, so the ask is
        # said whole while young enough, then dropped.
        ask = _e("Microphone (Synthetic USB Mic) appeared and Windows made it "
                 "the default, sir. Say 'use the new microphone' to switch.",
                 "audio", still_valid=pp.NEW_MIC_VALID_PREFIX + "{ep}")
        self.assertEqual(pp.line_class(ask), "mic_change")
        self.assertTrue(pp.never_fold(ask))

    def test_a_merged_switch_line_is_still_a_mic_change(self):
        # 2026-11-17: one refresh pass, one sentence for both directions.
        self.assertEqual(pp.line_class(_e(
            "Switched to the Desk Mic for the microphone and USB Speakers "
            "for the speakers, sir.", "audio")), "mic_change")

    def test_other_audio_and_system_lines_stay_ordinary(self):
        # A hearing alert is not a mic change: it may still be recapped.
        self.assertEqual(pp.line_class(_e(
            "Sir, I may not be able to hear you.", "audio")), "other")
        self.assertEqual(pp.line_class(_e(
            "Sir, the disk is nearly full.", "system_monitor")), "other")

    def test_the_lines_of_the_live_night_return(self):
        # 11-16 23:50:09: the recap he came back to named a 6 PM forecast and
        # two mic alerts; its "plus 3 more" held two "Yes, listening, sir."
        for msg, src, cls in (
            ("Sir, the temperature drops about 10 degrees by 6 PM - you may "
             "want a jacket.", "weather", "weather"),
            ("Sir, the desk mic has been completely silent for 30 seconds - "
             "I can hear nothing at all from it.", "audio", "mic_silent"),
            ("Sir, the microphone appears to be down. I'll queue a fix.",
             "self_diagnostic", "mic_health"),
            ("Yes, listening, sir.", "ambient-listen", "wake_ack"),
            ("I heard my name, sir - go ahead.", "ambient-listen", "wake_ack"),
        ):
            self.assertEqual(pp.line_class(_e(msg, src)), cls, msg)
        # Another part being down is not a mic alert.
        self.assertEqual(pp.line_class(_e(
            "Sir, the Claude API appears to be down. I'll queue a fix.",
            "self_diagnostic")), "other")

    def test_the_night_return_limits(self):
        fc = _e("Sir, rain by 6 PM.", "weather", age=2 * 3600 + 60)
        # The silent-mic line is ovh-d3's "mic_silent" class: its limit is
        # the 900 s re-warn (MIC_SILENT_REWARN_SECONDS), not mic_health's 300.
        mic = _e("Sir, the desk mic has been completely silent for 64 "
                 "seconds.", "audio", age=901)
        ack = _e("Yes, listening, sir.", "ambient-listen", age=61)
        kept, dropped = pp.plan_ages([fc, mic, ack], now=NOW, local_hour=23)
        self.assertEqual(kept, [])
        self.assertEqual([d[1].split(":")[0] for d in dropped],
                         ["weather", "mic_silent", "wake_ack"])
        fresh = [_e("Sir, rain by 6 PM.", "weather", age=3000),
                 _e("Sir, the desk mic has been completely silent for 64 "
                    "seconds.", "audio", age=30),
                 _e("Yes, listening, sir.", "ambient-listen", age=20)]
        self.assertEqual(pp.plan_ages(fresh, now=NOW, local_hour=23)[0],
                         fresh)
        # A young weather line may still be recapped; a mic alert never is.
        self.assertFalse(pp.never_fold(fresh[0]))
        self.assertTrue(pp.never_fold(fresh[1]))
        self.assertTrue(pp.never_fold(fresh[2]))

    def test_his_own_and_urgent_lines_have_no_class(self):
        for src in ("timer", "schedule", "promise:7", "guard"):
            self.assertEqual(pp.line_class(_e("Reminder, sir.", src)), "")
        self.assertEqual(pp.line_class(
            _e("Print failed.", "bambu", urgent=True)), "")
        self.assertEqual(pp.line_class("not an entry"), "")


class AgeTests(unittest.TestCase):
    def _kept(self, entry, hour=MORNING):
        return pp.plan_ages([entry], now=NOW, local_hour=hour)[0] == [entry]

    def test_the_week_old_batch_is_dropped(self):
        items = [
            _e(TAG + "Sir, today played 1 tracks. Shall I queue?", "recap",
               WEEK),
            _e(TAG + "Good evening, sir. A quiet day.", "evening", WEEK),
            _e("You rang, sir?", "clap", WEEK),
            _e("Switched to the Blue Snowball, sir.", "audio", WEEK),
            _e("A status line.", "whatever", WEEK),
        ]
        kept, dropped = pp.plan_ages(items, now=NOW, local_hour=MORNING)
        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 5)
        self.assertTrue(all(why for _e2, why in dropped))

    def test_clap_ack_limit_is_about_ten_seconds(self):
        self.assertTrue(self._kept(_e("You rang, sir?", "clap", 2)))
        self.assertTrue(self._kept(_e("You rang, sir?", "clap", 9.5)))
        self.assertFalse(self._kept(_e("You rang, sir?", "clap", 67)))
        self.assertFalse(self._kept(_e("You rang, sir?", "clap", 96)))

    def test_ram_and_mic_limits(self):
        ram = "Sir, memory usage is at 92 percent."
        self.assertTrue(self._kept(_e(ram, "system_monitor", 60)))
        self.assertFalse(self._kept(_e(ram, "system_monitor", 600)))
        mic = "Switched to the Blue Snowball, sir."
        self.assertTrue(self._kept(_e(mic, "audio", 60)))
        self.assertFalse(self._kept(_e(mic, "audio", 900)))

    def test_a_morning_briefing_may_wait_a_few_hours(self):
        self.assertTrue(self._kept(
            _e(TAG + "Good morning, sir. Rain later.", "morning", 3 * 3600)))
        self.assertFalse(self._kept(
            _e(TAG + "Good morning, sir. Rain later.", "morning", 7 * 3600)))

    def test_his_own_reminders_and_urgent_lines_never_expire(self):
        for e in (_e("Reminder, sir: your timer.", "timer", WEEK),
                  _e("As promised, sir.", "promise:3", WEEK),
                  _e("Someone is in the room.", "guard", WEEK),
                  _e("Print failed, sir.", "bambu", WEEK, urgent=True)):
            self.assertTrue(self._kept(e), e["message"])

    def test_no_timestamp_counts_as_fresh(self):
        self.assertTrue(self._kept({"message": "You rang, sir?",
                                    "source": "clap"}))
        self.assertTrue(self._kept({"message": "You rang, sir?",
                                    "source": "clap", "ts": "soon"}))

    def test_a_clock_that_moved_back_drops_nothing(self):
        self.assertTrue(self._kept(_e("You rang, sir?", "clap", -500)))

    def test_order_and_non_entries_survive(self):
        items = ["odd", _e("A", "x"), _e("You rang, sir?", "clap", 99),
                 _e("B", "y")]
        kept, _d = pp.plan_ages(items, now=NOW, local_hour=MORNING)
        self.assertEqual(kept, [items[0], items[1], items[3]])

    def test_a_bad_queue_comes_back_unchanged(self):
        kept, dropped = pp.plan_ages(["x"], now="not a number")
        self.assertEqual((kept, dropped), (["x"], []))


class GoodEveningTests(unittest.TestCase):
    LINE = TAG + "Good evening, sir. A quiet day."

    def _kept(self, age, hour):
        e = _e(self.LINE, "evening", age)
        return pp.plan_ages([e], now=NOW, local_hour=hour)[0] == [e]

    def test_not_in_the_morning_or_afternoon_once_it_has_waited(self):
        for hour in (4, 8, 10, 12, 16):
            self.assertFalse(self._kept(900, hour), hour)

    def test_said_in_the_evening_and_the_small_hours(self):
        for hour in (17, 18, 22, 23, 0, 1, 3):
            self.assertTrue(self._kept(900, hour), hour)

    def test_a_briefing_he_just_asked_for_still_speaks(self):
        # The action queues it too; 120 s is what tells that from a waited one.
        self.assertTrue(self._kept(5, 11))

    def test_only_a_line_that_opens_with_it(self):
        e = _e("Sir, your good evening playlist is ready.", "morning", 900)
        self.assertEqual(pp.plan_ages([e], now=NOW, local_hour=11)[0], [e])


class FoldTests(unittest.TestCase):
    def test_never_fold_lines(self):
        self.assertTrue(pp.never_fold(_e("You rang, sir?", "clap")))
        self.assertTrue(pp.never_fold(_e("Switched to the mic, sir.", "audio")))
        self.assertTrue(pp.never_fold(
            _e("Sir, memory usage is at 90 percent.", "system_monitor")))
        self.assertTrue(pp.never_fold(_e(TAG + "Good morning, sir.",
                                         "arrival_v2")))
        self.assertFalse(pp.never_fold(_e("Sir, the disk is full.",
                                          "system_monitor")))
        self.assertFalse(pp.never_fold(_e("Reminder.", "timer")))

    def test_plan_return_drain_keeps_a_never_fold_line_whole(self):
        ram = _e("Sir, memory usage is at 90 percent.", "system_monitor", 700)
        disk = _e("Sir, the disk is nearly full.", "system_monitor2", 700)
        out, dropped, folded = owner_presence.plan_return_drain(
            [ram, disk], now=NOW, stale_s=600, never_fold=pp.never_fold)
        self.assertEqual(folded, [disk])
        self.assertEqual(dropped, [])
        self.assertIn(ram, out)

    def test_a_battery_line_is_never_folded_and_waits_ten_minutes_at_most(self):
        # v3.0.28: "Battery at 10 percent, sir." queued, he plugs in, the
        # drain runs 11 minutes later. Folded, it would be read as "Earlier,
        # sir: Battery at 10 percent" with no still_valid re-check; whole, the
        # skill's check drops it (or its age limit does).
        low = _e("Battery at 10 percent, sir.", "battery", 660,
                 still_valid="battery:low:10:3")
        self.assertEqual(pp.line_class(low), "battery")
        self.assertTrue(pp.never_fold(low))
        out, dropped, folded = owner_presence.plan_return_drain(
            [low], now=NOW, stale_s=600, never_fold=pp.never_fold)
        self.assertEqual((out, dropped, folded), ([low], [], []))
        self.assertEqual(pp.QUEUE_RULES["battery"], (600.0, False))
        self.assertTrue(pp.too_old_reason(low, now=NOW, local_hour=MORNING))
        fresh = _e("Battery at 10 percent, sir.", "battery", 60)
        self.assertEqual(pp.too_old_reason(fresh, now=NOW, local_hour=MORNING), "")
        # The urgent last-threshold line has no class: never held back.
        urgent = _e("Sir, battery at 5 percent.", "battery", 900, urgent=True)
        self.assertEqual(pp.line_class(urgent), "")

    def test_plan_return_drain_without_it_folds_as_before(self):
        ram = _e("Sir, memory usage is at 90 percent.", "system_monitor", 700)
        _out, _d, folded = owner_presence.plan_return_drain(
            [ram], now=NOW, stale_s=600)
        self.assertEqual(folded, [ram])


class GreetingFirstTests(unittest.TestCase):
    GREET = _e(TAG + "Good morning, sir. Nothing of note overnight.",
               "arrival_v2")
    RECAP = _e("While you were away, sir: the disk.", "recap:presence")

    def test_the_greeting_goes_ahead_of_the_recap(self):
        self.assertEqual(pp.greeting_first([self.RECAP, self.GREET]),
                         [self.GREET, self.RECAP])

    def test_his_timer_and_an_urgent_line_stay_ahead(self):
        timer = _e("Reminder, sir: your timer.", "timer")
        urgent = _e("Print failed, sir.", "bambu", urgent=True)
        self.assertEqual(
            pp.greeting_first([timer, urgent, self.RECAP, self.GREET]),
            [timer, urgent, self.GREET, self.RECAP])

    def test_nothing_moves_without_a_greeting(self):
        a, b = _e("A", "x"), _e("B", "y")
        self.assertEqual(pp.greeting_first([a, b]), [a, b])

    def test_a_good_morning_from_elsewhere_is_not_a_greeting_line(self):
        # A skill quoting the words, not the arrival or a briefing.
        chat = _e("Good morning was the title, sir.", "media_recall")
        a = _e("A", "x")
        self.assertEqual(pp.greeting_first([a, chat]), [a, chat])

    def test_several_greetings_keep_their_order(self):
        g1 = _e("Good morning, sir.", "morning")
        g2 = _e("Good afternoon, sir.", "handoff")
        self.assertEqual(pp.greeting_first([self.RECAP, g1, g2]),
                         [g1, g2, self.RECAP])


class StatusLineTests(unittest.TestCase):
    """PROACTIVE_STATUS_IDLE_S (2026-12-11): which queued lines are the
    unprompted status lines the drain holds back while he is talking or
    stressed. Synthetic lines."""

    def test_status_lines(self):
        for msg, src in (
            ("GPU pinned at 100 percent, sir. CPU 12 percent.", "pulse"),
            ("Sir, memory usage is at 91 percent.", "system_monitor"),
            ("Sir, the cache drive on the server is at 56 degrees Celsius.",
             "server_watch"),
            ("The server is back online, sir.", "server_watch"),
            ("Sir, the server finished a job.",
             "notification_triage:server")):
            with self.subTest(msg=msg):
                self.assertTrue(pp.is_status_line(_e(msg, src)))

    def test_not_status_lines(self):
        for entry in (
            _e("Sir, the server just went offline.", "server_watch"),
            _e("Sir, the server is running on battery.", "server_watch"),
            _e("Sir, disk 3 on the server logged 2 new errors.",
               "server_watch"),
            _e("Sir, the server reports 1 disabled disk.", "server_watch"),
            _e("Sir, Teams notification: are you around?",
               "notification_triage"),
            _e("Reminder, sir — tea", "timer"),
            _e("Rain by 4 PM, sir.", "weather"),
            _e("GPU pinned at 100 percent, sir.", "pulse", urgent=True),
            {"message": "no source"}, None, "text"):
            with self.subTest(entry=entry):
                self.assertFalse(pp.is_status_line(entry))


class BrainWarmupTests(unittest.TestCase):
    def setUp(self):
        brain_warmup.note_done()
        self.addCleanup(brain_warmup.note_done)

    def test_warming_between_start_and_done(self):
        self.assertFalse(brain_warmup.warming())
        brain_warmup.note_start()
        self.assertTrue(brain_warmup.warming())
        brain_warmup.note_done()
        self.assertFalse(brain_warmup.warming())

    def test_a_warmup_that_never_ended_stops_counting(self):
        brain_warmup.note_start(now=100.0)
        self.assertTrue(brain_warmup.warming(now=100.0 + 60))
        self.assertFalse(brain_warmup.warming(
            now=100.0 + brain_warmup.WARMUP_MAX_S + 1))


if __name__ == "__main__":
    unittest.main()
