"""Logic tests for core.emotion_tracker — the per-utterance emotion classifier.

Pins the documented priority order (frustrated > stressed > excited > tired >
focused > late-night-tired fallback), the word-choice / sentence-length /
prosody branches that select each label, and the addendum / TTS-preset accessor
contracts. The classifier is pure (no LLM, no model load); `hour` is passed
explicitly via ProsodyHints so the time-of-day fallback is deterministic and
the suite never depends on wall-clock time.

stdlib unittest only.
"""
from __future__ import annotations

import unittest
from unittest import mock

from core import emotion_tracker as et
from core.emotion_tracker import ProsodyHints


# A daytime hour keeps the late-night tired fallback inert for the text-only
# cases, so a "no emotion" utterance reliably classifies as None.
DAY = ProsodyHints(hour=14)


class NormalizeTests(unittest.TestCase):
    def test_lowercases_and_strips_punctuation_keeps_apostrophe(self):
        self.assertEqual(et._normalize("Don't STOP, now!!"), "don't stop now")

    def test_collapses_whitespace(self):
        self.assertEqual(et._normalize("a   b\t c"), "a b c")

    def test_empty(self):
        self.assertEqual(et._normalize(""), "")
        self.assertEqual(et._normalize("!!!"), "")


class EmptyInputTests(unittest.TestCase):
    def test_none_and_blank_return_empty_result(self):
        for bad in ("", "   ", "!!!", None):
            r = et.classify_emotion(bad, DAY)
            self.assertIsNone(r.label)
            self.assertFalse(bool(r))          # EmotionResult.__bool__
            self.assertEqual(r.addendum, "")
            self.assertIsNone(r.tts_preset)


class RepeatRequestTests(unittest.TestCase):
    """v2.0.140 live: "say that again" read as frustration (the "again"
    marker). A request to repeat means he did not hear: its words carry no
    emotion, unless a real frustration marker is also present. Same rule as
    core.tone_detector.is_repeat_request."""

    def test_repeat_requests_are_not_frustrated(self):
        for text in ("say that again", "Say that again?", "repeat that",
                     "come again?", "Pardon?", "what was that",
                     "Sorry, I missed that.", "could you say that again",
                     "wait, say that again", "Say that again!!"):
            with self.subTest(text=text):
                r = et.classify_emotion(text, DAY)
                self.assertIsNone(r.label, r.reason)
                r = et.classify_emotion(
                    text, DAY, prev_user_text="can you say that again")
                self.assertIsNone(r.label, r.reason)

    def test_prosody_and_time_of_day_still_count(self):
        # Only the WORDS are neutral: a late hour is still the tired fallback.
        r = et.classify_emotion("say that again", ProsodyHints(hour=23))
        self.assertEqual(r.label, "tired")

    def test_a_real_marker_still_counts(self):
        for text in ("I said, say that again", "for the last time, repeat that",
                     "say that again, you're not listening",
                     "I said open the file", "open it again",
                     "for the last time open the file"):
            with self.subTest(text=text):
                self.assertEqual(et.classify_emotion(text, DAY).label,
                                 "frustrated")

    def test_more_didnt_hear_phrasings_are_not_frustrated(self):
        # Review TONE-2: these still came out 'frustrated' here too.
        for text in ("would you mind saying that again",
                     "say that again, louder", "say that again slower",
                     "can you say that again but slower",
                     "say that last part again", "eh, say that again",
                     "what'd you say again",
                     "sorry I wasn't listening, say that again"):
            with self.subTest(text=text):
                r = et.classify_emotion(text, DAY)
                self.assertIsNone(r.label, r.reason)

    def test_frustrated_repeats_stay_frustrated(self):
        for text in ("say that again, you idiot",
                     "that's wrong, say it again", "I said say that again",
                     "do it again", "try again, damn it",
                     "say it again damn it",
                     "no, say it again", "ugh, say that again"):
            with self.subTest(text=text):
                self.assertEqual(et.classify_emotion(text, DAY).label,
                                 "frustrated")


class FrustratedTests(unittest.TestCase):
    def test_repetition_phrase(self):
        r = et.classify_emotion("I said open the file", DAY)
        self.assertEqual(r.label, "frustrated")

    def test_blame_phrase(self):
        self.assertEqual(et.classify_emotion("you keep getting it wrong", DAY).label,
                         "frustrated")

    def test_swear_plus_clipped_imperative(self):
        # Real profanity + a short imperative escalates to frustrated.
        self.assertEqual(et.classify_emotion("damn stop", DAY).label, "frustrated")

    def test_frustrated_beats_stressed(self):
        # Contains both a frustration phrase and stress vocab; frustrated wins.
        self.assertEqual(et.classify_emotion("I told you to stop", DAY).label,
                         "frustrated")


class StressedTests(unittest.TestCase):
    def test_stress_intensifier_word(self):
        self.assertEqual(et.classify_emotion("Stop it now!", DAY).label, "stressed")

    def test_two_exclamations(self):
        self.assertEqual(et.classify_emotion("Hurry up!!", DAY).label, "stressed")

    def test_clipped_with_single_exclamation(self):
        self.assertEqual(et.classify_emotion("Now!", DAY).label, "stressed")

    def test_prosody_loud_spike_with_exclamation(self):
        # No stress vocabulary, but a loud RMS spike + an exclamation → stressed.
        p = ProsodyHints(rms=0.20, rms_baseline=0.02, hour=14)
        self.assertEqual(et.classify_emotion("get over here!", p).label, "stressed")

    def test_prosody_fast_rate_with_exclamation(self):
        p = ProsodyHints(speech_rate_wps=4.5, hour=14)
        self.assertEqual(et.classify_emotion("come on lets move!", p).label, "stressed")


class ExcitedTests(unittest.TestCase):
    def test_positive_phrase(self):
        self.assertEqual(et.classify_emotion("This is amazing", DAY).label, "excited")

    def test_positive_phrase_with_exclamation(self):
        # A positive-vocabulary phrase reaches the excited branch. (Note: two
        # bare exclamations WITHOUT a positive phrase are caught by the higher-
        # priority stressed `excl>=2` rule — see StressedTests — so excited is
        # reached here via the word-choice signal, not the punctuation.)
        self.assertEqual(et.classify_emotion("This is brilliant!", DAY).label,
                         "excited")

    def test_two_exclamations_with_positive_phrase_is_excited(self):
        # v1.82.0: 2+ '!' PLUS positive vocabulary now reaches the excited
        # excl-branch. Previously the unconditional stressed `excl>=2` rule fired
        # first and classified this as stressed, leaving the excited excl-branch
        # unreachable dead code.
        self.assertEqual(et.classify_emotion("This is amazing!!", DAY).label,
                         "excited")

    def test_two_exclamations_without_positive_phrase_stays_stressed(self):
        # The other side of the guard: 2+ '!' with NO positive vocabulary must
        # still resolve to stressed (the excited gate requires a positive phrase).
        self.assertEqual(et.classify_emotion("Hurry up!!", DAY).label, "stressed")

    def test_loud_spike_plus_positive_phrase(self):
        p = ProsodyHints(rms=0.20, rms_baseline=0.02, hour=14)
        self.assertEqual(et.classify_emotion("awesome", p).label, "excited")

    def test_positive_word_with_swearing_is_not_excited(self):
        # 'nice' is excitement vocab, but 'damn' (stress) blocks the excited path.
        self.assertNotEqual(et.classify_emotion("damn nice", DAY).label, "excited")


class TiredTests(unittest.TestCase):
    def test_explicit_fatigue_phrase(self):
        self.assertEqual(et.classify_emotion("I'm exhausted, going to bed", DAY).label,
                         "tired")

    def test_prosody_slow_and_quiet(self):
        p = ProsodyHints(speech_rate_wps=1.2, rms=0.005, rms_baseline=0.02, hour=14)
        self.assertEqual(et.classify_emotion("alright then", p).label, "tired")

    def test_late_night_fallback_short_declarative(self):
        # No textual/prosodic signal, but it's 02:00 and the line is short.
        # NIGHT_QUIET_ENABLED patched on explicitly: a gitignored
        # user_settings.json with it off must not flip this test.
        from core import config as cfg
        p = ProsodyHints(hour=2)
        with mock.patch.object(cfg, "NIGHT_QUIET_ENABLED", True, create=True):
            r = et.classify_emotion("what's the time", p)
        self.assertEqual(r.label, "tired")
        self.assertIn("late_night", r.reason)

    def test_late_night_does_not_downgrade_long_focused_ask(self):
        # A long engineering ask at 2 AM stays focused, not tired.
        p = ProsodyHints(hour=2)
        r = et.classify_emotion("let's refactor the dispatcher in the module", p)
        self.assertEqual(r.label, "focused")


class FocusedTests(unittest.TestCase):
    def test_engineering_vocab_declarative(self):
        r = et.classify_emotion("Let's refactor the dispatcher in the module", DAY)
        self.assertEqual(r.label, "focused")

    def test_focused_needs_min_words(self):
        # Engineering word but <4 words → not focused (falls through to None).
        self.assertIsNone(et.classify_emotion("debug", DAY).label)

    def test_exclamation_blocks_focused(self):
        # Same vocab but with an exclamation is not the focused register.
        self.assertNotEqual(
            et.classify_emotion("fix the bug in the click handler!", DAY).label,
            "focused")

    def test_focused_vocab_with_profanity_is_not_focused(self):
        # Negative signal dominates the focused path: engineering vocab plus
        # profanity never reads as 'focused'. (Non-clipped profanity lands in
        # the stressed branch — frustrated additionally requires a clipped
        # imperative, see FrustratedTests.test_swear_plus_clipped_imperative.)
        r = et.classify_emotion("fix the damn bug in the click handler", DAY)
        self.assertNotEqual(r.label, "focused")
        # v3.0.10: a lone swear word is no stress either
        # (VOICE_MOOD_SWEAR_ALONE_STRESSED False); True keeps the old label.
        self.assertIsNone(r.label)
        with mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED", True):
            r = et.classify_emotion("fix the damn bug in the click handler",
                                    DAY)
        self.assertEqual(r.label, "stressed")


class NeutralTests(unittest.TestCase):
    def test_plain_question_is_none(self):
        self.assertIsNone(et.classify_emotion("What's the weather today", DAY).label)

    def test_greeting_is_none(self):
        self.assertIsNone(et.classify_emotion("Hello sir how are you doing today",
                                              DAY).label)


class AccessorAndResultTests(unittest.TestCase):
    def test_tts_preset_mapping(self):
        self.assertEqual(et.tts_preset_for("stressed"), "calm")
        self.assertEqual(et.tts_preset_for("frustrated"), "calm")
        self.assertEqual(et.tts_preset_for("excited"), "amused")
        self.assertEqual(et.tts_preset_for("focused"), "briefing")
        self.assertEqual(et.tts_preset_for("tired"), "concerned")

    def test_tts_preset_none_for_unknown_or_none(self):
        self.assertIsNone(et.tts_preset_for(None))
        self.assertIsNone(et.tts_preset_for("euphoric"))

    def test_addendum_present_for_each_label(self):
        for label in ("stressed", "frustrated", "excited", "focused", "tired"):
            add = et.system_prompt_addendum(label)
            self.assertIn("Per-turn emotion hint", add)
            self.assertIn("USER_EMOTION", add)

    def test_addendum_empty_for_none_or_unknown(self):
        self.assertEqual(et.system_prompt_addendum(None), "")
        self.assertEqual(et.system_prompt_addendum("euphoric"), "")

    def test_result_carries_matching_addendum_and_preset(self):
        r = et.classify_emotion("Stop it now!", DAY)
        self.assertEqual(r.label, "stressed")
        self.assertEqual(r.tts_preset, "calm")
        self.assertEqual(r.addendum, et.system_prompt_addendum("stressed"))
        self.assertTrue(bool(r))


class ProsodyHelperTests(unittest.TestCase):
    def test_loud_spike_threshold(self):
        self.assertTrue(et._is_loud_spike(ProsodyHints(rms=0.05, rms_baseline=0.02)))
        self.assertFalse(et._is_loud_spike(ProsodyHints(rms=0.025, rms_baseline=0.02)))

    def test_loud_spike_requires_rms(self):
        self.assertFalse(et._is_loud_spike(ProsodyHints(rms=None)))

    def test_quiet_drop_threshold(self):
        self.assertTrue(et._is_quiet_drop(ProsodyHints(rms=0.005, rms_baseline=0.02)))
        self.assertFalse(et._is_quiet_drop(ProsodyHints(rms=0.02, rms_baseline=0.02)))

    def test_zero_baseline_uses_floor(self):
        # base <= 0 is replaced with 0.02 so we don't divide-by-zero / over-fire.
        self.assertFalse(et._is_loud_spike(ProsodyHints(rms=0.02, rms_baseline=0.0)))


class LateNightBandTests(unittest.TestCase):
    def test_band_wraps_midnight(self):
        self.assertTrue(et._in_late_night_band(23))
        self.assertTrue(et._in_late_night_band(2))
        self.assertFalse(et._in_late_night_band(12))
        self.assertFalse(et._in_late_night_band(21))   # just before the 22 start


class ContextGatedStillTests(unittest.TestCase):
    """2026-09-29: the bare word 'still' was a frustration phrase, so a fault
    REPORT ("I'm still having USB issues") was classified frustrated and the
    turn carried "Do NOT explain. Act." -- pushing the model to guess an action
    instead of asking or diagnosing. 'still' now counts only after a failed
    JARVIS turn or while the owner is restating himself."""

    REPORT = "I'm still having USB issues"

    def test_bare_still_report_is_not_frustrated(self):
        r = et.classify_emotion(self.REPORT, DAY)
        self.assertNotEqual(r.label, "frustrated", r.reason)

    def test_still_after_a_failed_turn_is_frustrated(self):
        r = et.classify_emotion(self.REPORT, DAY, prev_turn_failed=True)
        self.assertEqual(r.label, "frustrated", r.reason)

    def test_repeated_complaint_after_failed_turn_is_frustrated(self):
        r = et.classify_emotion(self.REPORT, DAY, prev_turn_failed=True,
                                prev_user_text="I'm having USB issues")
        self.assertEqual(r.label, "frustrated", r.reason)

    def test_still_while_restating_is_frustrated(self):
        # No failure flag -- the restatement alone is the context.
        r = et.classify_emotion("the usb hub is still dropping out", DAY,
                                prev_user_text="the usb hub keeps dropping out")
        self.assertEqual(r.label, "frustrated", r.reason)

    def test_unrelated_previous_line_does_not_arm_still(self):
        r = et.classify_emotion(self.REPORT, DAY,
                                prev_user_text="what's the weather today")
        self.assertNotEqual(r.label, "frustrated", r.reason)

    def test_other_frustration_triggers_are_unchanged(self):
        # No context supplied: every non-'still' trigger still fires alone.
        for text in ("I said open the file", "open it again",
                     "you keep getting it wrong", "that's wrong",
                     "for the last time open the file"):
            self.assertEqual(et.classify_emotion(text, DAY).label,
                             "frustrated", text)

    def test_frustrated_addendum_asks_or_diagnoses_instead_of_guessing(self):
        add = et.system_prompt_addendum("frustrated")
        self.assertNotIn("Do NOT explain. Act.", add)
        self.assertIn("clarifying question", add)
        self.assertIn("diagnostic", add)



class LoneSwearTests(unittest.TestCase):
    """v3.0.10: live 2026-10-29 six turns logged "[emotion] stressed
    (phrase=<swear> excl=0 clipped=False)". A lone swear word is not stress
    (VOICE_MOOD_SWEAR_ALONE_STRESSED False) and "say <X>" carries no mood
    (VOICE_MOOD_QUOTED_WORDS_IGNORED)."""

    def test_lone_swear_is_not_stressed(self):
        for text in ("You can pod my shit.", "well that's a damn shame"):
            with self.subTest(text=text):
                self.assertNotEqual(et.classify_emotion(text, DAY).label,
                                    "stressed")

    def test_say_request_is_not_stressed(self):
        for text in ("Jarvis, say fuck off.", "Jarvis, say shit!!"):
            with self.subTest(text=text):
                self.assertIsNone(et.classify_emotion(text, DAY).label)

    def test_stress_signs_still_count(self):
        self.assertEqual(et.classify_emotion("Stop it now!", DAY).label,
                         "stressed")
        self.assertEqual(et.classify_emotion("oh shit!", DAY).label,
                         "stressed")
        self.assertEqual(et.classify_emotion("ugh, this damn thing", DAY).label,
                         "stressed")
        loud = ProsodyHints(hour=14, rms=0.1, rms_baseline=0.02)
        self.assertEqual(
            et.classify_emotion("well that's a damn shame", loud).label,
            "stressed")
        fast = ProsodyHints(hour=14, speech_rate_wps=4.2)
        self.assertEqual(
            et.classify_emotion("well that's a damn shame", fast).label,
            "stressed")

    def test_quoted_words_carry_no_mood_at_all(self):
        # v3.0.10 review: excitement and tiredness in a quoted line do not
        # count either (the tone detector already returns None for these).
        for text in ("Say yes or no damn it",
                     "Jarvis say I love it, this is great",
                     "Repeat after me, I'm exhausted"):
            with self.subTest(text=text):
                self.assertIsNone(et.classify_emotion(text, DAY).label)

    def test_old_rules_behind_the_flags(self):
        with mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED", True):
            self.assertEqual(
                et.classify_emotion("You can pod my shit.", DAY).label,
                "stressed")
            with mock.patch("core.config.VOICE_MOOD_QUOTED_WORDS_IGNORED",
                            False):
                self.assertEqual(
                    et.classify_emotion("Jarvis, say fuck off.", DAY).label,
                    "stressed")


class WeakCueTests(unittest.TestCase):
    """TONE_WEAK_CUE_MAX_WORDS (2026-12-11): live 12-11 13:57:05 "[emotion]
    frustrated (phrase=again)" on a calm 30-word line, and 13:33:45 "[emotion]
    stressed (phrase=wait)" on a plain correction. One weak word is not a
    mood on its own. Synthetic text."""

    LONG = ("so I was thinking about getting into cycling again but my legs "
            "are sore and it is cold out so what do you think I should do")

    def test_long_calm_again_line_has_no_label(self):
        self.assertIsNone(et.classify_emotion(self.LONG, DAY).label)

    def test_correction_with_a_lone_wait_has_no_label(self):
        self.assertIsNone(
            et.classify_emotion("no wait i meant 5 minutes", DAY).label)
        self.assertIsNone(
            et.classify_emotion("wait, I meant the other folder", DAY).label)

    def test_real_stress_and_frustration_keep_their_labels(self):
        for text, label in (("Stop it now!", "stressed"),
                            ("Wait wait wait STOP!", "stressed"),
                            ("ugh, this damn thing", "stressed"),
                            ("wait, wait, I meant the other one", "stressed"),
                            ("I said open the file", "frustrated"),
                            ("do it again", "frustrated"),
                            ("open it again", "frustrated"),
                            (self.LONG + "!", "frustrated")):
            with self.subTest(text=text):
                self.assertEqual(et.classify_emotion(text, DAY).label, label)

    def test_a_lone_wait_with_a_loud_voice_is_still_stress(self):
        loud = ProsodyHints(hour=14, rms=0.9, rms_baseline=0.1)
        self.assertEqual(
            et.classify_emotion("no wait i meant 5 minutes", loud).label,
            "stressed")

    def test_zero_restores_the_single_word_rules(self):
        with mock.patch("core.config.TONE_WEAK_CUE_MAX_WORDS", 0):
            self.assertEqual(et.classify_emotion(self.LONG, DAY).label,
                             "frustrated")
            self.assertEqual(
                et.classify_emotion("no wait i meant 5 minutes", DAY).label,
                "stressed")


if __name__ == "__main__":
    unittest.main()
