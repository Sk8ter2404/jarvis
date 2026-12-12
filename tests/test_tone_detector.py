"""Tests for core.tone_detector — the pre-LLM tone classifier extracted from
the monolith. Pins the label priority, the cross-turn repetition signal (now a
parameter, not a conversation_history reach-in), the late-night wrap-around, and
the addendum text. This logic ran on every utterance with zero test coverage
before the extraction."""
import datetime
import unittest
from unittest import mock

import core.tone_detector as td


class DetectToneTests(unittest.TestCase):
    def test_none_for_empty(self):
        self.assertIsNone(td.detect_tone(""))
        self.assertIsNone(td.detect_tone("   "))

    def test_none_when_text_is_only_non_letters(self):
        # A non-empty utterance that reduces to "" after the letter-only clean
        # (digits / punctuation only) returns None, not a tone.
        self.assertIsNone(td.detect_tone("12345 !!! ..."))

    def test_prev_user_text_str_failure_is_swallowed(self):
        # detect_tone guards the cross-turn similarity check: if coercing/parsing
        # prev_user_text raises, it degrades to "not similar" rather than
        # propagating. A prev whose __str__ blows up exercises that except.
        class Boom:
            def __str__(self):
                raise ValueError("cannot stringify")

        # Plain neutral current text → without the (failed) similarity signal it
        # classifies as None; the point is that it does not raise. Pin the clock
        # to daytime: detect_tone's late-night fallback reads the real wall clock
        # with no arg, so an un-pinned neutral result flakes to 'late_night' when
        # CI runs at a late UTC hour (matches LateNightTests' pattern).
        with mock.patch.object(td, "_is_late_night_hour", return_value=False):
            self.assertIsNone(td.detect_tone("open the notes", prev_user_text=Boom()))

    def test_frustrated_repetition_phrase(self):
        self.assertEqual(td.detect_tone("I said turn it off"), "frustrated")

    def test_frustrated_cross_turn_repetition(self):
        # Shares a majority of content words with the previous utterance →
        # the user is restating → frustrated, even with no "I said" marker.
        self.assertEqual(
            td.detect_tone("turn off the lights",
                           prev_user_text="turn off the lights now"),
            "frustrated",
        )

    def test_excited_beats_stressed(self):
        self.assertEqual(td.detect_tone("this is amazing"), "excited")

    def test_stressed_on_swear(self):
        # A swear word with an exclamation mark is stress; alone it is not
        # (v3.0.10, VOICE_MOOD_SWEAR_ALONE_STRESSED False - see
        # LoneSwearTests).
        self.assertEqual(td.detect_tone("what the fuck is going on!"),
                         "stressed")

    def test_rushed_on_urgency(self):
        self.assertEqual(td.detect_tone("do it now please"), "rushed")

    def test_tired(self):
        self.assertEqual(td.detect_tone("i'm exhausted"), "tired")

    def test_playful(self):
        self.assertEqual(td.detect_tone("haha nice one"), "playful")


class LateNightTests(unittest.TestCase):
    def test_late_band_true(self):
        self.assertTrue(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 23, 0)))
        self.assertTrue(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 2, 0)))
        self.assertTrue(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 4, 59)))

    def test_late_band_false(self):
        self.assertFalse(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 14, 0)))
        self.assertFalse(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 21, 59)))
        self.assertFalse(td._is_late_night_hour(datetime.datetime(2026, 1, 1, 5, 0)))

    def test_neutral_text_late_night_fallback(self):
        # A neutral utterance with no tone signal falls back to 'late_night'
        # ONLY when the clock is in the band. _is_late_night_hour() reads the
        # wall clock with no arg here, so patch it to make the branch deterministic.
        # NIGHT_QUIET_ENABLED is patched on explicitly: a gitignored
        # user_settings.json with it off must not flip this test.
        from core import config as cfg
        with mock.patch.object(td, "_is_late_night_hour", return_value=True), \
             mock.patch.object(cfg, "NIGHT_QUIET_ENABLED", True, create=True):
            self.assertEqual(td.detect_tone("open the notes"), "late_night")

    def test_neutral_text_daytime_is_none(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False):
            self.assertIsNone(td.detect_tone("open the notes"))


class AddendumTests(unittest.TestCase):
    def test_empty_for_none_or_unknown(self):
        self.assertEqual(td._tone_system_addendum(None), "")
        self.assertEqual(td._tone_system_addendum("not_a_real_tone"), "")

    def test_stressed_hint(self):
        out = td._tone_system_addendum("stressed")
        self.assertIn("USER_TONE: stressed", out)
        self.assertIn("[Per-turn tone hint]", out)

    def test_frustrated_hint_asks_or_diagnoses_instead_of_guessing(self):
        out = td._tone_system_addendum("frustrated")
        self.assertIn("USER_TONE: frustrated", out)
        self.assertNotIn("Do NOT explain. Act.", out)
        self.assertIn("clarifying question", out)
        self.assertIn("diagnostic", out)


class ContextGatedStillTests(unittest.TestCase):
    """2026-09-29: 'still' was an urgency word, so a fault REPORT ("I'm still
    having USB issues") came out 'rushed', and 'frustrated' with any swear
    word attached. It now counts only after a failed turn or while the owner
    restates himself. The clock is pinned to daytime so a neutral result
    cannot flake to 'late_night' on a CI box running at a late UTC hour."""

    REPORT = "I'm still having USB issues"

    def setUp(self):
        p = mock.patch.object(td, "_is_late_night_hour", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def test_bare_still_report_is_neutral(self):
        self.assertIsNone(td.detect_tone(self.REPORT))

    def test_swear_plus_bare_still_is_not_frustrated(self):
        # 'still' no longer upgrades a swear word to frustrated. Since v3.0.10
        # a lone swear word is no tone at all (VOICE_MOOD_SWEAR_ALONE_STRESSED
        # False); with the old rule it is 'stressed'.
        self.assertIsNone(td.detect_tone("damn, I'm still having USB issues"))
        with mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED", True):
            self.assertEqual(
                td.detect_tone("damn, I'm still having USB issues"),
                "stressed")

    def test_still_after_a_failed_turn_is_frustrated(self):
        self.assertEqual(td.detect_tone(self.REPORT, prev_turn_failed=True),
                         "frustrated")

    def test_repeated_complaint_after_failed_turn_is_frustrated(self):
        self.assertEqual(
            td.detect_tone(self.REPORT, prev_user_text="I'm having USB issues",
                           prev_turn_failed=True),
            "frustrated")

    def test_other_triggers_are_unchanged(self):
        self.assertEqual(td.detect_tone("it's still not working"),
                         "frustrated")          # "still not" phrase, untouched
        self.assertEqual(td.detect_tone("I said turn it off"), "frustrated")
        self.assertEqual(td.detect_tone("do it now please"), "rushed")


class IsRestatementTests(unittest.TestCase):
    def test_majority_overlap_is_a_restatement(self):
        self.assertTrue(td.is_restatement("turn off the lights",
                                          "turn off the lights now"))

    def test_identical_line_is_not_a_restatement(self):
        # The caller's "previous" may be the current turn itself.
        self.assertFalse(td.is_restatement("turn off the lights",
                                           "Turn off the lights!"))

    def test_unrelated_or_missing_previous_is_not(self):
        self.assertFalse(td.is_restatement("open the notes",
                                           "what's the weather today"))
        self.assertFalse(td.is_restatement("open the notes", None))
        self.assertFalse(td.is_restatement("", "open the notes"))

    def test_unreadable_previous_is_not_and_does_not_raise(self):
        class Boom:
            def __str__(self):
                raise ValueError("cannot stringify")
        self.assertFalse(td.is_restatement("open the notes", Boom()))

    # 2026-09-29 live: consecutive DIFFERENT requests were "restatements"
    # because they shared what/is/it/the, so the owner came out frustrated
    # (a stressed voice + 15 min of proactive silence) on ordinary turns.
    def test_different_questions_sharing_fillers_are_not(self):
        for cur, prev in (
                ("what time is it", "what day is it"),
                ("is the robot vacuum docked", "is the robot vacuum charging"),
                ("send the robot vacuum out for a minute",
                 "is the robot vacuum docked"),
                ("what's the weather tomorrow", "what's the weather today"),
                ("how long until Friday", "how many days until Christmas"),
                ("what's the capital of Australia", "what time is it")):
            with self.subTest(cur=cur, prev=prev):
                self.assertFalse(td.is_restatement(cur, prev))

    def test_opposites_and_numbers_are_new_requests(self):
        for cur, prev in (
                ("turn on the desk lamp", "turn off the desk lamp"),
                ("turn the volume down", "turn the volume up"),
                ("open the garage door", "close the garage door"),
                ("set a timer for ten minutes", "set a timer for five minutes"),
                ("unlock the front door", "lock the front door")):
            with self.subTest(cur=cur, prev=prev):
                self.assertFalse(td.is_restatement(cur, prev))

    def test_real_restatements_still_count(self):
        for cur, prev in (
                ("turn off the lights now", "turn off the lights"),
                ("can you turn off the desk lamp", "turn off the desk lamp"),
                ("please just turn off the desk lamp", "turn off the desk lamp"),
                ("the usb hub is still dropping out",
                 "the usb hub keeps dropping out"),
                ("open my school notes folder", "open the school notes folder")):
            with self.subTest(cur=cur, prev=prev):
                self.assertTrue(td.is_restatement(cur, prev))

    def test_different_questions_are_not_frustrated(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False):
            self.assertIsNone(td.detect_tone("what time is it",
                                             prev_user_text="what day is it"))
            self.assertIsNone(td.detect_tone(
                "turn on the desk lamp", prev_user_text="turn off the desk lamp"))


class RepeatRequestTests(unittest.TestCase):
    """v2.0.140 live: "say that again" was classified 'frustrated' (its
    "again" is a repetition marker), so the reply turned terse and
    apologetic. Asking JARVIS to repeat himself means the owner did not hear:
    no tone, unless a real frustration marker is also present."""

    REPEATS = ("say that again", "Say that again?", "say it again please",
               "could you say that again, please", "can you repeat that",
               "repeat that", "Jarvis, repeat that", "repeat that again",
               "repeat what you just said", "come again?", "Pardon?",
               "pardon me", "I beg your pardon", "what was that",
               "what was that again", "what did you say",
               "what did you just say", "Sorry, I missed that.",
               "sorry, I didn't catch that", "I didn't hear you",
               "I didn't catch that, say it again", "wait, say that again",
               "Say that again!!")
    # A real marker alongside it: classified as before.
    STILL_FRUSTRATED = ("I said, say that again", "say that again, I told you",
                        "why do I have to say that again",
                        "say it again damn it", "I said turn it off",
                        "open it again", "do that again")

    def test_repeat_requests_are_neutral(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False):
            for text in self.REPEATS:
                with self.subTest(text=text):
                    self.assertTrue(td.is_repeat_request(text))
                    self.assertIsNone(td.detect_tone(text))
                    # Nor is asking twice a "restatement".
                    self.assertIsNone(td.detect_tone(
                        text, prev_user_text="can you say that again"))

    def test_late_night_fallback_still_applies(self):
        # Neutral like any other line: only the time-of-day register.
        with mock.patch.object(td, "_is_late_night_hour", return_value=True):
            self.assertEqual(td.detect_tone("say that again"), "late_night")

    def test_a_real_marker_still_counts(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False):
            for text in self.STILL_FRUSTRATED:
                with self.subTest(text=text):
                    self.assertFalse(td.is_repeat_request(text))
                    self.assertEqual(td.detect_tone(text), "frustrated")

    def test_not_repeat_requests(self):
        for text in ("what was that noise", "repeat after me",
                     "say hello", "sorry", "what", "pardon the mess", "",
                     None, 42, "louder", "slower please", "eh",
                     "sorry I wasn't listening"):
            with self.subTest(text=text):
                self.assertFalse(td.is_repeat_request(text))

    # Review TONE-2: common didn't-hear phrasings still came out
    # 'frustrated' (router 'stressed': 15 min of proactive silence, a light
    # dim, the deferential addendum), and the frustrated ones must stay so.
    MORE_REPEATS = ("would you mind saying that again",
                    "say that again, louder", "say that again slower",
                    "can you say that again but slower",
                    "say that last part again", "eh, say that again",
                    "what'd you say again",
                    "sorry I wasn't listening, say that again")
    MORE_FRUSTRATED = ("say that again, you idiot",
                       "that's wrong, say it again", "I said say that again",
                       "do it again", "try again, damn it",
                       "say it again damn it",
                       "no, say it again", "ugh, say that again")

    def test_more_didnt_hear_phrasings_are_neutral(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False), \
                mock.patch.object(td, "TONE_DETECTION_ENABLED", True):
            for text in self.MORE_REPEATS:
                with self.subTest(text=text):
                    self.assertTrue(td.is_repeat_request(text))
                    self.assertIsNone(td.detect_tone(text))

    def test_frustrated_repeats_stay_frustrated(self):
        with mock.patch.object(td, "_is_late_night_hour", return_value=False), \
                mock.patch.object(td, "TONE_DETECTION_ENABLED", True):
            for text in self.MORE_FRUSTRATED:
                with self.subTest(text=text):
                    self.assertFalse(td.is_repeat_request(text))
                    self.assertEqual(td.detect_tone(text), "frustrated")



class LoneSwearTests(unittest.TestCase):
    """v3.0.10 (VOICE_MOOD_SWEAR_ALONE_STRESSED False): live 2026-10-29
    18:53:36 a jokey line with one swear word was 'stressed', which muted
    proactive speech for 15 min and fired the lights reflex. A swear word
    needs another stress sign; "say <X>" carries no tone at all
    (VOICE_MOOD_QUOTED_WORDS_IGNORED)."""

    def setUp(self):
        p = mock.patch.object(td, "_is_late_night_hour", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def test_lone_swear_is_no_tone(self):
        for text in ("You can pod my shit.", "well that's a damn shame",
                     "what the fuck is going on"):
            with self.subTest(text=text):
                self.assertIsNone(td.detect_tone(text))

    def test_swear_with_another_sign_still_counts(self):
        self.assertEqual(td.detect_tone("what the fuck is going on!"),
                         "stressed")
        self.assertEqual(td.detect_tone("damn it, hurry up"), "frustrated")
        self.assertEqual(td.detect_tone("damn it, just do it!"), "stressed")

    def test_filler_urgency_with_a_swear_is_not_frustration(self):
        # v3.0.10 review: "just" / "now" / "finally" / "already" are filler;
        # live 2026-10-29 18:55:35 the first line came out frustrated.
        from core.voice_emotion import route_voice_emotion
        for text in ("I just want to say it, sir. Or if it's say shit.",
                     "Holy shit it finally works", "I just love this shit",
                     "now that is a damn good song",
                     "damn, already done? nice"):
            with self.subTest(text=text):
                self.assertNotIn(td.detect_tone(text),
                                 ("frustrated", "stressed"))
                self.assertNotEqual(route_voice_emotion(text)["mood"],
                                    "stressed")
        with mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED", True):
            self.assertEqual(td.detect_tone("Holy shit it finally works"),
                             "frustrated")
        self.assertEqual(td.detect_tone("stop it now!!"), "stressed")

    def test_old_rule_behind_the_flag(self):
        with mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED", True):
            self.assertEqual(td.detect_tone("You can pod my shit."),
                             "stressed")

    def test_quote_request_carries_no_tone(self):
        for text in ("Jarvis, say fuck off.", "say damn it!!",
                     "can you say shit", "I want you to say hell no!",
                     "repeat after me: bloody hell!",
                     "have the robot say fuck yes"):
            with self.subTest(text=text):
                self.assertTrue(td.is_quote_request(text))
                self.assertIsNone(td.detect_tone(text))

    def test_quote_request_off_is_the_old_path(self):
        with mock.patch("core.config.VOICE_MOOD_QUOTED_WORDS_IGNORED",
                        False),                 mock.patch("core.config.VOICE_MOOD_SWEAR_ALONE_STRESSED",
                           True):
            self.assertEqual(td.detect_tone("Jarvis, say fuck off."),
                             "stressed")

    def test_not_a_quote_request(self):
        for text in ("say that again, you idiot", "say it again damn it",
                     "I said say it", "damn it, say something",
                     "repeat yourself", "what did you say", "",
                     # v3.0.10 review: these quote no words
                     "Repeat the last command, damn it!",
                     "Read out the score, hurry up!",
                     "recite the poem", "pronounce it for me",
                     "Can you say something, damn it!"):
            with self.subTest(text=text):
                self.assertFalse(td.is_quote_request(text))
        self.assertEqual(td.detect_tone("Repeat the last command, damn it!"),
                         "stressed")
        self.assertEqual(td.detect_tone("Can you say something, damn it!"),
                         "stressed")
        self.assertFalse(td.is_quote_request(None))
        self.assertEqual(td.detect_tone("say it again damn it"),
                         "frustrated")


class WeakAgainCueTests(unittest.TestCase):
    """TONE_WEAK_CUE_MAX_WORDS (2026-12-11): live 12-11 13:57:05 a calm
    30-word typed line that said "running again" was tagged frustrated ->
    voice-mood stressed -> 15 minutes of proactive suppression. A bare
    'again' inside a long line with no other cue carries no tone; short lines
    and lines with a second cue are classified as before. Synthetic text."""

    LONG = ("so I was thinking about getting into cycling again but my legs "
            "are sore and it is cold out so what do you think I should do")

    def setUp(self):
        p = mock.patch.object(td, "_is_late_night_hour", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def test_long_calm_line_with_again_has_no_tone(self):
        self.assertIsNone(td.detect_tone(self.LONG))

    def test_long_calm_line_routes_casual_and_writes_nothing(self):
        from adapters.voice_mood_response import apply_voice_mood_response
        from core.voice_emotion import route_voice_emotion
        noon = datetime.datetime(2026, 12, 11, 12, 0).timestamp()
        route = route_voice_emotion(self.LONG, now=noon)
        self.assertEqual(route["mood"], "casual")
        saved = []
        out = apply_voice_mood_response(route, self.LONG,
                                        load_memory=lambda: {},
                                        save_memory=saved.append)
        self.assertEqual(out, "")
        self.assertEqual(saved, [])

    def test_short_or_cued_again_is_still_frustrated(self):
        for text in ("open it again", "do it again",
                     "why do I have to say that again",
                     "try again, damn it", "no, say it again",
                     "I said turn it off",
                     self.LONG + "!",
                     self.LONG.replace("cold out", "damn cold out")):
            with self.subTest(text=text):
                self.assertEqual(td.detect_tone(text), "frustrated")

    def test_zero_restores_the_single_word_rule(self):
        import core.config as cfg
        with mock.patch.object(cfg, "TONE_WEAK_CUE_MAX_WORDS", 0,
                               create=True):
            self.assertEqual(td.detect_tone(self.LONG), "frustrated")

    def test_config_default(self):
        import core.config as cfg
        self.assertEqual(cfg.TONE_WEAK_CUE_MAX_WORDS, 10)
        self.assertNotIn("again", td._REPETITION_PHRASES)


if __name__ == "__main__":
    unittest.main()
