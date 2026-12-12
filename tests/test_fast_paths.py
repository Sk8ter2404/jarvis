"""core/fast_paths.py: deterministic pre-LLM answers (2026-09-29).

Live evidence this pins (v2.0.115, typed turns):
  * "what did I just ask you" -> "You just asked me what you had previously
    asked me, sir." (the CURRENT utterance was recalled);
  * "what's my name" -> [ACTION: recognize_face] -> "I don't see a face right
    now, sir." (the configured owner name was ignored).

Generic fixtures only (a made-up owner "Alex"). Stdlib unittest, CI-safe: the
monolith is never imported (tests/monolith/test_monolith_fast_paths.py covers
the wiring).

    python -m unittest tests.test_fast_paths
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import unittest

from core import fast_paths as fp

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUE = dt.datetime(2026, 9, 29, 14, 56)


def _hist(*pairs):
    """[(user, assistant), ...] -> conversation_history shape."""
    out = []
    for user, assistant in pairs:
        out.append({"role": "user", "content": user})
        out.append({"role": "assistant", "content": assistant})
    return out


_PRIOR = _hist(("Jarvis, what's the capital of France?", "Paris, sir."))


class NameQuestionTests(unittest.TestCase):
    POSITIVE = ("what's my name", "What is my name?", "whats my name jarvis",
                "Jarvis, what's my name again?", "do you know my name",
                "do you remember my name", "do you know what my name is",
                "you know my name", "tell me my name", "say my name",
                "what am I called", "what's my first name")
    # "who am I" left this list in v2.0.148: it is now answered from the
    # configured name too (IdentityQuestionTests). The presence/recognition
    # questions below still never match: they stay a live camera look.
    NEGATIVE = ("who is this", "who am I looking at",
                "do you recognize me", "do you recognise me",
                "can you see me", "who's at the desk", "who's here",
                "what's my wife's name", "what's my username",
                "what's my wifi name", "my name is Alex",
                "what's my name on the account", "remember my name is Alex")

    def test_name_questions_match(self):
        for text in self.POSITIVE:
            with self.subTest(text=text):
                self.assertTrue(fp.is_name_question(text))
                self.assertEqual(
                    fp.match(text, now=TUE, owner_name="Alex"),
                    fp.FastAnswer("owner-name", "Your name is Alex, sir."))

    def test_identity_and_other_questions_never_match(self):
        for text in self.NEGATIVE:
            with self.subTest(text=text):
                self.assertFalse(fp.is_name_question(text))
                self.assertFalse(fp.is_identity_question(text))
                self.assertIsNone(fp.match(text, now=TUE, owner_name="Alex"))

    def test_no_configured_name_falls_through_and_invents_nothing(self):
        for name in ("", "   ", None):
            with self.subTest(name=name):
                self.assertIsNone(fp.name_reply(name))
                self.assertIsNone(fp.match("what's my name", now=TUE,
                                           owner_name=name))


class IdentityQuestionTests(unittest.TestCase):
    """v2.0.140 live: "who am I" -> recognize_face -> "I don't see a face
    right now, sir." with the owner's name configured. The v1.55 reason for
    the camera route (never CLAIM to see him when he is out of frame) is
    kept: the reply only names who JARVIS is set up for, and presence /
    recognition questions still go to the camera (NameQuestionTests.NEGATIVE)."""

    POSITIVE = (("who am I", "You're Alex, sir."),
                ("Who am I?", "You're Alex, sir."),
                ("Jarvis, who am I", "You're Alex, sir."),
                ("tell me who I am", "You're Alex, sir."),
                ("do you know who I am", "Of course, sir. You're Alex."),
                ("you know who I am", "Of course, sir. You're Alex."),
                ("do you remember who I am", "Of course, sir. You're Alex."))

    def test_identity_questions_answer_from_the_configured_name(self):
        for text, reply in self.POSITIVE:
            with self.subTest(text=text):
                self.assertTrue(fp.is_identity_question(text))
                self.assertFalse(fp.is_name_question(text))
                self.assertEqual(
                    fp.match(text, now=TUE, owner_name="Alex"),
                    fp.FastAnswer("owner-identity", reply))

    def test_the_reply_never_claims_a_sighting(self):
        for text, _reply in self.POSITIVE:
            got = fp.identity_reply(text, "Alex").lower()
            for word in ("see", "camera", "frame", "look", "recogni"):
                self.assertNotIn(word, got)

    def test_no_configured_name_falls_through_and_invents_nothing(self):
        for name in ("", "   ", None):
            with self.subTest(name=name):
                self.assertIsNone(fp.identity_reply("who am I", name))
                self.assertIsNone(fp.match("who am I", now=TUE,
                                           owner_name=name))

    def test_presence_questions_are_not_identity_questions(self):
        for text in ("who am I looking at", "who am I talking to",
                     "who am I speaking with", "who is this", "who's here",
                     "do you recognize me", "can you see me",
                     "do you know who this is", "who am I to you"):
            with self.subTest(text=text):
                self.assertFalse(fp.is_identity_question(text))
                self.assertIsNone(fp.match(text, now=TUE, owner_name="Alex"))


class RecallQuestionTests(unittest.TestCase):
    POSITIVE = (
        ("what did I just ask you", "ask"),
        ("What did I just ask?", "ask"),
        ("jarvis what did i just ask you again", "ask"),
        ("what did I ask you a moment ago", "ask"),
        ("do you remember what I just asked", "ask"),
        ("can you tell me what I just asked", "ask"),
        ("what did I just say", "say"),
        ("what was I just saying", "say"),
        ("what was the last thing I said", "say"),
        ("what was my last question", "question"),
        ("what was my previous question", "question"),
        ("repeat my last question", "question"),
        ("what was my last request", "request"),
        # "what'd" normalises to "whatd" (second review, F1 residual).
        ("what'd I just ask you", "ask"),
        ("what'd I just say", "say"),
    )
    NEGATIVE = ("what did I ask you yesterday", "what did we do yesterday",
                "what was I working on last night", "what did I miss",
                "what did you just say", "say that again", "do that again",
                "what's the date tomorrow", "ask me a question")

    def test_recall_questions_match_with_the_right_wording(self):
        for text, verb in self.POSITIVE:
            with self.subTest(text=text):
                self.assertEqual(fp.recall_verb(text), verb)
                got = fp.match(text, now=TUE, history=_PRIOR)
                self.assertEqual(got.kind, "last-utterance")
                self.assertIn('"what\'s the capital of France"', got.reply)
                self.assertTrue(got.reply.endswith(", sir."))

    def test_other_questions_are_not_recall(self):
        for text in self.NEGATIVE:
            with self.subTest(text=text):
                self.assertIsNone(fp.recall_verb(text))
                got = fp.match(text, now=TUE, history=_PRIOR)
                self.assertTrue(got is None or got.kind != "last-utterance")

    def test_reply_wording(self):
        self.assertEqual(
            fp.last_utterance_reply("what did I just ask you", _PRIOR),
            'You asked me: "what\'s the capital of France", sir.')
        self.assertEqual(
            fp.last_utterance_reply("what did I just say", _PRIOR),
            'You said: "what\'s the capital of France", sir.')
        self.assertEqual(
            fp.last_utterance_reply("what was my last question", _PRIOR),
            'Your last question was: "what\'s the capital of France", sir.')

    def test_nothing_earlier_is_said_honestly(self):
        boot_only = [{"role": "assistant", "content": "Good evening, sir."}]
        for hist in ([], boot_only):
            got = fp.match("what did I just ask you", now=TUE, history=hist)
            self.assertEqual(
                got.reply,
                "You haven't asked me anything else in this conversation "
                "yet, sir.")
        self.assertEqual(
            fp.last_utterance_reply("what was my last question", []),
            "There's no earlier question from you in this conversation, sir.")

    def test_loose_detection_for_the_action_path(self):
        for text in ("what did I just ask you", "user asked what they just asked",
                     "remind me what my last question was",
                     "what was the last thing I said to you"):
            with self.subTest(text=text):
                self.assertTrue(fp.is_last_utterance_question(text, loose=True))
        for text in ("what did we do yesterday", "what did I ask you last night",
                     "what was my last question on Monday",
                     "what did I work on this morning", "q", ""):
            with self.subTest(text=text):
                self.assertFalse(fp.is_last_utterance_question(text, loose=True))


class PriorUtteranceTests(unittest.TestCase):
    def test_the_current_utterance_is_never_recalled(self):
        # The fast path runs BEFORE the turn is appended: history holds only
        # earlier turns, so the newest user entry is the prior one.
        self.assertEqual(fp.prior_owner_utterance(_PRIOR),
                         "what's the capital of France")
        # The LLM path appends the current turn first: skip_newest drops it.
        recorded = _PRIOR + _hist(
            ("remind me what my last question was",
             "[ACTION: session_memory_recall, remind me what my last "
             "question was]"))
        self.assertTrue(fp.recall_turn_recorded(recorded))
        self.assertEqual(fp.prior_owner_utterance(recorded, skip_newest=True),
                         "what's the capital of France")

    def test_asking_twice_recalls_the_real_question(self):
        hist = _PRIOR + _hist(
            ("what did I just ask you",
             'You asked me: "what\'s the capital of France", sir.'))
        got = fp.match("what did I just ask you", now=TUE, history=hist)
        self.assertEqual(got.reply,
                         'You asked me: "what\'s the capital of France", sir.')

    def test_recall_turn_recorded_only_with_the_action_token_after_it(self):
        # Pre-LLM paths (chain resolver / controlled mode): the current turn
        # is NOT in the history, so nothing may be skipped.
        self.assertFalse(fp.recall_turn_recorded(_PRIOR))
        self.assertFalse(fp.recall_turn_recorded([]))
        self.assertFalse(fp.recall_turn_recorded(None))
        followup = _PRIOR + [
            {"role": "user", "content": "what did I just ask"},
            {"role": "assistant", "content": "One moment, sir."},
            {"role": "assistant",
             "content": "[ACTION: session_memory_recall, what did I just ask]"}]
        self.assertTrue(fp.recall_turn_recorded(followup))

    def test_non_user_and_malformed_entries_are_ignored(self):
        hist = [{"role": "user", "content": "open the project notes"},
                {"role": "assistant", "content": "Done, sir."},
                {"role": "user", "content": ["not", "a", "string"]},
                {"role": "user", "content": "   "},
                "garbage", None,
                {"role": "system", "content": "sys"}]
        self.assertEqual(fp.prior_owner_utterance(hist),
                         "open the project notes")

    def test_long_utterances_are_trimmed_for_speech(self):
        hist = _hist(("word " * 100, "ok"))
        got = fp.prior_owner_utterance(hist)
        self.assertLessEqual(len(got), 200)
        self.assertTrue(got.endswith("..."))

    def test_wake_phrases_and_first_recall_questions_are_skipped(self):
        hist = _PRIOR + _hist(
            ("Jarvis", "Yes, sir?"),
            ("what was the first thing I asked you",
             'The first thing you asked me this session was: "x", sir.'),
            ("hey Jarvis, wake up", "At your service, sir."))
        self.assertEqual(fp.prior_owner_utterance(hist),
                         "what's the capital of France")


# The live session (v2.0.140): the first owner turn was "what's 12 times 12".
_SESSION = ["Jarvis", "what did I just ask you", "what's 12 times 12",
            "open the project notes"]


class FirstUtteranceRecallTests(unittest.TestCase):
    """v2.0.140 live: "what was the first thing I asked you in this
    conversation" -> session_memory_recall -> "no access". It is answered
    from the session's opening owner utterances the monolith records."""

    POSITIVE = (
        ("what was the first thing I asked you in this conversation", "ask"),
        ("what was the first thing I asked you today", "ask"),
        ("What was the first thing I asked?", "ask"),
        ("what did I ask you first", "ask"),
        ("what did I ask first this session", "ask"),
        ("what did I first ask you", "ask"),
        ("do you remember what I asked you first", "ask"),
        ("can you tell me the first thing I asked", "ask"),
        ("what was the very first thing I said to you", "say"),
        ("what was the first thing I told you", "say"),
        ("what was my first question", "question"),
        ("what was my first request today", "request"),
        ("what'd I ask you first", "ask"),
    )
    NEGATIVE = ("what was the first thing I asked you yesterday",
                "what did I ask you first last night",
                "what's the first thing on my list",
                "what was the first thing on the agenda",
                "first things first", "ask me first",
                "what did I just ask you", "what was my last question")

    def test_first_recall_questions_match(self):
        for text, verb in self.POSITIVE:
            with self.subTest(text=text):
                self.assertEqual(fp.first_recall_verb(text), verb)
                self.assertTrue(fp.is_first_utterance_question(text))
                got = fp.match(text, now=TUE, history=_PRIOR,
                               session_turns=_SESSION)
                self.assertEqual(got.kind, "first-utterance")
                self.assertIn('"what\'s 12 times 12"', got.reply)
                self.assertTrue(got.reply.endswith(", sir."))

    def test_live_reply(self):
        self.assertEqual(
            fp.match("what was the first thing I asked you in this "
                     "conversation", now=TUE, session_turns=_SESSION),
            fp.FastAnswer(
                "first-utterance",
                'The first thing you asked me this session was: "what\'s 12 '
                'times 12", sir.'))

    def test_other_questions_are_not_first_recall(self):
        for text in self.NEGATIVE:
            with self.subTest(text=text):
                self.assertIsNone(fp.first_recall_verb(text))
                got = fp.match(text, now=TUE, history=_PRIOR,
                               session_turns=_SESSION)
                self.assertTrue(got is None or got.kind != "first-utterance")

    def test_skips_wake_phrases_and_recall_questions(self):
        self.assertEqual(fp.first_owner_utterance(_SESSION),
                         "what's 12 times 12")
        self.assertEqual(
            fp.first_owner_utterance(["hey Jarvis", "Jarvis, wake up",
                                      "what did I ask you first",
                                      "Jarvis, open the project notes."]),
            "open the project notes")

    def test_nothing_earlier_is_said_honestly(self):
        for turns in ([], ["Jarvis"], ["what was the first thing I asked"]):
            with self.subTest(turns=turns):
                self.assertEqual(
                    fp.match("what was the first thing I asked", now=TUE,
                             session_turns=turns).reply,
                    "You haven't asked me anything else this session yet, "
                    "sir.")

    def test_unknown_session_falls_through(self):
        # No session record supplied (None): unknown, so the LLM answers.
        self.assertIsNone(fp.match("what was the first thing I asked you",
                                   now=TUE, history=_PRIOR))
        self.assertIsNone(fp.first_owner_utterance(None))
        self.assertIsNone(fp.first_owner_utterance("not a list"))

    def test_history_is_never_used_for_the_first_thing(self):
        # conversation_history may hold a previous process's tail (blue-green
        # handoff) or be trimmed: the answer comes from session_turns only.
        got = fp.match("what did I ask you first", now=TUE,
                       history=_hist(("an older process's question", "ok")),
                       session_turns=["what's 12 times 12"])
        self.assertIn("what's 12 times 12", got.reply)
        self.assertNotIn("older", got.reply)

    def test_loose_detection_for_the_action_path(self):
        for text in ("user wants the first thing they asked",
                     "the first question I asked today",
                     "what I asked you first"):
            with self.subTest(text=text):
                self.assertTrue(fp.is_first_utterance_question(text,
                                                               loose=True))
        for text in ("the first thing I asked you yesterday",
                     "what did I ask you last night", "first class", ""):
            with self.subTest(text=text):
                self.assertFalse(fp.is_first_utterance_question(text,
                                                                loose=True))


class RecallSkipRuleTests(unittest.TestCase):
    """Review F1 / F2: recall skipped any STORED utterance the LOOSE action-
    argument detectors matched, i.e. anything mentioning "first thing",
    "first message", "last message" or "just say". So "what did I just ask
    you" skipped "what's the first thing on my calendar today" (a regression
    from v2.0.140) and "what was the first thing I asked you" named the
    SECOND utterance. Stored utterances are judged by a tight detector that
    needs a recall lead AND the owner as the one who asked."""

    # Real requests that merely mention first / last / just: recalled.
    REAL = ("what's the first thing on my calendar today",
            "read me the first message in my inbox",
            "remind me to call mom first thing in the morning",
            "what should I do first thing tomorrow",
            "tell me first how the weather looks",
            "what was the first question on the exam",
            "what is the first thing I should do today",
            "read me my last message", "what did the caller just say",
            "cancel my last command", "undo my last request")
    # Recall questions (strict or paraphrased): skipped. The last four were
    # skipped by the base's loose rule and recalled verbatim after the first
    # fix (second review, F1 residual): "what'd" normalises to "whatd", and
    # the yes/no and "go back to" forms have no "what" at all.
    RECALL = ("what did I just ask you", "what was the first thing I asked",
              "remind me what my last question was",
              "what was the last thing I said",
              "what did I ask you at the start of today",
              "what's the earliest thing I asked you today",
              "what did I ask you when you started up",
              "what was my opening question",
              "what'd I just ask you", "what'd I just say",
              "did I just ask you something", "go back to my last question")

    def test_real_requests_are_not_recall_questions(self):
        for text in self.REAL:
            with self.subTest(text=text):
                self.assertFalse(fp._skip_for_recall(text))
                self.assertFalse(fp.is_stored_recall_question(text))

    def test_recall_questions_are_skipped(self):
        for text in self.RECALL:
            with self.subTest(text=text):
                self.assertTrue(fp._skip_for_recall(text))

    def test_just_asked_recalls_a_real_first_thing_request(self):
        # F1 repro (base v2.0.140 answered these; the batch skipped them).
        hist = _hist(("set a timer for five minutes", "Timer set, sir."),
                     ("what's the first thing on my calendar today",
                      "A stand-up at nine, sir."))
        self.assertEqual(
            fp.match("what did I just ask you", now=TUE, history=hist).reply,
            'You asked me: "what\'s the first thing on my calendar today", '
            'sir.')
        for text in self.REAL:
            with self.subTest(text=text):
                got = fp.match("what did I just ask you", now=TUE,
                               history=_hist((text, "Done, sir.")))
                self.assertEqual(got.reply, f'You asked me: "{text}", sir.')
                # The LLM route shares the same rule.
                self.assertEqual(
                    fp.last_utterance_reply(
                        "the last thing the user asked",
                        _hist((text, "Done, sir."),
                              ("what did I just ask you",
                               "[ACTION: session_memory_recall]")),
                        skip_newest=True),
                    f'You asked me: "{text}", sir.')

    def test_just_asked_skips_contracted_and_yes_no_recall_questions(self):
        # Second-review repro: each of these was recalled as "the thing you
        # just asked" (base v2.0.140 skipped them and recalled the lamp).
        for q in ("what'd I just ask you", "what'd I just say",
                  "did I just ask you something",
                  "go back to my last question"):
            with self.subTest(q=q):
                hist = _hist(("turn on the desk lamp", "Done, sir."),
                             (q, "..."))
                self.assertEqual(
                    fp.match("what did I just ask you", now=TUE,
                             history=hist).reply,
                    'You asked me: "turn on the desk lamp", sir.')
                # The action path (skip_newest) shares the rule.
                self.assertEqual(
                    fp.last_utterance_reply(
                        "what did I just ask you",
                        hist + _hist(("what did I just ask you",
                                      "[ACTION: session_memory_recall]")),
                        skip_newest=True),
                    'You asked me: "turn on the desk lamp", sir.')
        # "what'd I just ask you" is now answered on the fast path itself.
        self.assertEqual(
            fp.match("what'd I just ask you", now=TUE,
                     history=_hist(("turn on the desk lamp", "Done, sir."))),
            fp.FastAnswer("last-utterance",
                          'You asked me: "turn on the desk lamp", sir.'))

    def test_first_thing_recalls_a_real_first_request(self):
        # F2 repro: the record used to skip these and name the SECOND
        # utterance (or say nothing was asked).
        self.assertEqual(
            fp.first_owner_utterance(
                ["what's the first thing on my calendar today",
                 "turn on the desk lamp"]),
            "what's the first thing on my calendar today")
        self.assertEqual(
            fp.first_owner_utterance(["read me the first message in my inbox"]),
            "read me the first message in my inbox")
        self.assertEqual(
            fp.first_owner_utterance(["read me my last message",
                                      "open spotify"]),
            "read me my last message")
        self.assertEqual(
            fp.match("what was the first thing I asked you", now=TUE,
                     session_turns=["read me the first message in my inbox"]
                     ).reply,
            'The first thing you asked me this session was: "read me the '
            'first message in my inbox", sir.')

    def test_loose_first_needs_the_asking(self):
        # F3: the action path's paraphrase detector took ANY "first thing",
        # so work-history questions lost the session index.
        for text in ("what was the first thing I worked on today",
                     "what was the first thing we did today",
                     "first thing I did today",
                     "what was the first thing we talked about today",
                     "what's the first thing on my calendar today"):
            with self.subTest(text=text):
                self.assertFalse(
                    fp.is_first_utterance_question(text, loose=True))
        # Second review (F3 residual): someone ELSE asking or saying first
        # is not the owner's first utterance either — JARVIS ("you"), a
        # third party, or a bare pronoun with no user named.
        for text in ("the first thing you said to me today",
                     "what did you tell me first", "what the doctor said first",
                     "first question you asked me today",
                     "what was the first thing you said",
                     "what did my mom say first", "first thing he told me",
                     "the first message they sent"):
            with self.subTest(text=text):
                self.assertFalse(
                    fp.is_first_utterance_question(text, loose=True))
        for text in ("the first thing the user asked today",
                     "first thing I asked", "the user's first question this "
                     "session", "his first request", "what I asked you first",
                     "the earliest thing I asked", "what did the user say first",
                     "user wants the first thing he asked"):
            with self.subTest(text=text):
                self.assertTrue(
                    fp.is_first_utterance_question(text, loose=True))

    def test_after_a_handoff_nothing_asked_is_never_claimed(self):
        # F6 repro: the history holds the previous process's tail, the record
        # only the current question. Never "you haven't asked me anything",
        # and never a tail line passed off as the first thing either.
        tail = _hist(("set a timer for ten minutes", "Timer set, sir."))
        q = "what was the first thing I asked you today"
        got = fp.match(q, now=TUE, history=tail, session_turns=[q])
        self.assertEqual(got, fp.FastAnswer(
            "first-utterance",
            "I no longer have the start of this session on record, sir."))
        # With a carried-over record the real first thing is named.
        got = fp.match(q, now=TUE, history=tail,
                       session_turns=["what's 12 times 12", q])
        self.assertIn('"what\'s 12 times 12"', got.reply)
        # With no history either, "nothing earlier" is still the answer.
        self.assertEqual(
            fp.match(q, now=TUE, history=[], session_turns=[q]).reply,
            "You haven't asked me anything else this session yet, sir.")

    def test_a_lost_start_never_names_a_later_turn(self):
        # Second review (F5/F6 residual): after a forget / reset purged the
        # first utterance (or a handoff came without it), the monolith
        # latches session_start_lost; the next ordinary utterance in the
        # record must never be recited as the first thing he asked.
        unknown = "I no longer have the start of this session on record, sir."
        q = "what was the first thing I asked you"
        self.assertEqual(
            fp.match(q, now=TUE, history=[],
                     session_turns=["turn on the desk lamp"],
                     session_start_lost=True),
            fp.FastAnswer("first-utterance", unknown))
        self.assertEqual(
            fp.first_utterance_reply(q, ["turn on the desk lamp"],
                                     start_lost=True), unknown)
        # Not latched: the record is the answer, as before.
        self.assertIn('"turn on the desk lamp"', fp.match(
            q, now=TUE, session_turns=["turn on the desk lamp"]).reply)
        # Only a real True latches (a stray truthy value never does).
        self.assertIn('"turn on the desk lamp"', fp.match(
            q, now=TUE, session_turns=["turn on the desk lamp"],
            session_start_lost="yes").reply)


class WakeOnlyTests(unittest.TestCase):
    def test_wake_phrases(self):
        for text in ("Jarvis", "Jarvis.", "hey Jarvis", "OK Jarvis",
                     "Jarvis, wake up", "wake up", "are you there",
                     "Jarvis, are you there?", "hey jarvis you there"):
            with self.subTest(text=text):
                self.assertTrue(fp.is_wake_only(text))
        for text in ("Jarvis, open the notes", "hello", "wake me up at 7",
                     "are you there yet", "", None, 42):
            with self.subTest(text=text):
                self.assertFalse(fp.is_wake_only(text))

    def test_a_wake_behind_lead_interjections(self):
        # 2026-10-01: the wake-word gate admits "Um, Jarvis" (core.wake_prefix,
        # word 1-3); recall must skip it like a bare "Jarvis", not recite it.
        for text in ("Um, Jarvis.", "So Jarvis", "what jarvis?",
                     "uh okay Jarvis, are you there?", "Alright Jarvis, wake up"):
            with self.subTest(text=text):
                self.assertTrue(fp.is_wake_only(text))
        for text in ("Um, Jarvis, open the notes", "I asked Jarvis",
                     "so um uh Jarvis"):
            with self.subTest(text=text):
                self.assertFalse(fp.is_wake_only(text))
        hist = [{"role": "user", "content": "open the project notes"},
                {"role": "assistant", "content": "Done, sir."},
                {"role": "user", "content": "Um, Jarvis."},
                {"role": "assistant", "content": "Yes, sir?"}]
        self.assertEqual(fp.prior_owner_utterance(hist),
                         "open the project notes")


class MatchTests(unittest.TestCase):
    def test_date_questions_route_through_date_math(self):
        self.assertEqual(
            fp.match("what's the date tomorrow", now=TUE),
            fp.FastAnswer("date",
                          "Tomorrow is Wednesday, September 30, 2026, sir."))
        self.assertEqual(fp.match("how many days until christmas",
                                  now=TUE).kind, "days-until")

    def test_no_clock_means_no_date_answers(self):
        self.assertIsNone(fp.match("what's the date tomorrow", now=None))
        self.assertIsNone(fp.match("what time is it in London", now=None))

    def test_next_weekday_routes_through_date_math(self):
        # v2.0.140 live: "what's the date next Monday" -> "September 29th"
        self.assertEqual(
            fp.match("what's the date next Monday", now=TUE),
            fp.FastAnswer("date-of", "Next Monday is October 5, 2026, sir."))

    def test_world_clock_questions_route_through_world_clock(self):
        try:
            from zoneinfo import ZoneInfo
            now = dt.datetime(2026, 9, 29, 22, 17,
                              tzinfo=ZoneInfo("America/Chicago"))
        except Exception:   # pragma: no cover - no zone data
            self.skipTest("no IANA time zone data")
        self.assertEqual(
            fp.match("what time is it in London", now=now),
            fp.FastAnswer("world-clock", "It's 4:17 AM in London, sir. "
                                         "That's Wednesday there."))
        # An unknown place is left to the normal turn.
        self.assertIsNone(fp.match("what time is it in Narnia", now=now))

    def test_commands_fall_through(self):
        for text in ("remind me tomorrow to call the office",
                     "what's the weather tomorrow", "play music until friday",
                     "open the garage notes", "", None, 42):
            with self.subTest(text=text):
                self.assertIsNone(fp.match(text, now=TUE, history=_PRIOR,
                                           owner_name="Alex"))

    def test_never_raises(self):
        # A broken history object still yields an answer or None, never a raise.
        got = fp.match("what did I just ask you", now=TUE, history=object())
        self.assertIsNone(got)


class ConfigAndSettingsWiringTests(unittest.TestCase):
    """FAST_PATHS_ENABLED is wired like PROCESSING_FILLER_ENABLED: a
    core/config.py literal, a Settings-GUI schema row and the example json."""

    def _config_literals(self):
        with open(os.path.join(_ROOT, "core", "config.py"),
                  encoding="utf-8") as fh:
            src = fh.read()
        lits = {}
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and isinstance(node.value,
                                                           ast.Constant):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        lits[tgt.id] = node.value.value
        return src, lits

    def test_config_default_is_on_and_says_when_it_applies(self):
        src, lits = self._config_literals()
        self.assertIs(lits["FAST_PATHS_ENABLED"], True)
        head = src[:src.index("\nFAST_PATHS_ENABLED = True")]
        block = head[head.rindex("\n\n"):].strip().splitlines()
        self.assertTrue(block and all(ln.startswith("#") for ln in block),
                        block)
        self.assertIn("on the next start",
                      " ".join(ln.lstrip("# ") for ln in block))

    def test_settings_schema_row_and_example_json(self):
        import importlib.util
        path = os.path.join(_ROOT, "tools", "settings_window.py")
        spec = importlib.util.spec_from_file_location("sw_fast_paths", path)
        sw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sw)
        row = sw.SCHEMA["FAST_PATHS_ENABLED"]
        self.assertEqual(row["type"], "bool")
        self.assertIs(row["default"], True)
        self.assertIn("next start", row["help"])
        self.assertIn("FAST_PATHS_ENABLED", sw.persisted_keys())
        with open(os.path.join(_ROOT, "tools", "user_settings.example.json"),
                  encoding="utf-8") as fh:
            self.assertIs(json.load(fh)["FAST_PATHS_ENABLED"], True)


class PromptGuardTests(unittest.TestCase):
    def test_cloud_prompt_keeps_whats_my_name_off_the_camera(self):
        from core import prompts
        text = prompts.PC_CONTROL_PROMPT
        face = text.index("FACE RECOGNITION")
        guard = text.index("\"What's my name\" is NOT a camera look", face)
        # It sits inside the face-recognition block, after the identity rule.
        self.assertLess(text.index("IDENTITY + PRESENCE ARE A LIVE CAMERA LOOK",
                                   face), guard)
        self.assertIn("Never guess a name.", text[guard:guard + 200])



class TimerListRequestTests(unittest.TestCase):
    """2026-10-01: "list_timers can make things up" — a whole-utterance
    timer question is answered from the timer store by the monolith's
    _run_timer_list_shortcut, never by the model. These pin the classifier."""

    def test_timer_list_questions(self):
        for q in ("what timers do I have", "what timers are running",
                  "list my timers", "show me my timers", "Jarvis, any timers?",
                  "any timers running", "do I have any timers set",
                  "are there any reminders", "what reminders do I have",
                  "check my timers please", "how much time is left on my timer",
                  "how long is left on the tea timer",
                  "what's left on my timer", "when does my timer go off"):
            with self.subTest(q=q):
                self.assertTrue(fp.is_timer_list_request(q))

    def test_not_timer_list_questions(self):
        for q in ("set a timer for 5 minutes", "cancel my timer",
                  "remind me in 10 minutes to stretch", "what time is it",
                  "what times does the store open", "list my schedules",
                  "kill all timers", "", None):
            with self.subTest(q=q):
                self.assertFalse(fp.is_timer_list_request(q))

    def test_match_never_answers_it_itself(self):
        # The answer is the live timer store's; match() is pure.
        self.assertIsNone(fp.match("what timers do I have"))

    def test_live_20261028_timer_questions(self):
        # Live 17:55:44 / 18:03:33: both went through the model.
        for q in ("How long is left on that timer?",
                  "Do I have any timers or reminders running?",
                  "any reminders or timers", "what timers and reminders do I have",
                  "how much time is left on this timer",
                  "when does that timer go off"):
            with self.subTest(q=q):
                self.assertTrue(fp.is_timer_list_request(q))
        for q in ("how long is left", "set a timer and a reminder",
                  "cancel that timer", "how long is left on the print"):
            with self.subTest(q=q):
                self.assertFalse(fp.is_timer_list_request(q))


class TimerLeftFollowupTests(unittest.TestCase):
    """Live 2026-12-11 13:40: "how much time is left on that" (no timer
    noun) went to the model, which invented a time left; the follow-up then
    apologised and listed the timers. Right after a timer turn it is a timer
    question; after anything else it is not."""

    TIMER_TURN = _hist(("set a timer for 10 minutes",
                        "Right away, sir. [ACTION: set_timer, 10 minutes]"))
    PRINT_TURN = _hist(("how is the print doing",
                        "The print is 40 percent done, sir. "
                        "[ACTION: print_status]"))

    def test_after_a_timer_turn(self):
        for q in ("how much time is left on that", "How much time is left?",
                  "how long is left on it", "how much time do I have left",
                  "how long till it goes off", "Jarvis, how long is left",
                  # Review 2026-12-11: contractions and "longer".
                  "How much time's left on that?", "how long's left",
                  "how much time's left", "How much longer on that?",
                  "how much longer"):
            with self.subTest(q=q):
                self.assertTrue(fp.is_timer_left_followup(q, self.TIMER_TURN))
        listed = _hist(("what timers do I have",
                        "One timer is running, sir: number 1, in 4 minutes."))
        self.assertTrue(fp.is_timer_left_followup(
            "how much time is left on that", listed))

    def test_not_after_other_turns(self):
        for hist in (self.PRINT_TURN, [], _PRIOR, None):
            with self.subTest(hist=hist):
                self.assertFalse(fp.is_timer_left_followup(
                    "how much time is left on that", hist))

    def test_not_other_questions(self):
        for q in ("how much time is left on the print", "set a timer",
                  "cancel that", "how long is the movie", "", None):
            with self.subTest(q=q):
                self.assertFalse(fp.is_timer_left_followup(q, self.TIMER_TURN))

    def test_the_noun_form_still_matches_the_list_grammar(self):
        self.assertTrue(fp.is_timer_list_request(
            "how much time is left on the timer"))


class TimerAskWithoutDurationTests(unittest.TestCase):
    """Live 2026-12-11 13:51: "set a timer for" (no duration) got a stray
    list_timers and "No timers are running, sir". Ask how long instead."""

    def test_asks_how_long(self):
        for q in ("set a timer for", "set a timer", "Jarvis, can you set a timer",
                  "Set a timer for.", "start a timer", "could you set me a timer",
                  "please set a timer for"):
            with self.subTest(q=q):
                hit = fp.match(q)
                self.assertIsNotNone(hit, q)
                self.assertEqual(hit.kind, "timer-ask-duration")
                self.assertTrue(hit.reply.endswith("?"))

    def test_a_duration_or_another_ask_is_not_taken(self):
        for q in ("set a timer for 5 minutes", "set a timer for five",
                  "set a timer for the oven", "what timers do I have",
                  "set an alarm for", "set a reminder", "cancel the timer"):
            with self.subTest(q=q):
                hit = fp.match(q)
                self.assertTrue(hit is None or hit.kind != "timer-ask-duration",
                                q)
                self.assertFalse(fp.is_timer_ask_without_duration(q))


class AlarmListRequestTests(unittest.TestCase):
    """2026-11-12: the alarm twin of the timer list. A whole-utterance alarm
    question is answered from the alarm store by the monolith's
    _run_alarm_list_shortcut, never by the model from memory."""

    def test_alarm_list_questions(self):
        for q in ("what alarms do I have", "Jarvis, is my alarm set?",
                  "when is my alarm", "do I have any alarms set",
                  "list my alarms", "show me my alarms", "any alarms",
                  "what time is my alarm set for", "is the alarm still on",
                  "when does my alarm go off", "do I have an alarm set"):
            with self.subTest(q=q):
                self.assertTrue(fp.is_alarm_list_request(q))

    def test_not_alarm_list_questions(self):
        for q in ("set an alarm for 7", "cancel my alarm", "wake me at 7",
                  "do I have any timers or alarms", "what is an alarm",
                  "what alarms should I set", "is the fire alarm going off",
                  "stop the alarm", "what timers do I have", "", None):
            with self.subTest(q=q):
                self.assertFalse(fp.is_alarm_list_request(q))

    def test_neither_list_takes_the_other(self):
        self.assertFalse(fp.is_timer_list_request("what alarms do I have"))
        self.assertFalse(fp.is_alarm_list_request("what timers do I have"))
        self.assertIsNone(fp.match("what alarms do I have"))


class CapabilityQuestionTests(unittest.TestCase):
    """Live 2026-10-28 18:02 "What can you do for me?" got the model's own
    improvised list; it is now a fixed overview of the real skills."""

    def test_capability_questions(self):
        for q in ("What can you do for me?", "Jarvis, what can you do?",
                  "what else can you do", "what are your capabilities",
                  "what are you capable of", "what can you help me with",
                  "what kind of things can you do"):
            with self.subTest(q=q):
                self.assertTrue(fp.is_capability_question(q))
                hit = fp.match(q)
                self.assertEqual(hit.kind, "capabilities")

    def test_requests_are_not_capability_questions(self):
        for q in ("what can you do about the noise",
                  "what can you do with this file", "can you do that",
                  "what did you do", "what are you doing", "", None):
            with self.subTest(q=q):
                self.assertFalse(fp.is_capability_question(q))

    def test_reply_names_only_backed_skills(self):
        full = fp.capability_reply()
        self.assertTrue(full.startswith("Quite a bit, sir: I can "))
        for phrase, _ in fp._CAPABILITY_PARTS:
            self.assertIn(phrase, full)
        some = fp.capability_reply({"set_timer", "web_search"})
        self.assertEqual(some, "Quite a bit, sir: I can set timers and "
                               "reminders, and search the web and your own "
                               "files. Ask for any of it by name.")
        self.assertNotIn("printer", some)
        self.assertIn("by name", fp.capability_reply(set()))

    def test_review_f9_a_phrase_needs_its_own_backing(self):
        # server_status is registered on every install (host or not) and
        # system_pulse alone used to keep "check this PC and the home server";
        # see_screen alone kept "...or through the cameras".
        from unittest import mock
        import core.config as cfg
        with mock.patch.object(cfg, "SERVER_WATCH_HOST", "", create=True), \
                mock.patch.dict(fp._CAPABILITY_GATES,
                                {"sort and draft your email": lambda: True}):
            said = fp.capability_reply({"system_pulse", "see_screen",
                                        "draft_reply", "server_status"})
        self.assertIn("check this PC", said)
        self.assertIn("look at your screen", said)
        self.assertNotIn("server", said)
        self.assertNotIn("camera", said)
        self.assertEqual(said, "Quite a bit, sir: I can sort and draft your "
                               "email, check this PC, and look at your screen. "
                               "Ask for any of it by name.")

    def test_review_f9_server_and_cameras_when_set_up(self):
        from unittest import mock
        import core.config as cfg
        names = {"system_pulse", "server_status", "see_screen", "look_around"}
        with mock.patch.object(cfg, "SERVER_WATCH_HOST", "nas.example",
                               create=True):
            said = fp.capability_reply(names)
            self.assertIn("check on the home server", said)
            self.assertIn("look through the cameras", said)
            # ...but the host alone is not enough without the action.
            self.assertNotIn("home server",
                             fp.capability_reply({"system_pulse"}))

    def test_every_backing_name_is_a_real_registration(self):
        # Each phrase must stay true: its action names exist in the source.
        import glob
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = ""
        for path in ([os.path.join(root, "bobert_companion.py")]
                     + glob.glob(os.path.join(root, "skills", "*.py"))
                     + glob.glob(os.path.join(root, "core", "*.py"))):
            try:
                with open(path, encoding="utf-8") as fh:
                    src += fh.read()
            except OSError:
                pass
        if "def _run_voice_shortcuts" not in src:
            self.skipTest("monolith source not present")
        for phrase, names in fp._CAPABILITY_PARTS:
            with self.subTest(phrase=phrase):
                self.assertTrue(any(f'"{n}"' in src for n in names), names)


class CapabilitySignInTests(unittest.TestCase):
    """Live 2026-11-17 00:23:25 "what can you do" offered "read your
    calendar" and "sort and draft your email": both skills REGISTER on every
    install, and neither a Microsoft nor a Gmail sign-in was on disk, so
    every such ask then failed. Each phrase now also needs its sign-in
    (_CAPABILITY_GATES). The ms_graph / email_triage skills are faked here
    with their real attribute names; ms_graph.has_saved_sign_in itself is
    pinned in tests/skills/test_ms_graph.py."""

    NAMES = {"set_timer", "weather_briefing", "calendar_today", "draft_reply",
             "play_music", "control_smart_home", "web_search", "system_pulse",
             "note_for_claude", "check_print"}

    def setUp(self):
        import os
        import sys
        import tempfile
        import types
        from unittest import mock
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.gmail_token = os.path.join(tmp.name, "gmail_token.json")
        self.signed_in = [False]
        graph = types.ModuleType("skill_ms_graph")
        graph.has_saved_sign_in = lambda: self.signed_in[0]
        mail = types.ModuleType("skill_email_triage")
        mail.GMAIL_TOKEN_FILE = self.gmail_token
        p = mock.patch.dict(sys.modules, {"skill_ms_graph": graph,
                                          "skill_email_triage": mail})
        p.start()
        self.addCleanup(p.stop)

    def _all_said(self):
        return " ".join((fp.capability_reply(self.NAMES),
                         fp.capability_short_reply(self.NAMES),
                         fp.capability_rest_reply(self.NAMES)))

    def test_neither_signed_in_names_neither(self):
        said = self._all_said()
        self.assertNotIn("calendar", said)
        self.assertNotIn("email", said)
        # The short overview fills up from the rest instead.
        short = fp.capability_short_reply(self.NAMES)
        self.assertIn("set timers and reminders", short)
        self.assertIn("play music and YouTube", short)

    def test_a_gmail_token_backs_the_email_only(self):
        with open(self.gmail_token, "w", encoding="utf-8") as f:
            f.write("{}")
        said = fp.capability_reply(self.NAMES)
        self.assertIn("sort and draft your email", said)
        self.assertNotIn("calendar", said)

    def test_a_microsoft_sign_in_backs_both(self):
        # Outlook mail is Microsoft Graph too.
        self.signed_in[0] = True
        said = fp.capability_reply(self.NAMES)
        self.assertIn("read your calendar", said)
        self.assertIn("sort and draft your email", said)

    def test_no_skill_loaded_is_not_connected(self):
        import sys
        from unittest import mock
        with mock.patch.dict(sys.modules):
            for key in ("skill_ms_graph", "skills.ms_graph",
                        "skill_email_triage", "skills.email_triage"):
                sys.modules.pop(key, None)
            self.assertFalse(fp._microsoft_signed_in())
            self.assertFalse(fp._email_connected())

    def test_a_broken_probe_is_not_connected(self):
        def boom():
            raise OSError("disk")
        sys_mod = __import__("sys").modules
        sys_mod["skill_ms_graph"].has_saved_sign_in = boom
        self.assertFalse(fp._microsoft_signed_in())
        self.assertNotIn("calendar", fp.capability_reply(self.NAMES))

    def test_the_shipped_overview_is_unchanged(self):
        # available=None (no live setup to ask) still lists every phrase.
        full = fp.capability_reply()
        self.assertIn("read your calendar", full)
        self.assertIn("sort and draft your email", full)


class MemoryQuestionTests(unittest.TestCase):
    """v3.0.7: an explicit question about this PC's RAM is answered by the
    loaded system_pulse skill's memory_answer before the LLM (live
    2026-10-28 18:53 "Why is the RAM so high?" at 82 % came back "All
    systems nominal"). The skill is faked here; the real one is driven in
    tests/monolith/test_monolith_v307_ram_why.py."""

    ASKS = ("Why is the RAM so high?", "Jarvis, what's using all my memory?",
            "why is memory so high", "What is eating my RAM?",
            "why's my ram usage so high",
            "Hey Jarvis, why is the memory usage so high right now?",
            "what's taking up all the ram", "which apps are using the most memory",
            "what is using so much ram", "why is my memory at 90 percent",
            "why am I using so much memory", "what are the biggest memory users",
            "who is hogging my RAM", "why is my RAM so high, sir?")
    NOT = ("how's the computer doing?", "why is your memory so bad",
           "clear your memory", "what's in your memory",
           "why is the video memory so high", "why is the GPU memory so high",
           "what is using my GPU", "what do you remember", "status report",
           "why is the cpu so high", "how much ram do I have",
           "what is using all my memory and why is chrome open",
           "why is the ram so high on the server", "", None, 42)

    def setUp(self):
        import sys
        import types
        self.calls = []
        fake = types.ModuleType("skill_system_pulse")
        fake.memory_answer = lambda said: (self.calls.append(said)
                                           or self.reply)
        self.reply = "Memory at 82 percent, sir. The biggest memory user is X."
        prev = sys.modules.get("skill_system_pulse")
        sys.modules["skill_system_pulse"] = fake

        def _restore():
            if prev is None:
                sys.modules.pop("skill_system_pulse", None)
            else:
                sys.modules["skill_system_pulse"] = prev
        self.addCleanup(_restore)

    def test_grammar(self):
        for text in self.ASKS:
            with self.subTest(text=text):
                self.assertTrue(fp.is_memory_question(text))
        for text in self.NOT:
            with self.subTest(text=text):
                self.assertFalse(fp.is_memory_question(text))

    def test_match_answers_from_the_skill(self):
        hit = fp.match("Why is the RAM so high?", now=TUE)
        self.assertEqual(hit, fp.FastAnswer("memory-users", self.reply))
        self.assertEqual(self.calls, ["Why is the RAM so high?"])

    def test_no_answer_falls_through(self):
        self.reply = ""
        self.assertIsNone(fp.match("Why is the RAM so high?", now=TUE))
        import sys
        sys.modules.pop("skill_system_pulse", None)
        self.assertIsNone(fp.match("Why is the RAM so high?", now=TUE))

    def test_other_questions_never_read_the_skill(self):
        for text in self.NOT[:6]:
            fp.match(text, now=TUE)
        self.assertEqual(self.calls, [])


class FreeMemoryRequestTests(unittest.TestCase):
    """2026-11-17: "clear the RAM" (live 2026-11-16 12:11:36 the model
    invented [ACTION: clear_ram] and then blamed missing permissions) is
    answered by the loaded system_pulse skill's free_memory_answer. The skill
    is faked here; the real one is driven in
    tests/monolith/test_monolith_free_memory.py."""

    ASKS = ("Jarvis, try to clear the ram.", "clear the RAM", "free up some RAM",
            "free up some memory", "Jarvis, can you free up some memory?",
            "could you clean up the ram please", "free up memory on the PC",
            "clear my ram", "flush the ram", "free some ram up",
            "optimize the ram", "reduce the ram usage", "free up ram for me",
            "make some memory free", "try and free up some memory")
    NOT = ("clear your memory", "clear the memory", "clear memory",
           "forget everything", "why is the RAM so high",
           "what's using all my memory", "clear the screen",
           "free up some disk space", "free up the C drive",
           "clear the ram and close chrome", "how much ram do I have",
           "clear the ram on the server", "", None)

    def setUp(self):
        import sys
        import types
        self.calls = []
        fake = types.ModuleType("skill_system_pulse")
        fake.free_memory_answer = lambda said: (self.calls.append(said)
                                                or self.reply)
        fake.memory_answer = lambda said: "Memory at 82 percent, sir."
        self.reply = "Memory at 97 percent, sir. Say 'close Chrome'."
        prev = sys.modules.get("skill_system_pulse")
        sys.modules["skill_system_pulse"] = fake

        def _restore():
            if prev is None:
                sys.modules.pop("skill_system_pulse", None)
            else:
                sys.modules["skill_system_pulse"] = prev
        self.addCleanup(_restore)

    def test_grammar(self):
        for text in self.ASKS:
            with self.subTest(text=text):
                self.assertTrue(fp.is_free_memory_request(text))
        for text in self.NOT:
            with self.subTest(text=text):
                self.assertFalse(fp.is_free_memory_request(text))

    def test_match_answers_from_the_skill(self):
        hit = fp.match("Jarvis, try to clear the ram.", now=TUE)
        self.assertEqual(hit, fp.FastAnswer("memory-free", self.reply))
        self.assertEqual(self.calls, ["Jarvis, try to clear the ram."])
        # A memory QUESTION keeps its own answer.
        self.assertEqual(fp.match("why is the RAM so high", now=TUE).kind,
                         "memory-users")

    def test_no_answer_falls_through(self):
        self.reply = ""
        self.assertIsNone(fp.match("clear the RAM", now=TUE))
        import sys
        sys.modules.pop("skill_system_pulse", None)
        self.assertIsNone(fp.match("clear the RAM", now=TUE))



class ShortCapabilityOverviewTests(unittest.TestCase):
    """v3.0.8 H2: the overview is short, and a yes to its offer gets the
    rest (the live entry point: tests/monolith/test_monolith_v308_fast_paths)."""

    def setUp(self):
        from unittest import mock
        import core.config as cfg
        p = mock.patch.object(cfg, "CAPABILITIES_SHORT_OVERVIEW", True,
                              create=True)
        p.start()
        self.addCleanup(p.stop)

    def test_short_then_rest_covers_everything_once(self):
        short = fp.capability_short_reply()
        rest = fp.capability_rest_reply()
        self.assertTrue(short.endswith(fp.CAPABILITY_MORE_OFFER))
        for phrase, _ in fp._CAPABILITY_PARTS:
            self.assertEqual((phrase in short) + (phrase in rest), 1, phrase)

    def test_few_skills_need_no_offer(self):
        some = fp.capability_short_reply({"set_timer", "web_search"})
        self.assertEqual(some, fp.capability_reply({"set_timer",
                                                    "web_search"}))
        self.assertNotIn(fp.CAPABILITY_MORE_OFFER, some)

    def test_followup_needs_the_offer_last(self):
        short = fp.capability_short_reply()
        hist = [{"role": "user", "content": "what can you do"},
                {"role": "assistant", "content": short}]
        self.assertEqual(fp.match("yes", history=hist).kind,
                         "capabilities-more")
        self.assertIsNone(fp.match("yes", history=hist[:1]))
        self.assertIsNone(fp.match("no", history=hist))
        later = hist + [{"role": "user", "content": "x"},
                        {"role": "assistant", "content": "y"}]
        self.assertIsNone(fp.match("yes", history=later))
        self.assertEqual(fp.match("what can you do", history=later).kind,
                         "capabilities")


class SelfIdentityTests(unittest.TestCase):
    """2026-12-11 live 13:57: "who are you" -> "I am JARVIS, sir's own
    assistant." Now a fixed, natural answer that names nobody."""

    def test_asks_get_the_self_intro(self):
        for text in ("who are you", "Jarvis, who are you?",
                     "who are you exactly", "what's your name",
                     "what is your name", "introduce yourself",
                     "can you tell me who you are"):
            with self.subTest(text=text):
                got = fp.match(text)
                self.assertIsNotNone(got)
                self.assertEqual(got.kind, "self-identity")
                self.assertEqual(got.reply,
                                 "I'm JARVIS, your assistant, sir.")
                self.assertNotIn("sir's", got.reply)

    def test_other_questions_never_match(self):
        for text in ("who are you talking to", "who are you calling",
                     "who is this", "who am I", "what are you doing",
                     "what's your name for this file"):
            with self.subTest(text=text):
                got = fp.match(text, owner_name="Alex")
                self.assertFalse(got is not None
                                 and got.kind == "self-identity", got)


class TrailOffTests(unittest.TestCase):
    """2026-12-11 live 14:04: "yo can you uh what was i gonna ask" got the
    no-way-to-check decline plus a note-for-Claude offer."""

    def test_trailed_off_lines(self):
        for text in ("yo can you uh what was i gonna ask",
                     "what was I going to say",
                     "hmm I forgot what I was about to ask you",
                     "lost my train of thought",
                     "never mind I forgot"):
            with self.subTest(text=text):
                self.assertTrue(fp.is_trailing_off(text))
                got = fp.match(text)
                self.assertIsNotNone(got)
                self.assertEqual(got.kind, "trail-off")
                self.assertEqual(got.reply, "Take your time, sir.")

    def test_real_asks_are_not_trail_offs(self):
        hist = [{"role": "user", "content": "what's the weather"},
                {"role": "assistant", "content": "Sunny, sir."}]
        for text in ("what was I going to ask about the printer",
                     "what are you going to say", "", None,
                     "one two three four five six seven eight nine ten "
                     "eleven twelve what was i gonna ask"):
            with self.subTest(text=text):
                self.assertFalse(fp.is_trailing_off(text))
        got = fp.match("what did I just ask you", history=hist)
        self.assertEqual(got.kind, "last-utterance")
        got = fp.match("what was the first thing I asked",
                       history=hist, session_turns=["what's the weather"])
        self.assertEqual(got.kind, "first-utterance")


if __name__ == "__main__":
    unittest.main()
