"""Tests for core/prompt_budget: the local prompt must fit the model's window.

WHY (2026-10-01)
================
Ollama silently truncates a prompt longer than num_ctx to its first few tokens
plus the tail ("truncating input prompt limit=8195 prompt=17958 keep=5" in its
server log). Two live local turns that day read prompt_eval_count=8195: the
model answered with most of its system prompt (identity, action grammar,
safety rules) cut away. These tests pin the estimator against the live
measurements and the trim order on synthetic oversized prompts: the cheap
low-rank tail parts first, then one routed section when that alone is enough
(2026-11-17), then the oldest history, then the sections, never the system
prompt and never the current message (nor, on a follow-up round, the owner's
request).
"""
from __future__ import annotations

import copy
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
if _PROJECT not in sys.path:
    sys.path.insert(0, _PROJECT)

from core import prompt_budget as pb   # noqa: E402

# (characters, the tokens Ollama actually counted) from the live session logs,
# read-only. SYSTEM: each session's first idle re-prime (no history yet)
# against that session's sys_chars plus the 1,685-char local-mode directive.
# TURN: a turn's prompt_eval_count minus the re-prime that warmed its prefix,
# against its turn context + wrapper + the user's words. These include the
# densest (3.69 chars/token) and the loosest (4.52) material measured.
_SYSTEM_POINTS = [(50293, 13064), (51564, 13386), (51311, 13346),
                  (51072, 13294), (50916, 13271), (51168, 13354)]
_TURN_POINTS = [(2144, 581), (3626, 959), (4475, 1136), (6547, 1655),
                (5929, 1471), (12233, 2857), (5089, 1170), (3566, 789)]


def _msg(role, n, fill="x"):
    return {"role": role, "content": fill * n}


def _history(pairs, n=4000):
    out = []
    for i in range(pairs):
        out.append({"role": "user", "content": f"u{i} " + "q" * n})
        out.append({"role": "assistant", "content": f"a{i} " + "r" * n})
    return out


def _measure(system):
    return lambda msgs: pb.estimate_chat_tokens(system, msgs)


def _ctx_attach(messages, turn_ctx):
    """The monolith's _with_turn_context shape: a copy, the context on the
    front of the last user message."""
    if not turn_ctx:
        return messages
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            out[i] = dict(out[i], content="[CTX]" + turn_ctx + "[/CTX]"
                          + out[i]["content"])
            return out
    return messages


class EstimatorCalibrationTests(unittest.TestCase):
    def test_never_under_the_live_system_prompt_counts(self):
        for chars, real in _SYSTEM_POINTS:
            with self.subTest(chars=chars):
                est = pb.estimate_chat_tokens("s" * chars, [])
                self.assertGreaterEqual(est, real)
                # ...and not so pessimistic that ordinary turns trim.
                self.assertLessEqual(est, real * 1.06)

    def test_never_under_the_live_turn_context_counts(self):
        for chars, real in _TURN_POINTS:
            with self.subTest(chars=chars):
                est = (pb.estimate_tokens("t" * chars)
                       + pb.MESSAGE_OVERHEAD_TOKENS)
                self.assertGreaterEqual(est, real)
                self.assertLessEqual(est, real * 1.30)

    def test_the_two_live_overflows_are_over_budget(self):
        # 2026-10-01 16:55 and 17:32: sys_chars 49,482 (+ directive) and
        # 12,861 / 13,686 chars of turn context, no history counted at all.
        budget = pb.budget_for(16384, 500)
        for ctx in (12861, 13686):
            with self.subTest(ctx=ctx):
                est = pb.estimate_chat_tokens(
                    "s" * (49482 + 1685), [_msg("user", ctx + 200)])
                self.assertGreater(est, budget)

    def test_a_typical_live_turn_is_within_budget(self):
        # Median live turn: the same system prompt, ~4.4k chars of turn
        # context and a modest history. It must NOT trim.
        est = pb.estimate_chat_tokens(
            "s" * (49219 + 1685),
            _history(2, n=300) + [_msg("user", 4410 + 200)])
        self.assertLess(est, pb.budget_for(16384, 500))

    def test_content_blocks_and_junk_are_counted_safely(self):
        self.assertEqual(pb.estimate_tokens(""), 0)
        self.assertEqual(pb.estimate_tokens(None), 0)
        self.assertEqual(pb.estimate_tokens(12345), 0)
        blocks = [{"role": "user",
                   "content": [{"type": "text", "text": "a" * 370},
                               {"type": "image", "source": {}}]}]
        self.assertEqual(pb.estimate_chat_tokens("", blocks),
                         pb.PROMPT_OVERHEAD_TOKENS
                         + 2 * pb.MESSAGE_OVERHEAD_TOKENS + 100)
        self.assertEqual(pb.estimate_chat_tokens("", [None, "x"]),
                         pb.PROMPT_OVERHEAD_TOKENS
                         + 3 * pb.MESSAGE_OVERHEAD_TOKENS)


class BudgetForTests(unittest.TestCase):
    def test_reserves_the_reply(self):
        # A voice reply's room, not its whole cap (review 2026-10-02).
        # ...and SAFETY_MARGIN_TOKENS (128) kept free (2026-10-04).
        self.assertEqual(pb.budget_for(16384, 500), 16056)
        self.assertEqual(pb.budget_for(12288, 400), 11960)
        self.assertEqual(pb.budget_for(16384, 50), 16206)

    def test_junk_never_yields_a_tiny_budget(self):
        self.assertEqual(pb.budget_for(None, 500), pb.MIN_BUDGET_TOKENS)
        self.assertEqual(pb.budget_for(1100, 4000), pb.MIN_BUDGET_TOKENS)
        self.assertEqual(pb.budget_for(16384, "x"),
                         16384 - pb.SAFETY_MARGIN_TOKENS)


class FitWithinBudgetTests(unittest.TestCase):
    def test_a_prompt_that_fits_is_sent_exactly_as_before(self):
        system = "S" * 1000
        msgs = _history(2, n=50) + [_msg("user", 20)]
        parts = [pb.TurnPart("A", "alpha\n", pb.RANK_SECTION),
                 pb.TurnPart("tone", "be brief", pb.RANK_REGISTER)]
        fit = pb.fit_chat(msgs, parts, budget=10_000,
                          measure=_measure(system), attach=_ctx_attach)
        self.assertEqual(fit.messages,
                         _ctx_attach(msgs, "alpha\nbe brief"))
        self.assertFalse(fit.trimmed)
        self.assertTrue(fit.fits)
        self.assertEqual(fit.before, fit.after)

    def test_no_parts_no_attach(self):
        msgs = [_msg("user", 10)]
        fit = pb.fit_chat(msgs, (), budget=10_000, measure=_measure(""))
        self.assertEqual(fit.messages, msgs)

    def test_empty_messages(self):
        fit = pb.fit_chat([], (), budget=10_000, measure=_measure("S"))
        self.assertEqual(fit.messages, [])
        self.assertTrue(fit.fits)


class FitOversizedTests(unittest.TestCase):
    """Synthetic prompts shaped like the live overflow."""

    SYSTEM = "S" * 51000       # the cache-stable system prompt, ~13.8k est.
    BUDGET = pb.budget_for(16384, 500)

    def _parts(self):
        return [
            pb.TurnPart("KINECT DEPTH SENSOR", "K" * 2500, pb.RANK_SECTION),
            pb.TurnPart("STREAMING SERVICES", "\n" + "M" * 5000,
                        pb.RANK_SECTION),
            pb.TurnPart("BAMBU 3D PRINTER", "\n" + "B" * 4000,
                        pb.RANK_SECTION),
            pb.TurnPart("tone", "T" * 300, pb.RANK_REGISTER),
            pb.TurnPart("long-term memory", "L" * 1500, pb.RANK_MEMORY),
            pb.TurnPart("phrase rotation", "P" * 200, pb.RANK_STYLE_HINT),
        ]

    def _fit(self, msgs, parts=None, **kw):
        return pb.fit_chat(msgs, self._parts() if parts is None else parts,
                           budget=self.BUDGET, measure=_measure(self.SYSTEM),
                           attach=_ctx_attach, **kw)

    def test_history_goes_oldest_first_after_the_cheap_tail(self):
        # The turn context alone fits; the 10-exchange history does not. The
        # low-rank tone hint goes first (it breaks no cached prefix, review
        # 2026-10-02), then the oldest history; the section stays.
        msgs = _history(10, n=1200) + [_msg("user", 60, "w")]
        small = [pb.TurnPart("KINECT DEPTH SENSOR", "K" * 1500,
                             pb.RANK_SECTION),
                 pb.TurnPart("tone", "T" * 300, pb.RANK_REGISTER)]
        fit = self._fit(msgs, small)
        self.assertTrue(fit.fits, fit)
        self.assertTrue(fit.trimmed)
        self.assertEqual(fit.dropped_parts, ("tone",))
        kept = [m["content"].split(" ")[0] for m in fit.messages[:-1]]
        # The newest exchanges survive, in order; the oldest went.
        self.assertEqual(kept, [f"{r}{i}" for i in range(10 - len(kept) // 2, 10)
                                for r in ("u", "a")])
        self.assertNotIn("u0", kept)
        self.assertEqual(fit.dropped_history, 20 - len(kept))

    def test_then_lowest_rank_parts_then_largest_section(self):
        # Even with history down to the last exchange, the context is over.
        msgs = _history(10, n=1200) + [_msg("user", 60, "w")]
        parts = self._parts() + [
            pb.TurnPart("TASK QUEUE", "\n" + "Q" * 9000, pb.RANK_SECTION)]
        fit = self._fit(msgs, parts)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(len(fit.messages), 3,
                         "the last exchange is kept before any part goes")
        # Order: style hint, register, memory, then sections largest first.
        self.assertEqual(fit.dropped_parts[:3],
                         ("phrase rotation", "tone", "long-term memory"))
        self.assertEqual(fit.dropped_parts[3], "TASK QUEUE")
        last = fit.messages[-1]["content"]
        for gone in ("P" * 50, "T" * 50, "L" * 50, "Q" * 50):
            self.assertNotIn(gone, last)

    def test_the_current_message_and_system_are_never_touched(self):
        user = "turn off the lights in here please"
        msgs = _history(10, n=3000) + [{"role": "user", "content": user}]
        before = copy.deepcopy(msgs)
        fit = self._fit(msgs)
        self.assertTrue(fit.messages[-1]["content"].endswith(user))
        self.assertEqual(msgs, before, "the caller's list was mutated")
        self.assertLessEqual(fit.after, self.BUDGET)

    def test_history_stays_user_first(self):
        # A follow-up loop can leave consecutive assistant messages; the cloud
        # fallback rejects a list that opens with one.
        msgs = ([_msg("user", 3000), _msg("assistant", 3000),
                 _msg("assistant", 3000), _msg("assistant", 3000)]
                + _history(3, n=3000) + [_msg("user", 10)])
        fit = self._fit(msgs, parts=[])
        self.assertTrue(fit.trimmed)
        self.assertEqual(fit.messages[0]["role"], "user")

    def test_rest_of_history_goes_last(self):
        # Sections that alone nearly fill the window: every part and every
        # history message has to go.
        msgs = _history(2, n=2500) + [_msg("user", 10)]
        parts = [pb.TurnPart("HUGE", "H" * 9000, pb.RANK_SECTION)]
        fit = self._fit(msgs, parts)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ("HUGE",))
        self.assertEqual(len(fit.messages), 3,
                         "the parts go before the last exchange does")
        big = pb.TurnPart("HUGE", "H" * 9000, pb.RANK_SECTION)
        fit2 = pb.fit_chat(_history(2, n=4000) + [_msg("user", 10)], [big],
                           budget=self.BUDGET,
                           measure=_measure("S" * 57000), attach=_ctx_attach)
        self.assertTrue(fit2.fits, fit2)
        self.assertEqual(len(fit2.messages), 1)

    def test_cannot_fit_trims_everything_and_reports(self):
        # The system prompt + the current message alone are over. Ollama
        # keeps the first numKeep tokens and cuts the next (length - num_ctx),
        # so every history / part token left in costs one from the START of
        # the system prompt: everything that can go, goes (review 2026-10-02;
        # this used to send the prompt unchanged).
        for system, user in (("S" * 60000, 20), ("S" * 40000, 30000)):
            with self.subTest(system=len(system), user=user):
                msgs = _history(3, n=500) + [_msg("user", user, "w")]
                parts = self._parts()
                fit = pb.fit_chat(msgs, parts, budget=self.BUDGET,
                                  measure=_measure(system),
                                  attach=_ctx_attach)
                self.assertFalse(fit.fits)
                self.assertTrue(fit.trimmed)
                self.assertEqual(fit.messages, msgs[-1:])
                self.assertEqual(fit.after, fit.floor)
                self.assertGreater(fit.floor, self.BUDGET)
                note = pb.describe(fit, "turn", num_ctx=16384)
                self.assertIn("CANNOT FIT", note)
                self.assertIn(f"~{fit.floor:,} tok", note)
                self.assertNotIn("\n", note)

    def test_a_trim_that_works_always_ends_within_budget(self):
        # Just under the floor limit: everything trimmable has to go, and it
        # then fits.
        system = "S" * 57000
        msgs = _history(4, n=3000) + [_msg("user", 1000, "w")]
        fit = self._fit_with(system, msgs)
        self.assertTrue(fit.fits, fit)
        self.assertLessEqual(fit.floor, self.BUDGET)
        self.assertEqual(fit.messages[-1]["content"][-1000:], "w" * 1000)

    def _fit_with(self, system, msgs):
        return pb.fit_chat(msgs, self._parts(), budget=self.BUDGET,
                           measure=_measure(system), attach=_ctx_attach)

    def test_describe_is_one_line_naming_what_went(self):
        msgs = _history(10, n=1200) + [_msg("user", 60, "w")]
        parts = self._parts() + [
            pb.TurnPart(f"SECTION {i}", "\n" + "Z" * 2000, pb.RANK_SECTION)
            for i in range(6)]
        fit = self._fit(msgs, parts)
        note = pb.describe(fit, "turn", num_ctx=16384)
        self.assertTrue(note.startswith("[prompt-budget] turn: ~"))
        self.assertIn("budget 16,056 (num_ctx 16384)", note)
        self.assertIn("oldest history msg(s)", note)
        self.assertIn("phrase rotation", note)
        self.assertIn("more]", note)
        self.assertNotIn("\n", note)
        self.assertNotIn("STILL OVER", note)


class ReviewTrimOrderTests(unittest.TestCase):
    """Review 2026-10-02 (medium): the first thing an overflowing turn shed
    was the OLDEST HISTORY - which moves the cached prefix's divergence point
    to just after the system prompt and costs a full re-evaluation - while
    the low-rank parts at the END of the prompt (phrase rotation, tone,
    long-term memory), which break no cache, were kept."""

    SYSTEM = "S" * 50904

    def _parts(self):
        return [pb.TurnPart("SMART HOME", "X" * 4410, pb.RANK_SECTION),
                pb.TurnPart("tone", "T" * 250, pb.RANK_REGISTER),
                pb.TurnPart("long-term memory", "L" * 700, pb.RANK_MEMORY),
                pb.TurnPart("phrase rotation", "P" * 300,
                            pb.RANK_STYLE_HINT)]

    def test_low_rank_parts_go_before_any_history(self):
        msgs = _history(10, n=60) + [_msg("user", 40, "w")]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, "".join(p.text for p in self._parts())))
        # Over by less than the three low-rank parts weigh.
        fit = pb.fit_chat(msgs, self._parts(), budget=full - 200,
                          measure=measure, attach=_ctx_attach)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_history, 0)
        self.assertEqual(fit.messages[:-1], msgs[:-1],
                         "history must go out byte-for-byte unchanged")
        self.assertEqual(set(fit.dropped_parts),
                         {"phrase rotation", "tone", "long-term memory"})
        self.assertIn("X" * 4410, fit.messages[-1]["content"])

    def test_an_inherited_section_goes_before_the_turns_own_memory(self):
        # prompt_router.inherited_turn_sections: a section only the history
        # routed ranks below the turn's own long-term-memory recall.
        self.assertLess(pb.RANK_INHERITED, pb.RANK_MEMORY)
        self.assertGreater(pb.RANK_INHERITED, pb.RANK_REGISTER)
        msgs = [_msg("user", 40, "w")]
        parts = [pb.TurnPart("OWN", "O" * 2000, pb.RANK_SECTION),
                 pb.TurnPart("INHERITED", "I" * 2000, pb.RANK_INHERITED),
                 pb.TurnPart("long-term memory", "L" * 700, pb.RANK_MEMORY)]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, "".join(p.text for p in parts)))
        fit = pb.fit_chat(msgs, parts, budget=full - 300, measure=measure,
                          attach=_ctx_attach)
        self.assertEqual(fit.dropped_parts, ("INHERITED",))

    def test_the_reply_reserve_is_a_voice_reply_not_max_tokens(self):
        # Voice replies run ~15-60 tokens; reserving the full 500 trimmed
        # turns Ollama would never have cut (15.2k-16.4k real tokens).
        self.assertEqual(pb.budget_for(16384, 500),
                         16384 - pb.REPLY_RESERVE_TOKENS
                         - pb.SAFETY_MARGIN_TOKENS)
        self.assertEqual(pb.budget_for(16384, 100), 16156)
        self.assertLessEqual(pb.REPLY_RESERVE_TOKENS, 256)


class ReviewCannotFitTests(unittest.TestCase):
    """Review 2026-10-02 (medium): when the system prompt + the current
    message alone were over, the prompt was sent UNCHANGED. Ollama keeps the
    first numKeep tokens and drops the next (len - num_ctx), so every
    history or part token left in costs one token from the START of the
    system prompt - the identity and safety rules. Trim everything that can
    go, then say it still cannot fit."""

    def test_everything_droppable_goes_and_it_says_so(self):
        system = "S" * 60000
        msgs = _history(3, n=500) + [_msg("user", 20, "w")]
        parts = [pb.TurnPart("A", "A" * 3000, pb.RANK_SECTION),
                 pb.TurnPart("tone", "T" * 200, pb.RANK_REGISTER)]
        budget = pb.budget_for(16384, 500)
        fit = pb.fit_chat(msgs, parts, budget=budget,
                          measure=_measure(system), attach=_ctx_attach)
        self.assertFalse(fit.fits)
        self.assertTrue(fit.trimmed)
        self.assertEqual(fit.messages, [msgs[-1]])
        self.assertEqual(set(fit.dropped_parts), {"A", "tone"})
        self.assertEqual(fit.after, fit.floor)
        note = pb.describe(fit, "turn", num_ctx=16384)
        self.assertIn("CANNOT FIT", note)
        self.assertIn("dropped", note)
        self.assertNotIn("\n", note)


class ReviewFollowupFloorTests(unittest.TestCase):
    """Review 2026-10-02 (medium): on a follow-up round the 'current message'
    is the machine-made action-results message, so the owner's actual
    request was dropped before anything else - the model saw "Continue
    working toward completing the original task" with no task, next to
    possibly untrusted results. pin_last_user keeps the owner's last turn
    (and the chain after it) in the floor."""

    def _followup_msgs(self, results_chars):
        return (_history(3, n=2500)
                + [{"role": "user", "content": "OWNER: read my newest email"},
                   {"role": "assistant", "content": "[ACTION: read_email]"},
                   {"role": "user", "content": "RESULTS " + "r" * results_chars}])

    def test_the_owners_request_is_never_dropped(self):
        system = "S" * 51500
        msgs = self._followup_msgs(5200)
        parts = [pb.TurnPart("EMAIL", "E" * 2700, pb.RANK_SECTION)]
        measure = _measure(system)
        unpinned_floor = measure(_ctx_attach(msgs[-1:], ""))
        # Just above the results message alone: the old order fitted by
        # throwing away the owner's request and the action that answered it.
        budget = unpinned_floor + 5
        old = pb.fit_chat(msgs, parts, budget=budget, measure=measure,
                          attach=_ctx_attach)
        self.assertTrue(old.fits)
        self.assertEqual(old.messages, msgs[-1:])
        fit = pb.fit_chat(msgs, parts, budget=budget, measure=measure,
                          attach=_ctx_attach, pin_last_user=True)
        # The request and the chain after it are part of the floor now: the
        # caller learns it cannot fit (and clips the results) instead.
        self.assertEqual(fit.messages, msgs[-3:])
        self.assertFalse(fit.fits)
        self.assertEqual(fit.after, fit.floor)
        self.assertEqual(fit.dropped_history, 6)
        self.assertEqual(fit.dropped_parts, ("EMAIL",))

    def test_with_room_only_the_older_history_goes(self):
        system = "S" * 51500
        msgs = self._followup_msgs(5200)
        parts = [pb.TurnPart("EMAIL", "E" * 2700, pb.RANK_SECTION)]
        measure = _measure(system)
        pinned_floor = measure(_ctx_attach(msgs[-3:], ""))
        fit = pb.fit_chat(msgs, parts, budget=pinned_floor + 800,
                          measure=measure, attach=_ctx_attach,
                          pin_last_user=True)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.messages[:2], msgs[-3:-1])
        self.assertEqual(fit.dropped_parts, ())
        self.assertIn("E" * 2700, fit.messages[-1]["content"])

    def test_clip_middle_keeps_head_and_tail(self):
        text = "HEAD" + "m" * 5000 + "TAIL"
        out = pb.clip_middle(text, 600)
        self.assertLessEqual(len(out), 600 + 60)
        self.assertTrue(out.startswith("HEAD"))
        self.assertTrue(out.endswith("TAIL"))
        self.assertIn("characters cut", out)
        self.assertEqual(pb.clip_middle("short", 600), "short")
        self.assertEqual(pb.clip_middle(None, 600), "")
        self.assertTrue(all(a > b for a, b in zip(pb.RESULT_CLIP_STEPS,
                                                  pb.RESULT_CLIP_STEPS[1:])))


class ReviewObservedWindowTests(unittest.TestCase):
    """Review 2026-10-02 (low): the 10-01 incident read limit=8195 - half the
    16k num_ctx the budget assumes - so the budget alone would not have
    saved that prompt, and nothing compared the estimate with what Ollama
    actually evaluated. A prompt_eval_count far under the estimate is a
    truncation: say so loudly, and budget the next prompts to it for a
    while."""

    def test_truncation_is_a_count_far_under_the_estimate(self):
        self.assertTrue(pb.looks_truncated(15800, 8195))
        self.assertFalse(pb.looks_truncated(15800, 15100))  # estimate errs high
        self.assertFalse(pb.looks_truncated(15800, 14200))  # 4.5 chars/token
        self.assertFalse(pb.looks_truncated(900, 300))      # too small to judge
        for junk in (None, "x", 0, -5):
            self.assertFalse(pb.looks_truncated(15800, junk))

    def test_the_observed_limit_budgets_the_next_prompts_for_a_while(self):
        now = [1000.0]
        w = pb.ObservedWindow(clock=lambda: now[0])
        self.assertEqual(w.effective(16384), 16384)
        self.assertFalse(w.note(13000, 12500))
        self.assertTrue(w.note(15800, 8195))
        self.assertEqual(w.limit, 8195)
        self.assertEqual(w.effective(16384), 8195)
        # never larger than the configured window
        self.assertEqual(w.effective(4096), 4096)
        now[0] += pb.OBSERVED_LIMIT_TTL_S + 1
        self.assertEqual(w.effective(16384), 16384)

    def test_a_bigger_untruncated_prompt_clears_it(self):
        w = pb.ObservedWindow(clock=lambda: 0.0)
        w.note(15800, 8195)
        self.assertFalse(w.note(13600, 13400))
        self.assertEqual(w.effective(16384), 16384)


class OneSectionBeforeHistoryTests(unittest.TestCase):
    """2026-11-17 (brain-03). Live 16:11:01: a turn ~1,208 tokens over the
    16,056 budget dropped phrase rotation, long-term memory and learned
    hints, then 6 history messages, and only THEN the 9,053-character TASK
    QUEUE section (~2.4k tokens) - which alone covered the overflow - and the
    monolith deleted those 6 messages from the conversation for good. One
    routed section now goes before any history when that alone is enough
    (the largest one), and the fit says whether a history trim was the
    history's own (Fit.history_overflow) so the monolith keeps only those.
    Live defaults: the 16,384 window, a voice turn's max_tokens=500."""

    SYSTEM = "S" * 51000       # the cache-stable system prompt, ~13.8k est.
    BUDGET = pb.budget_for(16384, 500)

    def _live_parts(self):
        return [
            pb.TurnPart("HOLO MODE", "H" * 1500, pb.RANK_SECTION),
            pb.TurnPart("TASK QUEUE", "\n" + "Q" * 9053, pb.RANK_SECTION),
            pb.TurnPart("long-term memory", "L" * 700, pb.RANK_MEMORY),
            pb.TurnPart("learned hints", "K" * 400, pb.RANK_MEMORY),
            pb.TurnPart("phrase rotation", "P" * 300, pb.RANK_STYLE_HINT),
        ]

    def _fit(self, msgs, parts, budget=None, **kw):
        return pb.fit_chat(msgs, parts,
                           budget=self.BUDGET if budget is None else budget,
                           measure=_measure(self.SYSTEM), attach=_ctx_attach,
                           **kw)

    def _ctx(self, parts):
        return "".join(p.text for p in parts)

    def test_the_live_turn_keeps_its_history(self):
        msgs = _history(3, n=300) + [_msg("user", 40, "w")]
        parts = self._live_parts()
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, self._ctx(parts)))
        # Preconditions: over budget by about the live amount; the history
        # alone fits; dropping TASK QUEUE (+ the cheap tail) alone fits.
        self.assertGreater(full - self.BUDGET, 1000)
        self.assertLessEqual(measure(_ctx_attach(msgs, "")), self.BUDGET)
        fit = self._fit(msgs, parts)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_history, 0, fit)
        self.assertEqual(fit.messages[:-1], msgs[:-1],
                         "history must go out byte-for-byte unchanged")
        self.assertIn("TASK QUEUE", fit.dropped_parts)
        self.assertNotIn("HOLO MODE", fit.dropped_parts)
        self.assertIn("H" * 1500, fit.messages[-1]["content"])
        self.assertNotIn("Q" * 50, fit.messages[-1]["content"])
        self.assertFalse(fit.history_overflow)
        note = pb.describe(fit, "turn", num_ctx=16384)
        self.assertNotIn("history", note)
        self.assertIn("TASK QUEUE", note)

    def test_the_largest_section_that_is_enough_goes(self):
        msgs = _history(2, n=200) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("SMALL", "A" * 3000, pb.RANK_SECTION),
                 pb.TurnPart("BIG", "B" * 6000, pb.RANK_SECTION)]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, self._ctx(parts)))
        # Either one alone would do.
        fit = self._fit(msgs, parts, budget=full - 300)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ("BIG",))
        self.assertEqual(fit.dropped_history, 0)

    def test_when_no_one_section_is_enough_the_history_goes_first(self):
        # The 10-02 order still holds past step 1b: oldest history, then the
        # sections largest first.
        msgs = _history(6, n=1200) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("A", "A" * 2000, pb.RANK_SECTION),
                 pb.TurnPart("B", "B" * 2500, pb.RANK_SECTION)]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, self._ctx(parts)))
        b_alone = measure(_ctx_attach(msgs, "A" * 2000))
        budget = full - (full - b_alone) - 400     # B alone is not enough
        fit = self._fit(msgs, parts, budget=budget)
        self.assertTrue(fit.fits, fit)
        self.assertGreater(fit.dropped_history, 0)
        self.assertEqual(fit.dropped_parts, ())
        # ...and that trim was caused by the sections, not the history.
        self.assertLessEqual(measure(_ctx_attach(msgs, "")), budget)
        self.assertFalse(fit.history_overflow)

    def test_a_history_too_long_on_its_own_says_so(self):
        msgs = _history(10, n=1200) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("A", "A" * 2000, pb.RANK_SECTION),
                 pb.TurnPart("tone", "T" * 200, pb.RANK_REGISTER)]
        measure = _measure(self.SYSTEM)
        self.assertGreater(measure(_ctx_attach(msgs, "")), self.BUDGET)
        fit = self._fit(msgs, parts)
        self.assertTrue(fit.fits, fit)
        self.assertGreater(fit.dropped_history, 0)
        self.assertTrue(fit.history_overflow)

    def test_a_directive_is_never_traded_for_history(self):
        # The owner's accepted offer / the recent-actions note: what the turn
        # has to do. Not a step-1b candidate, and the last part to go.
        self.assertGreater(pb.RANK_DIRECTIVE, pb.RANK_SECTION)
        msgs = _history(4, n=1200) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("accepted offer", "D" * 900, pb.RANK_DIRECTIVE)]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, self._ctx(parts)))
        fit = self._fit(msgs, parts, budget=full - 150)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ())
        self.assertGreater(fit.dropped_history, 0)
        self.assertIn("D" * 900, fit.messages[-1]["content"])
        # Step 3: sections before the directive.
        parts = [pb.TurnPart("accepted offer", "D" * 400, pb.RANK_DIRECTIVE),
                 pb.TurnPart("A", "A" * 200, pb.RANK_SECTION)]
        fit = pb.fit_chat(_history(1, n=50) + [_msg("user", 40, "w")], parts,
                          budget=self.BUDGET, measure=_measure("S" * 59200),
                          attach=_ctx_attach)
        self.assertEqual(fit.dropped_parts[0], "A")

    def test_an_inherited_section_still_goes_in_step_one(self):
        # RANK_INHERITED (25) sits below RANK_SECTION: it goes with the cheap
        # tail, never as the step-1b candidate.
        msgs = _history(2, n=200) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("OWN", "O" * 3000, pb.RANK_SECTION),
                 pb.TurnPart("INHERITED", "I" * 3000, pb.RANK_INHERITED)]
        measure = _measure(self.SYSTEM)
        full = measure(_ctx_attach(msgs, self._ctx(parts)))
        fit = self._fit(msgs, parts, budget=full - 300)
        self.assertEqual(fit.dropped_parts, ("INHERITED",))

    def test_a_follow_up_round_keeps_its_history_too(self):
        # pin_last_user: the owner's request + the chain stay; one section
        # still goes before the older history.
        msgs = (_history(3, n=300)
                + [{"role": "user", "content": "OWNER: show the holo"},
                   {"role": "assistant", "content": "[ACTION: holo_show]"},
                   _msg("user", 400, "r")])
        parts = self._live_parts()
        fit = self._fit(msgs, parts, pin_last_user=True)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_history, 0, fit)
        self.assertIn("TASK QUEUE", fit.dropped_parts)


# A routed section shaped like the real PC_CONTROL text: definitions, rules,
# example lines (one-line, wrapped, with a trailing rule, with a note hanging
# off it, or the tail of a '/' run-on).
_TIMERS = (
    "\nTIMERS / REMINDERS:\n"
    "  set_alarm, <time>          — an alarm at a clock time.\n"
    "    'wake me up at 7'       → [ACTION: set_alarm, at 7]\n"
    "    'wake me in an hour'    → [ACTION: set_alarm, in an hour]\n"
    "  cancel_timer, <id|all>    — cancel one timer, or all.\n"
    "    Example: [ACTION: cancel_timer, 3]\n"
    "    Example: 'set a timer for three minutes' → [ACTION: set_timer, 3\n"
    "    minutes]. No | message unless he gave one; never invent one.\n"
    "  add_shopping_item, <a, b> — add items to the shopping list.\n"
    "    Example: 'add eggs to my list' →\n"
    "      [ACTION: add_shopping_item, eggs]\n"
    "    'keep it open' / 'keep Apple Music' /\n"
    "      'keep it running'      → [ACTION: keep_music_open]\n"
    "    'play something like this' → [ACTION: play_music, like this] (never web_search)\n"
    "    'stop keeping it open'  → [ACTION: stop_keeping_music_open]\n"
    "      (turns the autostart off.)\n"
    "  Never invent a timer id.")
_TIMERS_EXAMPLES = (
    ["    'wake me up at 7'       → [ACTION: set_alarm, at 7]"],
    ["    'wake me in an hour'    → [ACTION: set_alarm, in an hour]"],
    ["    Example: [ACTION: cancel_timer, 3]"],
    ["    Example: 'add eggs to my list' →",
     "      [ACTION: add_shopping_item, eggs]"],
)
_MUSIC = (
    "\nMUSIC CONTROLS:\n"
    "  pause_music / resume_music — pause / resume the current track.\n"
    "  Examples:\n"
    "    'pause the music'       → [ACTION: pause_music]\n"
    "    'resume'                → [ACTION: resume_music]")


class ExampleLinesBeforeSectionTests(unittest.TestCase):
    """2026-12-11 (brain scorecard, v3.0.35 multi-01): a turn 8 tokens over
    the budget after its cheap tail lost its whole TIMERS / REMINDERS
    section in step 1b. Step 1a takes out example lines inside the routed
    sections first - only when that alone is enough, and as few as needed -
    and keeps every definition, rule and header."""

    SYSTEM = "S" * 51000
    BUDGET = pb.budget_for(16384, 500)

    def _fit(self, parts, budget, msgs=None, **kw):
        msgs = msgs or (_history(1, n=200) + [_msg("user", 40, "w")])
        return pb.fit_chat(msgs, parts, budget=budget,
                           measure=_measure(self.SYSTEM), attach=_ctx_attach,
                           **kw)

    def _tokens(self, parts, msgs=None):
        msgs = msgs or (_history(1, n=200) + [_msg("user", 40, "w")])
        return _measure(self.SYSTEM)(_ctx_attach(msgs, "".join(
            p.text if isinstance(p, pb.TurnPart) else p for p in parts)))

    def _lines(self, text):
        return text.split("\n")

    def test_example_groups_are_the_self_contained_examples_only(self):
        lines = self._lines(_TIMERS)
        got = [lines[a:b] for a, b in pb.example_groups(_TIMERS)]
        self.assertEqual(got, [list(g) for g in _TIMERS_EXAMPLES])
        # Never the header, a definition, a rule, an example with a rule
        # after its tag, the tail of a '/' run-on, or one with a note
        # hanging off it.
        flat = [ln for g in got for ln in g]
        for kept in ("TIMERS / REMINDERS:", "set_alarm, <time>", "minutes]. No |",
                     "'set a timer for three minutes'", "'keep it running'",
                     "(never web_search)", "'stop keeping it open'",
                     "Never invent a timer id."):
            self.assertFalse(any(kept in ln for ln in flat), kept)
        self.assertEqual(pb.example_groups(""), [])
        self.assertEqual(pb.example_groups("Q" * 500), [])

    def test_an_examples_line_left_empty_goes_with_its_examples(self):
        out = pb._without_groups(_MUSIC, pb.example_groups(_MUSIC))
        self.assertNotIn("Examples:", out)
        self.assertNotIn("[ACTION:", out)
        self.assertIn("pause_music / resume_music", out)
        self.assertTrue(out.startswith("\nMUSIC CONTROLS:\n"))

    def test_a_few_tokens_over_keeps_the_section_and_drops_one_repeat(self):
        parts = [pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION),
                 pb.TurnPart("phrase rotation", "P" * 40, pb.RANK_STYLE_HINT)]
        full = self._tokens(parts)
        no_rotation = self._tokens(parts[:1])
        fit = self._fit(parts, budget=no_rotation - 3)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ("phrase rotation",))
        self.assertEqual(fit.slimmed_parts, ("TIMERS / REMINDERS",))
        self.assertTrue(fit.trimmed)
        self.assertEqual(fit.before, full)
        sent = fit.messages[-1]["content"]
        # The repeat of set_alarm goes first (the last example whose action
        # another example still teaches); everything else stays.
        self.assertNotIn("'wake me in an hour'", sent)
        self.assertIn(_TIMERS.replace(
            "    'wake me in an hour'    → [ACTION: set_alarm, in an hour]\n", ""),
            sent)
        note = pb.describe(fit, "turn", num_ctx=16384)
        self.assertIn("slimmed example lines in 1 section(s) [TIMERS / REMINDERS]",
                      note)
        self.assertNotIn("\n", note)
        # The log readers' "dropped N turn part(s) [...] -> ~N tok" still parses.
        import re
        m = re.search(r"dropped \d+ turn part\(s\) \[(.*?)\] -> ~([\d,]+) tok", note)
        self.assertEqual(m.group(1), "phrase rotation")
        self.assertEqual(int(m.group(2).replace(",", "")), fit.after)

    def test_slim_alone_names_no_dropped_parts(self):
        parts = [pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)]
        fit = self._fit(parts, budget=self._tokens(parts) - 2)
        self.assertEqual(fit.dropped_parts, ())
        self.assertEqual(fit.slimmed_parts, ("TIMERS / REMINDERS",))
        note = pb.describe(fit, "turn")
        self.assertIn(" - slimmed example lines in 1 section(s) "
                      "[TIMERS / REMINDERS] -> ~", note)
        self.assertNotIn("dropped", note)

    def test_one_example_per_section_per_round_largest_first(self):
        timers = pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)
        music = pb.TurnPart("MUSIC CONTROLS", _MUSIC, pb.RANK_SECTION)
        # Exactly one example out of each: TIMERS' repeat (the larger part
        # goes first), then MUSIC's last.
        t1 = _TIMERS.replace(
            "    'wake me in an hour'    → [ACTION: set_alarm, in an hour]\n", "")
        m1 = _MUSIC.replace(
            "\n    'resume'                → [ACTION: resume_music]", "")
        budget = self._tokens([t1, m1])
        fit = self._fit([timers, music], budget=budget)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.messages[-1]["content"],
                         _ctx_attach([_msg("user", 40, "w")], t1 + m1)[0]["content"])
        self.assertEqual(set(fit.slimmed_parts), {"TIMERS / REMINDERS", "MUSIC CONTROLS"})
        self.assertEqual(fit.dropped_parts, ())

    def test_when_every_example_is_not_enough_nothing_is_slimmed(self):
        parts = [pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION),
                 pb.TurnPart("HOLO MODE", "H" * 900, pb.RANK_SECTION)]
        bare = pb._without_groups(_TIMERS, pb.example_groups(_TIMERS))
        budget = self._tokens([bare, "H" * 900]) - 1
        fit = self._fit(parts, budget=budget)
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.slimmed_parts, ())
        self.assertEqual(len(fit.dropped_parts), 1)    # step 1b, as before
        kept = [p.text for p in parts if p.label not in fit.dropped_parts][0]
        self.assertIn(kept, fit.messages[-1]["content"])

    def test_each_sections_first_example_stays_when_that_is_enough(self):
        # v3.0.36 round 3 (scorecard ms-28): a chained ask that routed two
        # sections lost every example of one of them. When the slim fits
        # with each section's FIRST example still in, that one stays.
        timers = pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)
        music = pb.TurnPart("MUSIC CONTROLS", _MUSIC, pb.RANK_SECTION)
        t_groups = pb.example_groups(_TIMERS)
        m_groups = pb.example_groups(_MUSIC)
        t_rest = pb._without_groups(_TIMERS, t_groups[1:])
        m_rest = pb._without_groups(_MUSIC, m_groups[1:])
        fit = self._fit([timers, music], budget=self._tokens([t_rest, m_rest]))
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ())
        self.assertEqual(set(fit.slimmed_parts), {"TIMERS / REMINDERS", "MUSIC CONTROLS"})
        sent = fit.messages[-1]["content"]
        self.assertIn("'wake me up at 7'", sent)        # TIMERS' first
        self.assertIn("'pause the music'", sent)        # MUSIC's first
        self.assertIn("Examples:", sent)                # its example still under it
        for gone in ("'wake me in an hour'", "[ACTION: cancel_timer, 3]",
                     "'add eggs to my list'", "'resume'"):
            self.assertNotIn(gone, sent)

    def test_first_examples_go_only_when_nothing_else_fits(self):
        # Every other example out is still over: the first ones may go too,
        # still before any whole section (step 1b).
        timers = pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)
        music = pb.TurnPart("MUSIC CONTROLS", _MUSIC, pb.RANK_SECTION)
        t_bare = pb._without_groups(_TIMERS, pb.example_groups(_TIMERS))
        m_bare = pb._without_groups(_MUSIC, pb.example_groups(_MUSIC))
        fit = self._fit([timers, music], budget=self._tokens([t_bare, m_bare]))
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.dropped_parts, ())
        self.assertEqual(set(fit.slimmed_parts), {"TIMERS / REMINDERS", "MUSIC CONTROLS"})
        sent = fit.messages[-1]["content"]
        self.assertNotIn("'wake me up at 7'", sent)
        self.assertNotIn("'pause the music'", sent)
        self.assertIn("set_alarm, <time>", sent)
        self.assertIn("pause_music / resume_music", sent)

    def test_a_section_with_one_example_keeps_it_when_others_can_pay(self):
        # MUSIC's only remaining example is its first: the other section
        # pays for the whole overflow.
        one = ("\nMUSIC CONTROLS:\n"
               "  now_playing — what is playing.\n"
               "    'what song is on' → [ACTION: now_playing]")
        music = pb.TurnPart("MUSIC CONTROLS", one, pb.RANK_SECTION)
        timers = pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)
        t1 = _TIMERS.replace(
            "    'wake me in an hour'    → [ACTION: set_alarm, in an hour]\n", "")
        fit = self._fit([timers, music], budget=self._tokens([t1, one]))
        self.assertTrue(fit.fits, fit)
        self.assertEqual(fit.slimmed_parts, ("TIMERS / REMINDERS",))
        self.assertIn("'what song is on' → [ACTION: now_playing]",
                      fit.messages[-1]["content"])

    def test_next_example_never_picks_a_kept_first_example(self):
        names = [["now_playing"], ["next_song"], ["play_music"]]
        self.assertEqual(pb._next_example(names, set(), keep=1), 2)
        self.assertEqual(pb._next_example(names, {2}, keep=1), 1)
        self.assertEqual(pb._next_example(names, {1, 2}, keep=1), -1)
        self.assertEqual(pb._next_example(names, {1, 2}), 0)
        # The kept first one still counts as teaching its action: the
        # later repeat of it goes before the other last-left example.
        rep = [["now_playing"], ["next_song"], ["now_playing"], ["play_music"]]
        self.assertEqual(pb._next_example(rep, set(), keep=1), 2)

    def test_only_section_parts_are_slimmed(self):
        # A directive (what the turn has to do) or an inherited section is
        # never slimmed: it goes whole in its own step, as before.
        for label, rank in (("action shortlist", pb.RANK_DIRECTIVE),
                            ("INHERITED", pb.RANK_INHERITED)):
            with self.subTest(rank=rank):
                parts = [pb.TurnPart(label, _TIMERS, rank)]
                fit = self._fit(parts, budget=self._tokens(parts) - 2)
                self.assertEqual(fit.slimmed_parts, ())
                self.assertEqual(fit.dropped_parts, (label,))

    def test_a_prompt_that_fits_is_untouched(self):
        parts = [pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)]
        fit = self._fit(parts, budget=self.BUDGET)
        self.assertFalse(fit.trimmed)
        self.assertEqual(fit.slimmed_parts, ())
        self.assertIn(_TIMERS, fit.messages[-1]["content"])

    def test_history_is_still_never_traded_before_a_slim(self):
        msgs = _history(3, n=300) + [_msg("user", 40, "w")]
        parts = [pb.TurnPart("TIMERS / REMINDERS", _TIMERS, pb.RANK_SECTION)]
        fit = self._fit(parts, budget=self._tokens(parts, msgs) - 2, msgs=msgs)
        self.assertEqual(fit.dropped_history, 0)
        self.assertEqual(fit.messages[:-1], msgs[:-1])
        self.assertEqual(fit.slimmed_parts, ("TIMERS / REMINDERS",))


if __name__ == "__main__":
    unittest.main()
