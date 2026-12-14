"""core.music_progress (v3.0.38, brief K): a slow music / video play says
ONE "still working on it" line after the delay - never twice, never after
the play returned, never while something suppresses it (his voice, a line
playing, quiet / DND ...). A fake clock; sleep advances it."""
from __future__ import annotations

import threading
import unittest

from core import music_progress as mp


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _watch(pl, token, clock, suppressed=lambda: None, on_sleep=None):
    said, logs = [], []

    def sleep(s):
        clock.sleep(s)
        if on_sleep is not None:
            on_sleep(clock.t)
    out = mp.run_watch(pl, token, suppressed=suppressed, speak=said.append,
                       sleep=sleep, pick=lambda lines: lines[0],
                       log=logs.append, poll_s=0.5)
    return out, said, logs


class ProgressLineTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.pl = mp.ProgressLine(delay_s=13.0, window_s=20.0,
                                  clock=self.clock)

    def test_fires_once_after_the_threshold(self):
        tok = self.pl.arm("play_music")
        out, said, logs = _watch(self.pl, tok, self.clock)
        self.assertEqual(said, [mp.LINES[0]])
        self.assertEqual(out, mp.LINES[0])
        self.assertGreaterEqual(self.clock.t - 100.0, 13.0)
        self.assertLess(self.clock.t - 100.0, 14.0)
        self.assertIn("[music-progress] still running after 13s", logs[0])
        # Never twice for the same request.
        self.assertFalse(self.pl.claim(tok))
        out, said, _ = _watch(self.pl, tok, self.clock)
        self.assertEqual((out, said), ("", []))

    def test_never_before_the_threshold(self):
        tok = self.pl.arm("play_music")
        self.clock.t += 12.9
        self.assertFalse(self.pl.claim(tok))
        self.assertGreater(self.pl.wait_left(tok), 0.0)

    def test_never_after_completion(self):
        tok = self.pl.arm("play_music")

        def done_at_5s(t):
            if t >= 105.0:
                self.pl.finish(tok)
        out, said, _ = _watch(self.pl, tok, self.clock, on_sleep=done_at_5s)
        self.assertEqual((out, said), ("", []))
        self.assertLess(self.clock.t - 100.0, 6.0)   # the watcher left early

    def test_finished_request_is_never_claimed_late(self):
        tok = self.pl.arm("play_music")
        self.clock.t += 14.0
        self.pl.finish(tok)
        self.assertFalse(self.pl.claim(tok))

    def test_suppressed_while_he_speaks_then_said_in_the_gap(self):
        tok = self.pl.arm("play_music")
        out, said, _ = _watch(
            self.pl, tok, self.clock,
            suppressed=lambda: ("owner speaking" if self.clock.t < 117.0
                                else None))
        self.assertEqual(said, [mp.LINES[0]])
        self.assertGreaterEqual(self.clock.t, 117.0)

    def test_quiet_or_dnd_for_the_whole_window_says_nothing(self):
        for why in ("dnd", "night-owl", "standby", "speaking"):
            with self.subTest(why=why):
                tok = self.pl.arm("play_music")
                out, said, logs = _watch(self.pl, tok, self.clock,
                                         suppressed=lambda w=why: w)
                self.assertEqual((out, said), ("", []))
                self.assertIn(f"held ({why})", logs[-1])
                self.assertFalse(self.pl.fired())

    def test_a_new_request_makes_the_old_watcher_stale(self):
        old = self.pl.arm("play_music")
        new = self.pl.arm("play_playlist")
        self.clock.t += 14.0
        self.assertTrue(self.pl.expired(old))
        self.assertFalse(self.pl.claim(old))
        self.assertTrue(self.pl.claim(new))

    def test_finish_of_an_old_token_leaves_the_new_request(self):
        old = self.pl.arm("play_music")
        new = self.pl.arm("play_music")
        self.pl.finish(old)
        self.clock.t += 13.5
        self.assertTrue(self.pl.claim(new))

    def test_claim_is_atomic_across_threads(self):
        tok = self.pl.arm("play_music")
        self.clock.t += 13.5
        wins = []
        threads = [threading.Thread(target=lambda: wins.append(
            self.pl.claim(tok))) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wins.count(True), 1)

    def test_a_speak_error_never_raises(self):
        tok = self.pl.arm("play_music")

        def boom(_line):
            raise RuntimeError("audio")
        logs = []
        out = mp.run_watch(self.pl, tok, suppressed=lambda: None, speak=boom,
                           sleep=self.clock.sleep, log=logs.append)
        self.assertEqual(out, "")
        self.assertIn("failed", logs[-1])

    def test_one_line_per_owner_turn_not_per_action(self):
        # v3.0.38 review: a retry / second play in the SAME turn says
        # nothing more; the next turn's slow play may say one again.
        tok = self.pl.arm("play_music", turn=7.0)
        self.assertEqual(_watch(self.pl, tok, self.clock)[1], [mp.LINES[0]])
        tok = self.pl.arm("play_music", turn=7.0)
        out, said, _ = _watch(self.pl, tok, self.clock)
        self.assertEqual((out, said), ("", []))
        tok = self.pl.arm("play_music", turn=8.0)
        self.assertEqual(_watch(self.pl, tok, self.clock)[1], [mp.LINES[0]])
        # A turn whose first play said nothing (it returned first) keeps
        # its one line for the retry.
        tok = self.pl.arm("play_music", turn=9.0)
        self.pl.finish(tok)
        tok = self.pl.arm("play_music", turn=9.0)
        self.assertEqual(_watch(self.pl, tok, self.clock)[1], [mp.LINES[0]])

    def test_voice_live(self):
        self.assertTrue(mp.voice_live([0.05, -0.05] * 400, 0.008))
        self.assertFalse(mp.voice_live([0.001, -0.001] * 400, 0.008))
        self.assertFalse(mp.voice_live(None, 0.008))
        self.assertFalse(mp.voice_live([], 0.008))
        self.assertFalse(mp.voice_live(["x"], 0.008))

    def test_lines_are_short_and_in_persona(self):
        for line in mp.LINES:
            self.assertIn("sir", line)
            self.assertLessEqual(len(line.split()), 12)


if __name__ == "__main__":
    unittest.main()
