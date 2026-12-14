"""The clone voice runaway guard (core/clone_voice_client.py; built 2026-12-11,
ported to v3.0.38 on 2026-12-13 with an evidence-based play limit).

Light tier: every request goes to the FAKE loopback server
(tests/_clone_voice_fake.py); nothing is played, nothing touches a GPU.

The "gibberish" the owner heard: the clone model sometimes renders a take far
longer than its text needs (it babbles on), and until 2026-12-13 such a take
still PLAYED (only the disk tier refused to keep it; live: a 6.64x take). His
rule: "he speaks in the Jarvis voice every time" -- so a runaway take

  * is never played as it is and never cached (memory or disk);
  * the same line is rendered once more in the clone voice, within the
    line's own deadline, and that take plays if it is within the limit;
  * else the take is cut at a clean pause near its expected length;
  * else Kokoro voices the line (reason 'runaway': not a failure, so the
    clone never cools down over it);
  * one '[clone-runaway]' log line per event, never the words.

A normal take is never caught: the play limit (core.clone_render_cache
GATE_PLAY_MAX, 2.0x) sits above the whole normal spread, and a short line
also needs GATE_PLAY_MIN_EXCESS_MS of extra audio.
"""
from __future__ import annotations

import io
import threading
import time
import unittest
import wave

import numpy as np

from core import clone_render_cache as crc
from core import clone_voice_client as cvc
from tests.test_clone_voice_client import _Base

SR = 24000
LINE = "The lamp in the study is off now, sir."        # nothing to normalise
N = crc.spoken_chars(LINE)
EXPECTED_S = (crc.GATE_FIXED_MS + crc.GATE_MS_PER_CHAR * N) / 1000.0


def wav_of(*segments, sr: int = SR) -> bytes:
    """16-bit mono WAV from (kind, seconds) segments: 'tone' (a 220 Hz tone,
    speech) or 'quiet' (silence)."""
    parts = []
    for kind, secs in segments:
        n = int(round(secs * sr))
        if kind == "tone":
            t = np.arange(n, dtype=np.float32) / sr
            parts.append(0.3 * np.sin(2 * np.pi * 220.0 * t))
        else:
            parts.append(np.zeros(n, dtype=np.float32))
    a = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm = np.round(a * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


GOOD = wav_of(("quiet", 0.05), ("tone", 0.9 * EXPECTED_S - 0.15),
              ("quiet", 0.1))
# A slow but ordinary take: past the disk band, inside the play limit.
SLOW = wav_of(("quiet", 0.05), ("tone", 1.8 * EXPECTED_S - 0.15),
              ("quiet", 0.1))
# Babble with no pause at all: 3x the expected length.
BABBLE = wav_of(("tone", 3.0 * EXPECTED_S))
# The words, a clean pause near the expected length, then babble: ~2.6x.
BABBLE_AFTER_PAUSE = wav_of(("quiet", 0.05), ("tone", 0.9 * EXPECTED_S),
                            ("quiet", 0.4), ("tone", 1.5 * EXPECTED_S))


class _SeqWavs(dict):
    """The fake's wav_for: each request for a text takes the next WAV of its
    list (the last one repeats)."""

    def __init__(self, seqs: dict):
        super().__init__()
        self._seqs = {k: list(v) for k, v in seqs.items()}

    def get(self, key, default=None):
        q = self._seqs.get(key)
        if not q:
            return default
        return q.pop(0) if len(q) > 1 else q[0]


def _ratio(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav), "rb") as w:
        ms = 1000.0 * w.getnframes() / w.getframerate()
    return crc.take_ratio(ms, N)


class FixtureTests(unittest.TestCase):
    def test_the_fixtures_sit_where_the_tests_need_them(self):
        self.assertLess(_ratio(GOOD), crc.GATE_DEFAULT_BAND[1])
        self.assertGreater(_ratio(SLOW), crc.GATE_DEFAULT_BAND[1])
        self.assertFalse(cvc.is_runaway(_ratio(SLOW), N))
        self.assertTrue(cvc.is_runaway(_ratio(BABBLE), N))
        self.assertTrue(cvc.is_runaway(_ratio(BABBLE_AFTER_PAUSE), N))


class PlayLimitTests(unittest.TestCase):
    def test_the_play_limit_sits_above_the_disk_band(self):
        # The disk band decides what is KEPT; the play limit what is HEARD,
        # and it must never be tighter.
        self.assertGreater(crc.GATE_PLAY_MAX, crc.GATE_DEFAULT_BAND[1])

    def test_live_evidence_normal_spread_plays_garbled_takes_do_not(self):
        # 12-13 take-gate history: the normal top takes 1.64-1.86x play;
        # the takes heard as gibberish (2.61x on 12-11, 6.64x on 12-13, at
        # 55 and 42 spoken characters) never do.
        for r in (0.76, 1.0, 1.5, 1.64, 1.86, crc.GATE_PLAY_MAX):
            self.assertFalse(cvc.is_runaway(r, 42), r)
        self.assertTrue(cvc.is_runaway(2.61, 55))
        self.assertTrue(cvc.is_runaway(6.64, 42))

    def test_the_limit_and_the_unmeasurable(self):
        self.assertFalse(cvc.is_runaway(1.0))
        self.assertFalse(cvc.is_runaway(crc.GATE_PLAY_MAX))
        self.assertTrue(cvc.is_runaway(crc.GATE_PLAY_MAX + 0.01))
        self.assertTrue(cvc.is_runaway(4.02))
        self.assertTrue(cvc.is_runaway(None))
        self.assertTrue(cvc.is_runaway(float("nan")))
        self.assertTrue(crc.past_play_limit("junk"))

    def test_a_short_take_is_not_a_runaway(self):
        # Skipped words are not babble (and none under 0.76x was ever seen).
        self.assertFalse(cvc.is_runaway(0.5, 40))
        self.assertFalse(cvc.is_runaway(0.05, 40))

    def test_a_short_line_needs_a_second_of_extra_audio(self):
        # "Hi." expects ~0.45 s; a natural take with its silences can run
        # ~2x without being babble.
        n = crc.spoken_chars("Hi.")
        exp_ms = crc.GATE_FIXED_MS + crc.GATE_MS_PER_CHAR * n
        r_floor = 1.0 + crc.GATE_PLAY_MIN_EXCESS_MS / exp_ms
        self.assertGreater(r_floor, crc.GATE_PLAY_MAX)
        self.assertFalse(cvc.is_runaway(r_floor - 0.05, n))
        self.assertTrue(cvc.is_runaway(r_floor + 0.05, n))
        # A long line is caught just past the limit.
        self.assertTrue(cvc.is_runaway(crc.GATE_PLAY_MAX + 0.05, 60))


class TrimRunawayTests(unittest.TestCase):
    @staticmethod
    def pcm(*segments) -> np.ndarray:
        pcm, _sr = cvc.decode_wav_pcm16(wav_of(*segments))
        return pcm

    def test_cuts_at_the_clean_pause_near_the_expected_length(self):
        p = self.pcm(("quiet", 0.05), ("tone", 0.9 * EXPECTED_S),
                     ("quiet", 0.4), ("tone", 2.0))
        cut = cvc.trim_runaway(p, SR, N)
        self.assertIsNotNone(cut)
        self.assertEqual(cut.dtype, np.int16)
        pause_at = 0.05 + 0.9 * EXPECTED_S
        self.assertAlmostEqual(cut.size / SR, pause_at + cvc.TAIL_KEEP_S,
                               delta=0.03)
        # Nothing of the babble after the pause is left.
        self.assertFalse(np.any(cut[int((pause_at + 0.02) * SR):]))
        self.assertFalse(cvc.is_runaway(
            crc.take_ratio(1000.0 * cut.size / SR, N), N))

    def test_no_pause_means_no_cut(self):
        self.assertIsNone(cvc.trim_runaway(
            self.pcm(("tone", 3.0 * EXPECTED_S)), SR, N))

    def test_a_pause_too_short_or_outside_the_window_is_not_clean(self):
        short = self.pcm(("tone", EXPECTED_S), ("quiet", 0.08),
                         ("tone", 2.0))
        self.assertIsNone(cvc.trim_runaway(short, SR, N))
        early = self.pcm(("tone", 0.3 * EXPECTED_S), ("quiet", 0.4),
                         ("tone", 3.0))
        self.assertIsNone(cvc.trim_runaway(early, SR, N))
        late = self.pcm(("tone", 1.6 * EXPECTED_S), ("quiet", 0.4),
                        ("tone", 1.0))
        self.assertIsNone(cvc.trim_runaway(late, SR, N))

    def test_never_raises(self):
        self.assertIsNone(cvc.trim_runaway(np.zeros(0, np.int16), SR, 10))
        self.assertIsNone(cvc.trim_runaway(np.zeros(SR, np.int16), SR, 10))
        self.assertIsNone(cvc.trim_runaway(None, SR, 10))
        self.assertIsNone(cvc.trim_runaway(self.pcm(("tone", 1.0)), 0, 10))


class RenderGuardTests(_Base):
    def guarded(self, *wavs, **kw):
        srv = self.server(**kw)
        srv.wav_for = _SeqWavs({LINE: list(wavs)})
        c, _ = self.ready_client(srv)
        return c, srv

    def runaway_logs(self) -> list:
        return [m for m in self.logs if "[clone-runaway]" in m]

    def assert_wordless(self):
        for m in self.runaway_logs():
            for word in ("lamp", "study", "sir"):
                self.assertNotIn(word, m)

    def test_an_in_band_take_is_untouched(self):
        c, srv = self.guarded(GOOD)
        out = c.render(LINE, 2.5)
        self.assertTrue(out.ok)
        self.assertEqual(out.runaway, "")
        self.assertEqual(srv.tts_texts(), [LINE])
        self.assertEqual(self.runaway_logs(), [])
        self.assertEqual(c.render(LINE, 2.5).cache, "mem")

    def test_a_slow_ordinary_take_plays_untouched(self):
        # Never rejecting normal takes: past the disk band but inside the
        # play limit, it plays as it always did, with no second render.
        c, srv = self.guarded(SLOW)
        out = c.render(LINE, 2.5)
        self.assertTrue(out.ok)
        self.assertEqual(out.runaway, "")
        self.assertEqual(srv.tts_texts(), [LINE])
        self.assertEqual(self.runaway_logs(), [])

    def test_a_natural_short_ack_is_never_a_runaway(self):
        # 'Hi.' with the fake's lead and tail silence is ~1.9x its expected
        # length; a 1.3 s take of it is still under the extra-audio floor.
        for speech_s in (0.5, 0.95):
            with self.subTest(speech_s=speech_s):
                srv = self.server()
                srv.wav_for = {"Hi.": wav_of(("quiet", 0.05),
                                             ("tone", speech_s),
                                             ("quiet", 0.3))}
                c, _ = self.ready_client(srv)
                out = c.render("Hi.", 2.5)
                self.assertTrue(out.ok, out.reason)
                self.assertEqual(out.runaway, "")
                self.assertEqual(srv.tts_texts(), ["Hi."])

    def test_a_runaway_is_rendered_again_and_the_fresh_take_plays(self):
        c, srv = self.guarded(BABBLE, GOOD)
        out = c.render(LINE, 2.5)
        self.assertTrue(out.ok, out.reason)
        self.assertEqual(out.runaway, "retried")
        self.assertEqual(srv.tts_texts(), [LINE, LINE])
        # The audio is the second take's, not the babble.
        self.assertLess(out.audio.size / SR, 1.2 * EXPECTED_S)
        self.assertLess(out.audio_ms, 1000.0 * 1.2 * EXPECTED_S)
        self.assertEqual(c.failures(), 0)
        logs = self.runaway_logs()
        self.assertEqual(len(logs), 1, self.logs)
        self.assertIn("a second take", logs[0])
        self.assertIn("play limit", logs[0])
        self.assert_wordless()
        # The good take is cached; the babble never was.
        again = c.render(LINE, 2.5)
        self.assertEqual(again.cache, "mem")
        np.testing.assert_array_equal(again.audio, out.audio)
        self.assertEqual(len(srv.tts_texts()), 2)

    def test_two_runaways_with_a_clean_pause_play_trimmed_and_uncached(self):
        c, srv = self.guarded(BABBLE_AFTER_PAUSE, BABBLE)
        out = c.render(LINE, 2.5)
        self.assertTrue(out.ok, out.reason)
        self.assertEqual(out.runaway, "trimmed")
        self.assertLess(out.audio.size / SR, 1.2 * EXPECTED_S)
        self.assertEqual(len(srv.tts_texts()), 2)
        self.assertEqual(c.failures(), 0)
        logs = self.runaway_logs()
        self.assertEqual(len(logs), 1, self.logs)
        self.assertIn("trimmed", logs[0])
        self.assert_wordless()
        # Never cached: the next saying is rendered afresh.
        self.assertEqual(c.render(LINE, 2.5).cache, "")
        self.assertEqual(len(srv.tts_texts()), 4)

    def test_two_runaways_without_a_pause_go_to_kokoro_uncounted(self):
        c, srv = self.guarded(BABBLE, BABBLE)
        out = c.render(LINE, 2.5)
        self.assertFalse(out.ok)
        self.assertIsNone(out.audio)
        self.assertEqual((out.reason, out.runaway), ("runaway", "dropped"))
        self.assertTrue(out.attempted)
        self.assertFalse(out.counted)
        self.assertEqual(c.failures(), 0)
        self.assertEqual(c.status()[0], "ready")
        logs = self.runaway_logs()
        self.assertEqual(len(logs), 1, self.logs)
        self.assertIn("Kokoro voices this line", logs[0])
        self.assertIn("not counted", logs[0])
        self.assert_wordless()
        # Many of them never rest the clone (not failures).
        for _ in range(cvc.MAX_FAILURES + 1):
            self.assertEqual(c.render(LINE, 2.5).reason, "runaway")
        self.assertEqual(c.status()[0], "ready")
        self.assertEqual(c.cache_len(), 0)

    def test_a_background_render_runaway_makes_no_clip(self):
        # Filler clips and seeds (count=False) take the same path: a runaway
        # is never a clip either.
        c, srv = self.guarded(BABBLE, BABBLE)
        out = c.render(LINE, 2.5, count=False)
        self.assertFalse(out.ok)
        self.assertEqual(out.reason, "runaway")
        self.assertFalse(out.counted)
        self.assertEqual(c.cache_len(), 0)

    def test_a_background_render_never_returns_a_trimmed_take(self):
        # Review T1: a trimmed take would be kept by its background caller
        # (the filler cache for the whole session, the seeder) - nobody is
        # waiting on it, so it is dropped like any other runaway.
        c, srv = self.guarded(BABBLE_AFTER_PAUSE, BABBLE)
        out = c.render(LINE, 2.5, count=False)
        self.assertFalse(out.ok)
        self.assertIsNone(out.audio)
        self.assertEqual((out.reason, out.runaway), ("runaway", "dropped"))
        self.assertFalse(out.counted)
        self.assertEqual(c.failures(), 0)
        self.assertEqual(c.cache_len(), 0)

    def test_no_second_take_when_the_deadline_has_no_room(self):
        # The first take used most of the line's deadline: no second render
        # (it would stall the reply), straight to the trim.
        c, srv = self.guarded(BABBLE_AFTER_PAUSE, GOOD, tts_delay=0.45)
        t0 = time.monotonic()
        out = c.render(LINE, 0.5)
        self.assertLess(time.monotonic() - t0, 0.5 + 0.3)
        self.assertEqual(srv.tts_texts(), [LINE])
        self.assertEqual(out.runaway, "trimmed")
        self.assertIn("no time left", self.runaway_logs()[0])

    def test_a_second_take_that_runs_out_the_deadline_is_not_counted(self):
        calls = []

        def latency(_t):
            calls.append(1)
            return 0.0 if len(calls) == 1 else 5.0
        c, srv = self.guarded(BABBLE, GOOD, latency_for=latency)
        t0 = time.monotonic()
        out = c.render(LINE, 2.0)
        self.assertLess(time.monotonic() - t0, 2.0 + 0.5)    # the deadline
        self.assertEqual(len(srv.tts_texts()), 2)
        self.assertEqual((out.reason, out.runaway), ("runaway", "dropped"))
        self.assertFalse(out.counted)
        self.assertEqual(c.failures(), 0)
        self.assertIn("second take failed", self.runaway_logs()[0])

    def test_a_reply_stopped_during_the_second_take_is_cancelled(self):
        calls = []

        def latency(_t):
            calls.append(1)
            return 0.0 if len(calls) == 1 else 5.0
        c, srv = self.guarded(BABBLE, GOOD, latency_for=latency)
        stop = threading.Event()
        timer = threading.Timer(0.3, stop.set)
        timer.start()
        self.addCleanup(timer.cancel)
        t0 = time.monotonic()
        out = c.render(LINE, 2.5, needed_by=t0 + 10.0, cancel=stop)
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertTrue(out.cancelled)
        self.assertFalse(out.counted)
        self.assertEqual(c.failures(), 0)

    def test_a_look_ahead_line_uses_its_needed_by_room_for_the_retry(self):
        c, srv = self.guarded(BABBLE, GOOD, tts_delay=0.3)
        out = c.render(LINE, 0.4, needed_by=time.monotonic() + 5.0)
        self.assertTrue(out.ok, out.reason)
        self.assertEqual(out.runaway, "retried")
        self.assertEqual(len(srv.tts_texts()), 2)


class RunawayGuardCountsSpokenNumbersTests(unittest.TestCase):
    """A comma-grouped number is measured as the words the clone says, so a
    correct long readout is never taken for a runaway."""

    LINE = "Two to the power of thirty-two is 4,294,967,296, sir."

    def test_take_of_expected_length_is_not_a_runaway(self):
        spoken = crc.normalise_text(cvc._normalize_text(self.LINE))
        n = crc.spoken_chars(spoken)
        self.assertGreater(n, len(self.LINE))
        audio_ms = 1.3 * (crc.GATE_FIXED_MS + crc.GATE_MS_PER_CHAR * n)
        self.assertFalse(cvc.is_runaway(crc.take_ratio(audio_ms, n), n))


if __name__ == "__main__":
    unittest.main()
