"""Monolith wiring for PROACTIVE_STATUS_IDLE_S (2026-12-11).

THE LIVE EVIDENCE (daily test 2026-12-11): at 13:37:40 a system-pulse rundown
("network / CPU / memory / windows ...") was spoken 10 s after a weather
answer and the next ask waited behind it; at 13:39:45 a RAM alert followed
straight after a turn; at 14:04 a server line and a job-output toast played.
All of them were inside a "stressed" quiet window that had opened earlier.
The speech-queue drain had no hold for "he is mid-conversation" and never
read the stress window.

Now an unprompted status line (core/pending_policy.is_status_line) is said
only once his last turn is PROACTIVE_STATUS_IDLE_S old and no stressed window
is open; otherwise it is dropped with a log line and a queue receipt. Other
lines (his timers, the weather) are untouched, and asking for the recap
(asked=True) speaks it.

Drives the REAL _speak_pending with the voice and the clock faked; the queue
lives in a temp dir. Synthetic lines only.

    python -m unittest tests.monolith.test_monolith_status_idle_gate
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith

PULSE = ("GPU pinned at 100 percent, sir. CPU 12 percent, memory 41 "
         "percent, 9 windows open.")
TIMER = "Reminder, sir — tea"
WEATHER = "Rain by 4 PM, sir."
SERVER_JOB = "Sir, the server finished a job."
SERVER_DOWN = "Sir, the server just went offline."
MONO = 100_000.0


@requires_monolith
class _Base(MonolithGlobalsTestCase):
    def setUp(self):
        bc = self.bc
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.queue = os.path.join(self._tmp.name, "pending_speech.json")
        self._p(bc, "PENDING_SPEECH_PATH", self.queue)
        self._p(bc, "__file__", os.path.join(self._tmp.name,
                                             "bobert_companion.py"))
        self.spoke: list = []
        self._p(bc, "_speak", lambda msg, **k: self.spoke.append(msg))
        self._p(bc, "_heartbeat")
        self._p(bc, "_speech_hold_active", return_value=False)
        self._p(bc, "_audio_flap_flush")
        # No presence / defer hold: this file tests the status gate alone.
        self._p(bc, "_presence_hold_reason", return_value="")
        self._p(bc, "_pending_defer_gap_left", return_value=0.0)
        bc._recent_spoken_messages.clear()
        self.mono = [MONO]
        self._p(bc, "_proactive_mono", side_effect=lambda: self.mono[0])
        self._p(bc, "PROACTIVE_STATUS_IDLE_S", 1200, create=True)
        self.stressed = [False]

        class _Mood:
            @staticmethod
            def is_stress_suppression_active(_mem, now=None):
                return self_ref.stressed[0]
        self_ref = self
        self._p(bc, "_voice_mood_response", _Mood)
        self._p(bc, "load_memory", return_value={})
        self.dropped: list = []
        self._p(bc._queue_receipts_mod, "note_dropped",
                side_effect=lambda e, why="", **k: self.dropped.append(
                    (e.get("source"), why)))
        old_turn = bc._last_owner_turn_at[0]
        self.addCleanup(bc._last_owner_turn_at.__setitem__, 0, old_turn)

    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def _write(self, entries):
        with open(self.queue, "w", encoding="utf-8") as f:
            json.dump(entries, f)

    def _read(self):
        if not os.path.exists(self.queue):
            return []
        with open(self.queue, encoding="utf-8") as f:
            return json.load(f)

    def _drain(self, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = self.bc._speak_pending(**kw)
        return out, buf.getvalue()

    def _owner_turn(self, seconds_ago):
        self.bc._last_owner_turn_at[0] = self.mono[0] - seconds_ago

    @staticmethod
    def _e(msg, src, age_s=5.0):
        return {"ts": time.time() - age_s, "message": msg, "source": src}


class StatusIdleGateTests(_Base):
    def test_mid_conversation_pulse_line_is_not_said(self):
        # 13:37:40: the pulse line 10 s after his weather turn.
        self._owner_turn(10)
        self._write([self._e(PULSE, "pulse"), self._e(TIMER, "timer")])
        _, log = self._drain()
        self.assertEqual(self.spoke, [TIMER])
        self.assertIn("status line not said (owner active", log)
        self.assertFalse(any(e.get("source") == "pulse" for e in self._read()))
        self.assertEqual([s for s, _ in self.dropped], ["pulse"])

    def test_idle_owner_hears_the_pulse_line(self):
        self._owner_turn(1300)
        self._write([self._e(PULSE, "pulse")])
        self._drain()
        self.assertEqual(self.spoke, [PULSE])

    def test_stressed_owner_does_not_hear_it_even_when_idle(self):
        self._owner_turn(1300)
        self.stressed[0] = True
        self._write([self._e(PULSE, "pulse"),
                     self._e(SERVER_JOB, "notification_triage:server")])
        _, log = self._drain()
        self.assertEqual(self.spoke, [])
        self.assertIn("status line not said (owner stressed)", log)
        self.assertEqual(self._read(), [])

    def test_other_lines_are_not_gated(self):
        self._owner_turn(10)
        self.stressed[0] = True
        self._write([self._e(WEATHER, "weather"),
                     self._e(SERVER_DOWN, "server_watch")])
        self._drain()
        self.assertEqual(self.spoke, [WEATHER, SERVER_DOWN])

    def test_zero_restores_the_old_behaviour(self):
        self._p(self.bc, "PROACTIVE_STATUS_IDLE_S", 0, create=True)
        self._owner_turn(10)
        self._write([self._e(PULSE, "pulse")])
        self._drain()
        self.assertEqual(self.spoke, [PULSE])

    def test_asked_drain_speaks_the_status_line(self):
        self._owner_turn(5)
        self._write([self._e(PULSE, "pulse")])
        self._drain(asked=True)
        self.assertEqual(self.spoke, [PULSE])

    def test_no_turn_yet_this_run_is_idle(self):
        self.bc._last_owner_turn_at[0] = 0.0
        self._write([self._e(PULSE, "pulse")])
        self._drain()
        self.assertEqual(self.spoke, [PULSE])


class HelperTests(_Base):
    def test_reasons(self):
        self._owner_turn(30)
        self.assertEqual(self.bc._status_line_quiet_reason(),
                         "owner active 30 s ago")
        self._owner_turn(1300)
        self.assertEqual(self.bc.status_speech_quiet_reason(), "")
        self.stressed[0] = True
        self.assertEqual(self.bc.status_speech_quiet_reason(),
                         "owner stressed")

    def test_fails_open(self):
        self._p(self.bc, "_proactive_mono", side_effect=RuntimeError("x"))
        self._owner_turn(30)
        self.assertEqual(self.bc._status_line_quiet_reason(), "")

    def test_config_default(self):
        import core.config as cfg
        self.assertEqual(cfg.PROACTIVE_STATUS_IDLE_S, 1200)
        self.assertIn("PROACTIVE_STATUS_IDLE_S", self.bc._TURN_FLAG_KEYS)


if __name__ == "__main__":
    unittest.main()
