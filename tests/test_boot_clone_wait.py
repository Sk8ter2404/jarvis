"""Boot holds JARVIS's first words for the clone voice (2026-12-11).

The clone voice server loads in ~30 s on its own daemon while the boot
greeting is due ~15 s in, so every boot opened in the Kokoro fallback voice.
BOOT_WAIT_FOR_CLONE_S (60 s; 0 = off): main() arms one deadline right after
it starts the server (_boot_speech_gate_arm), holds before the greeting until
the clone is ready, has failed / cooled down, or the deadline passes
(_boot_hold_speech_for_clone -> _boot_clone_wait), then opens a gate that a
line from a BACKGROUND thread waits on at the top of _speak
(_boot_speech_gate_wait), before any lock.

Pinned here, with injected fake clocks (time.monotonic's unit throughout;
the heartbeat keeps its own time.time stamp, as the watchdog reads it):
  * ready after N polls; down / cooldown stops the wait early; the cap;
  * nothing to wait for (not selected, may not start = test harness /
    staging, cap 0, already ready / down) returns at once, logs nothing;
  * the main-loop heartbeat is refreshed on every poll;
  * the gate opens even when the wait raises; arming opens it at once when
    the feature is off or there is no start to wait for;
  * a background _speak in the window waits, then proceeds;
  * the main thread never waits on the gate (main() is the one holding).

    python -m unittest tests.test_boot_clone_wait -v
"""
from __future__ import annotations

import contextlib
import threading
import unittest
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith


class FakeClock:
    """A monotonic clock that only moves when the fake sleep says so."""

    def __init__(self, t: float = 1000.0):
        self.t = float(t)
        self.sleeps: list = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


class Statuses:
    """status_fn returning the given (status, reason) pairs in order, then
    the last one forever."""

    def __init__(self, *seq):
        self.seq = list(seq)
        self.calls = 0

    def __call__(self):
        i = min(self.calls, len(self.seq) - 1)
        self.calls += 1
        return self.seq[i]


STARTING = ("starting", "")
READY = ("ready", "")


class _Stop(Exception):
    """Raised by a patched step just past the gate in _speak."""


class _Base(MonolithGlobalsTestCase):
    def setUp(self):
        bc = self.bc
        self._saved_until = bc._boot_speech_gate_until[0]
        self._saved_set = bc._boot_speech_gate.is_set()
        bc._boot_speech_gate.clear()
        bc._boot_speech_gate_until[0] = None
        self.logs: list = []
        self.beats = [0]

    def tearDown(self):
        bc = self.bc
        bc._boot_speech_gate_until[0] = self._saved_until
        if self._saved_set:
            bc._boot_speech_gate.set()
        else:
            bc._boot_speech_gate.clear()

    @contextlib.contextmanager
    def clone_on(self):
        """The clone voice server selected and allowed to start (the test
        harness itself may not start one, so both are patched)."""
        with mock.patch.object(self.bc, "_clone_server_selected",
                               return_value=True), \
                mock.patch.object(self.bc, "_clone_server_may_start",
                                  return_value=True):
            yield

    def beat(self):
        self.beats[0] += 1

    def wait(self, clk, status, cap=10.0, poll=0.5):
        with self.clone_on():
            return self.bc._boot_clone_wait(
                cap, status_fn=status, clock=clk, sleep=clk.sleep,
                beat=self.beat, log=self.logs.append, poll_s=poll)


@requires_monolith
class BootCloneWaitTests(_Base):
    def test_ready_after_three_polls(self):
        clk = FakeClock()
        st = Statuses(STARTING, STARTING, STARTING, STARTING, READY)
        out = self.wait(clk, st)
        self.assertEqual(out, "ready")
        self.assertEqual(clk.sleeps, [0.5, 0.5, 0.5])
        self.assertEqual(self.logs, [
            "  [boot] held speech 1.5 s for the clone voice (ready)"])

    def test_down_stops_the_wait_early(self):
        clk = FakeClock()
        st = Statuses(STARTING, STARTING, ("down", "the server exited"))
        out = self.wait(clk, st, cap=60.0)
        self.assertEqual(out, "gave up: the server exited")
        self.assertEqual(clk.sleeps, [0.5])
        self.assertEqual(self.logs, [
            "  [boot] held speech 0.5 s for the clone voice "
            "(gave up: the server exited)"])

    def test_cooldown_without_reason_stops_the_wait(self):
        clk = FakeClock()
        st = Statuses(STARTING, STARTING, STARTING, ("cooldown", ""))
        out = self.wait(clk, st, cap=60.0)
        self.assertEqual(out, "gave up: the voice server is cooldown")
        self.assertEqual(len(clk.sleeps), 2)

    def test_cap_reached(self):
        clk = FakeClock()
        out = self.wait(clk, Statuses(STARTING), cap=2.0, poll=0.5)
        self.assertTrue(out.startswith("gave up: still starting"), out)
        self.assertAlmostEqual(sum(clk.sleeps), 2.0)
        self.assertEqual(len(self.logs), 1)
        self.assertIn("held speech 2.0 s", self.logs[0])

    def test_last_poll_never_oversleeps_the_cap(self):
        clk = FakeClock()
        self.wait(clk, Statuses(STARTING), cap=1.2, poll=0.5)
        self.assertAlmostEqual(clk.sleeps[-1], 0.2)
        self.assertLessEqual(max(clk.sleeps), 0.5)
        self.assertAlmostEqual(sum(clk.sleeps), 1.2)

    def test_heartbeat_refreshed_on_every_poll(self):
        clk = FakeClock()
        st = Statuses(STARTING, STARTING, STARTING, READY)
        self.wait(clk, st)
        # one beat per status read
        self.assertEqual(self.beats[0], 3)
        self.assertGreaterEqual(self.beats[0], len(clk.sleeps) + 1)

    def test_default_beat_stamps_the_main_loop_heartbeat(self):
        bc = self.bc
        bc._main_loop_heartbeat[0] = 0.0
        seen = []
        clk = FakeClock()

        def sleep(s):
            seen.append(bc._main_loop_heartbeat[0])
            bc._main_loop_heartbeat[0] = 0.0   # stale again for the next poll
            clk.sleep(s)

        st = Statuses(STARTING, STARTING, STARTING, READY)
        with self.clone_on():
            bc._boot_clone_wait(10.0, status_fn=st, clock=clk, sleep=sleep,
                                log=self.logs.append, poll_s=0.5)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(v > 0.0 for v in seen), seen)
        self.assertGreater(bc._main_loop_heartbeat[0], 0.0)

    def test_returns_at_once_when_nothing_to_wait_for(self):
        bc = self.bc
        # not selected
        with mock.patch.object(bc, "_clone_server_selected",
                               return_value=False), \
                mock.patch.object(bc, "_clone_server_may_start",
                                  return_value=True):
            clk, st = FakeClock(), Statuses(STARTING)
            self.assertEqual(bc._boot_clone_wait(
                10.0, status_fn=st, clock=clk, sleep=clk.sleep,
                beat=self.beat, log=self.logs.append), "skipped")
            self.assertEqual(st.calls, 0)
            self.assertEqual(clk.sleeps, [])
        # may not start: the REAL gate in the test harness (JARVIS_TEST_MODE)
        with mock.patch.object(bc, "_clone_server_selected",
                               return_value=True):
            self.assertFalse(bc._clone_server_may_start())
            clk, st = FakeClock(), Statuses(STARTING)
            self.assertEqual(bc._boot_clone_wait(
                10.0, status_fn=st, clock=clk, sleep=clk.sleep,
                beat=self.beat, log=self.logs.append), "skipped")
            self.assertEqual(clk.sleeps, [])
        # cap 0, explicit and from the config
        clk, st = FakeClock(), Statuses(STARTING)
        self.assertEqual(self.wait(clk, st, cap=0.0), "off")
        with mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", 0.0):
            self.assertEqual(self.wait(clk, st, cap=None), "off")
        self.assertEqual(st.calls, 0)
        # already ready / already down
        for status in (READY, ("down", "no profile"), ("idle", "")):
            clk = FakeClock()
            self.assertEqual(self.wait(clk, Statuses(status)), "skipped")
            self.assertEqual(clk.sleeps, [])
        self.assertEqual(self.logs, [])
        self.assertEqual(self.beats[0], 0)

    def test_cap_setting_is_bounded(self):
        bc = self.bc
        for raw, want in ((60.0, 60.0), (-5, 0.0), (999, 120.0),
                          ("junk", 60.0), (float("nan"), 60.0), (0, 0.0)):
            with mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", raw):
                self.assertEqual(bc._boot_clone_wait_cap(), want, raw)

    def test_shipped_default_is_sixty_seconds(self):
        import core.config as cfg
        self.assertEqual(cfg.BOOT_WAIT_FOR_CLONE_S, 60.0)


@requires_monolith
class BootSpeechGateTests(_Base):
    def test_arm_opens_the_gate_at_once_when_disabled(self):
        bc = self.bc
        clk = FakeClock()
        with self.clone_on(), \
                mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", 0.0):
            self.assertFalse(bc._boot_speech_gate_arm(
                clock=clk, status_fn=Statuses(STARTING)))
        self.assertTrue(bc._boot_speech_gate.is_set())
        self.assertIsNone(bc._boot_speech_gate_until[0])

    def test_arm_opens_the_gate_when_nothing_is_starting(self):
        bc = self.bc
        for status in (READY, ("down", "x"), ("idle", "")):
            bc._boot_speech_gate.clear()
            with self.clone_on(), \
                    mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", 60.0):
                self.assertFalse(bc._boot_speech_gate_arm(
                    clock=FakeClock(), status_fn=Statuses(status)))
            self.assertTrue(bc._boot_speech_gate.is_set(), status)
        # the test harness itself (may not start): opens too
        bc._boot_speech_gate.clear()
        with mock.patch.object(bc, "_clone_server_selected",
                               return_value=True):
            self.assertFalse(bc._boot_speech_gate_arm(
                clock=FakeClock(), status_fn=Statuses(STARTING)))
        self.assertTrue(bc._boot_speech_gate.is_set())

    def test_arm_fixes_one_deadline_while_starting(self):
        bc = self.bc
        clk = FakeClock(500.0)
        with self.clone_on(), \
                mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", 60.0):
            self.assertTrue(bc._boot_speech_gate_arm(
                clock=clk, status_fn=Statuses(STARTING)))
        self.assertFalse(bc._boot_speech_gate.is_set())
        self.assertEqual(bc._boot_speech_gate_until[0], 560.0)

    def _unmuted(self):
        bc = self.bc
        saved = bc._tts_muted[0]
        bc._tts_muted[0] = False
        self.addCleanup(lambda: bc._tts_muted.__setitem__(0, saved))

    def test_hold_waits_the_time_left_then_keeps_lines_held(self):
        """The hold waits for the time left, then does NOT open the gate
        (background lines stay held through the greeting); it moves the
        background deadline to now + the greeting grace."""
        bc = self.bc
        self._unmuted()
        bc._boot_speech_gate_until[0] = 560.0
        clk = FakeClock(520.0)
        got = {}

        def fake_wait(cap_s):
            got["cap"] = cap_s
            got["open_during"] = bc._boot_speech_gate.is_set()
            clk.t += 7.0
            return "ready"

        self.assertEqual(bc._boot_hold_speech_for_clone(fake_wait, clock=clk),
                         "ready")
        self.assertEqual(got, {"cap": 40.0, "open_during": False})
        self.assertFalse(bc._boot_speech_gate.is_set())
        self.assertEqual(bc._boot_speech_gate_until[0],
                         527.0 + bc._BOOT_GREETING_GRACE_S)
        bc._boot_speech_gate_open()
        self.assertTrue(bc._boot_speech_gate.is_set())

    def test_hold_does_not_wait_while_muted(self):
        """Muted boot: nothing would be spoken, so main() must not sit in
        the hold (the mic would open later for nothing)."""
        bc = self.bc
        bc._boot_speech_gate_until[0] = 560.0
        called = []
        clk = FakeClock(520.0)
        with mock.patch.object(bc, "_tts_muted", [True]):
            out = bc._boot_hold_speech_for_clone(
                lambda cap_s: called.append(cap_s) or "ready", clock=clk)
        self.assertEqual(out, "muted")
        self.assertEqual(called, [])
        self.assertEqual(clk.sleeps, [])
        # still bounded for background lines, and opened by main()'s finally
        self.assertEqual(bc._boot_speech_gate_until[0],
                         520.0 + bc._BOOT_GREETING_GRACE_S)
        bc._boot_speech_gate_open()
        self.assertTrue(bc._boot_speech_gate.is_set())

    def test_muted_and_starting_through_the_real_wait_never_sleeps(self):
        bc = self.bc
        clk = FakeClock(500.0)
        with self.clone_on(), \
                mock.patch.object(bc, "BOOT_WAIT_FOR_CLONE_S", 60.0), \
                mock.patch.object(bc, "_tts_muted", [True]):
            self.assertTrue(bc._boot_speech_gate_arm(
                clock=clk, status_fn=Statuses(STARTING)))
            with mock.patch.object(bc._cvc.CLIENT, "status",
                                   return_value=STARTING), \
                    mock.patch.object(bc.time, "sleep") as sl:
                out = bc._boot_hold_speech_for_clone(clock=clk)
        self.assertEqual(out, "muted")
        sl.assert_not_called()

    def test_hold_error_still_bounds_the_background_deadline(self):
        bc = self.bc
        self._unmuted()
        bc._boot_speech_gate_until[0] = 560.0

        def boom(cap_s):
            raise RuntimeError("status read failed")

        with mock.patch("builtins.print") as p:
            out = bc._boot_hold_speech_for_clone(boom, clock=FakeClock(520.0))
        self.assertEqual(out, "error")
        self.assertEqual(bc._boot_speech_gate_until[0],
                         520.0 + bc._BOOT_GREETING_GRACE_S)
        self.assertIn("clone voice wait failed", p.call_args[0][0])

    def test_hold_unarmed_does_not_wait(self):
        bc = self.bc
        called = []
        out = bc._boot_hold_speech_for_clone(lambda cap_s: called.append(1))
        self.assertEqual(out, "skipped")
        self.assertEqual(called, [])
        self.assertIsNone(bc._boot_speech_gate_until[0])

    def test_held_line_released_only_after_the_greeting(self):
        """A background line held at the gate stays held through the end of
        the hold and the greeting, and goes only when main() opens the gate
        after the greeting block (not onto the boot sting)."""
        bc = self.bc
        self._unmuted()
        import time as _time
        bc._boot_speech_gate_until[0] = _time.monotonic() + 30.0
        with mock.patch.object(bc, "_clone_server_may_start",
                               return_value=True):
            th, passed = self._speak_on_thread("You have a new message.")
            th.start()
            self.assertFalse(passed.wait(0.2))
            # the hold ends (clone ready): the line is still held
            self.assertEqual(bc._boot_hold_speech_for_clone(
                lambda cap_s: "ready"), "ready")
            self.assertFalse(passed.wait(0.3))
            # the greeting is being spoken: still held
            self.assertFalse(passed.wait(0.2))
            bc._boot_speech_gate_open()      # main()'s finally
            self.assertTrue(passed.wait(5.0))
            th.join(5.0)
            self.assertFalse(th.is_alive())

    def test_background_wait_follows_the_moved_deadline(self):
        """A waiter that timed out on the old deadline re-reads it when the
        hold moved it, so it does not wake onto the greeting."""
        bc = self.bc
        bc._boot_speech_gate_until[0] = 1000.0
        waits = []
        clk = FakeClock(990.0)

        class FakeEvent:
            def is_set(self):
                return False

            def wait(self, timeout=None):
                waits.append(timeout)
                clk.t += timeout
                if len(waits) == 1:
                    bc._boot_speech_gate_until[0] = 1015.0
                return False

        out = []
        with mock.patch.object(bc, "_boot_speech_gate", FakeEvent()), \
                mock.patch.object(bc, "_clone_server_may_start",
                                  return_value=True), \
                mock.patch.object(bc, "_tts_muted", [False]):
            th = threading.Thread(target=lambda: out.append(
                bc._boot_speech_gate_wait(clock=clk)))
            th.start()
            th.join(5.0)
        self.assertEqual(waits, [10.0, 15.0])
        self.assertEqual(out, [25.0])

    def test_main_wires_arm_hold_greeting_then_open_in_order(self):
        """main(): kick -> arm -> hold -> greeting (iron_man_boot, the
        boot_sequence fallback, the plain greeting) -> open the gate in a
        finally -> suit-up. Each feature call exactly once."""
        import inspect
        import re
        src = inspect.getsource(self.bc.main)
        for call in ("_boot_speech_gate_arm()", "_boot_hold_speech_for_clone()",
                     "_boot_speech_gate_open()"):
            self.assertEqual(src.count(call), 1, call)
        kick = src.index("_clone_server_kick()")
        arm = src.index("_boot_speech_gate_arm()")
        hold = src.index("_boot_hold_speech_for_clone()")
        iron = src.index("play_iron_man_boot(")
        seq = src.index("play_boot_sequence(")
        plain = src.index("_speak(greeting)")
        opn = src.index("_boot_speech_gate_open()")
        suit = src.index("suit_up")
        self.assertLess(kick, arm)
        self.assertLess(arm, hold)
        self.assertLess(hold, iron)
        self.assertLess(iron, seq)
        self.assertLess(seq, plain)
        self.assertLess(plain, opn)
        self.assertLess(opn, suit)
        # the hold and the greeting sit in a try whose finally opens the gate
        between = src[:opn]
        self.assertTrue(re.search(
            r"\n(\s*)try:\n\s*_boot_hold_speech_for_clone\(\)", between))
        self.assertTrue(re.search(r"finally:\n(\s*#[^\n]*\n)*\s*"
                                  r"_boot_speech_gate_open\(\)", src))

    def _speak_on_thread(self, text="Good morning, sir."):
        """Run the REAL _speak on a background thread; the step right after
        the gate (_parse_intent_tag) records that it got through and stops
        the line there. Returns (thread, passed-event)."""
        bc = self.bc
        passed = threading.Event()

        def parse(_t):
            passed.set()
            raise _Stop()

        def run():
            try:
                bc._speak(text)
            except _Stop:
                pass

        p1 = mock.patch.object(bc, "_parse_intent_tag", side_effect=parse)
        p2 = mock.patch.object(bc, "_session_start_time", 0.0)
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        th = threading.Thread(target=run, name="test-bg-speaker", daemon=True)
        return th, passed

    def test_background_speak_waits_for_the_gate_then_proceeds(self):
        bc = self.bc
        saved_mute = bc._tts_muted[0]
        bc._tts_muted[0] = False
        self.addCleanup(lambda: bc._tts_muted.__setitem__(0, saved_mute))
        import time as _time
        bc._boot_speech_gate_until[0] = _time.monotonic() + 30.0
        with mock.patch.object(bc, "_clone_server_may_start",
                               return_value=True):
            th, passed = self._speak_on_thread()
            th.start()
            # held: the line has not got past the gate
            self.assertFalse(passed.wait(0.3))
            self.assertTrue(th.is_alive())
            bc._boot_speech_gate.set()
            self.assertTrue(passed.wait(5.0))
            th.join(5.0)
            self.assertFalse(th.is_alive())

    def test_background_gate_bounded_by_the_deadline(self):
        bc = self.bc
        bc._boot_speech_gate_until[0] = 1000.0
        waits = []

        class FakeEvent:
            def is_set(self):
                return False

            def wait(self, timeout=None):
                waits.append(timeout)
                return False

        clk = FakeClock(990.0)
        out = []
        with mock.patch.object(bc, "_boot_speech_gate", FakeEvent()), \
                mock.patch.object(bc, "_clone_server_may_start",
                                  return_value=True), \
                mock.patch.object(bc, "_tts_muted", [False]):
            th = threading.Thread(
                target=lambda: out.append(bc._boot_speech_gate_wait(
                    clock=clk)))
            th.start()
            th.join(5.0)
            # past the deadline: no wait at all
            clk.t = 1001.0
            th2 = threading.Thread(
                target=lambda: out.append(bc._boot_speech_gate_wait(
                    clock=clk)))
            th2.start()
            th2.join(5.0)
        self.assertEqual(waits, [10.0])
        self.assertEqual(out, [0.0, 0.0])

    def test_background_gate_never_waits_in_test_mode(self):
        bc = self.bc
        bc._boot_speech_gate_until[0] = 1000.0
        waits = []

        class FakeEvent:
            def is_set(self):
                return False

            def wait(self, timeout=None):
                waits.append(timeout)
                return False

        out = []
        with mock.patch.object(bc, "_boot_speech_gate", FakeEvent()), \
                mock.patch.object(bc, "_tts_muted", [False]):
            th = threading.Thread(target=lambda: out.append(
                bc._boot_speech_gate_wait(clock=FakeClock(990.0))))
            th.start()
            th.join(5.0)
        self.assertEqual(waits, [])
        self.assertEqual(out, [0.0])

    def test_main_thread_never_waits_on_the_gate(self):
        bc = self.bc
        self.assertIs(threading.current_thread(), threading.main_thread())
        bc._boot_speech_gate_until[0] = 1000.0
        waits = []

        class FakeEvent:
            def is_set(self):
                return False

            def wait(self, timeout=None):
                waits.append(timeout)
                return False

        saved_mute = bc._tts_muted[0]
        bc._tts_muted[0] = False
        self.addCleanup(lambda: bc._tts_muted.__setitem__(0, saved_mute))
        with mock.patch.object(bc, "_boot_speech_gate", FakeEvent()), \
                mock.patch.object(bc, "_clone_server_may_start",
                                  return_value=True), \
                mock.patch.object(bc, "_parse_intent_tag",
                                  side_effect=_Stop()), \
                mock.patch.object(bc, "_session_start_time", 0.0):
            self.assertEqual(bc._boot_speech_gate_wait(
                clock=FakeClock(990.0)), 0.0)
            # the real _speak on the main thread goes straight past the gate
            with self.assertRaises(_Stop):
                bc._speak("All systems online, sir.")
        self.assertEqual(waits, [])

    def test_speak_calls_the_gate_before_any_lock(self):
        """The gate is _speak's first step: before the throttle, the HUD
        writes, the keeper and _SPEAK_LOCK."""
        bc = self.bc
        order = []

        def gate(**_kw):
            order.append(("gate", bc._SPEAK_LOCK.locked()))
            return 0.0

        with mock.patch.object(bc, "_boot_speech_gate_wait",
                               side_effect=gate), \
                mock.patch.object(bc, "_parse_intent_tag",
                                  side_effect=_Stop()), \
                mock.patch.object(bc, "_session_start_time", 0.0):
            with self.assertRaises(_Stop):
                bc._speak("Hello.")
        self.assertEqual(order, [("gate", False)])


if __name__ == "__main__":
    unittest.main()
