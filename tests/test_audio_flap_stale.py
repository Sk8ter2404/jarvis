"""Row 444: a HELD audio-device sentence is re-checked before it is spoken.

Live 2026-11-12: Windows moved audio to the headset, the switch sentence was
held by the one-per-gap rule, Windows moved audio back, and two minutes later
JARVIS still said the audio had moved to the headset. The governor now asks
the caller's ``device_check`` (the monolith reads the live Windows default)
just before it releases a held sentence that carries a device claim:

  * the device moved on            -> dropped, logged `dropped stale`
  * still the same device          -> spoken as before
  * the check itself fails (raises) -> dropped too: silence beats a false claim

Hand-driven clock, no devices. Device ids are SYNTHETIC.
"""
from __future__ import annotations

import unittest

from core import audio_flap as F

HS = (("out", "{0.0.0.00000000}.{headset-out}", "Headphones (Wireless Headset)"),)
SWITCH_A = "Switched to the Desk Speakers, sir."
SWITCH_HS = "Switched to Wireless Headset, sir."


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Check:
    """device_check stand-in: answers from ``current``, counts calls."""

    def __init__(self, current=HS, raises=None):
        self.current = current
        self.raises = raises
        self.seen = []

    def __call__(self, claim):
        self.seen.append(claim)
        if self.raises is not None:
            raise self.raises
        return claim == self.current


def _held_headset_line():
    """A sentence is spoken, then the headset switch arrives inside the 60 s
    gap and is HELD with its device claim."""
    clock = _Clock()
    logs: list[str] = []
    g = F.AudioFlapGovernor(clock=clock, log=logs.append)
    assert g.submit(SWITCH_A, F.KIND_SWITCH) == [SWITCH_A]
    clock.t += 20
    assert g.submit(SWITCH_HS, F.KIND_SWITCH, device=HS) == []
    assert g.held_message() == SWITCH_HS
    return g, clock, logs


class HeldClaimRecheckTests(unittest.TestCase):
    def test_device_moved_back_drops_the_held_line(self):
        g, clock, logs = _held_headset_line()
        check = _Check(current=(("out", "{0.0.0.00000000}.{speakers}",
                                 "Speakers"),))
        clock.t += 120                     # two minutes later, gap long open
        self.assertEqual(g.flush(device_check=check), [])
        self.assertEqual(check.seen, [HS])
        self.assertIsNone(g.held_message())
        self.assertTrue(any("[audio-flap] dropped stale" in ln
                            and "no longer the current one" in ln
                            for ln in logs), logs)
        # Dropped for good: a later flush says nothing either.
        clock.t += 60
        self.assertEqual(g.flush(device_check=check), [])

    def test_same_device_is_spoken(self):
        g, clock, logs = _held_headset_line()
        check = _Check(current=HS)
        clock.t += 41
        self.assertEqual(g.flush(device_check=check), [SWITCH_HS])
        self.assertFalse(any("dropped stale" in ln for ln in logs), logs)

    def test_a_failing_read_drops_the_line_and_logs_it(self):
        g, clock, logs = _held_headset_line()
        check = _Check(raises=OSError("COM unavailable"))
        clock.t += 41
        self.assertEqual(g.flush(device_check=check), [])
        self.assertIsNone(g.held_message())
        self.assertTrue(any("dropped stale" in ln and "OSError" in ln
                            for ln in logs), logs)

    def test_no_read_while_the_gap_is_still_closed(self):
        g, clock, _logs = _held_headset_line()
        check = _Check(current=HS)
        clock.t += 10                       # 30 s since the last sentence
        self.assertEqual(g.flush(device_check=check), [])
        self.assertEqual(check.seen, [])
        self.assertEqual(g.held_message(), SWITCH_HS)

    def test_a_line_without_a_claim_is_released_unchecked(self):
        clock = _Clock()
        g = F.AudioFlapGovernor(clock=clock, log=lambda *_: None)
        g.submit(SWITCH_A, F.KIND_SWITCH)
        clock.t += 20
        g.submit(SWITCH_HS, F.KIND_SWITCH)
        check = _Check(raises=AssertionError("must not be asked"))
        clock.t += 41
        self.assertEqual(g.flush(device_check=check), [SWITCH_HS])
        self.assertEqual(check.seen, [])

    def test_without_a_check_behaviour_is_unchanged(self):
        g, clock, _logs = _held_headset_line()
        clock.t += 41
        self.assertEqual(g.flush(), [SWITCH_HS])

    def test_a_newer_claim_replaces_the_held_one(self):
        g, clock, _logs = _held_headset_line()
        other = (("out", "{spk}", "Speakers"),)
        g.submit(SWITCH_A + " Again.", F.KIND_SWITCH, device=other)
        check = _Check(current=other)
        clock.t += 41
        self.assertEqual(g.flush(device_check=check), [SWITCH_A + " Again."])
        self.assertEqual(check.seen, [other])


if __name__ == "__main__":
    unittest.main()
