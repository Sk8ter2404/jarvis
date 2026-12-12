"""Monolith seam test: bobert_companion.synthesise() ↔ core.voice_clone.

Proves the integration contract:
  * When core.voice_clone.is_available() is False, synthesise() IGNORES the
    clone and falls through to the EXISTING edge-tts ladder unchanged.
  * When is_available() is True and synthesize() returns a waveform,
    synthesise() returns THAT waveform (the clone wins) and never calls the
    edge-tts renderer.
  * When is_available() is True but synthesize() returns None (a render
    failure), synthesise() still falls back to the edge-tts ladder — a clone
    failure never silences JARVIS.
  * The master switch (VOICE_CLONE_ENABLED) gates the whole thing: OFF means
    the clone code path is never even entered.

LOCAL full tier only (@requires_monolith): the monolith top-level-imports heavy
deps absent on the CI runner, so this skips there and runs locally. core.voice_-
clone is patched at the module level — no chatterbox, no torch, no GPU, ever.
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith

import core.voice_clone as vc


@requires_monolith
class SynthesiseVoiceCloneTests(MonolithGlobalsTestCase):
    # cls.bc is loaded by MonolithGlobalsTestCase.setUpClass; the base also
    # deep-restores mutated monolith globals after every test.

    def setUp(self):
        bc = self.bc
        # These pin the IN-PROCESS engine; the clone voice server has its own
        # file (test_monolith_clone_server). Pinned so a box whose settings
        # select the server still tests this path.
        self._p(bc, "VOICE_CLONE_MODEL", "chatterbox", create=True)
        # synthesise() reads these single-element state cells for prosody.
        self._p(bc, "_last_voice_route", [{"addendum": "", "mood": "casual"}])
        self._p(bc, "_last_user_tone", [None])
        self._p(bc, "_last_mood", [None])
        # ...and the preset itself, so the waveform comes back UNSCALED. These
        # tests identify WHICH renderer produced the audio by its sentinel
        # value; any preset gain != 1.0 rescales it and the identification
        # fails for a reason that has nothing to do with the clone seam. The
        # real resolver also reads state these three cells do not cover
        # (core.audio_processor.recent_peak_rms, _TTS_PRESET_PIN) - and in the
        # full tier it was a MagicMock leaked by test_monolith_sec3 returning
        # ('amused', gain 2.0), which failed all seven tests here (2026-09-30).
        self._p(bc, "_resolve_tts_preset",
                return_value=("neutral",
                              {"rate": "+0%", "pitch": "+0Hz", "gain": 1.0}))
        # A distinctive edge-tts sentinel so we can tell the ladder ran.
        self._edge_sentinel = (np.full(64, 0.25, dtype=np.float32), 24000)
        self._p(bc, "_render_edge_tts",
                lambda text, rate, pitch: self._edge_sentinel)

    def _p(self, *args, **kwargs):
        patcher = mock.patch.object(*args, **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    # ── fallback when the clone is unavailable ───────────────────────────────
    def test_falls_back_to_edge_when_clone_unavailable(self):
        bc = self.bc
        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(vc, "is_available", return_value=False), \
             mock.patch.object(vc, "synthesize",
                               side_effect=AssertionError("must not render")):
            audio, sr = bc.synthesise("hello sir")
        # Got the edge sentinel — the clone was skipped.
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))

    def test_master_switch_off_never_touches_clone(self):
        bc = self.bc
        # is_available() must NEVER be consulted when the master switch is off.
        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", False), \
             mock.patch.object(vc, "is_available",
                               side_effect=AssertionError("gate bypassed")):
            audio, sr = bc.synthesise("hello sir")
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))

    def test_single_flight_skips_clone_while_worker_inflight(self):
        # 2026-07-08 fix: if a prior clone worker was abandoned on timeout and is
        # STILL running (its Chatterbox load/generate hasn't returned), the next
        # utterance must NOT spawn a second worker (which would run a concurrent
        # CUDA load / unsafe concurrent generate). It skips the clone and uses the
        # edge-tts ladder. Simulate an in-flight worker via the guard flag.
        bc = self.bc
        bc._voice_clone_inflight[0] = True
        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(vc, "is_available", return_value=True), \
             mock.patch.object(vc, "synthesize",
                               side_effect=AssertionError("must not spawn a 2nd worker")):
            audio, sr = bc.synthesise("hello sir")
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))   # edge-tts fallback ran
        # the guard flag was NOT cleared by this skipped call (only the owning
        # worker's finally clears it).
        self.assertTrue(bc._voice_clone_inflight[0])

    # ── clone wins when available + renders ──────────────────────────────────
    def test_uses_clone_waveform_when_available(self):
        bc = self.bc
        clone_wave = (np.full(128, -0.5, dtype=np.float32), 22050)
        edge_called = {"n": 0}

        def _edge(text, rate, pitch):
            edge_called["n"] += 1
            return self._edge_sentinel

        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(bc, "_render_edge_tts", _edge), \
             mock.patch.object(vc, "is_available", return_value=True), \
             mock.patch.object(vc, "synthesize", return_value=clone_wave):
            audio, sr = bc.synthesise("hello sir")
        # Got the CLONE waveform, and the edge ladder was never invoked.
        self.assertEqual(sr, 22050)
        self.assertTrue(np.allclose(audio, -0.5))
        self.assertEqual(edge_called["n"], 0)

    # ── clone available but render returns None → still falls back ───────────
    def test_falls_back_when_clone_returns_none(self):
        bc = self.bc
        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(vc, "is_available", return_value=True), \
             mock.patch.object(vc, "synthesize", return_value=None):
            audio, sr = bc.synthesise("hello sir")
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))

    # ── clone raising is swallowed → falls back (never silences JARVIS) ──────
    def test_clone_exception_is_swallowed_and_falls_back(self):
        bc = self.bc
        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(vc, "is_available",
                               side_effect=RuntimeError("engine exploded")):
            audio, sr = bc.synthesise("hello sir")
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))

    # ── a HANGING clone (cold-start / GPU stall) times out → falls back ──────
    def test_clone_hang_times_out_and_falls_back(self):
        # 2026-07-07 review (MED): a clone that HANGS (not raises/None) must not
        # freeze the voice turn — the daemon-worker join timeout abandons it and
        # falls through to the edge-tts ladder within the cap.
        import time as _time
        bc = self.bc

        def _hang(_text):
            _time.sleep(2.0)                       # >> the (mocked) timeout
            return (np.ones(100, dtype=np.float32), 24000)

        with mock.patch.object(bc, "VOICE_CLONE_ENABLED", True), \
             mock.patch.object(bc, "_VOICE_CLONE_TIMEOUT_S", 0.15), \
             mock.patch.object(vc, "is_available", return_value=True), \
             mock.patch.object(vc, "synthesize", side_effect=_hang):
            t0 = _time.monotonic()
            audio, sr = bc.synthesise("hello sir")
            elapsed = _time.monotonic() - t0
        self.assertEqual(sr, 24000)
        self.assertTrue(np.allclose(audio, 0.25))  # edge-tts fallback, not clone's 1.0
        self.assertLess(elapsed, 1.5)              # did NOT wait out the 2s hang


@requires_monolith
class BootCpuPriorityTests(MonolithGlobalsTestCase):
    """_raise_cpu_priority_at_boot (2026-12-11): JARVIS raises itself to
    ABOVE NORMAL and hands the clone client the server raiser. A fake
    process_priority module and a fake client: no real process is touched."""

    def _run(self, outcome):
        import contextlib
        import io
        pp = mock.Mock()
        pp.raise_self.return_value = outcome
        client = mock.Mock()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = self.bc._raise_cpu_priority_at_boot(pp=pp, client=client)
        return res, pp, client, buf.getvalue()

    def test_raised_and_the_clone_server_hook_is_set(self):
        res, pp, client, log = self._run("raised")
        self.assertEqual(res, "raised")
        pp.raise_self.assert_called_once_with()
        client.set_prioritizer.assert_called_once_with(pp.raise_clone_server)
        self.assertIn("[priority] JARVIS at above-normal CPU priority", log)

    def test_a_failure_is_said_not_hidden(self):
        res, _pp, client, log = self._run("failed")
        self.assertEqual(res, "failed")
        self.assertIn("could not raise JARVIS's CPU priority", log)
        client.set_prioritizer.assert_called_once()

    def test_off_sets_no_hook_and_says_nothing(self):
        res, _pp, client, log = self._run("off")
        self.assertEqual(res, "off")
        client.set_prioritizer.assert_not_called()
        self.assertEqual(log, "")

    def test_main_runs_it_outside_staging(self):
        import inspect
        src = inspect.getsource(self.bc.main)
        i = src.index("_raise_cpu_priority_at_boot()")
        self.assertIn("if not _is_staging():", src[i - 200:i])


if __name__ == "__main__":
    unittest.main()
