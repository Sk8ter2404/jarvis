"""The monolith's two battery touch points (v3.0.28, skills/battery.py).

1. A queued battery line ("battery:<kind>:<session>" still_valid token) is
   judged at drain time by the LIVE battery skill (_queued_skill_line_stale),
   never by skills/bambu_monitor - which keeps every token that is not a
   print line, so before this a "plugged in" line queued behind his own
   video was still said after he had unplugged.
2. The owner's power-mode pin (skills/battery.py power_mode, saved in
   data/battery_power.json): JARVIS's boot switch to High performance leaves
   the plan alone and has nothing to restore at shutdown.

Driven through the REAL _speak_pending (the presence-hold world: a temp
queue, _speak recorded) and the REAL _activate_high_performance_plan with
powercfg faked. The battery skill is the real one, loaded isolated with a
fake provider: nothing touches the machine.

    python tools/run_tests.py monolith.test_monolith_battery_power
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from tests._monolith_harness import MonolithGlobalsTestCase, requires_monolith
from tests._skill_harness import load_skill_isolated
from tests.monolith.test_monolith_presence_hold import _Base

PLUGGED = "Mains power detected, sir."
HP = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
BAL = "381b4222-f694-41f0-9685-ff5bb260df2e"


@requires_monolith
class QueuedBatteryLineTests(_Base):
    def setUp(self):
        super().setUp()
        self.input_age[0] = 3.0                      # he is at the desk
        self._p(self.bc, "PENDING_SOURCE_POLICY", True, create=True)
        self.asked = []

    def _skill(self, valid):
        def judge(token):
            self.asked.append(token)
            return valid
        p = mock.patch.dict(sys.modules, {
            "skill_battery": types.SimpleNamespace(speech_still_valid=judge)})
        p.start()
        self.addCleanup(p.stop)

    def _bambu_says_stale(self):
        # If the battery token ever reached bambu_monitor, this would drop it.
        p = mock.patch.dict(sys.modules, {
            "skill_bambu_monitor": types.SimpleNamespace(
                speech_still_valid=lambda tok: False)})
        p.start()
        self.addCleanup(p.stop)

    def _line(self, tag="battery:plug:3"):
        e = self._e(PLUGGED, "battery", 5)
        e["still_valid"] = tag
        e["dedupe_key"] = tag
        self._write([e])

    def test_a_line_about_an_ended_session_is_dropped(self):
        self._skill(False)
        self._line()
        _out, log = self._drain()
        self.assertEqual(self.spoke, [])
        self.assertEqual(self.asked, ["battery:plug:3"])
        self.assertIn("dropped stale announcement (what it says is no longer true)", log)
        self.assertEqual(self._read(), [])

    def test_a_true_line_is_said_without_asking_bambu(self):
        self._skill(True)
        self._bambu_says_stale()
        self._line()
        self._drain()
        self.assertEqual(self.spoke, [PLUGGED])
        self.assertEqual(self.asked, ["battery:plug:3"])

    def test_no_battery_skill_loaded_keeps_the_line(self):
        self._bambu_says_stale()
        with mock.patch.dict(sys.modules):
            sys.modules.pop("skill_battery", None)
            self._line()
            self._drain()
        self.assertEqual(self.spoke, [PLUGGED])

    def test_the_helper_leaves_other_families_alone(self):
        f = self.bc._queued_skill_line_stale
        self.assertIsNone(f({"still_valid": "bambu_finish:x"}))
        self.assertIsNone(f({"still_valid": ""}))
        self.assertIsNone(f(None))
        with mock.patch.dict(sys.modules, {"skill_battery": types.SimpleNamespace(
                speech_still_valid=lambda t: 1 / 0)}):
            self.assertIsNone(f({"still_valid": "battery:plug:1"}))   # fault: say it


@requires_monolith
class PowerModePinTests(MonolithGlobalsTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp(prefix="jarvis_pin_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        p = mock.patch.dict(os.environ, {"JARVIS_DATA_DIR": self.tmp})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(setattr, self.bc, "_prior_power_plan_guid",
                        self.bc._prior_power_plan_guid)
        self.out = io.StringIO()

    def _pin(self, data):
        with open(os.path.join(self.tmp, "battery_power.json"), "w", encoding="utf-8") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))

    def test_no_pin_file(self):
        self.assertEqual(self.bc._owner_power_mode_pin(), "")

    def test_the_pin_is_read_and_validated(self):
        self._pin({"power_mode": {"mode": "efficiency"}})
        self.assertEqual(self.bc._owner_power_mode_pin(), "efficiency")
        for junk in ({"power_mode": {"mode": "turbo"}}, {"power_mode": "efficiency"},
                     ["efficiency"], "{not json"):
            with self.subTest(junk=junk):
                self._pin(junk)
                self.assertEqual(self.bc._owner_power_mode_pin(), "")

    def test_the_boot_switch_leaves_a_pinned_plan_alone(self):
        bc = self.bc
        self._pin({"power_mode": {"mode": "efficiency"}})
        bc._prior_power_plan_guid = "11111111-2222-3333-4444-555555555555"
        with mock.patch.object(bc, "_get_active_power_plan_guid",
                               side_effect=AssertionError("must not read")), \
             mock.patch.object(bc, "_set_power_plan",
                               side_effect=AssertionError("must not switch")), \
             contextlib.redirect_stdout(self.out):
            bc._activate_high_performance_plan()
        self.assertIsNone(bc._prior_power_plan_guid)    # nothing to restore
        self.assertIn("leaving the power plan as it is", self.out.getvalue())

    def test_without_a_pin_the_boot_switch_is_unchanged(self):
        bc = self.bc
        prior = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        with mock.patch.object(bc, "_get_active_power_plan_guid", return_value=prior), \
             mock.patch.object(bc, "_set_power_plan", return_value=True) as setp, \
             contextlib.redirect_stdout(self.out):
            bc._activate_high_performance_plan()
        setp.assert_called_once_with(bc._HIGH_PERF_GUID)
        self.assertEqual(bc._prior_power_plan_guid, prior)

    def test_the_skill_writes_the_pin_the_boot_check_reads(self):
        bc = self.bc
        with contextlib.redirect_stdout(io.StringIO()):
            mod, _acts = load_skill_isolated("battery", register=False)
        self.addCleanup(sys.modules.pop, "skill_battery", None)

        class Fake:
            scheme, overlay = HP, "ded574b5-45a0-4f42-8737-46345c09c238"

            def active_scheme(self):
                return self.scheme

            def overlay_actual(self):
                return self.overlay

            def overlay_effective(self):
                return self.overlay if self.scheme == BAL else "00000000-0000-0000-0000-000000000000"

            def set_active_scheme(self, g):
                self.scheme = g
                return True

            def set_overlay(self, g):
                self.overlay = g
                return True

            def read(self):
                # A laptop on battery: power_mode only changes a plan where
                # there is a battery (a desktop's plan is the boot switch's).
                return mod.snapshot(present=True, ac=False, discharging=True,
                                    percent=60.0, rate_mw=-30000)
        mod._PROVIDER[0] = Fake()
        bc._prior_power_plan_guid = BAL
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             contextlib.redirect_stdout(io.StringIO()):
            mod.power_mode("efficiency")
            self.assertEqual(bc._owner_power_mode_pin(), "efficiency")
            self.assertIsNone(bc._prior_power_plan_guid)
            mod.power_mode("undo")
        self.assertEqual(bc._owner_power_mode_pin(), "")
        self.assertEqual(bc._prior_power_plan_guid, BAL)


if __name__ == "__main__":
    unittest.main()
