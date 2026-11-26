"""skills/battery.py - the PC's own battery, charger and power knobs (v3.0.28).

Everything runs against a FAKE provider and a fake clock: no ctypes call, no
powercfg, no PowerShell, no scheduled task, no BIOS, no file outside a temp
dir, no speech. Light tier (runs on the Linux CI runner): the skill loads
with register=False, the fake is installed, and only then is register()
called, so the real WindowsPower is never asked anything.

    python tools/run_tests.py skills.test_battery
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated, make_fake_skill_utils

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


HP = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c"
BAL = "381b4222-f694-41f0-9685-ff5bb260df2e"
OV_EFF = "961cc777-2547-4f9d-8174-7d86181b8a7a"
OV_BAL = "00000000-0000-0000-0000-000000000000"
OV_PERF = "ded574b5-45a0-4f42-8737-46345c09c238"


def _dell(mode="Adaptive", start=50, stop=90, password=False):
    return {"ok": True, "mode": mode,
            "modes": ["Adaptive", "Standard", "Express", "PrimAcUse", "Custom"],
            "start": {"value": start, "lower": 50, "upper": 95},
            "stop": {"value": stop, "lower": 55, "upper": 100},
            "password_set": password}


class FakePower:
    """Stands in for WindowsPower. Records every write."""

    def __init__(self, mod, snap=None):
        self.mod = mod
        self.snap = snap
        self.calls = []
        self.report = {"design_mwh": 68001, "full_mwh": 46831, "cycles": None,
                       "maker": "ACME", "chemistry": "lithium-polymer"}
        self.dell = _dell()
        self.ups_value = None
        self.scheme = HP
        self.overlay = OV_PERF
        self.es = {HP: 0, BAL: 30}
        self.broker = True
        self.fail_writes = False
        self.broker_status = 0
        self.ignore_starts = 0
        self.fail_after = None    # the Nth BIOS write fails (a partial change)
        self.writes = []
        self.reads = []           # a queue of snapshots read() returns first

    # reads
    def read(self):
        if self.reads:
            self.snap = self.reads.pop(0)
        return self.snap

    def battery_report(self):
        self.calls.append(("battery_report",))
        return self.report

    def dell_charge(self):
        self.calls.append(("dell_charge",))
        return json.loads(json.dumps(self.dell)) if self.dell else None

    def ups(self):
        return self.ups_value

    def active_scheme(self):
        return self.scheme

    def overlay_actual(self):
        return self.overlay

    def overlay_effective(self):
        return self.overlay if self.scheme == BAL else OV_BAL

    def es_threshold_dc(self, scheme=None):
        return self.es.get(self.scheme if scheme is None else scheme)

    # writes
    def set_active_scheme(self, guid):
        self.calls.append(("set_active_scheme", guid))
        if self.fail_writes:
            return False
        self.scheme = guid
        return True

    def set_overlay(self, guid):
        self.calls.append(("set_overlay", guid))
        if self.fail_writes:
            return False
        self.overlay = guid
        return True

    def set_es_threshold_dc(self, pct, scheme="SCHEME_CURRENT"):
        self.calls.append(("set_es_threshold_dc", pct, scheme))
        if self.fail_writes:
            return False
        self.es[self.scheme if scheme == "SCHEME_CURRENT" else scheme] = pct
        return True

    def broker_installed(self, task):
        self.calls.append(("broker_installed", task))
        return self.broker

    def broker_run(self, task):
        """A stand-in for tools/power_broker.ps1: one request = the whole
        target, the same refusals and write order, applied to the fake BIOS
        state, answered in result/<id>.json. ``ignore_starts`` drops that
        many starts first (Task Scheduler ignoring a start while the last
        run is still exiting)."""
        self.calls.append(("broker_run", task))
        if self.ignore_starts > 0:
            self.ignore_starts -= 1
            return True
        root = self.mod.broker_dir()
        req_path = os.path.join(root, "request", "request.json")
        if not os.path.exists(req_path):
            return True                          # an extra start: nothing to answer
        with open(req_path, encoding="utf-8") as f:
            req = json.load(f)
        os.remove(req_path)
        d = self.dell
        summary = lambda: {"mode": d["mode"], "start": d["start"]["value"],
                           "stop": d["stop"]["value"]}
        res = {"id": req.get("id"), "ok": False, "status": -1,
               "attribute": "", "before": summary(), "after": summary(), "error": ""}
        why = self.mod.broker_request_problem(req)
        if not why and req["mode"] == "Custom":
            for key in ("start", "stop"):
                b = d[key]
                if not b["lower"] <= req[key] <= b["upper"]:
                    why = "outside the BIOS bounds"
        if not why:
            res["status"] = 0
            for attr, val in self.mod.charge_steps(req, d):
                self.writes.append((attr, val))
                res["attribute"] = attr
                if self.fail_after is not None and len(self.writes) >= self.fail_after:
                    res["status"] = 1
                    why = "SetAttribute status 1"
                    break
                if self.broker_status != 0:
                    res["status"] = self.broker_status
                    why = "SetAttribute status %d" % self.broker_status
                    break
                if attr == "PrimaryBattChargeCfg":
                    d["mode"] = val
                else:
                    key = "start" if attr == "CustomChargeStart" else "stop"
                    other = d["stop" if key == "start" else "start"]["value"]
                    if (key == "start" and val > other - 5) or (key == "stop" and other > val - 5):
                        why = "an intermediate pair broke the gap"   # the order is wrong
                        break
                    d[key]["value"] = val
            res["after"] = summary()
        if why:
            res["error"] = why
        else:
            res["ok"] = True
        os.makedirs(os.path.join(root, "result"), exist_ok=True)
        with open(os.path.join(root, "result", req["id"] + ".json"), "w",
                  encoding="utf-8") as f:
            json.dump(res, f)
        return True


class _Base(unittest.TestCase):
    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod, self.actions = load_skill_isolated("battery", register=False)
        self.addCleanup(sys.modules.pop, "skill_battery", None)
        m = self.mod
        self.tmp = tempfile.mkdtemp(prefix="jarvis_battery_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fake = FakePower(m, m.snapshot(present=True, ac=False, discharging=True,
                                            percent=50.0, remaining_mwh=23000,
                                            full_mwh=46831, rate_mw=-40000,
                                            est_s=2000))
        m._PROVIDER[0] = self.fake
        self.state_path = os.path.join(self.tmp, "battery_power.json")
        m._state_path = lambda: self.state_path
        m._BROKER_DIR_OVERRIDE[0] = os.path.join(self.tmp, "broker")
        os.makedirs(os.path.join(self.tmp, "broker", "request"))
        os.makedirs(os.path.join(self.tmp, "broker", "result"))
        self.t = [10_000.0]
        m._clock = lambda: self.t[0]
        m._wall = lambda: 1_800_000_000.0 + self.t[0]
        m._sleep = self._advance
        m._REPORT.update(at=None, value=None)
        m._DELL.update(at=None, value=None)
        m._MON[0] = None
        self.announced = []
        m._announce = lambda text, token, urgent=False, supersede=None: \
            self.announced.append((text, token, urgent, supersede))
        # Never the real monolith (another test may have loaded it).
        self.bc = types.SimpleNamespace(_prior_power_plan_guid=BAL)
        p = mock.patch.dict(sys.modules, {"bobert_companion": self.bc})
        p.start()
        self.addCleanup(p.stop)
        self.out = io.StringIO()
        r = contextlib.redirect_stdout(self.out)
        r.__enter__()
        self.addCleanup(r.__exit__, None, None, None)

    def _advance(self, s):
        self.t[0] += float(s)

    def snap(self, **kw):
        base = dict(present=True, ac=False, charging=False, discharging=False,
                    percent=50.0, remaining_mwh=23000, full_mwh=46831,
                    rate_mw=None, est_s=None)
        base.update(kw)
        return self.mod.snapshot(**base)


# ════════════════════════════════════════════════════════════════════════════
#  registration, speak contract, settings
# ════════════════════════════════════════════════════════════════════════════

class RegistrationTests(_Base):
    NAMES = ("battery_status", "battery_health", "charger_check",
             "power_mode", "battery_saver", "charge_mode")

    def test_every_action_registers_and_is_spoken_verbatim(self):
        acts = {}
        with mock.patch.object(threading.Thread, "start", lambda self: None):
            self.mod.register(acts)
        self.assertEqual(set(acts), set(self.NAMES))
        self.assertEqual(set(self.mod.SPEAK_VERBATIM_ACTIONS), set(self.NAMES))

    def test_the_utterance_route_is_registered(self):
        utils = make_fake_skill_utils()
        self.mod.skill_utils = utils
        with mock.patch.object(threading.Thread, "start", lambda self: None):
            self.mod.register({})
        utils["register_utterance_route"].assert_called_once()
        self.assertEqual(utils["register_utterance_route"].call_args[0][1], "battery")

    def test_monitor_starts_only_with_a_battery(self):
        started = []
        with mock.patch.object(threading.Thread, "start",
                               lambda th: started.append(th.name)):
            self.fake.snap = None
            self.mod.register({})
            self.assertEqual(started, [])
            self.fake.snap = self.snap(present=False)
            self.mod.register({})
            self.assertEqual(started, [])
            self.fake.snap = self.snap()
            self.mod.register({})
        self.assertEqual(started, ["battery-monitor"])

    def test_monitor_is_not_started_twice(self):
        started = []
        with mock.patch.object(threading.Thread, "start",
                               lambda th: started.append(th.name)), \
             mock.patch.object(self.mod, "monitor_active", return_value=True):
            self.mod.register({})
        self.assertEqual(started, [])

    def test_monitor_off_by_setting(self):
        from core import config
        started = []
        with mock.patch.object(config, "BATTERY_MONITOR_ENABLED", False), \
             mock.patch.object(threading.Thread, "start",
                               lambda th: started.append(th.name)):
            self.mod.register({})
        self.assertEqual(started, [])

    def test_fallback_defaults_are_the_core_config_literals(self):
        with open(os.path.join(_ROOT, "core", "config.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        lits = {}
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                try:
                    lits[node.targets[0].id] = ast.literal_eval(node.value)
                except Exception:
                    pass
        for key, val in self.mod._DEFAULTS.items():
            with self.subTest(key=key):
                self.assertIn(key, lits)
                self.assertEqual(lits[key], val)

    def test_low_pcts_are_cleaned(self):
        from core import config
        with mock.patch.object(config, "BATTERY_LOW_PCTS", [5, "20", 20, 150, "x"]):
            self.assertEqual(self.mod._low_pcts(), [20, 10, 5])   # junk -> default
        with mock.patch.object(config, "BATTERY_LOW_PCTS", [15, 3]):
            self.assertEqual(self.mod._low_pcts(), [15, 3])

    def test_settings_are_machine_local(self):
        from core import peer_settings
        for key in self.mod._DEFAULTS:
            with self.subTest(key=key):
                self.assertFalse(peer_settings.is_shared(key))


# ════════════════════════════════════════════════════════════════════════════
#  no battery here
# ════════════════════════════════════════════════════════════════════════════

class NoBatteryTests(_Base):
    def setUp(self):
        super().setUp()
        self.fake.snap = self.snap(present=False)

    def test_every_action_says_mains(self):
        for name in ("battery_status", "battery_health", "charger_check", "charge_mode"):
            with self.subTest(name=name):
                out = getattr(self.mod, name)("")
                self.assertTrue(out.startswith("No battery here, sir - this machine "
                                               "runs on mains."), out)
        self.assertIn("No battery here", self.mod.battery_saver("on"))
        self.assertNotIn(("set_es_threshold_dc", 100, "SCHEME_CURRENT"), self.fake.calls)

    def test_power_mode_never_changes_a_desktops_plan(self):
        # "go to low power mode" on the desktop is game mode; even a plain
        # "efficiency" must not move JARVIS's own High-performance boot plan.
        for arg in ("efficiency", "balanced", "performance", "low"):
            with self.subTest(arg=arg):
                out = self.mod.power_mode(arg)
                self.assertNotIn("set to", out)
        self.assertIn("No battery here", self.mod.power_mode("efficiency"))
        self.assertEqual([c for c in self.fake.calls if c[0].startswith("set")], [])
        self.assertFalse(os.path.exists(self.state_path))
        self.assertEqual(self.bc._prior_power_plan_guid, BAL)
        self.assertIn("High performance", self.mod.power_mode(""))   # reading is fine

    def test_the_route_stays_out_of_the_way_on_a_desktop(self):
        self.mod._PRESENT[0] = None
        for text in ("how's the battery", "battery status", "am i plugged in",
                     "battery health"):
            with self.subTest(text=text):
                self.assertIsNone(self.mod._route(text))

    def test_unreadable_api_reads_as_no_battery(self):
        self.fake.snap = None
        self.assertTrue(self.mod.battery_status().startswith("No battery here"))

    def test_the_ups_is_mentioned_when_it_answers(self):
        self.fake.ups_value = {"status": "ONLINE", "charge": 100.0, "minutes": 45.0}
        out = self.mod.battery_status()
        self.assertIn("The UPS behind it is online at 100 percent, about 45 minutes "
                      "in reserve.", out)
        self.fake.ups_value = {"status": "ONBATT", "charge": 92.0, "minutes": 30.0}
        self.assertIn("UPS is running on its battery right now", self.mod.battery_status())

    def test_monitor_tick_is_a_no_op(self):
        mon = self.mod.Monitor(self.fake, lambda *a: self.fail("spoke"),
                               clock=lambda: self.t[0])
        mon.tick()
        self.assertFalse(mon.started)

    def test_nis_parser(self):
        def rec(s):
            b = s.encode()
            return struct.pack(">H", len(b)) + b
        buf = (rec("APC      : 001,036,0866\n") + rec("STATUS   : ONLINE \n")
               + rec("BCHARGE  : 100.0 Percent\n") + rec("TIMELEFT : 45.0 Minutes\n")
               + struct.pack(">H", 0))
        self.assertEqual(self.mod.parse_nis_status(buf),
                         {"status": "ONLINE", "charge": 100.0, "minutes": 45.0})
        self.assertIsNone(self.mod.parse_nis_status(b""))


# ════════════════════════════════════════════════════════════════════════════
#  the monitor (fake clock, one tick = one poll)
# ════════════════════════════════════════════════════════════════════════════

class MonitorTests(_Base):
    def setUp(self):
        super().setUp()
        self.said = []
        self.mon = self.mod.Monitor(self.fake, self._say, clock=lambda: self.t[0])
        self.mod._MON[0] = self.mon

    def _say(self, text, token, urgent, supersede):
        self.said.append((text, token, urgent, supersede))

    def step(self, dt=15.0, **kw):
        """Advance the clock, set the next reading, poll once; the new lines."""
        self.t[0] += dt
        self.fake.snap = self.snap(**kw)
        before = len(self.said)
        self.mon.tick()
        return [s[0] for s in self.said[before:]]

    def on_battery(self, pct, rate=-40000, dt=15.0):
        return self.step(dt, ac=False, discharging=True, percent=pct,
                         remaining_mwh=int(pct * 468), rate_mw=rate)

    def charging(self, pct, rate=30000, dt=15.0):
        return self.step(dt, ac=True, charging=True, percent=pct,
                         remaining_mwh=int(pct * 468), rate_mw=rate)

    def holding(self, pct, dt=15.0):
        return self.step(dt, ac=True, percent=pct, remaining_mwh=int(pct * 468),
                         rate_mw=0)

    def draining_on_ac(self, pct, rate=-20000, dt=15.0):
        return self.step(dt, ac=True, discharging=True, percent=pct,
                         remaining_mwh=int(pct * 468), rate_mw=rate)

    # ── boot ──
    def test_the_first_poll_is_a_silent_baseline(self):
        self.assertEqual(self.on_battery(50), [])
        self.assertTrue(self.mon.started)
        self.assertEqual(self.mon.low_armed, {20, 10, 5})

    def test_a_boot_inside_a_low_band_while_draining_warns_once(self):
        # Booted at 15 percent on battery: the 20 band it sits in stays armed,
        # so the next poll warns once (pre-3.0.28 system_pulse warned below
        # 20 too), then quiet until the 10 threshold.
        self.assertEqual(self.on_battery(15), [])
        self.assertEqual(self.mon.low_armed, {20, 10, 5})
        lines = self.on_battery(15)
        self.assertEqual(len(lines), 1)
        self.assertIn("15 percent", lines[0])
        for pct in (14, 13, 12, 11):
            self.assertEqual(self.on_battery(pct), [])
        self.assertEqual(len(self.on_battery(10)), 1)

    def test_a_boot_below_a_threshold_charging_then_unplugged_below_the_next_warns(self):
        # Booted at 9 percent charging, charged to 19, unplugged: nothing was
        # said this cycle, so the 20 line comes at once (pre-3.0.28
        # system_pulse warned below 20 on battery too), then the 10 line.
        self.assertEqual(self.charging(9), [])
        for pct in range(10, 20):
            self.assertEqual(self.charging(pct), [])
        before = len(self.said)
        self.on_battery(19)
        tokens = [s[1] for s in self.said[before:]]
        self.assertTrue(any(t.startswith("battery:low:20:") for t in tokens), tokens)
        for pct in (18, 16, 14, 12, 11):
            self.assertFalse([x for x in self.on_battery(pct) if "percent" in x
                              and ("charger" in x.lower() or "plug in" in x.lower())])
        before = len(self.said)
        self.on_battery(10)
        self.assertTrue(any(s[1].startswith("battery:low:10:") for s in self.said[before:]))

    def test_odd_low_thresholds_never_crash_the_baseline(self):
        from core import config
        for levels in ([], [5], [5, 20, 10], [10, 10, 5], [150, -5, 20], [12.5, 7.5]):
            with self.subTest(levels=levels), \
                    mock.patch.object(config, "BATTERY_LOW_PCTS", levels):
                mon = self.mod.Monitor(self.fake, self._say, clock=lambda: self.t[0])
                self.t[0] += 15
                self.fake.snap = self.snap(ac=False, discharging=True, percent=4.0,
                                           remaining_mwh=1900, rate_mw=-40000)
                mon.tick()
                self.t[0] += 15
                mon.tick()

    def test_a_boot_low_while_charging_warns_if_the_charger_falls_behind(self):
        # Booted at 4 percent charging on a weak charger: quiet while it
        # charges, but once the battery drains with it plugged in the armed
        # lowest threshold still fires (REARM needs 8 percent, never reached).
        self.assertEqual(self.charging(4), [])
        self.assertIn(5, self.mon.low_armed)
        self.assertEqual(self.charging(4.5), [])
        lines = []
        for _ in range(3):
            lines += self.draining_on_ac(4)
        warn = [x for x in lines if "save your work" in x.lower()]
        self.assertEqual(len(warn), 1, lines)
        self.assertIn("with the charger in", warn[0])

    def test_a_boot_at_4_percent_while_draining_still_warns_once(self):
        # JARVIS restarted near empty: the baseline is silent, but the next
        # poll gives the urgent line (nothing else would - system_pulse leaves
        # the battery to this monitor).
        self.assertEqual(self.on_battery(4), [])
        lines = self.on_battery(4)
        self.assertEqual(len(lines), 1)
        self.assertIn("save your work", lines[0].lower())
        self.assertTrue(self.said[-1][2])                       # urgent
        for _ in range(4):
            self.assertEqual(self.on_battery(3.5), [])

    def test_a_boot_at_4_percent_on_ac_draining_warns_too(self):
        self.assertEqual(self.draining_on_ac(4), [])
        lines = self.draining_on_ac(4)
        self.assertTrue(any("with the charger in" in x for x in lines), lines)

    def test_a_boot_at_4_percent_while_charging_stays_quiet(self):
        self.charging(4)
        for _ in range(3):
            self.assertFalse([x for x in self.charging(5) if "percent" in x
                              and "save" in x.lower()])

    def test_switched_off_at_runtime_it_says_nothing(self):
        from core import config
        self.on_battery(50)
        with mock.patch.object(config, "BATTERY_MONITOR_ENABLED", False):
            self.assertEqual(self.charging(50), [])
            self.assertEqual(self.on_battery(20, dt=60), [])
            self.assertFalse(self.mod.battery_monitor_owns())
        # Back on: a fresh silent baseline, not a stale "unplugged".
        self.assertEqual(self.on_battery(19), [])

    def test_boot_on_ac_gives_no_verdict(self):
        self.charging(60)
        for _ in range(6):
            self.assertEqual(self.charging(61), [])

    # ── plug / unplug ──
    def test_plug_then_a_charging_verdict(self):
        self.on_battery(50)
        lines = self.charging(50, rate=-5000, dt=15)       # driver lag at plug-in
        self.assertEqual(len(lines), 1)
        self.assertIn(lines[0], self.mod.LINES["plug"])
        self.assertEqual(self.said[-1][3], "battery-power")
        self.charging(51)
        self.charging(51)
        lines = self.charging(52)                           # 45 s in
        self.assertEqual(len(lines), 1)
        self.assertIn("30 watts", lines[0])
        self.assertIn("full in about", lines[0])
        self.assertNotIn("may not suffice", lines[0])
        for _ in range(5):
            self.assertEqual(self.charging(53), [])          # once per session

    def test_unplug_then_time_left_once_the_rate_settles(self):
        self.charging(80)
        lines = self.on_battery(80, rate=-36000)
        self.assertEqual(len(lines), 1)
        self.assertIn("80 percent", lines[0])
        out = []
        for i in range(8):
            out += self.on_battery(79 - i * 0.2, rate=(-36000 if i % 2 else -52000))
        left = [x for x in out if "battery" in x and ("roughly" in x or "about" in x)]
        self.assertEqual(len(left), 1, out)
        # Smoothed, not one sample: between the two swinging readings.
        draw = self.mon.smoothed_draw_mw()
        self.assertTrue(36000 < draw < 52000, draw)

    def test_a_flapping_connector_is_said_once(self):
        self.on_battery(50)
        self.assertEqual(len(self.charging(50, dt=5)), 1)
        self.assertEqual(self.on_battery(50, dt=5), [])        # inside FLAP_S
        lines = self.charging(50, dt=5)                         # the third change
        self.assertEqual(len(lines), 1)
        self.assertIn("keeps", lines[0])
        self.assertIn("may not suffice", lines[0])
        self.assertEqual(self.on_battery(50, dt=30), [])        # quiet now

    def test_a_connector_cutting_out_for_ten_minutes_says_at_most_two_lines(self):
        # A marginal USB-C charger renegotiating under load: the source flips
        # every poll. Before v3.0.28's flap window this said a plug line
        # every second flip, about twice a minute, for as long as it lasted.
        self.on_battery(60)
        out = []
        for i in range(40):                                     # 10 minutes
            if i % 2:
                out += self.on_battery(60 - i * 0.05)
            else:
                out += self.draining_on_ac(60 - i * 0.05)
        self.assertLessEqual(len(out), 2, out)
        self.assertTrue(any("keeps" in x for x in out), out)

    def test_after_a_flap_a_stable_charger_gets_its_verdict(self):
        self.on_battery(50)
        self.charging(50, dt=5)
        self.on_battery(50, dt=5)
        self.charging(50, dt=5)                                 # flaky line
        out = []
        for _ in range(int(self.mod.FLAP_QUIET_S / 15) + 2):
            out += self.charging(55)
        self.assertEqual(len(out), 1, out)                      # the verdict, once stable
        self.assertIn("watts", out[0])

    def test_plug_lines_off_by_setting(self):
        from core import config
        self.on_battery(50)
        with mock.patch.object(config, "BATTERY_ANNOUNCE_PLUG", False):
            self.assertEqual(self.charging(50), [])

    # ── the charger verdict ──
    def test_still_draining_on_the_charger_is_insufficient_once(self):
        self.on_battery(50)
        self.draining_on_ac(50)                              # plug line
        self.draining_on_ac(49)
        self.draining_on_ac(49)
        lines = self.draining_on_ac(48)                      # 45 s
        self.assertEqual(len(lines), 1)
        self.assertIn("this power source may not suffice", lines[0].lower())
        self.assertIn("20 watts", lines[0])
        self.assertIn("full-power adapter", lines[0])
        for _ in range(8):
            self.assertEqual(self.draining_on_ac(47), [])

    def test_not_insufficient_before_it_is_sustained(self):
        self.on_battery(50)
        self.draining_on_ac(50)
        self.assertEqual(self.draining_on_ac(49), [])
        self.assertEqual(self.draining_on_ac(49), [])

    def test_holding_at_a_charge_limit_is_not_insufficient(self):
        self.on_battery(82)
        self.holding(82)
        self.holding(82)
        self.holding(82)
        lines = self.holding(82)
        self.assertEqual(len(lines), 1)
        self.assertIn("charge limit", lines[0])
        self.assertNotIn("suffice", lines[0])
        for _ in range(8):
            self.assertEqual(self.holding(82), [])

    def test_a_hold_far_below_any_limit_is_called_stalled(self):
        self.on_battery(8)
        self.holding(8)
        self.holding(8)
        self.holding(8)
        lines = self.holding(8)
        self.assertEqual(len(lines), 1)
        self.assertIn("isn't charging at 8 percent", lines[0])
        self.assertIn("may not suffice", lines[0])

    def test_below_the_custom_start_not_charging_is_stalled_not_holding(self):
        # Custom 70-80: Dell charges below 70, so sitting at 62 on the mains
        # is the adapter, not the limit.
        self.mod._DELL.update(at=self.t[0], value=_dell("Custom", 70, 80))
        self.on_battery(62)
        for _ in range(3):
            self.holding(62)
        lines = self.holding(62)
        self.assertEqual(len(lines), 1)
        self.assertIn("isn't charging at 62 percent", lines[0])
        self.assertNotIn("charge limit at work", lines[0])

    def test_insufficient_in_the_boot_session_is_still_said(self):
        self.draining_on_ac(40)                               # boot, on AC, draining
        self.draining_on_ac(40)
        self.draining_on_ac(39)
        lines = self.draining_on_ac(39)
        self.assertEqual(len(lines), 1)
        self.assertIn("may not suffice", lines[0])

    def test_a_charge_that_dips_under_load_is_marginal(self):
        self.on_battery(50)
        self.charging(50)
        self.draining_on_ac(50, dt=15)
        self.charging(50)
        lines = self.draining_on_ac(50)
        self.assertEqual(len(lines), 1)
        self.assertIn("only just keeping up", lines[0])

    def test_a_slow_charger(self):
        self.on_battery(40)
        for _ in range(3):
            self.charging(40, rate=6000)
        lines = self.charging(41, rate=6000)
        self.assertEqual(len(lines), 1)
        self.assertIn("6 watts", lines[0])
        self.assertIn("full-power adapter", lines[0])

    # ── low thresholds ──
    def test_low_thresholds_each_once_with_escalation(self):
        self.on_battery(25)
        self.assertEqual(self.on_battery(21), [])
        l20 = self.on_battery(20)
        self.assertEqual(len(l20), 1)
        self.assertIn("20 percent", l20[0])
        self.assertFalse(self.said[-1][2])                   # not urgent
        self.assertEqual(self.said[-1][3], "battery-low")
        self.assertEqual(self.on_battery(19), [])
        l10 = self.on_battery(10)
        self.assertEqual(len(l10), 1)
        self.assertIn("10 percent", l10[0])
        l5 = self.on_battery(5)
        self.assertEqual(len(l5), 1)
        self.assertIn("save your work", l5[0].lower())
        self.assertTrue(self.said[-1][2])                    # urgent
        self.assertEqual(self.on_battery(4), [])

    def test_a_jump_past_two_thresholds_says_only_the_lower(self):
        self.on_battery(25)
        lines = self.on_battery(8, dt=600)
        self.assertEqual(len(lines), 1)
        self.assertIn("8 percent", lines[0])
        self.assertEqual(self.mon.low_armed, {5})

    def test_charging_re_arms_the_thresholds(self):
        self.on_battery(25)
        self.on_battery(19)                                   # 20 said
        self.charging(19)                                     # plug
        self.charging(22)                                     # 20 not yet re-armed
        self.assertNotIn(20, self.mon.low_armed)
        self.charging(23)
        self.assertIn(20, self.mon.low_armed)
        self.on_battery(23, dt=60)                            # unplug
        lines = self.on_battery(20)
        self.assertTrue(any("20 percent" in x for x in lines), lines)

    def test_low_warning_names_the_time_left(self):
        self.on_battery(30)
        for p in (28, 26, 24, 22):
            self.on_battery(p, rate=-30000)
        lines = self.on_battery(20, rate=-30000)
        self.assertIn("Roughly", lines[0])

    # ── full ──
    def test_fully_charged_once_and_only_after_real_charging(self):
        self.on_battery(90)
        self.charging(90)
        out = []
        for p in (93, 96, 98, 99, 100, 100):
            out += self.charging(p, rate=8000)
        full = [x for x in out if x in self.mod.LINES["full"]]
        self.assertEqual(len(full), 1, out)
        # unplug and replug at 100: nothing charged from below 95 - no "full"
        self.on_battery(100, dt=60)
        out = []
        for _ in range(4):
            out += self.charging(100, rate=1000, dt=60)
        self.assertFalse([x for x in out if x in self.mod.LINES["full"]], out)

    def test_full_off_by_setting(self):
        from core import config
        self.on_battery(90)
        self.charging(90)
        with mock.patch.object(config, "BATTERY_FULL_ANNOUNCE", False):
            out = []
            for p in (96, 99, 100):
                out += self.charging(p)
        self.assertFalse([x for x in out if x in self.mod.LINES["full"]])

    def test_charged_to_a_custom_limit(self):
        self.on_battery(70)
        out = []
        for p in (70, 74, 78, 80):
            out += self.charging(p)
        out += self.holding(80)
        out += self.holding(80)
        self.assertTrue(any("Charged to the limit" in x and "80 percent" in x for x in out), out)

    # ── heavy draw ──
    def test_heavy_draw_note_once(self):
        self.on_battery(60, rate=-70000)
        out = []
        for i in range(16):
            out += self.on_battery(60 - i * 0.3, rate=-70000)
        heavy = [x for x in out if "70 watts" in x]
        self.assertEqual(len(heavy), 1, out)
        self.assertIn("fficiency", heavy[0])

    def test_an_ordinary_swinging_load_is_not_heavy(self):
        # The measured normal draw of the target laptop swings 36-52 W.
        self.on_battery(80)
        self.on_battery(80, dt=60)                              # unplugged a while
        out = []
        for i in range(40):
            out += self.on_battery(80 - i * 0.3, rate=(-36000 if i % 2 else -52000))
        self.assertFalse([t for _x, t, _u, _s in self.said if t.startswith("battery:heavy")],
                         out)

    # ── drain-time validity ──
    def test_still_valid_follows_the_power_state(self):
        self.on_battery(50)
        self.charging(50)
        plug_token = self.said[-1][1]
        self.assertTrue(self.mod.speech_still_valid(plug_token))
        self.on_battery(50, dt=60)
        self.assertFalse(self.mod.speech_still_valid(plug_token))
        unplug_token = self.said[-1][1]
        self.assertTrue(self.mod.speech_still_valid(unplug_token))
        # Plugged in AGAIN: on AC, but the first plug line is about a session
        # that has ended - still stale.
        self.charging(50, dt=60)
        self.assertFalse(self.mod.speech_still_valid(plug_token))
        self.assertTrue(self.mod.speech_still_valid(self.said[-1][1]))

    def test_a_low_line_is_stale_once_charging(self):
        self.on_battery(25)
        self.on_battery(20)
        token = self.said[-1][1]
        self.assertTrue(token.startswith("battery:low:20:"))
        self.assertTrue(self.mod.speech_still_valid(token))
        self.charging(20)
        self.assertFalse(self.mod.speech_still_valid(token))

    def test_a_charge_line_is_never_judged_by_epoch(self):
        self.on_battery(50)
        self.charging(50, dt=60)
        self.assertTrue(self.mod.speech_still_valid("battery:charge:12345678"))
        self.assertTrue(self.mod.speech_still_valid(self.mod._charge_token()))
        self.assertTrue(self.mod._charge_token().startswith("battery:charge:x"))
        self.assertTrue(self.mod.speech_still_valid("battery:flaky:1"))

    def test_still_valid_without_a_monitor_keeps_the_line(self):
        self.mod._MON[0] = None
        self.assertTrue(self.mod.speech_still_valid("battery:plug:3"))
        self.assertTrue(self.mod.speech_still_valid("battery:junk"))

    def test_a_bad_reading_never_kills_the_monitor(self):
        self.on_battery(50)
        self.fake.reads = []
        self.fake.snap = "junk"
        self.mon.tick()                                        # no raise
        self.on_battery(49)

    def test_lines_are_queued_outside_the_monitor_lock(self):
        seen = []
        mon = self.mod.Monitor(self.fake, lambda *a: seen.append(mon.lock.locked()),
                               clock=lambda: self.t[0])
        self.fake.snap = self.snap(ac=False, discharging=True, percent=50, rate_mw=-1)
        mon.tick()
        self.t[0] += 30
        self.fake.snap = self.snap(ac=True, charging=True, percent=50, rate_mw=1000)
        mon.tick()
        self.assertEqual(seen, [False])


class JudgeTests(_Base):
    def S(self, t, **kw):
        base = dict(ac=True, charging=False, discharging=False, rate_mw=None, percent=50.0)
        base.update(kw)
        return self.mod.Sample(t, **base)

    def test_the_plug_in_lag_samples_are_not_judged(self):
        # Two readings inside the first PLUG_SETTLE_S still say "discharging"
        # (the driver lags the plug); a good charger is not "marginal" for it.
        s = [self.S(0, discharging=True, rate_mw=-8000),
             self.S(5, discharging=True, rate_mw=-6000),
             self.S(15, charging=True, rate_mw=30000),
             self.S(30, charging=True, rate_mw=31000),
             self.S(45, charging=True, rate_mw=29000)]
        self.assertEqual(self.mod.judge(s, 45, 45)[:2], ("fine", 30))
        # ...while the same two dips later in the session ARE judged.
        s2 = [self.S(0, charging=True, rate_mw=30000),
              self.S(15, discharging=True, rate_mw=-8000),
              self.S(20, discharging=True, rate_mw=-6000),
              self.S(45, charging=True, rate_mw=29000)]
        self.assertEqual(self.mod.judge(s2, 45, 45)[0], "marginal")

    def test_no_samples_and_no_ac(self):
        self.assertEqual(self.mod.judge([], 0, 45)[0], "unknown")
        self.assertEqual(self.mod.judge([self.S(0, ac=False)], 0, 45)[0], "no_ac")

    def test_full_and_holding_and_stalled(self):
        self.assertEqual(self.mod.judge([self.S(0, percent=100.0)], 0, 45)[0], "full")
        self.assertEqual(self.mod.judge([self.S(0, percent=80.0)], 0, 45)[0], "holding")
        self.assertEqual(self.mod.judge([self.S(0, percent=20.0)], 0, 45)[0], "stalled")

    def test_fmt_duration(self):
        f = self.mod.fmt_duration
        self.assertEqual(f(50), "about a minute")
        self.assertEqual(f(12 * 60), "12 minutes")
        self.assertEqual(f(38 * 60), "40 minutes")
        self.assertEqual(f(70 * 60), "1 hour 10 minutes")
        self.assertEqual(f(120 * 60), "2 hours")
        self.assertEqual(f(None), "")
        self.assertEqual(f(-5), "")


# ════════════════════════════════════════════════════════════════════════════
#  the read actions
# ════════════════════════════════════════════════════════════════════════════

class StatusAndHealthTests(_Base):
    def test_status_on_battery_without_history_uses_windows_estimate(self):
        out = self.mod.battery_status()
        self.assertTrue(out.startswith("Battery at 50 percent, sir, on internal power"), out)
        self.assertIn("40 watts", out)
        self.assertIn("35 minutes", out)               # est_s 2000 s
        self.assertIn("69 percent of its original capacity", out)

    def test_status_uses_the_monitors_smoothed_rate(self):
        mon = self.mod.Monitor(self.fake, lambda *a: None, clock=lambda: self.t[0])
        self.mod._MON[0] = mon
        for _ in range(3):
            mon.tick()
            self.t[0] += 15
        mon.ewma = -46000.0
        with mock.patch.object(self.mod, "monitor_active", return_value=True):
            out = self.mod.battery_status()
        self.assertIn("46 watts", out)
        self.assertIn("30 minutes", out)               # 23000 mWh / 46 W

    def test_status_right_after_unplugging_uses_windows_estimate(self):
        # One post-unplug reading is not a rate: until the session has
        # settled, the time left is Windows' own estimate.
        mon = self.mod.Monitor(self.fake, lambda *a: None, clock=lambda: self.t[0])
        self.mod._MON[0] = mon
        self.fake.snap = self.snap(ac=True, charging=True, rate_mw=30000)
        mon.tick()
        self.t[0] += 15
        self.fake.snap = self.snap(discharging=True, rate_mw=-90000, est_s=2000)
        mon.tick()                                     # one spiky reading
        with mock.patch.object(self.mod, "monitor_active", return_value=True):
            out = self.mod.battery_status()
        self.assertIn("35 minutes", out)               # est_s, not 23 Wh / 90 W
        self.assertIsNone(mon.settled_draw_mw())

    def test_status_charging(self):
        self.fake.snap = self.snap(ac=True, charging=True, percent=60.0,
                                   rate_mw=30000)
        out = self.mod.battery_status()
        self.assertIn("Battery at 60 percent and charging at 30 watts, sir", out)
        self.assertIn("full in about", out)

    def test_status_charging_toward_a_custom_limit(self):
        self.fake.snap = self.snap(ac=True, charging=True, percent=60.0, rate_mw=30000)
        self.mod._DELL.update(at=self.t[0], value=_dell("Custom", 70, 80))
        self.assertIn("up to your 80 percent limit", self.mod.battery_status())

    def test_status_holding_and_draining_on_ac(self):
        self.fake.snap = self.snap(ac=True, percent=85.0, rate_mw=0)
        self.assertIn("plugged in and holding", self.mod.battery_status())
        self.fake.snap = self.snap(ac=True, discharging=True, percent=40.0,
                                   rate_mw=-20000)
        out = self.mod.battery_status()
        self.assertIn("losing about 20 watts at the moment", out)
        self.assertIn("may not suffice", out)

    def test_no_health_note_on_a_healthy_battery(self):
        self.fake.report = dict(self.fake.report, full_mwh=66000)
        self.assertNotIn("capacity", self.mod.battery_status())

    def test_health(self):
        out = self.mod.battery_health()
        self.assertIn("46.8 watt-hours against 68 when new, sir - 69 percent health", out)
        self.assertIn("lithium-polymer pack made by ACME", out)
        self.assertNotIn("cycle", out)                 # 0 / unknown is never said
        self.assertIn("Noticeably worn", out)

    def test_health_names_cycles_only_when_known(self):
        self.fake.report = dict(self.fake.report, cycles=120)
        self.assertIn("120 charge cycles", self.mod.battery_health())

    def test_health_without_a_report(self):
        self.fake.report = None
        self.assertIn("couldn't read its original design capacity",
                      self.mod.battery_health())

    def test_report_is_cached(self):
        self.mod.battery_health()
        self.mod.battery_health()
        self.assertEqual(self.fake.calls.count(("battery_report",)), 1)

    def test_battery_report_parser(self):
        xml = (b'<?xml version="1.0"?><BatteryReport xmlns="http://schemas.microsoft.com/'
               b'battery/2012"><Batteries><Battery><Id>X</Id><Manufacturer>BYD</Manufacturer>'
               b'<SerialNumber>SECRET</SerialNumber><Chemistry>LiP</Chemistry>'
               b'<DesignCapacity>68001</DesignCapacity><FullChargeCapacity>46831'
               b'</FullChargeCapacity><CycleCount>0</CycleCount></Battery></Batteries>'
               b'</BatteryReport>')
        rep = self.mod.parse_battery_report(xml)
        self.assertEqual(rep, {"design_mwh": 68001, "full_mwh": 46831, "cycles": None,
                               "maker": "BYD", "chemistry": "lithium-polymer"})
        self.assertNotIn("SECRET", json.dumps(rep))
        self.assertIsNone(self.mod.parse_battery_report(b"not xml"))


class ChargerCheckTests(_Base):
    def test_on_battery_it_asks_for_the_charger(self):
        self.assertIn("plug the charger in", self.mod.charger_check())

    def test_samples_for_a_few_seconds_without_history(self):
        good = self.snap(ac=True, charging=True, percent=60.0, rate_mw=35000)
        self.fake.snap = good
        out = self.mod.charger_check()
        self.assertIn("keeping up nicely", out)
        self.assertIn("35 watts", out)
        self.assertLessEqual(self.t[0] - 10_000.0, 5.0)   # bounded wait

    def test_insufficient_without_history_is_hedged(self):
        # Asked right after plugging in: three seconds of "discharging" may be
        # the driver's lag, so no verdict on the adapter yet.
        self.fake.snap = self.snap(ac=True, discharging=True, percent=60.0,
                                   rate_mw=-25000)
        out = self.mod.charger_check()
        self.assertIn("If that keeps up, this power source may not suffice", out)
        self.assertIn("25 watts", out)
        self.assertNotIn("I'm afraid", out)

    def test_stalled_without_history_is_hedged_and_claims_no_drain(self):
        # Neither charging nor draining, low: "stalled" - its hedge must not
        # say the battery is being drawn on.
        self.fake.snap = self.snap(ac=True, percent=20.0, rate_mw=0)
        out = self.mod.charger_check()
        self.assertIn("isn't charging just yet", out)
        self.assertIn("may not suffice to charge it", out)
        self.assertNotIn("drawing on the battery", out)
        self.assertNotIn("I'm afraid", out)

    def test_battery_status_hedges_a_stalled_single_reading_too(self):
        # Same moment, same answer: battery_status hedges like charger_check.
        self.fake.snap = self.snap(ac=True, percent=20.0, rate_mw=0)
        out = self.mod.battery_status()
        self.assertIn("not charging just yet", out)
        self.assertIn("if it stays put", out)

    def test_an_unknown_charge_is_never_called_zero_percent(self):
        self.fake.snap = self.snap(ac=True, percent=None, rate_mw=0)
        self.assertNotIn("0 percent", self.mod.battery_status())
        self.assertIn("can't read the charge level", self.mod.battery_status())
        self.assertNotIn("0 percent", self.mod.charger_check())
        s = self.mod._sample(self.t[0], self.fake.snap)
        self.assertEqual(self.mod.judge([s], self.t[0], 45.0)[0], "unknown")

    def test_holding_is_a_fine_charger(self):
        self.fake.snap = self.snap(ac=True, percent=85.0, rate_mw=0)
        out = self.mod.charger_check()
        self.assertIn("charge limit", out)
        self.assertNotIn("suffice", out)

    def test_unplugged_mid_check(self):
        self.fake.snap = self.snap(ac=True, charging=True, rate_mw=30000)
        self.fake.reads = [self.snap(ac=True, charging=True, rate_mw=30000),
                           self.snap(ac=False, discharging=True, rate_mw=-30000)]
        self.assertIn("came out", self.mod.charger_check())

    def test_uses_the_monitors_history_when_it_covers_the_window(self):
        mon = self.mod.Monitor(self.fake, lambda *a: None, clock=lambda: self.t[0])
        self.mod._MON[0] = mon
        self.fake.snap = self.snap(ac=True, discharging=True, percent=60.0, rate_mw=-25000)
        for _ in range(5):
            mon.tick()
            self.t[0] += 15
        with mock.patch.object(self.mod, "monitor_active", return_value=True):
            t0 = self.t[0]
            out = self.mod.charger_check()
        self.assertEqual(self.t[0], t0)                    # no waiting
        self.assertIn("for the last 45 seconds", out)
        self.assertIn("I'm afraid this power source may not suffice", out)


# ════════════════════════════════════════════════════════════════════════════
#  power_mode / battery_saver (the faked Windows boundary)
# ════════════════════════════════════════════════════════════════════════════

class PowerModeTests(_Base):
    def test_status_on_high_performance_says_the_slider_is_not_effective(self):
        out = self.mod.power_mode("")
        self.assertIn("High performance", out)
        self.assertIn("slider has no effect", out)
        self.assertIn("I switch to it while I'm running", out)
        self.assertEqual([c for c in self.fake.calls if c[0].startswith("set")], [])

    def test_status_on_balanced_names_the_effective_overlay(self):
        self.fake.scheme, self.fake.overlay = BAL, OV_EFF
        self.assertIn("Balanced plan with the power mode at best power efficiency",
                      self.mod.power_mode("what is it"))

    def test_efficiency_moves_the_base_to_balanced_and_sets_the_overlay(self):
        out = self.mod.power_mode("efficiency")
        self.assertEqual([c for c in self.fake.calls if c[0].startswith("set")],
                         [("set_active_scheme", BAL), ("set_overlay", OV_EFF)])
        self.assertIn("best power efficiency", out)
        self.assertIn("moved it to the Balanced plan", out)
        self.assertIn("undo the power mode", out)
        with open(self.state_path, encoding="utf-8") as f:
            st = json.load(f)["power_mode"]
        self.assertEqual(st["mode"], "efficiency")
        self.assertEqual(st["previous"], {"plan": HP, "overlay": OV_PERF})
        self.assertEqual(st["jarvis_prior"], BAL)
        self.assertIsNone(self.bc._prior_power_plan_guid)   # shutdown won't undo it

    def test_balanced_and_then_undo_restores_the_first_state(self):
        self.mod.power_mode("efficiency")
        self.mod.power_mode("balanced")
        self.assertEqual(self.fake.calls[-1], ("set_overlay", OV_BAL))
        out = self.mod.power_mode("undo")
        self.assertEqual(self.fake.scheme, HP)
        self.assertEqual(self.fake.overlay, OV_PERF)
        self.assertIn("put back", out)
        self.assertEqual(self.bc._prior_power_plan_guid, BAL)
        self.assertNotIn("power_mode", _json(self.state_path))

    def test_performance_selects_high_performance_without_an_overlay(self):
        self.fake.scheme, self.fake.overlay = BAL, OV_BAL
        out = self.mod.power_mode("set it to performance")
        self.assertEqual([c for c in self.fake.calls if c[0].startswith("set")],
                         [("set_active_scheme", HP)])
        self.assertIn("High performance plan", out)

    def test_already_there(self):
        self.assertIn("already", self.mod.power_mode("performance"))

    def test_a_refused_write_is_reported_honestly(self):
        self.fake.fail_writes = True
        out = self.mod.power_mode("efficiency")
        self.assertIn("didn't take", out)
        self.assertFalse(os.path.exists(self.state_path))
        self.assertEqual(self.bc._prior_power_plan_guid, BAL)

    def test_undo_with_nothing_to_undo(self):
        self.assertIn("nothing to undo", self.mod.power_mode("undo"))

    def test_mode_words(self):
        p = self.mod._parse_mode
        self.assertEqual(p("best power efficiency"), "efficiency")
        self.assertEqual(p("battery saver mode"), "efficiency")
        self.assertEqual(p("max performance"), "performance")
        self.assertEqual(p("back to balanced"), "balanced")
        self.assertEqual(p("put it back"), "undo")
        self.assertEqual(p(""), "status")
        self.assertEqual(p("banana"), "")
        self.assertIn("Which power mode", self.mod.power_mode("banana"))

    def test_questions_and_negations_never_set_a_mode(self):
        p = self.mod._parse_mode
        for q in ("is the laptop in performance mode?", "am I in performance mode",
                  "what power mode", "is it on efficiency", "which mode is it in",
                  "how is the power mode set"):
            with self.subTest(q=q):
                self.assertEqual(p(q), "status")
        for n in ("turn off performance mode", "disable efficiency mode",
                  "don't use performance", "no more best performance",
                  "low", "low power mode", "full power", "quiet"):
            with self.subTest(n=n):
                self.assertEqual(p(n), "")
        self.assertIn("in favour of which", self.mod.power_mode("turn off performance mode"))
        self.mod.power_mode("is the laptop in performance mode?")
        self.mod.power_mode("turn off performance mode")
        self.assertEqual([c for c in self.fake.calls if c[0].startswith("set")], [])

    def test_with_battery_saver_on_the_chosen_overlay_is_what_counts(self):
        # Energy saver forces the EFFECTIVE overlay to efficiency; the choice
        # is judged by the actual overlay, and he is told why.
        self.fake.scheme, self.fake.overlay = BAL, OV_EFF
        self.fake.snap = self.snap(discharging=True, rate_mw=-30000, saver=True)
        self.fake.overlay_effective = lambda: OV_EFF
        out = self.mod.power_mode("balanced")
        self.assertIn("Power mode set to balanced", out)
        self.assertIn("Battery saver is on, though", out)
        self.assertEqual(_json(self.state_path)["power_mode"]["mode"], "balanced")

    def test_the_pin_is_applied_once_on_the_other_power_source(self):
        self.fake.snap = self.snap(ac=True, charging=True, rate_mw=20000)
        self.mod.power_mode("efficiency")                  # set on the mains
        self.assertEqual(_json(self.state_path)["power_mode"]["applied_on"], ["ac"])
        self.fake.overlay = OV_BAL                         # Windows' on-battery mode
        mon = self.mod.Monitor(self.fake, lambda *a: None, clock=lambda: self.t[0])
        self.fake.snap = self.snap(ac=True, charging=True, rate_mw=20000)
        mon.tick()
        self.t[0] += 15
        self.fake.snap = self.snap(discharging=True, rate_mw=-30000)
        mon.tick()                                         # unplugged
        self.assertEqual(self.fake.overlay, OV_EFF)
        self.assertEqual(_json(self.state_path)["power_mode"]["applied_on"], ["ac", "dc"])
        # His own later slider move on battery is left alone.
        self.fake.overlay = OV_BAL
        for ac in (True, False, True):
            self.t[0] += 60
            self.fake.snap = self.snap(ac=ac, charging=ac, discharging=not ac,
                                       rate_mw=(20000 if ac else -30000))
            mon.tick()
        self.assertEqual(self.fake.overlay, OV_BAL)

    def test_a_malformed_saved_pin_reads_as_none(self):
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump({"power_mode": {"mode": "rm -rf", "previous": "x"}}, f)
        self.assertIn("nothing to undo", self.mod.power_mode("undo"))


class BatterySaverTests(_Base):
    def test_on_sets_the_threshold_to_100_and_remembers_the_old_one(self):
        self.fake.scheme = BAL
        out = self.mod.battery_saver("on")
        self.assertIn(("set_es_threshold_dc", 100, "SCHEME_CURRENT"), self.fake.calls)
        self.assertEqual(out, "Battery saver is on, sir.")
        self.assertEqual(_json(self.state_path)["battery_saver"]["plans"], {BAL: 30})

    def test_on_while_plugged_in_says_when_it_applies(self):
        self.fake.snap = self.snap(ac=True)
        self.assertIn("the moment you unplug", self.mod.battery_saver("on"))

    def test_off_restores_the_previous_threshold_on_its_plan(self):
        self.fake.scheme = BAL
        self.mod.battery_saver("on")
        out = self.mod.battery_saver("off")
        self.assertEqual(self.fake.calls[-1], ("set_es_threshold_dc", 30, BAL))
        self.assertIn("30 percent", out)

    def test_off_after_the_plan_moved_restores_every_plan_it_forced(self):
        # on (High performance, was 0) -> power mode efficiency (Balanced, 30)
        # -> on again (Balanced) -> off: BOTH plans get their own value back.
        self.assertIn("Battery saver is on", self.mod.battery_saver("on"))
        self.mod.power_mode("efficiency")
        self.assertEqual(self.fake.scheme, BAL)
        self.mod.battery_saver("on")
        out = self.mod.battery_saver("off")
        self.assertEqual(self.fake.es, {HP: 0, BAL: 30})
        self.assertEqual(out, "Battery saver is back to normal, sir - it comes on by "
                              "itself at 30 percent.")
        self.assertNotIn("battery_saver", _json(self.state_path))

    def test_off_says_never_for_a_zero_threshold(self):
        self.mod.battery_saver("on")                      # High performance, was 0
        self.assertIn("it never comes on by itself", self.mod.battery_saver("off"))

    def test_replies_come_from_the_value_read_back(self):
        # Windows says yes but the setting does not move.
        self.fake.scheme = BAL
        self.fake.set_es_threshold_dc = lambda pct, scheme="SCHEME_CURRENT": True
        out = self.mod.battery_saver("on")
        self.assertIn("still reads that it comes on by itself at 30 percent", out)

    def test_questions_never_switch_it(self):
        for q in ("is battery saver on?", "is it on", "is battery saver on",
                  "what's battery saver set to"):
            with self.subTest(q=q):
                self.assertEqual(self.mod._parse_onoff(q), "status")
        # Not a question, not an order on the allow-list: read, never set,
        # and the reply says it was left alone.
        self.assertEqual(self.mod._parse_onoff("don't turn it on"), "")
        self.assertIn("I've left it as it is", self.mod.battery_saver("don't turn it on"))
        self.mod.battery_saver("is battery saver on")
        self.assertFalse([c for c in self.fake.calls if c[0] == "set_es_threshold_dc"])

    def test_off_when_it_was_never_forced(self):
        self.fake.scheme = BAL
        self.assertIn("isn't forced on", self.mod.battery_saver("off"))
        self.assertFalse([c for c in self.fake.calls if c[0] == "set_es_threshold_dc"])

    def test_status(self):
        self.fake.snap = self.snap(saver=False)
        self.fake.scheme = BAL
        self.assertEqual(self.mod.battery_saver("status"),
                         "Battery saver is off, sir; it comes on by itself at 30 percent.")

    def test_a_refused_write(self):
        self.fake.fail_writes = True
        self.assertIn("wouldn't take", self.mod.battery_saver("on"))


# ════════════════════════════════════════════════════════════════════════════
#  charge_mode + the power broker
# ════════════════════════════════════════════════════════════════════════════

class ChargeModeTests(_Base):
    def setUp(self):
        super().setUp()
        self.mod._spawn = lambda fn: fn()          # run the worker inline

    def test_status(self):
        out = self.mod.charge_mode("")
        self.assertEqual(out, "Charge mode is Adaptive, sir. The firmware picks the "
                              "charging pattern from how you use it.")
        self.fake.dell = _dell("Custom", 50, 90)
        self.mod._DELL.update(at=None)
        self.assertIn("Custom, charging from 50 to 90 percent",
                      self.mod.charge_mode("what is it"))

    def test_not_a_dell(self):
        self.fake.dell = None
        self.assertIn("isn't answering", self.mod.charge_mode(""))

    def test_parse(self):
        p = self.mod.parse_charge_request
        self.assertEqual(p("limit 80"), {"op": "set", "mode": "Custom", "start": None,
                                         "stop": 80, "limit": True})
        self.assertEqual(p("limit charging to 80 percent")["stop"], 80)
        self.assertEqual(p("80")["stop"], 80)
        self.assertEqual(p("custom 60-80"), {"op": "set", "mode": "Custom", "start": 60,
                                             "stop": 80, "limit": False})
        self.assertEqual(p("express")["mode"], "Express")
        self.assertEqual(p("primarily ac")["mode"], "PrimAcUse")
        self.assertEqual(p("adaptive")["mode"], "Adaptive")
        self.assertEqual(p("standard")["mode"], "Standard")
        self.assertEqual(p("remove the limit")["mode"], "Standard")
        self.assertEqual(p("")["op"], "status")
        self.assertEqual(p("purple")["op"], "error")

    def _steps(self, arg, dell):
        target, words = self.mod.plan_charge_change(
            self.mod.parse_charge_request(arg), dell)
        return (self.mod.charge_steps(target, dell) if target else None), words

    def test_limit_to_80_means_custom_70_to_80(self):
        target, words = self.mod.plan_charge_change(
            self.mod.parse_charge_request("limit 80"), _dell("Adaptive", 50, 90))
        self.assertEqual(target, {"mode": "Custom", "start": 70, "stop": 80})
        self.assertEqual(self.mod.charge_steps(target, _dell("Adaptive", 50, 90)),
                         [("CustomChargeStart", 70), ("CustomChargeStop", 80),
                          ("PrimaryBattChargeCfg", "Custom")])
        self.assertEqual(words, "Custom, charging from 70 to 80 percent")

    def test_limit_near_the_floor_keeps_start_at_the_bios_minimum(self):
        steps, _w = self._steps("limit 55", _dell("Adaptive", 60, 90))
        self.assertIn(("CustomChargeStart", 50), steps)

    def test_questions_and_negations_never_write(self):
        p = self.mod.parse_charge_request
        for q in ("how fast is it charging", "is express charging on?",
                  "what's the charge limit", "is it in adaptive", "which mode"):
            with self.subTest(q=q):
                self.assertEqual(p(q)["op"], "status")
        for n in ("turn off express charging", "disable adaptive",
                  "don't use express", "stop using primarily ac", "no more express"):
            with self.subTest(n=n):
                self.assertEqual(p(n)["op"], "error")
                self.assertIn("Instead of which", p(n)["text"])
        # ...but "turn off the limit" is a plain ask for no limit.
        for nl in ("turn off the charge limit", "don't limit charging", "no limit",
                   "take the cap off", "disable the charge limit", "remove the limit"):
            with self.subTest(nl=nl):
                self.assertEqual(p(nl)["mode"], "Standard")
        self.assertEqual(p("stop charging at 80")["stop"], 80)
        # A negation anywhere else in a sentence with a number is asked back:
        # never Standard (which would remove a limit he wants) and never the
        # number guessed (it may be the one he refused).
        for lim in ("limit charging to 80, not 100",
                    "cap it at 80 so it does not hit 100",
                    "dont stop at 80", "never stop charging at 80",
                    "i dont want it to stop at 80", "dont max it at 80",
                    "stop limiting it to 80", "stop the 80 limit",
                    "dont charge past 80 limit it", "dont go over 80 cap it",
                    "no more than 80 cap", "dont charge to 100 limit it to 80",
                    "limit cut off at 80", "dont limit it to 80 make it 90",
                    "dont cap it at 80 cap it at 90", "no, limit it to 80"):
            with self.subTest(lim=lim):
                r = p(lim)
                self.assertEqual(r["op"], "error")
                self.assertIn("I'll set exactly that", r["text"])
        # A mode he is leaving, or two named, is asked back too.
        for two in ("switch from standard to express", "change from adaptive to express",
                    "express or adaptive", "switch from adaptive", "express to 80",
                    "standard limit 80"):
            with self.subTest(two=two):
                self.assertEqual(p(two)["op"], "error")
        for nl in ("stop limiting it", "can you remove the limit",
                   "can you take the limit off", "i want no limit",
                   "remove the limit on the battery", "get rid of the cap"):
            with self.subTest(nl=nl):
                self.assertEqual(p(nl)["mode"], "Standard")
        self.assertEqual(p("keep it at 80")["stop"], 80)
        self.assertEqual(p("charge to 80")["stop"], 80)
        # A WHOLE ceiling worded as a negation: the number is the limit.
        for ceil, n in (("dont let it go over 80", 80), ("never charge past 90", 90),
                        ("no more than 85 percent please", 85), ("not above 80", 80),
                        ("dont exceed 80", 80), ("i don't want it to go above 80", 80),
                        ("no higher than 80", 80)):
            with self.subTest(ceil=ceil):
                r = p(ceil)
                self.assertEqual((r["op"], r["mode"], r["stop"], r["limit"]),
                                 ("set", "Custom", n, True))
        # ...and a negation AFTER the limit that only reinforces it.
        for tail in ("limit it to 80 no higher", "limit it to 80 and no more",
                     "cap it at 80 and dont let it go higher", "cap at 80 never higher"):
            with self.subTest(tail=tail):
                self.assertEqual(p(tail)["stop"], 80)
        for nl in ("remove the 80 limit", "turn off the 80 percent limit", "no more limit",
                   "i dont want a limit", "quit limiting the battery", "charge to 100",
                   "let it charge all the way", "can you remove the limit?",
                   "would you mind removing the limit"):
            with self.subTest(nl=nl):
                self.assertEqual(p(nl)["mode"], "Standard")
        r = p("start at 50 stop at 80")
        self.assertEqual((r["mode"], r["start"], r["stop"]), ("Custom", 50, 80))
        r = p("change the limit from 90 to 80")
        self.assertEqual((r["mode"], r["stop"], r["limit"]), ("Custom", 80, True))
        self.assertEqual(p("dont let it charge to 100")["op"], "error")
        self.assertEqual(p("jarvis is express on")["op"], "status")
        self.mod.charge_mode("dont stop at 80")
        self.mod.charge_mode("dont charge past 80 limit it")
        self.mod.charge_mode("turn off express charging")
        self.mod.charge_mode("how fast is it charging")
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"])

    def test_polite_requests_are_requests_not_questions(self):
        p = self.mod.parse_charge_request
        self.assertEqual(p("can you limit charging to 80")["stop"], 80)
        self.assertEqual(p("could you switch to adaptive")["mode"], "Adaptive")
        self.assertEqual(p("would you mind setting express charging")["mode"], "Express")
        self.assertEqual(self.mod._parse_mode("can you set performance mode"), "performance")
        self.assertEqual(self.mod._parse_mode("could you switch to efficiency"), "efficiency")
        self.assertEqual(self.mod._parse_onoff("can you turn battery saver on"), "on")
        # ...while real questions stay reads.
        self.assertEqual(self.mod._parse_mode("should I use performance mode?"), "status")
        self.assertEqual(self.mod._parse_onoff("can you tell me if battery saver is on"),
                         "status")
        self.assertEqual(p("can you tell me the charge mode")["op"], "status")
        self.assertEqual(self.mod._parse_mode("could you maybe set performance mode"),
                         "performance")
        self.assertEqual(self.mod._parse_onoff("could you maybe turn on battery saver"), "on")
        self.assertEqual(p("could you maybe limit charging to 80")["stop"], 80)
        self.assertEqual(p("can you keep it at 80")["stop"], 80)
        self.assertEqual(self.mod._parse_mode("how about performance mode"), "performance")

    def test_a_question_led_by_the_wake_word_or_asked_indirectly_never_writes(self):
        # The brain may copy "jarvis is battery saver on" or "tell me if
        # it's in performance mode" into the argument word for word.
        o, m, p = self.mod._parse_onoff, self.mod._parse_mode, self.mod.parse_charge_request
        for q in ("jarvis is battery saver on", "hey jarvis is battery saver on",
                  "um is battery saver on", "so is battery saver on",
                  "and is battery saver on", "tell me if battery saver is on",
                  "tell me whether battery saver is on", "i wonder if battery saver is on",
                  "let me know if battery saver is on", "battery saver is on right",
                  "jarvis is it on", "Jarvis, is battery saver on?"):
            with self.subTest(q=q):
                self.assertEqual(o(q), "status")
        for q in ("jarvis am i in performance mode", "hey jarvis is it on balanced",
                  "um is it in performance mode", "so are we in efficiency mode",
                  "tell me if its in performance mode"):
            with self.subTest(q=q):
                self.assertEqual(m(q), "status")
        for q in ("jarvis is express on", "hey jarvis what's the charge limit",
                  "tell me if it's on adaptive"):
            with self.subTest(q=q):
                self.assertEqual(p(q)["op"], "status")
        self.fake.scheme = BAL
        self.mod.battery_saver("jarvis is battery saver on")
        self.mod.battery_saver("tell me if battery saver is on")
        self.mod.power_mode("jarvis am i in performance mode")
        self.mod.power_mode("tell me if its in performance mode")
        self.assertFalse([c for c in self.fake.calls if c[0] in (
            "set_es_threshold_dc", "set_active_scheme", "set_overlay")], self.fake.calls)

    def test_stop_exit_quit_and_leaving_a_mode_never_set_it(self):
        m, o = self.mod._parse_mode, self.mod._parse_onoff
        for n in ("stop performance mode", "can you stop performance mode",
                  "please stop performance mode", "exit performance mode",
                  "leave performance mode", "come out of performance mode",
                  "end performance mode", "quit performance mode",
                  "kill performance mode", "no performance mode",
                  "switch from performance to balanced",
                  "change from efficiency to performance",
                  "balanced instead of performance", "performance or balanced",
                  "switch from performance"):
            with self.subTest(n=n):
                self.assertEqual(m(n), "")
        # Bare "battery" is never the efficiency mode; and a condition naming
        # a power source is asked back (the mode would apply to the CURRENT
        # source at once, maybe the one he excluded).
        for perf in ("set performance mode while im on battery",
                     "use performance mode on battery", "max performance on battery power",
                     "performance on the charger", "efficiency while i'm on battery"):
            with self.subTest(perf=perf):
                self.assertEqual(m(perf), "")
        for off in ("kill battery saver", "end battery saver", "exit battery saver",
                    "quit battery saver", "get out of battery saver", "stop battery saver"):
            with self.subTest(off=off):
                self.assertEqual(o(off), "off")
        for amb in ("turn battery saver on not off", "switch battery saver from off to on"):
            with self.subTest(amb=amb):
                self.assertEqual(o(amb), "")
        self.assertEqual(o("leave it on"), "on")
        self.assertEqual(o("keep battery saver off"), "off")
        self.assertEqual(o("can you kill battery saver"), "off")
        self.assertEqual(m("max battery life"), "efficiency")
        self.assertEqual(m("tell me the power mode"), "status")
        self.fake.scheme = BAL
        self.mod.power_mode("stop performance mode")
        self.mod.power_mode("switch from performance to balanced")
        self.assertFalse([c for c in self.fake.calls if c[0] in (
            "set_active_scheme", "set_overlay")], self.fake.calls)

    def test_bounds_and_gap_are_checked_against_the_live_bios(self):
        plan = self.mod.plan_charge_change
        parse = self.mod.parse_charge_request
        self.assertIsNone(plan(parse("limit 52"), _dell())[0])
        self.assertIn("between 55 and 100", plan(parse("limit 52"), _dell())[1])
        self.assertIsNone(plan(parse("custom 40-80"), _dell())[0])
        self.assertIsNone(plan(parse("custom 78-80"), _dell())[0])
        self.assertIn("at least 5 points", plan(parse("custom 78-80"), _dell())[1])

    def test_widening_upward_sets_the_stop_first(self):
        steps, _w = self._steps("custom 85-95", _dell("Custom", 50, 60))
        self.assertEqual(steps, [("CustomChargeStop", 95), ("CustomChargeStart", 85)])

    def test_already_set(self):
        self.fake.dell = _dell("Custom", 70, 80)
        self.assertIn("already set", self.mod.charge_mode("limit 80"))

    def test_without_the_broker_it_refuses_politely(self):
        self.fake.broker = False
        out = self.mod.charge_mode("express")
        self.assertIn("one-time administrator setup", out)
        self.assertNotIn(("broker_run", "JARVIS-PowerBroker"), self.fake.calls)

    def test_a_bios_password_refuses(self):
        self.fake.dell = _dell(password=True)
        self.assertIn("BIOS password", self.mod.charge_mode("express"))
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"])

    def test_full_change_through_the_broker(self):
        out = self.mod.charge_mode("limit charging to 80")
        self.assertIn("Right away, sir - asking the BIOS for Custom, charging from 70 "
                      "to 80 percent", out)
        # ONE task run for the whole change (three back-to-back starts were
        # dropped by Task Scheduler while the previous run was still exiting).
        self.assertEqual([c for c in self.fake.calls if c[0] == "broker_run"],
                         [("broker_run", "JARVIS-PowerBroker")])
        self.assertEqual(self.fake.writes, [("CustomChargeStart", 70), ("CustomChargeStop", 80),
                                            ("PrimaryBattChargeCfg", "Custom")])
        self.assertEqual(self.fake.dell["mode"], "Custom")
        self.assertEqual((self.fake.dell["start"]["value"], self.fake.dell["stop"]["value"]),
                         (70, 80))
        self.assertEqual(len(self.announced), 1)
        self.assertIn("Done, sir - charge mode is now Custom, charging from 70 to 80 "
                      "percent; it was Adaptive.", self.announced[0][0])
        # Honest about what is not verified: the BIOS reports it, Dell
        # normally applies it at once.
        self.assertIn("The BIOS reports it set", self.announced[0][0])
        self.assertIn("normally applies", self.announced[0][0])
        self.assertTrue(self.announced[0][1].startswith("battery:charge:x"))
        self.assertTrue(self.mod._charge_busy.acquire(blocking=False))
        self.mod._charge_busy.release()

    def test_an_ignored_task_start_is_repeated(self):
        self.fake.ignore_starts = 1
        self.mod.charge_mode("limit charging to 80")
        self.assertEqual(len([c for c in self.fake.calls if c[0] == "broker_run"]), 2)
        self.assertIn("Done, sir", self.announced[-1][0])

    def test_a_partial_change_names_every_attribute_that_moved(self):
        self.fake.fail_after = 2                         # the stop write fails
        self.mod.charge_mode("limit charging to 80")
        line = self.announced[-1][0]
        self.assertIn("didn't take all of the charge mode change", line)
        self.assertIn("the custom start is now 70 (was 50)", line)
        self.assertIn("It now reads Adaptive", line)

    def test_a_timed_out_broker_that_did_apply_it_is_reported_as_applied(self):
        def run(task):
            FakePower.broker_run(self.fake, task)
            for name in os.listdir(os.path.join(self.mod.broker_dir(), "result")):
                os.remove(os.path.join(self.mod.broker_dir(), "result", name))
            return True                                   # result lost
        self.fake.broker_run = run
        self.mod.charge_mode("express")
        self.assertIn("didn't confirm it, sir, but the BIOS now reads ExpressCharge",
                      self.announced[-1][0])

    def test_express_warns_about_wear(self):
        self.mod.charge_mode("express")
        self.assertIn("extra battery wear", self.announced[-1][0])

    def test_a_refused_change_is_reported(self):
        self.fake.broker_status = 3
        self.mod.charge_mode("express")
        self.assertIn("didn't take", self.announced[-1][0])
        self.assertIn("refused access", self.announced[-1][0])
        self.assertIn("It still reads Adaptive", self.announced[-1][0])

    def test_no_answer_from_the_broker(self):
        self.fake.broker_run = lambda task: True       # writes no result
        self.mod.charge_mode("express")
        self.assertIn("no answer from the broker", self.announced[-1][0])
        # The unanswered request is withdrawn, never left for a late run.
        self.assertEqual(os.listdir(os.path.join(self.mod.broker_dir(), "request")), [])

    def test_one_change_at_a_time(self):
        self.assertTrue(self.mod._charge_busy.acquire(blocking=False))
        try:
            self.assertIn("already changing", self.mod.charge_mode("express"))
        finally:
            self.mod._charge_busy.release()


class BrokerRequestTests(_Base):
    def test_request_shape(self):
        req = self.mod.make_broker_request("Custom", 70, 80)
        self.assertEqual(set(req), set(self.mod.BROKER_FIELDS))
        self.assertEqual(set(req), {"id", "ts", "mode", "start", "stop"})
        self.assertRegex(req["id"], r"^[0-9a-f]{32}$")
        self.assertEqual((req["mode"], req["start"], req["stop"]), ("Custom", 70, 80))
        self.assertEqual(self.mod.broker_request_problem(req), "")
        plain = self.mod.make_broker_request("Express")
        self.assertEqual((plain["start"], plain["stop"]), (None, None))
        self.assertEqual(self.mod.broker_request_problem(plain), "")

    def test_refusals(self):
        mk, why = self.mod.make_broker_request, self.mod.broker_request_problem
        now = self.mod._wall()
        self.assertEqual(why(mk("Express", now=now - 61)), "stale request")
        self.assertEqual(why(mk("Express", now=now + 30)), "stale request")
        self.assertIn("whitelist", why(mk("Turbo")))
        self.assertIn("whole-number", why(mk("Custom")))
        self.assertIn("5 below", why(mk("Custom", 78, 80)))
        self.assertIn("only go with Custom", why(mk("Express", 50, 90)))
        bad = mk("Custom", 70, 80)
        bad["start"] = "70; rm"
        self.assertIn("whole-number", why(bad))
        bad = mk("Custom", 70, 80)
        bad["start"] = True
        self.assertIn("whole-number", why(bad))
        extra = mk("Express")
        extra["attribute"] = "WakeOnLan"
        self.assertEqual(why(extra), "unknown field")
        self.assertEqual(why("x"), "not an object")
        bad = mk("Express")
        bad["id"] = "../../x"
        self.assertEqual(why(bad), "bad id")

    def test_the_request_is_written_atomically_where_the_broker_reads_it(self):
        seen = {}

        def run(task):
            with open(os.path.join(self.mod.broker_dir(), "request", "request.json"),
                      encoding="utf-8") as f:
                seen.update(json.load(f))
            return True
        self.fake.broker_run = run
        self.mod.BROKER_WAIT_S = 1.0
        self.mod._broker_send({"mode": "Custom", "start": 70, "stop": 80})
        self.assertEqual((seen["mode"], seen["start"], seen["stop"]), ("Custom", 70, 80))
        # No temp file left (and the unanswered request itself withdrawn).
        self.assertEqual(os.listdir(os.path.join(self.mod.broker_dir(), "request")), [])

    def test_the_result_is_read_from_its_own_file(self):
        seen = []
        real_open = open

        def spy(path, *a, **kw):
            seen.append(os.path.basename(str(path)))
            return real_open(path, *a, **kw)
        with mock.patch("builtins.open", spy):
            res = self.mod._broker_send({"mode": "Express", "start": None, "stop": None})
        self.assertTrue(res["ok"])
        self.assertIn(res["id"] + ".json", seen)
        self.assertNotIn("result.json", seen)

    def test_the_broker_lives_in_program_files(self):
        self.mod._BROKER_DIR_OVERRIDE[0] = None
        with mock.patch.dict(os.environ, {"ProgramW6432": r"C:\PF64",
                                          "ProgramFiles": r"C:\PF32",
                                          "ProgramData": r"C:\PD"}):
            d = self.mod.broker_dir()
        self.assertTrue(d.startswith(r"C:\PF64"), d)
        self.assertNotIn("PD", d)


class BrokerScriptStaticTests(unittest.TestCase):
    """The privileged script itself, read as text (it is never run here)."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(_ROOT, "tools", "power_broker.ps1"), encoding="utf-8") as f:
            cls.broker = f.read()
        with open(os.path.join(_ROOT, "tools", "power_broker_setup.ps1"),
                  encoding="utf-8") as f:
            cls.setup = f.read()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.mod, _ = load_skill_isolated("battery", register=False)
        sys.modules.pop("skill_battery", None)

    def _code(self, text):
        return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))

    def test_the_whitelist_matches_the_skill(self):
        code = self._code(self.broker)
        modes = ", ".join(f"'{m}'" for m in self.mod.BROKER_MODES)
        self.assertIn(f"$AllowedModes      = @({modes})", code)
        ints = ", ".join(f"'{a}'" for a in self.mod.BROKER_INT_ATTRS)
        self.assertIn(f"$IntegerAttributes = @({ints})", code)
        self.assertIn(f"$EnumAttribute     = '{self.mod.BROKER_ENUM_ATTR}'", code)
        self.assertIn(f"$MaxAgeSeconds     = {self.mod.BROKER_MAX_AGE_S}", code)
        self.assertIn(f"$MinGap            = {self.mod.BROKER_MIN_GAP}", code)

    def test_it_checks_age_links_size_fields_and_passwords(self):
        code = self._code(self.broker)
        for needle in ("$age -gt $MaxAgeSeconds", "ReparsePoint", "$MaxRequestBytes",
                       "unknown field", "IsPasswordSet", "-cnotmatch '^[0-9a-f]{32}$'",
                       "-Arguments $methodArgs", "Remove-Item -LiteralPath $RequestPath",
                       "$AllowedFields     = @('id', 'ts', 'mode', 'start', 'stop')",
                       "foreach ($d in @($Root, $RequestDir, $ResultDir))",
                       "a broker folder is a link", "$Root        = $PSScriptRoot",
                       "($Result.id + '.json')"):
            with self.subTest(needle=needle):
                self.assertIn(needle, code)

    def test_nothing_from_the_request_is_ever_executed(self):
        low = self._code(self.broker).lower()
        for banned in ("invoke-expression", "iex ", "iex(", "-encodedcommand",
                       "start-process", "scriptblock", "& $", "invoke-command",
                       "add-type"):
            with self.subTest(banned=banned):
                self.assertNotIn(banned, low)

    def test_setup_locks_the_script_and_registers_a_battery_safe_system_task(self):
        code = self._code(self.setup)
        for needle in ("IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)",
                       "SetOwner($AdminsSid)", "SetAccessRuleProtection($true, $false)",
                       "-UserId 'S-1-5-18'", "-RunLevel Highest",
                       "-MultipleInstances Queue", "-AllowStartIfOnBatteries",
                       "New-TimeSpan -Minutes 2", "(A;;GRGX;;;$UserSid)",
                       "Unregister-ScheduledTask", "Use-LockedFolder $Parent",
                       "$ProgramFilesDir = $env:ProgramW6432",
                       "foreach ($p in $Paths) { Assert-SafeItem $p }",
                       "[System.IO.Directory]::Delete($Path, $false)",
                       "[System.IO.File]::Delete($Script)"):
            with self.subTest(needle=needle):
                self.assertIn(needle, code)
        self.assertNotIn("invoke-expression", code.lower())
        self.assertNotIn("New-ScheduledTaskTrigger", code)
        self.assertNotIn("IgnoreNew", code)
        # Nothing the user could pre-plant: no ProgramData, no recursive delete.
        self.assertNotIn("ProgramData", code)
        self.assertNotIn("-Recurse", code)

    def test_setup_checks_before_it_touches_anything(self):
        code = self._code(self.setup)
        body = code[code.index("$Paths = @("):]
        first_check = body.index("Assert-SafeItem $p")
        for later in ("Use-LockedFolder $Parent", "Copy-Item", "Set-LockedAcl $Script"):
            with self.subTest(later=later):
                self.assertLess(first_check, body.index(later))
        # Each level is locked before the next is created inside it.
        order = [body.index(f"Use-LockedFolder ${n}") for n in ("Parent", "Root", "Request", "Result")]
        self.assertEqual(order, sorted(order))


# ════════════════════════════════════════════════════════════════════════════
#  routing
# ════════════════════════════════════════════════════════════════════════════

class RouteTests(_Base):
    def test_read_questions_route(self):
        r = self.mod._route
        for text, want in (("how's the battery", "battery_status"),
                           ("Jarvis, how is the battery?", "battery_status"),
                           ("battery status", "battery_status"),
                           ("what's my battery at", "battery_status"),
                           ("how much battery do I have left", "battery_status"),
                           ("how long will the battery last", "battery_status"),
                           ("am i charging", "battery_status"),
                           ("battery health", "battery_health"),
                           ("how healthy is the battery", "battery_health"),
                           ("is this charger good enough", "charger_check"),
                           ("is the charger keeping up?", "charger_check"),
                           ("what's my charge mode", "charge_mode"),
                           ("what is the charging limit", "charge_mode")):
            with self.subTest(text=text):
                self.assertEqual(r(text), f"[ACTION: {want}]")

    def test_changes_and_other_devices_never_route(self):
        r = self.mod._route
        for text in ("limit charging to 80 percent", "turn on battery saver",
                     "set power mode to performance", "set charge mode to express",
                     "how much battery does my headset have", "how's the ups battery",
                     "how's the battery on my phone", "the battery is dying",
                     "ugh, this charger", "how is the battery in the truck", ""):
            with self.subTest(text=text):
                self.assertIsNone(r(text))


class PromptRoutingTests(unittest.TestCase):
    """The brain gets the action names for every documented phrase, on the
    default (slimmed) local route."""

    EXAMPLES = (
        ("how is the battery", "battery_status"),
        ("battery status", "battery_status"),
        ("how long will the battery last", "battery_status"),
        ("is this charger good enough", "charger_check"),
        ("battery health", "battery_health"),
        ("what is my charge mode", "charge_mode"),
        ("what power mode is the laptop in", "power_mode"),
        ("set power mode to performance", "power_mode"),
        ("turn on battery saver", "battery_saver"),
        ("limit charging to 80 percent", "charge_mode"),
        ("set charge mode to express", "charge_mode"),
        ("is battery saver on", "battery_saver"),
        ("am I in performance mode", "power_mode"),
    )

    @classmethod
    def setUpClass(cls):
        from core import prompt_router, prompts
        cls.pr, cls.full = prompt_router, prompts.PC_CONTROL_PROMPT

    def test_every_example_is_documented_in_the_section(self):
        _core, sections = self.pr.split_pc_control(self.full)
        body = dict(sections)["BATTERY AND CHARGER"]
        for phrase, action in self.EXAMPLES:
            with self.subTest(phrase=phrase):
                self.assertIn(f"'{phrase}' -> [ACTION: {action}", body)

    def test_every_example_keeps_its_action_after_slimming(self):
        import re
        for phrase, action in self.EXAMPLES:
            with self.subTest(phrase=phrase):
                slim = self.pr.slim_pc_control(phrase, self.full)
                self.assertRegex(slim, rf"(?<![A-Za-z0-9_]){action}(?![A-Za-z0-9_])")
                self.assertIn("BATTERY AND CHARGER (", slim)
        self.assertTrue(re)

    def test_the_section_stays_out_of_unrelated_turns(self):
        for text in ("power down", "how powerful are you", "turn on the lights",
                     "switch to my network adapter", "what time is it"):
            with self.subTest(text=text):
                inc, _drop = self.pr.select_sections(
                    text, self.pr.split_pc_control(self.full)[1])
                self.assertNotIn("BATTERY AND CHARGER", inc)

    def test_the_section_warns_off_game_mode_and_vague_remarks(self):
        body = dict(self.pr.split_pc_control(self.full)[1])["BATTERY AND CHARGER"]
        self.assertIn("Not game mode", body)
        self.assertIn("only when he asks", body)
        self.assertIn("'low power mode', 'divert power', 'full power'", body)
        self.assertIn("A QUESTION about a setting only reads it", body)

    def test_low_power_mode_still_reaches_game_mode(self):
        slim = self.pr.slim_pc_control("go to low power mode", self.full)
        self.assertIn("game_mode_on", slim)


# Phrases from the v3.0.28 adversarial review rounds: each WROTE a setting
# under the keyword parsers (often the opposite of the request). Under the
# allow-list parsers none may write.
_NOWRITE_CHARGE = (
    "stop express charging", "stop fast charging", "end express charging",
    "pause express charging", "leave express mode", "get out of express",
    "switch out of express", "undo express charging", "anything but express",
    "turn of express charging", "turn express charging of",
    "it charged to 100 last night limit it to 80", "it keeps going up to 100 cap it at 80",
    "the limit is 80 change it to 90", "i'm only at 45 charge it to 90",
    "limit it to 80 actually 90", "set it to 90 actually 80", "limit to 80 i mean 85",
    "limit to 80 or 90", "keep it above 60", "keep the battery above 70 percent",
    "only charge when it's below 50", "limit 50 to 80", "hold it at 40 to 80",
    "my battery capacity is down to 80", "it stopped charging at 60 why",
    "hold on is it set to 80", "the charger only does 30 watts",
    "limit charging to 80 till 11", "i'm mostly on battery", "i'm primarily on battery this week",
    "the battery is full stop charging", "it's full already", "battery's full",
    "it's charging too fast slow it down", "quick question what charge mode is it on",
    "i think it's on express", "it's stuck on express", "i hate express charging",
    "express charging is ruining my battery", "jarvis - is the charge limit at 80",
    "jarvis - is express charging on", "donʼt limit it to 80", "don`t limit it to 80",
    "limit 999", "limit 1000", "charge to 1080", "custom 60-1000", "between 60 and 1000",
    "custom 5", "custom 1000", "custom 8 0", "limit 80 90 100", "limit to 70 80",
    "full speed charging", "charge at full speed", "full power charging", "keep it above 80",
    "dont stop at 80", "dont limit it to 80 make it 90", "stop standard charging",
    "leave adaptive mode", "undo express",
)
_NOWRITE_MODE = (
    "turn of performance mode", "turn performance mode of", "switch of performance",
    "the battery is draining way too fast", "battery drain is really high",
    "fan speed is too high", "max fans", "undo performance mode", "revert performance mode",
    "tone down the performance", "reduce performance", "less performance more battery",
    "prioritize battery over performance", "drop performance mode", "lose the turbo",
    "switch out of performance mode", "i hate performance mode",
    "performance mode is draining my battery", "quick question is it on performance",
    "i think it's on performance", "jarvis - is performance mode on",
    "don`t switch to performance", "donʼt switch to performance mode", "normal power",
    "go back to normal power", "get me out of performance mode", "back out of balanced mode",
)
_NOWRITE_SAVER = (
    "leave it alone", "just leave it", "leave it as is", "leave battery saver alone",
    "battery saver keeps coming on", "battery saver turned on again",
    "battery saver came on at 20 percent", "battery saver activated itself",
    "the screen is too dim on battery saver", "battery saver turned itself off",
    "turn on battery saver at 20 percent", "turn it on at 50 percent",
    "turn on battery saver only when it's low", "jarvis - is it on", "jarvis — is it on",
    "jarvis… is it on", "jarvis? is it on", "jarvis，is it on", "donʼt turn it on",
    "don`t turn it on", "don´t turn battery saver on", "turn of battery saver",
)


class AllowListTests(_Base):
    """The parsers change a setting only for a whole request on their
    allow-lists; everything else reads or asks back."""

    def test_review_phrases_never_write(self):
        for ph in _NOWRITE_CHARGE:
            with self.subTest(charge=ph):
                r = self.mod.parse_charge_request(ph)
                # a limit above 100 may parse, but plan_charge_change refuses it
                if r["op"] == "set":
                    self.assertIsNone(self.mod.plan_charge_change(r, _dell())[0], r)
        for ph in _NOWRITE_MODE:
            with self.subTest(mode=ph):
                self.assertIn(self.mod._parse_mode(ph), ("", "status"))
        for ph in _NOWRITE_SAVER:
            with self.subTest(saver=ph):
                self.assertIn(self.mod._parse_onoff(ph), ("status", ""))

    def test_end_to_end_no_write_reaches_windows_or_the_bios(self):
        self.fake.scheme = BAL
        for ph in ("turn of performance mode", "undo performance mode",
                   "the battery is draining way too fast"):
            self.mod.power_mode(ph)
        for ph in ("battery saver keeps coming on", "leave it alone", "jarvis - is it on"):
            self.mod.battery_saver(ph)
        for ph in ("stop express charging", "keep it above 80", "limit it to 80 actually 90"):
            self.mod.charge_mode(ph)
        self.assertFalse([c for c in self.fake.calls if c[0] in (
            "set_active_scheme", "set_overlay", "set_es_threshold_dc", "broker_run")],
            self.fake.calls)

    def test_plain_commands_still_write(self):
        p = self.mod.parse_charge_request
        for ph, want in (("custom 60–80", ("Custom", 60, 80)), ("８０", ("Custom", None, 80)),
                         ("stop at 80 start at 60", ("Custom", 60, 80)),
                         ("change the limit to 80 from 90", ("Custom", None, 80)),
                         ("i want it to stop at 80", ("Custom", None, 80)),
                         ("can you put a limit of 80 on it", ("Custom", None, 80)),
                         ("let it charge to 100", ("Standard", None, None))):
            with self.subTest(ph=ph):
                r = p(ph)
                self.assertEqual((r["mode"], r["start"], r["stop"]), want)
        self.assertEqual(self.mod._parse_mode("i'd like balanced mode"), "balanced")
        self.assertEqual(self.mod._parse_mode("max power saving"), "efficiency")
        # A limit above 100 is never read as "no limit": the BIOS bounds refuse it.
        r = p("limit 180")
        self.assertEqual((r["mode"], r["stop"]), ("Custom", 180))
        self.assertIsNone(self.mod.plan_charge_change(r, _dell())[0])

    def test_a_spoken_correction_never_writes(self):
        # Round 3: _norm drops the comma, so "No, limit charging" read as "no
        # limit charging" and REMOVED the limit. The raw comma marks it.
        p = self.mod.parse_charge_request
        for c in ("No, limit charging.", "no, limit it", "no, cap it", "stop, limit charging",
                  "no, a limit", "No, 80% limit.", "no, 85 cap", "no, the 80 limit",
                  "no, higher than 80", "No, more than 80.", "80, no, higher", "85, no, more",
                  "limit 80, actually 90", "performance - actually balanced"):
            with self.subTest(c=c):
                self.assertNotEqual(p(c)["op"], "set")
        for c in ("no limit it", "no cap it", "no 80 limit", "no more 80 limit"):
            with self.subTest(c=c):
                self.assertNotEqual(p(c)["op"], "set")
        self.assertEqual(p("jarvis, no limit")["mode"], "Standard")
        self.assertEqual(p("Jarvis, limit charging to 80.")["stop"], 80)
        self.assertEqual(self.mod._parse_onoff("No, battery saver."), "")
        self.assertEqual(self.mod._parse_onoff("no battery saver"), "")
        self.assertEqual(self.mod._parse_onoff("no more battery saver"), "off")
        self.assertEqual(self.mod._parse_mode("No, performance."), "")
        self.fake.dell = _dell("Custom", 70, 80)
        self.mod.charge_mode("No, limit charging.")
        self.mod.charge_mode("no, higher than 80")
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"], self.fake.calls)

    def test_more_than_one_clause_never_writes(self):
        # Round 4: a correction-word list leaked whenever a filler, a second
        # wake word, quotes or an interjection came first. A plain command is
        # ONE clause; clause punctuation left inside it means no write.
        p, o, m = self.mod.parse_charge_request, self.mod._parse_onoff, self.mod._parse_mode
        for c in ("um no, limit", "uh no. limit.", "well no, limit", "please no, limit",
                  "hey no, limit", "yo jarvis no, limit", "hello jarvis no, limit",
                  "jarvis jarvis no, limit", "jarvis um no, limit", "hey jarvis um no, limit",
                  "so jarvis no, limit", "\"No, limit.\"", "(No, limit)",
                  "Don't. Limit charging.", "Don't! Limit it.", "Never. Cap it.",
                  "don't, limit charging", "Um no, limit on the battery", "Uh no, limit on it",
                  "Oh no, cap on it", "Hey no, limit on it", "Uh no. Limit on it.",
                  "no" + " " * 900 + ", limit", "limit to 80" + "…" * 130 + " 90",
                  "limit to 80" + "ﷺ" * 23 + " then 90"):
            with self.subTest(c=c[:40]):
                self.assertNotEqual(p(c)["op"], "set")
        for c in ("um stop, battery saver", "um, stop, battery saver", "hey, stop, battery saver",
                  "yo jarvis stop, battery saver", "jarvis um stop, battery saver",
                  "\"Stop, battery saver\"", "Oh stop, battery saver", "Okay stop, battery saver",
                  "So stop, battery saver", "stop" + " " * 900 + ", battery saver",
                  "turn battery saver on" + "…" * 130 + " for an hour then off"):
            with self.subTest(c=c[:40]):
                self.assertIn(o(c), ("", "status"))
        self.assertEqual(m("performance" + "…" * 135 + " not"), "")
        self.assertEqual(m("performance… not"), "")
        # ...while one punctuated clause is still a command.
        self.assertEqual(p("Jarvis, limit charging to 80.")["stop"], 80)
        self.assertEqual(p("jarvis, no limit")["mode"], "Standard")
        self.assertEqual(p("Set charge mode to express, please.")["mode"], "Express")
        r = p("custom 60%-80%")
        self.assertEqual((r["start"], r["stop"]), (60, 80))
        self.assertEqual(o("Hey Jarvis, turn on battery saver, please."), "on")
        self.assertEqual(o("Jarvis — turn on battery saver"), "on")
        self.assertEqual(m("Performance."), "performance")
        # Wrapped in quotes (an LLM may quote its argument).
        self.assertEqual(m("'performance'"), "performance")
        self.assertEqual(m("‘performance’"), "performance")
        self.assertEqual(o("'on'"), "on")
        self.assertEqual(p("'limit 80'")["stop"], 80)
        self.fake.dell = _dell("Custom", 70, 80)
        self.mod.charge_mode("jarvis um no, limit")
        self.mod.charge_mode("(No, limit)")
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"], self.fake.calls)

    def test_only_plain_characters_and_no_question_mark_can_write(self):
        # Round 5: the one-clause check listed punctuation, so any separator
        # not on the list was turned into a space and let two clauses through;
        # a '?' not at the very end, or a symbol floor ('>80', '80+'), was
        # erased too. Now only letters, digits, spaces, in-word ' and -, a
        # decimal point and % may remain.
        p, o, m = self.mod.parse_charge_request, self.mod._parse_onoff, self.mod._parse_mode
        seps = ("•", "/", "。", "、", "−", "|", "&", "+", "=", "~", "*", "#",
                "·", "・", "‧", "։", "،", "¡", "¿", "‽",
                "⸮", "⸺", "⁓", "〜", "‹", "›", "﹑", "｡")
        for c in seps:
            with self.subTest(sep=ascii(c)):
                self.assertNotEqual(p("Don't" + c + " Limit it.")["op"], "set")
                self.assertNotEqual(p("No" + c + " limit")["op"], "set")
                self.assertIn(o("Stop" + c + " battery saver"), ("", "status"))
        for q in ("Battery saver on?!", "\"Battery saver on?\"", "(Battery saver on?)",
                  "Battery saver on? Thanks.", "Battery saver on﹖", "Battery saver on⁇",
                  "Battery saver on‽", "Battery saver on؟", "Off?!"):
            with self.subTest(q=ascii(q)):
                self.assertEqual(o(q), "status")
        for q in ("Express charging?!", "No limit?!", "Limit 80?!", "Custom 60-80?!",
                  "\"No limit?\"", "No limit? Jarvis."):
            with self.subTest(q=q):
                self.assertNotEqual(p(q)["op"], "set")
        for q in ("Performance mode? Thanks.", "Undo?!"):
            with self.subTest(q=q):
                self.assertIn(m(q), ("", "status"))
        for fl in ("keep it at >80", "Keep it at 80+.", "Charge to >80%", "Keep it at ≥80%",
                   "limit >80", "limit 80+", "limit ≥80"):
            with self.subTest(fl=ascii(fl)):
                self.assertNotEqual(p(fl)["op"], "set")
        # ...while plain punctuated commands, and a polite '?', still write.
        self.assertEqual(o("Can you turn on battery saver?"), "on")
        self.assertEqual(p("Could you limit charging to 80, please?")["stop"], 80)
        self.assertEqual(o("Yes, turn on battery saver."), "on")
        self.assertEqual(p("Yes, limit charging to 80.")["stop"], 80)
        self.assertEqual(p("Set charge mode to primarily A.C.")["mode"], "PrimAcUse")
        self.assertEqual(m("Undo that change."), "undo")
        self.assertEqual(p("limit 80.5")["op"], "error")
        self.fake.dell = _dell("Custom", 70, 80)
        self.mod.charge_mode("\"No limit?\"")
        self.mod.charge_mode("Don't• Limit it.")
        self.mod.charge_mode("Keep it at >80")
        self.fake.scheme = BAL
        self.mod.battery_saver("\"Battery saver on?\"")
        self.mod.power_mode("Performance mode? Thanks.")
        self.assertFalse([c for c in self.fake.calls if c[0] in (
            "broker_run", "set_es_threshold_dc", "set_active_scheme", "set_overlay")], self.fake.calls)

    def test_keep_it_under_100_never_removes_the_limit(self):
        # Round 6: "under/below 100" asks for SOME limit under 100; Standard
        # (no limit) would charge to 100 - the opposite.
        p = self.mod.parse_charge_request
        for ph in ("keep it below 100", "keep it under 100", "hold the charge below 100",
                   "keep the battery under 100", "Jarvis, keep it under 100 percent please."):
            with self.subTest(ph=ph):
                self.assertNotEqual(p(ph)["op"], "set")
        self.assertEqual(p("keep it under 80")["stop"], 80)
        self.assertEqual(p("keep it at 100")["mode"], "Standard")
        self.fake.dell = _dell("Custom", 70, 80)
        self.mod.charge_mode("keep it below 100")
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"], self.fake.calls)

    def test_a_changing_verb_needs_its_target(self):
        # Round 7: "change performance mode" / "switch express charging" name
        # the THING being changed ("turn performance mode" may have lost its
        # "off"); "drop the limit of 80" may mean remove that limit. Neither
        # writes; the same requests with their target still do.
        p, m = self.mod.parse_charge_request, self.mod._parse_mode
        for ph in ("drop the limit of 80", "drop the cap at 80", "drop the limit 80 percent",
                   "lower the limit of 80", "change express charging", "switch express charging",
                   "change adaptive charging"):
            with self.subTest(ph=ph):
                self.assertNotEqual(p(ph)["op"], "set")
        for ph in ("change performance mode", "switch performance mode", "turn performance mode",
                   "turn performance", "change battery saver", "switch battery saver",
                   "change balanced mode"):
            with self.subTest(ph=ph):
                self.assertEqual(m(ph), "")
        self.assertEqual(p("drop the limit to 70")["stop"], 70)
        self.assertEqual(p("raise the limit to 90")["stop"], 90)
        self.assertEqual(p("set a charge limit of 80")["stop"], 80)
        self.assertEqual(p("drop the limit")["mode"], "Standard")
        self.assertEqual(p("change charge mode to express")["mode"], "Express")
        self.assertEqual(p("set express charging")["mode"], "Express")
        self.assertEqual(m("switch to performance"), "performance")
        self.assertEqual(m("turn on performance mode"), "performance")
        self.assertEqual(m("set performance mode"), "performance")
        self.fake.dell = _dell("Custom", 50, 80)
        self.mod.charge_mode("drop the limit of 80")
        self.mod.charge_mode("change express charging")
        self.fake.scheme = BAL
        self.mod.power_mode("change performance mode")
        self.assertFalse([c for c in self.fake.calls if c[0] in (
            "broker_run", "set_active_scheme", "set_overlay")], self.fake.calls)

    def test_whitespace_padding_never_hides_a_correction(self):
        # Round 8: the cut came BEFORE the whitespace collapse, so 1,600
        # spaces pushed "- no, wait, leave it off" out of sight.
        self.assertIn(self.mod._parse_onoff("turn it on" + " " * 1600 + "- no, wait, leave it off"),
                      ("", "status"))
        self.assertNotEqual(self.mod.parse_charge_request(
            "limit it to 80" + "\n" * 1600 + "actually no, 90")["op"], "set")
        self.assertNotEqual(self.mod.parse_charge_request(
            "limit it to 80" + "　" * 1700 + ", no")["op"], "set")
        self.assertEqual(self.mod._parse_mode("performance" + " " * 25000 + ", no"), "")
        self.fake.dell = _dell("Custom", 50, 80)
        self.mod.charge_mode("limit it to 80" + "\n" * 1600 + "actually no, 90")
        self.assertFalse([c for c in self.fake.calls if c[0] == "broker_run"], self.fake.calls)

    def test_keep_charging_at_n_is_asked_back(self):
        # "keep charging at 90" may mean "don't stop at 90" - never a cap.
        p = self.mod.parse_charge_request
        self.assertNotEqual(p("keep charging at 90")["op"], "set")
        self.assertEqual(p("hold charging at 90")["stop"], 90)
        self.assertEqual(p("keep it at 90")["stop"], 90)

    def test_no_shape_backtracks_on_a_repetition_loop(self):
        # Round 6: an overlapping repeated tail ("charge mode" = "charge" +
        # "mode") doubled the time per repeat - minutes at 394 chars.
        import time
        for s in ("standard" + " charge mode" * 32 + " x",
                  "express" + " charging mode" * 28 + " x",
                  "turn off the" + " battery charge" * 25 + " x",
                  "limit" + " the charge" * 35 + " x"):
            for f in (self.mod.parse_charge_request, self.mod._parse_mode, self.mod._parse_onoff):
                with self.subTest(f=f.__name__, s=s[:30]):
                    t0 = time.perf_counter()
                    f(s)
                    self.assertLess(time.perf_counter() - t0, 0.1)

    def test_an_over_long_argument_never_writes(self):
        self.assertEqual(self.mod._parse_mode("set it to performance" + " please" * 60
                                              + " no wait balanced"), "")
        self.assertNotEqual(self.mod.parse_charge_request(
            "limit 80" + " " * 392 + " actually 90")["op"], "set")
        self.assertEqual(self.mod._parse_onoff("um " * 130 + "turn it only when it gets low"), "")

    def test_ask_back_wording_only_says_turn_off_for_a_real_negation(self):
        self.fake.scheme = BAL
        for neutral in ("use less power", "lower power usage please",
                        "get the most out of the battery", "the best of both"):
            with self.subTest(neutral=neutral):
                self.assertNotIn("Turn it off", self.mod.power_mode(neutral))
        self.assertIn("Turn it off in favour of which",
                      self.mod.power_mode("turn of performance mode"))
        for neutral in ("set it to the fastest kind of charging", "a lot of charge"):
            with self.subTest(neutral=neutral):
                self.assertNotIn("Instead of which", self.mod.charge_mode(neutral))

    def test_odd_input_never_raises_never_writes_and_stays_fast(self):
        import time
        odd = (None, "", 0, 80, 80.5, b"limit 80", ["limit 80"], {"a": 1},
               "the " * 5000 + "limit", "no " * 3000, "limit " * 2000 + "80",
               "8" * 10000, "x" * 50000, "dont " * 4000 + "limit 80")
        for o in odd:
            for f in (self.mod.parse_charge_request, self.mod._parse_mode,
                      self.mod._parse_onoff, self.mod._is_question):
                with self.subTest(f=f.__name__, o=repr(o)[:30]):
                    t0 = time.perf_counter()
                    f(o)
                    self.assertLess(time.perf_counter() - t0, 0.25)


class AnnounceTests(unittest.TestCase):
    """The real _announce against a stand-in monolith."""

    def setUp(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod, _ = load_skill_isolated("battery", register=False)
        self.addCleanup(sys.modules.pop, "skill_battery", None)
        self.queued = []
        self.focused = [False]
        bc = types.SimpleNamespace(
            proactive_announce=lambda text, **kw: self.queued.append((text, kw)),
            focus_mode_active=lambda: self.focused[0])
        p = mock.patch.dict(sys.modules, {"bobert_companion": bc})
        p.start()
        self.addCleanup(p.stop)

    def say(self, *a, **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod._announce(*a, **kw)

    def test_a_line_carries_its_still_valid_token(self):
        self.say("Mains power detected, sir.", "battery:plug:2", supersede="battery-power")
        text, kw = self.queued[-1]
        self.assertEqual((kw["source"], kw["still_valid"], kw["dedupe_key"]),
                         ("battery", "battery:plug:2", "battery:plug:2"))

    def test_focus_mode_drops_moment_lines_but_keeps_low_and_urgent_ones(self):
        self.focused[0] = True
        self.say("Mains power detected, sir.", "battery:plug:2")
        self.say("Fully charged, sir.", "battery:full:2")
        self.assertEqual(self.queued, [])
        self.say("Battery at 10 percent, sir.", "battery:low:10:2")
        self.say("Sir, battery at 5 percent.", "battery:low:5:2", urgent=True)
        self.say("Done, sir - charge mode is now Express.", "battery:charge:xab12cd34")
        self.assertEqual(len(self.queued), 3)


class MonolithContractTests(unittest.TestCase):
    """The two monolith touch points, read by AST (light tier: the monolith
    itself cannot import on the CI runner)."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(_ROOT, "bobert_companion.py"), encoding="utf-8") as f:
            cls.tree = ast.parse(f.read())
        cls.lits = {}
        for node in cls.tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)):
                try:
                    cls.lits[node.targets[0].id] = ast.literal_eval(node.value)
                except Exception:
                    pass
        with contextlib.redirect_stdout(io.StringIO()):
            cls.mod, _ = load_skill_isolated("battery", register=False)
        sys.modules.pop("skill_battery", None)

    def test_the_power_mode_pin_file_is_one_name(self):
        self.assertEqual(self.lits["_POWER_MODE_PIN_FILE"], self.mod.STATE_FILE_NAME)
        self.assertEqual(set(self.lits["_POWER_MODE_PIN_MODES"]),
                         set(self.mod._MODE_TARGETS))

    def test_battery_lines_are_judged_by_the_battery_skill_at_drain_time(self):
        self.assertIn(("battery:", "skill_battery"),
                      self.lits["_SKILL_STILL_VALID_MODULES"])
        self.assertTrue(callable(self.mod.speech_still_valid))


if __name__ == "__main__":
    unittest.main()
