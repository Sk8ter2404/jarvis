"""Logic tests for skills/system_pulse.py.

A fleet-wide status snapshot (CPU/RAM/GPU/disk/net/battery/uptime/apps + Bambu +
credits) rendered as a JARVIS sentence, plus a proactive abnormality detector
and a compact HUD strip. We test the pure renderers and detectors with fully
controlled pulse dicts, the cross-skill collectors (_read_bambu_status across
sys.modules, _read_credit_balance off a temp file), and the system_pulse action
serving the cache vs a live gather.

Both background threads (_hud_publish_loop, _proactive_loop) are never started
(harness neuters threads). No nvidia-smi / net sample / real file write occurs.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated


class PulseFormatTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    # ── _fmt_uptime ──────────────────────────────────────────────────────
    def test_fmt_uptime_days(self):
        self.assertEqual(self.mod._fmt_uptime(2 * 86400 + 3 * 3600),
                         "2 days 3 hours")

    def test_fmt_uptime_hours(self):
        self.assertEqual(self.mod._fmt_uptime(3 * 3600 + 15 * 60),
                         "3 hours 15 minutes")

    def test_fmt_uptime_minutes(self):
        self.assertEqual(self.mod._fmt_uptime(42 * 60), "42 minutes")

    def test_fmt_uptime_unknown(self):
        self.assertEqual(self.mod._fmt_uptime(0), "unknown")

    # ── _fmt_bambu ───────────────────────────────────────────────────────
    def test_fmt_bambu_running_hours_and_pct(self):
        out = self.mod._fmt_bambu({"gcode_state": "RUNNING",
                                   "hours_into": 3.0, "percent": 42})
        self.assertIn("3 hours into its print", out)
        self.assertIn("42 percent", out)

    def test_fmt_bambu_failed(self):
        self.assertIn("failed",
                      self.mod._fmt_bambu({"gcode_state": "FAILED"}).lower())

    def test_fmt_bambu_empty(self):
        self.assertEqual(self.mod._fmt_bambu({}), "")
        self.assertEqual(self.mod._fmt_bambu({"gcode_state": "IDLE"}), "")

    # ── _format_report ───────────────────────────────────────────────────
    def test_format_report_default_opener_and_tail(self):
        # No utilization reading present → GPU phrasing falls back to temperature.
        pulse = {"cpu_pct": 12.0, "ram_pct": 40.0, "gpu_temp_c": 55.0,
                 "disk_free_gb": 500.0, "active_apps": 8}
        out = self.mod._format_report(pulse)
        self.assertTrue(out.startswith("All systems nominal, sir."))
        self.assertIn("CPU 12 percent, memory 40 percent", out)
        self.assertIn("GPU idling at 131 degrees Fahrenheit", out)
        self.assertIn("8 windows open", out)
        self.assertTrue(out.endswith("Anything further?"))

    def test_format_report_gpu_util_primary(self):
        # When utilization is present it is the GPU surface — percent, not degrees.
        pulse = {"cpu_pct": 12.0, "ram_pct": 40.0,
                 "gpu_util_pct": 42.0, "gpu_temp_c": 55.0}
        out = self.mod._format_report(pulse)
        self.assertIn("GPU running at 42 percent", out)
        self.assertNotIn("degrees", out)        # temp suppressed when util known

    def test_format_report_gpu_util_busy_phrasing(self):
        pulse = {"cpu_pct": 10.0, "ram_pct": 30.0, "gpu_util_pct": 98.0}
        out = self.mod._format_report(pulse)
        self.assertIn("GPU working hard at 98 percent", out)

    def test_format_report_folds_in_cpu_temp_from_hwinfo(self):
        # When the pulse carries a HWiNFO CPU temp, it folds into the CPU line.
        pulse = {"cpu_pct": 12.0, "ram_pct": 40.0, "cpu_temp_c": 52.0,
                 "gpu_temp_c": 55.0, "active_apps": 8}
        out = self.mod._format_report(pulse)
        self.assertIn("CPU 12 percent at 126 degrees Fahrenheit, memory 40 percent", out)
        self.assertIn("GPU idling at 131 degrees Fahrenheit", out)

    def test_format_report_lead_replaces_opener(self):
        pulse = {"cpu_pct": 90.0, "ram_pct": 50.0}
        out = self.mod._format_report(pulse, lead="Slight problem, sir — CPU at 90 percent.")
        self.assertTrue(out.startswith("Slight problem, sir"))
        self.assertNotIn("All systems nominal", out)

    def test_format_report_gpu_hot_phrasing(self):
        pulse = {"cpu_pct": 10.0, "ram_pct": 30.0, "gpu_temp_c": 85.0}
        out = self.mod._format_report(pulse)
        self.assertIn("GPU running hot at 185 degrees Fahrenheit", out)

    def test_format_report_includes_credits_and_bambu(self):
        pulse = {"cpu_pct": 10.0, "ram_pct": 30.0, "credits_dollars": 12.50,
                 "bambu": {"gcode_state": "RUNNING", "percent": 20}}
        out = self.mod._format_report(pulse)
        self.assertIn("$12.50", out)
        self.assertIn("20 percent into a print", out)

    def test_format_report_battery_only_on_battery_power(self):
        on_batt = {"cpu_pct": 10.0, "ram_pct": 30.0, "battery_pct": 55.0,
                   "battery_plugged": False}
        self.assertIn("battery at 55 percent on battery power",
                      self.mod._format_report(on_batt))
        plugged = dict(on_batt, battery_plugged=True)
        self.assertNotIn("battery at 55", self.mod._format_report(plugged))

    # ── _format_hud_strip ────────────────────────────────────────────────
    def test_hud_strip_gpu_util_token(self):
        # The token both HUD fallback parsers read: "GPU 73%" when utilization
        # is available (the producer/consumer contract — % not C).
        pulse = {"gpu_util_pct": 73.0, "battery_pct": 80.0,
                 "battery_plugged": True, "uptime_seconds": 3 * 3600 + 5 * 60,
                 "active_apps": 12, "net_down_kbps": 0.0, "net_up_kbps": 0.0}
        out = self.mod._format_hud_strip(pulse)
        self.assertIn("GPU 73%", out)
        self.assertNotIn("GPU 73C", out)
        self.assertIn("BAT 80%+", out)   # plugged → "+"
        self.assertIn("APPS 12", out)

    def test_hud_strip_gpu_util_preferred_over_temp(self):
        # Both readings present → utilization wins, temperature is NOT emitted.
        pulse = {"gpu_util_pct": 40.0, "gpu_temp_c": 61.0}
        out = self.mod._format_hud_strip(pulse)
        self.assertIn("GPU 40%", out)
        self.assertNotIn("61", out)
        self.assertNotIn("C", out.replace("APPS", ""))   # no stray temp "C"

    def test_hud_strip_temp_fallback_token(self):
        # No utilization → the producer emits the legacy "GPU 60C" temp token so
        # a temp-only host still shows *something*; the HUD colour scale treats a
        # number it can't disambiguate as the displayed value either way.
        pulse = {"gpu_temp_c": 60.0, "battery_pct": 80.0,
                 "battery_plugged": True, "uptime_seconds": 3 * 3600 + 5 * 60,
                 "active_apps": 12, "net_down_kbps": 0.0, "net_up_kbps": 0.0}
        out = self.mod._format_hud_strip(pulse)
        self.assertIn("GPU 60C", out)
        self.assertNotIn("GPU 60%", out)
        self.assertIn("BAT 80%+", out)   # plugged → "+"
        self.assertIn("APPS 12", out)

    def test_hud_strip_network_only_when_busy(self):
        quiet = {"net_down_kbps": 10.0, "net_up_kbps": 10.0}
        self.assertNotIn("NET", self.mod._format_hud_strip(quiet))
        busy = {"net_down_kbps": 2048.0, "net_up_kbps": 100.0}
        self.assertIn("NET", self.mod._format_hud_strip(busy))
        self.assertIn("MB/s", self.mod._format_hud_strip(busy))


class PulseAbnormalReasonTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_high_cpu_flagged(self):
        reasons = dict(self.mod._abnormal_reasons({"cpu_pct": 90.0}))
        self.assertIn("cpu", reasons)
        self.assertIn("90 percent", reasons["cpu"])

    def test_low_disk_flagged(self):
        reasons = dict(self.mod._abnormal_reasons(
            {"disk_free_gb": 5.0}))
        self.assertIn("disk", reasons)

    def test_disk_zero_not_flagged(self):
        # 0 GB means "reading unavailable" (the 0 < free guard), not low disk.
        reasons = dict(self.mod._abnormal_reasons({"disk_free_gb": 0.0}))
        self.assertNotIn("disk", reasons)

    def test_busy_gpu_flagged_on_utilization(self):
        # Utilization at/above GPU_UTIL_ABNORMAL_PCT (95%) is the primary signal.
        reasons = dict(self.mod._abnormal_reasons({"gpu_util_pct": 97.0}))
        self.assertIn("gpu", reasons)
        self.assertIn("97 percent", reasons["gpu"])

    def test_moderate_gpu_util_not_flagged(self):
        # A busy-but-not-pinned GPU (85% load) is fine — no abnormal reason.
        reasons = dict(self.mod._abnormal_reasons({"gpu_util_pct": 85.0}))
        self.assertNotIn("gpu", reasons)

    def test_hot_gpu_flagged_via_temp_fallback(self):
        # Utilization unavailable → the hot-temperature fallback still fires.
        reasons = dict(self.mod._abnormal_reasons({"gpu_temp_c": 85.0}))
        self.assertIn("gpu", reasons)
        self.assertIn("degrees", reasons["gpu"])

    def test_temp_not_consulted_when_util_present(self):
        # With a (non-busy) utilization reading, a hot temp does NOT trip the
        # alert — the meaning of the GPU band is load now, not temperature.
        reasons = dict(self.mod._abnormal_reasons(
            {"gpu_util_pct": 30.0, "gpu_temp_c": 85.0}))
        self.assertNotIn("gpu", reasons)

    def test_low_battery_only_when_unplugged(self):
        unplugged = {"battery_pct": 10.0, "battery_plugged": False}
        self.assertIn("battery", dict(self.mod._abnormal_reasons(unplugged)))
        plugged = {"battery_pct": 10.0, "battery_plugged": True}
        self.assertNotIn("battery", dict(self.mod._abnormal_reasons(plugged)))

    # ── one owner for the low-battery line (v3.0.28, skills/battery.py) ──
    def _with_battery_skill(self, owns):
        fake = types.SimpleNamespace(battery_monitor_owns=owns)
        patcher = mock.patch.dict(sys.modules, {"skill_battery": fake})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_battery_reason_left_to_a_running_battery_monitor(self):
        self._with_battery_skill(lambda: True)
        reasons = [("cpu", "c"), ("battery", "b")]
        self.assertEqual(self.mod._drop_owned_battery_reason(reasons), [("cpu", "c")])

    def test_battery_reason_kept_when_the_monitor_is_not_running(self):
        self._with_battery_skill(lambda: False)
        reasons = [("battery", "b")]
        self.assertEqual(self.mod._drop_owned_battery_reason(reasons), reasons)

    def test_battery_reason_kept_without_the_skill_or_on_a_fault(self):
        with mock.patch.dict(sys.modules):
            sys.modules.pop("skill_battery", None)
            self.assertEqual(self.mod._drop_owned_battery_reason([("battery", "b")]),
                             [("battery", "b")])

        def boom():
            raise RuntimeError("x")
        self._with_battery_skill(boom)
        self.assertEqual(self.mod._drop_owned_battery_reason([("battery", "b")]),
                         [("battery", "b")])

    def _one_proactive_pass(self, owns):
        """Run _proactive_loop for exactly one pass on a low, unplugged
        battery; the lines it queued."""
        class _Stop(BaseException):
            pass
        calls = {"n": 0}

        def fake_sleep(_s):
            calls["n"] += 1
            if calls["n"] > 1:          # the first is the initial delay
                raise _Stop()
        fake_time = types.SimpleNamespace(sleep=fake_sleep, time=time.time,
                                          monotonic=time.monotonic)
        self._with_battery_skill(lambda: owns)
        said = []
        with mock.patch.object(self.mod, "time", fake_time), \
             mock.patch.object(self.mod, "_gather_pulse",
                               return_value={"battery_pct": 9.0,
                                             "battery_plugged": False}), \
             mock.patch.object(self.mod, "_enqueue_speech", side_effect=said.append), \
             mock.patch.dict(self.mod._last_abnormal_alert, clear=True), \
             mock.patch.object(self.mod, "_status_quiet_reason",
                               return_value=""), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(_Stop):
                self.mod._proactive_loop()
        return said

    def test_proactive_loop_leaves_low_battery_to_the_monitor(self):
        self.assertEqual(self._one_proactive_pass(owns=True), [])

    def test_proactive_loop_still_warns_without_the_monitor(self):
        said = self._one_proactive_pass(owns=False)
        self.assertEqual(len(said), 1)
        self.assertIn("Battery at 9 percent", said[0])

    def test_failed_bambu_flagged(self):
        reasons = dict(self.mod._abnormal_reasons(
            {"bambu": {"gcode_state": "FAILED"}}))
        self.assertIn("bambu_fail", reasons)

    def test_low_credits_flagged(self):
        reasons = dict(self.mod._abnormal_reasons({"credits_dollars": 3.0}))
        self.assertIn("credits", reasons)

    def test_nothing_abnormal(self):
        ok = {"cpu_pct": 10.0, "ram_pct": 30.0, "disk_free_gb": 500.0,
              "gpu_temp_c": 50.0, "credits_dollars": 50.0}
        self.assertEqual(self.mod._abnormal_reasons(ok), [])


class PulseBambuStatusTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _fake_bambu(self, **state):
        m = types.ModuleType("skill_bambu_monitor")
        m._state_lock = threading.Lock()
        base = {"last_update": 0.0}
        base.update(state)
        m._state = base
        return m

    def test_empty_when_absent(self):
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": None}):
            self.assertEqual(self.mod._read_bambu_status(), {})

    def test_empty_when_no_fresh_state(self):
        fake = self._fake_bambu(last_update=0.0, gcode_state="RUNNING")
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            self.assertEqual(self.mod._read_bambu_status(), {})

    def test_running_computes_hours_into(self):
        # 25% done with 90 min remaining → total = 90*100/25 = 360 min,
        # elapsed = 360-90 = 270 min = 4.5h.
        fake = self._fake_bambu(last_update=time.time(), gcode_state="RUNNING",
                                mc_percent=25, mc_remaining=90)
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            out = self.mod._read_bambu_status()
        self.assertEqual(out["gcode_state"], "RUNNING")
        self.assertEqual(out["percent"], 25)
        self.assertAlmostEqual(out["hours_into"], 4.5, places=2)


class PulseCreditBalanceTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _write_credits(self, balance, age_seconds):
        fd, p = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"balance": balance,
                       "checked_at": time.time() - age_seconds}, f)
        self.addCleanup(lambda: os.path.exists(p) and os.remove(p))
        return p

    def test_fresh_balance_read(self):
        p = self._write_credits(12.34, age_seconds=60)
        with mock.patch.object(self.mod, "_CREDITS_STATE", p):
            self.assertAlmostEqual(self.mod._read_credit_balance(), 12.34, places=2)

    def test_stale_balance_ignored(self):
        p = self._write_credits(12.34, age_seconds=25 * 3600)  # > 24h
        with mock.patch.object(self.mod, "_CREDITS_STATE", p):
            self.assertIsNone(self.mod._read_credit_balance())

    def test_missing_file(self):
        with mock.patch.object(self.mod, "_CREDITS_STATE",
                               os.path.join(tempfile.gettempdir(),
                                            "no_such_pulse_credits.json")):
            self.assertIsNone(self.mod._read_credit_balance())


class PulseActionTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = None

    def test_action_serves_fresh_cache(self):
        cached_pulse = {"cpu_pct": 5.0, "ram_pct": 20.0}
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = {"pulse": cached_pulse, "ts": time.time()}
        # _gather_pulse must NOT be called when the cache is fresh.
        with mock.patch.object(self.mod, "_gather_pulse",
                               side_effect=AssertionError("should not gather")):
            out = self.actions["system_pulse"]("")
        self.assertIn("CPU 5 percent", out)

    def test_action_live_gather_when_cache_stale(self):
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = {"pulse": {"cpu_pct": 1.0, "ram_pct": 1.0},
                                     "ts": time.time() - 999}  # stale
        live = {"cpu_pct": 77.0, "ram_pct": 60.0}
        with mock.patch.object(self.mod, "_gather_pulse", return_value=live):
            out = self.actions["system_pulse"]("")
        self.assertIn("CPU 77 percent", out)

    def test_action_wraps_exceptions(self):
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = None
        with mock.patch.object(self.mod, "_gather_pulse",
                               side_effect=RuntimeError("boom")):
            out = self.actions["system_pulse"]("")
        self.assertIn("system pulse failed", out.lower())

    def test_status_report_is_alias(self):
        self.assertIs(self.actions["status_report"], self.actions["system_pulse"])


# ─── psutil stand-ins ────────────────────────────────────────────────────
class _VM:
    def __init__(self, percent, used_gb):
        self.percent = percent
        self.used = int(used_gb * 1024 ** 3)


class _DiskFree:
    def __init__(self, free_gb):
        self.free = int(free_gb * 1024 ** 3)


class _Net:
    def __init__(self, recv, sent):
        self.bytes_recv = recv
        self.bytes_sent = sent


class _Batt:
    def __init__(self, percent, plugged):
        self.percent = percent
        self.power_plugged = plugged


# ─────────────────────────────────────────────────────────────────────────
# metric collectors — psutil mocked, no real readings.
# ─────────────────────────────────────────────────────────────────────────
class PulseCollectorTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    # ── _read_cpu_ram ────────────────────────────────────────────────────
    def test_cpu_ram_with_psutil(self):
        fake = mock.MagicMock()
        fake.cpu_percent.return_value = 33.0
        fake.virtual_memory.return_value = _VM(55.0, 9.0)
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            cpu, ram, used = self.mod._read_cpu_ram()
        self.assertEqual((cpu, ram), (33.0, 55.0))
        self.assertAlmostEqual(used, 9.0, places=3)

    def test_cpu_ram_without_psutil(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertEqual(self.mod._read_cpu_ram(), (0.0, 0.0, 0.0))

    # ── _read_disk_free_gb ───────────────────────────────────────────────
    def test_disk_free_with_psutil(self):
        fake = mock.MagicMock()
        fake.disk_usage.return_value = _DiskFree(250.0)
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertAlmostEqual(self.mod._read_disk_free_gb(), 250.0, places=2)

    def test_disk_free_without_psutil(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertEqual(self.mod._read_disk_free_gb(), 0.0)

    def test_disk_free_exception_returns_zero(self):
        fake = mock.MagicMock()
        fake.disk_usage.side_effect = OSError("no C drive")
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertEqual(self.mod._read_disk_free_gb(), 0.0)

    # ── _read_network_rates ──────────────────────────────────────────────
    def test_network_rates_computes_kbps(self):
        fake = mock.MagicMock()
        # +614400 bytes recv over 0.6s = 1024000 B/s = 1000 kB/s.
        fake.net_io_counters.side_effect = [_Net(0, 0), _Net(614400, 307200)]
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake), \
             mock.patch.object(self.mod.time, "sleep"):
            down, up = self.mod._read_network_rates()
        self.assertAlmostEqual(down, 1000.0, places=0)
        self.assertAlmostEqual(up, 500.0, places=0)

    def test_network_rates_without_psutil(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertEqual(self.mod._read_network_rates(), (0.0, 0.0))

    def test_network_rates_exception(self):
        fake = mock.MagicMock()
        fake.net_io_counters.side_effect = RuntimeError("nic gone")
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake), \
             mock.patch.object(self.mod.time, "sleep"):
            self.assertEqual(self.mod._read_network_rates(), (0.0, 0.0))

    # ── _read_battery ────────────────────────────────────────────────────
    def test_battery_present(self):
        fake = mock.MagicMock()
        fake.sensors_battery.return_value = _Batt(72.0, False)
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertEqual(self.mod._read_battery(), (72.0, False))

    def test_battery_desktop_none(self):
        fake = mock.MagicMock()
        fake.sensors_battery.return_value = None
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertIsNone(self.mod._read_battery())

    def test_battery_without_psutil(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertIsNone(self.mod._read_battery())

    def test_battery_exception(self):
        fake = mock.MagicMock()
        fake.sensors_battery.side_effect = RuntimeError("no acpi")
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertIsNone(self.mod._read_battery())

    # ── _read_uptime_seconds ─────────────────────────────────────────────
    def test_uptime_positive(self):
        fake = mock.MagicMock()
        fake.boot_time.return_value = 100.0
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake), \
             mock.patch.object(self.mod.time, "time", return_value=3700.0):
            self.assertAlmostEqual(self.mod._read_uptime_seconds(), 3600.0)

    def test_uptime_without_psutil(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertEqual(self.mod._read_uptime_seconds(), 0.0)

    def test_uptime_exception(self):
        fake = mock.MagicMock()
        fake.boot_time.side_effect = RuntimeError("x")
        with mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertEqual(self.mod._read_uptime_seconds(), 0.0)


# ─────────────────────────────────────────────────────────────────────────
# _read_gpu_util_pct — nvidia-smi utilization.gpu (the primary GPU surface).
# No HWiNFO/psutil-sensor fallback: those report temperature, not load.
# ─────────────────────────────────────────────────────────────────────────
class PulseGpuUtilTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_nvidia_smi_busiest_gpu(self):
        proc = types.SimpleNamespace(stdout="9\n88\n")
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run", return_value=proc) as run:
            self.assertEqual(self.mod._read_gpu_util_pct(), 88.0)
        argv = run.call_args.args[0]
        self.assertIn("--query-gpu=utilization.gpu", argv)
        self.assertNotIn("--query-gpu=temperature.gpu", argv)

    def test_zero_util_is_zero_not_none(self):
        proc = types.SimpleNamespace(stdout="0\n")
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run", return_value=proc):
            self.assertEqual(self.mod._read_gpu_util_pct(), 0.0)

    def test_no_nvidia_smi_returns_none(self):
        with mock.patch.object(self.mod.shutil, "which", return_value=None):
            self.assertIsNone(self.mod._read_gpu_util_pct())

    def test_nondigit_lines_skipped(self):
        proc = types.SimpleNamespace(stdout="N/A\n\n44\n")
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run", return_value=proc):
            self.assertEqual(self.mod._read_gpu_util_pct(), 44.0)

    def test_subprocess_exception_returns_none(self):
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run",
                               side_effect=OSError("spawn failed")):
            self.assertIsNone(self.mod._read_gpu_util_pct())


# ─────────────────────────────────────────────────────────────────────────
# _read_gpu_temp_c — nvidia-smi + psutil-sensors fallback (temp fallback path).
# ─────────────────────────────────────────────────────────────────────────
class PulseGpuTempTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        # Step 2 of _read_gpu_temp_c reads HWiNFO's shared memory: a LIVE
        # sensor. On the owner's PC it answered these "no source" tests with
        # the real GPU temperature, so six of them failed there and passed on
        # CI (2026-09-30). Fake it to "no reading", like the CI runner.
        try:
            from audio import hwinfo
        except Exception:
            return                      # not importable: the step is skipped
        patcher = mock.patch.object(hwinfo, "summary", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nvidia_smi_hottest_gpu(self):
        proc = types.SimpleNamespace(stdout="61\n74\n")
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run", return_value=proc):
            self.assertEqual(self.mod._read_gpu_temp_c(), 74.0)

    def test_nvidia_smi_nondigit_lines_skipped(self):
        proc = types.SimpleNamespace(stdout="N/A\n\n68\n")
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run", return_value=proc):
            self.assertEqual(self.mod._read_gpu_temp_c(), 68.0)

    def test_no_nvidia_smi_falls_back_to_psutil_sensors(self):
        entry = types.SimpleNamespace(current=70.0)
        fake = mock.MagicMock()
        fake.sensors_temperatures.return_value = {"nvidia_gpu": [entry]}
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertEqual(self.mod._read_gpu_temp_c(), 70.0)

    def test_no_source_returns_none(self):
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertIsNone(self.mod._read_gpu_temp_c())

    def test_nvidia_smi_exception_then_no_psutil(self):
        with mock.patch.object(self.mod.shutil, "which", return_value="nvidia-smi"), \
             mock.patch.object(self.mod.subprocess, "run",
                               side_effect=OSError("spawn failed")), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertIsNone(self.mod._read_gpu_temp_c())

    def test_sensors_no_gpu_label_returns_none(self):
        entry = types.SimpleNamespace(current=40.0)
        fake = mock.MagicMock()
        fake.sensors_temperatures.return_value = {"coretemp": [entry]}
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertIsNone(self.mod._read_gpu_temp_c())

    def test_sensors_gpu_label_but_no_current_returns_none(self):
        # GPU-labelled sensor group whose entries have no usable `current` →
        # the temps list is empty, so no reading is produced.
        entry = types.SimpleNamespace(current=None)
        fake = mock.MagicMock()
        fake.sensors_temperatures.return_value = {"amdgpu": [entry]}
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertIsNone(self.mod._read_gpu_temp_c())

    def test_sensors_exception_returns_none(self):
        fake = mock.MagicMock()
        fake.sensors_temperatures.side_effect = RuntimeError("no sensors")
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", fake):
            self.assertIsNone(self.mod._read_gpu_temp_c())

    def test_hwinfo_fallback_when_no_nvidia_smi(self):
        # nvidia-smi absent -> HWiNFO shared memory supplies the GPU temp,
        # before the psutil fallback.
        fake = mock.MagicMock()
        fake.summary.return_value = {"gpu_temp_c": 63.0}
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.dict(sys.modules, {"audio": mock.MagicMock(hwinfo=fake),
                                           "audio.hwinfo": fake}):
            self.assertEqual(self.mod._read_gpu_temp_c(), 63.0)


class PulseCpuTempTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_cpu_temp_from_hwinfo(self):
        fake = mock.MagicMock()
        fake.summary.return_value = {"cpu_temp_c": 58.0}
        with mock.patch.dict(sys.modules, {"audio": mock.MagicMock(hwinfo=fake),
                                           "audio.hwinfo": fake}):
            self.assertEqual(self.mod._read_cpu_temp_c(), 58.0)

    def test_cpu_temp_falls_back_to_psutil(self):
        fake = mock.MagicMock()
        fake.summary.return_value = {"cpu_temp_c": None}
        entry = types.SimpleNamespace(current=49.0)
        psu = mock.MagicMock()
        psu.sensors_temperatures.return_value = {"coretemp": [entry]}
        with mock.patch.dict(sys.modules, {"audio": mock.MagicMock(hwinfo=fake),
                                           "audio.hwinfo": fake}), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", True), \
             mock.patch.object(self.mod, "psutil", psu):
            self.assertEqual(self.mod._read_cpu_temp_c(), 49.0)

    def test_cpu_temp_none_when_no_source(self):
        fake = mock.MagicMock()
        fake.summary.return_value = {"cpu_temp_c": None}
        with mock.patch.dict(sys.modules, {"audio": mock.MagicMock(hwinfo=fake),
                                           "audio.hwinfo": fake}), \
             mock.patch.object(self.mod, "_HAS_PSUTIL", False):
            self.assertIsNone(self.mod._read_cpu_temp_c())


# ─────────────────────────────────────────────────────────────────────────
# _read_active_app_count — pygetwindow gated.
# ─────────────────────────────────────────────────────────────────────────
class PulseAppCountTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _win(self, title, visible=True):
        return types.SimpleNamespace(title=title, visible=visible)

    def test_counts_distinct_titled_visible_windows(self):
        wins = [self._win("VS Code"), self._win("Chrome"),
                self._win("Chrome"),               # dup title → counted once
                self._win("", visible=True),        # blank title skipped
                self._win("Hidden", visible=False), # not visible skipped
                self._win("Program Manager")]       # system title skipped
        fake_gw = types.SimpleNamespace(getAllWindows=lambda: wins)
        with mock.patch.object(self.mod, "_HAS_GW", True), \
             mock.patch.object(self.mod, "gw", fake_gw, create=True):
            self.assertEqual(self.mod._read_active_app_count(), 2)

    def test_without_gw_returns_zero(self):
        with mock.patch.object(self.mod, "_HAS_GW", False):
            self.assertEqual(self.mod._read_active_app_count(), 0)

    def test_getallwindows_exception_returns_zero(self):
        fake_gw = types.SimpleNamespace(
            getAllWindows=mock.MagicMock(side_effect=RuntimeError("win32 boom")))
        with mock.patch.object(self.mod, "_HAS_GW", True), \
             mock.patch.object(self.mod, "gw", fake_gw, create=True):
            self.assertEqual(self.mod._read_active_app_count(), 0)

    def test_per_window_exception_skipped(self):
        class _BadWin:
            visible = True

            @property
            def title(self):
                raise RuntimeError("title boom")

        good = self._win("Good")
        fake_gw = types.SimpleNamespace(getAllWindows=lambda: [_BadWin(), good])
        with mock.patch.object(self.mod, "_HAS_GW", True), \
             mock.patch.object(self.mod, "gw", fake_gw, create=True):
            self.assertEqual(self.mod._read_active_app_count(), 1)


# ─────────────────────────────────────────────────────────────────────────
# _read_bambu_status — remaining branches (FINISH/idle, locked-state error).
# ─────────────────────────────────────────────────────────────────────────
class PulseBambuStatusEdgeTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _fake_bambu(self, **state):
        m = types.ModuleType("skill_bambu_monitor")
        m._state_lock = threading.Lock()
        base = {"last_update": time.time()}
        base.update(state)
        m._state = base
        return m

    def test_finish_state_has_no_hours(self):
        fake = self._fake_bambu(gcode_state="finish", mc_percent=100,
                                mc_remaining=0)
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            out = self.mod._read_bambu_status()
        self.assertEqual(out["gcode_state"], "FINISH")
        self.assertNotIn("hours_into", out)

    def test_running_zero_percent_no_hours(self):
        # pct == 0 → the hours_into estimate is skipped.
        fake = self._fake_bambu(gcode_state="RUNNING", mc_percent=0,
                                mc_remaining=120)
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            out = self.mod._read_bambu_status()
        self.assertEqual(out["gcode_state"], "RUNNING")
        self.assertNotIn("hours_into", out)

    def test_state_lock_access_raises_returns_empty(self):
        m = types.ModuleType("skill_bambu_monitor")
        # _state_lock missing → getattr raises inside the try → {}.
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": m}):
            self.assertEqual(self.mod._read_bambu_status(), {})

    def test_non_int_percent_swallowed(self):
        fake = self._fake_bambu(gcode_state="PAUSE", mc_percent="abc",
                                mc_remaining="xyz")
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            out = self.mod._read_bambu_status()
        # gcode captured; percent/minutes_remaining skipped on ValueError.
        self.assertEqual(out["gcode_state"], "PAUSE")
        self.assertNotIn("percent", out)

    def test_running_non_int_hours_estimate_swallowed(self):
        # RUNNING but mc_percent unparseable in the hours-estimate block →
        # the inner int() raises and the except just passes (no hours_into).
        # mc_percent is a valid int for the top-level read but the *second*
        # int() in the RUNNING block gets a bad mc_remaining.
        fake = self._fake_bambu(gcode_state="RUNNING", mc_percent=50,
                                mc_remaining=object())
        with mock.patch.dict(sys.modules, {"skill_bambu_monitor": fake}):
            out = self.mod._read_bambu_status()
        self.assertEqual(out["gcode_state"], "RUNNING")
        self.assertNotIn("hours_into", out)


# ─────────────────────────────────────────────────────────────────────────
# _read_credit_balance — remaining branches (bad JSON, no balance key).
# ─────────────────────────────────────────────────────────────────────────
class PulseCreditEdgeTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _write(self, text):
        fd, p = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        self.addCleanup(lambda: os.path.exists(p) and os.remove(p))
        return p

    def test_corrupt_json_returns_none(self):
        p = self._write("{not valid json")
        with mock.patch.object(self.mod, "_CREDITS_STATE", p):
            self.assertIsNone(self.mod._read_credit_balance())

    def test_no_balance_key_returns_none(self):
        p = self._write(json.dumps({"checked_at": time.time()}))
        with mock.patch.object(self.mod, "_CREDITS_STATE", p):
            self.assertIsNone(self.mod._read_credit_balance())

    def test_non_numeric_balance_returns_none(self):
        p = self._write(json.dumps({"balance": "lots", "checked_at": time.time()}))
        with mock.patch.object(self.mod, "_CREDITS_STATE", p):
            self.assertIsNone(self.mod._read_credit_balance())


# ─────────────────────────────────────────────────────────────────────────
# _abnormal_reasons — the network + ram branches not yet hit.
# ─────────────────────────────────────────────────────────────────────────
class PulseAbnormalExtraTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_high_ram_flagged(self):
        reasons = dict(self.mod._abnormal_reasons({"ram_pct": 95.0}))
        self.assertIn("ram", reasons)

    def test_hot_network_flagged(self):
        reasons = dict(self.mod._abnormal_reasons(
            {"net_down_kbps": 60_000.0, "net_up_kbps": 0.0}))
        self.assertIn("network", reasons)
        self.assertIn("megabytes", reasons["network"])


# ─────────────────────────────────────────────────────────────────────────
# _format_report / _format_hud_strip — remaining conditional branches.
# ─────────────────────────────────────────────────────────────────────────
class PulseFormatExtraTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_fmt_bambu_running_hours_only(self):
        out = self.mod._fmt_bambu({"gcode_state": "RUNNING", "hours_into": 2.0})
        self.assertIn("2 hours into its print", out)
        self.assertNotIn("percent", out)

    def test_fmt_bambu_running_bare(self):
        # RUNNING with neither hours nor percent → generic "is running".
        self.assertEqual(self.mod._fmt_bambu({"gcode_state": "RUNNING"}),
                         "Bambu printer is running")

    def test_fmt_bambu_finish(self):
        self.assertIn("finished",
                      self.mod._fmt_bambu({"gcode_state": "FINISH"}))

    def test_format_report_low_disk_mentioned(self):
        # disk < DISK_FREE_ABNORMAL_GB*2 (40) → C drive line appears.
        pulse = {"cpu_pct": 10.0, "ram_pct": 20.0, "disk_free_gb": 30.0}
        self.assertIn("30 gigs free", self.mod._format_report(pulse))

    def test_format_report_ample_disk_omitted(self):
        pulse = {"cpu_pct": 10.0, "ram_pct": 20.0, "disk_free_gb": 500.0}
        self.assertNotIn("gigs free", self.mod._format_report(pulse))

    def test_hud_strip_uptime_days_and_net_kb(self):
        pulse = {"uptime_seconds": 2 * 86400 + 5 * 3600,
                 "net_down_kbps": 100.0, "net_up_kbps": 60.0}
        out = self.mod._format_hud_strip(pulse)
        self.assertIn("UP 2d05h", out)
        self.assertIn("kB/s", out)

    def test_hud_strip_battery_unplugged_no_suffix(self):
        out = self.mod._format_hud_strip({"battery_pct": 44.0,
                                          "battery_plugged": False})
        self.assertIn("BAT 44%", out)
        self.assertNotIn("44%+", out)

    def test_hud_strip_empty_when_nothing(self):
        self.assertEqual(self.mod._format_hud_strip({}), "")


# ─────────────────────────────────────────────────────────────────────────
# _gather_pulse — the aggregator wiring (every collector stubbed).
# ─────────────────────────────────────────────────────────────────────────
class PulseGatherTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    # _gather_pulse's LIVE sensor readers that these tests used to leave real:
    # _read_gpu_util_pct ran the real nvidia-smi on every run (the hermetic
    # guard's catch, 2026-09-30) and _read_hwinfo_summary / _read_cpu_temp_c
    # read this PC's HWiNFO shared memory. Every reader is faked now.
    _LIVE_READERS = {"_read_hwinfo_summary": {}, "_read_gpu_util_pct": None,
                     "_read_cpu_temp_c": None}

    def test_gather_assembles_all_fields_with_battery(self):
        patches = {
            **self._LIVE_READERS,
            "_read_gpu_util_pct": 30.0,
            "_read_cpu_temp_c": 48.0,
            "_read_cpu_ram": (15.0, 40.0, 8.0),
            "_read_disk_free_gb": 300.0,
            "_read_gpu_temp_c": 55.0,
            "_read_uptime_seconds": 7200.0,
            "_read_active_app_count": 6,
            "_read_bambu_status": {"gcode_state": "RUNNING"},
            "_read_credit_balance": 25.0,
            "_read_network_rates": (12.0, 3.0),
            "_read_battery": (88.0, True),
        }
        cms = [mock.patch.object(self.mod, name,
                                 return_value=val) for name, val in patches.items()]
        for c in cms:
            c.start()
        try:
            pulse = self.mod._gather_pulse()
        finally:
            for c in cms:
                c.stop()
        self.assertEqual(pulse["cpu_pct"], 15.0)
        self.assertEqual(pulse["ram_used_gb"], 8.0)
        self.assertEqual(pulse["gpu_util_pct"], 30.0)
        self.assertEqual(pulse["cpu_temp_c"], 48.0)
        self.assertEqual(pulse["net_down_kbps"], 12.0)
        self.assertEqual(pulse["battery_pct"], 88.0)
        self.assertTrue(pulse["battery_plugged"])

    def test_gather_omits_battery_on_desktop(self):
        cms = [mock.patch.object(self.mod, name, return_value=val)
               for name, val in self._LIVE_READERS.items()] + [
            mock.patch.object(self.mod, "_read_cpu_ram", return_value=(1.0, 2.0, 3.0)),
            mock.patch.object(self.mod, "_read_disk_free_gb", return_value=0.0),
            mock.patch.object(self.mod, "_read_gpu_temp_c", return_value=None),
            mock.patch.object(self.mod, "_read_uptime_seconds", return_value=0.0),
            mock.patch.object(self.mod, "_read_active_app_count", return_value=0),
            mock.patch.object(self.mod, "_read_bambu_status", return_value={}),
            mock.patch.object(self.mod, "_read_credit_balance", return_value=None),
            mock.patch.object(self.mod, "_read_network_rates", return_value=(0.0, 0.0)),
            mock.patch.object(self.mod, "_read_battery", return_value=None),
        ]
        for c in cms:
            c.start()
        try:
            pulse = self.mod._gather_pulse()
        finally:
            for c in cms:
                c.stop()
        self.assertNotIn("battery_pct", pulse)


# ─────────────────────────────────────────────────────────────────────────
# speech queue + HUD strip publishing.
# ─────────────────────────────────────────────────────────────────────────
class PulseSpeechQueueTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_enqueue_routes_through_proactive_announce(self):
        bc = types.ModuleType("bobert_companion")
        bc.proactive_announce = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}):
            self.mod._enqueue_speech("hello")
        bc.proactive_announce.assert_called_once_with("hello", source="pulse")

    def test_enqueue_falls_back_to_atomic_write(self):
        # No proactive_announce → direct atomic write to the queue file.
        bc = types.ModuleType("bobert_companion")  # no proactive_announce attr
        fd, qpath = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.unlink(qpath)  # start absent so the "create new" path runs
        self.addCleanup(lambda: os.path.exists(qpath) and os.remove(qpath))
        writes = {}

        def _fake_write(path, data, **k):
            writes["path"] = path
            writes["data"] = data

        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath), \
             mock.patch.object(self.mod, "_atomic_write_json", _fake_write):
            self.mod._enqueue_speech("queued message")
        self.assertEqual(writes["path"], qpath)
        self.assertEqual(writes["data"][-1]["message"], "queued message")

    def test_enqueue_appends_to_existing_queue(self):
        bc = types.ModuleType("bobert_companion")
        fd, qpath = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump([{"ts": 1.0, "message": "old"}], f)
        self.addCleanup(lambda: os.path.exists(qpath) and os.remove(qpath))
        captured = {}
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath), \
             mock.patch.object(self.mod, "_atomic_write_json",
                               lambda p, d, **k: captured.update(data=d)):
            self.mod._enqueue_speech("new")
        msgs = [e["message"] for e in captured["data"]]
        self.assertEqual(msgs, ["old", "new"])

    def test_enqueue_corrupt_queue_file_reset(self):
        bc = types.ModuleType("bobert_companion")
        fd, qpath = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("{{corrupt")
        self.addCleanup(lambda: os.path.exists(qpath) and os.remove(qpath))
        captured = {}
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             mock.patch.object(self.mod, "_SPEECH_QUEUE", qpath), \
             mock.patch.object(self.mod, "_atomic_write_json",
                               lambda p, d, **k: captured.update(data=d)):
            self.mod._enqueue_speech("after corruption")
        # Corrupt file discarded → only the new message remains.
        self.assertEqual([e["message"] for e in captured["data"]],
                         ["after corruption"])

    def test_enqueue_write_failure_swallowed(self):
        bc = types.ModuleType("bobert_companion")
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             mock.patch.object(self.mod, "_SPEECH_QUEUE",
                               os.path.join(tempfile.gettempdir(), "nope_pulse.json")), \
             mock.patch.object(self.mod, "_atomic_write_json",
                               side_effect=OSError("disk full")):
            # Must not raise.
            self.mod._enqueue_speech("doomed")

    def test_enqueue_announcer_raises_falls_back(self):
        bc = types.ModuleType("bobert_companion")
        bc.proactive_announce = mock.MagicMock(side_effect=RuntimeError("boom"))
        captured = {}
        with mock.patch.dict(sys.modules, {"bobert_companion": bc}), \
             mock.patch.object(self.mod, "_SPEECH_QUEUE",
                               os.path.join(tempfile.gettempdir(), "fb_pulse.json")), \
             mock.patch.object(self.mod, "_atomic_write_json",
                               lambda p, d, **k: captured.update(data=d)):
            self.mod._enqueue_speech("fallback msg")
        self.assertEqual(captured["data"][-1]["message"], "fallback msg")


class PulseHudPublishTests(unittest.TestCase):
    def test_publish_uses_writer_when_present(self):
        writer = mock.MagicMock()
        utils = {"write_hud_state": writer}
        mod, _ = load_skill_isolated("system_pulse", utils=utils)
        mod._publish_hud_strip("GPU 60C")
        writer.assert_called_once()
        self.assertEqual(writer.call_args.kwargs["pulse_strip"], "GPU 60C")

    def test_publish_no_writer_is_noop(self):
        utils = {"write_hud_state": None}
        mod, _ = load_skill_isolated("system_pulse", utils=utils)
        # Should simply return without error.
        mod._publish_hud_strip("anything")

    def test_publish_writer_exception_swallowed(self):
        writer = mock.MagicMock(side_effect=RuntimeError("hud locked"))
        utils = {"write_hud_state": writer}
        mod, _ = load_skill_isolated("system_pulse", utils=utils)
        mod._publish_hud_strip("strip")  # must not raise

    def test_publish_nameerror_when_skill_utils_undefined(self):
        # If skill_utils isn't defined as a module global, referencing it raises
        # NameError; _publish_hud_strip's `except NameError` treats the writer as
        # absent and no-ops.
        mod, _ = load_skill_isolated("system_pulse")
        saved = mod.skill_utils
        del mod.skill_utils
        try:
            mod._publish_hud_strip("x")  # NameError swallowed -> no raise
        finally:
            mod.skill_utils = saved


class PulseImportGuardTests(unittest.TestCase):
    def test_pygetwindow_absent_sets_flag_false(self):
        # Re-exec the source with pygetwindow import blocked so the optional-dep
        # `except Exception: _HAS_GW = False` guard runs.
        mod, _ = load_skill_isolated("system_pulse")
        path = mod.__file__
        real_import = __import__

        def _imp(name, *a, **k):
            if name.split(".")[0] == "pygetwindow":
                raise ImportError("blocked pygetwindow")
            return real_import(name, *a, **k)

        spec = importlib.util.spec_from_file_location("system_pulse_reexec", path)
        m = importlib.util.module_from_spec(spec)
        m.skill_utils = {}
        with mock.patch("builtins.__import__", side_effect=_imp):
            spec.loader.exec_module(m)
        self.assertFalse(m._HAS_GW)


# ─────────────────────────────────────────────────────────────────────────
# background loops — one iteration via a sleep that breaks the while-loop.
# ─────────────────────────────────────────────────────────────────────────
class _StopLoop(Exception):
    pass


class PulseStatusQuietReasonTests(unittest.TestCase):
    """PROACTIVE_STATUS_IDLE_S (2026-12-11): the loop asks an already-loaded
    companion whether a status line may be said now; never imports it."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def test_quiet_reason_asks_only_a_loaded_companion(self):
        fake = types.SimpleNamespace(
            status_speech_quiet_reason=lambda: "owner stressed")
        with mock.patch.dict(sys.modules, {"bobert_companion": fake}):
            self.assertEqual(self.mod._status_quiet_reason(), "owner stressed")
        with mock.patch.dict(sys.modules):
            sys.modules.pop("bobert_companion", None)
            self.assertEqual(self.mod._status_quiet_reason(), "")

        def boom():
            raise RuntimeError("x")
        with mock.patch.dict(sys.modules, {"bobert_companion":
                             types.SimpleNamespace(
                                 status_speech_quiet_reason=boom)}):
            self.assertEqual(self.mod._status_quiet_reason(), "")


class PulseLoopTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = None
        self.mod._last_abnormal_alert.clear()
        # The owner is idle unless a test says otherwise (a companion loaded
        # by another test must not decide it).
        quiet = mock.patch.object(self.mod, "_status_quiet_reason",
                                  return_value="")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_hud_loop_one_iteration_caches_and_publishes(self):
        pulse = {"gpu_temp_c": 60.0}
        published = {}
        with mock.patch.object(self.mod, "_gather_pulse", return_value=pulse), \
             mock.patch.object(self.mod, "_format_hud_strip", return_value="GPU 60C"), \
             mock.patch.object(self.mod, "_publish_hud_strip",
                               side_effect=lambda s: published.update(strip=s)), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_StopLoop):
            with self.assertRaises(_StopLoop):
                self.mod._hud_publish_loop()
        self.assertEqual(published["strip"], "GPU 60C")
        with self.mod._pulse_cache_lock:
            self.assertEqual(self.mod._pulse_cache["pulse"], pulse)

    def test_hud_loop_empty_strip_not_published(self):
        with mock.patch.object(self.mod, "_gather_pulse", return_value={}), \
             mock.patch.object(self.mod, "_format_hud_strip", return_value=""), \
             mock.patch.object(self.mod, "_publish_hud_strip") as pub, \
             mock.patch.object(self.mod.time, "sleep", side_effect=_StopLoop):
            with self.assertRaises(_StopLoop):
                self.mod._hud_publish_loop()
        pub.assert_not_called()

    def test_hud_loop_gather_exception_is_caught_then_sleeps(self):
        # Exception inside the loop body is caught; the loop then hits sleep,
        # which we use to break out.
        with mock.patch.object(self.mod, "_gather_pulse",
                               side_effect=RuntimeError("collect boom")), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_StopLoop):
            with self.assertRaises(_StopLoop):
                self.mod._hud_publish_loop()

    def test_proactive_loop_fires_on_abnormal(self):
        pulse = {"cpu_pct": 99.0}
        # First sleep = the INITIAL delay (no-op), second sleep breaks the loop.
        sleeps = {"n": 0}

        def _sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] >= 2:
                raise _StopLoop

        enq = {}
        with mock.patch.object(self.mod, "_gather_pulse", return_value=pulse), \
             mock.patch.object(self.mod, "_enqueue_speech",
                               side_effect=lambda m: enq.update(msg=m)), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep), \
             mock.patch.object(self.mod.time, "time", return_value=10_000.0):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()
        self.assertIn("CPU at 99 percent", enq["msg"])
        # Cooldown recorded for the cpu reason.
        self.assertIn("cpu", self.mod._last_abnormal_alert)

    def _one_proactive_pass(self, pulse):
        sleeps = {"n": 0}

        def _sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] >= 2:
                raise _StopLoop

        said = []
        self.urgent = []

        def _enq(m, urgent=False):
            said.append(m)
            self.urgent.append(urgent)
        with mock.patch.object(self.mod, "_gather_pulse", return_value=pulse), \
             mock.patch.object(self.mod, "_enqueue_speech",
                               side_effect=_enq), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep), \
             mock.patch.object(self.mod.time, "time", return_value=10_000.0):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()
        return said

    def test_proactive_loop_holds_while_the_owner_is_active(self):
        # PROACTIVE_STATUS_IDLE_S (2026-12-11): mid-conversation the rundown
        # is not queued and the cool-down is not spent.
        buf = io.StringIO()
        with mock.patch.object(self.mod, "_status_quiet_reason",
                               return_value="owner active 10 s ago"), \
             contextlib.redirect_stdout(buf):
            said = self._one_proactive_pass({"cpu_pct": 99.0})
        self.assertEqual(said, [])
        self.assertEqual(self.mod._last_abnormal_alert, {})
        self.assertIn("[pulse] proactive held: owner active", buf.getvalue())

    def test_urgent_news_is_not_held_and_is_queued_urgent(self):
        # Review 2026-12-11: a nearly full disk cannot wait 20 minutes.
        buf = io.StringIO()
        with mock.patch.object(self.mod, "_status_quiet_reason",
                               return_value="owner active 10 s ago"), \
             contextlib.redirect_stdout(buf):
            said = self._one_proactive_pass({"cpu_pct": 99.0,
                                             "disk_free_gb": 3.0})
        self.assertEqual(len(said), 1)
        self.assertIn("gigs free", said[0])
        self.assertEqual(self.urgent, [True])
        self.assertIn("disk", self.mod._last_abnormal_alert)
        self.assertNotIn("cpu", self.mod._last_abnormal_alert)

    def test_critical_ram_is_urgent_and_plain_high_ram_is_not(self):
        import core.config as cfg
        with mock.patch.object(cfg, "RAM_REALERT_CRITICAL_PCT", 98.0,
                               create=True):
            self.assertTrue(self.mod._urgent_reason("ram", {"ram_pct": 98.5}))
            self.assertFalse(self.mod._urgent_reason("ram", {"ram_pct": 92.0}))
            self.assertFalse(self.mod._urgent_reason("cpu", {"cpu_pct": 99}))
            self.assertTrue(self.mod._urgent_reason("bambu_fail", {}))

    # The live pulse behind 2026-10-28 10:27:53 (memory's own alert had gone
    # out from system_monitor within the hour, so "ram" was cooling down).
    LIVE_1027 = {"cpu_pct": 38.0, "cpu_temp_c": 67.0, "ram_pct": 94.0,
                 "gpu_util_pct": 8.0, "active_apps": 12,
                 "credits_dollars": 7.10,
                 "bambu": {"gcode_state": "FAILED"}}

    def test_a_print_failure_is_said_without_the_pc_numbers(self):
        self.mod._last_abnormal_alert["ram"] = 9_000.0
        said = self._one_proactive_pass(dict(self.LIVE_1027))
        self.assertEqual(said, ["I'm afraid the Bambu print has failed, sir."])
        self.assertIn("bambu_fail", self.mod._last_abnormal_alert)

    def test_news_leads_are_said_together_and_alone(self):
        self.mod._last_abnormal_alert["ram"] = 9_000.0
        pulse = dict(self.LIVE_1027, credits_dollars=3.20)
        said = self._one_proactive_pass(pulse)
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith(
            "I'm afraid the Bambu print has failed, sir."), said[0])
        self.assertIn("$3.20", said[0])
        self.assertNotIn("CPU", said[0])
        self.assertNotIn("windows open", said[0])

    def test_a_pc_reading_lead_keeps_its_context(self):
        said = self._one_proactive_pass(dict(self.LIVE_1027, cpu_pct=99.0))
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("Slight problem, sir — CPU at 99"),
                        said[0])
        self.assertIn("windows open", said[0])

    def test_proactive_loop_cooldown_suppresses_repeat(self):
        pulse = {"cpu_pct": 99.0}
        sleeps = {"n": 0}

        def _sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] >= 2:
                raise _StopLoop

        # Pre-seed the cooldown so the fresh-reason filter drops it.
        self.mod._last_abnormal_alert["cpu"] = 10_000.0
        with mock.patch.object(self.mod, "_gather_pulse", return_value=pulse), \
             mock.patch.object(self.mod, "_enqueue_speech") as enq, \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep), \
             mock.patch.object(self.mod.time, "time", return_value=10_001.0):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()
        enq.assert_not_called()

    def test_proactive_loop_no_abnormal_no_announce(self):
        pulse = {"cpu_pct": 5.0, "ram_pct": 10.0}
        sleeps = {"n": 0}

        def _sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] >= 2:
                raise _StopLoop

        with mock.patch.object(self.mod, "_gather_pulse", return_value=pulse), \
             mock.patch.object(self.mod, "_enqueue_speech") as enq, \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep), \
             mock.patch.object(self.mod.time, "time", return_value=10_000.0):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()
        enq.assert_not_called()

    def test_proactive_loop_body_exception_logged_then_sleeps(self):
        # _gather_pulse raising is caught by the loop's except; the subsequent
        # sleep breaks us out. INITIAL delay sleep is first.
        sleeps = {"n": 0}

        def _sleep(_):
            sleeps["n"] += 1
            if sleeps["n"] >= 2:
                raise _StopLoop

        with mock.patch.object(self.mod, "_gather_pulse",
                               side_effect=RuntimeError("boom")), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()


# ─────────────────────────────────────────────────────────────────────────
# register — thread spawn gated on psutil.
# ─────────────────────────────────────────────────────────────────────────
class PulseRegisterTests(unittest.TestCase):
    def test_register_without_psutil_skips_threads(self):
        # _HAS_PSUTIL False at register time → actions present, no threads.
        mod, _ = load_skill_isolated("system_pulse")
        actions = {}
        with mock.patch.object(mod, "_HAS_PSUTIL", False), \
             mock.patch("threading.Thread.start") as start:
            mod.register(actions)
        self.assertIn("system_pulse", actions)
        start.assert_not_called()

    def test_register_with_psutil_starts_two_threads(self):
        mod, _ = load_skill_isolated("system_pulse")
        actions = {}
        with mock.patch.object(mod, "_HAS_PSUTIL", True), \
             mock.patch("threading.Thread.start") as start:
            mod.register(actions)
        self.assertIn("system_pulse", actions)
        self.assertEqual(start.call_count, 2)

    def test_register_names_the_threads(self):
        # Both daemons are constructed with explicit names so the reload dedup
        # guard (name-based) can recognise an already-running loop. We record
        # the name off each Thread at start() time (start is mocked so no real
        # loop ever runs).
        mod, _ = load_skill_isolated("system_pulse")
        names = []
        with mock.patch.object(mod, "_HAS_PSUTIL", True), \
             mock.patch.object(threading.Thread, "start", autospec=True,
                               side_effect=lambda self: names.append(self.name)):
            mod.register({})
        self.assertEqual(set(names), {"pulse-hud", "pulse-proactive"})

    def test_register_skips_threads_already_running(self):
        # A live pulse-hud + pulse-proactive in threading.enumerate() → the
        # name-based guard suppresses BOTH duplicate spawns on reload.
        mod, _ = load_skill_isolated("system_pulse")

        class _FakeThread:
            def __init__(self, name):
                self.name = name

            def is_alive(self):
                return True

        alive = [_FakeThread("pulse-hud"), _FakeThread("pulse-proactive")]
        with mock.patch.object(mod, "_HAS_PSUTIL", True), \
             mock.patch.object(mod.threading, "enumerate", return_value=alive), \
             mock.patch.object(threading.Thread, "start", autospec=True) as start:
            mod.register({})
        start.assert_not_called()

    def test_register_starts_only_missing_thread(self):
        # Only pulse-hud is live → just the proactive loop is (re)started.
        mod, _ = load_skill_isolated("system_pulse")

        class _FakeThread:
            name = "pulse-hud"

            def is_alive(self):
                return True

        started_names = []
        with mock.patch.object(mod, "_HAS_PSUTIL", True), \
             mock.patch.object(mod.threading, "enumerate",
                               return_value=[_FakeThread()]), \
             mock.patch.object(
                 threading.Thread, "start", autospec=True,
                 side_effect=lambda self: started_names.append(self.name)):
            mod.register({})
        self.assertEqual(started_names, ["pulse-proactive"])


# ─────────────────────────────────────────────────────────────────────────
# _gather_pulse single HWiNFO read — the shared-memory block is parsed ONCE
# and its CPU/GPU temps fed into the readers (no double summary() per pulse).
# ─────────────────────────────────────────────────────────────────────────
class PulseSingleHwinfoReadTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")

    def _stub_collectors(self):
        # Stub everything _gather_pulse calls EXCEPT the temp readers + the
        # hwinfo summary, so the test exercises the single-read wiring only.
        return [
            mock.patch.object(self.mod, "_read_cpu_ram", return_value=(1.0, 2.0, 3.0)),
            mock.patch.object(self.mod, "_read_disk_free_gb", return_value=0.0),
            mock.patch.object(self.mod, "_read_uptime_seconds", return_value=0.0),
            mock.patch.object(self.mod, "_read_active_app_count", return_value=0),
            mock.patch.object(self.mod, "_read_bambu_status", return_value={}),
            mock.patch.object(self.mod, "_read_credit_balance", return_value=None),
            mock.patch.object(self.mod, "_read_network_rates", return_value=(0.0, 0.0)),
            mock.patch.object(self.mod, "_read_battery", return_value=None),
        ]

    def test_gather_reads_hwinfo_summary_once(self):
        # hwinfo.summary() must be called exactly ONCE across a whole pulse,
        # even though both temps come from HWiNFO (no nvidia-smi here).
        fake_hw = mock.MagicMock()
        fake_hw.summary.return_value = {"cpu_temp_c": 52.0, "gpu_temp_c": 61.0}
        cms = self._stub_collectors()
        for c in cms:
            c.start()
        try:
            with mock.patch.object(self.mod.shutil, "which", return_value=None), \
                 mock.patch.dict(sys.modules,
                                 {"audio": mock.MagicMock(hwinfo=fake_hw),
                                  "audio.hwinfo": fake_hw}):
                pulse = self.mod._gather_pulse()
        finally:
            for c in cms:
                c.stop()
        self.assertEqual(pulse["cpu_temp_c"], 52.0)
        self.assertEqual(pulse["gpu_temp_c"], 61.0)
        fake_hw.summary.assert_called_once()

    def test_gather_prefers_nvidia_smi_for_gpu_over_prefetched_hwinfo(self):
        # nvidia-smi-first ordering for GPU temp is preserved: when nvidia-smi
        # answers, the pre-fetched HWiNFO gpu_temp_c is NOT used (CPU still is).
        fake_hw = mock.MagicMock()
        fake_hw.summary.return_value = {"cpu_temp_c": 52.0, "gpu_temp_c": 61.0}
        proc = types.SimpleNamespace(stdout="73\n")
        cms = self._stub_collectors()
        for c in cms:
            c.start()
        try:
            with mock.patch.object(self.mod.shutil, "which",
                                   return_value="nvidia-smi"), \
                 mock.patch.object(self.mod.subprocess, "run", return_value=proc), \
                 mock.patch.dict(sys.modules,
                                 {"audio": mock.MagicMock(hwinfo=fake_hw),
                                  "audio.hwinfo": fake_hw}):
                pulse = self.mod._gather_pulse()
        finally:
            for c in cms:
                c.stop()
        self.assertEqual(pulse["gpu_temp_c"], 73.0)   # from nvidia-smi (fallback field)
        self.assertEqual(pulse["gpu_util_pct"], 73.0) # utilization populated (primary)
        self.assertEqual(pulse["cpu_temp_c"], 52.0)   # from prefetched HWiNFO
        fake_hw.summary.assert_called_once()

    def test_prefetched_gpu_temp_used_without_reimporting_hwinfo(self):
        # _read_gpu_temp_c given a pre-fetched value must NOT import audio.hwinfo.
        with mock.patch.object(self.mod.shutil, "which", return_value=None), \
             mock.patch.dict(sys.modules, {"audio": None, "audio.hwinfo": None}):
            self.assertEqual(
                self.mod._read_gpu_temp_c(hwinfo_gpu_temp_c=66.0), 66.0)

    def test_prefetched_cpu_temp_used_without_reimporting_hwinfo(self):
        with mock.patch.object(self.mod, "_HAS_PSUTIL", False), \
             mock.patch.dict(sys.modules, {"audio": None, "audio.hwinfo": None}):
            self.assertEqual(
                self.mod._read_cpu_temp_c(hwinfo_cpu_temp_c=58.0), 58.0)

    def test_read_hwinfo_summary_swallows_missing_module(self):
        # No audio.hwinfo importable → {} (so .get() on the result is safe).
        with mock.patch.dict(sys.modules, {"audio": None, "audio.hwinfo": None}):
            self.assertEqual(self.mod._read_hwinfo_summary(), {})


class PulseOwnGpuLoadTests(unittest.TestCase):
    """2026-09-29, live: a proactive pulse fired reasons ['gpu'] and said
    "GPU pinned at 99 percent, sir" while the load was JARVIS's own local
    model. A pinned reading during (or within OWN_INFERENCE_GRACE_S of) our
    own inference is dropped; genuine sustained external load, still pinned
    once ours has settled, is reported."""

    PINNED = {"gpu_util_pct": 99.0, "ram_pct": 95.0}

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.sleeps = []

    def _run(self, busy_seq, regathered=None, settle_s=5.0):
        seq = list(busy_seq)

        def _busy():
            return seq.pop(0) if len(seq) > 1 else seq[0]
        clock = [0.0]

        def _sleep(s):
            self.sleeps.append(s)
            clock[0] += s
        regather = mock.MagicMock(return_value=regathered or {})
        reasons = self.mod._abnormal_reasons(self.PINNED)
        with mock.patch("builtins.print"):
            pulse, out = self.mod._drop_self_inflicted_gpu(
                dict(self.PINNED), reasons, own_busy=_busy, regather=regather,
                sleep=_sleep, clock=lambda: clock[0], settle_s=settle_s)
        return pulse, dict(out), regather

    def test_own_inference_drops_the_gpu_reason_only(self):
        # ours never settles within the bound -> dropped, RAM kept
        pulse, out, regather = self._run([True], settle_s=3.0)
        self.assertNotIn("gpu", out)
        self.assertIn("ram", out)
        regather.assert_not_called()
        self.assertEqual(len(self.sleeps), 3, "the settle wait is bounded")

    def test_our_load_gone_after_settling_is_dropped(self):
        pulse, out, regather = self._run(
            [True, True, False], regathered={"gpu_util_pct": 12.0})
        self.assertNotIn("gpu", out)
        regather.assert_called_once_with()

    def test_sustained_external_load_is_still_reported(self):
        fresh = {"gpu_util_pct": 98.0}
        pulse, out, regather = self._run([True, False], regathered=fresh)
        self.assertIn("gpu", out)
        self.assertIn("98 percent", out["gpu"])
        self.assertIs(pulse, fresh, "the report must use the fresh sample")

    def test_no_own_inference_leaves_everything_alone(self):
        pulse, out, regather = self._run([False])
        self.assertIn("gpu", out)
        self.assertIn("99 percent", out["gpu"])
        regather.assert_not_called()
        self.assertEqual(self.sleeps, [])

    def test_no_gpu_reason_never_consults_the_tracker(self):
        busy = mock.MagicMock(return_value=True)
        reasons = self.mod._abnormal_reasons({"ram_pct": 95.0})
        pulse, out = self.mod._drop_self_inflicted_gpu(
            {"ram_pct": 95.0}, reasons, own_busy=busy)
        busy.assert_not_called()
        self.assertEqual(out, reasons)

    def test_default_predicate_reads_the_shared_tracker(self):
        from core import local_traffic as lt
        lt.TRACKER.reset()
        self.addCleanup(lt.TRACKER.reset)
        self.assertFalse(self.mod._own_inference_recent())
        with lt.TRACKER.track():
            self.assertTrue(self.mod._own_inference_recent())
        self.assertTrue(self.mod._own_inference_recent(),
                        "a POST that just finished is still ours")
        self.assertFalse(self.mod._own_inference_recent(window_s=0.0))

    def test_the_proactive_loop_filters_before_speaking(self):
        import inspect
        src = inspect.getsource(self.mod._proactive_loop)
        self.assertLess(src.index("_abnormal_reasons(pulse)"),
                        src.index("_drop_self_inflicted_gpu(pulse, reasons)"))
        self.assertLess(src.index("_drop_self_inflicted_gpu(pulse, reasons)"),
                        src.index("_enqueue_speech(message)"))



# A real `nvidia-smi pmon -c 1 -s u` sample from this rig (2026-10-02), trimmed:
# the image column is truncated to 15 characters ("llama-server.ex").
_PMON_SAMPLE = """\
# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command
# Idx           #    C/G      %      %      %      %      %      %    name
    0       4032   C+G      -      -      -      -      -      -    M365Copilot.exe
    0      18860   C+G     16      1      -      1      -      -    chrome.exe
    0      22044   C+G      4      0      -      -      -      -    claude.exe
    0      47536     C     99     71      -      -      -      -    llama-server.ex
    1      43176     C     59      8      -      -      -      -    pythonw.exe
"""


class PulseLiveGpuAlertTests(unittest.TestCase):
    """NEW #10 (live 2026-10-01 19:36:35, owner away): "GPU pinned at 100
    percent, sir. CPU ..., GPU working hard at 100 percent, ... Anything
    further?" The load was the shared local model server (llama-server on the
    3090, busy for another client), the alert came from ONE sample, the line
    said the GPU twice, and its closing question went into the conversation
    history (_note_spoken_question) as if he had been asked."""

    LIVE = {"cpu_pct": 12.0, "ram_pct": 41.0, "gpu_util_pct": 100.0,
            "disk_free_gb": 500.0, "active_apps": 9}

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.mod._last_abnormal_alert.clear()
        self.slept = []

    def _qualify(self, pulse, *, samples=(100.0,), procs=None, own_pid=4242):
        seq = list(samples)
        reasons = self.mod._abnormal_reasons(pulse)
        with mock.patch("builtins.print") as pr:
            out_pulse, out = self.mod._qualify_gpu_reason(
                dict(pulse), reasons,
                sample=lambda: seq.pop(0) if seq else None,
                sleep=self.slept.append,
                busy_procs=lambda: procs, own_pid=own_pid)
        logged = " ".join(str(c.args[0]) for c in pr.call_args_list if c.args)
        return dict(out), logged

    def _one_proactive_pass(self, pulse, *, samples=(100.0,), procs=None):
        """Run ONE _proactive_loop iteration with the GPU boundary faked; the
        loop's own interval sleep ends it. Returns the enqueued line or None."""
        enq = []
        interval = self.mod.PULSE_PROACTIVE_INTERVAL_SECONDS

        def _sleep(secs):
            if secs == interval:
                raise _StopLoop

        seq = list(samples)
        with mock.patch.object(self.mod, "_gather_pulse",
                               return_value=dict(pulse)), \
             mock.patch.object(self.mod, "_own_inference_recent",
                               return_value=False), \
             mock.patch.object(self.mod, "_read_gpu_util_pct",
                               side_effect=lambda: seq.pop(0) if seq else None), \
             mock.patch.object(self.mod, "_gpu_busy_processes",
                               return_value=procs, create=True), \
             mock.patch.object(self.mod, "_enqueue_speech",
                               side_effect=enq.append), \
             mock.patch.object(self.mod.time, "sleep", side_effect=_sleep), \
             mock.patch.object(self.mod.time, "time", return_value=50_000.0), \
             mock.patch("builtins.print"):
            with self.assertRaises(_StopLoop):
                self.mod._proactive_loop()
        return enq[0] if enq else None

    # ── the live line ────────────────────────────────────────────────────
    def test_live_line_names_the_gpu_once_and_asks_nothing(self):
        # Genuine, sustained, foreign load: the alert is still spoken - but
        # once, and as a statement.
        line = self._one_proactive_pass(
            self.LIVE, samples=(99.0,),
            procs=[("fortniteclient-", 9001, 95)])
        self.assertIsNotNone(line, "a genuine sustained GPU load was not reported")
        self.assertTrue(line.startswith("GPU pinned at 100 percent, sir."), line)
        self.assertEqual(line.count("GPU"), 1, line)
        self.assertNotIn("?", line)
        self.assertNotIn("Anything further", line)
        self.assertIn("CPU 12 percent", line)

    def test_live_local_model_server_load_is_not_announced(self):
        line = self._one_proactive_pass(
            self.LIVE, samples=(99.0,),
            procs=[("llama-server.ex", 47536, 99)])     # _PMON_SAMPLE's row
        self.assertIsNone(line, f"announced the local model server: {line}")

    def test_one_high_sample_is_not_announced(self):
        line = self._one_proactive_pass(self.LIVE, samples=(23.0,),
                                        procs=[("fortniteclient-", 9001, 95)])
        self.assertIsNone(line, f"announced a one-sample spike: {line}")

    # ── _qualify_gpu_reason ──────────────────────────────────────────────
    def test_a_spike_is_dropped_and_other_reasons_kept(self):
        pulse = dict(self.LIVE, ram_pct=95.0)
        out, logged = self._qualify(pulse, samples=(40.0,))
        self.assertNotIn("gpu", out)
        self.assertIn("ram", out)
        self.assertEqual(self.slept, [self.mod.GPU_RESAMPLE_GAP_S])
        self.assertIn("not sustained", logged)

    def test_the_local_model_server_alone_is_dropped(self):
        out, logged = self._qualify(self.LIVE,
                                    procs=[("llama-server.ex", 47536, 99)])
        self.assertNotIn("gpu", out)
        self.assertIn("local model server is busy", logged)

    def test_jarvis_own_process_alone_is_dropped(self):
        out, logged = self._qualify(self.LIVE, procs=[("pythonw.exe", 4242, 59)])
        self.assertNotIn("gpu", out)
        self.assertIn("JARVIS's own processing", logged)

    def test_a_foreign_process_keeps_the_alert(self):
        out, _ = self._qualify(self.LIVE, procs=[("llama-server.ex", 1, 60),
                                                 ("blender.exe", 2, 80)])
        self.assertIn("gpu", out)

    def test_unattributable_load_keeps_the_alert(self):
        for procs in (None, []):
            with self.subTest(procs=procs):
                out, _ = self._qualify(self.LIVE, procs=procs)
                self.assertIn("gpu", out)

    def test_no_gpu_reason_costs_nothing(self):
        out, _ = self._qualify({"ram_pct": 95.0})
        self.assertEqual(list(out), ["ram"])
        self.assertEqual(self.slept, [])

    def test_temperature_fallback_is_left_alone(self):
        out, _ = self._qualify({"gpu_temp_c": 90.0})
        self.assertIn("gpu", out)
        self.assertEqual(self.slept, [])

    # ── review repair (2026-10-02): the pinned GPU, and who carries it ──────
    # The branch's own captured sample (_PMON_SAMPLE) kept the alert: chrome
    # at 16 % on the 3090 counted as "someone else's load" next to
    # llama-server at 99 %, and a live idle reading here shows claude.exe at
    # 11 %. Only the PINNED GPU's processes count, and the load is the model
    # server's when it carries most of it.
    _SAMPLE_ROWS = [("chrome.exe", 18860, 16, 0),
                    ("llama-server.ex", 47536, 99, 0),
                    ("pythonw.exe", 43176, 59, 1)]

    def _qualify_pinned(self, rows, pinned, own_pid=4242):
        with mock.patch.object(self.mod, "_read_pinned_gpus",
                               return_value=pinned, create=True):
            return self._qualify(self.LIVE, procs=rows, own_pid=own_pid)

    def test_the_captured_sample_is_the_model_server(self):
        for own in (43176, 4242):
            with self.subTest(own_pid=own):
                out, logged = self._qualify_pinned(self._SAMPLE_ROWS, {0},
                                                   own_pid=own)
                self.assertNotIn("gpu", out, logged)
                self.assertIn("local model server", logged)

    def test_the_model_server_carrying_most_of_it_without_gpu_indices(self):
        out, _ = self._qualify_pinned(self._SAMPLE_ROWS, None)
        self.assertNotIn("gpu", out)

    def test_another_gpus_process_does_not_count(self):
        rows = [("llama-server.ex", 1, 99, 0), ("blender.exe", 2, 80, 1)]
        out, _ = self._qualify_pinned(rows, {0})
        self.assertNotIn("gpu", out)

    def test_a_game_on_the_pinned_gpu_still_alerts(self):
        rows = [("fortniteclient-", 9001, 95, 0),
                ("llama-server.ex", 47536, 12, 0)]
        out, _ = self._qualify_pinned(rows, {0})
        self.assertIn("gpu", out)

    def test_parse_pmon_keeps_the_gpu_index_when_asked(self):
        self.assertEqual(self.mod._parse_pmon(_PMON_SAMPLE, with_gpu=True),
                         self._SAMPLE_ROWS)

    def test_pinned_gpus_from_per_gpu_utilisation(self):
        out = types.SimpleNamespace(stdout="0, 100\n1, 59\n")
        with mock.patch.object(self.mod.shutil, "which",
                               return_value="nvidia-smi"), \
                mock.patch.object(self.mod.subprocess, "run",
                                  return_value=out):
            self.assertEqual(self.mod._read_pinned_gpus(), {0})
        with mock.patch.object(self.mod.shutil, "which", return_value=None):
            self.assertIsNone(self.mod._read_pinned_gpus())

    # ── nvidia-smi pmon ──────────────────────────────────────────────────
    def test_parse_pmon_real_sample(self):
        self.assertEqual(self.mod._parse_pmon(_PMON_SAMPLE),
                         [("chrome.exe", 18860, 16),
                          ("llama-server.ex", 47536, 99),
                          ("pythonw.exe", 43176, 59)])
        self.assertTrue(self.mod._is_local_model_server("llama-server.ex"))
        self.assertTrue(self.mod._is_local_model_server("ollama.exe"))
        self.assertFalse(self.mod._is_local_model_server("chrome.exe"))

    def test_parse_pmon_without_a_header_is_unknown(self):
        self.assertIsNone(self.mod._parse_pmon(""))
        self.assertIsNone(self.mod._parse_pmon("No devices were found"))

    # ── _format_report ───────────────────────────────────────────────────
    def test_no_proactive_line_ends_with_a_question(self):
        cases = [{"cpu_pct": 99.0}, {"ram_pct": 95.0}, {"disk_free_gb": 5.0},
                 {"gpu_util_pct": 99.0}, {"gpu_temp_c": 90.0},
                 {"battery_pct": 9.0, "battery_plugged": False},
                 {"bambu": {"gcode_state": "FAILED"}}, {"credits_dollars": 1.0},
                 {"net_down_kbps": 90_000.0}]
        for pulse in cases:
            for key, lead in self.mod._abnormal_reasons(pulse):
                with self.subTest(key=key):
                    line = self.mod._format_report(pulse, lead=lead,
                                                   lead_key=key, proactive=True)
                    self.assertNotIn("?", line)

    def test_the_lead_metric_is_not_repeated(self):
        pulse = {"cpu_pct": 99.0, "ram_pct": 40.0}
        key, lead = self.mod._abnormal_reasons(pulse)[0]
        line = self.mod._format_report(pulse, lead=lead, lead_key=key,
                                       proactive=True)
        self.assertEqual(line.count("99 percent"), 1, line)
        self.assertIn("Memory 40 percent", line)

    def test_the_asked_for_report_keeps_its_offer(self):
        self.assertTrue(self.mod._format_report(dict(self.LIVE)).endswith(
            "Anything further?"))

    def test_the_loop_qualifies_before_speaking(self):
        import inspect
        src = inspect.getsource(self.mod._proactive_loop)
        drop = src.index("_drop_self_inflicted_gpu(pulse, reasons)")
        qual = src.index("_qualify_gpu_reason(pulse, reasons)")
        self.assertLess(drop, qual)
        self.assertLess(qual, src.index("_enqueue_speech(message)"))
        self.assertIn("proactive=True", src)



# ─── the asked-for pulse at high RAM (live 2026-10-28 15:59:28) ──────────
_GB = 1024 ** 3


def _no_cmdlines(case):
    """The fixture pids are not this machine's processes: never read a real
    command line for one (the 15:59 log named none)."""
    p = mock.patch.object(case.mod, "_python_cmdlines", return_value={})
    p.start()
    case.addCleanup(p.stop)


def _live_procs_1559(own_pid):
    """The 15:59 memory users, grouped totals as measured (working set, GB):
    llama-server 8.0 (1), claude 6.7 (34), chrome 4.5 (27), pythonw 4.3 (4,
    JARVIS's own bobert_companion among them), bztransmit 4.2 (1),
    msedgewebview2 3.0 (53), python 2.3 (3), bambu-studio 1.8 (1). The
    per-pid split inside a group was not logged; it is spread evenly here, and
    JARVIS's share of pythonw (2.6 of the 4.3) is an assumption."""
    rows = [(9001, "llama-server.exe", 8.0 * _GB),
            (9002, "bztransmit.exe", 4.2 * _GB),
            (9003, "bambu-studio.exe", 1.8 * _GB),
            (own_pid, "pythonw.exe", 2.6 * _GB)]
    pid = 10_000

    def spread(name, n, total_gb):
        nonlocal pid
        for _ in range(n):
            pid += 1
            rows.append((pid, name, total_gb / n * _GB))

    spread("claude.exe", 34, 6.7)
    spread("chrome.exe", 27, 4.5)
    spread("pythonw.exe", 3, 1.7)
    spread("msedgewebview2.exe", 53, 3.0)
    spread("python.exe", 3, 2.3)
    return rows


class PulseAskedAtHighRamTests(unittest.TestCase):
    """Live 2026-10-28: 15:59:11 system_monitor said "Sir, memory usage is at
    92 percent. Things may start swapping shortly."; 15:59:28 "Jarvis, why is
    the ram so high?" -> [ACTION: system_pulse] -> LIVE_OLD_LINE: the pulse's
    own RAM_ABNORMAL_PCT (88) was crossed, it still opened "nominal", and it
    never said why. Each test goes through actions["system_pulse"], the
    entry the live turn ran, serving the pulse from the HUD cache as live."""

    LIVE_QUESTION = "Jarvis, why is the ram so high?"
    LIVE_PULSE = {"cpu_pct": 38.0, "cpu_temp_c": 60.0, "ram_pct": 92.0,
                  "gpu_util_pct": 8.0, "disk_free_gb": 500.0,
                  "active_apps": 12}
    LIVE_OLD_LINE = ("All systems nominal, sir. CPU 38 percent at 140 degrees Fahrenheit, "
                     "memory 92 percent, GPU running at 8 percent, 12 windows "
                     "open.")
    LIVE_USERS = ("The biggest memory users are my local brain model at 8 "
                  "gigabytes, Claude at 6.5 and Chrome at 4.5.")

    # What the per-process GPU reading (nvidia-smi pmon) returns on an
    # asked-for pulse: None = unavailable. OURS = only the local model server.
    OURS = [("llama-server.exe", 4242, 90, 0)]
    GAME = [("fortniteclient-win64-shipping.exe", 9001, 95, 0)]

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.reads = 0
        self.gpu_rows = None
        _no_cmdlines(self)

    def _ask(self, pulse, said="", procs=None, arg=""):
        rows = _live_procs_1559(os.getpid()) if procs is None else procs

        def _read():
            self.reads += 1
            return list(rows)

        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = {"pulse": dict(pulse), "ts": time.time()}
        with mock.patch.object(self.mod, "_turn_words", return_value=said), \
             mock.patch.object(self.mod, "_read_process_memory",
                               side_effect=_read), \
             mock.patch.object(self.mod, "_gpu_busy_processes",
                               side_effect=lambda: self.gpu_rows),              mock.patch.object(self.mod, "_gather_pulse",
                               side_effect=AssertionError("cache is fresh")):
            return self.actions["system_pulse"](arg)

    def test_the_live_old_line_was_the_nominal_one(self):
        # The fixture IS the live reading: rendered the old way it is the
        # line he heard (the plain _format_report the action used to return).
        self.assertTrue(self.mod._format_report(dict(self.LIVE_PULSE))
                        .startswith(self.LIVE_OLD_LINE))

    def test_the_live_question_opens_with_memory_and_says_why(self):
        out = self._ask(self.LIVE_PULSE, self.LIVE_QUESTION)
        self.assertNotIn("nominal", out)
        self.assertEqual(
            out,
            "Memory at 92 percent, sir — getting tight. " + self.LIVE_USERS +
            " CPU 38 percent at 140 degrees Fahrenheit, GPU running at 8 percent, 12 "
            "windows open. Anything further?")
        self.assertEqual(out.count("92 percent"), 1)

    def test_a_plain_status_report_at_92_percent_still_says_why(self):
        # The default: whenever the pulse reports high RAM it names the users,
        # whatever words picked system_pulse.
        out = self._ask(self.LIVE_PULSE, "status report")
        self.assertTrue(out.startswith("Memory at 92 percent, sir"), out)
        self.assertIn(self.LIVE_USERS, out)

    def test_outside_a_turn_the_reading_still_leads(self):
        out = self._ask(self.LIVE_PULSE, "")
        self.assertFalse(out.startswith("All systems nominal"), out)
        self.assertIn("my local brain model at 8 gigabytes", out)

    def test_a_normal_pulse_is_still_nominal_and_reads_no_processes(self):
        out = self._ask({"cpu_pct": 12.0, "ram_pct": 41.0,
                         "gpu_util_pct": 8.0, "active_apps": 9}, "status report")
        self.assertTrue(out.startswith("All systems nominal, sir."), out)
        self.assertNotIn("memory user", out)
        self.assertEqual(self.reads, 0)

    def test_what_is_using_my_memory_below_the_threshold(self):
        # v3.0.7: asked about memory, the memory reading leads even under
        # RAM_ABNORMAL_PCT, and the users follow it (not "nominal" first).
        out = self._ask(dict(self.LIVE_PULSE, ram_pct=80.0),
                        "what's using all my memory")
        self.assertEqual(
            out, "Memory at 80 percent, sir. " + self.LIVE_USERS + " CPU 38 "
                 "percent at 140 degrees Fahrenheit, GPU running at 8 percent, 12 windows "
                 "open. Anything further?")

    def test_memory_answer_flag_off_is_the_306_order(self):
        with mock.patch("core.config.SYSTEM_PULSE_MEMORY_ANSWER", False,
                        create=True):
            out = self._ask(dict(self.LIVE_PULSE, ram_pct=80.0),
                            "what's using all my memory")
        self.assertTrue(out.startswith("All systems nominal, sir."), out)
        self.assertIn("memory 80 percent, GPU running at 8 percent, 12 windows "
                      "open. " + self.LIVE_USERS + " Anything further?", out)

    def test_the_action_argument_counts_as_asking(self):
        out = self._ask(dict(self.LIVE_PULSE, ram_pct=70.0), "", arg="memory")
        self.assertIn(self.LIVE_USERS, out)

    def test_high_cpu_asked_for_opens_with_the_cpu(self):
        out = self._ask({"cpu_pct": 97.0, "ram_pct": 50.0, "active_apps": 3},
                        "how are the systems")
        self.assertTrue(out.startswith("Slight problem, sir — CPU at 97 "
                                       "percent."), out)
        self.assertEqual(out.count("97 percent"), 1)
        self.assertTrue(out.endswith("Anything further?"))

    def test_asked_about_memory_the_memory_leads_over_the_cpu(self):
        out = self._ask(dict(self.LIVE_PULSE, cpu_pct=97.0),
                        self.LIVE_QUESTION)
        self.assertTrue(out.startswith("Memory at 92 percent, sir"), out)
        self.assertIn("CPU 97 percent", out)

    def test_not_asked_the_cpu_leads_and_the_users_follow_the_readings(self):
        out = self._ask(dict(self.LIVE_PULSE, cpu_pct=97.0), "status report")
        self.assertTrue(out.startswith("Slight problem, sir — CPU at 97"), out)
        self.assertIn("Memory 92 percent, GPU running at 8 percent, 12 windows "
                      "open. " + self.LIVE_USERS, out)

    def test_low_credits_alone_lead_the_asked_for_pulse(self):
        out = self._ask({"cpu_pct": 10.0, "ram_pct": 30.0,
                         "credits_dollars": 3.0}, "status report")
        self.assertTrue(out.startswith("Heads up, sir — Anthropic credit "
                                       "balance is at only $3.00."), out)
        self.assertEqual(out.count("$3.00"), 1)
        self.assertNotIn("nominal", out)

    def test_a_pc_reading_leads_before_news(self):
        out = self._ask(dict(self.LIVE_PULSE, credits_dollars=3.0),
                        "status report")
        self.assertTrue(out.startswith("Memory at 92 percent"), out)
        self.assertIn("$3.00", out)

    def test_no_abnormal_asked_for_pulse_opens_nominal(self):
        # Goal 1 across every reason _abnormal_reasons knows, except 'gpu'
        # (test_asked_for_pulse_never_leads_with_gpu_pinned).
        cases = [{"cpu_pct": 99.0}, {"ram_pct": 95.0}, {"disk_free_gb": 5.0},
                 {"battery_pct": 9.0, "battery_plugged": False},
                 {"bambu": {"gcode_state": "FAILED"}}, {"credits_dollars": 1.0},
                 {"net_down_kbps": 90_000.0}]
        for pulse in cases:
            with self.subTest(pulse=pulse):
                out = self._ask(pulse, "status report")
                self.assertNotIn("nominal", out)
                self.assertTrue(out.endswith("Anything further?"), out)

    def test_asked_for_pulse_never_leads_with_gpu_pinned(self):
        # 09-29/10-02: "GPU pinned at 99 percent" was JARVIS's own model
        # answering the very turn. An asked-for pulse keeps the 3.0.4 body
        # wording and never opens with the gpu reason, nor puts it ahead of
        # the memory answer.
        for pulse, said in (
                (dict(cpu_pct=22.0, ram_pct=71.0, gpu_util_pct=99.0,
                      cpu_temp_c=55.0, disk_free_gb=300.0, active_apps=9),
                 "Jarvis how is the system"),
                (dict(cpu_pct=22.0, ram_pct=80.0, gpu_util_pct=99.0,
                      cpu_temp_c=55.0, disk_free_gb=300.0, active_apps=9),
                 "why is my ram so high"),
                (dict(cpu_pct=22.0, ram_pct=71.0, gpu_temp_c=90.0,
                      disk_free_gb=300.0, active_apps=9), "status report")):
            with self.subTest(pulse=pulse, said=said):
                # v3.0.6: the premise (his own model is busy) is now checked,
                # and the reading is said as his own instead of unexplained.
                # Review F4: only when the per-process reading agrees.
                self.gpu_rows = self.OURS
                with mock.patch.object(self.mod, "_own_inference_recent",
                                       return_value=True):
                    out = self._ask(pulse, said)
                self.assertNotIn("GPU pinned", out)
                self.assertNotIn("rather hot", out)
                self.assertTrue(out.startswith("All systems nominal, sir.")
                                or out.startswith("Memory at"), out)
                if "gpu_util_pct" in pulse:
                    self.assertIn("The GPU's busy at 99 percent - that's me "
                                  "thinking.", out)
                    self.assertNotIn("working hard", out)
                else:
                    self.assertIn("that's me thinking", out)
                self.assertTrue(out.endswith("Anything further?"), out)

    # ── v3.0.6: the GPU on an asked-for pulse (live 2026-10-28 17:54:26) ──
    LIVE_1754_QUESTION = "Jarvis, how's the computer doing?"
    LIVE_1754_PULSE = {"cpu_pct": 28.0, "cpu_temp_c": 65.0, "ram_pct": 73.0,
                       "gpu_util_pct": 97.0, "disk_free_gb": 500.0,
                       "active_apps": 8}
    LIVE_1754_OLD = ("All systems nominal, sir. CPU 28 percent at 149 degrees Fahrenheit, "
                     "memory 73 percent, GPU working hard at 97 percent, 8 "
                     "windows open.")

    def _ask_own(self, own, pulse=None, said=None):
        if own:
            self.gpu_rows = self.OURS
        with mock.patch.object(self.mod, "_own_inference_recent",
                               return_value=own):
            return self._ask(pulse or self.LIVE_1754_PULSE,
                             self.LIVE_1754_QUESTION if said is None else said)

    def test_live_1754_old_line_is_the_fixture(self):
        self.assertTrue(self.mod._format_report(dict(self.LIVE_1754_PULSE))
                        .startswith(self.LIVE_1754_OLD))

    def test_own_inference_gpu_is_me_thinking(self):
        out = self._ask_own(True)
        self.assertEqual(
            out, "All systems nominal, sir. CPU 28 percent at 149 degrees Fahrenheit, "
                 "memory 73 percent, 8 windows open. The GPU's busy at 97 "
                 "percent - that's me thinking. Anything further?")
        self.assertEqual(out.count("97 percent"), 1)

    def test_review_f4_a_game_on_the_gpu_is_not_me_thinking(self):
        # The local brain's POST ended moments ago, so recency is True on the
        # voice turn - but pmon shows Fortnite on the card. No cause is
        # claimed (the 3.0.5/3.0.6 exception lead, not "that's me thinking").
        for rows, label in ((self.GAME, "game"),
                            (self.GAME + self.OURS, "game + model"),
                            (None, "no reading"), ([], "nobody busy")):
            with self.subTest(rows=label):
                self.gpu_rows = rows
                with mock.patch.object(self.mod, "_own_inference_recent",
                                       return_value=True):
                    out = self._ask(self.LIVE_1754_PULSE,
                                    self.LIVE_1754_QUESTION)
                self.assertNotIn("me thinking", out)
                self.assertTrue(out.startswith(
                    "All nominal apart from the GPU, sir: it's working hard "
                    "at 97 percent."), out)

    def test_review_f4_own_pid_alone_counts_as_ours(self):
        import os as _os
        self.gpu_rows = [("python.exe", _os.getpid(), 80, 0)]
        with mock.patch.object(self.mod, "_own_inference_recent",
                               return_value=True):
            out = self._ask(self.LIVE_1754_PULSE, self.LIVE_1754_QUESTION)
        self.assertIn("that's me thinking", out)

    def test_review_f4_model_server_busy_but_not_recent_is_not_mine(self):
        # Another client of the shared model server (10-01): not JARVIS.
        self.gpu_rows = self.OURS
        with mock.patch.object(self.mod, "_own_inference_recent",
                               return_value=False):
            out = self._ask(self.LIVE_1754_PULSE, self.LIVE_1754_QUESTION)
        self.assertNotIn("me thinking", out)

    def test_someone_elses_gpu_is_not_nominal(self):
        out = self._ask_own(False)
        self.assertEqual(
            out, "All nominal apart from the GPU, sir: it's working hard at 97 "
                 "percent. CPU 28 percent at 149 degrees Fahrenheit, memory 73 percent, 8 "
                 "windows open. Anything further?")
        self.assertNotIn("All systems nominal", out)
        self.assertNotIn("pinned", out)

    def test_another_abnormal_reading_still_leads_over_the_gpu(self):
        out = self._ask_own(False, dict(self.LIVE_1754_PULSE, cpu_pct=97.0),
                            "status report")
        self.assertTrue(out.startswith("Slight problem, sir — CPU at 97"), out)
        self.assertIn("GPU working hard at 97 percent", out)

    def test_flag_off_is_the_305_wording(self):
        with mock.patch("core.config.SYSTEM_PULSE_GPU_EXPLAINED", False,
                        create=True):
            for own in (True, False):
                with self.subTest(own=own):
                    self.assertTrue(self._ask_own(own).startswith(
                        self.LIVE_1754_OLD))

    def test_a_quiet_gpu_is_unchanged(self):
        out = self._ask_own(True, dict(self.LIVE_1754_PULSE, gpu_util_pct=56.0))
        self.assertIn("GPU running at 56 percent", out)
        self.assertNotIn("me thinking", out)

    def test_the_proactive_line_is_unchanged_and_reads_no_processes(self):
        key, lead = self.mod._abnormal_reasons(self.LIVE_PULSE)[0]
        with mock.patch.object(self.mod, "_read_process_memory",
                               side_effect=AssertionError("proactive read")):
            line = self.mod._format_report(dict(self.LIVE_PULSE), lead=lead,
                                           lead_key=key, proactive=True)
        self.assertEqual(line, "Memory at 92 percent, sir — getting tight. "
                               "CPU 38 percent at 140 degrees Fahrenheit, GPU running at 8 "
                               "percent, 12 windows open.")


class PulseWhyIsRamHighTests(unittest.TestCase):
    """v3.0.7 G1/G1b. Live 2026-10-28 18:53 "Why is the RAM so high?" at 82 %
    (under RAM_ABNORMAL_PCT 88) -> [ACTION: system_pulse] opened with the
    all-nominal line, left the GPU load (the local model answering this very
    turn) unexplained, and put any memory users at the very end. Driven
    through actions["system_pulse"] (the LLM route) and memory_answer (the
    pre-LLM fast path, core/fast_paths.py). Readings are neutral fixtures at
    the live percentages."""

    QUESTION = "Why is the RAM so high?"
    PULSE = {"cpu_pct": 51.0, "cpu_temp_c": 61.0, "ram_pct": 82.0,
             "gpu_util_pct": 100.0, "disk_free_gb": 500.0, "active_apps": 8}
    # The plain report (the 3.0.5 shape) for PULSE.
    LIVE_OLD = ("All systems nominal, sir. CPU 51 percent at 142 degrees Fahrenheit, "
                "memory 82 percent, GPU working hard at 100 percent, 8 windows "
                "open.")
    USERS = ("The biggest memory users are my local brain model at 8 "
             "gigabytes, Claude at 6.5 and Chrome at 4.5.")
    MINE = "The GPU's busy at 100 percent - that's me thinking."
    OURS = [("llama-server.exe", 4242, 90, 0)]
    GAME = [("fortniteclient-win64-shipping.exe", 9001, 95, 0)]

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.gpu_rows = self.OURS
        self.own = True
        self.rows = _live_procs_1559(os.getpid())
        _no_cmdlines(self)

    def _patches(self, said):
        with self.mod._pulse_cache_lock:
            self.mod._pulse_cache = {"pulse": dict(self.PULSE),
                                     "ts": time.time()}
        return (
            mock.patch.object(self.mod, "_turn_words", return_value=said),
            mock.patch.object(self.mod, "_read_process_memory",
                              side_effect=lambda: list(self.rows)),
            mock.patch.object(self.mod, "_gpu_busy_processes",
                              side_effect=lambda: self.gpu_rows),
            mock.patch.object(self.mod, "_own_inference_recent",
                              side_effect=lambda *a: self.own),
            mock.patch.object(self.mod, "_gather_pulse",
                              side_effect=AssertionError("cache is fresh")))

    def _run(self, fn, said):
        p = self._patches(said)
        with p[0], p[1], p[2], p[3], p[4]:
            return fn()

    def _action(self, said=QUESTION, arg=""):
        return self._run(lambda: self.actions["system_pulse"](arg), said)

    def _answer(self, said=QUESTION):
        return self._run(lambda: self.mod.memory_answer(said), "")

    def test_fixture_is_the_live_old_line(self):
        self.assertTrue(self.mod._format_report(dict(self.PULSE))
                        .startswith(self.LIVE_OLD))

    def test_llm_route_says_the_number_then_the_users_then_me_thinking(self):
        out = self._action()
        self.assertEqual(
            out, "Memory at 82 percent, sir. " + self.USERS + " CPU 51 percent "
                 "at 142 degrees Fahrenheit, 8 windows open. " + self.MINE +
                 " Anything further?")
        self.assertNotIn("nominal", out)
        self.assertNotIn("working hard", out)

    def test_fast_path_answer_is_short_and_plain(self):
        self.assertEqual(self._answer(),
                         "Memory at 82 percent, sir. " + self.USERS + " " +
                         self.MINE)

    def test_fast_path_over_the_mark_says_getting_tight(self):
        self.PULSE = dict(self.PULSE, ram_pct=93.0)
        out = self._answer()
        self.assertTrue(out.startswith(
            "Memory at 93 percent, sir — getting tight. " + self.USERS), out)

    def test_someone_elses_gpu_is_left_out_of_the_memory_answer(self):
        for rows, own, label in ((self.GAME, True, "game"),
                                 (self.GAME + self.OURS, True, "game + model"),
                                 (None, True, "no reading"),
                                 (self.OURS, False, "not recent")):
            with self.subTest(label):
                self.gpu_rows, self.own = rows, own
                out = self._answer()
                self.assertEqual(out, "Memory at 82 percent, sir. " +
                                 self.USERS)

    def test_a_quiet_gpu_is_not_mentioned(self):
        self.PULSE = dict(self.PULSE, gpu_util_pct=40.0)
        self.assertNotIn("GPU", self._answer())

    def test_no_big_user_is_said_honestly(self):
        self.rows = [(9001, "chrome.exe", 0.4 * _GB)]
        self.assertEqual(self._answer(), "Memory at 82 percent, sir. " +
                         self.mod._MEM_USERS_NONE + " " + self.MINE)

    def test_no_reading_is_no_answer(self):
        self.PULSE = dict(self.PULSE, ram_pct=0.0)
        self.assertEqual(self._answer(), "")

    def test_memory_answer_flag_off_is_no_answer(self):
        with mock.patch("core.config.SYSTEM_PULSE_MEMORY_ANSWER", False,
                        create=True):
            self.assertEqual(self._answer(), "")
            self.assertTrue(self._action().startswith(self.LIVE_OLD[:26]))

    def test_gpu_flag_off_drops_me_thinking(self):
        with mock.patch("core.config.SYSTEM_PULSE_GPU_EXPLAINED", False,
                        create=True):
            self.assertEqual(self._answer(), "Memory at 82 percent, sir. " +
                             self.USERS)

    def test_hows_the_computer_doing_is_unchanged(self):
        # The 3.0.6 asked-for pulse: nominal, GPU said as mine, no users.
        out = self._action("Jarvis, how's the computer doing?")
        self.assertEqual(
            out, "All systems nominal, sir. CPU 51 percent at 142 degrees Fahrenheit, "
                 "memory 82 percent, 8 windows open. " + self.MINE +
                 " Anything further?")


class PulseMemoryWordOverridesLeadTests(PulseWhyIsRamHighTests):
    """v3.0.7 review: a memory word in the turn must not hide an abnormal
    CPU/disk/battery reading, and a video-memory question is not a system-RAM
    one. Driven through actions["system_pulse"] (the LLM route) with the
    inherited fixtures."""

    CPU_PULSE = {"cpu_pct": 97.0, "ram_pct": 60.0, "gpu_util_pct": 40.0,
                 "disk_free_gb": 500.0, "active_apps": 8}

    def _with(self, pulse, said, flag=True):
        self.PULSE = pulse
        self.rows = [(9001, "chrome.exe", 3 * 1024 ** 3)]
        with mock.patch("core.config.SYSTEM_PULSE_MEMORY_ANSWER", flag,
                        create=True):
            return self._action(said)

    def test_cpu_alert_still_leads_a_memory_leak_question(self):
        out = self._with(self.CPU_PULSE,
                         "why is the CPU so high, is it a memory leak?")
        self.assertTrue(out.startswith(
            "Slight problem, sir — CPU at 97 percent. Memory at 60 "
            "percent, sir. The biggest memory user is Chrome"), out)
        # The CPU and memory readings are each said once.
        self.assertEqual(out.count("CPU"), 1, out)
        self.assertNotIn("memory 60 percent", out)

    def test_flag_off_cpu_alert_still_leads(self):
        out = self._with(self.CPU_PULSE,
                         "why is the CPU so high, is it a memory leak?",
                         flag=False)
        self.assertTrue(out.startswith(
            "Slight problem, sir — CPU at 97 percent."), out)

    def test_disk_alert_leads_a_ram_question(self):
        pulse = dict(self.CPU_PULSE, cpu_pct=30.0, disk_free_gb=8.0)
        out = self._with(pulse, "why is the ram so high")
        self.assertTrue(out.startswith(
            "I'm afraid the C drive is down to 8 gigs free. Memory at 60 "
            "percent, sir."), out)

    def test_no_other_alert_the_memory_line_still_leads(self):
        pulse = dict(self.CPU_PULSE, cpu_pct=30.0)
        out = self._with(pulse, "why is the ram so high")
        self.assertTrue(out.startswith(
            "Memory at 60 percent, sir. The biggest memory user is Chrome"),
            out)

    def test_video_memory_question_is_not_a_system_ram_answer(self):
        pulse = dict(self.CPU_PULSE, cpu_pct=30.0)
        for said in ("why is my gpu memory so high", "how full is my vram",
                     "is the memory on my graphics card full"):
            out = self._with(pulse, said)
            self.assertFalse(out.startswith("Memory at 60"), (said, out))
            self.assertNotIn("biggest memory user", out, said)
        # Video memory beside a plain RAM word still asks about RAM.
        out = self._with(pulse, "is it my ram or my gpu memory")
        self.assertTrue(out.startswith("Memory at 60 percent, sir."), out)

    def test_asks_about_memory_video_memory(self):
        for said in ("why is my gpu memory so high", "vram usage",
                     "what is using my video ram"):
            self.assertFalse(self.mod._asks_about_memory(said), said)
        with mock.patch("core.config.SYSTEM_PULSE_MEMORY_ANSWER", False,
                        create=True):
            self.assertTrue(self.mod._asks_about_memory(
                "why is my gpu memory so high"))
        self.assertTrue(self.mod._asks_about_memory("what is eating my ram"))


class PulseMemoryUsersTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        _no_cmdlines(self)

    def test_live_users_grouped_by_app_biggest_first(self):
        users = self.mod._memory_users(_live_procs_1559(4242), own_pid=4242,
                                       top=8)
        names = [u[0] for u in users]
        self.assertEqual(names[:3], ["my local brain model", "Claude",
                                     "Chrome"])
        got = dict(users)
        self.assertAlmostEqual(got["Claude"], 6.7, places=6)
        self.assertAlmostEqual(got["Backblaze"], 4.2, places=6)
        self.assertAlmostEqual(got["Edge web views"], 3.0, places=6)
        self.assertAlmostEqual(got["my own process"], 2.6, places=6)
        # The other pythonw processes and python.exe are one "Python".
        self.assertAlmostEqual(got["Python"], 1.7 + 2.3, places=6)
        self.assertAlmostEqual(got["Bambu Studio"], 1.8, places=6)
        self.assertEqual(len(self.mod._memory_users(
            _live_procs_1559(4242), own_pid=4242)), 3)

    def test_symptoms_small_apps_and_garbage_are_left_out(self):
        rows = [(1, "Memory Compression", 6 * _GB), (0, "", 9 * _GB),
                (4, "System", 2 * _GB), (5, "tiny.exe", 0.4 * _GB),
                (6, "SomeTool.exe", 2 * _GB), (7, "weird", "x"), ("bad",),
                None, (8, "notepad++.exe", 1.5 * _GB)]
        self.assertEqual(self.mod._memory_users(rows, own_pid=99),
                         [("SomeTool", 2.0), ("Notepad++", 1.5)])

    def test_never_raises(self):
        self.assertEqual(self.mod._memory_users(object(), own_pid=1), [])
        with mock.patch.object(self.mod, "_read_process_memory",
                               side_effect=RuntimeError("boom")):
            self.assertEqual(self.mod._memory_users(), [])

    def test_spoken_sizes(self):
        cases = {8.0: "8", 6.7: "6.5", 4.5: "4.5", 4.2: "4", 9.8: "10",
                 12.4: "12", 1.1: "1"}
        for gb, want in cases.items():
            with self.subTest(gb=gb):
                self.assertEqual(self.mod._speak_gb(gb), want)

    def test_sentences(self):
        s = self.mod._memory_users_sentence
        self.assertEqual(s([]), "")
        self.assertEqual(s([("Chrome", 1.1)]),
                         "The biggest memory user is Chrome at 1 gigabyte.")
        self.assertEqual(s([("Chrome", 5.0), ("Claude", 3.0)]),
                         "The biggest memory users are Chrome at 5 gigabytes "
                         "and Claude at 3.")

    def test_psutil_path_skips_unreadable_processes(self):
        mod = self.mod
        mi = types.SimpleNamespace(rss=3 * _GB)
        good = types.SimpleNamespace(pid=11, info={"name": "chrome.exe",
                                                    "memory_info": mi})
        denied = types.SimpleNamespace(pid=12, info={"name": "svchost.exe",
                                                      "memory_info": None})

        class _Gone:
            pid = 13

            @property
            def info(self):
                raise mod.psutil.NoSuchProcess(13)

        with mock.patch.object(mod.psutil, "process_iter",
                               return_value=[good, denied, _Gone()]):
            self.assertEqual(mod._psutil_process_memory(),
                             [(11, "chrome.exe", 3 * _GB)])
        with mock.patch.object(mod.psutil, "process_iter",
                               side_effect=RuntimeError("boom")):
            self.assertEqual(mod._psutil_process_memory(), [])
        with mock.patch.object(mod, "_HAS_PSUTIL", False):
            self.assertEqual(mod._psutil_process_memory(), [])

    def test_falls_back_to_psutil_without_the_nt_table(self):
        rows = [(1, "chrome.exe", _GB)]
        with mock.patch.object(self.mod, "_nt_process_memory",
                               return_value=None), \
             mock.patch.object(self.mod, "_psutil_process_memory",
                               return_value=rows):
            self.assertEqual(self.mod._read_process_memory(), rows)

    @unittest.skipUnless(sys.platform == "win32", "NT process table")
    def test_nt_table_matches_psutil_for_this_process(self):
        import psutil
        rows = self.mod._nt_process_memory()
        self.assertTrue(rows)
        mine = [r for r in rows if r[0] == os.getpid()]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0][1].lower(),
                         psutil.Process().name().lower())
        rss = psutil.Process().memory_info().rss
        self.assertLess(abs(mine[0][2] - rss), max(32 * 1024 * 1024, rss // 5))

    def test_nt_table_off_windows_is_none(self):
        with mock.patch.object(self.mod.sys, "platform", "linux"):
            self.assertIsNone(self.mod._nt_process_memory())

    def test_turn_words_reads_the_monolith_and_never_raises(self):
        fake = types.ModuleType("fake_main")
        fake._turn_user_text = lambda: "  why is the ram so high?  "
        with mock.patch.dict(sys.modules, {"__main__": fake}):
            self.assertEqual(self.mod._turn_words(), "why is the ram so high?")
        broken = types.ModuleType("broken_main")
        with mock.patch.dict(sys.modules, {"__main__": broken,
                                           "bobert_companion": broken}):
            self.assertEqual(self.mod._turn_words(), "")

    def test_asks_about_memory(self):
        for said in ("Jarvis, why is the ram so high?",
                     "what's using all my memory", "RAM usage?"):
            self.assertTrue(self.mod._asks_about_memory(said), said)
        for said in ("status report", "how's the gram of salt", "", None):
            self.assertFalse(self.mod._asks_about_memory(said), said)


class PulsePythonLabelTests(unittest.TestCase):
    """Live 2026-11-16: a memory line said "Python at 28 GB", which names
    nothing he can act on. ovh-f's half of the naming (merged into ovh-g's
    one _python_role in v3.0.26 integration): a script of JARVIS's own folder
    or packages that has no role name is "my <name>". The command lines are
    injected (no real process is read)."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        root = self.mod._PROJECT_DIR
        self.cmd = {
            501: ["pythonw.exe", os.path.join(root, "tools", "demo_helper.py")],
            502: ["python.exe", "-m", "skills.demo_server", "--port", "1"],
            503: ["python.exe", os.path.join(os.path.dirname(root) or root,
                                             "elsewhere", "photo_sorter.py")],
            504: [],                                   # access denied / gone
            505: ["python.exe", "-c", "print(1)"],
        }

    def test_labels(self):
        lab = self.mod._python_role
        self.assertEqual(lab(self.cmd[501]), "my demo helper")
        self.assertEqual(lab(self.cmd[502]), "my demo server")
        self.assertEqual(lab(self.cmd[503]),
                         "the Python script photo sorter")
        self.assertEqual(lab(self.cmd[504]), "")
        self.assertEqual(lab(self.cmd[505]), "")
        self.assertEqual(lab(["python.exe", "-m", "json.tool"]),
                         "the Python script tool")

    def test_users_name_the_script_not_python(self):
        rows = [(501, "pythonw.exe", 28 * _GB), (503, "python.exe", 3 * _GB),
                (504, "python.exe", 1.5 * _GB), (9, "chrome.exe", 2 * _GB),
                (77, "pythonw.exe", 4 * _GB)]
        users = self.mod._memory_users(rows, own_pid=77, top=8,
                                       cmdlines=self.cmd)
        self.assertEqual(users, [("my demo helper", 28.0),
                                 ("my own process", 4.0),
                                 ("the Python script photo sorter", 3.0),
                                 ("Chrome", 2.0), ("Python", 1.5)])

    def test_command_lines_read_are_capped_biggest_first(self):
        rows = [(1000 + i, "python.exe", (1 + i) * _GB) for i in range(40)]
        with mock.patch.object(self.mod.psutil, "Process") as proc:
            proc.return_value.cmdline.return_value = ["python.exe", "x.py"]
            got = self.mod._python_cmdlines(rows)
        self.assertEqual(proc.call_count, self.mod.MEM_PY_CMDLINE_MAX)
        self.assertEqual(min(got), 1040 - self.mod.MEM_PY_CMDLINE_MAX)

    def test_real_reader_never_raises(self):
        # psutil's own error for a pid that does not exist.
        with mock.patch.object(self.mod.psutil, "Process",
                               side_effect=RuntimeError("no such process")):
            self.assertEqual(
                self.mod._python_cmdlines([(424242, "python.exe", _GB)]), {})


class PulseFreeMemoryTests(unittest.TestCase):
    """free_memory (2026-11-17): live 2026-11-16 12:11:36 "try to clear the
    ram" had no action, and the model's reply blamed missing permissions.
    The answer is read-only and honest; the end-to-end routes are in
    tests/monolith/test_monolith_free_memory.py."""

    PULSE = {"ram_pct": 92.0, "cpu_pct": 20.0, "gpu_util_pct": 10.0}

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        _no_cmdlines(self)

    def _answer(self, rows):
        return self.mod.free_memory_answer(pulse=dict(self.PULSE), procs=rows,
                                           own_pid=77)

    def test_registered_and_read_only(self):
        self.assertIn("free_memory", self.actions)
        with mock.patch.object(self.mod, "_current_pulse",
                               return_value=dict(self.PULSE)), \
                mock.patch.object(self.mod, "_read_process_memory",
                                  return_value=[(9, "chrome.exe", 5 * _GB)]), \
                mock.patch.object(self.mod, "_turn_words", return_value=""):
            out = self.actions["free_memory"]("")
        self.assertTrue(out.startswith("Memory at 92 percent, sir"), out)
        self.assertIn("Say 'close Chrome' and I'll close it.", out)

    def test_offers_the_biggest_app_he_can_close(self):
        out = self._answer([(1, "llama-server.exe", 9 * _GB),
                            (77, "pythonw.exe", 6 * _GB),
                            (2, "claude.exe", 4 * _GB),
                            (3, "chrome.exe", 2 * _GB)])
        self.assertIn("The biggest memory users are my local brain model at 9 "
                      "gigabytes, my own process at 6 and Claude at 4.", out)
        self.assertIn("Say 'close Claude' and I'll close it.", out)
        self.assertIn("Unloading my brain model would only make my next "
                      "answer slower.", out)

    def test_nothing_of_his_to_close(self):
        out = self._answer([(1, "llama-server.exe", 9 * _GB),
                            (2, "dwm.exe", 2 * _GB)])
        self.assertNotIn("Say 'close", out)
        self.assertIn(self.mod.FREE_MEMORY_CANT, out)

    def test_only_a_name_the_close_would_find_is_offered(self):
        # A service host summed over its instances and VS Code (its windows
        # say "Visual Studio Code") are bigger than Discord: Discord, the one
        # named user a "close" would find, is the offer.
        out = self._answer([(1, "svchost.exe", 6 * _GB),
                            (2, "code.exe", 5 * _GB),
                            (4, "Discord.exe", 1 * _GB)])
        self.assertIn("Svchost at 6 gigabytes, VS Code at 5 and Discord at 1",
                      out)
        self.assertIn("Say 'close Discord' and I'll close it.", out)
        for name in ("Svchost", "VS Code"):
            self.assertNotIn(f"close {name}'", out)

    def test_no_offer_beyond_the_users_he_was_told(self):
        out = self._answer([(1, "svchost.exe", 6 * _GB),
                            (2, "code.exe", 5 * _GB),
                            (3, "python.exe", 4 * _GB),
                            (4, "chrome.exe", 1 * _GB)])
        self.assertNotIn("Say 'close", out)

    def test_no_reading_or_no_users_is_still_an_answer(self):
        out = self.mod.free_memory_answer(pulse={}, procs=[], own_pid=1)
        self.assertEqual(out, "No one app is holding much of it just now. "
                         + self.mod.FREE_MEMORY_CANT)

    def test_never_a_failure_marker_or_permissions(self):
        from core.failure_markers import FAILURE_MARKERS
        for rows in ([], [(3, "chrome.exe", 3 * _GB)],
                     [(1, "llama-server.exe", 9 * _GB)]):
            out = self._answer(rows).lower()
            with self.subTest(out=out):
                self.assertFalse([m for m in FAILURE_MARKERS if m in out])
                self.assertNotIn("permission", out)

    def test_never_raises(self):
        with mock.patch.object(self.mod, "_memory_users",
                               side_effect=RuntimeError("boom")):
            self.assertEqual(self._answer([]), self.mod.FREE_MEMORY_CANT)

class PythonProcessNamesTests(unittest.TestCase):
    """v3.0.26 (reliability-08): the 11-16/17 RAM alerts said "Python at 12 /
    17 / 18 / 22 / 28 GB" - every python.exe but JARVIS's own summed into one
    figure, no pid logged. A Python process is named by what it runs; the
    top pids go in the log. Synthetic pids and scripts throughout."""

    OWN = 4242

    def setUp(self):
        self.mod, _ = load_skill_isolated("system_pulse")

    def _rows(self):
        return [(self.OWN, "pythonw.exe", 2.6 * _GB),
                (501, "pythonw.exe", 22.0 * _GB),     # the clone voice server
                (502, "pythonw.exe", 1.2 * _GB),      # the HUD
                (503, "python.exe", 2.0 * _GB),       # the test runner
                (504, "python.exe", 3.0 * _GB),       # someone else's script
                (505, "python.exe", 1.5 * _GB),       # -c code
                (506, "python.exe", 1.1 * _GB),       # unreadable cmdline
                (600, "chrome.exe", 4.5 * _GB)]

    def _cmdlines(self):
        return {
            501: ["C:/venv/Scripts/pythonw.exe", "-u",
                  "C:/somewhere/clone_tts_server.py", "--ref", "r.wav",
                  "--port", "8767"],
            502: ["pythonw.exe", "C:/JARVIS/hud/jarvis_unified_hud.py",
                  "--parent-pid", "4242"],
            503: ["python.exe", "tools/run_tests.py", "test_x"],
            504: ["python.exe", "-X", "utf8", "D:/stuff/approve_server.py",
                  "--token", "SECRET-TOKEN-123"],
            505: ["python.exe", "-c", "print(1)"],
        }

    def test_python_processes_are_named_by_what_they_run(self):
        users = dict(self.mod._memory_users(self._rows(), own_pid=self.OWN,
                                            top=10,
                                            cmdlines=self._cmdlines()))
        self.assertAlmostEqual(users["my voice server"], 22.0, places=6)
        self.assertAlmostEqual(users["my HUD"], 1.2, places=6)
        self.assertAlmostEqual(users["the test runner"], 2.0, places=6)
        self.assertAlmostEqual(users["the Python script approve server"], 3.0,
                               places=6)
        # -c code and an unreadable command line stay plain "Python"
        self.assertAlmostEqual(users["Python"], 1.5 + 1.1, places=6)
        self.assertAlmostEqual(users["my own process"], 2.6, places=6)
        top = self.mod._memory_users(self._rows(), own_pid=self.OWN,
                                     cmdlines=self._cmdlines())
        self.assertEqual(top[0][0], "my voice server")
        sentence = self.mod._memory_users_sentence(top)
        self.assertTrue(sentence.startswith(
            "The biggest memory users are my voice server at 22 gigabytes"),
            sentence)

    def test_the_configured_voice_server_script_is_my_voice_server(self):
        rows = [(701, "python.exe", 9.0 * _GB)]
        argv = {701: ["python.exe", "-u", "E:/tts/my_cloner.py"]}
        with mock.patch("core.config.VOICE_CLONE_SERVER_CMD",
                        '"E:/venv/python.exe" -u E:/tts/my_cloner.py '
                        '--ref {ref} --port {port}', create=True):
            self.assertEqual(self.mod._memory_users(rows, own_pid=1,
                                                    cmdlines=argv),
                             [("my voice server", 9.0)])
        with mock.patch("core.config.VOICE_CLONE_SERVER_CMD",
                        '["E:/venv/python.exe", "E:/tts/my_cloner.py"]',
                        create=True):
            self.assertEqual(self.mod._voice_server_stem(), "my_cloner")
        with mock.patch("core.config.VOICE_CLONE_SERVER_CMD", "",
                        create=True):
            self.assertEqual(self.mod._memory_users(rows, own_pid=1,
                                                    cmdlines=argv),
                             [("the Python script my cloner", 9.0)])

    def test_python_script_parsing(self):
        ps = self.mod._python_script
        self.assertEqual(ps(["python", "-u", "x/y/run_tests.py", "a"]),
                         "run_tests")
        self.assertEqual(ps(["pythonw", "-m", "tools.settings_window"]),
                         "settings_window")
        self.assertEqual(ps(["python", "-mjson.tool"]), "tool")
        self.assertEqual(ps(["python", "-X", "utf8", "-W", "ignore",
                             "C:\\a\\b\\Foo.pyw"]), "foo")
        self.assertEqual(ps(["python", "-c", "print(1)"]), "")
        self.assertEqual(ps(["python"]), "")
        self.assertEqual(ps(None), "")
        self.assertEqual(ps([object()]), "")

    def test_an_injected_table_never_reads_this_boxs_processes(self):
        # Synthetic pids may be real pids here: no live command-line reads.
        with mock.patch.object(self.mod.psutil, "Process",
                               side_effect=AssertionError("live read")):
            users = dict(self.mod._memory_users(self._rows(),
                                                own_pid=self.OWN, top=10))
        self.assertAlmostEqual(users["Python"], 22.0 + 1.2 + 2.0 + 3.0 + 1.5
                               + 1.1, places=6)

    def test_the_live_table_reads_python_command_lines_only(self):
        asked = []
        cmd = self._cmdlines()

        def proc(pid):
            asked.append(pid)
            if pid not in cmd:
                raise self.mod.psutil.AccessDenied(pid)
            return types.SimpleNamespace(cmdline=lambda: cmd[pid])
        with mock.patch.object(self.mod, "_read_process_memory",
                               return_value=self._rows()), \
             mock.patch.object(self.mod.psutil, "Process", side_effect=proc), \
             mock.patch.object(self.mod.os, "getpid", return_value=self.OWN):
            users = dict(self.mod._memory_users(top=10))
        self.assertNotIn(600, asked, "chrome is not a Python process")
        self.assertEqual(sorted(asked), [501, 502, 503, 504, 505, 506,
                                         self.OWN])
        self.assertIn("my voice server", users)
        self.assertIn("the Python script approve server", users)

    def test_the_log_line_names_the_top_pids_without_their_arguments(self):
        line = self.mod._memory_hogs_line(91.0, self._rows(),
                                          own_pid=self.OWN,
                                          cmdlines=self._cmdlines())
        self.assertTrue(line.startswith("  [mem-users] RAM 91%: pid 501 "
                                        "22.0 GB my voice server (pythonw "
                                        "clone_tts_server.py); "), line)
        self.assertIn("pid 600 4.5 GB Chrome (chrome)", line)
        self.assertIn("pid 504 3.0 GB the Python script approve server "
                      "(python approve_server.py)", line)
        self.assertEqual(line.count("pid "), 3)
        for leak in ("SECRET", "--token", "r.wav", "D:/stuff", "8767"):
            self.assertNotIn(leak, line)
        self.assertEqual(self.mod._memory_hogs_line(91.0, []), "")
        self.assertEqual(self.mod._memory_hogs_line(91.0, object()), "")

    def test_log_memory_hogs_prints_the_line(self):
        out = io.StringIO()
        with mock.patch.object(self.mod, "_read_process_memory",
                               return_value=self._rows()), \
             mock.patch.object(self.mod, "_python_cmdlines",
                               return_value=self._cmdlines()), \
             contextlib.redirect_stdout(out):
            line = self.mod._log_memory_hogs(97)
        self.assertIn("[mem-users] RAM 97%: pid 501", out.getvalue())
        self.assertEqual(out.getvalue().strip(), line.strip())


class PulsePythonTargetCwdTests(unittest.TestCase):
    """MEM-1 (n20, 2026-11-21): live 11-20 a bare 'python peel_v3.py' run
    from another folder was "my peel v3". A relative script path resolves
    against the TARGET's cwd; unreadable cwd + relative path = not own."""

    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.root = self.mod._PROJECT_DIR
        self.other = os.path.join(os.path.dirname(self.root) or self.root,
                                  "other_dir")

    def test_relative_script_uses_the_targets_cwd(self):
        t = self.mod._python_target
        argv = ["python", "peel_v3.py"]
        self.assertEqual(t(argv, self.other), ("peel_v3", False))
        self.assertEqual(t(argv, None), ("peel_v3", False))   # unreadable
        self.assertEqual(t(argv, self.root), ("peel_v3", True))
        self.assertEqual(self.mod._python_role(argv, "", self.other),
                         "the Python script peel v3")

    def test_absolute_path_under_the_project_is_own(self):
        t = self.mod._python_target
        argv = ["python", os.path.join(self.root, "tools", "x_helper.py")]
        self.assertEqual(t(argv, self.other), ("x_helper", True))
        self.assertEqual(t(argv, None), ("x_helper", True))

    def test_generic_package_module_checks_a_known_cwd(self):
        t = self.mod._python_target
        argv = ["python", "-m", "tools.thing"]
        self.assertEqual(t(argv, self.other), ("thing", False))
        self.assertEqual(t(argv, self.root), ("thing", True))
        self.assertEqual(t(argv, None), ("thing", True))      # as before

    def test_flag_off_is_v3_0_26(self):
        from unittest import mock as _m
        with _m.patch.object(self.mod, "MEM_PY_TARGET_CWD", False):
            stem, _own = self.mod._python_target(["python", "peel_v3.py"],
                                                 self.other)
            self.assertEqual(stem, "peel_v3")
            self.assertEqual(self.mod._python_target(
                ["python", "-m", "tools.thing"], self.other), ("thing", True))

    def test_cwds_read_from_the_same_handle_and_skip_denied(self):
        from unittest import mock as _m
        mod = self.mod
        if not mod._HAS_PSUTIL:
            self.skipTest("psutil not installed")
        asked = []

        class _P:
            def __init__(self, pid):
                asked.append(pid)
                self.pid = pid

            def cmdline(self):
                return ["python", "peel_v3.py"]

            def cwd(self):
                if self.pid == 2:
                    raise mod.psutil.AccessDenied(self.pid)
                return self.pid == 1 and r"D:\other" or ""

        rows = [(1, "python.exe", 3 * _GB), (2, "python.exe", 2 * _GB)]
        cwds = {}
        with _m.patch.object(mod.psutil, "Process", _P):
            got = mod._python_cmdlines(rows, cwds=cwds)
        self.assertEqual(sorted(got), [1, 2])
        self.assertEqual(cwds, {1: r"D:\other"})
        self.assertEqual(sorted(asked), [1, 2])       # one handle per pid
        with _m.patch.object(mod, "MEM_PY_TARGET_CWD", False),                 _m.patch.object(mod.psutil, "Process", _P):
            cwds2 = {}
            mod._python_cmdlines(rows, cwds=cwds2)
        self.assertEqual(cwds2, {})


if __name__ == "__main__":
    unittest.main()
