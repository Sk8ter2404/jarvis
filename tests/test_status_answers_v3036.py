"""v3.0.36 status-answers cluster: PC, self and home-lab status questions
answer what was asked, in Fahrenheit, with no debug text read aloud.

Every reproduction here comes from the 2026-12-11 live daily test. Nothing
reaches the machine: drive, uptime, sensor, network, clock and process reads
all go through seams that are faked.
"""
from __future__ import annotations

import datetime as _dt
import unittest
from unittest import mock

from tests._skill_harness import load_skill_isolated


def _ts(y, mo, d, h, mi):
    return _dt.datetime(y, mo, d, h, mi).timestamp()


# ── 1. system_pulse: the one thing asked ─────────────────────────────────
class PulseFocusedAnswerTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("system_pulse")
        self.pulse = {"cpu_pct": 12.0, "ram_pct": 40.0, "ram_used_gb": 10.0,
                      "disk_free_gb": 400.0, "gpu_util_pct": 5.0,
                      "gpu_temp_c": 48.0, "cpu_temp_c": 55.0,
                      "uptime_seconds": 2 * 86400 + 3 * 3600,
                      "active_apps": 9}
        self.usage = {"C": (212.4, 931.0), "D": (1536.0, 3726.0)}

    def _ask(self, said, **kw):
        return self.mod._focused_answer(
            said, lambda: self.pulse,
            usage=lambda L: self.usage.get(L),
            letters=lambda: sorted(self.usage), **kw)

    def test_drive_d_free_space(self):
        # Live: 'how much space do i have left on d' (3 of 3 read CPU/RAM/GPU).
        for said in ("how much space do i have left on d",
                     "how much free space is on my d drive",
                     "what about d"):
            out = self._ask(said)
            self.assertIn("D drive has 1.5 terabytes free", out, said)
            self.assertNotIn("CPU", out)

    def test_c_drive_and_all_drives(self):
        self.assertIn("C drive has 212 gigabytes free", self._ask("what about c"))
        out = self._ask("how much disk space do i have")
        self.assertIn("C drive", out)
        self.assertIn("D drive", out)

    def test_missing_drive_is_said_honestly(self):
        out = self._ask("how much space is on the q drive")
        self.assertIn("no Q drive", out)
        self.assertNotIn("can't", out.lower())        # a failure marker

    def test_a_trailing_letter_alone_is_not_a_drive(self):
        # Verifier: 'turn on x' said 'The X drive has ...', 'focus on b' the B
        # drive. A bare 'on <letter>' needs a space/drive word beside it, and
        # 'what about <letter>' a letter this PC really has.
        for said in ("turn on x", "focus on b", "focus on d", "what about b",
                     "what about x"):
            self.assertNotIn("drive", self._ask(said), said)
        self.assertIn("D drive has", self._ask("is there room left on d"))
        self.assertIn("no X drive", self._ask("how much space is on x"))

    def test_uptime_drops_a_zero_part(self):
        # Verifier: '1 hour 0 minutes'.
        self.assertEqual(self.mod._fmt_uptime(3600), "1 hour")
        self.assertEqual(self.mod._fmt_uptime(2 * 86400), "2 days")
        self.assertEqual(self.mod._fmt_uptime(3600 + 60), "1 hour 1 minute")
        out = self.mod._uptime_answer(3600, now=_ts(2026, 12, 11, 18, 0))
        self.assertIn("on for 1 hour, sir", out)

    def test_pc_uptime(self):
        # Live: 'how long has the pc been on' / 'whats the uptime on my computer'.
        now = _ts(2026, 12, 11, 18, 0)
        for said in ("how long has the pc been on",
                     "whats the uptime on my computer"):
            out = self._ask(said, now=now)
            self.assertIn("The PC has been on for 2 days 3 hours", out, said)
            self.assertIn("since", out)
            self.assertNotIn("CPU", out)

    def test_cpu_temp_alone_in_fahrenheit(self):
        out = self._ask("whats the cpu temp right now")
        self.assertEqual(out, "The CPU is at 131 degrees Fahrenheit, sir.")

    def test_general_question_gets_the_full_report(self):
        for said in ("how's my pc doing", "status report", "why is the ram so high"):
            self.assertEqual(self._ask(said), "", said)

    def test_the_action_uses_the_turn_words(self):
        with mock.patch.object(self.mod, "_turn_words",
                               return_value="how much space is left on d"), \
                mock.patch.object(self.mod, "_current_pulse",
                                  return_value=self.pulse), \
                mock.patch.object(self.mod, "_drive_usage",
                                  side_effect=lambda L: self.usage.get(L)):
            out = self.actions["system_pulse"]("")
        self.assertIn("D drive has 1.5 terabytes free of 3.6 terabytes", out)

    def test_report_temperatures_are_fahrenheit(self):
        out = self.mod._format_report(dict(self.pulse, gpu_util_pct=None))
        self.assertIn("CPU 12 percent at 131 degrees Fahrenheit", out)
        self.assertIn("GPU idling at 118 degrees Fahrenheit", out)


# ── 2/3. hardware_sensors: Fahrenheit and the real package power ─────────
class HardwareSensorsPowerTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("hardware_sensors")

    def test_909_watts_is_never_the_package_power(self):
        # Live 149 (2 of 2): the max of ALL power sensors was said.
        power = [("GPU Power", 120.0), ("Total System Power", 909.0),
                 ("CPU Package Power", 64.0), ("IA Cores Power", 50.0)]
        self.assertEqual(self.mod.cpu_package_watts(power), 64.0)

    def test_no_package_sensor_says_no_power(self):
        self.assertIsNone(self.mod.cpu_package_watts(
            [("GPU Power", 909.0), ("Total System Power", 300.0)]))
        self.assertIsNone(self.mod.cpu_package_watts(
            [("CPU Package Power", 909.0)]))         # impossible reading

    def test_snapshot_speaks_the_package_sensor(self):
        import sys
        fake = mock.MagicMock()
        fake.summary.return_value = {
            "available": True, "count": 9, "cpu_temp_c": 60.0,
            "gpu_temp_c": None, "cpu_load_pct": None, "fans_rpm": [],
            "power_w": [("Total System Power", 909.0),
                        ("CPU Package Power", 64.0)]}
        with mock.patch.dict(sys.modules, {"audio": mock.MagicMock(hwinfo=fake),
                                           "audio.hwinfo": fake}):
            out = self.actions["hardware_sensors"]("")
        self.assertIn("64 watts CPU package power", out)
        self.assertNotIn("909", out)
        self.assertIn("CPU 140 degrees Fahrenheit", out)


# ── 4. no developer notes read aloud ──────────────────────────────────────
class SelfDiagnosticNoDebugTextTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("self_diagnostic")

    def test_summary_has_no_sweep_or_probe_note(self):
        # Live 144: 'All systems nominal, sir. (1.9s sweep, 15 probes.)'
        out = self.mod._summarise({"failed": [], "unverified": [],
                                   "duration_ms": 1900}, [])
        self.assertEqual(out, "All systems nominal, sir.")
        fail = self.mod._summarise(
            {"failed": ["microphone"], "unverified": [], "duration_ms": 1900,
             "severity_failed": {"microphone": "HIGH"}}, [])
        self.assertNotIn("sweep", fail)
        self.assertNotIn("probes", fail)

    def test_status_answers_the_last_self_test(self):
        # Live 179: 'did you pass your last self test' had no answer.
        self.mod._state["last_run"] = {"ts": self.mod._now() - 600,
                                       "failed": [], "unverified": [],
                                       "duration_ms": 1900}
        try:
            out = self.actions["diagnostic_status"]("")
        finally:
            self.mod._state.pop("last_run", None)
        self.assertIn("last self-test passed", out)
        self.assertNotIn("probes", out)
        self.assertNotIn("sweep", out)


class NetworkDecoSpokenTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("network_deco")

    def _snap(self, snap):
        return mock.patch.object(self.mod, "_current_snapshot", return_value=snap)

    def test_generic_names_are_counted_not_read(self):
        # Live 153: the first 10 alphabetically were all auto-names.
        devs = ([{"name": f"Amazon-7F3A{i:02X}", "online": True} for i in range(30)]
                + [{"name": "Office PC", "online": True},
                   {"name": "Living Room TV", "online": True}])
        with self._snap({"devices": devs}):
            out = self.actions["who_is_on_wifi"]("")
        self.assertIn("32 clients online", out)
        self.assertIn("Office PC", out)
        self.assertIn("Living Room TV", out)
        self.assertNotIn("Amazon-", out)
        self.assertIn("30 more with no real name", out)

    def test_printer_ip_never_read_and_3d_printer_first(self):
        # Live 152: the paper printer answered and its IP was read aloud.
        with self._snap({"devices": [
                {"name": "Canon-Office", "ip": "192.168.1.30", "online": True},
                {"name": "Bambu-H2D", "ip": "192.168.1.65", "online": False}]}):
            out = self.actions["is_printer_online"]("")
        self.assertNotIn("192.168", out)
        self.assertLess(out.index("Bambu-H2D"), out.index("Canon-Office"))
        self.assertIn("Bambu-H2D is offline", out)


# ── 6. internet_status ────────────────────────────────────────────────────
class InternetStatusTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("internet_check")

    def _run(self, ms, dns):
        with mock.patch.object(self.mod, "_connect_ms", return_value=ms), \
                mock.patch.object(self.mod, "_resolves", return_value=dns):
            return self.actions["internet_status"]("")

    def test_up(self):
        out = self._run(29.4, True)
        self.assertTrue(out.startswith("Yes, sir, the internet is working"))
        self.assertIn("29 milliseconds", out)

    def test_down(self):
        out = self._run(None, False)
        self.assertTrue(out.startswith("No, sir"))

    def test_dns_only_failure(self):
        self.assertIn("DNS problem", self._run(20.0, False))

    def test_answers_are_spoken_verbatim_and_carry_no_failure_marker_when_up(self):
        from core.failure_markers import FAILURE_MARKERS
        self.assertIn("internet_status", self.mod.SPEAK_VERBATIM_ACTIONS)
        for ms, dns in ((29.0, True), (None, False), (20.0, False)):
            low = self._run(ms, dns).lower()
            self.assertEqual([m for m in FAILURE_MARKERS if m in low], [])

    def test_routes_on_internet_words(self):
        from core import prompt_router as pr
        parts = pr.split_skill_examples("\n" + self.mod.PROMPT_EXAMPLES,
                                        [self.mod.PROMPT_EXAMPLES])
        self.assertTrue(pr.select_skill_examples("is the internet working", parts))

    def test_routes_only_on_internet_words(self):
        # Scorecard 2026-12-11: 'down' / 'check' / 'working' and the
        # READ-ONLY tag pulled this block into 33 of 530 turns.
        from core import prompt_router as pr
        parts = pr.split_skill_examples("\n" + self.mod.PROMPT_EXAMPLES,
                                        [self.mod.PROMPT_EXAMPLES])
        for said in ("is the internet down", "are we online",
                     "Jarvis, is the internet up right now?"):
            with self.subTest(said=said):
                self.assertTrue(pr.select_skill_examples(said, parts))
        for said in ("turn it down", "check the printer", "read me the news",
                     "is the mic working"):
            with self.subTest(said=said):
                self.assertEqual(pr.select_skill_examples(said, parts), [])
        self.assertIn("[ACTION: internet_status]", __import__(
            "core.prompts", fromlist=["x"]).PC_CONTROL_PROMPT)


# ── 5. self questions ─────────────────────────────────────────────────────
class SelfStatusTests(unittest.TestCase):
    def setUp(self):
        self.mod, self.actions = load_skill_isolated("self_status")

    def test_jarvis_uptime(self):
        # Live 78/168: 'how long have you been running' -> '199 days'.
        out = self.mod.jarvis_uptime(started=_ts(2026, 12, 11, 16, 22),
                                     now=_ts(2026, 12, 11, 19, 2))
        self.assertEqual(out, "I've been running since 4:22 PM today, sir - "
                              "about 2 hours 40 minutes.")

    def test_jarvis_uptime_unreadable(self):
        with mock.patch.object(self.mod, "_process_started_at", return_value=None):
            out = self.actions["jarvis_uptime"]("")
        self.assertIn("not able to read", out)

    def test_quiet_hours(self):
        # Live 172: quiet hours were answered as focus mode, twice.
        with mock.patch.object(self.mod, "_cfg",
                               side_effect=lambda n, d: {"PHONE_PING_QUIET_START": "23:00",
                                                         "PHONE_PING_QUIET_END": "07:00"}.get(n, d)):
            night = self.mod.quiet_hours_status(now=_ts(2026, 12, 11, 23, 30))
            day = self.mod.quiet_hours_status(now=_ts(2026, 12, 11, 14, 0))
        self.assertTrue(night.startswith("Yes, sir. Quiet hours run from 11 PM to 7 AM"))
        self.assertTrue(day.startswith("No, sir. Quiet hours run from 11 PM to 7 AM"))
        self.assertNotIn("focus", (night + day).lower())
        self.assertIs(self.actions["quiet_hours_status"],
                      self.mod.quiet_hours_status)

    def test_prompt_block_routes_only_on_its_own_asks(self):
        # Scorecard 2026-12-11: 'right now', 'when did you start' and the
        # READ-ONLY tag pulled this block into 57 of 530 turns.
        from core import prompt_router as pr
        parts = pr.split_skill_examples("\n" + self.mod.PROMPT_EXAMPLES,
                                        [self.mod.PROMPT_EXAMPLES])
        for said in ("how long have you been running", "how long have you been up",
                     "what's your uptime", "are quiet hours on right now",
                     "when are quiet hours"):
            with self.subTest(said=said):
                self.assertTrue(pr.select_skill_examples(said, parts))
        for said in ("turn the volume up right now", "read me the news",
                     "start the music", "set a timer for five minutes"):
            with self.subTest(said=said):
                self.assertEqual(pr.select_skill_examples(said, parts), [])
        for name in ("jarvis_uptime", "quiet_hours_status", "system_pulse",
                     "focus_mode_status"):
            self.assertIn(name, self.mod.PROMPT_EXAMPLES)


class CurrentModelEscalationTests(unittest.TestCase):
    """Live 170/182: raw tag in brackets, escalation state never said. The
    sentence must follow the monolith's REAL gates: on the local route
    _chat_cloud_allowed() is always False, so the boost and
    TURN_CHECK_CLOUD_ALWAYS are what open the turn checker's Claude retry,
    and _claude_reachable()/the boost open the local-failure fallback."""

    def _answer(self, *, mode="off", chat=False, boost=False, always=False,
                reachable=False, broken=False):
        import sys
        import types
        from skills import model_picker as M
        bc = types.ModuleType("__main__")
        bc._RESOLVED_LOCAL_LLM_MODEL = [self.tag]
        bc.LOCAL_LLM_MODEL = self.tag
        bc.MODEL_ROUTING = {"chat": "local"}
        bc._turn_check_mode = lambda: mode
        bc._chat_cloud_allowed = lambda: chat
        bc._cloud_boost_on = lambda: boost
        bc._turn_check_cloud_always = lambda: always
        bc._claude_reachable = lambda: reachable
        if broken:
            del bc._turn_check_cloud_always
        saved = sys.modules.pop("bobert_companion", None)
        try:
            with mock.patch.dict(sys.modules, {"__main__": bc}), \
                    mock.patch.object(M, "_glow_sentence", return_value=""):
                return M.current_model()
        finally:
            if saved is not None:
                sys.modules["bobert_companion"] = saved

    tag = "gemma4:26b-a4b-it-qat"

    def test_all_gates_closed_says_everything_stays_local(self):
        for mode in ("on", "shadow", "off"):
            out = self._answer(mode=mode)
            self.assertIn("everything stays on this PC", out, mode)
            self.assertNotIn(self.tag, out)

    def test_turn_check_on_with_cloud_always_is_escalation_on(self):
        # The verifier's case: TURN_CHECK_MODE 'on' + TURN_CHECK_CLOUD_ALWAYS
        # retries on Claude even though _chat_cloud_allowed() is False.
        out = self._answer(mode="on", always=True)
        self.assertIn("escalation is on", out)
        self.assertNotIn("stays on this PC", out)

    def test_boost_is_never_reported_as_local_only(self):
        for mode in ("on", "shadow", "off"):
            out = self._answer(mode=mode, boost=True)
            self.assertIn("Claude boost is on", out, mode)
            self.assertNotIn("stays on this PC", out, mode)

    def test_shadow_mode_with_cloud_always_is_not_a_retry(self):
        out = self._answer(mode="shadow", always=True)
        self.assertIn("everything stays on this PC", out)

    def test_local_failure_fallback_is_said(self):
        out = self._answer(mode="off", reachable=True)
        self.assertIn("Claude answers it", out)
        self.assertNotIn("stays on this PC", out)

    def test_unreadable_gate_says_nothing_about_escalation(self):
        out = self._answer(mode="on", broken=True)
        self.assertNotIn("escalation", out)
        self.assertNotIn("stays on this PC", out)
        self.assertIn("locally, sir.", out)


# ── 7/8. server_watch ─────────────────────────────────────────────────────
class ServerAnswersThePartAskedTests(unittest.TestCase):
    def setUp(self):
        from skills import server_watch as W
        self.W = W
        self.base = {"up": True, "services": ["SSH", "Plex"],
                     "array": {"mdState": "STARTED", "mdResync": "0"},
                     "health": {"ups": "ONLINE",
                                "docker": {"plex": "Up 3 days", "adguard": "Up 3 days",
                                           "swag": "Up 3 days"},
                                "disks": {"disk1": {"temp": 31, "errors": 0},
                                          "cache": {"temp": 43, "errors": 0},
                                          "disk2": {"temp": None, "errors": 0}}}}

    def _d(self, asked, **over):
        r = dict(self.base)
        r.update(over)
        return self.W.describe(r, {}, asked=asked)

    def test_ups(self):
        self.assertIn("on mains power", self._d("is the server on battery"))
        h = dict(self.base["health"], ups="ONBATT")
        self.assertIn("running on battery", self._d("is the server on battery", health=h))
        h = {k: v for k, v in self.base["health"].items() if k != "ups"}
        out = self._d("whats the ups battery at", health=h)
        self.assertIn("not able to read", out)
        self.assertNotIn("mains power", out)
        out = self._d("whats the ups battery at")
        self.assertIn("not the charge level", out)

    def test_no_rebuild_running(self):
        self.assertEqual(self._d("how long till the rebuild is done"),
                         "No rebuild or parity check is running, sir.")

    def test_containers(self):
        self.assertIn("All 3 containers", self._d("are all my containers running"))
        h = dict(self.base["health"],
                 docker={"plex": "Up 3 days", "swag": "Exited (1) 2 hours ago"})
        self.assertIn("swag is stopped", self._d("are all my containers running", health=h))

    def test_disk_heat_in_fahrenheit(self):
        out = self._d("any of the drives running hot")
        self.assertIn("none of the", out)
        self.assertIn("cache, is at 109 degrees Fahrenheit", out)

    def test_general_question_keeps_the_general_line(self):
        self.assertIn("answering", self._d("how is the server"))

    def test_percent_does_not_load_home_server(self):
        # Live 58: the stray apostrophe made 'percent and time left' a trigger.
        from core import prompt_router as pr
        parts = pr.split_skill_examples("\n" + self.W.PROMPT_EXAMPLES,
                                        [self.W.PROMPT_EXAMPLES])
        self.assertEqual(pr.select_skill_examples("whats 15 percent of 84", parts), [])
        self.assertTrue(pr.select_skill_examples("is the server up", parts))

    def test_drives_hot_right_after_server_talk_routes_to_the_server(self):
        W = self.W
        with mock.patch.object(W, "host", return_value="server.example"):
            W._last_answer_at[0] = 1000.0
            try:
                self.assertEqual(W._route("any of the drives running hot", now=1060.0),
                                 "[ACTION: server_status]")
                self.assertIsNone(W._route("any of the drives running hot", now=5000.0))
                self.assertEqual(W._route("are all my containers running"),
                                 "[ACTION: server_status]")
            finally:
                W._last_answer_at[0] = 0.0

    def test_ups_and_container_route_needs_a_server_status_ask(self):
        # Verifier: parcel-carrier and this-PC docker asks hard-routed to
        # server_status before the brain saw them.
        W = self.W
        with mock.patch.object(W, "host", return_value="server.example"):
            for t in ("is the ups ok", "is the ups on battery",
                      "how's the ups", "check on the ups",
                      "are all my containers up", "are all my containers running",
                      "is docker running", "hey jarvis, is the ups online"):
                self.assertEqual(W._route(t), "[ACTION: server_status]", t)
            for t in ("check ups tracking for my package",
                      "is the ups package here yet",
                      "any updates on my ups delivery",
                      "is ups coming today", "is the ups store open",
                      "is docker running on my pc",
                      "are the docker containers on this computer up",
                      "can you check my ups order",
                      "did my ups shipment arrive",
                      "what does ups stand for"):
                self.assertIsNone(W._route(t), t)
        with mock.patch.object(W, "host", return_value=""):
            self.assertIsNone(W._route("is the ups ok"))

    def test_own_voice_server_goes_to_voice_clone_status(self):
        # Live 171: 'is the clone voice server up' read the HOME server.
        W = self.W
        reg = {"voice_clone_status": lambda _a="": "Voice cloning is on, sir."}
        with mock.patch.dict(W._actions_ref, {"_registry": reg}), \
                mock.patch.object(W, "_turn_words",
                                  return_value="is the clone voice server up"), \
                mock.patch.object(W, "check") as chk:
            out = W.server_status("")
        chk.assert_not_called()
        self.assertEqual(out, "Voice cloning is on, sir.")


# ── 2. the claim validator still grounds a Fahrenheit reading ─────────────
class FahrenheitReadingGroundedTests(unittest.TestCase):
    def test_fahrenheit_number_is_grounded_by_the_result(self):
        from core import claim_validator as cv
        result = "The CPU is at 131 degrees Fahrenheit, sir."
        self.assertIsNone(cv.find_ungrounded_reading(
            "Your CPU temperature is 131 degrees Fahrenheit, sir.",
            grounding=[result]))
        self.assertIsNotNone(cv.find_ungrounded_reading(
            "Your CPU temperature is 55 degrees, sir.", grounding=[result]))


# ── 9. HUD weather icon after dark ────────────────────────────────────────
class HudNightIconTests(unittest.TestCase):
    def setUp(self):
        import hud_card
        self.h = hud_card
        self.loc = (40.0, -90.0)    # a mid-US latitude / longitude, synthetic

    def test_sun_position(self):
        # 12-11 18:39 local (UTC-6) is after sunset; noon is daytime.
        evening = _dt.datetime(2026, 12, 12, 0, 39, tzinfo=_dt.timezone.utc).timestamp()
        noon = _dt.datetime(2026, 12, 11, 18, 0, tzinfo=_dt.timezone.utc).timestamp()
        self.assertFalse(self.h.sun_is_up(evening, self.loc))
        self.assertTrue(self.h.sun_is_up(noon, self.loc))

    def test_clear_after_dark_is_a_moon(self):
        self.assertEqual(self.h._emoji_for_desc("Clear", night=True), "\U0001F319")
        self.assertEqual(self.h._emoji_for_desc("Clear"), "☀")
        self.assertEqual(self.h._emoji_for_desc("Rain", night=True), "\U0001F327")

    def test_current_reading_uses_the_night_icon(self):
        bs = mock.MagicMock()
        bs.get_weather_data.return_value = {"temp_c": 10.0, "desc": "clear"}
        with mock.patch.object(self.h, "_briefing_sources", return_value=bs), \
                mock.patch.object(self.h, "_night_now", return_value=True):
            w = self.h._gather_weather_now()
        self.assertEqual(w["emoji"], "\U0001F319")

    def test_home_location_never_goes_to_the_network(self):
        bs = mock.MagicMock()
        bs._configured_home.return_value = None
        bs._safe_load_json.return_value = None
        with mock.patch.object(self.h, "_briefing_sources", return_value=bs):
            self.assertIsNone(self.h._home_latlon())
        bs._resolve_location.assert_not_called()


# ── prompt-facing lines ───────────────────────────────────────────────────
class PromptLinesTests(unittest.TestCase):
    def test_prompt_teaches_the_new_answers(self):
        from core import prompts
        text = "\n".join(str(v) for k, v in vars(prompts).items()
                         if isinstance(v, str) and not k.startswith("__"))
        self.assertIn("[ACTION: internet_status]", text)
        # v3.0.36 round 2: the 'last self test' ask is taught on
        # diagnostic_status's own line (no arrow in the shared examples,
        # which pulled "won diagnostic" there); a NEW one is run_diagnostic.
        self.assertIn("diagnostic_status answers 'did you pass your last self test'", text)
        self.assertIn("'run / do a diagnostic' → [ACTION: run_diagnostic]", text)
        self.assertNotIn("'did you pass your last self test' → [ACTION: diagnostic_status]", text)
        self.assertIn("'is the clone voice server up'", text)
        self.assertNotIn("system_pulse does NOT speak uptime", text)


if __name__ == "__main__":
    unittest.main()
