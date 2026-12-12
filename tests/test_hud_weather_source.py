"""2026-12-11: the HUD weather uses the same source and home location as the
spoken weather.

Live: the HUD's "55 sunny" came from wttr.in with NO location (guessed from
the internet address, about 20 miles from home) while JARVIS spoke the
weather for the configured home - the two could disagree. hud_card's
gatherers (which the always-on unified HUD subprocess calls) now read
skills/briefing_sources first (NWS station + forecast, Open-Meteo), and the
wttr.in fallback is pinned to the home location when one is set. That
subprocess must never import the monolith (its singleton lock raises
SystemExit there).

No network: urlopen is a fake; caches point at a temp dir. Fake coordinates.
"""
import datetime
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import hud_card  # noqa: E402
from skills import briefing_sources as bs  # noqa: E402

_SENTINEL = object()


class _NoMonolith:
    """Remove bobert_companion from sys.modules for the block, restore after."""

    def __enter__(self):
        self.saved = sys.modules.pop("bobert_companion", _SENTINEL)
        return self

    def __exit__(self, *a):
        if self.saved is not _SENTINEL:
            sys.modules["bobert_companion"] = self.saved
        else:
            sys.modules.pop("bobert_companion", None)
        return False


class HudWeatherSourceTests(unittest.TestCase):
    def setUp(self):
        hud_card._wttr_cache.update({"ts": 0.0, "data": None})
        self.addCleanup(hud_card._wttr_cache.update, {"ts": 0.0, "data": None})
        tmp = tempfile.mkdtemp(prefix="hud_weather_")
        self.addCleanup(shutil.rmtree, tmp, True)
        for name in ("_GEO_CACHE_FILE", "_WEATHER_CACHE_FILE",
                     "_NWS_POINTS_CACHE_FILE"):
            p = mock.patch.object(bs, name, os.path.join(tmp, name + ".json"))
            p.start()
            self.addCleanup(p.stop)
        bs._nws_mem.clear()
        self.addCleanup(bs._nws_mem.clear)

    def test_current_reading_comes_from_briefing_sources(self):
        with mock.patch.object(bs, "get_weather_data", return_value={
                "temp_c": 11.7, "desc": "clear", "source": "nws"}), \
             mock.patch.object(hud_card, "_fetch_wttr") as wttr:
            w = hud_card._gather_weather_now()
        wttr.assert_not_called()
        self.assertEqual(w["temp_f"], 53)          # 11.7 C, rounded not cut
        self.assertEqual(w["temp_c"], 11.7)
        self.assertEqual(w["desc"], "clear")

    def test_stale_cached_reading_falls_to_wttr(self):
        fake = {"current_condition": [
            {"temp_C": "11.7", "weatherDesc": [{"value": "Sunny"}]}]}
        with mock.patch.object(bs, "get_weather_data", return_value={
                "temp_c": 30, "desc": "hot", "source": "cache", "stale": True}), \
             mock.patch.object(hud_card, "_fetch_wttr", return_value=fake):
            w = hud_card._gather_weather_now()
        self.assertEqual(w["temp_f"], 54)          # 12 C (rounded), not 11
        self.assertEqual(w["desc"], "Sunny")

    def test_forecast_maps_nws_daily(self):
        today = datetime.date.today()
        days = {today + datetime.timedelta(days=i): {
            "hi_c": 10.0 + i, "lo_c": 0.0 + i, "precip_prob": 10,
            "desc": "mostly sunny", "category": "cloudy", "night_only": False}
            for i in range(5)}
        with mock.patch.object(bs, "nws_daily", return_value=days), \
             mock.patch.object(hud_card, "_fetch_wttr") as wttr:
            out = hud_card._gather_forecast()
        wttr.assert_not_called()
        self.assertEqual([d["label"] for d in out][:2], ["Today", "Tomorrow"])
        self.assertEqual(len(out), 3)
        self.assertEqual((out[0]["high_c"], out[0]["low_c"]), (10.0, 0.0))
        self.assertEqual((out[0]["high_f"], out[0]["low_f"]), (50, 32))
        self.assertEqual(out[0]["desc"], "Mostly sunny")
        third = today + datetime.timedelta(days=2)
        self.assertEqual(out[2]["label"], ("Monday", "Tuesday", "Wednesday",
                                           "Thursday", "Friday", "Saturday",
                                           "Sunday")[third.weekday()])

    def test_tonight_only_has_no_high(self):
        today = datetime.date.today()
        with mock.patch.object(bs, "nws_daily", return_value={today: {
                "hi_c": None, "lo_c": 5.0, "desc": "clear", "night_only": True}}):
            out = hud_card._gather_forecast()
        self.assertEqual(out[0]["label"], "Tonight")
        self.assertIsNone(out[0]["high_f"])
        self.assertEqual(out[0]["low_f"], 41)

    def test_wttr_fallback_is_pinned_to_home(self):
        seen = []

        def _opener(req, timeout=None):
            seen.append(req.full_url)
            raise OSError("offline")

        home = {"HOME_LAT": 40.0, "HOME_LON": -75.0}
        with mock.patch.object(bs, "_config",
                               side_effect=lambda n, d=None: home.get(n, d)), \
             mock.patch("urllib.request.urlopen", side_effect=_opener):
            self.assertIsNone(hud_card._fetch_wttr())
        self.assertEqual(seen, ["https://wttr.in/40.00,-75.00?format=j1"])

    def test_gatherers_never_import_the_monolith(self):
        with _NoMonolith(), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            hud_card._gather_weather_now()
            hud_card._gather_forecast()
            self.assertNotIn("bobert_companion", sys.modules)


if __name__ == "__main__":
    unittest.main()
