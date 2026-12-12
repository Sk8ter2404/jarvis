"""2026-12-11: the weather home location is permanent and settable.

Live: the "exact address" fixed for weather was only written into the 30-day
IP geo cache (geo_cache.json), because bobert_companion.py set
OPEN_METEO_LAT / OPEN_METEO_LON = None AFTER `from core.config import *` and
the keys did not exist in core/config.py - so no data/user_settings.json value
could ever reach them. Now HOME_LAT / HOME_LON live in core/config.py (None by
default, values only in the untracked settings file), keep their decimals
(the int|None loader rung would cut 40.73 to 40), and the old keys still apply.

Fake coordinates only. The settings file is a mock_open; nothing on disk.
"""
import json
import os
import re
import sys
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core import config  # noqa: E402

_CONFIG_SRC = os.path.join(_ROOT, "core", "config.py")
_MONOLITH_SRC = os.path.join(_ROOT, "bobert_companion.py")


def _apply(data: dict) -> None:
    m = mock.mock_open(read_data=json.dumps(data))
    with mock.patch("core.config.os.path.exists", return_value=True), \
         mock.patch("core.config.open", m, create=True), \
         mock.patch("core.config._migrate_stale_default_overrides", lambda *a: None):
        config._apply_user_settings()


class HomeLocationSettingTests(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(config, k) for k in ("HOME_LAT", "HOME_LON")}

        def _restore():
            for k, v in saved.items():
                setattr(config, k, v)
        self.addCleanup(_restore)

    def test_defaults_are_none(self):
        # Values never live in the repo (it is public).
        src = open(_CONFIG_SRC, encoding="utf-8").read()
        self.assertRegex(src, r"(?m)^HOME_LAT = None\s*$")
        self.assertRegex(src, r"(?m)^HOME_LON = None\s*$")

    def test_saved_float_keeps_its_decimals(self):
        _apply({"HOME_LAT": 40.1234, "HOME_LON": -75.5678})
        self.assertIsInstance(config.HOME_LAT, float)
        self.assertEqual(config.HOME_LAT, 40.1234)
        self.assertEqual(config.HOME_LON, -75.5678)

    def test_saved_string_number_is_a_float(self):
        _apply({"HOME_LAT": "40.5", "HOME_LON": "-75.25"})
        self.assertEqual((config.HOME_LAT, config.HOME_LON), (40.5, -75.25))

    def test_legacy_open_meteo_keys_map_onto_home(self):
        _apply({"OPEN_METEO_LAT": 40.75, "OPEN_METEO_LON": -75.125})
        self.assertEqual((config.HOME_LAT, config.HOME_LON), (40.75, -75.125))

    def test_null_or_blank_clears_to_none(self):
        _apply({"HOME_LAT": 40.0, "HOME_LON": -75.0})
        _apply({"HOME_LAT": None, "HOME_LON": ""})
        self.assertIsNone(config.HOME_LAT)
        self.assertIsNone(config.HOME_LON)

    def test_keys_are_defined_before_settings_apply_and_take_floats(self):
        src = open(_CONFIG_SRC, encoding="utf-8").read()
        call = re.search(r"(?m)^_apply_user_settings\(\)", src)
        self.assertIsNotNone(call)
        for key in ("HOME_LAT", "HOME_LON"):
            m = re.search(rf"(?m)^{key} = ", src)
            self.assertIsNotNone(m, key)
            self.assertLess(m.start(), call.start(), key)
            self.assertIn(key, config._FLOAT_OR_NONE_KEYS)

    def test_monolith_no_longer_pins_the_location(self):
        """The stale duplicate: a top-level None after the star import beat
        any setting."""
        src = open(_MONOLITH_SRC, encoding="utf-8").read()
        self.assertIsNone(
            re.search(r"(?m)^(?:OPEN_METEO|HOME)_(?:LAT|LON)\s*=", src))

    def test_jacket_threshold_is_a_config_knob(self):
        self.assertEqual(config.WEATHER_JACKET_BELOW_F, 60)


if __name__ == "__main__":
    unittest.main()
