"""core/config.py - v3.0.29 Kinect colour path keys and the None-default list
loader fix. No real settings file: os.path.exists + open are mocked, and every
constant a test touches is restored.

  * HAND_TRACK_KINECT_PUBLISHER (default False) and
    HAND_TRACK_KINECT_PUBLISHER_PYTHON (default "") are defined BEFORE the
    boot-time _apply_user_settings() call, so a saved value reaches them.
  * A None-default key given a LIST (HAND_MOUSE_SCREEN_RECT, WHISPER_TEMPERATURES)
    used to be silently dropped (int(list) raised inside the int|None rung).
"""
from __future__ import annotations

import json
import os
import re
import unittest
from unittest import mock

import core.config as cfg

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "core", "config.py")


def _apply(data: dict) -> None:
    m = mock.mock_open(read_data=json.dumps(data))
    with mock.patch("core.config.os.path.exists", return_value=True), \
         mock.patch("core.config.open", m, create=True), \
         mock.patch("core.config._migrate_stale_default_overrides", lambda *a: None):
        cfg._apply_user_settings()


class NewKeysTests(unittest.TestCase):
    def test_defaults(self):
        self.assertIs(cfg.HAND_TRACK_KINECT_PUBLISHER, False)
        self.assertEqual(cfg.HAND_TRACK_KINECT_PUBLISHER_PYTHON, "")

    def test_defined_before_the_boot_loader_call(self):
        with open(_SRC, encoding="utf-8") as f:
            src = f.read()
        call = re.search(r"^_apply_user_settings\(\)\s*$", src, re.M).start()
        for key in ("HAND_TRACK_KINECT_PUBLISHER", "HAND_TRACK_KINECT_PUBLISHER_PYTHON"):
            m = re.search(rf"^{key}\s*=", src, re.M)
            self.assertIsNotNone(m, key)
            self.assertLess(m.start(), call, key)

    def test_a_saved_value_applies(self):
        keys = ("HAND_TRACK_KINECT_PUBLISHER", "HAND_TRACK_KINECT_PUBLISHER_PYTHON")
        orig = {k: getattr(cfg, k) for k in keys}
        try:
            _apply({"HAND_TRACK_KINECT_PUBLISHER": True,
                    "HAND_TRACK_KINECT_PUBLISHER_PYTHON": "py.exe"})
            self.assertIs(cfg.HAND_TRACK_KINECT_PUBLISHER, True)
            self.assertEqual(cfg.HAND_TRACK_KINECT_PUBLISHER_PYTHON, "py.exe")
        finally:
            for k, v in orig.items():
                setattr(cfg, k, v)

    def test_the_stale_applies_at_once_comment_is_gone(self):
        with open(_SRC, encoding="utf-8") as f:
            src = f.read()
        i = src.index("#   HAND_TRACK_CAMERA      which camera feeds it")
        block = src[i:src.index("#   HOLO_DEPTH_ENABLED", i)]
        self.assertNotIn("Applies at once.", block)
        self.assertIn("next start", block)


class NoneDefaultListTests(unittest.TestCase):
    def setUp(self):
        keys = ("HAND_MOUSE_SCREEN_RECT", "WHISPER_TEMPERATURES", "MICROPHONE_INDEX")
        self._orig = {k: getattr(cfg, k) for k in keys}
        self.addCleanup(lambda: [setattr(cfg, k, v) for k, v in self._orig.items()])
        for k in keys:
            setattr(cfg, k, None)

    def test_a_two_monitor_rect_now_applies(self):
        _apply({"HAND_MOUSE_SCREEN_RECT": [0, -1440, 2560, 2880]})
        self.assertEqual(cfg.HAND_MOUSE_SCREEN_RECT, [0, -1440, 2560, 2880])

    def test_the_hand_mouse_reads_it(self):
        from core import hand_mouse
        _apply({"HAND_MOUSE_SCREEN_RECT": [0, -1440, 2560, 2880]})
        p = hand_mouse.Params.from_config(lambda k, d: getattr(cfg, k, d))
        self.assertEqual(p.screen_rect, (0, -1440, 2560, 2880))

    def test_a_list_of_floats_applies(self):
        _apply({"WHISPER_TEMPERATURES": [0.0, 0.2]})
        self.assertEqual(cfg.WHISPER_TEMPERATURES, [0.0, 0.2])

    def test_null_and_ints_behave_as_before(self):
        _apply({"HAND_MOUSE_SCREEN_RECT": None, "MICROPHONE_INDEX": "3"})
        self.assertIsNone(cfg.HAND_MOUSE_SCREEN_RECT)
        self.assertEqual(cfg.MICROPHONE_INDEX, 3)
        _apply({"MICROPHONE_INDEX": "abc"})
        self.assertEqual(cfg.MICROPHONE_INDEX, 3)              # bad value skipped

    def test_a_list_never_lands_on_an_int_or_none_index(self):
        """v3.0.29 review: MICROPHONE_INDEX / SPEAKER_INDEX are compared
        numerically (`MICROPHONE_INDEX < 0`); a hand-edited list there is
        dropped, as in v3.0.28, and the default stays."""
        orig = cfg.SPEAKER_INDEX
        try:
            cfg.SPEAKER_INDEX = None
            _apply({"MICROPHONE_INDEX": [1], "SPEAKER_INDEX": [2, 3]})
            self.assertIsNone(cfg.MICROPHONE_INDEX)
            self.assertIsNone(cfg.SPEAKER_INDEX)
        finally:
            cfg.SPEAKER_INDEX = orig

    def test_only_the_named_keys_take_a_list(self):
        self.assertEqual(cfg._LIST_OR_NONE_KEYS,
                         {"HAND_MOUSE_SCREEN_RECT", "WHISPER_TEMPERATURES"})

    def test_a_list_never_lands_on_a_typed_key(self):
        orig = cfg.HAND_TRACK_PORT
        try:
            _apply({"HAND_TRACK_PORT": [1, 2]})
            self.assertEqual(cfg.HAND_TRACK_PORT, orig)
        finally:
            cfg.HAND_TRACK_PORT = orig


if __name__ == "__main__":
    unittest.main()
