"""v3.0.29: CAMERAS entries are made safe for every reader, and a Kinect slot
is never a webcam side.

core/camera_tiles.normalize_cameras gives every entry index / label /
primary / look_x / look_y (a {"type": "kinect"} entry saved without "index"
crashed boot with a KeyError), and core/config applies it to the saved
CAMERAS at boot. core/camera_tiles.percam_side answers "kinect" for a Kinect
slot, so no reader that matches "left"/"right" can take it for a webcam.
Pure, stdlib only: nothing here opens a camera.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from core import camera_tiles as ct

_LIVE = {"type": "kinect", "label": "Kinect (under the middle monitor)",
         "primary": True, "look_x": 0.5, "look_y": 0.5}


class NormalizeCamerasTests(unittest.TestCase):

    def test_a_kinect_without_index_gets_zero_and_keeps_the_rest(self):
        out, notes = ct.normalize_cameras([dict(_LIVE)])
        self.assertEqual(out, [dict(_LIVE, index=0)])
        self.assertEqual(notes, ["the Kinect entry had no index - using 0"])

    def test_the_live_entry_with_index_is_unchanged_and_silent(self):
        live = dict(_LIVE, index=0)
        out, notes = ct.normalize_cameras([live])
        self.assertEqual(out, [live])
        self.assertEqual(notes, [])

    def test_the_input_is_never_mutated(self):
        src = [dict(_LIVE)]
        ct.normalize_cameras(src)
        self.assertNotIn("index", src[0])

    def test_a_kinect_sharing_a_webcam_index_moves_the_webcam_stays(self):
        web = {"index": 0, "name": "usb 2.0 camera", "label": "Right webcam",
               "primary": False, "look_x": 0.85, "look_y": 0.5}
        out, notes = ct.normalize_cameras([dict(_LIVE, index=0), dict(web)])
        self.assertEqual(out[1]["index"], 0)
        self.assertEqual(out[0]["index"], 1)
        self.assertIn("shared index 0", notes[0])

    def test_two_kinect_entries_get_distinct_indices(self):
        out, _ = ct.normalize_cameras([dict(_LIVE), dict(_LIVE)])
        self.assertEqual(sorted(c["index"] for c in out), [0, 1])

    def test_missing_keys_get_safe_defaults(self):
        out, _ = ct.normalize_cameras([{"index": 2}])
        self.assertEqual(out, [{"index": 2, "label": "Camera 2",
                                "primary": False, "look_x": 0.5,
                                "look_y": 0.5}])
        out, _ = ct.normalize_cameras([{"index": 1, "name": "usb cam"}])
        self.assertEqual(out[0]["label"], "usb cam")
        out, _ = ct.normalize_cameras([{"type": "kinect"}])
        self.assertEqual(out[0]["label"], "Kinect")

    def test_type_case_index_strings_and_junk(self):
        out, notes = ct.normalize_cameras([
            {"type": "Kinect", "index": "3", "label": "K"},
            {"index": True, "label": "bool index"},
            {"index": 1.5, "label": "fraction"},
            {"index": -1, "label": "negative"},
            {"index": 4, "label": "x", "look_x": "left", "primary": 1},
        ])
        self.assertEqual(out[0]["type"], "kinect")
        self.assertEqual(out[0]["index"], 3)
        self.assertIs(type(out[0]["index"]), int)
        got = [c["index"] for c in out[1:4]]
        self.assertEqual(sorted(got), [0, 1, 2], got)  # free indices, not 3/4
        self.assertEqual(out[4]["look_x"], 0.5)
        self.assertIs(out[4]["primary"], True)
        self.assertEqual(len(notes), 3)

    def test_bare_ints_become_entries_and_junk_is_dropped(self):
        out, notes = ct.normalize_cameras([2, "nope", None, {"index": 0}])
        self.assertEqual([c["index"] for c in out], [2, 0])
        self.assertEqual(out[0]["label"], "Camera 2")
        self.assertEqual(len(notes), 3)

    def test_never_raises(self):
        self.assertEqual(ct.normalize_cameras(None), ([], []))
        self.assertEqual(ct.normalize_cameras(5)[0], [])

        class _Odd(dict):
            def get(self, *a, **k):
                raise RuntimeError("odd")
        out, _ = ct.normalize_cameras([_Odd(index=0)])
        self.assertEqual(len(out), 1)


class PercamSideTests(unittest.TestCase):

    def test_a_kinect_slot_is_kinect_not_left(self):
        self.assertEqual(ct.percam_side(dict(_LIVE, index=0)), ct.KINECT_KEY)
        self.assertEqual(ct.percam_side({"type": "KINECT", "label": "Left"}),
                         ct.KINECT_KEY)

    def test_webcams_keep_the_old_rule(self):
        self.assertEqual(ct.percam_side({"label": "Left webcam"}), "left")
        self.assertEqual(ct.percam_side({"look_x": 0.5}), "left")
        self.assertEqual(ct.percam_side({"look_x": 0.9}), "right")

    def test_is_kinect_entry_never_raises(self):
        self.assertTrue(ct.is_kinect_entry({"type": " kinect "}))
        self.assertFalse(ct.is_kinect_entry({"type": "webcam"}))
        self.assertFalse(ct.is_kinect_entry(None))
        self.assertIs(ct._is_kinect_entry, ct.is_kinect_entry)

    def test_tiles_from_config_is_unchanged_for_a_kinect_only_rig(self):
        tiles = ct.tiles_from_config([dict(_LIVE, index=0)], False)
        self.assertEqual([t["cam"] for t in tiles], [ct.KINECT_KEY])


class ConfigAppliesTheNormalizationTests(unittest.TestCase):

    def _config_src(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "core", "config.py"), encoding="utf-8") as f:
            return f.read()

    def test_the_loader_ends_with_the_normalization(self):
        tree = ast.parse(self._config_src())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_apply_user_settings")
        last = fn.body[-1]
        self.assertIsInstance(last, ast.Expr)
        self.assertEqual(last.value.func.id, "_normalize_cameras_setting")
        # ...and it is defined before the boot-time call runs.
        names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertIn("_normalize_cameras_setting", names)
        boot_call = next(i for i, n in enumerate(tree.body)
                         if isinstance(n, ast.Expr)
                         and isinstance(n.value, ast.Call)
                         and getattr(n.value.func, "id", "") == "_apply_user_settings")
        define = next(i for i, n in enumerate(tree.body)
                      if isinstance(n, ast.FunctionDef)
                      and n.name == "_normalize_cameras_setting")
        self.assertLess(define, boot_call)

    def test_a_saved_kinect_without_index_is_fixed_in_place(self):
        from core import config as cfg
        saved = [dict(_LIVE)]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "user_settings.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"CAMERAS": saved}, f)
            real_join = os.path.join

            def _join(*parts):
                if parts[-1] == "user_settings.json" and parts[-2:-1] == ("data",):
                    return path
                return real_join(*parts)
            buf = io.StringIO()
            # The loader REBINDS CAMERAS (a new list); patch.object puts the
            # original object back, so nothing that aliases it is disturbed.
            # The loader's own bookkeeping is put back the same way.
            with mock.patch.object(cfg, "CAMERAS",
                                   [dict(c) for c in cfg.CAMERAS]), \
                 mock.patch.object(cfg, "_USER_SETTINGS_ERROR",
                                   cfg._USER_SETTINGS_ERROR), \
                 mock.patch.object(cfg, "_SAFETY_SETTINGS_WARNINGS",
                                   list(cfg._SAFETY_SETTINGS_WARNINGS)), \
                 mock.patch.object(cfg.os.path, "join", _join), \
                 contextlib.redirect_stdout(buf):
                cfg._apply_user_settings()
                got = [dict(c) for c in cfg.CAMERAS]
        self.assertEqual(got, [dict(_LIVE, index=0)])
        self.assertIn("[config] CAMERAS: the Kinect entry had no index", buf.getvalue())

    def test_the_helper_is_silent_and_in_place_when_nothing_changes(self):
        from core import config as cfg
        cams = [dict(_LIVE, index=0)]
        buf = io.StringIO()
        with mock.patch.object(cfg, "CAMERAS", cams), \
             contextlib.redirect_stdout(buf):
            cfg._normalize_cameras_setting()
            self.assertIs(cfg.CAMERAS, cams)
        self.assertEqual(buf.getvalue(), "")
        self.assertEqual(cams, [dict(_LIVE, index=0)])

    def test_a_kinect_with_index_but_no_label_gets_one(self):
        """Fixer (v3.0.29 review): a filled-in label/primary/look makes no
        note, and the helper used to write back only on a note, so
        {"type":"kinect","index":0} kept no label and the face loop's direct
        cam["label"] read raised KeyError."""
        from core import config as cfg
        cams = [{"type": "kinect", "index": 0}, {"index": 1, "name": "usb cam"}]
        buf = io.StringIO()
        with mock.patch.object(cfg, "CAMERAS", cams),              contextlib.redirect_stdout(buf):
            cfg._normalize_cameras_setting()
            self.assertIs(cfg.CAMERAS, cams, "must be fixed in place")
        self.assertEqual(cams[0], {"type": "kinect", "index": 0,
                                   "label": "Kinect", "primary": False,
                                   "look_x": 0.5, "look_y": 0.5})
        self.assertEqual(cams[1]["label"], "usb cam")
        for c in cams:
            for k in ("index", "label", "primary", "look_x", "look_y"):
                self.assertIn(k, c)
        self.assertEqual(buf.getvalue(), "", "routine fills stay silent")

    def test_a_saved_label_less_kinect_is_fixed_through_the_loader(self):
        from core import config as cfg
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "user_settings.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"CAMERAS": [{"type": "kinect", "index": 0}]}, f)
            real_join = os.path.join

            def _join(*parts):
                if parts[-1] == "user_settings.json" and parts[-2:-1] == ("data",):
                    return path
                return real_join(*parts)
            with mock.patch.object(cfg, "CAMERAS",
                                   [dict(c) for c in cfg.CAMERAS]),                  mock.patch.object(cfg, "_USER_SETTINGS_ERROR",
                                   cfg._USER_SETTINGS_ERROR),                  mock.patch.object(cfg, "_SAFETY_SETTINGS_WARNINGS",
                                   list(cfg._SAFETY_SETTINGS_WARNINGS)),                  mock.patch.object(cfg.os.path, "join", _join),                  contextlib.redirect_stdout(io.StringIO()):
                cfg._apply_user_settings()
                got = [dict(c) for c in cfg.CAMERAS]
        self.assertEqual(got[0].get("label"), "Kinect")
        self.assertIn("look_x", got[0])

    def test_the_list_loader_keeps_a_none_default_list(self):
        """Review correction (builder 1 made it; pinned here too): a list saved
        for a None-default key such as HAND_MOUSE_SCREEN_RECT is kept."""
        src = self._config_src()
        self.assertIn("elif cur is None and isinstance(val, (list, tuple)):", src)


if __name__ == "__main__":
    unittest.main()
