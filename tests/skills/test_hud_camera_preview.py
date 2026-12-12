"""Headless load + staleness-logic tests for the live camera preview in
``hud/jarvis_unified_hud.py`` (the auto-launched unified HUD).

WHY THIS EXISTS
  The HUD shows a small picture-in-picture mirror of what JARVIS sees. The main
  process (``bobert_companion.py``) writes ONE overwriting, downscaled JPEG of
  the primary face-tracking frame to ``data/.hud_camera_preview.jpg`` while the
  camera is on + tracking, and removes it when the camera is off / tracking is
  paused. The HUD widget loads that file and, crucially, treats a file older
  than ``CAMERA_PREVIEW_STALE_S`` as "camera off" — that staleness gate is the
  belt-and-braces guard that stops a missed delete on the writer side from
  leaving a frozen frame on screen.

  Like the other reactor HUDs, this module imports PyQt6 and subclasses QWidget.
  PyQt6 is NOT on the CI runner (ubuntu-latest, light dep set), and even where it
  is a renderer test must never spin a real Qt loop. The freshness gate under
  test (``_camera_preview_fresh_at``) touches no Qt at all — only ``os`` / ``time``
  / the module's ``CAMERA_PREVIEW_FILE`` + ``CAMERA_PREVIEW_STALE_S`` globals —
  so we load the source with PyQt6 genuinely ABSENT (its own ``except ImportError``
  stub path makes the Qt names harmless placeholders and ``_HAS_PYQT6`` False) and
  call the helper directly. No widget is built and no display is touched, so the
  suite runs identically on the headless runner.

  This mirrors ``tests/skills/test_hud_gpu_util.py`` (same load-with-PyQt6-blocked
  harness); the value here is (a) proving the camera-preview additions still take
  the clean headless degrade path, and (b) pinning the privacy-relevant staleness
  contract so a frozen-frame regression is caught in CI.

ISOLATION
  • PyQt6 imports are blocked for the duration of the load (a fake ``__import__``
    raises ImportError for the ``PyQt6`` package), restored on cleanup. Any
    previously-cached PyQt6 submodules are hidden during the load and restored
    after, so a dev box that *has* PyQt6 still exercises the headless path.
  • The source is loaded from its file path under a synthetic module name and
    dropped on cleanup → pristine module globals.
  • ``CAMERA_PREVIEW_FILE`` is redirected to a per-test temp file, so no real
    project file is read or written.

stdlib ``unittest`` + ``unittest.mock`` only (no pytest); App-Control-safe.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import time
import unittest
from unittest import mock


_HUD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "hud",
)


def _load_hud_no_pyqt(testcase, filename, mod_name):
    """Load a HUD source from hud/<filename> with PyQt6 import blocked, so the
    module takes its graceful-degrade path (``_HAS_PYQT6`` False, Qt names
    stubbed). Restores sys.modules + the real importer on cleanup."""
    path = os.path.join(_HUD_DIR, filename)
    real_import = __import__

    def _imp(name, *a, **k):
        if name.split(".")[0] == "PyQt6":
            raise ImportError(f"[test] PyQt6 blocked: {name}")
        return real_import(name, *a, **k)

    hidden = {n: sys.modules.pop(n)
              for n in list(sys.modules) if n.split(".")[0] == "PyQt6"}
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module

    def restore():
        sys.modules.pop(mod_name, None)
        sys.modules.update(hidden)

    testcase.addCleanup(restore)
    with mock.patch("builtins.__import__", side_effect=_imp):
        spec.loader.exec_module(module)
    testcase.assertFalse(module._HAS_PYQT6,
                         "PyQt6 should be blocked → headless degrade path")
    return module


class UnifiedHudCameraPreviewTests(unittest.TestCase):
    MOD_NAME = "_ju_hud_campreview_under_test"

    def setUp(self):
        self.mod = _load_hud_no_pyqt(self, "jarvis_unified_hud.py", self.MOD_NAME)
        self.tmp = tempfile.mkdtemp(prefix="hud_cam_preview_test_")
        self.addCleanup(self._cleanup_tmp)
        self.preview = os.path.join(self.tmp, ".hud_camera_preview.jpg")
        # Redirect the module's preview-file path at the per-test temp file so no
        # real project file is touched.
        self.mod.CAMERA_PREVIEW_FILE = self.preview

    def _cleanup_tmp(self):
        for fn in os.listdir(self.tmp):
            try:
                os.unlink(os.path.join(self.tmp, fn))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def _write_preview_with_mtime(self, age_s: float, now: float):
        """Create the preview file and stamp its mtime to (now - age_s)."""
        with open(self.preview, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0not-a-real-jpeg-but-bytes-on-disk")
        os.utime(self.preview, (now - age_s, now - age_s))

    # ── the privacy-relevant staleness contract ─────────────────────────────
    def test_missing_file_is_not_fresh(self):
        # No preview file at all → camera off → placeholder (not fresh).
        self.assertFalse(self.preview and os.path.exists(self.preview))
        self.assertFalse(self.mod._camera_preview_fresh_at(10_000.0))

    def test_just_written_file_is_fresh(self):
        now = 10_000.0
        self._write_preview_with_mtime(age_s=0.0, now=now)
        self.assertTrue(self.mod._camera_preview_fresh_at(now))

    def test_recent_file_within_window_is_fresh(self):
        now = 10_000.0
        # Half the stale window old → still fresh.
        self._write_preview_with_mtime(
            age_s=self.mod.CAMERA_PREVIEW_STALE_S / 2.0, now=now)
        self.assertTrue(self.mod._camera_preview_fresh_at(now))

    def test_old_file_beyond_window_is_stale(self):
        now = 10_000.0
        # Comfortably past the window (writer stopped / a missed delete) → the
        # HUD must treat it as off, not show a frozen frame.
        self._write_preview_with_mtime(
            age_s=self.mod.CAMERA_PREVIEW_STALE_S + 5.0, now=now)
        self.assertFalse(self.mod._camera_preview_fresh_at(now))

    def test_exactly_at_window_boundary_is_fresh(self):
        now = 10_000.0
        # Boundary is inclusive (``<=``): a file exactly STALE_S old still counts.
        self._write_preview_with_mtime(
            age_s=self.mod.CAMERA_PREVIEW_STALE_S, now=now)
        self.assertTrue(self.mod._camera_preview_fresh_at(now))

    def test_stat_error_is_not_fresh(self):
        # An OSError out of getmtime (e.g. file vanished mid-check) → not fresh,
        # never an exception bubbling into the paint loop.
        with mock.patch.object(self.mod.os.path, "getmtime",
                               side_effect=OSError("boom")):
            self.assertFalse(self.mod._camera_preview_fresh_at(10_000.0))

    # ── config / constant sanity ─────────────────────────────────────────────
    def test_preview_path_points_into_data_dir(self):
        # The shipped default must live under data/ (gitignored) and be the
        # single dotfile the writer overwrites — never a growing folder.
        default = os.path.join(self.mod.PROJECT_DIR, "data",
                               ".hud_camera_preview.jpg")
        # Reload a pristine module to read the un-redirected default.
        fresh = _load_hud_no_pyqt(self, "jarvis_unified_hud.py",
                                  self.MOD_NAME + "_b")
        self.assertEqual(fresh.CAMERA_PREVIEW_FILE, default)
        self.assertTrue(os.path.basename(fresh.CAMERA_PREVIEW_FILE).startswith("."),
                        "preview file should be a hidden dotfile")

    def test_stale_window_is_short(self):
        # The freshness window must be small (a couple seconds) so an off camera
        # falls back to the placeholder quickly — not a long-lived frozen frame.
        self.assertGreater(self.mod.CAMERA_PREVIEW_STALE_S, 0.0)
        self.assertLessEqual(self.mod.CAMERA_PREVIEW_STALE_S, 5.0)


class _FakePixmap:
    """Stand-in for QPixmap used only to exercise _refresh_camera_preview's
    decode branch headlessly (the real QPixmap needs a Qt app). isNull() is
    driven by the bytes actually on disk so a 'half-written' file still tests the
    keep-previous-frame path."""

    def __init__(self, path):
        try:
            with open(path, "rb") as f:
                self._ok = f.read(2) == b"\xff\xd8"   # JPEG SOI marker
        except OSError:
            self._ok = False

    def isNull(self):
        return not self._ok


class UnifiedHudCameraTickTests(unittest.TestCase):
    """Cadence + change-detection contract for the dedicated fast camera tick.

    The smoothness fix gives the preview tile its OWN ~30 Hz timer (~13 fps
    until 2026-10-20), decoupled from the 500 ms HUD state poll, and makes
    ``_refresh_camera_preview`` report whether the displayed frame changed so
    that fast tick repaints ONLY on a new frame (and skips the JPEG decode
    when the file's mtime is unchanged). These tests pin that cadence and that change/skip contract.

    ``_refresh_camera_preview`` only ever touches ``self.cam_preview`` and
    ``self._cam_preview_mtime``, so we invoke it as an unbound method against a
    tiny ``SimpleNamespace`` stand-in — no QWidget, no Qt loop — and patch the
    module's ``QPixmap`` with a byte-driven fake for the decode branch.
    """

    MOD_NAME = "_ju_hud_camtick_under_test"

    def setUp(self):
        self.mod = _load_hud_no_pyqt(self, "jarvis_unified_hud.py", self.MOD_NAME)
        self.tmp = tempfile.mkdtemp(prefix="hud_cam_tick_test_")
        self.addCleanup(self._cleanup_tmp)
        self.preview = os.path.join(self.tmp, ".hud_camera_preview.jpg")
        self.mod.CAMERA_PREVIEW_FILE = self.preview

    def _cleanup_tmp(self):
        for fn in os.listdir(self.tmp):
            try:
                os.unlink(os.path.join(self.tmp, fn))
            except OSError:
                pass
        try:
            os.rmdir(self.tmp)
        except OSError:
            pass

    def _write_preview(self, *, valid=True, mtime=None):
        with open(self.preview, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0frame" if valid else b"xxhalf-written")
        if mtime is not None:
            os.utime(self.preview, (mtime, mtime))

    def _new_state(self, visible=True):
        """A minimal stand-in for the widget: the two attributes the method
        reads/writes, plus isVisible() (the 2026-07-08 fix short-circuits the
        decode while the HUD is hidden)."""
        import types
        return types.SimpleNamespace(cam_preview=None, _cam_preview_mtime=0.0,
                                     isVisible=lambda: visible)

    def _refresh(self, state):
        """Call _refresh_camera_preview as an unbound method on the stand-in."""
        return self.mod.UnifiedHud._refresh_camera_preview(state)

    # ── cadence: a dedicated, faster, decoupled camera tick ──────────────────
    def test_camera_tick_constant_exists_and_is_faster_than_state_poll(self):
        # The fix must NOT bump the whole HUD: the camera cadence is its own knob
        # and is strictly faster than the 500 ms state tick.
        self.assertTrue(hasattr(self.mod, "CAMERA_TICK_MS"))
        self.assertLess(self.mod.CAMERA_TICK_MS, self.mod.TICK_MS)

    def test_camera_tick_is_in_the_target_25_to_30_hz_band(self):
        # 2026-10-20: 33-40 ms (25-30 Hz), at least twice the ~15 fps the writer
        # reaches while the hand tracker's frame pump runs, so each new frame is
        # shown within one tick (a 75 ms poll of a 67 ms stream showed frames
        # unevenly). Pin the band so a future edit that slows it back toward
        # the old 75 ms (uneven again) or spikes it to a wasteful rate is caught.
        ms = self.mod.CAMERA_TICK_MS
        self.assertGreaterEqual(ms, 33)
        self.assertLessEqual(ms, 40)
        fps = 1000.0 / ms
        self.assertGreaterEqual(fps, 25.0)
        self.assertLessEqual(fps, 30.5)

    def test_state_poll_cadence_unchanged(self):
        # The rest of the HUD stays on the cheap 500 ms loop — the smoothness fix
        # is scoped to the camera image only.
        self.assertEqual(self.mod.TICK_MS, 500)

    # ── change-detection / mtime-skip contract ───────────────────────────────
    def test_new_frame_reports_changed(self):
        now = time.time()
        self._write_preview(valid=True, mtime=now)
        st = self._new_state()
        with mock.patch.object(self.mod, "QPixmap", _FakePixmap):
            self.assertTrue(self._refresh(st), "first fresh frame → changed")
        self.assertIsNotNone(st.cam_preview)
        self.assertEqual(st._cam_preview_mtime, now)

    def test_hidden_hud_skips_decode_entirely(self):
        # 2026-07-08 fix: while the HUD is hidden, _refresh_camera_preview must
        # skip the JPEG decode entirely — the preview writer keeps producing
        # frames based on camera state (not HUD visibility), so a hidden HUD was
        # decoding each new ~6-7fps frame only to discard it (repaint was already
        # visibility-gated). A fresh frame on disk must NOT be decoded when hidden.
        now = time.time()
        self._write_preview(valid=True, mtime=now)
        st = self._new_state(visible=False)
        pix = mock.Mock(side_effect=AssertionError("must not decode while hidden"))
        with mock.patch.object(self.mod, "QPixmap", pix):
            self.assertFalse(self._refresh(st))   # no change reported
        pix.assert_not_called()                   # decode skipped
        self.assertIsNone(st.cam_preview)

    def test_same_mtime_skips_decode_and_reports_unchanged(self):
        now = time.time()
        self._write_preview(valid=True, mtime=now)
        st = self._new_state()
        pm = mock.MagicMock(side_effect=_FakePixmap)   # counts decodes
        with mock.patch.object(self.mod, "QPixmap", pm):
            self.assertTrue(self._refresh(st))      # initial load decodes once
            self.assertEqual(pm.call_count, 1)
            # Second tick, identical mtime → must NOT re-decode and must report
            # "nothing new" so the fast tick won't repaint.
            self.assertFalse(self._refresh(st))
            self.assertEqual(pm.call_count, 1, "decode skipped when mtime unchanged")

    def test_newer_mtime_redecodes_and_reports_changed(self):
        now = time.time()
        self._write_preview(valid=True, mtime=now)
        st = self._new_state()
        pm = mock.MagicMock(side_effect=_FakePixmap)
        with mock.patch.object(self.mod, "QPixmap", pm):
            self.assertTrue(self._refresh(st))
            # Writer produced a new frame (mtime advanced) → decode again, changed.
            self._write_preview(valid=True, mtime=now + 0.1)
            self.assertTrue(self._refresh(st))
            self.assertEqual(pm.call_count, 2)
            self.assertEqual(st._cam_preview_mtime, now + 0.1)

    def test_going_stale_clears_and_reports_changed_once_then_steady(self):
        now = time.time()
        # A live frame in hand…
        self._write_preview(valid=True, mtime=now)
        st = self._new_state()
        with mock.patch.object(self.mod, "QPixmap", _FakePixmap):
            self.assertTrue(self._refresh(st))
        # …then the file goes stale (writer stopped). First post-stale tick must
        # clear to the placeholder AND report changed (so the tile repaints once);
        # subsequent ticks report no change (already off → no needless repaints).
        os.utime(self.preview,
                 (now - self.mod.CAMERA_PREVIEW_STALE_S - 5.0,) * 2)
        self.assertTrue(self._refresh(st), "clearing a shown frame → changed once")
        self.assertIsNone(st.cam_preview)
        self.assertFalse(self._refresh(st), "already off → no repaint")

    def test_absent_file_with_nothing_shown_reports_unchanged(self):
        # Camera off and tile already showing the placeholder → steady-state off
        # must not churn repaints.
        st = self._new_state()
        self.assertFalse(self._refresh(st))
        self.assertIsNone(st.cam_preview)

    def test_half_written_file_keeps_previous_frame_and_reports_unchanged(self):
        now = time.time()
        self._write_preview(valid=True, mtime=now)
        st = self._new_state()
        with mock.patch.object(self.mod, "QPixmap", _FakePixmap):
            self.assertTrue(self._refresh(st))
            prev = st.cam_preview
            # A torn read (mtime advanced but bytes not a valid JPEG yet) → keep
            # the last good frame, report unchanged, retry next tick.
            self._write_preview(valid=False, mtime=now + 0.2)
            self.assertFalse(self._refresh(st))
            self.assertIs(st.cam_preview, prev)


class UnifiedHudCameraLabelTests(unittest.TestCase):
    """2026-12-11 (LIVE.md BUG [ui]): the tile read CAMERA OFF while the Kinect
    colour camera ran at ~26 fps, because preview-file freshness was the HUD's
    only camera signal and the live rig has HUD_CAMERA_PREVIEW off. The face
    loop now publishes a frame-free heartbeat (camera_live_at / camera_kind) in
    hud_state.json; _camera_tile_label turns it into the placeholder's text.
    Pure helper, so no Qt and no widget."""

    MOD_NAME = "_ju_hud_camlabel_under_test"

    def setUp(self):
        self.mod = _load_hud_no_pyqt(self, "jarvis_unified_hud.py", self.MOD_NAME)
        self.now = 1_000_000.0

    def _label(self, hud):
        return self.mod._camera_tile_label(hud, self.now)

    def test_fresh_kinect_heartbeat_says_kinect_on_preview_off(self):
        self.assertEqual(
            self._label({"camera_live_at": self.now - 1, "camera_kind": "kinect"}),
            ("KINECT ON", "PREVIEW OFF"))

    def test_fresh_webcam_heartbeat_says_camera_on(self):
        self.assertEqual(
            self._label({"camera_live_at": self.now - 1, "camera_kind": "camera"}),
            ("CAMERA ON", "PREVIEW OFF"))

    def test_stale_window_boundary(self):
        stale = self.mod.CAMERA_HEARTBEAT_STALE_S
        self.assertEqual(
            self._label({"camera_live_at": self.now - stale,
                         "camera_kind": "kinect"})[0], "KINECT ON")
        self.assertEqual(
            self._label({"camera_live_at": self.now - stale - 0.01,
                         "camera_kind": "kinect"}),
            ("CAMERA OFF", ""))

    def test_missing_or_garbage_stamp_is_off_and_never_raises(self):
        for hud in ({}, {"camera_live_at": None}, {"camera_live_at": "abc"},
                    {"camera_live_at": 0}, {"camera_live_at": -5.0},
                    {"camera_live_at": [1, 2]}, None, "not a dict", 42):
            with self.subTest(hud=hud):
                self.assertEqual(self._label(hud), ("CAMERA OFF", ""))

    def test_stale_window_tracks_the_writer_gap(self):
        # The monolith writes at most once per 1.0 s (_HUD_CAM_HEARTBEAT_GAP);
        # the window must cover two gaps (no flicker) yet still flip to OFF
        # within a few seconds of the camera stopping.
        self.assertGreaterEqual(self.mod.CAMERA_HEARTBEAT_STALE_S, 2.0)
        self.assertLessEqual(self.mod.CAMERA_HEARTBEAT_STALE_S, 5.0)


if __name__ == "__main__":
    unittest.main()
