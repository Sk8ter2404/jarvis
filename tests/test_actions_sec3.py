"""Unit tests for SECTION 3 of core/actions.py — the ``_act_*`` action
handlers defined between lines 998 and 2086 of that module.

That band covers:

  * maintenance / lifecycle   _act_force_backup / _act_reset_memory /
                              _act_version_info / _act_run_smoke_test /
                              _act_test_each_skill / _act_forget_last_hour /
                              _act_latency_benchmark
  * music routing             _act_play_music
  * webcam awareness          _act_where_is_user / _act_see_user /
                              _act_which_monitor
  * vision capture + recall   _act_see_screen / _act_recall_screen
  * replay                    _act_replay_last_action
  * shell                     _act_run_shell
  * session recall            _act_session_memory_recall
  * changelog                 _act_read_changelog
  * overnight + upgrade        _act_start_overnight_upgrade / _act_upgrade
  * window placement          _act_open_on_monitor / _act_move_window_to_monitor
  * skill authoring           _act_create_skill

EVERYTHING external is mocked so the suite is CI-faithful (runs, never
skips, under ``tools/run_tests_ci_sim.py`` where heavy deps are blocked and
the host is made to look like Linux):

  * The ~14K-line ``bobert_companion`` monolith is NEVER imported — each
    handler reaches it through ``core.actions._bc()``, which we patch with
    ``mock.patch.object(A, "_bc", return_value=fake)`` to hand back a
    configured ``Mock``. No ``@requires_monolith``.
  * Heavy per-handler imports absent on CI (``cv2``, ``pygetwindow``,
    ``win32gui``/``win32con``) are injected as fakes into ``sys.modules``
    via ``mock.patch.dict`` so the handler body runs faithfully and the
    fake auto-restores after the test.
  * ``subprocess.run`` / ``subprocess.Popen`` / ``os.startfile`` /
    ``threading.Thread`` / ``time.sleep`` are all mocked; real hardware,
    network, processes and threads are never touched.
  * Filesystem writes go to ``tempfile`` dirs; ``time`` is frozen where the
    output depends on the clock.

Stdlib ``unittest`` + ``unittest.mock`` only (no pytest). Per-test patches
auto-restore; module-level ``core.actions`` globals are not mutated. Real
numpy is left intact (it is never imported here).
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import core.actions as A
# Light import (no heavy deps at module level): patched in the reset/forget
# tests so the REAL tiered store is never touched by this suite.
import core.long_term_memory as LTM


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _patch_bc(fake):
    """Context manager: make ``A._bc()`` return ``fake`` for the duration."""
    return mock.patch.object(A, "_bc", return_value=fake)


def _base_bc(tmpdir=None):
    """A fresh Mock standing in for the bobert_companion monolith.

    ``__file__`` is pointed at a real directory so handlers that derive
    sibling paths from ``os.path.dirname(bc.__file__)`` resolve inside a
    tempdir rather than the live project root.
    """
    bc = mock.Mock()
    root = tmpdir or tempfile.gettempdir()
    bc.__file__ = os.path.join(root, "bobert_companion.py")
    # The vision/screenshot actions consult bc.screenshot_privacy_block_reason()
    # before capturing; a bare Mock would return a truthy Mock and trip the
    # privacy refusal. Default it to "not blocked" so handlers run normally —
    # the dedicated privacy tests override this.
    bc.screenshot_privacy_block_reason.return_value = None
    # Same trap, for the LLM backend: handlers that gate on the live brain read
    # bc.AI_BACKEND, and a bare Mock hands back a truthy Mock that equals
    # nothing — so a "requires Claude" gate would refuse even under
    # @mock.patch("core.config.AI_BACKEND", "claude"). Default the fake monolith
    # to the same shipped defaults the real one boots with; tests that care
    # override them. (Actions read the LIVE backend, not core.config's boot
    # value, as of the 2026-07-14 audit — switch_llm only mutates the monolith.)
    bc.AI_BACKEND = "claude"
    bc.CLAUDE_MODEL = "claude-sonnet-5"
    bc.OLLAMA_MODEL = "gemma4:12b"
    bc._get_local_llm_model.return_value = "gemma4:12b"

    # Faithful _percam_side (label-first, look_x<=0.5=left) — the monolith's
    # canonical camera-side rule. A bare Mock would make bc._percam_side a
    # callable that returns a Mock (not "left"/"right"), silently breaking any
    # handler that now routes through it (e.g. _act_which_monitor). 2026-07-14.
    def _percam_side(cam):
        lbl = str(cam.get("label", "")).lower()
        if "left" in lbl:
            return "left"
        if "right" in lbl:
            return "right"
        return "left" if cam.get("look_x", 0.5) <= 0.5 else "right"
    bc._percam_side = _percam_side
    return bc


@contextlib.contextmanager
def _only_skill_modules(fakes):
    """Make ``sys.modules`` expose EXACTLY the given ``skill_*`` entries while
    the block runs, hiding any real ``skill_*`` modules a sibling test module
    may have registered. Non-skill modules are untouched. Everything is
    restored on exit.

    ``_act_test_each_skill`` enumerates ``sys.modules`` for names starting
    with ``skill_``; without this isolation the full-suite / ci-sim run would
    leak real skill modules into the sweep and break exact-count assertions.
    """
    removed = {k: sys.modules[k] for k in list(sys.modules)
               if k.startswith("skill_")}
    for k in removed:
        del sys.modules[k]
    sys.modules.update(fakes)
    try:
        yield
    finally:
        for k in list(fakes):
            sys.modules.pop(k, None)
        sys.modules.update(removed)


class _CaptureTrayAsync:
    """Stand-in for ``bc._tray_async(label, fn)`` that records the label and
    the submitted callable WITHOUT running it (the real one hands the work to
    a tray executor thread). Tests then invoke ``.fn()`` directly to exercise
    the closure body deterministically, in-process."""

    def __init__(self):
        self.label = None
        self.fn = None
        self.calls = 0

    def __call__(self, label, fn):
        self.calls += 1
        self.label = label
        self.fn = fn
        return None


# ===========================================================================
# _act_force_backup
# ===========================================================================
class ForceBackupTests(unittest.TestCase):
    def test_returns_immediately_and_submits_async(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        with _patch_bc(bc):
            out = A._act_force_backup()
        self.assertEqual(out, "backup started")
        self.assertEqual(tray.label, "force_backup")
        self.assertIsNotNone(tray.fn)

    def test_inner_do_missing_upgrade_script(self):
        # __file__ points at a tempdir with no upgrade_jarvis.py beside it.
        with tempfile.TemporaryDirectory() as td:
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_force_backup()
            self.assertEqual(tray.fn(), "upgrade_jarvis.py not found")

    def test_inner_do_runs_backup_and_reports_basename(self):
        with tempfile.TemporaryDirectory() as td:
            # Write a stub upgrade_jarvis.py whose backup_codebase() returns a path.
            dest = os.path.join(td, "backups", "snap_20260101.zip")
            with open(os.path.join(td, "upgrade_jarvis.py"), "w",
                      encoding="utf-8") as f:
                f.write(
                    "def backup_codebase():\n"
                    f"    return {dest!r}\n"
                )
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_force_backup()
            self.assertEqual(tray.fn(), "backup -> snap_20260101.zip")

    def test_inner_do_reports_exception(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "upgrade_jarvis.py"), "w",
                      encoding="utf-8") as f:
                f.write("def backup_codebase():\n    raise RuntimeError('disk full')\n")
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_force_backup()
            self.assertEqual(tray.fn(), "backup failed: disk full")


# ===========================================================================
# _act_reset_memory
# ===========================================================================
class ResetMemoryTests(unittest.TestCase):
    def _bc_with_memory(self, td, write_file=True):
        bc = _base_bc(td)
        bc._memory_lock = mock.MagicMock()  # supports `with`
        mem_path = os.path.join(td, "bobert_memory.json")
        if write_file:
            with open(mem_path, "w", encoding="utf-8") as f:
                f.write('{"facts": ["x"]}')
        bc.MEMORY_FILE = mem_path
        bc._empty_memory.return_value = {"facts": []}
        return bc, mem_path

    def test_backs_up_then_resets_when_file_exists(self):
        with tempfile.TemporaryDirectory() as td:
            bc, mem_path = self._bc_with_memory(td)
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all",
                                      return_value=3) as mreset:
                out = A._act_reset_memory()
            self.assertIn("memory reset (backup -> backups/memory_pre_reset_",
                          out)
            # REGRESSION (2026-07-21 audit #17): the tiered LTM store is wiped
            # in the same action and its outcome is spoken in the reply — the
            # semantic store used to survive a confirmed wipe and keep feeding
            # _ltm_context() every turn.
            mreset.assert_called_once_with()
            self.assertIn("3 long-term fact(s) cleared", out)
            bc.save_memory.assert_called_once_with({"facts": []})
            # A backup copy was actually written into backups/.
            backups = os.listdir(os.path.join(td, "backups"))
            self.assertTrue(any(b.startswith("memory_pre_reset_")
                                for b in backups))

    def test_no_file_reports_already_empty(self):
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td, write_file=False)
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                out = A._act_reset_memory()
            self.assertTrue(out.startswith("memory was already empty"))
            # Even with no bobert file, the LTM outcome is still reported.
            self.assertIn("0 long-term fact(s) cleared", out)
            bc.save_memory.assert_called_once()

    def test_copy_failure_refuses_to_wipe(self):
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            with _patch_bc(bc), \
                    mock.patch.object(A.shutil, "copy2",
                                      side_effect=OSError("perm denied")), \
                    mock.patch.object(LTM, "reset_all") as mreset:
                out = A._act_reset_memory()
            self.assertTrue(out.startswith("backup failed, refused to wipe:"))
            bc.save_memory.assert_not_called()
            # A refused bobert wipe must not go on to wipe the LTM store.
            mreset.assert_not_called()

    def test_ltm_wipe_failure_is_disclosed_never_silent(self):
        # REGRESSION (2026-07-21 audit #17): a failed semantic-store wipe must
        # be DISCLOSED in the reply — never the bare 'memory reset' success
        # line while facts.json / chroma / episodes.jsonl live on.
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all",
                                      side_effect=RuntimeError("chroma wedged")):
                out = A._act_reset_memory()
            # bobert side still succeeded and is reported…
            self.assertIn("memory reset (backup -> backups/memory_pre_reset_",
                          out)
            # …but the surviving semantic store is called out explicitly.
            self.assertIn("long-term semantic store was NOT cleared", out)
            self.assertIn("chroma wedged", out)

    def test_reset_clears_the_session_opening_record(self):
        # Review F5: a full wipe also clears "the first thing I asked you".
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            bc._forget_session_opening_since = mock.Mock(return_value=1)
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                out = A._act_reset_memory()
            bc._forget_session_opening_since.assert_called_once_with(None)
            self.assertIn("memory reset (backup -> backups/", out)
            self.assertNotIn("WARNING", out)

    def test_reset_discloses_a_record_clear_failure(self):
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            bc._forget_session_opening_since = mock.Mock(
                side_effect=RuntimeError("record wedged"))
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                out = A._act_reset_memory()
            self.assertIn("opening-utterance record was NOT cleared", out)
            self.assertIn("record wedged", out)

    # ── 2026-10-01: stores a confirmed reset left behind ──────────────────

    def test_reset_clears_the_logs_the_history_and_the_live_prompt(self):
        # B003: the session-summary index and the verbatim voice-command log
        # survived ("what did we do yesterday" still answered), and so did
        # the conversation history. B017: the live prompt kept the facts.
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                out = A._act_reset_memory()
            bc.pattern_memory.reset_conversation_logs.assert_called_once_with(
                os.path.join(td, "backups"))
            bc._forget_live_conversation.assert_called_once_with(None)
            bc._rebuild_prompt_now.assert_called_once_with()
            self.assertNotIn("WARNING", out)

    def test_reset_failures_of_the_new_stores_are_disclosed(self):
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            bc.pattern_memory.reset_conversation_logs.side_effect = \
                OSError("copy failed")
            bc._forget_live_conversation.side_effect = RuntimeError("wedged")
            bc._rebuild_prompt_now.side_effect = RuntimeError("no prompt")
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                out = A._act_reset_memory()
            self.assertIn("memory reset (backup -> backups/", out)
            self.assertIn("the session summaries and the voice-command log "
                          "were NOT cleared (copy failed)", out)
            self.assertIn("this conversation's history was NOT cleared "
                          "(wedged)", out)
            self.assertIn("the live prompt was NOT refreshed (no prompt)", out)

    def test_reset_invalidates_queued_learning_before_the_wipe_is_saved(self):
        # B018: a turn queued before the reset was learned straight back
        # into the memory just wiped.
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            order = []
            bc._learn_invalidate = mock.Mock(
                side_effect=lambda c: order.append(("invalidate", c)))
            bc.save_memory.side_effect = lambda m: order.append("save")
            with _patch_bc(bc), \
                    mock.patch.object(LTM, "reset_all", return_value=0):
                A._act_reset_memory()
            self.assertEqual(order, [("invalidate", None), "save"])

    def test_reset_bumps_the_summary_generation_before_the_purge(self):
        # 2026-10-01 (adversarial review of B003): the session-summary purge
        # ran BEFORE _forget_live_conversation bumped the summary generation,
        # so a checkpoint whose LLM call returned during the purge passed the
        # generation check and wrote the wiped session's row straight back.
        with tempfile.TemporaryDirectory() as td:
            bc, _ = self._bc_with_memory(td)
            order = []
            bc._forget_live_conversation.side_effect =                 lambda c: order.append("live")
            bc.pattern_memory.reset_conversation_logs.side_effect =                 lambda d: order.append("purge")
            with _patch_bc(bc),                     mock.patch.object(LTM, "reset_all", return_value=0):
                A._act_reset_memory()
            self.assertEqual(order, ["live", "purge"])

    def test_outer_exception_caught(self):
        bc = _base_bc()
        # _memory_lock that explodes on __enter__ triggers the outer except.
        lock = mock.MagicMock()
        lock.__enter__.side_effect = RuntimeError("lock boom")
        bc._memory_lock = lock
        bc.MEMORY_FILE = "irrelevant.json"
        with _patch_bc(bc), \
                mock.patch.object(LTM, "reset_all") as mreset:
            out = A._act_reset_memory()
        self.assertTrue(out.startswith("reset_memory failed: lock boom"))
        mreset.assert_not_called()


# ===========================================================================
# _act_version_info
# ===========================================================================
class VersionInfoTests(unittest.TestCase):
    def _write_version(self, td, payload):
        data_dir = os.path.join(td, "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, "version.json"), "w",
                  encoding="utf-8") as f:
            import json
            json.dump(payload, f)

    def test_no_version_file_uses_release_version(self):
        with tempfile.TemporaryDirectory() as td:
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_version_info()
            # release_ver comes from core.version (real, importable on CI).
            self.assertIn("I'm on version", out)
            self.assertTrue(out.endswith("sir."))

    def test_no_timestamp_field(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {})
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_version_info()
            self.assertIn("no upgrade timestamp on file", out)

    def test_unparseable_timestamp(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": "not-a-date"})
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_version_info()
            self.assertIn("last updated not-a-date", out)

    def test_version_file_mtime_overrides_stale_pipeline_date(self):
        # last_upgrade_at is written only by the self-upgrade pipeline; a
        # git-checkout release rewrites VERSION but not version.json, so the
        # spoken date went stale (live bug: v1.99.0 announced as "last
        # updated on May 30"). A VERSION file whose mtime is NEWER than
        # last_upgrade_at must win.
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": "2026-05-30T07:03:19"})
            with open(os.path.join(td, "VERSION"), "w",
                      encoding="utf-8") as f:
                f.write("9.9.9\n")   # freshly written → mtime = now
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_version_info()
            self.assertNotIn("May 30", out)     # stale date replaced
            self.assertIn("this ", out)          # same-day phrasing from mtime

    def test_stale_version_file_keeps_newer_pipeline_date(self):
        # When last_upgrade_at is NEWER than the VERSION mtime (a genuine
        # self-upgrade after the last release deploy), the pipeline date wins.
        from datetime import datetime, timedelta
        with tempfile.TemporaryDirectory() as td:
            future = (datetime.now() + timedelta(days=1)).replace(microsecond=0)
            self._write_version(td, {"last_upgrade_at": future.isoformat()})
            with open(os.path.join(td, "VERSION"), "w",
                      encoding="utf-8") as f:
                f.write("9.9.9\n")
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_version_info()
            self.assertIn("I'm on version", out)
            # tomorrow's date renders via the >now branch — just pin that the
            # mtime did NOT displace it back to "this ..." same-day phrasing
            # relative to the file write moment ("this" would only appear if
            # mtime won and now==mtime day; future date yields days_ago<0 →
            # weekday phrasing).
            self.assertNotIn("no upgrade timestamp", out)

    def test_same_day_morning_phrasing(self):
        # Freeze "now" and use a timestamp earlier the same day at 08:43.
        from datetime import datetime
        fixed_now = datetime(2026, 6, 1, 15, 0, 0)
        ts = datetime(2026, 6, 1, 8, 43, 0)
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": ts.isoformat()})
            bc = _base_bc(td)

            class _FrozenDT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return fixed_now

            with _patch_bc(bc), \
                    mock.patch("datetime.datetime", _FrozenDT):
                out = A._act_version_info()
            self.assertIn("this morning at 8:43 AM", out)

    def test_yesterday_phrasing(self):
        from datetime import datetime
        fixed_now = datetime(2026, 6, 2, 10, 0, 0)
        ts = datetime(2026, 6, 1, 20, 15, 0)  # 8:15 PM -> "evening"
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": ts.isoformat()})
            bc = _base_bc(td)

            class _FrozenDT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return fixed_now

            with _patch_bc(bc), \
                    mock.patch("datetime.datetime", _FrozenDT):
                out = A._act_version_info()
            self.assertIn("yesterday evening at 8:15 PM", out)

    def test_within_week_uses_weekday(self):
        from datetime import datetime
        fixed_now = datetime(2026, 6, 8, 10, 0, 0)   # Monday
        ts = datetime(2026, 6, 5, 13, 0, 0)          # Friday afternoon, 3 days
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": ts.isoformat()})
            bc = _base_bc(td)

            class _FrozenDT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return fixed_now

            with _patch_bc(bc), \
                    mock.patch("datetime.datetime", _FrozenDT):
                out = A._act_version_info()
            self.assertIn("Friday afternoon at 1:00 PM", out)

    def test_older_than_week_uses_month_day(self):
        from datetime import datetime
        fixed_now = datetime(2026, 6, 30, 10, 0, 0)
        ts = datetime(2026, 6, 1, 23, 30, 0)  # night
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": ts.isoformat()})
            bc = _base_bc(td)

            class _FrozenDT(datetime):
                @classmethod
                def now(cls, tz=None):
                    return fixed_now

            with _patch_bc(bc), \
                    mock.patch("datetime.datetime", _FrozenDT):
                out = A._act_version_info()
            self.assertIn("on June 01 at 11:30 PM", out)

    # -- the release's own date comes from git (2026-10-02) -----------------
    # No git release writes data/version.json, so on the live box it still
    # said 2026-05-30 four months on; the answer only looked right because the
    # VERSION mtime happened to be newer. A release is a commit that sets
    # VERSION, tagged v<VERSION>: that is the date to report.
    def _git_release(self, td, when):
        import shutil
        import subprocess
        if shutil.which("git") is None:
            self.skipTest("git not on PATH")
        env = dict(os.environ, GIT_COMMITTER_DATE=f"{int(when)} +0000",
                   GIT_AUTHOR_DATE=f"{int(when)} +0000")

        def g(*args):
            subprocess.run(["git", "-C", td, *args], check=True,
                           capture_output=True, text=True, env=env)
        g("init", "-q")
        g("config", "user.email", "t@t.com")
        g("config", "user.name", "t")
        with open(os.path.join(td, "VERSION"), "w", encoding="utf-8") as f:
            f.write("9.9.9\n")
        g("add", "VERSION")
        g("commit", "-qm", "v9.9.9")
        g("tag", "v9.9.9")

    def _frozen(self, fixed_now):
        from datetime import datetime

        class _FrozenDT(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_now
        return mock.patch("datetime.datetime", _FrozenDT)

    def test_git_release_date_beats_a_stale_pipeline_date(self):
        from datetime import datetime
        released = datetime(2026, 9, 28, 10, 0, 0)
        with tempfile.TemporaryDirectory() as td:
            self._write_version(td, {"last_upgrade_at": "2026-05-30T07:03:19"})
            self._git_release(td, released.timestamp())
            # A VERSION mtime older than the pipeline date must not decide it.
            old = datetime(2026, 5, 1, 9, 0, 0).timestamp()
            os.utime(os.path.join(td, "VERSION"), (old, old))
            bc = _base_bc(td)
            with _patch_bc(bc), self._frozen(datetime(2026, 10, 20, 12, 0, 0)):
                out = A._act_version_info()
        self.assertIn("last updated on September 28 at 10:00 AM", out)
        self.assertNotIn("May", out)

    def test_no_pipeline_file_still_reports_the_release_date(self):
        # A box with no self-upgrade history (no data/version.json) used to
        # get no date at all: "I'm on version X, sir."
        from datetime import datetime
        released = datetime(2026, 9, 28, 10, 0, 0)
        with tempfile.TemporaryDirectory() as td:
            self._git_release(td, released.timestamp())
            bc = _base_bc(td)
            with _patch_bc(bc), self._frozen(datetime(2026, 10, 20, 12, 0, 0)):
                out = A._act_version_info()
        self.assertIn("last updated on September 28 at 10:00 AM", out)

    def test_outer_exception_caught(self):
        # bc.__file__ as a non-string makes os.path.dirname raise -> outer except.
        bc = mock.Mock()
        bc.__file__ = 1234
        with _patch_bc(bc):
            out = A._act_version_info()
        self.assertTrue(out.startswith("could not read version info:"))

    def test_core_version_import_failure_uses_unknown(self):
        # Force `from core.version import __version__` to raise -> "unknown".
        with tempfile.TemporaryDirectory() as td:
            bc = _base_bc(td)  # no data/version.json -> early return branch
            real_import = __import__

            def _imp(name, *a, **k):
                if name == "core.version":
                    raise ImportError("boom")
                return real_import(name, *a, **k)

            with _patch_bc(bc), \
                    mock.patch("builtins.__import__", side_effect=_imp):
                out = A._act_version_info()
            self.assertIn("I'm on version unknown, sir.", out)


# ===========================================================================
# _act_run_smoke_test
# ===========================================================================
class RunSmokeTestTests(unittest.TestCase):
    def test_returns_running_and_submits_async(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        with _patch_bc(bc):
            out = A._act_run_smoke_test()
        self.assertEqual(out, "smoke test running")
        self.assertEqual(tray.label, "run_smoke_test")

    def test_inner_do_all_clean(self):
        with tempfile.TemporaryDirectory() as td:
            # Provide one compilable target file (bobert_companion.py).
            with open(os.path.join(td, "bobert_companion.py"), "w",
                      encoding="utf-8") as f:
                f.write("x = 1\n")
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_run_smoke_test()
            out = tray.fn()
            self.assertTrue(out.startswith("smoke test PASSED"))
            self.assertIn("1 files clean", out)

    def test_inner_do_reports_syntax_failure(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "bobert_companion.py"), "w",
                      encoding="utf-8") as f:
                f.write("def broken(:\n")  # syntax error
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_run_smoke_test()
            out = tray.fn()
            self.assertTrue(out.startswith("smoke test FAILED"))

    def test_inner_do_oserror_during_compile(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "bobert_companion.py"), "w",
                      encoding="utf-8") as f:
                f.write("ok = 1\n")
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_run_smoke_test()
            # py_compile raises OSError (e.g. unreadable file) -> reported as repr.
            import py_compile
            with mock.patch.object(py_compile, "compile",
                                   side_effect=OSError("io fail")):
                out = tray.fn()
            self.assertTrue(out.startswith("smoke test FAILED"))
            self.assertIn("OSError", out)

    def test_inner_do_outer_exception(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        with _patch_bc(bc):
            A._act_run_smoke_test()
        # Make os.path.dirname raise inside _do -> outer "errored" branch.
        with mock.patch.object(A.os.path, "dirname",
                               side_effect=RuntimeError("dirfail")):
            out = tray.fn()
        self.assertTrue(out.startswith("smoke test errored: dirfail"))

    def test_inner_do_includes_skill_files(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "bobert_companion.py"), "w",
                      encoding="utf-8") as f:
                f.write("ok = True\n")
            skills = os.path.join(td, "skills")
            os.makedirs(skills)
            with open(os.path.join(skills, "good.py"), "w",
                      encoding="utf-8") as f:
                f.write("y = 2\n")
            # _-prefixed file is skipped by the loader.
            with open(os.path.join(skills, "_private.py"), "w",
                      encoding="utf-8") as f:
                f.write("nope(\n")
            bc = _base_bc(td)
            tray = _CaptureTrayAsync()
            bc._tray_async = tray
            with _patch_bc(bc):
                A._act_run_smoke_test()
            out = tray.fn()
            self.assertTrue(out.startswith("smoke test PASSED"))
            self.assertIn("2 files clean", out)  # bobert_companion + good.py


# ===========================================================================
# _act_test_each_skill
# ===========================================================================
class TestEachSkillTests(unittest.TestCase):
    def test_announce_counts_loaded_skill_modules(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        fake_mods = {"skill_alpha": mock.Mock(), "skill_beta": mock.Mock()}
        with _patch_bc(bc), _only_skill_modules(fake_mods):
            out = A._act_test_each_skill()
        self.assertEqual(out, "testing 2 skill module(s)")
        self.assertEqual(tray.label, "test_each_skill")

    def test_inner_do_no_skills(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        # Ensure NO skill_* modules are present for the inner sweep.
        with _patch_bc(bc), _only_skill_modules({}):
            A._act_test_each_skill()
            out = tray.fn()
        self.assertEqual(out, "no skills loaded")

    def test_inner_do_ok_fail_silent_mix(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray

        ok_mod = types.ModuleType("skill_ok")
        ok_mod.selftest = lambda: True
        fail_bool = types.ModuleType("skill_failbool")
        fail_bool.selftest = lambda: False
        fail_dict = types.ModuleType("skill_faildict")
        fail_dict.selftest = lambda: {"ok": False, "why": "nope"}
        raiser = types.ModuleType("skill_raiser")
        def _boom():
            raise ValueError("kaboom")
        raiser.selftest = _boom
        silent = types.ModuleType("skill_silent")  # no selftest attr

        mods = {
            "skill_ok": ok_mod, "skill_failbool": fail_bool,
            "skill_faildict": fail_dict, "skill_raiser": raiser,
            "skill_silent": silent,
        }
        with _patch_bc(bc), _only_skill_modules(mods):
            A._act_test_each_skill()
            out = tray.fn()
        self.assertIn("1 OK", out)
        self.assertIn("3 FAIL", out)
        self.assertIn("1 no selftest", out)
        self.assertIn("failed:", out)

    def test_inner_do_skips_none_module_entry(self):
        # A skill_* key present in sys.modules but mapped to None is skipped.
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        ok_mod = types.ModuleType("skill_real")
        ok_mod.selftest = lambda: True
        mods = {"skill_real": ok_mod, "skill_phantom": None}
        with _patch_bc(bc), _only_skill_modules(mods):
            A._act_test_each_skill()
            out = tray.fn()
        # Only the real module counted; the None entry neither OK nor silent.
        self.assertIn("1 OK", out)
        self.assertIn("0 FAIL", out)
        self.assertIn("0 no selftest", out)


# ===========================================================================
# _act_forget_last_hour
# ===========================================================================
class ForgetLastHourTests(unittest.TestCase):
    _NO_LTM = {"episodes": 0, "facts": 0, "working": 0}

    def _bc(self, mem, vc_removed=0):
        bc = _base_bc()
        bc._memory_lock = mock.MagicMock()
        bc.load_memory.return_value = mem
        # bc.pattern_memory is the root memory.py module on the real monolith;
        # the handler purges memory/voice_commands.jsonl through it.
        bc.pattern_memory.forget_voice_commands_since.return_value = vc_removed
        return bc

    def _patch_ltm(self, counts=None, side_effect=None):
        """Patch core.long_term_memory.forget_since so the REAL store is
        never touched by these tests."""
        if side_effect is not None:
            return mock.patch.object(LTM, "forget_since",
                                     side_effect=side_effect)
        return mock.patch.object(LTM, "forget_since",
                                 return_value=dict(counts or self._NO_LTM))

    def test_drops_recent_topics_and_sessions(self):
        # Freeze "now"; entries carry a numeric ts (epoch). now = 1_000_000.0,
        # so the last-hour window is (996400.0, now].
        now = 1_000_000.0
        mem = {
            "topics": [
                {"date": "2026-06-01", "ts": now - 1800},   # 30 min ago -> dropped
                {"date": "2026-01-01", "ts": now - 86400},  # a day ago  -> kept
            ],
            "sessions": [
                {"date": "2026-06-01", "ts": now - 600},    # 10 min ago -> dropped
            ],
            "facts": ["durable"],
        }
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm() as mfs:
            out = A._act_forget_last_hour()
        self.assertEqual(out, "forgot 2 item(s) from the last hour")
        # Both companion stores are purged with the SAME epoch cutoff.
        mfs.assert_called_once_with(now - 3600)
        bc.pattern_memory.forget_voice_commands_since \
            .assert_called_once_with(now - 3600)
        saved = bc.save_memory.call_args[0][0]
        self.assertEqual(len(saved["topics"]), 1)
        self.assertEqual(saved["sessions"], [])
        # Facts untouched.
        self.assertEqual(saved["facts"], ["durable"])

    def test_thirty_min_dropped_two_hours_kept(self):
        # Regression for the date-only-vs-datetime lexical-compare bug: a
        # same-day entry from 30 min ago MUST be forgotten, while one from 2 h
        # ago MUST survive. The pre-fix code stored date-only ("%Y-%m-%d") and
        # compared lexically against a datetime cutoff, so it could never drop
        # a today entry.
        now = 1_700_000_000.0
        mem = {
            "topics": [
                {"date": "2026-06-07", "ts": now - 1800},   # 30 min ago -> forgotten
                {"date": "2026-06-07", "ts": now - 7200},   # 2 h ago    -> kept
            ],
            "sessions": [],
        }
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        self.assertEqual(out, "forgot 1 item(s) from the last hour")
        saved = bc.save_memory.call_args[0][0]
        self.assertEqual([t["ts"] for t in saved["topics"]], [now - 7200])

    def test_legacy_entry_without_ts_is_kept(self):
        # Entries written before the ts field default to ts=0.0 -> treated as
        # old -> never force-forgotten. Non-destructive for pre-fix memory.
        now = 1_700_000_000.0
        mem = {"topics": [{"date": "2020-01-01"}], "sessions": []}
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm() as mfs:
            out = A._act_forget_last_hour()
        self.assertEqual(out, "nothing recent enough to forget")
        bc.save_memory.assert_not_called()
        # REGRESSION (2026-07-21 audit #51): the LTM purge is NOT gated behind
        # the removed == 0 bobert result — the episode log can hold the whole
        # hour verbatim while topics/sessions have nothing recent.
        mfs.assert_called_once_with(now - 3600)

    def test_nothing_recent(self):
        now = 1_700_000_000.0
        mem = {"topics": [{"date": "2020-01-01", "ts": now - 99999}],
               "sessions": []}
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm() as mfs:
            out = A._act_forget_last_hour()
        self.assertEqual(out, "nothing recent enough to forget")
        bc.save_memory.assert_not_called()
        mfs.assert_called_once_with(now - 3600)
        bc.pattern_memory.forget_voice_commands_since \
            .assert_called_once_with(now - 3600)

    def test_ltm_purge_runs_and_reports_when_bobert_empty(self):
        # bobert_memory has nothing recent but the LTM store does: the purge
        # still runs and its counts are folded into the spoken reply.
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 5, "facts": 2,
                                 "working": 3}) as mfs:
            out = A._act_forget_last_hour()
        mfs.assert_called_once_with(now - 3600)
        self.assertEqual(
            out, "forgot 5 logged turn(s), 2 fact(s) from the last hour")
        bc.save_memory.assert_not_called()

    def test_ltm_failure_is_disclosed_not_silent(self):
        # REGRESSION (2026-07-21 audit #51): a failed LTM purge must be
        # disclosed — the bobert-side result alone must never read as a
        # complete forget while episodes.jsonl still holds the hour.
        now = 1_700_000_000.0
        mem = {"topics": [{"date": "2026-06-01", "ts": now - 600}],
               "sessions": []}
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm(side_effect=RuntimeError("episode log locked")):
            out = A._act_forget_last_hour()
        self.assertIn("forgot 1 item(s)", out)
        self.assertIn("WARNING", out)
        self.assertIn("the conversation log was NOT purged", out)
        self.assertIn("episode log locked", out)

    def test_voice_commands_purged_and_counted(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []}, vc_removed=4)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        bc.pattern_memory.forget_voice_commands_since \
            .assert_called_once_with(now - 3600)
        self.assertEqual(out, "forgot 4 voice command(s) from the last hour")

    def test_voice_command_failure_disclosed(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc.pattern_memory.forget_voice_commands_since.side_effect = \
            RuntimeError("jsonl locked")
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        self.assertTrue(out.startswith("nothing recent enough to forget"))
        self.assertIn("the voice-command log was NOT purged", out)
        self.assertIn("jsonl locked", out)

    # ── Review F5: the session's opening-utterance record ("what was the
    # first thing I asked you", v2.0.148) is an in-process conversation
    # store too. forget_last_hour used to confirm the forget and leave it,
    # so JARVIS recited the forgotten first request word for word. ──────

    @staticmethod
    def _purging_record(bc, stamps):
        """bc._forget_session_opening_since with the monolith's semantics
        (drop entries stamped at/after the cutoff; None = all; dropping the
        first REAL utterance latches bc._session_opening_lost). The helper
        itself is tested against the real monolith in
        tests/monolith/test_monolith_fast_paths.py."""
        from core import fast_paths as _fp
        bc._session_opening_lost = [False]

        def _forget(cutoff):
            keep, dropped = [], []
            for ts, t in zip(stamps, bc._session_opening_turns):
                (keep if cutoff is not None and ts < cutoff
                 else dropped).append((ts, t))
            bc._session_opening_turns[:] = [t for _ts, t in keep]
            stamps[:] = [ts for ts, _t in keep]
            if _fp.first_owner_utterance([t for _ts, t in dropped]):
                bc._session_opening_lost[0] = True
            return len(dropped)
        return mock.Mock(side_effect=_forget)

    def test_forget_purges_the_session_opening_record(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc._session_opening_turns = ["book the dentist for the checkup"]
        bc._forget_session_opening_since = self._purging_record(
            bc, [now - 600])
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 1, "facts": 0, "working": 1}):
            out = A._act_forget_last_hour()
            recall = A._act_session_memory_recall(
                "what was the first thing I asked you")
            # He goes on talking; the record may pick up a later turn.
            bc._session_opening_turns.append("turn on the desk lamp")
            later = A._act_session_memory_recall(
                "what was the first thing I asked you")
        bc._forget_session_opening_since.assert_called_once_with(now - 3600)
        self.assertEqual(out, "forgot 1 logged turn(s) from the last hour")
        self.assertNotIn("dentist", recall)
        # Changed deliberately (second review, F5/F6 residual): this said
        # "You haven't asked me anything else this session yet" — untrue,
        # he had (it was forgotten), and the next turn then became "the
        # first thing". The start is now reported as lost, and stays so.
        self.assertEqual(recall, "I no longer have the start of this session "
                                 "on record, sir.")
        self.assertEqual(later, recall)

    def test_forget_keeps_an_opening_older_than_the_hour(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc._session_opening_turns = ["what's 12 times 12"]
        bc._forget_session_opening_since = self._purging_record(
            bc, [now - 7200])
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
            recall = A._act_session_memory_recall(
                "what was the first thing I asked you")
        self.assertEqual(out, "nothing recent enough to forget")
        self.assertIn('"what\'s 12 times 12"', recall)

    def test_only_the_opening_record_had_the_hour(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc._forget_session_opening_since = mock.Mock(return_value=2)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        self.assertEqual(out, "forgot 2 recorded utterance(s) from the last "
                              "hour")

    def test_opening_record_purge_failure_is_disclosed(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc._forget_session_opening_since = mock.Mock(
            side_effect=RuntimeError("record wedged"))
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 1, "facts": 0, "working": 0}):
            out = A._act_forget_last_hour()
        self.assertTrue(out.startswith("forgot 1 logged turn(s)"))
        self.assertIn("WARNING", out)
        self.assertIn("opening-utterance record was NOT purged", out)
        self.assertIn("record wedged", out)

    # ── 2026-10-01: stores a confirmed forget left behind ─────────────────

    def test_forget_purges_the_session_summaries_and_the_live_history(self):
        # B003: the conversation history (in every LLM call, and what
        # "summarise what we talked about" reads) and the session-summary
        # index ("what did we do this afternoon") survived the forget.
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        hist = [{"role": "user", "content": "book the dentist"},
                {"role": "assistant", "content": "Booked, sir."}]
        bc.conversation_history = hist

        def _forget_live(cutoff):
            n = len(hist)
            hist.clear()
            return n
        bc._forget_live_conversation = mock.Mock(side_effect=_forget_live)
        bc.pattern_memory.forget_session_summaries_since.return_value = 1
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
            recall = A._summarise_current_conversation(
                bc, ("summarise what we talked about",))
        bc.pattern_memory.forget_session_summaries_since \
            .assert_called_once_with(now - 3600)
        bc._forget_live_conversation.assert_called_once_with(now - 3600)
        self.assertEqual(out, "forgot 1 item(s) from the last hour")
        self.assertNotIn("dentist", recall)
        bc._llm_quick.assert_not_called()

    def test_only_the_live_history_had_the_hour(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc._forget_live_conversation = mock.Mock(return_value=4)
        bc.pattern_memory.forget_session_summaries_since.return_value = 0
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        # 2026-10-01 (adversarial review): the history carries no
        # timestamps, so the WHOLE in-context conversation goes -- the reply
        # says so instead of claiming the messages were from the last hour.
        self.assertEqual(out, "cleared this conversation's context "
                              "(4 message(s)); nothing else was recent "
                              "enough to forget")

    def test_forget_bumps_the_summary_generation_before_the_purge(self):
        # 2026-10-01 (adversarial review of B003): see the reset twin.
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        order = []
        bc._forget_live_conversation = mock.Mock(
            side_effect=lambda c: order.append("live") or 0)
        bc.pattern_memory.forget_session_summaries_since.side_effect =             lambda c: order.append("purge") or 0
        with _patch_bc(bc),                 mock.patch.object(A.time, "time", return_value=now),                 self._patch_ltm():
            A._act_forget_last_hour()
        self.assertEqual(order, ["live", "purge"])

    def test_failed_summary_and_history_purges_are_disclosed(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        bc.pattern_memory.forget_session_summaries_since.side_effect = \
            RuntimeError("index locked")
        bc._forget_live_conversation = mock.Mock(
            side_effect=RuntimeError("history wedged"))
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            out = A._act_forget_last_hour()
        self.assertIn("the session summaries were NOT purged (index locked)",
                      out)
        self.assertIn("this conversation's history was NOT cleared "
                      "(history wedged)", out)

    def test_forget_rebuilds_the_live_prompt_and_discloses_a_failure(self):
        # B017: the wipe never reached the live system prompt.
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 1, "facts": 0, "working": 0}):
            out = A._act_forget_last_hour()
        bc._rebuild_prompt_now.assert_called_once_with()
        self.assertEqual(out, "forgot 1 logged turn(s) from the last hour")
        bc = self._bc({"topics": [], "sessions": []})
        bc._rebuild_prompt_now.side_effect = RuntimeError("prompt wedged")
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 1, "facts": 0, "working": 0}):
            out = A._act_forget_last_hour()
        self.assertIn("WARNING: the live prompt was NOT refreshed "
                      "(prompt wedged)", out)

    def test_forget_invalidates_queued_learning_under_the_memory_lock(self):
        # B018: turns queued for learning before the forget were extracted
        # after it and written back with ts=now.
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": []})
        order = []
        bc._memory_lock.__enter__.side_effect = lambda *a: order.append("lock")
        bc._learn_invalidate = mock.Mock(
            side_effect=lambda c: order.append(("invalidate", c)))
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm():
            A._act_forget_last_hour()
        self.assertEqual(order[:2], ["lock", ("invalidate", now - 3600)])

    def test_facts_learned_in_the_hour_leave_the_prompt_memory_too(self):
        # B019: the LTM purge dropped the hour's facts and the reply counted
        # them, while bobert_memory.json -- every prompt -- kept them.
        now = 1_700_000_000.0
        mem = {"topics": [], "sessions": [],
               "facts": ["User likes jazz", "user's sister lives in Denver"],
               "projects": ["Building a birdhouse"]}
        bc = self._bc(mem)
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 0, "facts": 2, "working": 0,
                                 "fact_texts": [
                                     "User's sister lives in Denver",
                                     "Building a birdhouse"]}):
            out = A._act_forget_last_hour()
        saved = bc.save_memory.call_args[0][0]
        self.assertEqual(saved["facts"], ["User likes jazz"])
        self.assertEqual(saved["projects"], [])
        self.assertEqual(out, "forgot 2 fact(s) from the last hour")

    def test_facts_copied_into_ltm_in_the_hour_stay_in_the_prompt_memory(self):
        # 2026-10-01 (adversarial review of B019): REAL forget_since. A
        # backfill run (or a migration re-run at boot) gives OLD
        # bobert_memory facts a fresh created_at; a forget within the hour
        # then deleted them from bobert_memory.json too, with no backup.
        now = 1_700_000_000.0
        mem = {"topics": [], "sessions": [],
               "facts": ["User's birthday is March 3", "User likes jazz",
                         "User's sister lives in Denver"], "projects": []}
        facts = {
            fid: {"id": fid, "text": text, "source": src, "tags": [],
                  "created_at": now - 300, "updated_at": now - 300}
            for fid, text, src in (
                ("bf", "User's birthday is March 3", "bobert_memory_backfill"),
                ("mg", "User likes jazz", "bobert_memory_migration"),
                ("mm", "User's sister lives in Denver", "merge_memory"))}
        bc = self._bc(mem)
        with tempfile.TemporaryDirectory() as td, _patch_bc(bc),                 mock.patch.object(A.time, "time", return_value=now),                 mock.patch.object(LTM, "ensure_loaded"),                 mock.patch.object(LTM, "_facts", facts),                 mock.patch.object(LTM, "_working", []),                 mock.patch.object(LTM, "_EPISODE_LOG",
                                  os.path.join(td, "episodes.jsonl")),                 mock.patch.object(LTM, "_chroma_delete"),                 mock.patch.object(LTM, "_save_facts_locked"),                 mock.patch.object(LTM, "_rebuild_bm25_locked"):
            out = A._act_forget_last_hour()
        self.assertEqual(sorted(facts), ["bf", "mg"])
        saved = bc.save_memory.call_args[0][0]
        self.assertEqual(saved["facts"], ["User's birthday is March 3",
                                          "User likes jazz"])
        self.assertEqual(out, "forgot 1 fact(s) from the last hour")

    def test_a_failed_prompt_memory_fact_removal_is_disclosed(self):
        now = 1_700_000_000.0
        bc = self._bc({"topics": [], "sessions": [], "facts": ["x"]})
        bc.save_memory.side_effect = RuntimeError("store locked")
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=now), \
                self._patch_ltm({"episodes": 0, "facts": 1, "working": 0,
                                 "fact_texts": ["x"]}):
            out = A._act_forget_last_hour()
        self.assertNotIn("1 fact(s)", out)
        self.assertIn("the facts learned in the last hour were NOT removed "
                      "from my main memory (store locked)", out)

    def test_exception_caught(self):
        bc = _base_bc()
        bc._memory_lock = mock.MagicMock()
        bc.load_memory.side_effect = RuntimeError("mem broke")
        with _patch_bc(bc), \
                mock.patch.object(A.time, "strftime", return_value="x"), \
                mock.patch.object(A.time, "localtime"), \
                mock.patch.object(A.time, "time", return_value=0.0), \
                self._patch_ltm() as mfs:
            out = A._act_forget_last_hour()
        self.assertTrue(out.startswith("forget_last_hour failed: mem broke"))
        mfs.assert_not_called()


# ===========================================================================
# memory-wipe actions must cover the LTM store — source-scan invariant
# ===========================================================================
class MemoryWipeCoversLtmInvariantTests(unittest.TestCase):
    """Guard for the stale-duplicate bug class behind the 2026-07-21 audit
    (#17 reset_memory, #51 forget_last_hour): a memory-wiping action that
    touches only bobert_memory.json silently leaves the tiered LTM store
    (facts.json + chroma + episodes.jsonl) feeding the prompt. Every
    forget/reset action in core/actions.py must therefore reference
    ``long_term_memory`` — or carry an explicit ``# ltm-exempt: <reason>``
    comment — so the NEXT wipe action added can't quietly skip the store."""

    def test_every_forget_or_reset_action_references_ltm(self):
        import ast
        import inspect
        import re

        src_path = inspect.getsourcefile(A)
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src)
        seen = set()
        offenders = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("_act_"):
                continue
            if not re.search(r"forget|reset_memory|wipe_memory", node.name):
                continue
            seen.add(node.name)
            seg = ast.get_source_segment(src, node) or ""
            if "long_term_memory" not in seg and "# ltm-exempt:" not in seg:
                offenders.append(node.name)
        self.assertEqual(
            offenders, [],
            f"memory-wipe action(s) {offenders} never reference "
            "core.long_term_memory — purge the LTM store too, or mark the "
            "function with an explicit '# ltm-exempt: <reason>' comment")
        # Sanity: the scan actually matched the two known wipe actions (if
        # this fails, the regex or the action names drifted and the guard
        # is scanning nothing).
        self.assertIn("_act_reset_memory", seen)
        self.assertIn("_act_forget_last_hour", seen)


# ===========================================================================
# _act_latency_benchmark
# ===========================================================================
class LatencyBenchmarkTests(unittest.TestCase):
    def test_returns_running_and_submits_async(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        with _patch_bc(bc):
            out = A._act_latency_benchmark()
        self.assertEqual(out, "latency benchmark running")
        self.assertEqual(tray.label, "latency_benchmark")

    def test_inner_do_reports_latency(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        bc._llm_quick.return_value = "pong\nextra"
        # time.time first call = t0, second = t0 + 0.05s -> 50ms.
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", side_effect=[100.0, 100.05]):
            A._act_latency_benchmark()
            out = tray.fn()
        self.assertIn("50ms", out)
        self.assertIn("reply='pong'", out)

    def test_inner_do_handles_exception(self):
        bc = _base_bc()
        tray = _CaptureTrayAsync()
        bc._tray_async = tray
        bc._llm_quick.side_effect = RuntimeError("backend down")
        with _patch_bc(bc), \
                mock.patch.object(A.time, "time", return_value=0.0):
            A._act_latency_benchmark()
            out = tray.fn()
        self.assertTrue(out.startswith("latency_benchmark failed: backend down"))


# ===========================================================================
# _act_play_music
# ===========================================================================
class PlayMusicTests(unittest.TestCase):
    # The local iTunes library/COM is GONE: play_music now routes to the
    # browser apple_music action (music.apple.com). The dead _play_music_core
    # is never the primary path. These pin that pre-Phase-A path
    # (MUSIC_PHASE_A_YOUTUBE False); Phase A is tests/test_music_phase_a.py.
    def setUp(self):
        p = mock.patch("core.config.MUSIC_PHASE_A_YOUTUBE", False, create=True)
        p.start()
        self.addCleanup(p.stop)

    def test_empty_arg_prompts(self):
        bc = _base_bc()
        with _patch_bc(bc):
            out = A._act_play_music("   ")
        self.assertIn("format: play_music", out)

    def test_routes_to_apple_music(self):
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_apple_music",
                                  return_value="streamed via apple music") as am:
            out = A._act_play_music("Smooth Criminal")
        self.assertEqual(out, "streamed via apple music")
        am.assert_called_once_with("Smooth Criminal")
        bc._play_music_core.assert_not_called()

    def test_field_prefix_stripped_before_routing(self):
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_apple_music",
                                  return_value="ok") as am:
            A._act_play_music("artist: Michael Jackson")
        am.assert_called_once_with("Michael Jackson")
        bc._play_music_core.assert_not_called()

    def test_song_prefix_stripped(self):
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_apple_music", return_value="ok") as am:
            A._act_play_music("song:Earth Song")
        am.assert_called_once_with("Earth Song")

    def test_library_prefix_honest_note_then_streams(self):
        # `library:` used to force the dead local library; now it says so and
        # streams via Apple Music instead. Must NOT call _play_music_core.
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_apple_music",
                                  return_value="Queueing Earth Song on Apple Music.") as am:
            out = A._act_play_music("library: Earth Song")
        am.assert_called_once_with("Earth Song")
        self.assertIn("no longer available", out)
        self.assertIn("Queueing Earth Song", out)
        bc._play_music_core.assert_not_called()

    def test_never_calls_dead_com_core(self):
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_apple_music", return_value="ok"):
            A._act_play_music("Thriller")
        bc._play_music_core.assert_not_called()


# ===========================================================================
# _act_where_is_user
# ===========================================================================
class WhereIsUserTests(unittest.TestCase):
    def _cams(self):
        return [
            {"index": 0, "label": "left cam", "look_x": 0.2},
            {"index": 1, "label": "right cam", "look_x": 0.8},
        ]

    def _bc(self, last_seen=None, errors=None, error_at=None):
        bc = _base_bc()
        bc._camera_state_lock = mock.MagicMock()
        bc._camera_last_seen = last_seen or {}
        bc._camera_last_read_error = errors or {}
        bc._camera_last_read_error_at = error_at or {}
        return bc

    def test_no_cameras_configured(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch.object(A, "_bc", return_value=bc), \
                mock.patch("core.config.CAMERAS", []):
            out = A._act_where_is_user()
        self.assertEqual(out, "no cameras configured")

    def test_visible_to_all_cameras(self):
        now = 10_000.0
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 1.5})
        with _patch_bc(bc), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_where_is_user()
        self.assertIn("visible to ALL cameras", out)
        self.assertIn("sees user NOW", out)

    def test_visible_to_only_one(self):
        now = 10_000.0
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 50.0})
        with _patch_bc(bc), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_where_is_user()
        self.assertIn("visible only to: left cam", out)
        self.assertIn("no face for 50s", out)

    def test_not_visible_with_io_error_detail(self):
        now = 10_000.0
        bc = self._bc(
            last_seen={},
            errors={0: "MSMF read fail"},
            error_at={0: now - 4.0},
        )
        with _patch_bc(bc), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_where_is_user()
        self.assertIn("NOT currently visible", out)
        self.assertIn("never seen user", out)
        self.assertIn("I/O issue", out)
        self.assertIn("MSMF read fail", out)

    def test_recent_but_stale_face(self):
        now = 10_000.0
        # 5s ago -> "saw user 5.0s ago" branch (age < 10).
        bc = self._bc(last_seen={0: now - 5.0, 1: now - 5.0})
        with _patch_bc(bc), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_where_is_user()
        self.assertIn("saw user 5.0s ago", out)
        # neither within 3s -> not visible summary
        self.assertIn("NOT currently visible", out)


# ===========================================================================
# _act_see_screen
# ===========================================================================
class SeeScreenTests(unittest.TestCase):
    def _bc(self, budget_used=0, budget_max=3):
        bc = _base_bc()
        st = types.SimpleNamespace(used=budget_used)
        bc._see_screen_budget_state = st
        bc.SEE_SCREEN_BUDGET_PER_INTENT = budget_max
        # default: no monitor prefix, return question unchanged
        bc._parse_monitor_prefix.side_effect = lambda q: (None, q)
        return bc

    def test_budget_exhausted_refuses(self):
        bc = self._bc(budget_used=3, budget_max=3)
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"middle": (0, 0, 100, 100)}):
            out = A._act_see_screen("what's on screen")
        self.assertIn("budget for this intent is exhausted", out)
        bc.take_all_monitor_screenshots.assert_not_called()

    def test_privacy_blocklist_refuses_before_capture(self):
        # A focused window matched SCREENSHOT_PRIVACY_BLOCKLIST: see_screen
        # must speak the refusal and never capture or spend the budget.
        bc = self._bc()
        bc.screenshot_privacy_block_reason.return_value = "1password"
        bc.SCREENSHOT_PRIVACY_REFUSAL = "REFUSED-PRIVATE"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"m": (0, 0, 100, 100)}):
            out = A._act_see_screen("what's on screen")
        self.assertEqual(out, "REFUSED-PRIVATE")
        bc.take_all_monitor_screenshots.assert_not_called()
        bc.take_screenshot.assert_not_called()
        # budget untouched
        self.assertEqual(bc._see_screen_budget_state.used, 0)

    def test_all_monitors_capture(self):
        bc = self._bc()
        bc.take_all_monitor_screenshots.return_value = {"middle": b"PNG"}
        bc.ask_vision_multi.return_value = "a desktop"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS",
                           {"middle": (0, 0, 100, 100)}):
            out = A._act_see_screen("describe")
        self.assertEqual(out, "a desktop")
        bc.ask_vision_multi.assert_called_once()
        bc._push_screen_context.assert_called_once()
        # budget incremented
        self.assertEqual(bc._see_screen_budget_state.used, 1)

    def test_all_monitors_no_capture(self):
        bc = self._bc()
        bc.take_all_monitor_screenshots.return_value = {}
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"middle": (0, 0, 1, 1)}):
            out = A._act_see_screen("")
        self.assertEqual(out, "could not capture any monitor")

    def test_single_monitor_path(self):
        bc = self._bc()
        bc._parse_monitor_prefix.side_effect = lambda q: ("left", "what is here")
        bc.take_screenshot.return_value = b"PNG"
        bc.ask_vision.return_value = "left monitor content"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS",
                           {"left": (0, 0, 1, 1), "middle": (0, 0, 1, 1)}):
            out = A._act_see_screen("left what is here")
        self.assertEqual(out, "left monitor content")
        bc.take_screenshot.assert_called_once_with(monitor="left")
        bc._push_screen_context.assert_called_once()

    def test_single_monitor_capture_fail(self):
        bc = self._bc()
        bc._parse_monitor_prefix.side_effect = lambda q: ("right", "q")
        bc.take_screenshot.return_value = None
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"right": (0, 0, 1, 1)}):
            out = A._act_see_screen("right q")
        self.assertEqual(out, "could not capture screen")

    def test_empty_question_defaults(self):
        # When the parsed question is blank, the default prompt is used.
        bc = self._bc()
        bc._parse_monitor_prefix.side_effect = lambda q: (None, "")
        bc.take_all_monitor_screenshots.return_value = {"m": b"PNG"}
        bc.ask_vision_multi.return_value = "ok"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"m": (0, 0, 1, 1)}):
            A._act_see_screen("")
        q_used = bc.ask_vision_multi.call_args[0][0]
        self.assertIn("Describe in detail", q_used)

    # Live 2026-10-01 20:45: "read this page for me and see if there's any
    # issues" → [ACTION: screenshot] then [ACTION: see_screen, <the saved file
    # name>]; vision answered "you haven't provided the image file ..." and the
    # chain re-captured until its depth cap.
    def _asked(self, raw, user_text=""):
        bc = self._bc()
        bc._turn_user_text.return_value = user_text
        bc.take_all_monitor_screenshots.return_value = {"m": b"PNG"}
        bc.ask_vision_multi.return_value = "ok"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"m": (0, 0, 1, 1)}):
            A._act_see_screen(raw)
        return bc.ask_vision_multi.call_args[0][0]

    def test_a_file_name_is_never_the_question(self):
        said = "Jarvis read this page for me and see if there's any issues"
        for raw in ("screenshot_20261001_204510.png",
                    "C:\\JARVIS\\screenshots\\screenshot_20261001_204510.png",
                    "screenshot_20261001_204510", "page.jpg", "  shot.PNG. "):
            with self.subTest(raw=raw):
                q = self._asked(raw, said)
                self.assertNotIn(".png", q.lower())
                self.assertNotIn("screenshot_2026", q)
                self.assertIn("read this page", q)

    def test_a_file_name_with_no_turn_text_gets_the_default(self):
        q = self._asked("screenshot_20261001_204510.png", "")
        self.assertIn("Describe in detail", q)
        self.assertIn("wrong", q)

    def test_real_questions_pass_through(self):
        for raw in ("what's on screen", "is the png export button greyed out",
                    "read the error in the dialog", "what does page.jpg show in the title"):
            with self.subTest(raw=raw):
                self.assertEqual(self._asked(raw, "anything"), raw)

    def test_a_non_string_turn_text_is_ignored(self):
        bc = self._bc()
        bc._turn_user_text.side_effect = RuntimeError("no frame")
        bc.take_all_monitor_screenshots.return_value = {"m": b"PNG"}
        bc.ask_vision_multi.return_value = "ok"
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", {"m": (0, 0, 1, 1)}):
            A._act_see_screen("screenshot_20261001_204510.png")
        self.assertIn("Describe in detail", bc.ask_vision_multi.call_args[0][0])


# ===========================================================================
# _act_replay_last_action
# ===========================================================================
class ReplayLastActionTests(unittest.TestCase):
    def _bc(self, history, destructive=None):
        bc = _base_bc()
        bc._action_history_lock = mock.MagicMock()
        # record_action_history always stamps "at"; a fixture entry without
        # one is taken as just-run (replay refuses stale entries, 2026-10-01).
        for entry in history:
            entry.setdefault("at", time.time())
        bc._action_history = history
        bc._DESTRUCTIVE_REPLAY_ACTIONS = set(destructive or
                                             ["close_window", "kill_process"])
        # The monolith's one runner and one rule (2026-10-05): a plain run,
        # and no action here is a self-voiced one that did its own talking.
        bc._run_draft_gated = lambda name, arg, fn: fn(arg)
        bc._self_voiced_did_talk = lambda name, result: False
        return bc

    def test_no_history(self):
        bc = self._bc([])
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "no previous action to replay")

    def test_destructive_refused(self):
        bc = self._bc([{"action": "kill_process", "arg": "notepad"}])
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertIn("refusing to replay destructive action 'kill_process'",
                      out)

    def test_action_no_longer_registered(self):
        bc = self._bc([{"action": "ghost", "arg": ""}])
        bc.ACTIONS = {}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "cannot replay 'ghost' — action no longer registered")

    def test_replay_success_no_arg(self):
        bc = self._bc([{"action": "screenshot", "arg": ""}])
        fn = mock.Mock(return_value="captured screen")
        bc.ACTIONS = {"screenshot": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        fn.assert_called_once_with("")
        self.assertEqual(out, "replayed screenshot: captured screen")

    def test_replay_of_a_look_says_the_answer(self):
        bc = self._bc([{"action": "see_user", "arg": "what am I holding?"}])
        fn = mock.Mock(return_value="[local-vision] You are holding a can of Coke."
                                    "\n\n[gaze: currently looking at the right monitor]")
        bc.ACTIONS = {"see_user": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        fn.assert_called_once_with("what am I holding?")
        self.assertEqual(out, "You are holding a can of Coke.")

    def test_replay_of_a_look_that_failed_says_so(self):
        bc = self._bc([{"action": "see_user", "arg": "what am I holding?"}])
        bc.ACTIONS = {"see_user": mock.Mock(
            return_value="failed to look: no cameras configured"
                         "\n\n[gaze: user not currently in view]")}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "I couldn't get a look just now, sir, so I won't guess.")

    def test_replay_with_monitor_substitution(self):
        bc = self._bc([{"action": "see_screen", "arg": "middle"}])
        fn = mock.Mock(return_value="looked left")
        bc.ACTIONS = {"see_screen": fn}
        bc._substitute_monitor_in_arg.return_value = "left"
        with _patch_bc(bc):
            out = A._act_replay_last_action("left")
        bc._substitute_monitor_in_arg.assert_called_once_with(
            "see_screen", "middle", "left")
        fn.assert_called_once_with("left")
        self.assertIn("on monitor left", out)

    def test_replay_exception(self):
        bc = self._bc([{"action": "boom", "arg": ""}])
        fn = mock.Mock(side_effect=RuntimeError("nope"))
        bc.ACTIONS = {"boom": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "replay of 'boom' failed: nope")

    def test_long_head_truncated(self):
        bc = self._bc([{"action": "see_screen", "arg": ""}])
        fn = mock.Mock(return_value="x" * 300)
        bc.ACTIONS = {"see_screen": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertIn("...", out)
        # head capped at ~160 chars + prefix.
        self.assertLessEqual(len(out), 200)

    def test_non_string_result_coerced(self):
        bc = self._bc([{"action": "count", "arg": ""}])
        fn = mock.Mock(return_value=42)
        bc.ACTIONS = {"count": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "replayed count: 42")

    # B032 (2026-10-01): replay had no age limit and called a draft sender
    # directly, past the read-back gate.
    def test_stale_action_is_not_replayed(self):
        bc = self._bc([{"action": "set_timer", "arg": "5 minutes",
                        "at": time.time() - 3600}])
        fn = mock.Mock(return_value="timer set")
        bc.ACTIONS = {"set_timer": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        fn.assert_not_called()
        self.assertIn("nothing recent to replay", out)

    def test_recent_action_still_replays(self):
        bc = self._bc([{"action": "set_timer", "arg": "5 minutes",
                        "at": time.time() - 30}])
        fn = mock.Mock(return_value="timer set")
        bc.ACTIONS = {"set_timer": fn}
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        fn.assert_called_once_with("5 minutes")
        self.assertEqual(out, "replayed set_timer: timer set")

    # 2026-10-05: the replay runs the action through the monolith's one
    # runner (_run_draft_gated - a self-voiced action's readiness wait and
    # honest line), like every other path that runs an action it was handed.
    def test_replay_runs_through_the_one_runner(self):
        bc = self._bc([{"action": "desk_chat", "arg": "phones"}])
        fn = mock.Mock(return_value="ran")
        bc.ACTIONS = {"desk_chat": fn}
        seen = []
        bc._run_draft_gated = lambda n, a, f: seen.append((n, a, f)) or f(a)
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(seen, [("desk_chat", "phones", fn)])
        fn.assert_called_once_with("phones")
        self.assertEqual(out, "replayed desk_chat: ran")

    def test_a_self_voiced_replay_that_talked_adds_nothing(self):
        # It voiced itself; its result is bookkeeping, never read aloud.
        bc = self._bc([{"action": "desk_chat", "arg": ""}])
        bc.ACTIONS = {"desk_chat": mock.Mock(
            return_value="Chat finished: 3 lines, done.")}
        bc._self_voiced_did_talk = lambda n, r: n == "desk_chat"
        with _patch_bc(bc):
            out = A._act_replay_last_action()
        self.assertEqual(out, "")

    def test_a_terminal_failure_is_handed_back_whole(self):
        # Already the owner's sentence (a self-voiced run that said nothing
        # included): every caller voices it word for word - never
        # "replayed x: failed (final): ...".
        from core.failure_markers import TERMINAL_FAILURE_PREFIX as T
        line = "I'm afraid the chat didn't start, sir."
        bc = self._bc([{"action": "desk_chat", "arg": ""}])
        bc.ACTIONS = {"desk_chat": mock.Mock(return_value=T + line)}
        with _patch_bc(bc):
            out = A._act_replay_last_action("left")
        self.assertEqual(out, T + line)

    def test_draft_send_is_never_replayed(self):
        for name in ("send_draft", "send_vip_reply", "confirm_pending_draft"):
            with self.subTest(name=name):
                bc = self._bc([{"action": name, "arg": ""}])
                fn = mock.Mock(return_value="sent")
                bc.ACTIONS = {name: fn}
                with _patch_bc(bc):
                    out = A._act_replay_last_action()
                fn.assert_not_called()
                self.assertIn(f"refusing to replay '{name}'", out)


# ===========================================================================
# _act_run_shell
# ===========================================================================
class RunShellTests(unittest.TestCase):
    def _bc(self):
        bc = _base_bc()
        bc._SHELL_FORBIDDEN_PATTERNS = ["rm -rf", "format c:"]
        bc.RUN_SHELL_TIMEOUT_SEC = 30
        bc.RUN_SHELL_OUTPUT_MAX_CHARS = 100
        return bc

    def test_empty_command(self):
        bc = self._bc()
        with _patch_bc(bc):
            out = A._act_run_shell("   ")
        self.assertEqual(out, "format: run_shell, <command>")

    def test_blocklisted_command_refused(self):
        bc = self._bc()
        with _patch_bc(bc):
            out = A._act_run_shell("rm -rf /")
        self.assertIn("REFUSED", out)
        self.assertIn("destructive-commands blocklist", out)

    def test_success_output(self):
        bc = self._bc()
        result = types.SimpleNamespace(returncode=0, stdout="hello\n", stderr="")
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result) as run:
            out = A._act_run_shell("echo hello")
        self.assertIn("exit code: 0", out)
        self.assertIn("stdout:\nhello", out)
        # PowerShell invocation shape preserved.
        argv = run.call_args[0][0]
        self.assertEqual(argv[0], "powershell")
        self.assertIn("echo hello", argv)

    def test_stderr_and_exit_code(self):
        bc = self._bc()
        result = types.SimpleNamespace(returncode=1, stdout="", stderr="bad cmd")
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result):
            out = A._act_run_shell("dosomething")
        self.assertIn("exit code: 1", out)
        self.assertIn("stderr:\nbad cmd", out)
        # 2026-10-16 live: a failed shell move was acknowledged as done. The
        # result must read as a failure to core.failure_markers.
        from core.failure_markers import FAILURE_MARKERS
        self.assertTrue(any(m in out.lower() for m in FAILURE_MARKERS), out)

    def test_a_clean_exit_is_not_a_failure(self):
        bc = self._bc()
        result = types.SimpleNamespace(returncode=0, stdout="moved 1 file", stderr="")
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result):
            out = A._act_run_shell("dosomething")
        from core.failure_markers import FAILURE_MARKERS
        self.assertFalse(any(m in out.lower() for m in FAILURE_MARKERS), out)

    def test_no_output(self):
        bc = self._bc()
        result = types.SimpleNamespace(returncode=0, stdout="  ", stderr="")
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result):
            out = A._act_run_shell("Set-Nothing")
        self.assertIn("(no output)", out)

    def test_output_truncated(self):
        bc = self._bc()
        big = "a" * 250
        result = types.SimpleNamespace(returncode=0, stdout=big, stderr="")
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result):
            out = A._act_run_shell("dump")
        self.assertIn("truncated", out)
        self.assertIn("250 chars total", out)

    def test_timeout(self):
        bc = self._bc()
        exc = A.subprocess.TimeoutExpired(cmd="x", timeout=30)
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", side_effect=exc):
            out = A._act_run_shell("Start-Sleep 999")
        self.assertIn("timed out after 30s", out)

    def test_powershell_not_found(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run",
                                  side_effect=FileNotFoundError()):
            out = A._act_run_shell("whatever")
        self.assertIn("powershell.exe not on PATH", out)

    def test_generic_exception(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run",
                                  side_effect=RuntimeError("weird")):
            out = A._act_run_shell("whatever")
        self.assertTrue(out.startswith("run_shell failed: weird"))

    def test_stderr_truncated(self):
        bc = self._bc()
        big_err = "e" * 250
        result = types.SimpleNamespace(returncode=1, stdout="", stderr=big_err)
        with _patch_bc(bc), \
                mock.patch.object(A.subprocess, "run", return_value=result):
            out = A._act_run_shell("noisy")
        self.assertIn("stderr:", out)
        self.assertIn("truncated", out)
        self.assertIn("250 chars total", out)

    def test_missing_create_no_window_constant_falls_back(self):
        # On the Linux CI host subprocess.CREATE_NO_WINDOW is absent; the
        # handler must swallow the AttributeError and use creationflags=0.
        # Force that path here regardless of host by deleting the attribute
        # (and ensuring os.name looks like Windows so the branch is entered).
        bc = self._bc()
        result = types.SimpleNamespace(returncode=0, stdout="ok", stderr="")
        had = hasattr(A.subprocess, "CREATE_NO_WINDOW")
        saved = getattr(A.subprocess, "CREATE_NO_WINDOW", None)
        if had:
            del A.subprocess.CREATE_NO_WINDOW
        try:
            with _patch_bc(bc), \
                    mock.patch.object(A.os, "name", "nt"), \
                    mock.patch.object(A.subprocess, "run",
                                      return_value=result) as run:
                out = A._act_run_shell("echo ok")
            self.assertIn("exit code: 0", out)
            # creationflags fell back to 0 after the AttributeError.
            self.assertEqual(run.call_args.kwargs["creationflags"], 0)
        finally:
            if had:
                A.subprocess.CREATE_NO_WINDOW = saved


# ===========================================================================
# _act_see_user  (imports cv2 -> injected fake)
# ===========================================================================
class _FakeCv2(types.ModuleType):
    def __init__(self, ok=True):
        super().__init__("cv2")
        self._ok = ok

    def imencode(self, ext, frame):
        class _Buf:
            def tobytes(self):
                return b"PNGDATA"
        return self._ok, _Buf()


class SeeUserTests(unittest.TestCase):
    def _bc(self, **kw):
        bc = _base_bc()
        bc._camera_state_lock = mock.MagicMock()
        bc._camera_last_seen = kw.get("last_seen", {})
        bc._camera_latest_frame = kw.get("latest_frame", {})
        bc._camera_last_frame_at = kw.get("last_frame_at", {})
        bc._camera_last_read_error = kw.get("last_err", {})
        bc.ask_vision.return_value = "a person at a desk"
        return bc

    def _frame(self):
        # Frame stand-in: only needs a .copy() returning itself.
        f = mock.Mock()
        f.copy.return_value = f
        return f

    def test_no_cameras(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", []):
            out = A._act_see_user()
        self.assertEqual(out, "failed to look: no cameras configured")
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", []), \
                mock.patch.multiple("core.config", CAMERA_ASK_ROUTE=False,
                                    LOOK_RETRY_ROUTE=False, CAMERA_CLAIM_CHECK=False):
            self.assertEqual(A._act_see_user(), "no cameras configured")

    def test_no_frames_with_last_error(self):
        bc = self._bc(last_err={2: "device busy"})
        cams = [{"index": 2, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams):
            out = A._act_see_user()
        self.assertTrue(out.startswith("failed to look: "), out)
        self.assertIn("no webcam frames available yet", out)
        self.assertIn("device busy", out)

    def test_no_frames_no_error(self):
        bc = self._bc()
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams):
            out = A._act_see_user()
        self.assertTrue(out.startswith("failed to look: "), out)
        self.assertIn("face tracker may not have started", out)

    def test_describes_user_from_best_frame(self):
        frame = self._frame()
        bc = self._bc(
            last_seen={0: 5000.0},
            latest_frame={0: frame},
            last_frame_at={0: 9999.5},
        )
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user()
        # Frame age ~0.5s -> no stale note appended.
        self.assertEqual(out, "a person at a desk")
        bc.ask_vision.assert_called_once()

    def test_a_frame_too_old_to_be_now_is_no_look(self):
        frame = self._frame()
        bc = self._bc(
            last_seen={0: 0.0},
            latest_frame={0: frame},
            last_frame_at={0: 9400.0},   # 600s old
            last_err={0: "timeout"},
        )
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user("what am I holding?")
        self.assertEqual(out, "failed to look: the camera isn't giving a current "
                              "picture (the last frame is 600s old)")
        bc.ask_vision.assert_not_called()

    def test_vision_unavailable_is_a_failed_look(self):
        frame = self._frame()
        bc = self._bc(last_seen={0: 5000.0}, latest_frame={0: frame},
                      last_frame_at={0: 9999.5})
        bc.ask_vision.return_value = "(local vision unavailable - Ollama not reachable)"
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user("what am I holding?")
        self.assertEqual(
            out, "failed to look: local vision unavailable - Ollama not reachable")

    def test_stale_frame_appends_note(self):
        frame = self._frame()
        bc = self._bc(
            last_seen={0: 0.0},
            latest_frame={0: frame},
            last_frame_at={0: 9980.0},   # 20s old -> stale note, still answered
            last_err={0: "timeout"},
        )
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user()
        self.assertIn("a person at a desk", out)
        self.assertIn("frame is", out)
        self.assertIn("last read error: timeout", out)

    def test_encode_failure(self):
        frame = self._frame()
        bc = self._bc(last_seen={0: 5000.0}, latest_frame={0: frame},
                      last_frame_at={0: 9999.0})
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2(ok=False)}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user()
        self.assertEqual(out, "failed to encode webcam frame")

    def test_frame_dict_has_none_value(self):
        # best_idx resolves via the latest_frame fallback, but the stored
        # frame is None -> "no frame cached for that camera".
        bc = self._bc(last_seen={}, latest_frame={0: None})
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_see_user()
        self.assertEqual(out, "failed to look: no frame cached for that camera")

    def test_custom_camera_hint_used_as_question(self):
        frame = self._frame()
        bc = self._bc(last_seen={0: 5000.0}, latest_frame={0: frame},
                      last_frame_at={0: 9999.5})
        cams = [{"index": 0, "label": "cam", "look_x": 0.5}]
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", cams), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            A._act_see_user("are they smiling?")
        self.assertEqual(bc.ask_vision.call_args[0][0], "are they smiling?")


# ===========================================================================
# _act_which_monitor  (imports cv2 -> injected fake)
# ===========================================================================
class WhichMonitorTests(unittest.TestCase):
    def _cams(self):
        return [
            {"index": 0, "label": "left", "look_x": 0.2},
            {"index": 1, "label": "right", "look_x": 0.8},
        ]

    def _bc(self, last_seen=None, frames=None):
        bc = _base_bc()
        bc._camera_state_lock = mock.MagicMock()
        bc._camera_last_seen = last_seen or {}
        bc._camera_latest_frame = frames or {}
        return bc

    def test_no_monitors(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS", {}):
            out = A._act_which_monitor()
        self.assertIn("no MONITORS configured", out)

    def test_not_visible(self):
        bc = self._bc(last_seen={})
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS", {"middle": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_which_monitor()
        self.assertIn("not visible to any camera", out)

    def test_left_only(self):
        now = 10_000.0
        bc = self._bc(last_seen={0: now - 1.0})
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS",
                           {"left": (0, 0, 1, 1), "right": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("facing LEFT monitor (left)", out)

    def test_right_only(self):
        now = 10_000.0
        bc = self._bc(last_seen={1: now - 1.0})
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS", {"right": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("facing RIGHT monitor (right)", out)

    def test_both_no_top_monitor(self):
        now = 10_000.0
        frame = mock.Mock(); frame.copy.return_value = frame
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 1.0},
                      frames={0: frame})
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS", {"middle": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("middle/forward (top monitor not configured)", out)

    def test_both_top_configured_vision_says_up(self):
        now = 10_000.0
        frame = mock.Mock(); frame.copy.return_value = frame
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 1.0},
                      frames={0: frame})
        bc.ask_vision.return_value = "UP"
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS",
                           {"top": (0, 0, 1, 1), "middle": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("facing TOP monitor (head tilted up)", out)

    def test_both_top_configured_vision_says_forward(self):
        now = 10_000.0
        frame = mock.Mock(); frame.copy.return_value = frame
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 1.0},
                      frames={0: frame})
        bc.ask_vision.return_value = "FORWARD"
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2()}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS",
                           {"top": (0, 0, 1, 1), "middle": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("facing MIDDLE monitor (looking forward)", out)

    def test_both_top_configured_but_encode_fails(self):
        now = 10_000.0
        frame = mock.Mock(); frame.copy.return_value = frame
        bc = self._bc(last_seen={0: now - 1.0, 1: now - 1.0},
                      frames={0: frame})
        with _patch_bc(bc), \
                mock.patch.dict(sys.modules, {"cv2": _FakeCv2(ok=False)}), \
                mock.patch("core.config.CAMERAS", self._cams()), \
                mock.patch("core.config.MONITORS",
                           {"top": (0, 0, 1, 1), "middle": (0, 0, 1, 1)}), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_which_monitor()
        self.assertIn("couldn't check head tilt", out)


# ===========================================================================
# _act_session_memory_recall
# ===========================================================================
class SessionMemoryRecallTests(unittest.TestCase):
    def _bc(self):
        bc = _base_bc()
        bc.pattern_memory = mock.Mock()
        return bc

    def test_recall_failure_from_index(self):
        bc = self._bc()
        bc.pattern_memory.get_session_summaries.side_effect = RuntimeError("io")
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did we do")
        self.assertTrue(out.startswith("session recall failed: io"))

    def test_no_sessions_uses_window_description(self):
        bc = self._bc()
        bc.pattern_memory.get_session_summaries.return_value = []
        bc.pattern_memory.describe_window.return_value = "for yesterday"
        with _patch_bc(bc):
            out = A._act_session_memory_recall("yesterday")
        self.assertIn("no recollection for yesterday", out)

    def test_synthesises_via_llm(self):
        bc = self._bc()
        bc.pattern_memory.get_session_summaries.return_value = [
            {"date": "2026-05-31", "day": "Saturday", "hour_started": 20,
             "hour_ended": 22, "summary": "debugged the TTS pipeline"},
        ]
        bc._llm_quick.return_value = "  Yesterday evening, sir, you debugged TTS.  "
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did I do last night")
        self.assertEqual(out, "Yesterday evening, sir, you debugged TTS.")
        # The context block fed to the LLM includes the formatted session line.
        user_msg = bc._llm_quick.call_args.kwargs["user"]
        self.assertIn("Saturday 2026-05-31 20:00-22:00", user_msg)
        self.assertIn("debugged the TTS pipeline", user_msg)

    def test_llm_exception(self):
        bc = self._bc()
        bc.pattern_memory.get_session_summaries.return_value = [
            {"date": "2026-05-31", "summary": "stuff"}]
        bc._llm_quick.side_effect = RuntimeError("llm down")
        with _patch_bc(bc):
            out = A._act_session_memory_recall("q")
        self.assertTrue(out.startswith("session recall LLM call failed: llm down"))

    def test_llm_returns_empty(self):
        bc = self._bc()
        bc.pattern_memory.get_session_summaries.return_value = [
            {"date": "2026-05-31", "summary": "stuff"}]
        bc._llm_quick.return_value = "   "
        with _patch_bc(bc):
            out = A._act_session_memory_recall("q")
        self.assertIn("recalled 1 session(s) but the recall LLM returned nothing",
                      out)

    # ── "what did I just ask you" (live bug 2026-09-29) ─────────────────
    # The LLM path appends the CURRENT utterance to conversation_history and
    # then emits the action, so the newest user entry is the question being
    # asked, not the one to recall. The action used to hand it to the session
    # index + LLM, which answered "You just asked me what you had previously
    # asked me, sir."

    @staticmethod
    def _llm_path_history(current):
        return [
            {"role": "assistant", "content": "Good afternoon, sir."},
            {"role": "user", "content": "Jarvis, open the project notes."},
            {"role": "assistant", "content": "Opening them now, sir."},
            {"role": "user", "content": current},
            {"role": "assistant",
             "content": f"One moment, sir. [ACTION: session_memory_recall, "
                        f"{current}]"},
        ]

    def test_just_asked_recalls_the_prior_utterance_not_the_current_one(self):
        bc = self._bc()
        bc.conversation_history = self._llm_path_history(
            "what did I just ask you")
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did I just ask you")
        self.assertEqual(out, 'You asked me: "open the project notes", sir.')
        bc.pattern_memory.get_session_summaries.assert_not_called()
        bc._llm_quick.assert_not_called()

    def test_paraphrased_current_turn_is_still_skipped(self):
        # The owner's words are not one of the strict phrasings, but the
        # current turn is recorded (the action token follows it): skip it.
        bc = self._bc()
        bc.conversation_history = self._llm_path_history(
            "hmm, which thing did I bring up before this one")
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what was my last question")
        self.assertEqual(out,
                         'Your last question was: "open the project notes", '
                         'sir.')

    def test_just_asked_with_no_earlier_turn_says_so(self):
        bc = self._bc()
        bc.conversation_history = [
            {"role": "user", "content": "what did I just ask you"},
            {"role": "assistant",
             "content": "[ACTION: session_memory_recall, what did I just ask "
                        "you]"},
        ]
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did I just ask you")
        self.assertEqual(out, "You haven't asked me anything else in this "
                              "conversation yet, sir.")

    def test_pre_llm_path_keeps_the_newest_entry(self):
        # Chain resolver / controlled mode: the current utterance is not in
        # the history yet, so the newest user entry IS the prior one.
        bc = self._bc()
        bc.conversation_history = [
            {"role": "user", "content": "open the project notes"},
            {"role": "assistant", "content": "Opening them now, sir."},
        ]
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did I just say")
        self.assertEqual(out, 'You said: "open the project notes", sir.')

    # ── "what was the first thing I asked you" (live v2.0.140) ──────────
    # The action said it had no access. It now reads the session's opening
    # owner utterances the monolith records (bc._session_opening_turns),
    # never the trimmed / handoff-seeded conversation_history.

    def test_first_thing_asked_comes_from_the_session_record(self):
        bc = self._bc()
        bc._session_opening_turns = ["Jarvis", "what's 12 times 12",
                                     "open the project notes"]
        bc.conversation_history = self._llm_path_history(
            "what was the first thing I asked you in this conversation")
        with _patch_bc(bc):
            out = A._act_session_memory_recall(
                "the first thing the user asked in this conversation")
        self.assertEqual(out, 'The first thing you asked me this session '
                              'was: "what\'s 12 times 12", sir.')
        bc.pattern_memory.get_session_summaries.assert_not_called()
        bc._llm_quick.assert_not_called()

    def test_first_thing_from_his_own_words_with_a_bare_token(self):
        bc = self._bc()
        bc._session_opening_turns = ["what's 12 times 12"]
        bc._turn_in_progress = [True]
        bc._last_user_text = ["what did I ask you first"]
        with _patch_bc(bc):
            out = A._act_session_memory_recall("")
        self.assertIn('"what\'s 12 times 12"', out)

    def test_first_thing_with_nothing_earlier_says_so(self):
        bc = self._bc()
        bc._session_opening_turns = ["what was the first thing I asked"]
        with _patch_bc(bc):
            out = A._act_session_memory_recall(
                "what was the first thing I asked")
        self.assertEqual(out, "You haven't asked me anything else this "
                              "session yet, sir.")

    def test_first_thing_worked_on_today_still_uses_the_session_index(self):
        # Review F3: any "first thing" in the argument took the utterance
        # record, so work-history questions that reached the session index
        # in v2.0.140 got the first spoken utterance instead. The second
        # review found the same for what JARVIS or a third party said first
        # (the asker could be "you" / "they" / anyone): the reply recited the
        # OWNER's first utterance. Base v2.0.140 sent all of them here.
        for q in ("what was the first thing I worked on today",
                  "what was the first thing we did today",
                  "the first thing you said to me today",
                  "what did you tell me first",
                  "what the doctor said first",
                  "first question you asked me today"):
            with self.subTest(q=q):
                bc = self._bc()
                bc._session_opening_turns = ["what's 12 times 12"]
                bc.pattern_memory.get_session_summaries.return_value = [
                    {"date": "2026-09-29", "summary": "sorted the garden "
                                                      "planner"}]
                bc._llm_quick.return_value = (
                    "Earlier today, sir, you sorted the garden planner.")
                with _patch_bc(bc):
                    out = A._act_session_memory_recall(q)
                self.assertEqual(out, "Earlier today, sir, you sorted the "
                                      "garden planner.")
                bc.pattern_memory.get_session_summaries.assert_called_once()
                self.assertNotIn("12 times 12", out)

    def test_first_thing_never_recalls_the_current_question(self):
        # Review F4: main() records the turn BEFORE dispatch, so right after
        # a start the question being asked can be the record's only real
        # entry. Its own words slip past the recall detectors (the last
        # phrasing below still does), the LLM's argument hits the loose one,
        # and the action named the CURRENT question as the first thing.
        for current in ("what did I ask you at the start of today",
                        "what's the earliest thing I asked you today",
                        "hmm, which thing did I bring up at the very "
                        "beginning"):
            with self.subTest(current=current):
                bc = self._bc()
                bc._session_opening_turns = ["Jarvis", current]
                bc._turn_in_progress = [True]
                bc._last_user_text = [current]
                with _patch_bc(bc):
                    out = A._act_session_memory_recall(
                        "the first thing the user asked today")
                self.assertEqual(out, "You haven't asked me anything else "
                                      "this session yet, sir.")

    def test_first_thing_after_a_handoff_never_claims_nothing_was_asked(self):
        # Review F6 (action path): the record holds only the current
        # question, the history a previous process's tail + this turn.
        current = "what was the first thing I asked you today"
        bc = self._bc()
        bc._session_opening_turns = [current]
        bc._turn_in_progress = [True]
        bc._last_user_text = [current]
        bc.conversation_history = [
            {"role": "user", "content": "set a timer for ten minutes"},
            {"role": "assistant", "content": "Timer set, sir."},
        ] + self._llm_path_history(current)[3:]
        with _patch_bc(bc):
            out = A._act_session_memory_recall(current)
        self.assertEqual(out, "I no longer have the start of this session "
                              "on record, sir.")

    def test_first_thing_after_the_start_was_lost_names_no_later_turn(self):
        # Second review (F5/F6 residual): once a forget / reset purged the
        # start (or a handoff came without it) the monolith latches
        # bc._session_opening_lost; the record may hold a LATER utterance,
        # which must never be recited as the first thing he asked.
        bc = self._bc()
        bc._session_opening_turns = ["turn on the desk lamp"]
        bc._session_opening_lost = [True]
        with _patch_bc(bc):
            out = A._act_session_memory_recall(
                "what was the first thing I asked you")
        self.assertEqual(out, "I no longer have the start of this session "
                              "on record, sir.")
        # Only the real latch counts (a bare Mock attribute never does).
        bc = self._bc()
        bc._session_opening_turns = ["turn on the desk lamp"]
        with _patch_bc(bc):
            out = A._act_session_memory_recall(
                "what was the first thing I asked you")
        self.assertIn('"turn on the desk lamp"', out)

    def test_first_thing_yesterday_still_uses_the_session_index(self):
        bc = self._bc()
        bc._session_opening_turns = ["what's 12 times 12"]
        bc.pattern_memory.get_session_summaries.return_value = []
        bc.pattern_memory.describe_window.return_value = "for yesterday"
        with _patch_bc(bc):
            out = A._act_session_memory_recall(
                "what was the first thing I asked you yesterday")
        self.assertIn("no recollection for yesterday", out)

    def test_earlier_sessions_still_use_the_session_index(self):
        bc = self._bc()
        bc.conversation_history = self._llm_path_history(
            "what did I ask you yesterday")
        bc.pattern_memory.get_session_summaries.return_value = []
        bc.pattern_memory.describe_window.return_value = "for yesterday"
        with _patch_bc(bc):
            out = A._act_session_memory_recall("what did I ask you yesterday")
        self.assertIn("no recollection for yesterday", out)
        bc.pattern_memory.get_session_summaries.assert_called_once()


# ===========================================================================
# _act_recall_screen
# ===========================================================================
class RecallScreenTests(unittest.TestCase):
    """2026-10-05: recall_screen answers from the screen timeline (TEXT,
    with times) and never re-asks the vision model who / what something
    was (live 00:29:49 that invented "the Kai Cenat video"). Only a VISUAL
    follow-up re-examines the last cached look, labelled as such."""

    def setUp(self):
        import tempfile, shutil
        self.td = tempfile.mkdtemp(prefix="recall_tl_")
        self.addCleanup(shutil.rmtree, self.td, True)
        env = mock.patch.dict(os.environ, {"JARVIS_DATA_DIR": self.td})
        env.start()
        self.addCleanup(env.stop)
        from core import screen_timeline as T
        self.tl = T.Timeline(os.path.join(self.td, "screen_timeline.db"))
        p = mock.patch.object(T, "get", return_value=self.tl)
        p.start()
        self.addCleanup(p.stop)

    def _bc(self, recent=()):
        bc = _base_bc()
        bc._recent_screen_contexts.return_value = list(recent)
        bc._format_screen_age.side_effect = lambda age: f"{int(age)}s ago"
        bc._turn_user_text.return_value = ""
        return bc

    def test_nothing_recorded_says_so(self):
        bc = self._bc()
        with _patch_bc(bc), mock.patch("builtins.print"):
            out = A._act_recall_screen("what was that video?")
        self.assertIn("no record", out)
        bc.ask_vision.assert_not_called()
        bc.ask_vision_multi.assert_not_called()

    def test_recorded_rows_come_back_with_times(self):
        now = 1_000_000.0
        self.tl.add_now(ts=now - 120, monitor="middle", hwnd=5,
                        process="chrome.exe", title="Home - YouTube",
                        url="https://www.youtube.com/", source="scene",
                        text="I Survived 7 Days In An Abandoned City")
        bc = self._bc()
        with _patch_bc(bc), mock.patch("builtins.print"), \
                mock.patch.object(A.time, "time", return_value=now):
            out = A._act_recall_screen("what was that video on the middle "
                                       "monitor")
        self.assertIn("Recorded", out)
        self.assertIn("I Survived 7 Days In An Abandoned City", out)
        self.assertIn("middle", out)
        bc.ask_vision.assert_not_called()

    def test_a_name_question_never_asks_the_model(self):
        # The live failure: "the one that was on screen" -> the model was
        # re-asked and named a video that never existed.
        entry = {"ts": 9_950.0, "monitor": None, "answer": "old",
                 "images": {"left": b"P1", "right": b"P2"}}
        bc = self._bc([entry])
        with _patch_bc(bc), mock.patch("builtins.print"):
            A._act_recall_screen("which video was on screen?")
        bc.ask_vision.assert_not_called()
        bc.ask_vision_multi.assert_not_called()

    def test_a_visual_followup_uses_the_cached_look_and_says_so(self):
        entry = {"ts": 9_950.0, "monitor": "left", "answer": "old",
                 "images": {"left": b"PNG"}}
        bc = self._bc([entry])
        bc.ask_vision.return_value = "red"
        with _patch_bc(bc), mock.patch("builtins.print"), \
                mock.patch.object(A.time, "time", return_value=10_000.0):
            out = A._act_recall_screen("what colour was the button?")
        self.assertIn("reduced snapshot", out)
        self.assertIn("red", out)


# ===========================================================================
# _act_read_changelog
# ===========================================================================
class ReadChangelogTests(unittest.TestCase):
    def _write_changelog(self, td, text):
        with open(os.path.join(td, "CHANGELOG.md"), "w", encoding="utf-8") as f:
            f.write(text)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_read_changelog()
        self.assertEqual(out, "I don't have a changelog file yet, sir.")

    def test_no_version_headers(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(td, "just some prose, no headers")
            bc = _base_bc(td)
            with _patch_bc(bc):
                out = A._act_read_changelog()
        self.assertEqual(out, "The changelog is empty, sir.")

    def test_summarises_latest_entry(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(
                td,
                "## v1.2.0\n- added voice cloning\n- fixed 3 bugs\n\n"
                "## v1.1.0\n- old stuff\n")
            bc = _base_bc(td)
            bc._llm_quick.return_value = "  Added voice cloning and fixed bugs.  "
            with _patch_bc(bc):
                out = A._act_read_changelog()
        # A bare Mock's _speak does not return True, so the version line was
        # NOT voiced early and leads the reply instead.
        self.assertEqual(out, "I'm on version 1.2.0, sir. "
                              "Added voice cloning and fixed bugs.")
        # Default: single entry -> 'entry' singular in the system prompt.
        sys_prompt = bc._llm_quick.call_args[0][0]
        self.assertIn("CHANGELOG.md entry", sys_prompt)

    def test_release_history_wins_over_the_pipeline_changelog(self):
        # CHANGELOG.md is the self-upgrade pipeline's log (stuck at v1.0.17);
        # "what's new" must read the tracked release history first.
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(td, "## v1.0.17 — 2026-05-30\n- overnight stuff\n")
            os.makedirs(os.path.join(td, "docs"))
            with open(os.path.join(td, "docs", "RELEASE_HISTORY.md"), "w",
                      encoding="utf-8") as f:
                f.write("# Release history\n\n## v3.0.0 (2026-10-27)\n\nVersion 3.\n\n"
                        "## v2.0.231 (2026-10-26)\n\nFixes.\n")
            bc = _base_bc(td)
            bc._llm_quick.return_value = "Version 3 is out."
            with _patch_bc(bc):
                out = A._act_read_changelog()
        self.assertEqual(out, "I'm on version 3.0.0, sir. Version 3 is out.")
        user = bc._llm_quick.call_args[0][1]
        self.assertIn("## v3.0.0", user)
        self.assertNotIn("v1.0.17", user)
        self.assertNotIn("v2.0.231", user)          # only the newest entry

    def test_history_request_pulls_three(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(
                td,
                "## v3\n- c\n\n## v2\n- b\n\n## v1\n- a\n")
            bc = _base_bc(td)
            bc._llm_quick.return_value = "recent summary"
            with _patch_bc(bc):
                out = A._act_read_changelog("what changed lately")
        self.assertEqual(out, "I'm on version 3, sir. recent summary")
        sys_prompt = bc._llm_quick.call_args[0][0]
        self.assertIn("entries", sys_prompt)  # plural
        user = bc._llm_quick.call_args[0][1]
        self.assertIn("## v3", user)
        self.assertIn("## v1", user)

    def test_long_entry_opens_file(self):
        # BOTH launchers are faked: os.startfile (the win32 branch) and
        # subprocess.Popen (the POSIX xdg-open branch, which ci-sim's Linux
        # simulation takes). Only startfile used to be, so under ci-sim this
        # test ran a REAL `xdg-open <file>` - absent on the Windows box, so it
        # failed quietly and passed; the hermetic guard now refuses it.
        with tempfile.TemporaryDirectory() as td:
            big = "## v9\n" + ("detail line\n" * 1000)  # > 6000 chars
            self._write_changelog(td, big)
            bc = _base_bc(td)
            with _patch_bc(bc), \
                    mock.patch.object(A.os, "startfile", create=True) as sf, \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_read_changelog()
            self.assertIn("opened CHANGELOG.md", out)
            # Exactly one (faked) launch, of the changelog, on either branch.
            self.assertEqual(sf.call_count + popen.call_count, 1)
            if sf.called:
                opened = sf.call_args[0][0]
            else:
                self.assertEqual(popen.call_args[0][0][0], "xdg-open")
                opened = popen.call_args[0][0][1]
            self.assertEqual(os.path.basename(opened), "CHANGELOG.md")

    def test_long_entry_posix_xdg_open(self):
        # On a non-win32 host the long-entry branch shells out to xdg-open.
        with tempfile.TemporaryDirectory() as td:
            big = "## v9\n" + ("detail line\n" * 1000)
            self._write_changelog(td, big)
            bc = _base_bc(td)
            with _patch_bc(bc), \
                    mock.patch.object(A.sys, "platform", "linux"), \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_read_changelog()
            popen.assert_called_once()
            self.assertEqual(popen.call_args[0][0][0], "xdg-open")
            self.assertIn("opened CHANGELOG.md", out)

    def test_long_entry_open_failure_swallowed(self):
        # If the opener raises, the except is swallowed and the pointer still
        # returns.
        with tempfile.TemporaryDirectory() as td:
            big = "## v9\n" + ("detail line\n" * 1000)
            self._write_changelog(td, big)
            bc = _base_bc(td)
            with _patch_bc(bc), \
                    mock.patch.object(A.sys, "platform", "linux"), \
                    mock.patch.object(A.subprocess, "Popen",
                                      side_effect=OSError("no xdg")):
                out = A._act_read_changelog()
            self.assertIn("opened CHANGELOG.md", out)

    def test_outer_read_exception(self):
        # open() raising after the existence check hits the outer except.
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(td, "## v1\n- a\n")
            bc = _base_bc(td)
            with _patch_bc(bc), \
                    mock.patch("builtins.open",
                               side_effect=OSError("read denied")):
                out = A._act_read_changelog()
        self.assertTrue(out.startswith("could not read the changelog: read denied"))

    def test_llm_summary_failure(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(td, "## v1\n- a\n")
            bc = _base_bc(td)
            bc._llm_quick.side_effect = RuntimeError("llm boom")
            with _patch_bc(bc):
                out = A._act_read_changelog()
        self.assertTrue(out.startswith("could not summarise the changelog: llm boom"))

    def test_llm_empty_summary_falls_back_to_path(self):
        with tempfile.TemporaryDirectory() as td:
            self._write_changelog(td, "## v1\n- a\n")
            bc = _base_bc(td)
            bc._llm_quick.return_value = "   "
            with _patch_bc(bc):
                out = A._act_read_changelog()
        self.assertIn("the full", out)
        # v3.0.8 H1: voiced verbatim, so the file is named, not its path.
        self.assertIn("notes are in CHANGELOG.md", out)
        self.assertNotIn(td, out)


class WhatsNewVersionFirstTests(unittest.TestCase):
    """Live 2026-10-28 17:58 "Jarvis, what's new with you?": no version, the
    v3.0.4 fixes told as features ("I have updated the system to include
    morning greetings and printer status updates, sir"), first_play 8253 ms
    because the summariser ran before anything was said."""

    _HISTORY = (
        "# Release history\n\nEvery tagged release, newest first.\n\n"
        "## v3.0.5 (2026-10-28)\n\n'Pass it over to Claude' and the RAM "
        "answer, from this afternoon's live log. 'Why is the RAM so high?' "
        "no longer answers 'All systems nominal' at 92 percent.\n\n"
        "## v3.0.4 (2026-10-28)\n\nMorning greeting and printer speech. The "
        "morning greeting no longer opens with the Amazon tracker's sign-in "
        "command.\n")

    def _run(self, td, speak_result=True, flag=True):
        os.makedirs(os.path.join(td, "docs"))
        with open(os.path.join(td, "docs", "RELEASE_HISTORY.md"), "w",
                  encoding="utf-8") as f:
            f.write(self._HISTORY)
        bc = _base_bc(td)
        spoke = __import__("threading").Event()
        seen = {}

        def _speak(line):
            seen.setdefault("spoken", []).append(line)
            spoke.set()
            return speak_result

        def _llm(system, user, **kw):
            # Waits (bounded) for the version line: on the old order - the
            # summary first, speech only after the action - it is never set.
            seen["version_said_first"] = spoke.wait(timeout=2.0)
            seen["system"] = system
            return "The RAM question no longer answers 'all systems nominal'."

        bc._speak.side_effect = _speak
        bc._llm_quick.side_effect = _llm
        with _patch_bc(bc), \
                mock.patch("core.config.WHATS_NEW_VERSION_FIRST", flag,
                           create=True):
            out = A._act_read_changelog()
        return out, seen

    def test_version_line_voiced_while_the_summary_is_written(self):
        with tempfile.TemporaryDirectory() as td:
            out, seen = self._run(td)
        self.assertEqual(seen["spoken"], ["I'm on version 3.0.5, sir."])
        self.assertTrue(seen["version_said_first"])
        # Voiced already, so the reply is the summary alone (no repeat).
        self.assertEqual(out, "The RAM question no longer answers "
                              "'all systems nominal'.")

    def test_fixes_are_said_as_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            _, seen = self._run(td)
        self.assertIn("FIXES", seen["system"])
        self.assertIn("never describe a fix as a new feature", seen["system"])
        self.assertIn("do not repeat it", seen["system"])
        self.assertNotIn("Call out new capabilities by name", seen["system"])

    def test_muted_speech_keeps_the_version_in_the_reply(self):
        with tempfile.TemporaryDirectory() as td:
            out, seen = self._run(td, speak_result=None)
        self.assertTrue(out.startswith("I'm on version 3.0.5, sir. "), out)

    def test_flag_off_speaks_nothing_early(self):
        with tempfile.TemporaryDirectory() as td:
            out, seen = self._run(td, flag=False)
        self.assertNotIn("spoken", seen)
        self.assertTrue(out.startswith("I'm on version 3.0.5, sir. "), out)

    def test_version_line_helpers(self):
        self.assertEqual(A._changelog_version_line(self._HISTORY),
                         "I'm on version 3.0.5, sir.")
        self.assertEqual(A._changelog_version_line("## v1.0.17 — 2026-05-30"),
                         "I'm on version 1.0.17, sir.")
        self.assertEqual(A._changelog_version_line("no headers"), "")
        self.assertEqual(A._changelog_version_line(None), "")
        self.assertEqual(A._with_version_line("", "body", False), "body")
        self.assertEqual(A._with_version_line("V.", "body", True), "body")
        self.assertEqual(A._with_version_line("V.", "body", False), "V. body")


# ===========================================================================
# _act_start_overnight_upgrade
# ===========================================================================
class StartOvernightUpgradeTests(unittest.TestCase):
    def test_refuses_and_stays_awake_when_upgrades_are_off(self):
        # 2026-09-30 audit: with OVERNIGHT_UPGRADE_ENABLED = False the engine
        # thread never starts, yet tray "Run Upgrade Now" slept JARVIS and wrote
        # an 8 h .overnight_active flag that re-armed sleep across restarts.
        with tempfile.TemporaryDirectory() as td:
            flag = os.path.join(td, ".overnight_active")
            bc = _base_bc(td)
            bc.OVERNIGHT_UPGRADE_ENABLED = False
            bc._overnight_run_now = mock.Mock()
            bc._sleep_mode = [False]
            bc.OVERNIGHT_FLAG_FILE = flag
            with _patch_bc(bc):
                out = A._act_start_overnight_upgrade()
            self.assertIn("switched off", out)
            self.assertIn("staying awake", out)
            self.assertFalse(bc._sleep_mode[0])
            bc._overnight_run_now.set.assert_not_called()
            self.assertFalse(os.path.exists(flag))
            bc._write_hud_state.assert_not_called()

    def test_config_default_is_the_fallback(self):
        # A monolith without the global falls back to core.config (shipped off).
        import types
        bc = types.SimpleNamespace(_overnight_run_now=mock.Mock(),
                                   _sleep_mode=[False],
                                   OVERNIGHT_FLAG_FILE=os.path.join(
                                       tempfile.gettempdir(), "never_written"),
                                   _write_hud_state=mock.Mock())
        with _patch_bc(bc), \
                mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", False):
            out = A._act_start_overnight_upgrade()
        self.assertIn("switched off", out)
        self.assertFalse(bc._sleep_mode[0])
        bc._overnight_run_now.set.assert_not_called()

    def test_arms_engine_and_writes_flag(self):
        with tempfile.TemporaryDirectory() as td:
            flag = os.path.join(td, ".overnight_active")
            bc = _base_bc(td)
            bc.OVERNIGHT_UPGRADE_ENABLED = True
            bc._overnight_run_now = mock.Mock()
            bc._sleep_mode = [False]
            bc.OVERNIGHT_FLAG_FILE = flag
            with _patch_bc(bc), \
                    mock.patch.object(A.time, "time", return_value=1000.0), \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_start_overnight_upgrade()
            # goodnight = standby + an idea cycle (proposals). It starts NO run.
            popen.assert_not_called()
            self.assertIn("draft some improvement ideas", out)
            self.assertIn("nothing gets changed without your say-so", out)
            bc._overnight_run_now.set.assert_called_once()
            self.assertTrue(bc._sleep_mode[0])
            # Flag file written with the expiry epoch.
            with open(flag, encoding="utf-8") as f:
                self.assertEqual(f.read(), str(1000.0 + 8 * 3600))
            bc._write_hud_state.assert_called_once()

    def test_flag_write_failure_is_swallowed(self):
        bc = _base_bc()
        bc.OVERNIGHT_UPGRADE_ENABLED = True
        bc._overnight_run_now = mock.Mock()
        bc._sleep_mode = [False]
        # Point the flag at a path that can't be opened for writing.
        bc.OVERNIGHT_FLAG_FILE = os.path.join(
            tempfile.gettempdir(), "no_such_dir_xyz", "flag")
        with _patch_bc(bc):
            out = A._act_start_overnight_upgrade()
        # Still returns the success line; the engine was armed regardless.
        self.assertIn("draft some improvement ideas", out)
        bc._overnight_run_now.set.assert_called_once()


# ===========================================================================
# _act_open_on_monitor  (imports pygetwindow -> injected fake)
# ===========================================================================
class _FakeWindow:
    def __init__(self, title, width=800, height=600):
        self.title = title
        self.width = width
        self.height = height
        self.moved_to = None
        self.maximized = False
        self.restored = False

    def restore(self):
        self.restored = True

    def moveTo(self, x, y):
        self.moved_to = (x, y)

    def maximize(self):
        self.maximized = True


def _fake_gw(windows, appear_after_snapshot=True):
    """Fake ``pygetwindow`` module. ``getAllWindows`` returns ``windows``.

    With ``appear_after_snapshot`` (the realistic default) the FIRST call —
    which the handler uses to snapshot ``titles_before`` — returns an empty
    list, so the windows count as freshly-opened (``is_new``) on subsequent
    polling calls and the matcher picks them up."""
    mod = types.ModuleType("pygetwindow")
    state = {"calls": 0}

    def _all():
        state["calls"] += 1
        if appear_after_snapshot and state["calls"] == 1:
            return []
        return list(windows)

    mod.getAllWindows = _all
    return mod


def _clock(start=100.0, step=0.1):
    """An auto-incrementing stand-in for ``time.time``: each call returns the
    previous value plus ``step``. Lets the ``_act_open_on_monitor`` polling
    loop run without exhausting a fixed ``side_effect`` list. A small ``step``
    keeps the clock under the 15s deadline so a window that already matches is
    found on the first iteration; a large ``step`` blows past the deadline so
    the no-match path exits promptly."""
    state = {"t": start - step}

    def _now():
        state["t"] += step
        return state["t"]

    return _now


class OpenOnMonitorTests(unittest.TestCase):
    MONS = {"left": (0, 0, 1920, 1080), "right": (1920, 0, 1920, 1080)}

    def setUp(self):
        # A window's process name by its fake handle (none by default: the
        # handler then judges by title). Never a real GetWindowThreadProcessId
        # on a made-up handle - a 16-bit HWND can name a real window.
        self.procs = {}
        p = mock.patch.object(
            A, "_window_process_name",
            side_effect=lambda w: self.procs.get(getattr(w, "_hWnd", None)))
        p.start()
        self.addCleanup(p.stop)
        # The slow-app background watch (2026-10-02) never starts a real
        # thread here; tests/test_open_on_monitor_slow_app.py covers it.
        p = mock.patch.object(A, "_start_open_watch", return_value=object())
        self.watch = p.start()
        self.addCleanup(p.stop)

    def _bc(self):
        bc = _base_bc()
        bc._open_url_new_window.return_value = True
        # Faithful browser-title helpers (the monolith's suffix list).
        bc._strip_bidi_and_nbsp = lambda s: s
        bc._BROWSER_CHROME_SUFFIXES = (" - google chrome", " — google chrome",
                                       " - microsoft edge", " - mozilla firefox")
        return bc

    def test_bad_format(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_open_on_monitor("no pipe here")
        self.assertIn("format: open_on_monitor", out)

    def test_unknown_monitor(self):
        bc = self._bc()
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_open_on_monitor("ceiling | example.com")
        self.assertIn("unknown monitor 'ceiling'", out)

    def test_pygetwindow_missing(self):
        bc = self._bc()
        # Make `import pygetwindow` raise ImportError inside the handler.
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": None}):
            out = A._act_open_on_monitor("left | example.com")
        self.assertIn("pygetwindow not available", out)

    def test_opens_url_and_moves_window(self):
        bc = self._bc()
        win = _FakeWindow("Example Domain — Chrome")
        gw = _fake_gw([win])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor("left | example.com")
        self.assertIn("opened 'example.com' on left monitor", out)
        self.assertTrue(win.maximized)
        bc._open_url_new_window.assert_called_once_with("example.com",
                                                         monitor="left")

    def test_url_fallback_to_webbrowser(self):
        bc = self._bc()
        bc._open_url_new_window.return_value = False  # force webbrowser path
        win = _FakeWindow("Example Domain")
        gw = _fake_gw([win])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.webbrowser, "open") as wb, \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            A._act_open_on_monitor("left | http://example.com")
        wb.assert_called_once_with("http://example.com")

    def test_app_name_launches_via_sibling(self):
        bc = self._bc()
        win = _FakeWindow("Calculator")
        gw = _fake_gw([win])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A, "_act_launch_app",
                                  return_value="launched") as la, \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor("right | calculator")
        la.assert_called_once_with("calculator")
        self.assertIn("on right monitor", out)

    def test_no_matching_window_found(self):
        bc = self._bc()
        gw = _fake_gw([])  # no windows ever appear
        # Big step: deadline = first_call + 15; the second `while time.time()`
        # check returns first_call + 20 > deadline, so the loop exits at once.
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock(step=20.0)):
            out = A._act_open_on_monitor("left | example.com")
        self.assertIn("couldn't find new window to move it", out)

    def test_window_filtering_skips_titleless_tiny_and_erroring(self):
        # Among the candidate windows: one titleless (skip), one tiny (skip),
        # one whose width access raises (the try/except passes), and the real
        # match. Exercises the inner filter branches.
        bc = self._bc()
        titleless = _FakeWindow("")
        tiny = _FakeWindow("Example tiny", width=100, height=100)
        good = _FakeWindow("Example Domain — Chrome", width=800, height=600)

        class _ExplodingWidth:
            # width access raises -> the handler's try/except around the
            # size check swallows it and keeps the window as a candidate.
            title = "Example weird"
            height = 800
            restored = False
            maximized = False
            moved_to = None

            @property
            def width(self):
                raise RuntimeError("no size")

            def restore(self):
                self.restored = True

            def moveTo(self, x, y):
                self.moved_to = (x, y)

            def maximize(self):
                self.maximized = True

        erroring = _ExplodingWidth()
        gw = _fake_gw([titleless, tiny, erroring, good])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor("left | example.com")
        # A real window was found and moved despite the noisy candidates.
        self.assertIn("opened 'example.com' on left monitor", out)

    def test_move_failure_reported(self):
        bc = self._bc()
        win = _FakeWindow("Example Domain")
        win.maximize = mock.Mock(side_effect=RuntimeError("no maximize"))
        gw = _fake_gw([win])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor("left | example.com")
        self.assertIn("failed to move window", out)

    # ── B092 (2026-10-01): never move a window that existed before ───────
    @staticmethod
    def _gw_sequence(frames):
        """Fake pygetwindow whose getAllWindows() walks ``frames`` (the last
        frame repeats). Frame 0 is the handler's pre-launch snapshot."""
        mod = types.ModuleType("pygetwindow")
        state = {"i": 0}

        def _all():
            i = min(state["i"], len(frames) - 1)
            state["i"] += 1
            return list(frames[i])

        mod.getAllWindows = _all
        return mod

    def test_existing_matching_window_is_left_alone(self):
        # The owner's Chrome window (playing a stream) is already open; the
        # NEW Chrome window only appears on the third poll. The old loop
        # accepted the pre-existing title match on the first poll and moved
        # + maximised the owner's window instead.
        bc = self._bc()
        existing = _FakeWindow("Stream - YouTube - Google Chrome")
        existing._hWnd = 0x100
        new = _FakeWindow("New Tab - Google Chrome")
        new._hWnd = 0x200
        gw = self._gw_sequence([[existing], [existing], [existing],
                                [existing, new]])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A, "_act_launch_app", return_value="launched"), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor("left | chrome")
        self.assertFalse(existing.maximized, "moved the owner's existing window")
        self.assertIsNone(existing.moved_to)
        self.assertTrue(new.maximized)
        self.assertIn("on left monitor", out)

    def test_existing_window_whose_title_changed_is_not_new(self):
        # A title snapshot let a pre-existing window count as "new" once its
        # title changed (the next autoplayed video); handles don't change.
        bc = self._bc()
        before = _FakeWindow("Video one - YouTube - Google Chrome")
        before._hWnd = 0x100
        after = _FakeWindow("Video two - YouTube - Google Chrome")
        after._hWnd = 0x100          # same window, new title
        gw = self._gw_sequence([[before], [after]])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock(step=1.0)):
            out = A._act_open_on_monitor("left | example.com")
        self.assertFalse(after.maximized)
        self.assertIn("couldn't find new window", out)

    def test_the_apps_own_window_from_before_the_launch_is_moved_at_once(self):
        # 2026-10-01 review: a single-instance app (VS Code) reuses its open
        # window, so no fresh window ever appears; the handler waited the
        # full 15 s and then said it found nothing. It stops after the reuse
        # grace - and (2026-10-02) a window of that app that was open BEFORE
        # the launch is the one the owner meant: it is moved now, not offered.
        bc = self._bc()
        existing = _FakeWindow("main.py - Visual Studio Code")
        existing._hWnd = 0x100
        self.procs[0x100] = "Code.exe"
        gw = self._gw_sequence([[existing]])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A, "_act_launch_app", return_value="launched"), \
                mock.patch.object(A.time, "sleep") as sleep, \
                mock.patch.object(A.time, "time", _clock(step=0.1)):
            out = A._act_open_on_monitor("left | code")
        self.assertTrue(existing.maximized)
        self.assertEqual(existing.moved_to, (50, 50))
        self.assertIn("code was already open, so I moved its "
                      "'main.py - Visual Studio Code' window to the left "
                      "monitor", out)
        self.watch.assert_not_called()
        # Stopped at the reuse grace, well before the 15 s deadline.
        polls = [c for c in sleep.call_args_list if c.args == (0.2,)]
        self.assertLess(len(polls), 40)

    def test_a_browser_window_from_before_the_launch_is_still_only_offered(self):
        # B092 stays: "open Chrome on the left monitor" with no new window
        # never moves the owner's existing Chrome window (his stream).
        bc = self._bc()
        existing = _FakeWindow("Stream - YouTube - Google Chrome")
        existing._hWnd = 0x100
        self.procs[0x100] = "chrome.exe"
        gw = self._gw_sequence([[existing]])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules, {"pygetwindow": gw}), \
                mock.patch.object(A, "_act_launch_app", return_value="launched"), \
                mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A.time, "time", _clock(step=0.1)):
            out = A._act_open_on_monitor("left | chrome")
        self.assertFalse(existing.maximized)
        self.assertIsNone(existing.moved_to)
        self.assertIn("reused your existing 'Stream - YouTube - Google Chrome'",
                      out)
        self.watch.assert_not_called()


# ===========================================================================
# _act_move_window_to_monitor  (imports win32gui/win32con -> injected fakes)
# ===========================================================================
def _fake_win32():
    win32gui = types.ModuleType("win32gui")
    win32gui.ShowWindow = mock.Mock()
    win32gui.SetWindowPos = mock.Mock()
    win32con = types.ModuleType("win32con")
    win32con.SW_RESTORE = 9
    win32con.SW_MAXIMIZE = 3
    return win32gui, win32con


class MoveWindowToMonitorTests(unittest.TestCase):
    MONS = {"left": (0, 0, 1920, 1080), "right": (1920, 0, 1920, 1080)}

    def _bc(self, matches):
        bc = _base_bc()
        bc._find_windows_by_title.return_value = matches
        return bc

    def test_bad_format(self):
        bc = self._bc([])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_move_window_to_monitor("notepad only")
        self.assertIn("format: move_window_to_monitor", out)

    def test_unknown_monitor(self):
        bc = self._bc([])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_move_window_to_monitor("Notepad | nowhere")
        self.assertIn("unknown monitor 'nowhere'", out)

    def test_empty_title(self):
        bc = self._bc([])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_move_window_to_monitor(" | left")
        self.assertIn("format: move_window_to_monitor", out)

    def test_no_window_match(self):
        bc = self._bc([])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS):
            out = A._act_move_window_to_monitor("Ghost | left")
        self.assertIn("no window matching 'Ghost'", out)

    def test_win32_path_moves_window(self):
        target = mock.Mock()
        target.title = "Notepad"
        target._hWnd = 4242
        bc = self._bc([target])
        win32gui, win32con = _fake_win32()
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules,
                                {"win32gui": win32gui, "win32con": win32con}), \
                mock.patch.object(A.time, "sleep"):
            out = A._act_move_window_to_monitor("Notepad | right")
        self.assertEqual(out, "moved 'Notepad' to right monitor")
        win32gui.SetWindowPos.assert_called_once()
        # Positioned at the right monitor's top-left.
        args = win32gui.SetWindowPos.call_args[0]
        self.assertEqual(args[2], 1920)
        self.assertEqual(args[3], 0)

    def test_win32_path_exception(self):
        target = mock.Mock()
        target.title = "Notepad"
        target._hWnd = 1
        bc = self._bc([target])
        win32gui, win32con = _fake_win32()
        win32gui.SetWindowPos.side_effect = RuntimeError("win32 fail")
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules,
                                {"win32gui": win32gui, "win32con": win32con}), \
                mock.patch.object(A.time, "sleep"):
            out = A._act_move_window_to_monitor("Notepad | right")
        self.assertIn("could not move 'Notepad': win32 fail", out)

    def test_pygetwindow_fallback_when_pywin32_absent(self):
        target = _FakeWindow("Editor")
        target.resizeTo = mock.Mock()
        target.isMaximized = True
        target.restore = mock.Mock()
        bc = self._bc([target])
        # Make `import win32gui` fail -> fall back to pygetwindow high-level API.
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules,
                                {"win32gui": None, "win32con": None}), \
                mock.patch.object(A.time, "sleep"):
            out = A._act_move_window_to_monitor("Editor | left")
        self.assertIn("moved 'Editor' to left monitor (pygetwindow)", out)
        target.restore.assert_called_once()
        target.resizeTo.assert_called_once_with(1920, 1080)

    def test_pygetwindow_fallback_exception(self):
        target = _FakeWindow("Editor")
        target.moveTo = mock.Mock(side_effect=RuntimeError("move boom"))
        bc = self._bc([target])
        with _patch_bc(bc), \
                mock.patch("core.config.MONITORS", self.MONS), \
                mock.patch.dict(sys.modules,
                                {"win32gui": None, "win32con": None}), \
                mock.patch.object(A.time, "sleep"):
            out = A._act_move_window_to_monitor("Editor | left")
        self.assertIn("could not move 'Editor': move boom", out)


# ===========================================================================
# _act_create_skill
# ===========================================================================
class CreateSkillTests(unittest.TestCase):
    def _bc(self, td):
        bc = _base_bc(td)
        bc.PENDING_SKILLS_DIR = os.path.join(td, "pending_skills")
        return bc

    def test_disabled_when_skills_off_or_not_claude(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", False), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("foo | do a thing")
            self.assertIn("skill creation requires", out)

    def test_bad_format(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("noseparator")
            self.assertIn("format: create_skill", out)

    def test_writes_valid_skill(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            bc._llm_quick.return_value = (
                "```python\n"
                "def register(actions):\n"
                "    actions['hi'] = lambda a: 'hi'\n"
                "```")
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("My Skill! | greet the user")
            # Name sanitised: lowercased, non-alnum -> underscore.
            self.assertIn("skill 'my_skill_' written to pending_skills/my_skill_.py",
                          out)
            written = os.path.join(td, "pending_skills", "my_skill_.py")
            self.assertTrue(os.path.exists(written))
            with open(written, encoding="utf-8") as f:
                body = f.read()
            # Markdown fences stripped before write.
            self.assertNotIn("```", body)
            self.assertIn("def register(actions):", body)

    def test_blank_name_becomes_unnamed(self):
        # A left-of-pipe that strips to empty -> sanitises to "" -> "unnamed".
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            bc._llm_quick.return_value = "def register(actions):\n    pass\n"
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("   | stuff")
            self.assertIn("pending_skills/unnamed.py", out)

    def test_punctuation_name_sanitised_to_underscores(self):
        # Each non-alnum char becomes '_' (no collapsing) -> "!!!" => "___".
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            bc._llm_quick.return_value = "def register(actions):\n    pass\n"
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("!!! | stuff")
            self.assertIn("pending_skills/___.py", out)

    def test_syntax_error_rejected_nothing_written(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            bc._llm_quick.return_value = "def register(actions:\n  pass"
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("broken | thing")
            self.assertIn("rejected — generated code failed syntax check", out)
            self.assertIn("Nothing was written", out)
            self.assertFalse(
                os.path.exists(os.path.join(td, "pending_skills", "broken.py")))

    def test_llm_generation_failure(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._bc(td)
            bc._llm_quick.side_effect = RuntimeError("api down")
            with _patch_bc(bc), \
                    mock.patch("core.config.SKILLS_ENABLED", True), \
                    mock.patch("core.config.AI_BACKEND", "claude"):
                out = A._act_create_skill("foo | bar")
            self.assertTrue(out.startswith("skill generation failed: api down"))


# ===========================================================================
# _act_upgrade
# ===========================================================================
class UpgradeTests(unittest.TestCase):
    """_act_upgrade starts ONE safe run (tools/selfup_runner.py, a separate git
    worktree) on request. It never exits, restarts or kills JARVIS."""

    @staticmethod
    def _tree(td, todo_text):
        os.makedirs(os.path.join(td, "tools"), exist_ok=True)
        with open(os.path.join(td, "tools", "selfup_runner.py"), "w",
                  encoding="utf-8") as f:
            f.write("# stub\n")
        todo = os.path.join(td, "todo.md")
        with open(todo, "w", encoding="utf-8") as f:
            f.write(todo_text)
        bc = _base_bc(td)
        bc.TODO_FILE = todo
        return bc

    def test_disabled_by_config(self):
        bc = _base_bc()
        with _patch_bc(bc), \
                mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", False), \
                mock.patch.object(A.subprocess, "Popen") as popen:
            out = A._act_upgrade()
        self.assertIn("Upgrades are switched off, sir", out)
        popen.assert_not_called()

    def test_runner_script_not_found(self):
        with tempfile.TemporaryDirectory() as td:
            bc = _base_bc(td)               # no tools/selfup_runner.py here
            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True):
                out = A._act_upgrade()
            self.assertIn("selfup_runner.py not found", out)

    def test_empty_queue(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [x] already done\n")      # no open items
            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_upgrade()
            self.assertEqual(out, "queue is empty - nothing to upgrade right now")
            popen.assert_not_called()

    def test_machine_written_lines_do_not_count_as_approved_work(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [ ] **[anomaly]** loop stuck\n- [ ] [self-heal] x\n")
            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_upgrade()
            self.assertEqual(out, "queue is empty - nothing to upgrade right now")
            popen.assert_not_called()

    def test_spawns_the_runner_and_jarvis_stays_up(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [ ] task one\n- [ ] task two\n- [x] done\n")

            class _NoopThread:
                def __init__(self, *a, **k):
                    pass

                def start(self):
                    pass

            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "x"}), \
                    mock.patch.object(A.subprocess, "Popen") as popen, \
                    mock.patch("threading.Thread", _NoopThread):
                out = A._act_upgrade()
            self.assertIn("upgrade started for 2 approved task(s)", out)
            popen.assert_called_once()
            cmd = popen.call_args.args[0]
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(os.path.basename(cmd[-1]), "selfup_runner.py")
            self.assertEqual(popen.call_args.kwargs["cwd"], td)
            self.assertNotIn("ANTHROPIC_API_KEY", popen.call_args.kwargs["env"])
            # no window, output into the run log under data/selfup_reports
            self.assertEqual(popen.call_args.kwargs["stderr"], A.subprocess.STDOUT)
            self.assertTrue(os.path.isdir(os.path.join(td, "data", "selfup_reports")))
            # JARVIS is NOT stopped, restarted or exited
            bc._hard_exit.assert_not_called()
            bc._release_singleton.assert_not_called()

    def test_spawn_failure_reported(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [ ] task\n")
            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch.object(A.subprocess, "Popen",
                                      side_effect=OSError("spawn fail")):
                out = A._act_upgrade()
            self.assertTrue(out.startswith("failed to spawn upgrade: spawn fail"))

    def test_a_run_already_in_progress_is_not_doubled(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [ ] task\n")
            from tools import selfup_runner as sr
            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch.object(sr, "is_running", return_value=True), \
                    mock.patch.object(A.subprocess, "Popen") as popen:
                out = A._act_upgrade()
            self.assertIn("already in progress", out)
            popen.assert_not_called()

    def test_pending_count_read_failure_treated_as_zero(self):
        with tempfile.TemporaryDirectory() as td:
            bc = self._tree(td, "- [ ] task one\n")
            todo = bc.TODO_FILE
            real_open = open

            def boom_open(path, *a, **k):
                if os.path.abspath(str(path)) == os.path.abspath(todo):
                    raise OSError("read denied")
                return real_open(path, *a, **k)

            with _patch_bc(bc), \
                    mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                    mock.patch("builtins.open", side_effect=boom_open):
                out = A._act_upgrade()
            self.assertEqual(out, "queue is empty - nothing to upgrade right now")

    def _announce(self, td, latest_json):
        """Run the completion watcher thread's body and return what was said."""
        bc = self._tree(td, "- [ ] task\n")
        captured = {}

        def capture_thread(target=None, daemon=None):
            captured["target"] = target
            return mock.Mock()

        proc = mock.Mock()
        with _patch_bc(bc), \
                mock.patch("core.config.OVERNIGHT_UPGRADE_ENABLED", True), \
                mock.patch.object(A.subprocess, "Popen", return_value=proc), \
                mock.patch("threading.Thread", side_effect=capture_thread):
            A._act_upgrade()
        if latest_json is not None:
            rd = os.path.join(td, "data", "selfup_reports")
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "latest.json"), "w", encoding="utf-8") as f:
                json.dump(latest_json, f)
        captured["target"]()
        proc.wait.assert_called_once()
        return bc._speak

    def test_jarvis_says_the_runners_one_sentence_when_it_ends(self):
        with tempfile.TemporaryDirectory() as td:
            line = ("The upgrade branch is ready for review, sir: 3 tasks done, "
                    "tests passed.")
            speak = self._announce(td, {"spoken": line})
            speak.assert_called_once_with(line)

    def test_a_run_that_left_no_report_is_not_called_a_success(self):
        with tempfile.TemporaryDirectory() as td:
            speak = self._announce(td, None)
            said = speak.call_args.args[0]
            self.assertIn("without leaving a report", said)
            self.assertNotIn("ready for review", said)

    def test_upgrade_source_never_exits_or_restarts_the_process(self):
        import inspect
        src = inspect.getsource(A._act_upgrade)
        code = "\n".join(ln.split("#", 1)[0] for ln in src.splitlines())
        for forbidden in ("os._exit", "_hard_exit", "_release_singleton",
                          "_release_native_resources", "upgrade_jarvis.py",
                          "--relaunch", "powershell"):
            self.assertNotIn(forbidden, code)


# ===========================================================================
# _act_shutdown_jarvis — graceful full teardown
# ===========================================================================
class ShutdownJarvisTests(unittest.TestCase):
    def _bc(self):
        bc = mock.Mock()
        bc.SHUTDOWN_GOODBYE_LINES = ["Going dark, sir."]
        bc._sleep_mode = [False]
        return bc

    def test_returns_goodbye_and_spawns_thread(self):
        bc = self._bc()
        with _patch_bc(bc), mock.patch("threading.Thread") as mthread:
            out = A._act_shutdown_jarvis("")
        self.assertEqual(out, "Going dark, sir.")
        # sleep_mode flag flipped, goodbye spoken, daemon thread started.
        self.assertTrue(bc._sleep_mode[0])
        bc._speak.assert_called_once()
        mthread.assert_called_once()
        self.assertTrue(mthread.call_args.kwargs.get("daemon"))
        mthread.return_value.start.assert_called_once()

    def test_goodbye_tts_failure_is_swallowed(self):
        bc = self._bc()
        bc._speak.side_effect = RuntimeError("tts down")
        with _patch_bc(bc), mock.patch("threading.Thread"), \
                mock.patch("builtins.print"):
            out = A._act_shutdown_jarvis("")
        self.assertEqual(out, "Going dark, sir.")

    def _capture_target(self, bc):
        """Run _act_shutdown_jarvis with threading.Thread stubbed, returning
        the captured _do_shutdown closure WITHOUT executing it."""
        self._target_bc = bc          # _run_closure asserts on its _hard_exit
        captured = {}

        def capture_thread(target=None, daemon=None, **k):
            captured["target"] = target
            return mock.Mock()

        with _patch_bc(bc), \
                mock.patch("threading.Thread", side_effect=capture_thread):
            A._act_shutdown_jarvis("")
        return captured["target"]

    def _run_closure(self, target, *, saver_alive=False, diag_raises=False):
        """Execute the captured _do_shutdown body with the inner session-saver
        thread stubbed (alive/not), a controllable core.diagnostic_daemons
        (whose stop_diagnostic_daemons optionally raises), and os._exit raising
        SystemExit. Returns the list of printed lines.

        The source does `from core import diagnostic_daemons`, which resolves
        against the `diagnostic_daemons` ATTRIBUTE on the already-imported
        `core` package as well as sys.modules — so we override both and restore
        them, mirroring the smart_home_router injection. (Patching only
        sys.modules let the real, non-raising module win under the CI-sim
        runner, which imports core.diagnostic_daemons for real.)"""
        printed = []

        def inner_thread(target=None, args=(), daemon=None, **k):
            stub = mock.Mock()
            stub.is_alive.return_value = saver_alive
            return stub

        diag_module = types.ModuleType("core.diagnostic_daemons")
        diag_module.stop_diagnostic_daemons = mock.Mock(
            side_effect=RuntimeError("diag boom") if diag_raises else None)

        import core as core_pkg
        old_mod = sys.modules.get("core.diagnostic_daemons")
        had_attr = hasattr(core_pkg, "diagnostic_daemons")
        old_attr = getattr(core_pkg, "diagnostic_daemons", None)

        def restore_diag():
            if old_mod is not None:
                sys.modules["core.diagnostic_daemons"] = old_mod
            else:
                sys.modules.pop("core.diagnostic_daemons", None)
            if had_attr:
                setattr(core_pkg, "diagnostic_daemons", old_attr)
            elif hasattr(core_pkg, "diagnostic_daemons"):
                delattr(core_pkg, "diagnostic_daemons")

        sys.modules["core.diagnostic_daemons"] = diag_module
        setattr(core_pkg, "diagnostic_daemons", diag_module)
        self.addCleanup(restore_diag)

        # 2026-07-12: the closure's finally exits via bc._hard_exit(0,
        # clean=True) — the un-deadlockable TerminateProcess helper — not a
        # raw os._exit (which hung in ExitProcess and left a 22h zombie).
        # SystemExit is raised by the helper double; the failsafe Timer the
        # closure arms first is stubbed so no real 25s thread outlives us.
        self._target_bc._hard_exit.side_effect = SystemExit
        # The native release (voice_clone.unload -> NVML) is faked: on a
        # CUDA machine the real one reached libnvidia-ml (probe-guard).
        with mock.patch.object(A.time, "sleep"), \
                mock.patch.object(A, "_release_native_resources"), \
                mock.patch("threading.Timer"), \
                mock.patch("threading.Thread", side_effect=inner_thread), \
                mock.patch("builtins.print",
                           side_effect=lambda *a, **k: printed.append(
                               " ".join(str(x) for x in a))):
            with self.assertRaises(SystemExit):
                target()
        self._target_bc._hard_exit.assert_called_with(0, clean=True)
        return printed

    def test_do_shutdown_closure_runs_full_teardown(self):
        # Every teardown step is a Mock on bc; the closure must reach
        # os._exit(0) (raised as SystemExit) in its finally.
        bc = self._bc()
        bc.load_memory.return_value = {"facts": []}
        target = self._capture_target(bc)
        self._run_closure(target, saver_alive=False)
        # Representative teardown steps were invoked.
        bc.set_state.assert_any_call("sleep")
        bc.save_session_pattern.assert_called_once()
        bc._release_singleton.assert_called_once()

    def test_do_shutdown_closure_tolerates_step_failures(self):
        # EVERY teardown step raises — the per-step try/excepts (including the
        # _face_track_stop / _focus_tracker_stop / hud-kill / diag-daemon
        # branches) swallow them and the closure still reaches os._exit(0).
        bc = self._bc()
        for attr in ("save_session_pattern", "set_state", "close_log",
                     "_restore_prior_power_plan", "_release_singleton"):
            getattr(bc, attr).side_effect = RuntimeError(f"{attr} boom")
        bc.sd.stop.side_effect = RuntimeError("sd boom")
        bc._face_track_stop.set.side_effect = RuntimeError("face boom")
        bc._focus_tracker_stop.set.side_effect = RuntimeError("focus boom")
        # The three hud-kill callables each carry a __name__ and raise.
        for name in ("_shutdown_hud", "_shutdown_tray",
                     "_shutdown_reticle_overlay"):
            killer = getattr(bc, name)
            killer.__name__ = name
            killer.side_effect = RuntimeError(f"{name} boom")
        bc.load_memory.side_effect = RuntimeError("mem boom")
        target = self._capture_target(bc)
        # diag daemons stop_diagnostic_daemons must also raise (diag_raises).
        printed = self._run_closure(target, saver_alive=False, diag_raises=True)
        # Failure-path log lines were emitted (proves the except branches ran).
        joined = "\n".join(printed)
        self.assertIn("diag daemons stop failed", joined)
        self.assertIn("save_session_pattern failed", joined)

    def test_do_shutdown_session_save_timeout_logs(self):
        # The session-saver inner thread stays alive past the join timeout →
        # the "session save timed out" branch is taken, then os._exit fires.
        bc = self._bc()
        bc.load_memory.return_value = {"facts": []}
        target = self._capture_target(bc)
        printed = self._run_closure(target, saver_alive=True)
        self.assertTrue(
            any("session save timed out" in line for line in printed))


# ===========================================================================
# _act_switch_llm — backend switching with allowlist
# ===========================================================================
class SwitchLlmTests(unittest.TestCase):
    def setUp(self):
        # switch_llm moves core.config.MODEL_ROUTING['chat'] with the backend
        # (2026-10-01, _apply_chat_brain); put the real dict's contents back.
        import core.config as _cfg
        routing = _cfg.MODEL_ROUTING
        saved = dict(routing)
        self.addCleanup(lambda: (routing.clear(), routing.update(saved)))

    def _bc(self, backend="claude", ollama="qwen2.5:14b"):
        bc = mock.Mock()
        bc.AI_BACKEND = backend
        bc.OLLAMA_MODEL = ollama
        bc._KNOWN_OLLAMA_MODELS = {"qwen2.5:14b", "llama3.1:8b"}
        # 2026-07-14 bug-hunt: switch_llm now reports/repoints via the RESOLVED
        # local tag (_get_local_llm_model), not the vestigial OLLAMA_MODEL
        # constant. In these tests the resolved tag IS the configured ollama tag.
        bc._get_local_llm_model.return_value = ollama
        bc._ollama_has_model.return_value = True
        # 2026-07-21 audit: the installed check is now _ollama_resolve_model
        # (exact/sibling-aware). A tag in `installed` resolves to itself
        # ("installed verbatim"); anything else is not installed. It used to be
        # the identity for EVERY tag, which only worked while the family-prefix
        # allowlist ran first: since 2026-10-01 an installed tag is accepted
        # whatever its name (the tray picker lists Ollama's own tags).
        installed = {"qwen2.5:14b", "llama3.1:8b", "mistral-nemo",
                     "gemma4:12b"}
        bc._ollama_resolve_model.side_effect = \
            lambda t: t if t in installed else None
        bc._RESOLVED_LOCAL_LLM_MODEL = [ollama]
        return bc

    def test_blank_reports_current_claude(self):
        bc = self._bc(backend="claude")
        with _patch_bc(bc), \
                mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("")
        self.assertIn("current backend: claude", out)
        self.assertIn("claude-x", out)

    def test_blank_reports_current_ollama_model(self):
        bc = self._bc(backend="ollama", ollama="llama3.1:8b")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("")
        self.assertIn("current backend: ollama", out)
        self.assertIn("llama3.1:8b", out)

    def test_switch_to_claude(self):
        bc = self._bc(backend="ollama")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("claude")
        self.assertEqual(bc.AI_BACKEND, "claude")
        self.assertIn("switched to claude", out)

    def test_anthropic_alias_switches_to_claude(self):
        bc = self._bc(backend="ollama")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("anthropic")
        self.assertEqual(bc.AI_BACKEND, "claude")
        self.assertIn("switched to claude", out)

    def test_switch_to_generic_ollama(self):
        bc = self._bc(backend="claude", ollama="qwen2.5:14b")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("ollama")
        self.assertEqual(bc.AI_BACKEND, "ollama")
        self.assertIn("switched to ollama", out)
        self.assertIn("qwen2.5:14b", out)

    def test_known_model_tag_switches(self):
        bc = self._bc(backend="claude")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("llama3.1:8b")
        self.assertEqual(bc.AI_BACKEND, "ollama")
        self.assertEqual(bc.OLLAMA_MODEL, "llama3.1:8b")
        self.assertIn("switched to ollama / llama3.1:8b", out)

    def test_prefix_recognised_model_tag_switches(self):
        # A tag not in the known set but matching a known family prefix.
        bc = self._bc(backend="claude")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("mistral-nemo")
        self.assertEqual(bc.AI_BACKEND, "ollama")
        self.assertEqual(bc.OLLAMA_MODEL, "mistral-nemo")
        self.assertIn("switched to ollama / mistral-nemo", out)

    def test_unknown_tag_rejected(self):
        bc = self._bc(backend="claude")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("turbotron9000")
        # backend unchanged on a rejected tag
        self.assertEqual(bc.AI_BACKEND, "claude")
        self.assertIn("unknown backend tag", out)

    def test_unknown_tag_suggestion_names_the_config_default(self):
        # 2026-07-21 audit: the suggestion string is derived from
        # core.config.LOCAL_LLM_MODEL, never a hard-coded (retirable) tag list.
        import core.config as cfg
        bc = self._bc(backend="claude")
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("turbotron9000")
        self.assertIn(cfg.LOCAL_LLM_MODEL, out)

    # ── 2026-07-21 audit: short tags resolve to the CONCRETE installed tag ──
    def test_short_tag_pins_concrete_installed_tag(self):
        # tray-style 'qwen2.5:14b' while the box has the quantised sibling:
        # the cache must be pinned at the tag Ollama ACTUALLY has (the old
        # base-name check pinned the raw request → 404 on every later turn).
        concrete = "qwen2.5:14b-instruct-q5_K_M"
        bc = self._bc(backend="claude", ollama="gemma4:12b")
        bc._ollama_resolve_model.side_effect = \
            lambda t: concrete if t == "qwen2.5:14b" else None
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("qwen2.5:14b")
        self.assertEqual(bc._RESOLVED_LOCAL_LLM_MODEL[0], concrete)
        self.assertEqual(bc.LOCAL_LLM_MODEL, concrete)
        self.assertIn(f"switched to ollama / {concrete}", out)

    def test_unresolvable_tag_pulls_and_keeps_working_model(self):
        bc = self._bc(backend="claude", ollama="gemma4:12b")
        bc._ollama_resolve_model.side_effect = lambda t: None
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"):
            out = A._act_switch_llm("qwen2.5:14b")
        # cache untouched, background pull kicked for the REQUESTED tag.
        self.assertEqual(bc._RESOLVED_LOCAL_LLM_MODEL[0], "gemma4:12b")
        bc._ollama_pull_async.assert_called_once_with("qwen2.5:14b")
        self.assertIn("isn't installed yet", out)

    # ── 2026-07-21 audit: vision lockstep on the explicit-tag branch ────────
    def _vision_ctx(self, multimodal):
        """Patch the picker's multimodal probe (no network) + record persists."""
        import skills.model_picker as MP
        return (mock.patch.object(MP, "_is_multimodal", return_value=multimodal),
                mock.patch.object(MP, "_persist_setting", return_value=True))

    def test_switch_carries_shared_vision_tag_live_only(self):
        import core.config as cfg
        bc = self._bc(backend="claude", ollama="qwen2.5:14b")
        bc.LOCAL_VISION_MODEL = "qwen2.5:14b"     # vision shares the OLD brain
        saved = cfg.LOCAL_VISION_MODEL
        self.addCleanup(setattr, cfg, "LOCAL_VISION_MODEL", saved)
        is_mm, persist = self._vision_ctx(multimodal=True)
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"), \
                is_mm, persist as p:
            A._act_switch_llm("gemma4:12b")
        self.assertEqual(bc.LOCAL_VISION_MODEL, "gemma4:12b")
        self.assertEqual(cfg.LOCAL_VISION_MODEL, "gemma4:12b")
        # persist=False on this branch: the chat tag isn't persisted either,
        # so persisting vision alone would desync user_settings.json.
        p.assert_not_called()

    def test_switch_never_touches_a_pinned_separate_vlm(self):
        import core.config as cfg
        bc = self._bc(backend="claude", ollama="qwen2.5:14b")
        bc.LOCAL_VISION_MODEL = "qwen2.5vl:7b"    # user-pinned separate VLM
        saved = cfg.LOCAL_VISION_MODEL
        self.addCleanup(setattr, cfg, "LOCAL_VISION_MODEL", saved)
        is_mm, persist = self._vision_ctx(multimodal=True)
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"), \
                is_mm, persist:
            A._act_switch_llm("gemma4:12b")
        self.assertEqual(bc.LOCAL_VISION_MODEL, "qwen2.5vl:7b")
        self.assertEqual(cfg.LOCAL_VISION_MODEL, saved)

    def test_switch_to_text_only_tag_keeps_old_vision(self):
        import core.config as cfg
        bc = self._bc(backend="claude", ollama="gemma4:12b")
        bc.LOCAL_VISION_MODEL = "gemma4:12b"      # shared multimodal brain
        saved = cfg.LOCAL_VISION_MODEL
        self.addCleanup(setattr, cfg, "LOCAL_VISION_MODEL", saved)
        is_mm, persist = self._vision_ctx(multimodal=False)
        with _patch_bc(bc), mock.patch("core.config.CLAUDE_MODEL", "claude-x"), \
                is_mm, persist:
            A._act_switch_llm("qwen2.5:14b")      # text-only target
        # vision stays on the old multimodal tag rather than going blind.
        self.assertEqual(bc.LOCAL_VISION_MODEL, "gemma4:12b")


# ===========================================================================
# _act_find_on_screen — vision target locator
# ===========================================================================
class FindOnScreenTests(unittest.TestCase):
    """2026-10-05: find_on_screen FINDS BY NAME through the grounded
    executor (mode "find", never a click) and returns facts - the label,
    the monitor, the window - instead of bare pixel coordinates."""

    def _bc(self, monitor=None):
        bc = mock.Mock()
        bc._parse_monitor_prefix.return_value = (monitor, "the play button")
        bc._turn_user_text.return_value = "find the play button"
        return bc

    def _run(self, bc, text, outcome="found"):
        from core import grounded_click as G
        with _patch_bc(bc), mock.patch("builtins.print"), \
                mock.patch.object(G, "run_bounded",
                                  return_value=G.Result(text, outcome)) as run:
            out = A._act_find_on_screen("the play button")
        return out, run

    def test_found_returns_facts(self):
        out, run = self._run(self._bc(), "found 'Play' on the middle monitor "
                                         "in 'Player - Chrome' [uia]")
        self.assertIn("found 'Play' on the middle monitor", out)
        self.assertEqual(run.call_args.kwargs.get("mode"), "find")

    def test_not_found_returns_message(self):
        out, _run = self._run(self._bc(), "not found: no 'the play button' on "
                                          "your screens", "not_found")
        self.assertIn("not found", out)

    def test_monitor_prefix_threaded_through(self):
        _out, run = self._run(self._bc(monitor="left"), "found", "found")
        self.assertEqual(run.call_args.args[0], "monitor:left|the play button")


# ===========================================================================
# _act_clear_llm_cache + _act_ambient_mode_toggle (small wrappers)
# ===========================================================================
class ClearLlmCacheTests(unittest.TestCase):
    def test_reports_no_cache(self):
        # No bc access needed, but patch _bc anyway to keep the monolith out.
        with _patch_bc(mock.Mock()):
            out = A._act_clear_llm_cache("")
        self.assertIn("no in-process LLM cache to clear", out)


class AmbientModeToggleTests(unittest.TestCase):
    def test_toggles_via_set_with_negated_flag(self):
        # _act_ambient_mode_toggle reads bc._ambient_effective_on() (since
        # 2026-10-01: the running daemon, else _ambient_mode_active[0]) and
        # calls _act_ambient_mode_set with the negation. We patch the sibling
        # setter to observe the argument without driving the daemon plumbing.
        bc = mock.Mock()
        bc._ambient_mode_active = [False]
        bc._ambient_effective_on.return_value = False
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_ambient_mode_set",
                                  return_value="Ambient mode active, sir.") as mset:
            out = A._act_ambient_mode_toggle("")
        mset.assert_called_once_with(True)     # negation of False
        self.assertEqual(out, "Ambient mode active, sir.")

    def test_toggles_off_when_currently_on(self):
        bc = mock.Mock()
        bc._ambient_mode_active = [True]
        bc._ambient_effective_on.return_value = True
        with _patch_bc(bc), \
                mock.patch.object(A, "_act_ambient_mode_set",
                                  return_value="off") as mset:
            A._act_ambient_mode_toggle("")
        mset.assert_called_once_with(False)


# ===========================================================================
# _bc() — the late-bound bobert_companion accessor itself
# ===========================================================================
class BcAccessorTests(unittest.TestCase):
    def test_bc_imports_and_returns_module(self):
        # _bc() does `import bobert_companion; return it`. We inject a fake
        # module so the real ~14K-line monolith is never imported, and assert
        # _bc hands back exactly that object. (The other suites patch _bc out;
        # this one exercises its 2-line body for coverage.)
        fake_mod = types.ModuleType("bobert_companion")
        with mock.patch.dict(sys.modules, {"bobert_companion": fake_mod}):
            self.assertIs(A._bc(), fake_mod)


class MonitorArgsLiveFormTests(unittest.TestCase):
    """Live 2026-10-01: the local model writes the monitor actions with commas
    ("open_on_monitor, left, youtube, cello"; "open_on_monitor, main, max") and
    calls the primary display "main"; every such call died on "format:" or
    "unknown monitor". Real layout: middle at the origin."""
    MONS = {"left": (-2560, 0, 2560, 1440), "middle": (0, 0, 2560, 1440),
            "right": (2560, 0, 2560, 1440), "top": (0, -1440, 2560, 1440)}

    def test_monitor_words(self):
        with mock.patch("core.config.MONITORS", self.MONS):
            for word, key in (("left", "left"), ("the LEFT monitor", "left"),
                              ("main", "middle"), ("my main screen", "middle"),
                              ("primary", "middle"), ("center", "middle"),
                              ("ceiling", None), ("", None)):
                with self.subTest(word=word):
                    self.assertEqual(A._resolve_monitor(word), key)

    def test_split_forms(self):
        with mock.patch("core.config.MONITORS", self.MONS):
            self.assertEqual(A._split_monitor_args("left, youtube, cello", True),
                             ("left", "youtube cello"))
            self.assertEqual(A._split_monitor_args("main, max", True), ("middle", "max"))
            self.assertEqual(A._split_monitor_args("left | example.com", True),
                             ("left", "example.com"))
            # swapped by the model
            self.assertEqual(A._split_monitor_args("max, main", True), ("middle", "max"))
            self.assertEqual(A._split_monitor_args("max | middle", False), ("middle", "max"))
            self.assertEqual(A._split_monitor_args("hbo max, main", False), ("middle", "hbo max"))
            self.assertEqual(A._split_monitor_args("no comma", True), (None, ""))

    def _open(self, args, windows, launch=None):
        bc = _base_bc()
        bc._open_url_new_window.return_value = True
        gw = _fake_gw(windows)
        with _patch_bc(bc),                 mock.patch("core.config.MONITORS", self.MONS),                 mock.patch.dict(sys.modules, {"pygetwindow": gw}),                 mock.patch.object(A, "_act_launch_app", return_value="launched") as la,                 mock.patch.object(A.time, "sleep"),                 mock.patch.object(A.time, "time", _clock()):
            out = A._act_open_on_monitor(args)
        return out, bc, la

    def test_the_live_youtube_call_now_searches(self):
        win = _FakeWindow("cello - YouTube - Google Chrome")
        out, bc, la = self._open("left, youtube, cello", [win])
        bc._open_url_new_window.assert_called_once_with(
            "https://www.youtube.com/results?search_query=cello",
            monitor="left")
        la.assert_not_called()
        self.assertIn("on left monitor", out)
        self.assertTrue(win.maximized)

    def test_the_live_main_max_call_now_opens_on_the_middle(self):
        win = _FakeWindow("Home • HBO Max - Google Chrome")
        out, _bc, la = self._open("main, max", [win])
        la.assert_called_once_with("max")
        self.assertIn("on middle monitor", out)

    def test_move_window_comma_and_main(self):
        target = mock.Mock()
        target.title = "Home - HBO Max - Google Chrome"
        target._hWnd = 7
        bc = _base_bc()
        bc._find_windows_by_title.return_value = [target]
        w32 = mock.Mock()
        with _patch_bc(bc),                 mock.patch("core.config.MONITORS", self.MONS),                 mock.patch.dict(sys.modules, {"win32gui": w32, "win32con": mock.Mock()}),                 mock.patch.object(A.time, "sleep"):
            out = A._act_move_window_to_monitor("max, main")
        bc._find_windows_by_title.assert_called_once_with("max")
        self.assertIn("to middle monitor", out)


if __name__ == "__main__":
    unittest.main()
