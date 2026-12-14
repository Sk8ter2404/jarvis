"""Safely import the ``bobert_companion`` monolith for unit tests.

The monolith is the ~14K-line entrypoint. Two things make a naive ``import
bobert_companion`` unsafe in a test:

  1. Its module-level ``_early_boot_singleton_lock()`` can ``sys.exit`` if it
     thinks another instance holds the lock. Setting the process-wide sentinel
     ``_JARVIS_SINGLETON_PID`` to our own PID *before* import short-circuits it
     (bobert_companion.py:165) — no lock, no exit. The heavy boot (threads,
     devices, the conversation loop) is gated behind ``if __name__ ==
     "__main__"`` so a plain import never runs it.
  2. It top-level-imports heavy deps (numpy/sounddevice/cv2/soundfile/requests)
     that are ABSENT on the light-deps CI runner, so the monolith can't import
     there at all. Monolith tests therefore run in the LOCAL full tier only:
     decorate them with ``@requires_monolith`` so they skip cleanly on CI.

Usage in a monolith test module::

    from tests._monolith_harness import load_monolith, requires_monolith

    @requires_monolith
    class FooTests(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.bc = load_monolith()
        def test_something(self):
            self.assertEqual(self.bc._humanize_seconds(90), "1 minute")
"""
from __future__ import annotations

import copy
import importlib.util
import os
import sys
import unittest
from collections import deque

# Heavy deps the monolith imports at top level; all must be present to import it.
_MONOLITH_DEPS = ("numpy", "sounddevice", "cv2", "soundfile", "requests")


def _monolith_importable() -> bool:
    for dep in _MONOLITH_DEPS:
        try:
            if importlib.util.find_spec(dep) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


MONOLITH_AVAILABLE = _monolith_importable()

# Decorator: monolith tests run only where the heavy deps exist (local full
# tier), and skip on the light-deps CI runner.
requires_monolith = unittest.skipUnless(
    MONOLITH_AVAILABLE,
    "monolith heavy deps (numpy/sounddevice/cv2/soundfile/requests) absent — "
    "local full tier only")

_bc = None  # cached module so the (one-time) import cost is paid once per process


def load_monolith():
    """Import + return the ``bobert_companion`` module, booting nothing.

    Idempotent (cached). Only call from tests guarded by ``@requires_monolith``.
    """
    global _bc
    if _bc is not None:
        return _bc
    # Short-circuit the boot singleton lock + force the quietest runtime posture.
    os.environ["_JARVIS_SINGLETON_PID"] = str(os.getpid())
    os.environ.setdefault("JARVIS_STAGING", "1")
    os.environ.setdefault("JARVIS_TEST_MODE", "1")
    os.environ.setdefault("MUTE_TTS", "1")
    # A raising action files a self-detected bug report into the outbox. That
    # outbox used to be bound to core/bug_reporter.py's __file__ - the LIVE
    # data/bug_reports.jsonl, which no env redirect reached (found 2026-09-30
    # by a write audit); it now resolves through core.paths at call time
    # (data_staging/ here, or the runner's JARVIS_DATA_DIR). Off by default
    # all the same: tests that exercise the hook set it explicitly.
    os.environ.setdefault("JARVIS_BUG_AUTO_CAPTURE", "0")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    import bobert_companion as bc  # noqa: E402  (env must be set first)
    # Per-install tuning must never reach a test. At import the monolith applied
    # THIS box's user_settings.json SPEECH_FILTER_OVERRIDES (mutating the shared
    # core.speech_filter module) and sized its follow-up window from
    # FOLLOWUP_WINDOW_S. Both are expected to differ per machine (the Dell edge
    # node sets them), so put the shipped defaults back: every test then sees the
    # same thresholds on every box, not "passes only on the author's machine".
    import core.speech_filter as _sf  # noqa: E402
    from core.followup_window import FollowupWindow  # noqa: E402
    _sf.reset_overrides()
    bc.WHISPER_TRUST_RMS = _sf.WHISPER_TRUST_RMS
    bc._followup_window = FollowupWindow(0)
    # The music gate's one real-world read (the PC's playback meter and media
    # session, 2026-10-04) must never answer a test: one run while the owner
    # plays music would see "music" and count / print for real. No music;
    # a test that needs music patches _music_meter (or _music_read_state).
    bc._music_meter = lambda: (0.0, False)
    # The media gate's playback meter, the same kind of read (2026-12-11):
    # every mic capture a test drives (record_speech, the standby / wake
    # paths, the turn-timing and self-echo sequences) starts a "media-probe"
    # thread whose _media_probe_read -> core.media_gate.pc_audio_peak opened
    # the owner's REAL render-device sessions (pycaw GetSpeakers). The input
    # guard refused 37 such reaches from 35 tests in the v3.0.35 full gate,
    # each one a real COM read when the guard is off. Nothing playing here (0.0,
    # so no media-session read follows either); a test that needs PC audio
    # patches _media_probe_read (tests/monolith/test_monolith_media_gate.py).
    bc._media_probe_read = lambda: 0.0
    _bc = bc
    return bc


# ──────────────────────────────────────────────────────────────────────────
#  Shared monolith-globals isolation base
# ──────────────────────────────────────────────────────────────────────────
#
# WHY THIS EXISTS
# ---------------
# The six tests/monolith/test_monolith_secN.py modules import the *real*
# bobert_companion monolith once (harness-cached) and exercise its functions.
# Many of those functions read/write module-level globals — a lot of them
# re-exported from core.state / core.config via ``from core.state import *``.
# A test that mutates one of these and fails to restore it (or restores it in
# the wrong order — e.g. ``mock.patch.dict(bc.__dict__, ...)`` stopped *after*
# a sibling ``mock.patch.object(bc, "_tts_layer", Mock())`` resurrects the
# Mock from the dict snapshot) leaks state into every later test in the
# process. Two such leaks were observed in the full ``tools/run_tests.py``:
#
#   * ``_last_wake_date`` (a single-element list slot in core.state, re-exported
#     on bc) left stamped with today's date by a force_wake dispatch test →
#     broke ``tests.test_state.SeedValueTests.test_last_wake_date_seeds_none``.
#   * ``_tts_layer`` (the core.tts module reference) left as a bare ``Mock`` by
#     a synthesise test whose ``patch.dict(bc.__dict__)`` teardown re-applied an
#     already-stopped ``_tts_layer`` patch → ``_speak`` could no longer strip
#     the ``[wry]`` tag, breaking sec6 ``SpeakTests``.
#
# Per-test snapshot/restore is brittle at ~7.8K tests, so instead every
# monolith test class inherits ``MonolithGlobalsTestCase``. It captures a
# *pristine* baseline of the mutated globals exactly once (the first test's
# ``run``, before any monolith test body has executed) and DEEP-RESTORES that
# baseline after EVERY test. Any leak — present or future, in-place or
# rebound — is therefore self-healing.
#
# IMPLEMENTATION NOTE — why ``run()`` and not ``tearDown()``
# ----------------------------------------------------------
# Most sec3/4/5 test classes define their own ``setUp``/``tearDown`` WITHOUT
# calling ``super()``, so a base ``tearDown`` would be silently shadowed. The
# restore is therefore wired into ``run()`` (which subclasses never override)
# in a ``try/finally`` that wraps the subclass's whole setUp→test→tearDown
# cycle. Mutable containers are restored IN PLACE (clear + refill the SAME
# object) so re-exported aliases that hold the original reference stay
# consistent; rebindable scalars / module refs are restored with ``setattr``.

# Module globals on bobert_companion that monolith tests mutate (directly or
# via the functions under test). Restoring all of these to their import-time
# values after each test makes cross-test pollution impossible regardless of
# which test leaked. Names that don't exist on the module (older/newer trees)
# are skipped gracefully at snapshot time.
_MONOLITH_RESTORE_NAMES = (
    # ── conversation + memory buffers ──────────────────────────────────────
    "conversation_history",
    # Closed offers of finished turns + the last web_search stamp (NEW #13,
    # 2026-10-01): a dispatch test leaves both behind, and either would drop
    # a LATER test's "Also, …" aside or put the unread-search guard into its
    # local prompt.
    "_offer_ledger", "_last_web_search_at", "_last_web_search_read",
    # The offer a dispatch test's turn ended on is answered by a LATER test's
    # "yes" otherwise (2026-10-02, _note_open_offer); the accepted-offer cell
    # with it. The OpenOffer itself is cleared in _restore_monolith_pristine.
    "_accepted_offer",
    # ── wake / greeting bookkeeping (re-exported from core.state) ──────────
    "_last_wake_date", "_wake_history", "_pre_wake_silence_seconds",
    # ── focus mode / do-not-disturb (skills/focus_mode.py drives these) ─────
    # Single-element-list flag cells + the bounded missed buffer. A test that
    # engages focus (or appends to the buffer) must not leak it into the next.
    "_focus_mode", "_focus_until", "_focus_missed_buffer",
    # ── single-element runtime state slots (core.state) ────────────────────
    "_sleep_mode", "_standby_mode", "_tts_muted", "_ambient_mode_active",
    # The ambient on/off setter writes the live AMBIENT_LISTEN_ENABLED flag
    # (2026-10-01); a test that toggled ambient must not leave it set.
    "AMBIENT_LISTEN_ENABLED",
    # switch_llm / set_brain now move the chat route with the backend
    # (2026-10-01, core.actions._apply_chat_brain): the monolith's
    # star-imported MODEL_ROUTING alias is mutated in place.
    "MODEL_ROUTING",
    "_daemons_paused", "_debug_mode", "_audio_master_enabled",
    "_audio_aec_enabled", "_audio_ns_enabled", "_audio_agc_enabled",
    "_jarvis_played_music_at", "_ambient_music_last_hit", "_ambient_music_hits",
    # (2026-12-11) the videos JARVIS started (core.media_now_playing.
    # note_started_media, stamped with the REAL clock by _streaming_auto_play):
    # a leaked title counts as "the music" for half an hour, and leaked into
    # core.actions' Apple Music reads it failed 16 tests/test_actions_sec2.py
    # tests in the v3.0.35 full gate.
    "_jarvis_started_media_titles",
    "_session_resume_done", "_main_loop_heartbeat",
    "_last_heartbeat_publish", "_main_loop_heartbeat_path_cache",
    "_bg_handoff_grace_s",
    "_silent_mic_warned", "_silent_mic_warned_at", "_silent_mic_warned_device",
    "_silent_mic_recover_s",
    # 2026-11-17: the owner-confirmed audio switch stamps (actions-09).
    "_owner_audio_switch",
    # 2026-11-17: the held-new-microphone state (speech-mic-announce).
    "_NEW_MIC_STATE",
    # ── voice fast-path latches (bobert_companion-local single-element lists) ─
    # Reset to [None]/[False] so a wake detector built (or a disable-latch
    # tripped) in one test can't bleed into the next. (tests/monolith/
    # test_monolith_voice_wiring.py also resets these locally; this makes the
    # heal global.) NOTE: a clean latch does NOT guarantee _standby_wake_detected
    # returns None — on a host with WAKE_WORD_AUTOSTART on it rebuilds a real
    # detector, so tests wanting the Whisper branch must still mock it.
    "_standby_wake_detector", "_standby_wake_disabled_for_session",
    # ── tray / action-dispatch queues + bookkeeping ────────────────────────
    "_pending_confirmation", "_pending_autocorrect_choice",
    # The pending-confirmation TTL stamp (2026-10-01). A stamp left by a test
    # that queued a real confirmation would make a LATER test's hand-built
    # queue look minutes old and lapse instead of running.
    "_pending_confirmation_at",
    # Blue/green handoff latch (2026-10-01): a test that consumed a handoff
    # would make a LATER test's boot restore skip START_IN_STANDBY.
    "_handoff_resumed",
    "_action_error_log", "_action_history",
    "_session_action_counts", "_session_app_names",
    # ── audio / device / capture state ─────────────────────────────────────
    "_device_cache", "_recent_spoken_messages", "_record_speech_taps",
    "_record_speech_active", "_pathb_mic_active", "_tts_playback_active",
    "_ambient_stream_active",
    # What record_speech's stream really opened on (2026-09-29). A record left
    # by a test that drove record_speech would make a later what_microphone
    # test answer from THAT test's fake device instead of its own fixture.
    "_live_capture_device",
    # Self-echo gate (2026-09-29): the last utterance's capture timing. A
    # window left by a test that drove record_speech would make a LATER
    # test's gate judge a different turn against it.
    "_last_capture_window",
    # Capture open-failure log throttle (2026-09-29): a leaked entry would
    # silence the NEXT test's first open-failure line.
    "_open_fail_log",
    # Capture-open backoff (R10, 2026-09-29): the unexpected-error traceback
    # dedupe (a leaked entry would silence the NEXT test's traceback). The
    # backoff object itself is reset in _restore_monolith_pristine — an
    # episode left open by a test whose open failed would make the NEXT
    # test's record_speech WAIT (really sleep) before it even tries.
    "_input_open_tb_seen", "_input_backoff_clock", "_input_backoff_sleep",
    # Noise gate (R10): when JARVIS's last heard line finished. A line
    # spoken by one test would make a LATER test's "thank you" a reply.
    "_last_jarvis_line",
    # PortAudio teardown-gate cells (2026-08-14): the diag/enroll owner
    # refcounts and the reinit latch. A leaked non-zero cell would make every
    # later _refresh_devices test silently defer its reinit; a leaked latch
    # would time out every claim.
    "_diag_capture_active", "_enroll_capture_active", "_pa_reinit_active",
    # Processing filler (2026-09-29): the two module objects, rebind-restored.
    # Rebinding alone would put back the SAME (possibly latched) instance, so
    # _restore_monolith_pristine also resets their internal state — see
    # _reset_filler_state. Tests that need filler state should still patch in
    # a FRESH ProcessingFiller / ClipCache rather than mutate these.
    "_processing_filler", "_filler_clips",
    # Filler handoff (speed plan R3, 2026-10-02): the turn's duck-hold cell.
    # A leaked True would make a LATER test's first voice turn give back a
    # hold it never took (the ducker count itself is reset in
    # _reset_filler_state).
    "_filler_duck_held",
    # ...and the pre-render's device flag: a leaked True would let a LATER
    # test's _speak pre-render with no clip playing (the in-flight Event is
    # set again in _reset_filler_state).
    "_filler_on_device",
    # Per-turn timing line (2026-09-29): rebind-restored, and its active turn
    # dropped in _restore_monolith_pristine — a turn left open by a test that
    # drove a capture would make a LATER test's dispatch print a stray
    # [turn-timing] line into output it asserts on.
    "_turn_timing",
    # Speed plan R1 (2026-10-01): the tail-probe detector (rebind-restored —
    # tests patch in a fake) and the boot-warmer registry + its started
    # latch (a leaked latch would make a later _run_boot_warmers start
    # nothing). The probe's single-flight cell holds a live Thread, which
    # cannot be deep-copied: it is reset in _restore_monolith_pristine.
    "_tail_vad", "_boot_warmers", "_boot_warmers_started",
    # Local prompt-prefix stability (2026-09-29): the conversation-activity
    # gates, the deferred-rebuild and re-prime single-flight cells and the
    # phrase-rotation cache. A leaked _turn_in_progress / pending rebuild /
    # running re-prime would make a LATER test's freeze or re-prime decision
    # pass or fail for the wrong reason. _system_prompt is rebind-restored so
    # a test that applied a rebuild cannot leak its prompt.
    "_system_prompt",
    "_phrase_rotation_last", "_last_convo_activity", "_turn_in_progress",
    "_utterance_in_progress", "_prompt_rebuild_pending",
    "_prompt_rebuild_waiter", "_reprime_running", "_reprime_again",
    "_reprime_prefix_hash",
    # Brain prefix (2026-10-04): the recorded stable head, the stage-A stamp
    # and the empty-reply streak. A leaked head would give a LATER test's
    # re-prime a stage-A; a leaked streak would fail its first empty over.
    "_system_prompt_head", "_stage_a_primed", "_local_empty_streak",
    # Local background traffic control (2026-09-29, r6): the owner-turn stamp
    # that opens the re-prime-after-eviction window, the prime's age / POST
    # mark (the hit / evicted diagnostic) and learn_from_turn's queue + worker
    # flag. A leaked owner stamp would make a LATER test's background call
    # schedule a real re-prime thread; a leaked worker flag would make every
    # later learn_from_turn queue a turn nobody drains. The shared gate in
    # core.local_traffic is reset in _restore_monolith_pristine.
    "_last_owner_turn_at", "_prev_owner_turn_at",
    "_reprime_primed_at", "_reprime_posts_mark",
    "_learn_pending", "_learn_worker_live",
    # Cold-first-turn fixes (NEW #8, 2026-10-02): the music-capture streak
    # (a leaked streak would let a LATER test's re-prime run over an
    # "utterance"), the worker's last outcome / attempt counter the boot
    # warm-up reads, and the main-loop start stamp (a leaked one would make a
    # LATER test's background call schedule a real re-prime thread).
    "_music_capture_streak", "_music_capture_last_at",
    "_reprime_last_outcome", "_reprime_outcome_seq", "_main_loop_started_at",
    # Owner-only learning (2026-09-30, core/learn_gate.py): the gate's
    # follow-up window and its classifier thread's flag. A leaked window would
    # let a LATER test's unaddressed turn teach; a leaked flag would park every
    # later turn in a queue nobody drains. LEARN_ONLY_FROM_OWNER itself is
    # pinned to the shipped default in MonolithGlobalsTestCase.run.
    "_learn_gate_state", "_learn_gate_live",
    # Memory-wipe generation + forgotten LTM window (2026-10-01). A leaked
    # bump would make a LATER test's queued turn look "from before a wipe"
    # and silently never learn; a leaked window would drop its LTM records.
    "_learn_epoch", "_ltm_forgotten",
    # The session's running summary (2026-10-01): its text, last-summarised
    # message, write time, trimmed backlog and wipe generation. A leaked
    # summary or marker would make a LATER test's checkpoint / shutdown
    # summary skip turns or fold in this test's session.
    "_session_running_summary", "_session_summary_marker",
    "_session_summary_at", "_session_trimmed", "_session_summary_gen",
    # Who wrote the last drained inject (2026-10-01): a leaked "test" would
    # make a later test's typed turn look like a harness line.
    "_last_inject_source",
    # The facts the last recall put in the prompt (2026-10-02, fact
    # provenance): a leaked record would answer a LATER test's "where did
    # you learn that" with this test's fact.
    "_ltm_last_recalled",
    # Recall threads still running (2026-11-17, _ltm_recall_start): a slow
    # fake recall one test left sleeping must not count against a LATER
    # test's in-flight cap (its recall would be "skipped" for the wrong
    # reason).
    "_ltm_recall_threads",
    # The last-turn time a restart restored (2026-11-17, conversation
    # resume): a leaked stamp would make a LATER test's restart save look
    # like it had a recent turn.
    "_restored_last_turn_at",
    # After-reply hooks (2026-10-01): the registered hooks, the armed turn and
    # the last encore thread. A leaked hook would be called by a LATER test's
    # dispatch; a leaked turn or live encore would arm / refuse one.
    "_AFTER_REPLY_HOOKS", "_after_reply_turn", "_after_reply_encore_thread",
    # Proactive-remark gates (2026-09-30): the owner's last MIC turn, the
    # remark history (repeat ring, spoken-remark times, last attempt, logged
    # hold) and the face-presence state (the detector's last detail, the
    # per-camera trackers and frame fingerprints). A leaked voice stamp or
    # tracker would make a LATER test's should_be_proactive pass or fail for
    # the wrong reason; a leaked remark would make a later remark a "repeat".
    "_last_owner_voice_at", "_proactive_recent", "_proactive_remarks_at",
    "_proactive_last_attempt_at", "_proactive_hold_logged",
    # ...the saved ring of earlier runs' remarks and the drop streak
    # (2026-11-17): a leaked remark would make a later one a "repeat", a
    # leaked streak would back a later test's attempt off.
    "_proactive_saved", "_proactive_drop_streak",
    # The speech-queue presence hold (2026-10-02): the last room-talk stamp,
    # the boot arm (a leaked True would hold a LATER test's queue for an
    # "absent" owner) and the logged hold kind.
    "_last_room_talk_at", "_presence_gate_armed", "_presence_hold_logged",
    # The gap after a budget deferral (PENDING_DEFER_GAP_S, 2026-11-17): a
    # leaked one would hold a LATER test's queue.
    "_pending_defer_gap",
    # The media hold (v3.0.10): the last video signal and the hold start (a
    # leaked stamp would hold or release a LATER test's queue), and the
    # owner turn's voice-context stamp (TTS_TURN_CONTEXT_TTL_S).
    "_media_hold_seen_at", "_media_hold_since", "_last_turn_ctx_at",
    "_media_hold_signal_cache",
    "_face_detect_last", "_face_presence_trackers", "_face_presence_fp",
    # "What was the first thing I asked" (v2.0.148): the session's opening
    # owner utterances. A test that recorded one would make a LATER test's
    # first-thing recall answer from THAT test's session. Its stamps (for
    # "forget the last hour") and its "start lost" latch (a leaked True would
    # silence every later test's record) are restored with it.
    "_session_opening_turns", "_session_opening_ts", "_session_opening_lost",
    # H-6 (2026-08-20): the abandoned-native-close count. A leaked non-zero
    # value would make every later _refresh_devices test silently defer its
    # reinit — the exact "green for the wrong reason" shape.
    "_pa_close_pending",
    # The playback keeper's owner cell (PLAYBACK_KEEPER, 2026-10-05): a
    # leaked True would make every later _refresh_devices test defer its
    # reinit for the keeper — green for the wrong reason, like the count.
    "_tts_keeper_active",
    # ...and the deferral LOG latch (_log_reinit_deferral is edge-triggered:
    # it prints only when the reason CHANGES). A test that ends deferred
    # leaves the latch on that reason, so the NEXT test's identical deferral
    # prints nothing and a "the deny line names its reason" assertion fails
    # on execution order alone (PaAbandonedCloseGateTests, 2026-09-30).
    "_pa_defer_logged",
    # The last capture's peak RMS. Written by the real record_speech and by
    # every INJECTED turn (floored at 2 x WHISPER_TRUST_RMS), read by
    # apply_capture_auto_gain on the next capture - so a value left by one
    # test boosted a LATER test's faked buffer into a different array
    # (StandbyWakeWiringTests, 2026-09-30).
    "_last_recording_peak",
    # ...and the last capture itself plus the media gate's playback probe for
    # it (2026-10-05). A test that runs the real record_speech (the self-echo
    # live sequences) left both behind; a LATER _note_room_talk then took
    # the "a capture exists" branch and asked the REAL media session whether
    # the PC was playing, so test_monolith_presence_hold's room-talk tests
    # failed whenever they ran after the self-echo tests and media happened
    # to be playing (found when test_monolith_keeper_on_slices re-ran the
    # self-echo classes earlier in the alphabet).
    "_last_capture_audio", "_last_capture_sr", "_media_probe",
    # Per-camera "a face is here" stamps. Since 2026-09-30 written only by
    # _face_presence_note on a SUSTAINED face; a stamp left by a test that
    # drove the face-track loop would make a later presence / gaze test see
    # the owner for the wrong reason.
    "_camera_last_seen",
    "_camera_failure_summary",
    # Camera quarantine + producer-liveness state (2026-09-05). A test that
    # benches a camera or fakes a stalled heartbeat must not leak it: a
    # leftover quarantine would make every later camera test silently skip
    # the device, and a leftover heartbeat would make the watchdog tests
    # green for the wrong reason.
    "_camera_quarantine", "_camera_pending_releases",
    "_face_track_heartbeat", "_face_track_stall_state",
    "_face_track_caps",
    # Side-tile webcam index resolver (2026-09-05). These five cells ARE the
    # DirectShow-enumeration leak gate, and leaving them untracked makes every
    # test that touches the resolver ORDER-DEPENDENT: once one test records a
    # device fingerprint, a later test's call short-circuits on it and returns
    # whatever is in _kinect_preview_webcam_idx instead of enumerating the
    # pygrabber list the test just installed — passing or failing on the
    # machine's real camera set rather than on the code under test.
    "_kinect_preview_webcam_idx", "_kinect_preview_webcam_resolved",
    "_kinect_preview_webcam_resolved_at", "_kinect_preview_webcam_fingerprint",
    "_kinect_preview_webcam_enumerated_at",
    # ...and the four cells behind the gate's fail-open ALARM. Same hazard, one
    # step removed: the alarm is throttled and edge-triggered, so a test that
    # leaves _webcam_fingerprint_degraded True (or the throttle stamped at a
    # mocked time) makes the NEXT test's warning silently not fire — a test
    # asserting the alarm would then fail for a reason that has nothing to do
    # with the code it is testing, and one asserting silence would pass
    # vacuously.
    "_webcam_fingerprint_degraded", "_webcam_fingerprint_degraded_since",
    "_webcam_fingerprint_warned_at", "_webcam_fingerprint_leaky_enums",
    # ...and the AMPLIFIER accounting (2026-09-06). These are the counters that
    # make "the amplifier fired" a checkable statement instead of a story, so a
    # test that leaks a non-zero window start would make the NEXT test's report
    # line silently not print (throttled + edge-triggered, exactly like the
    # alarm cells above), and a leaked invalidation count would let a soak-
    # honesty test pass on somebody else's failures.
    "_side_tile_gate_counts", "_side_tile_gate_window",
    # ...and the producer-owned decline note's per-slot throttle (2026-09-06).
    # Same edge-triggered hazard: a leaked timestamp makes the NEXT test's
    # "declined N own-handle open(s)" line silently not print, so a test
    # asserting the line fails for a reason unrelated to its own code.
    "_tile_open_declined_note",
    # ...and the camera-gate refusal-note throttle + the stale-tile throttle
    # (2026-09-29). Same edge-triggered hazard as the decline note above.
    "_camera_gate_refusal_noted", "_preview_starved_log",
    "_face_track_open_verdict",
    # ...and which devices have resolved to Media Foundation this process,
    # which decides _camera_open's no-DirectShow-fallback rule, and how each
    # device's last open ended (the gate's lock classification reads it).
    "_camera_msmf_seen", "_camera_open_last_result",
    # ...and the privacy-log "who is using a webcam" cache (a leaked entry
    # would make the next test's lock decision depend on this one's).
    "_camera_users_cache",
    # ...and which per-camera preview tiles this process has written
    # (2026-10-01). A key left by a test that published a tile makes a LATER
    # test's camera-off pass try to delete that key's file at whatever path is
    # in force by then - the tree's real data/ once the writer's temp-path
    # patch has been stopped.
    "_hud_percam_present",
    # ...and the camera-OPEN path's slot of the same gate, which
    # _dshow_name_to_index() owns. Same hazard as the resolver's cells above and
    # then some: this one is consulted by _open_capture and by the boot rescue,
    # so a fingerprint left behind by one test makes the NEXT test's
    # _dshow_name_to_index() answer out of a stale cache instead of the device
    # list the test just installed — i.e. green for the wrong reason.
    "_dshow_open_devices_cache",
    # The v3.0.29 black-run start stamps and the Kinect-slot "no webcam
    # fallback" note throttle. (The remembered SOFTWARE-camera list,
    # _dshow_soft_enum_state, is reset by _restore_monolith_pristine through
    # the monolith's own reset instead: it holds the enumeration worker's
    # Thread, which cannot be deep-copied, and a run whose first monolith
    # test came after a test that had already enumerated crashed here.)
    "_camera_black_run_since",
    "_kinect_slot_no_fallback_noted",
    # ── single-flight / barge-in counter cells (2026-07-08 bug-hunt) ────────
    # New single-element-list cells: reset in place so a test that abandons a
    # clone worker (leaving _voice_clone_inflight True) or accepts a barge-in
    # (bumping _tts_interrupt_seq) can't poison the next test.
    "_voice_clone_inflight", "_tts_interrupt_seq",
    # Device dialogues (2026-09-29): the running flag / handle, the
    # post-dialogue holds and the self-voiced set. A leaked flag would make a
    # later request_tts_interrupt test accept a stop with nothing playing; a
    # leaked hold would silence a later _speak_pending test.
    "_dialogue_active", "_dialogue_current", "_speech_hold_until",
    "_turn_hold_until", "_turn_hold_reason", "SELF_VOICED_ACTIONS",
    # (2026-09-30) the once-per-dialogue "yields the microphone" log latch.
    "_dialogue_mic_yield_logged",
    # Voice-loop cells (2026-10-01): the off-thread in-turn capture's holder
    # (a leaked Thread would make every later capture yield to it), why the
    # last idle listen ended early (a leaked "work" would skip a later test's
    # proactive turn), and the standby-greeting one-shot admit (a leaked
    # deadline would let a later wake-word-mode gate test admit a turn).
    "_offthread_capture", "_capture_yield_reason",
    "_standby_greet_admit_until",
    "_hud_state_cache", "_focused_window_state", "CAMERAS",
    # (2026-12-11) the HUD camera heartbeat's throttle/edge box: a leaked
    # live=True would turn a later test's first "off" call into a write.
    "_hud_cam_heartbeat_state",
    "last_speech_time", "last_face_seen", "_apple_music_last_seen",
    # ── STT / whisper model handles ────────────────────────────────────────
    "_stt", "_stt_device", "_stt_model_name", "_stt_engine",
    # ── listening lane (2026-10-04) ────────────────────────────────────────
    # The music gate's cached reading (a leaked "music" would gate a LATER
    # test's rescue / ambient batch / capture), its voice-ID tick mark and
    # "lost" log throttle, the per-capture voice memo (a leaked entry would
    # answer a later test's voice check from this one's fake), and the
    # listening-model placements + their once-per-model fallback latch. The
    # minute counter itself is replaced in _restore_monolith_pristine.
    "_music_state", "_music_vid_seen", "_music_lost_logged",
    # v3.0.38 live retest: his last foreground window and the player
    # windows JARVIS closed (the music hand-back) - one test's must never
    # be a later test's "his window".
    "_MUSIC_HIS_FOREGROUND", "_MUSIC_PAST_PLAYERS",
    "_capture_voice_memo", "_listen_placements", "_listen_fallback_logged",
    # ── listening over media (2026-10-05) ──────────────────────────────────
    # The mic bus's owner cell (a leaked True would defer every LATER
    # test's reinit), the lazily built bus / canceller / loopback / pre-gate
    # workers (a test's fake must never serve the next test), B2's carry,
    # D1's pending hit and its sequence, the last capture's meta, the
    # missing-reference state and the wake duck's seq / timer. The minute
    # counter and the ambient books are replaced in
    # _restore_monolith_pristine.
    "_mic_bus_active", "_mic_bus_obj", "_mic_bus_carry", "_media_aec_obj",
    "_loopback_obj", "_pregate_obj", "_loopveto_obj", "_pregate_hit",
    "_pregate_seq", "_last_capture_meta", "_aec_ref_missing",
    # The capture chain (v3.0.26, core/capture_chain.py): the last capture's
    # raw clip / clip level / STT clip, the ambient-dedupe capture spans, and
    # the rescue / held-noise counters.
    "_last_capture_raw", "_last_recording_clip_peak", "_last_capture_stt",
    "_capture_spans", "_capture_open_since", "_vad_held_prev",
    "_empty_rescue_skipped",
    "_aec_ref_quiet_since", "_aec_tts_device_checked", "_aec_backend_said",
    "_wake_duck_seq", "_wake_duck_timer", "_listen_aec_frames",
    "_reanchor_taken", "_mic_stream_closed_at",
    # 2026-10-09 review: the bus audio already spent (a clip, a turn).
    "_mic_bus_clip_end", "_mic_bus_turn_end",
    # ── local-LLM / ollama latches + caches ────────────────────────────────
    "_RESOLVED_LOCAL_LLM_MODEL", "_OLLAMA_INSTALL_TRIGGERED",
    "_OLLAMA_PULL_TRIGGERED", "_LOCAL_VISION_PULL_TRIGGERED",
    "_LOCAL_CHEATSHEET_CACHE",
    # ── TTS prosody singletons + layer/loop refs ───────────────────────────
    "_tts_layer", "_last_wry", "_last_intent_override", "_last_mood",
    "_last_user_text", "_last_emotion", "_last_voice_route", "_last_user_tone",
    "_tts_loop", "_tts_loop_thread", "_barge_in_interrupted",
    # ── wake-word barge-in (feat/barge-in) ─────────────────────────────────
    # _tts_current_text is the single-element echo-gate cell published by
    # _speak(); restored in place. (_tts_interrupt is a threading.Event —
    # identity-restored only, so tests that set() it must clear() it in
    # their own cleanup.)
    "_tts_current_text",
    # ── subprocess handles + logging ───────────────────────────────────────
    "_hud_process", "_tray_process", "_reticle_process",
    "_log_file_handle", "_log_file_path",
    # ── misc boot/runtime singletons ───────────────────────────────────────
    "_prior_power_plan_guid", "_pyautogui", "_SINGLETON_HELD_FD",
)

# Captured ONCE, lazily, before the first monolith test body runs. Maps each
# tracked name to a (kind, pristine_deepcopy) pair so we can restore in place.
_MONOLITH_PRISTINE: dict = {}
_MONOLITH_PRISTINE_READY = False
# Restore slots _capture_monolith_pristine could not deep-copy (named on
# stderr when it skipped them; a test can read the list).
_MONOLITH_PRISTINE_SKIPPED: list = []

# Container kinds we restore IN PLACE to preserve object identity (so the
# re-exported aliases in core.state / consumer skills keep pointing at the
# same live object). Everything else is restored by rebinding the attribute.
_IN_PLACE_TYPES = (list, dict, set, deque)


def _capture_monolith_pristine(bc) -> None:
    """Snapshot the import-time value of every tracked global, exactly once."""
    global _MONOLITH_PRISTINE_READY
    if _MONOLITH_PRISTINE_READY:
        return
    for name in _MONOLITH_RESTORE_NAMES:
        if not hasattr(bc, name):
            continue
        val = getattr(bc, name)
        if isinstance(val, _IN_PLACE_TYPES):
            # Deep-copy so nested mutation (e.g. CAMERAS' inner dicts, the
            # device-cache values) is captured, not aliased. A slot that cannot
            # be deep-copied (it holds a thread or a lock) is skipped rather
            # than crashing the whole run before its first monolith test -
            # but NAMED, once (this runs once per run), on stderr: a skipped
            # slot is never restored between tests, so a leak through it must
            # never be silent. Reset such a slot in _restore_monolith_pristine
            # by hand (as _dshow_soft_enum_state is) or keep it copyable.
            try:
                _MONOLITH_PRISTINE[name] = ("inplace", copy.deepcopy(val))
            except Exception as e:
                _MONOLITH_PRISTINE_SKIPPED.append(name)
                print(f"[monolith-harness] restore slot {name!r} cannot be "
                      f"deep-copied ({type(e).__name__}); it is NOT restored "
                      f"between tests", file=sys.stderr)
                continue
        else:
            # Scalars / module refs / handles: keep the reference itself.
            _MONOLITH_PRISTINE[name] = ("rebind", val)
    _MONOLITH_PRISTINE_READY = True


def _restore_monolith_pristine(bc) -> None:
    """Deep-restore every tracked global to its captured pristine baseline.

    Mutable containers are cleared + refilled on the SAME object so aliases
    stay valid; scalars / refs are reassigned. Never raises (a restore failure
    must not mask the test's own result)."""
    for name, (kind, pristine) in _MONOLITH_PRISTINE.items():
        try:
            if kind == "inplace":
                cur = getattr(bc, name, None)
                fresh = copy.deepcopy(pristine)
                if isinstance(cur, list):
                    cur[:] = fresh
                elif isinstance(cur, dict):
                    cur.clear()
                    cur.update(fresh)
                elif isinstance(cur, set):
                    cur.clear()
                    cur.update(fresh)
                elif isinstance(cur, deque):
                    cur.clear()
                    cur.extend(fresh)
                else:
                    # The object was rebound to a non-container by a leaky
                    # test (e.g. patch.dict resurrecting a different type) —
                    # put the pristine container back wholesale.
                    setattr(bc, name, fresh)
            else:
                setattr(bc, name, pristine)
        except Exception:
            # Best-effort: a single stubborn slot must not abort the rest.
            pass
    _reset_filler_state(bc)
    _reset_camera_gate(bc)
    # The remembered software-camera list (v3.0.29), kept for a minute: a list
    # left by one test's fake pygrabber would pin the NEXT test's fingerprint.
    # Back to its import-time values, worker included: a previous test's
    # worker still finishing would otherwise be joined (and its answer taken)
    # by the next test instead of that test starting its own. A worker only
    # ever writes its OWN box, so forgetting it here is safe.
    try:
        with bc._dshow_soft_enum_lock:
            bc._dshow_soft_enum_state.update(names=None, at=0.0, worker=None,
                                             box=None, started=0.0)
    except Exception:
        pass
    try:
        bc._turn_timing.reset()
    except Exception:
        pass
    # The music gate's minute counter (2026-10-04): counts or a "had music"
    # mark left by one test would print a minute line into a LATER test's
    # output. A fresh one per test.
    try:
        bc._music_counter = bc._music_gate.MinuteCounter()
    except Exception:
        pass
    # Listening over media (2026-10-05): the same for its minute line and the
    # "ambient heard the name, main dropped" books.
    try:
        bc._listen_counter = bc._lm.MinuteCounter()
        bc._ambient_match = bc._lm.AmbientMatch()
        bc._drm_fallback = bc._lm.DrmFallback()
    except Exception:
        pass
    # R1 tail probe (2026-10-01): a probe thread left by one test would make
    # a LATER test's capture skip its probe (one in flight at a time), and a
    # logged latch would hide its "tail probe off" line. Reset in place.
    try:
        bc._tail_probe_state["thread"] = None
        bc._tail_probe_state["off_logged"] = False
    except Exception:
        pass
    # A test that failed while a background job held the shared gate must
    # not make every later tagged call wait out the deferral cap.
    try:
        bc._lt.GATE.reset()
    except Exception:
        pass
    # Exact prompt sizes (core/prompt_budget.EXACT, 2026-10-04): one test's
    # reply or re-prime count must not size a LATER test's prompt.
    try:
        bc._prompt_budget.EXACT.clear()
    except Exception:
        pass
    # Guest mode (core/guest_mode.py, 2026-10-02): one process-wide flag. A
    # test that left it on would make every LATER test's merge_memory /
    # learn_from_turn / LTM write a silent no-op (green or red for the wrong
    # reason). The shipped state is off.
    try:
        bc._guest_mode.set_on(False)
    except Exception:
        pass
    # Audio flap governor (2026-09-29): one process-wide instance, rebound
    # never, so its flip history / held sentence / storm must be wiped in
    # place — a storm left open by one test would keep the NEXT test's
    # device announcements quiet (green or red for the wrong reason).
    try:
        bc._audio_flap.reset()
    except Exception:
        pass
    # Self-echo registry (core/self_echo.py, 2026-09-29): every real _speak /
    # play_with_lipsync a test runs is remembered there on the REAL monotonic
    # clock, so a line spoken by one test would make a LATER test's mic
    # transcript of the same words a "self-echo" (dropped for the wrong
    # reason). Wiped in place.
    try:
        bc._self_echo._reset_for_tests()
    except Exception:
        pass
    # The VAD floor and its "[vad-floor]" book (v3.0.26): one process-wide
    # instance each. A floor one test's idle chunks measured would raise a
    # LATER test's capture start threshold (green or red for the wrong
    # reason). Wiped in place.
    try:
        bc._vad_floor.reset()
        bc._vad_book.reset()
    except Exception:
        pass
    # Capture-open backoff (R10, 2026-09-29): one process-wide instance, so
    # its episode is wiped in place (see _MONOLITH_RESTORE_NAMES).
    try:
        bc._input_open_backoff.reset()
    except Exception:
        pass
    # The local prompt budget's observed window (2026-10-02): a fake Ollama
    # reply with a small prompt_eval_count reads as a truncation and would
    # shrink every LATER test's budget. Process-wide, so cleared in place.
    try:
        bc._prompt_budget.OBSERVED_WINDOW.clear()
    except Exception:
        pass
    # The open offer (core.offer_reply.OpenOffer, 2026-10-02): one process-
    # wide instance, so a turn one test ended on an offer would hand a LATER
    # test's "yes" an OFFER ACCEPTED note. Cleared in place.
    try:
        bc._open_offer.clear()
    except Exception:
        pass
    # The opened-window ledger (core.opened_ledger, 2026-10-02 streaming
    # S1/S4; release-177 interaction audit): one process-wide list, so a
    # window one test "opened" (a media-window placement, open_on_monitor)
    # would be what a LATER test's "close that" closes and where its click
    # or look at "the page" aims. Emptied in place.
    try:
        from core import opened_ledger as _opened_ledger
        _opened_ledger.reset()
    except Exception:
        pass
    # Process-wide state three 2026-10-02 branches added, which the per-test
    # restore did not know about (integration audit, claude/integrate-1002):
    #  * the retired-model guard (core.claude_model_guard.GUARD): a model one
    #    test marked gone would make a LATER test's Claude call raise
    #    RetiredModelError, and the turn checker's 'on' retry stand down;
    #  * R5's once-per-caller untagged-call set: a caller one test logged
    #    would hide the same line from a LATER test;
    #  * the turn checker's shadow worker queue: a check one test queued
    #    would run (and write its row) during a LATER test. Drained, bounded.
    try:
        from core.claude_model_guard import GUARD as _model_guard
        _model_guard.reset()
    except Exception:
        pass
    try:
        bc._untagged_local_seen.clear()
    except Exception:
        pass
    # A worker wedged by some test would cost every LATER test the full bound,
    # so one timeout switches the drain off for the rest of the process.
    try:
        if _TURN_CHECK_DRAIN[0] and not bc._turn_check_flush(2.0):
            _TURN_CHECK_DRAIN[0] = False
            print("[monolith-harness] the turn-check worker did not drain "
                  "in 2 s - no longer draining it between tests",
                  file=sys.stderr)
    except Exception:
        pass


_TURN_CHECK_DRAIN = [True]
_MISSING = object()


def _heal_leaked_mocks(bc, before: dict, test_id: str) -> list:
    """Put back any bobert_companion attribute a test left as a mock.

    The tracked-names list above cannot cover the module's FUNCTIONS, and a
    function can be leaked as a mock: patch.dict(bc.__dict__) stopped AFTER a
    sibling patch.object restores a snapshot that CONTAINS that sibling's mock
    (the _tts_layer case in the header). On 2026-09-30 that left
    _resolve_tts_preset as a MagicMock returning ('amused', gain 2.0), and
    every later synthesise() in the process spoke through it - seven
    test_monolith_voice_clone tests failed in the full tier and passed alone.

    ``before`` is a shallow copy of the module dict taken as THIS test
    started, so an attribute that was already a mock then (a class-level
    patch from setUpClass) is left alone: only a mock this test introduced
    and did not remove counts as its leak. The healed names are printed with
    the test id, because a silent heal would hide the leaking test. Returns
    them. Never raises."""
    healed: list = []
    try:
        from unittest import mock as _mock
        for name, val in list(vars(bc).items()):
            if not isinstance(val, _mock.NonCallableMock):
                continue
            prev = before.get(name, _MISSING)
            if isinstance(prev, _mock.NonCallableMock):
                continue
            try:
                if prev is _MISSING:
                    delattr(bc, name)
                else:
                    setattr(bc, name, prev)
                healed.append(name)
            except Exception:
                pass
        if healed:
            print(f"[monolith-harness] {test_id} left a mock on "
                  f"bobert_companion: {', '.join(sorted(healed))} - "
                  f"restored; fix the test's patch order", file=sys.stderr)
    except Exception:
        pass
    return healed


def _reset_camera_gate(bc) -> None:
    """Give the NEXT test a camera gate with no history (2026-09-29).

    The gate is one process-wide object (bc._camera_gate, also installed in
    audio.kinect_bridge), and its whole job is to REMEMBER: a backoff rung, a
    lock, a USB-storm cool-down, the last open for the min-gap and the boot
    stagger. A test that fails an open would otherwise make every later test's
    open of that device a refusal - pass or fail on execution order. The same
    object is kept (only its state is cleared) so the bridge's reference stays
    valid, and it keeps its PRODUCTION rule values: tests that need a different
    rule build their own gate. Never raises."""
    try:
        gate = getattr(bc, "_camera_gate", None)
        if gate is not None:
            gate.reset()
    except Exception:
        pass


def _reset_filler_state(bc) -> None:
    """Reset the shared processing-filler objects to their import-time state.

    The rebind restore above puts back the same ProcessingFiller / ClipCache
    INSTANCES, so a test that ran a real teardown entry (the tray restart
    branch, the blue/green teardown, _release_native_resources) would leave
    the shared filler latched off (closed) for the rest of the process — and
    every later test using it would pass or fail for the wrong reason. Never
    raises."""
    try:
        f = bc._processing_filler
        with f._lock:
            f._closed = False
            f._current = None
            f._playing = 0
            f._captures = 0
            f.last_reason = ""
        f._idle.set()
    except Exception:
        pass
    try:
        c = bc._filler_clips
        with c._mu:
            c._clips.clear()
            c._rejected = set()
        c._warming = False
    except Exception:
        pass
    # Speed plan R3: a pre-render left "in flight" by a failed test would
    # make every LATER filler clip wait out the handoff bound.
    try:
        bc._prerender_idle.set()
    except Exception:
        pass
    # Speed plan R3: a FILLER_DUCK_HOLD hold left on the shared ducker by a
    # failed test would make every LATER test's restore() a no-op.
    try:
        d = bc._audio_ducker
        with d._lock:
            d._holds = 0
            d._held_ducked = False
    except Exception:
        pass


def shift_monotonic(testcase, seconds: float = 30 * 86400.0) -> None:
    """Shift time.monotonic() forward for one test, so a stamp of "N seconds
    ago" (monotonic() - N) stays positive on a freshly booted machine.

    monotonic() counts from boot. After an overnight Windows Update restart
    (Dell gate 2026-10-02 03:36, ~26 min of uptime) "8 hours ago" came out
    negative, and the code under test rightly read it as "never" - six tests
    failed for the machine's uptime, not for a bug."""
    import time as _time
    from unittest import mock as _mock
    real = _time.monotonic
    patcher = _mock.patch.object(_time, "monotonic", lambda: real() + seconds)
    patcher.start()
    testcase.addCleanup(patcher.stop)


@requires_monolith
class MonolithGlobalsTestCase(unittest.TestCase):
    """Base for every monolith test class.

    Loads the cached monolith once per class (``setUpClass``) and guarantees
    that the tracked bobert_companion globals are deep-restored to their
    pristine import-time values after EVERY test — wrapping the subclass's
    own setUp/test/tearDown in ``run()`` so the cleanup can't be shadowed by a
    subclass that overrides setUp/tearDown without calling ``super()``."""

    bc = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.bc = load_monolith()

    def run(self, result=None):
        # On the light-deps CI runner / ci-sim the monolith can't import, so
        # these classes are @requires_monolith-skipped. Don't call
        # load_monolith() (it would raise ModuleNotFoundError before the skip
        # is reported) — just let super().run() record the skip.
        if not MONOLITH_AVAILABLE:
            return super().run(result)
        bc = self.bc if self.bc is not None else load_monolith()
        _capture_monolith_pristine(bc)
        # Neutralise owner-specific LLM routing (this dev box's user_settings.json
        # sets MODEL_ROUTING / AMBIENT_LEARNING_FORCE_LOCAL to local) so EVERY
        # monolith test runs against the shipped defaults and stays deterministic
        # regardless of the box it runs on. Tests that want a route override it
        # explicitly. Restored after the test.
        import core.config as _cfg
        _saved_route = dict(_cfg.MODEL_ROUTING)
        _saved_force = _cfg.AMBIENT_LEARNING_FORCE_LOCAL
        # The ambient setter mirrors its choice into core.config too
        # (2026-10-01); restored below like the routing.
        _saved_ambient = _cfg.AMBIENT_LISTEN_ENABLED
        _cfg.MODEL_ROUTING = {"chat": "auto", "vision": "auto", "ambient": "auto"}
        _cfg.AMBIENT_LEARNING_FORCE_LOCAL = False
        # The owner's box turns owner-only learning on; every learner test
        # expects the shipped default (off) unless it patches it on itself.
        _saved_owner_only = getattr(bc, "LEARN_ONLY_FROM_OWNER", None)
        if _saved_owner_only is not None:
            bc.LEARN_ONLY_FROM_OWNER = False
        # Same for the voice clone (2026-10-03): the owner's box may select
        # it, and every speech test expects the shipped default (off) unless
        # it patches the clone on itself.
        _saved_clone = getattr(bc, "VOICE_CLONE_ENABLED", None)
        if _saved_clone is not None:
            bc.VOICE_CLONE_ENABLED = False
        # The playback keeper (2026-10-05) ships ON, and its own thread opens
        # an OutputStream asynchronously - it could outlive a test's patch of
        # bc.sd. Every test runs with it OFF (and _keeper_open_stream itself
        # refuses under a test run behind that); a keeper test turns it on
        # with its own fakes, and test_monolith_keeper_on_slices re-runs the
        # audio-path classes with it ON. Restored, and the keeper switched
        # off, below.
        _saved_keeper = getattr(bc, "PLAYBACK_KEEPER", None)
        if _saved_keeper is not None:
            bc.PLAYBACK_KEEPER = "off"
        _saved_primed = getattr(bc, "PLAYBACK_PRIMED_STREAM", None)
        if _saved_primed is not None:
            bc.PLAYBACK_PRIMED_STREAM = False
        # Batched ambient learning (2026-10-12) ships ON: learning jobs wait
        # for a quiet minute on a batcher thread. Every test runs with it OFF
        # (each job runs inline, as before); a learn-batch test turns it on
        # with its own fakes. Restored below.
        _saved_learn_batch = getattr(bc, "LEARN_BATCH_ENABLED", None)
        if _saved_learn_batch is not None:
            bc.LEARN_BATCH_ENABLED = False
        # The think-capability probe (v3 W16) ships ON and asks the Ollama
        # server for an unknown model family. Every test runs with it OFF (the
        # name table only, no socket); the probe tests turn it on with a faked
        # probe. Restored below.
        _saved_think_probe = getattr(bc, "THINK_CAPABILITY_PROBE", None)
        if _saved_think_probe is not None:
            bc.THINK_CAPABILITY_PROBE = False
        # The turn trace (v3 W20) ships ON: it schedules a debounced writer
        # timer per finished turn. Every test runs with it OFF; a turn-trace
        # test turns it on with its own throwaway data dir. Restored below.
        _saved_turn_trace = getattr(bc, "TURN_TRACE", None)
        if _saved_turn_trace is not None:
            bc.TURN_TRACE = False
        # Start clean too, not only end clean: anything that ran before the
        # first monolith test (an import-time Kinect pump, a light-tier test)
        # may have left history in the process-wide camera gate.
        _reset_camera_gate(bc)
        # v3.0.10 review (ARRIVAL_QUIET_ALL_MOMENTS): an earlier skill test
        # that fired the arrival briefing must not keep this test's
        # moment-lines and spontaneous remarks quiet.
        try:
            _aq = sys.modules.get("core.arrival_quiet")
            if _aq is not None:
                _aq._arrived_at[0] = 0.0
        except Exception:
            pass
        # 2026-11-17 (core/queue_receipts): a skill's receipt hook registered
        # by an earlier test, or lines an earlier test's drain dropped, must
        # not reach this test (its away answer would name them).
        try:
            from core import queue_receipts as _qr
            _qr.reset()
        except Exception:
            pass
        _before = dict(vars(bc))
        try:
            return super().run(result)
        finally:
            _restore_monolith_pristine(bc)
            _heal_leaked_mocks(bc, _before, self.id())
            try:
                from core import queue_receipts as _qr
                _qr.reset()
            except Exception:
                pass
            _cfg.MODEL_ROUTING = _saved_route
            _cfg.AMBIENT_LEARNING_FORCE_LOCAL = _saved_force
            _cfg.AMBIENT_LISTEN_ENABLED = _saved_ambient
            if _saved_owner_only is not None:
                bc.LEARN_ONLY_FROM_OWNER = _saved_owner_only
            if _saved_clone is not None:
                bc.VOICE_CLONE_ENABLED = _saved_clone
            if _saved_keeper is not None:
                bc.PLAYBACK_KEEPER = _saved_keeper
            if _saved_primed is not None:
                bc.PLAYBACK_PRIMED_STREAM = _saved_primed
            if _saved_learn_batch is not None:
                bc.LEARN_BATCH_ENABLED = _saved_learn_batch
            if _saved_think_probe is not None:
                bc.THINK_CAPABILITY_PROBE = _saved_think_probe
            if _saved_turn_trace is not None:
                bc.TURN_TRACE = _saved_turn_trace
            try:
                bc._playback_keeper.set_enabled(False)
            except Exception:
                pass
