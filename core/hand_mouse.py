"""Hand mouse (air mouse v2): drive the cursor with a pinch, seen by the webcam
hand tracker (tools/hand_tracker_service.py, ws://127.0.0.1:8793).

This module is PURE logic plus one thin Windows input class. Nothing here
imports Windows modules at import time, and every OS effect goes through the
`MouseOutput` interface, so tests drive the whole state machine with a fake and
the real cursor is never touched while developing.

Owner context: the Kinect air mouse was turned OFF on 2026-10-13 because it kept
stealing his cursor. So everything here is deliberate and conservative.

WHAT TRIGGERS WHAT  (the gesture states come from tools/handtrack_gestures.py,
the single source of truth; nothing is re-derived here)
  ENGAGE      the engine's `pinch_hold` event: a pinch held PINCH_HOLD_S (0.6 s)
              while the pinch point spans <= 1.0 hand sizes (that is the "held
              fairly still" test, with the engine's own hysteresis: pinch on at
              strength 0.75, off below 0.50). Only while the hand mouse is
              enabled and nothing blocks it. Engaging never clicks or drags: the
              pinch that engaged is CONSUMED, the cursor only starts following
              once that pinch is released.
  MOVE        cursor = pinch point (midpoint of thumb tip and index tip) mapped
              from a central box of the camera view (BOX, normalised mirrored
              frame) to the screen, through a One Euro filter (adaptive low
              pass, dt-aware so it works at 12 fps and at 30) and a dead zone.
  CLICK       a quick pinch and release (held < DRAG_HOLD_S, 0.40 s) = ONE left
              click, at the position the cursor had when the pinch began (the
              cursor is frozen for the duration of a pinch, so closing the
              fingers cannot nudge the click).
  DRAG        a pinch held >= DRAG_HOLD_S presses the left button; moving the
              hand drags; releasing the pinch releases the button. Because the
              engaging pinch is consumed, a drag can only start from a SECOND,
              deliberate pinch.
  DISENGAGE   an open palm facing the camera held STILL for palm_release_s (0.4 s;
              moving open hand is the normal follow pose, so it must hold still;
              HAND_MOUSE_PALM_RELEASE_S = 0 turns this off) | the
              hand gone from the frame HAND_GONE_S (1.0 s) | the tracker
              stopping or disconnecting | "hand mouse off" / "hand tracking off"
              | a blocker (game mode, fullscreen app in front, in a call) |
              the real mouse being moved by hand (the cursor is somewhere other
              than where we put it: YIELD_PX). Any held button is released.
  SCROLL      (2026-10-20, owner: "I also need a way to scroll") while ENGAGED,
              with ONE usable hand in view: close a FIST and hold it
              scroll_hold_s (0.2 s), then move it up / down - the page follows
              the hand like grabbing it (natural scrolling; scroll_natural =
              False flips it). The amount is proportional to the vertical
              distance from where the fist closed, past a dead zone of
              scroll_deadzone_hs hand sizes, capped at scroll_max_rate wheel
              units/s. The cursor does not move while scrolling; opening the
              hand ends it. Wheel events go out through MouseOutput.wheel (the
              same SendInput path as the clicks). HAND_MOUSE_SCROLL_ENABLED.
  TWO HANDS   while the webcam two-hand window grab (core/hand_two_hand.py) is
              active the hand mouse stands down: it disengages, releasing any
              button, and cannot engage (the Kinect air mouse does the same).
  NOT DONE    right click (not trivial and safe). (Multi-monitor: v3.0.32
              REACH below.)

RECOGNITION RULES (2026-10-20, owner: "I don't want false triggers" - typing,
talking with his hands, scratching his face, a classmate's hand in frame).
Every threshold is a Params field (named, commented, tunable):
  * a hand counts only when it is USABLE: tracker score >= min_score_on and
    size >= min_size_on (a fraction of the frame height; too far / too small =
    ignored) to become usable, and it stays usable down to the looser
    min_score_off / min_size_off (hysteresis: entering is stricter than
    staying). A hand that just came into view is ignored for settle_s.
  * every hand STATE (pinch / fist / open ...) is debounced again here: a new
    state must persist confirm_min_frames frames AND confirm_s seconds, so the
    frame count scales with the measured frame rate. A one-frame pinch is no
    click, a one-frame fist is no scroll.
  * engaging needs the tracker's pinch_hold AND a pinch confirmed here for
    engage_pinch_s, from a usable, settled hand; never within input_quiet_s of
    the owner's own keyboard / mouse input (MouseOutput.idle_s), nor right
    after "you moved the mouse".
  * ONE owner hand. v3.0.29 round 3: once engaged, the owner is the PHYSICAL
    hand whose path the cursor has been following - not a Left/Right label
    (MediaPipe's flips on ~12% of gestures) and not a tracker id (the tracker
    can hand the owner's id to the other hand while the owner is missed). A
    small predictor follows the owner's hand and every other hand seen beside
    it, and a hand continues the owner only inside the owner's motion GATE;
    anything else is someone else's hand and never steers or clicks
    (HandMouse._note_engaged, the gate_* / pred_* Params).
  * v3.0.29 (the Kinect as the main camera): with HAND_MOUSE_MIN_SCORE /
    HAND_MOUSE_MIN_HAND_SIZE unset (None) the score / size limits are the
    CAMERA's (camera_limits(), the gesture engine's table: webcam 0.80 / 0.10
    as before, Kinect 0.70 / 0.06). The camera comes from each "hands"
    message's "camera" key (the tracker follows each frame's header), before
    the first one from Params.from_config(camera=...). HAND_MOUSE_SIDE limits
    who may ENGAGE to one hand; HAND_MOUSE_ENGAGE_HOLD_S is engage_pinch_s.

INTENT GATES (v3.0.32; live 2026-11-27/28 on the Kinect: 44 engages, ~35 of
them the owner's hand resting on the REAL mouse, read as a still pinch). Off in
a plain Params(), on through Params.from_config (GATE_KEYS / core/config.py):
  G1  every frame and tick, in every phase, the real cursor is compared with
      where the hand mouse left it (or where it was at the engage): moved by
      more than yield_px = "you moved the mouse". A key or a real click (input
      newer than our own latest injection, by idle_s) pauses air clicks, drags
      and scroll for real_input_pause_s and ends a scroll; real input that
      keeps up (real_input_letgo_s of real_input_window_s) lets go.
  G2  the engaging pinch still closed engage_release_max_s after "engaged" is a
      grip: cancelled before the cursor moves; that pinch cannot re-engage.
  G3  the desk band (desk_band "log" | "on", engage_max_y / per camera): a pinch
      low in the frame is at desk height; "log" (shipped) only logs.
  G4  a scroll needs scroll_arm_s of following, a fist held still
      (scroll_still_hs) for scroll_hold_s away from the frame edge
      (scroll_edge), no real input for scroll_quiet_s, and never comes from a
      pinch that turned straight into a fist (scroll_not_from_pinch).
  G6  the Kinect's quiet window is at least input_quiet_kinect_s, and a pinch
      hold refused by the quiet window or the band is retried while that pinch
      is held (engage_retry_s).
  click arm: no click / drag in the first click_arm_s of following.
  T6  numbers-only lines: the engage, each episode end, each injected click /
      press / release, each scroll end; a 'gate:' line per refusal.

RETICLE: reticle() describes what the on-screen reticle (hud/
jarvis_air_cursor.py, the Kinect air mouse's overlay) should show; the skill
publishes it (skills/hand_tracking.py). This module never writes files.

MULTI-MONITOR: in a plain Params() (monitor "primary") the box maps to the
PRIMARY monitor, exactly as before v3.0.32. To use another one set
core.config.HAND_MOUSE_SCREEN_RECT = (left, top, width, height) in virtual
desktop pixels, e.g. (-1920, 0, 1920, 1080) for a 1080p monitor left of the
primary. (Windows reports those through the same coordinate space SetCursorPos
uses.) DPI: the numbers are in the same pixel space SetCursorPos takes, so a
DPI-aware JARVIS gets physical pixels.

REACH (v3.0.32, owner 2026-11-28: "stretch over all for now and we'll tune
it"; live, every engage teleported the cursor to the primary and pinned it
there). Through Params.from_config (REACH_KEYS / core/config.py):
  monitor     "span" (shipped): the box maps to the box around EVERY monitor
              (MouseOutput.monitors(), read from the OS at each engage; no
              layout is ever written down), monitors above / below included;
              "cursor": the monitor under the cursor at the engage; "primary":
              exactly the behaviour before v3.0.32 (none of the below).
              HAND_MOUSE_SCREEN_RECT set to a rect still wins ("span" = unset).
  holes       every target is clamped to the NEAREST POINT ON A REAL MONITOR
              (nearest_on), never into a gap between monitors, so Windows never
              has to move the cursor itself and the real-mouse yield (G1),
              which compares with where the hand mouse put it, cannot mistake
              a gap for "you moved the mouse". If the OS did move it because a
              monitor went away mid-use, the fresh list explains it (no yield).
  no teleport start_at_cursor: the first placement after engaging is where the
              cursor already is; that start offset bleeds off only with the
              hand's travel (offset_bleed of it, past a short rope that tracking
              noise never stretches) or by pushing past the edge, so the whole
              desktop stays reachable and a still hand never drifts. What a
              drag or a scroll leaves (the cursor stays, the hand moved) joins
              it and fades the same way; a gap's depth never does.
  precision   scale_deadzone: the span maps one hand movement to more pixels
              (x3 over three monitors side by side), so the dead zone and the
              filter's speed gain work in one-monitor units (per axis); a still
              hand stays as still as on one monitor.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

LOG = "  [hand-mouse]"

# landmark indices (MediaPipe)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17

# phases
IDLE = "idle"              # enabled, waiting for the engage pinch-hold
ENGAGING = "engaging"      # engaged; waiting for the engaging pinch to be released
ENGAGED = "engaged"        # following the pinch point
# sub-states while ENGAGED
FREE = "free"              # no pinch: the cursor follows the hand
PENDING = "pending"        # a pinch began: cursor frozen, click or drag undecided
DRAG = "drag"              # left button held, the cursor follows the hand
SCROLL = "scroll"          # fist held: vertical hand motion scrolls, cursor frozen

WHEEL_DELTA = 120          # one wheel notch (Windows WHEEL_DELTA)

# The per-camera recognition limits for when tools/handtrack_gestures.py cannot
# be imported: a copy of its CAMERA_LIMITS (a test pins the two equal).
_FALLBACK_LIMITS = {
    "webcam": {"score_on": 0.80, "score_off": 0.60,
               "size_on": 0.10, "size_off": 0.075},
    "kinect": {"score_on": 0.70, "score_off": 0.55,
               "size_on": 0.06, "size_off": 0.045},
}


def camera_limits(kind: str) -> dict:
    """{score_on, score_off, size_on, size_off} for a camera kind: the gesture
    engine's own table (tools/handtrack_gestures.camera_limits, pure Python),
    so the hand mouse and the tracker's events agree on what a usable hand is.
    The webcam's for any other kind. Never raises."""
    try:
        from tools import handtrack_gestures as _hg
        lim = _hg.camera_limits(kind)
        if all(k in lim for k in ("score_on", "score_off", "size_on", "size_off")):
            return lim
    except Exception:
        pass
    return dict(_FALLBACK_LIMITS.get(str(kind or "").strip().lower(),
                                     _FALLBACK_LIMITS["webcam"]))


def side_setting(v) -> str:
    """HAND_MOUSE_SIDE -> "Right" | "Left" | "" (= either hand; "any" and
    anything unrecognised). Never raises."""
    try:
        t = str(v or "").strip().lower()
    except Exception:
        return ""
    return {"right": "Right", "left": "Left"}.get(t, "")


# G3: the Kinect's desk band starts this far down the box (0.72 on the live
# box [0.25, 0.40, 0.75, 0.98]: 56 of 68 live pinch_holds were lower).
DESK_BAND_FRACTION = 0.55
DESK_BAND_MODES = ("off", "log", "on")

# v3.0.32 intent gates: (config key, Params attribute, SHIPPED value). A plain
# Params() keeps every gate off; Params.from_config takes the key's value and,
# for an unset key (None) or a bad value, the shipped one here. A test pins
# core/config.py's defaults equal to these.
GATE_KEYS = (
    ("HAND_MOUSE_YIELD_EVERY_FRAME", "yield_every_frame", True),
    ("HAND_MOUSE_REAL_INPUT_PAUSE_S", "real_input_pause_s", 1.0),
    ("HAND_MOUSE_REAL_INPUT_LETGO_S", "real_input_letgo_s", 3),
    ("HAND_MOUSE_REAL_INPUT_WINDOW_S", "real_input_window_s", 5.0),
    ("HAND_MOUSE_ENGAGE_RELEASE_MAX_S", "engage_release_max_s", 1.5),
    ("HAND_MOUSE_DESK_BAND", "desk_band", "log"),
    ("HAND_MOUSE_ENGAGE_MAX_Y", "engage_max_y", None),
    ("HAND_MOUSE_SCROLL_ARM_S", "scroll_arm_s", 1.5),
    ("HAND_MOUSE_SCROLL_HOLD_S", "scroll_hold_s", 0.40),
    ("HAND_MOUSE_SCROLL_STILL_HS", "scroll_still_hs", 0.35),
    ("HAND_MOUSE_SCROLL_EDGE", "scroll_edge", 0.08),
    ("HAND_MOUSE_SCROLL_QUIET_S", "scroll_quiet_s", 2.0),
    ("HAND_MOUSE_SCROLL_NOT_FROM_PINCH", "scroll_not_from_pinch", True),
    ("HAND_MOUSE_INPUT_QUIET_KINECT_S", "input_quiet_kinect_s", 2.5),
    ("HAND_MOUSE_ENGAGE_RETRY_S", "engage_retry_s", 1.5),
    ("HAND_MOUSE_CLICK_ARM_S", "click_arm_s", 0.5),
    ("HAND_MOUSE_EPISODE_LOG", "episode_log", True),
)


# v3.0.32 multi-monitor REACH (see the module docstring): (config key, Params
# attribute, SHIPPED value), the same pattern as GATE_KEYS. A plain Params()
# keeps monitor "primary" and the rest off: exactly the behaviour before.
MONITOR_MODES = ("span", "primary", "cursor")
REACH_KEYS = (
    ("HAND_MOUSE_MONITOR", "monitor", "span"),
    ("HAND_MOUSE_START_AT_CURSOR", "start_at_cursor", True),
    ("HAND_MOUSE_OFFSET_BLEED", "offset_bleed", 0.5),
    ("HAND_MOUSE_SCALE_DEADZONE", "scale_deadzone", True),
)


def _rects(rects) -> list:
    """Valid (left, top, width, height) int tuples from ``rects``. Never raises."""
    out = []
    try:
        for r in list(rects or ()):
            try:
                l, t, w, h = (int(v) for v in tuple(r)[:4])
            except Exception:
                continue
            if w > 0 and h > 0:
                out.append((l, t, w, h))
    except Exception:
        return []
    return out


def nearest_on(x: float, y: float, rects) -> Tuple[float, float]:
    """The point nearest (x, y) that lies ON one of ``rects`` (monitor rects
    (left, top, width, height); the last column / row is width - 1 /
    height - 1, as Windows' own rcMonitor right / bottom are exclusive).
    (x, y) itself when it is on one already, or when there are none."""
    best, bd = (x, y), None
    for l, t, w, h in _rects(rects):
        cx = min(l + w - 1, max(l, x))
        cy = min(t + h - 1, max(t, y))
        d = (cx - x) ** 2 + (cy - y) ** 2
        if bd is None or d < bd:
            best, bd = (cx, cy), d
            if d == 0:
                break
    return best


def monitor_near(x: float, y: float, rects) -> Optional[Tuple[int, int, int, int]]:
    """The rect holding (x, y), else the nearest one; None when there are none."""
    best, bd = None, None
    for r in _rects(rects):
        cx, cy = nearest_on(x, y, [r])
        d = (cx - x) ** 2 + (cy - y) ** 2
        if bd is None or d < bd:
            best, bd = r, d
    return best


def bounding_rect(rects) -> Optional[Tuple[int, int, int, int]]:
    """(left, top, width, height) of the box around ``rects`` (None = none)."""
    rs = _rects(rects)
    if not rs:
        return None
    l = min(r[0] for r in rs)
    t = min(r[1] for r in rs)
    return (l, t, max(r[0] + r[2] for r in rs) - l, max(r[1] + r[3] for r in rs) - t)


def clip_rects(rect, rects) -> list:
    """The parts of ``rects`` inside ``rect`` (each one clipped)."""
    out = []
    try:
        L, T, W, H = (int(v) for v in tuple(rect)[:4])
    except Exception:
        return []
    for l, t, w, h in _rects(rects):
        x0, y0 = max(l, L), max(t, T)
        x1, y1 = min(l + w, L + W), min(t + h, T + H)
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def _gate_value(v, shipped, choices=DESK_BAND_MODES):
    """A config value for a GATE_KEYS / REACH_KEYS entry, coerced to the
    shipped value's type (a word must be one of ``choices``); the shipped
    value for None or anything unusable. Never raises."""
    try:
        if v is None:
            return shipped
        if isinstance(shipped, bool):
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on", "y")
            return bool(v)
        if isinstance(shipped, str):
            t = str(v).strip().lower()
            return t if t in choices else shipped
        if isinstance(v, bool):
            return shipped
        if shipped is None:            # engage_max_y: a frame fraction
            f = float(v)
            return f if 0.0 < f <= 1.0 else shipped
        if isinstance(shipped, int):
            n = int(v)
            return n if n >= 0 else shipped
        f = float(v)
        return f if f >= 0 and f == f else shipped
    except Exception:
        return shipped


@dataclass
class Params:
    """Every tunable, in one place (defaults are the documented thresholds)."""
    box: Tuple[float, float, float, float] = (0.20, 0.15, 0.80, 0.75)
    screen_rect: Optional[Tuple[int, int, int, int]] = None   # None = `monitor` decides
    min_cutoff: float = 1.0        # One Euro: cutoff (Hz) for a still hand
    # 2026-10-20: 0.008 -> 0.015. Simulated at 18 fps with tracking noise this
    # cuts the follow lag by about a third (8/12/16 -> 6/8/10 px at 150/500/
    # 1500 px/s) and leaves a still hand's jitter the same (the dead zone
    # below absorbs it); 0.02 no longer smooths enough at
    # 12 fps (SmoothingTests). Most of the lag was the clumpy frame delivery,
    # fixed in core/handtrack_frames.FramePump.
    beta: float = 0.015            # One Euro: cutoff gain per px/s of speed
    d_cutoff: float = 1.0          # One Euro: cutoff of the speed estimate
    deadzone_px: float = 8.0       # a still hand keeps the cursor still
    palm_release_s: float = 0.4    # open palm held this long disengages (0 = never)
    palm_still: float = 0.03       # ...and the palm stayed within this (normalised)
    hand_gone_s: float = 1.0       # hand out of the frame this long disengages
    # v3.0.29 fixer: a "hands" message older than this when it is processed
    # is a backlog read after JARVIS stalled - dropped, never steering the
    # cursor or clicking. The tracker now survives stalls up to
    # HAND_TRACK_STALE_S. Its age = this machine's WALL clock minus the
    # message's "t", which is the frame header's wall-clock timestamp_ms
    # (core/handtrack_frames.py), relayed by the tracker. See STALE_FRAME_S.
    stale_frame_s: float = 1.0
    drag_hold_s: float = 0.40      # pinch held this long presses the button
    freeze_lookback_s: float = 0.15  # the click lands where the cursor WAS
    block_check_s: float = 0.5     # how often the blockers are re-checked
    yield_px: float = 40.0         # real mouse moved this far from where we left it
    max_dt_s: float = 0.5          # a longer gap between frames restarts the filter
    # ── recognition (2026-10-20: no false triggers) ─────────────────────────
    # MediaPipe's handedness score is ~0.95+ for a clear hand; a half-hidden or
    # blurred one drops well below. Enter at 0.80, stay down to 0.60.
    min_score_on: float = 0.80     # a hand becomes usable at this tracker score...
    min_score_off: float = 0.60    # ...and stays usable down to this one
    # Hand size = max(wrist->middle-MCP, 1.2 x index-MCP->pinky-MCP) over the
    # frame HEIGHT (the gesture engine's "hs"). Owner at a laptop (~0.6 m) is
    # ~0.15-0.20; ~1.2 m away ~0.09; a classmate 2 m back ~0.05.
    min_size_on: float = 0.10      # a hand becomes usable at this size...
    min_size_off: float = 0.075    # ...and stays usable down to this one
    settle_s: float = 0.40         # a hand that just came into view is ignored this long
    track_gap_s: float = 0.30      # unseen longer than this = a NEW hand when it comes back
    # v3.0.29 round 2: ...unless the tracker gave it the SAME track id and it
    # was unseen at most this long. The tracker keeps a track (and its id)
    # TRACK_DROP_S = 0.45 s without a sighting (tools/handtrack_gestures.py),
    # so within that window the same id is the same hand; 0.40 leaves 50 ms for
    # relay jitter, so an id the tracker re-issued to a NEW hand is never
    # mistaken for the old one. Live on the Kinect (12.7 fps) the longest gap
    # between frames was 277-341 ms in every 30 s window: past track_gap_s, so
    # each such gap rebuilt the owner's hand from scratch. The new track had to
    # pass the stricter ENTRY score / size again (0.70 / 0.06 live, not the
    # 0.525 / 0.045 that keep a hand) and be back near where it vanished: a
    # hand whose score sat between the two limits, or that moved during the
    # gap, was lost, and hand_gone_s later the mouse let go. While ENGAGED the
    # id is only a hint (see the gate below): a hand still on the owner's id
    # within id_keep_s gets the owner's full start / turn slack. A test pins
    # id_keep_s < TRACK_DROP_S.
    id_keep_s: float = 0.40
    confirm_s: float = 0.10        # a new hand state must persist this long...
    confirm_min_frames: int = 2    # ...and this many consecutive frames
    engage_pinch_s: float = 0.30   # engaging also needs a pinch confirmed here this long
    input_quiet_s: float = 1.0     # no engage within this long of real keyboard / mouse input
    # ── the engaged owner is a PATH, not a label (v3.0.29 round 3) ──────────
    # Live on the Kinect (2026-11-27) MediaPipe's Left/Right label flipped on
    # ~12% of gestures with the same physical hand, its "score" is the
    # Left-vs-Right confidence (it dips exactly on flip frames), and the
    # tracker's _match gives a stale track's id to ANY hand within match cost
    # 4.0 (~2.5 hand sizes under the other label), so while the owner is
    # missed (hands were in only 18-67% of frames) the OTHER hand can inherit
    # the owner's id. Neither label nor id identifies the owner. Once engaged,
    # HandMouse._note_engaged follows the owner's hand by its path: each
    # followed hand (the owner, and every hand seen in the same frame as it)
    # has an alpha-beta predictor (_Path, normalised frame) and a hand may
    # continue a track only inside that track's GATE, in hand sizes (pixels /
    # the hand's size in pixels, as the tracker measures):
    #     gate = gate_base_hs + gate_grow * speed * dt + 0.5 * amax * dt^2
    # dt = time since the track was last seen, counted up to
    # gate_slack_horizon_s; at most gate_cap_hs. amax is the OWNER's only: a
    # hand that was moving may stop / turn hard while missed (gate_amax_hs), a
    # hand that was still is expected to start gently (gate_amax_still_hs,
    # ramping up to gate_amax_hs at gate_amax_vref_hs), unless the tracker
    # still has it on the owner's id within id_keep_s. Another hand's gate has
    # no amax: it only claims a hand that plainly continues its own path.
    # Tuned in the round-3 sim (the real gesture engine, 12% flips, the hand
    # moving through missed frames and 300 ms gaps): one-hand 30 s retention
    # 119 of 120 runs (v3.0.28: 4), no wrong-hand cursor or click in 24
    # steal cases (v3.0.28: 12), let-go within 1.02 s. gate_amax_still_hs is
    # the one trade-off knob: 10-80 also keeps the fastest swipes, but then a
    # NEW hand appearing 1.5-4 hand sizes away after the owner leaves is
    # adopted far more often; 5 is the safe side.
    gate_base_hs: float = 1.0      # a still hand (a test pins <= SIDE_FLIP_NEAR_HS)
    gate_grow: float = 2.0         # x speed (hs/s) x dt: what it covers at its own speed
    gate_amax_hs: float = 80.0     # owner start / stop / turn slack, hs/s^2, a moving hand...
    gate_amax_still_hs: float = 5.0    # ...ramping down to this for a still hand
    gate_amax_vref_hs: float = 1.5     # speed (hs/s) from which a hand counts as moving
    gate_cap_hs: float = 8.0       # the gate never exceeds this
    # = the tracker's TRACK_DROP_S (0.45 s): past its own track-drop time
    # nothing more is known about where a missed hand went (a test pins >=).
    gate_slack_horizon_s: float = 0.45
    pred_alpha: float = 0.85       # alpha-beta: position weight of a sighting
    pred_beta: float = 0.5         # alpha-beta: velocity weight
    pred_vtau_s: float = 0.20      # predicted velocity decays (a stroke slows, it does not fly on)
    pred_vmax_hs: float = 25.0     # speed estimate clamp, hs/s
    # A JUMP (a sighting the gate accepted only thanks to the miss-time slack:
    # error > gate_base_hs) is confirmed after 1 more sighting when the hand's
    # own speed explains it, after this many when it needed the start / turn
    # slack (a still hand "jumping"). Until then it moves nothing. The first
    # sighting after a MISSED frame waits for 1 more sighting the same way,
    # however close (round-3 verify: the other hand can turn up alone right
    # on the owner's spot while the tracker misses the owner; trusting it at
    # once swapped the two hands for good and its pinches clicked). Round 5:
    # such a return stays revertible, and a lone hand that fits both the
    # owner and a proven other hand stays ambiguous, until a frame with two
    # hands settles it; meanwhile no new pinch starts (HandMouse._note_engaged
    # rules 4-6). No new Params: the limits are hand_gone_s, other_keep_s
    # and HandMouse.RETURN_HOLD_S.
    jump_slack_confirms: int = 2
    other_keep_s: float = 1.0      # another hand's track is remembered this long unseen
    # ── scroll (2026-10-20) ─────────────────────────────────────────────────
    scroll_enabled: bool = True    # HAND_MOUSE_SCROLL_ENABLED
    scroll_hold_s: float = 0.20    # a fist held this long (after its own debounce) starts scrolling
    scroll_deadzone_hs: float = 0.25   # vertical travel (hand sizes) that scrolls nothing
    scroll_gain: float = 480.0     # wheel units per hand size beyond the dead zone (4 notches)
    scroll_max_rate: float = 2400.0    # wheel units/s at most (20 notches/s)
    scroll_min_step: int = 20      # smaller wheel steps are held back until they add up
    scroll_natural: bool = True    # True: the page follows the hand (hand down = wheel up)
    # ── v3.0.32 INTENT GATES (the Kinect desk false triggers) ───────────────
    # Live 2026-11-27/28 (a Kinect under the monitor, looking at the desk): 44
    # engages, ~35 of them accidental. A hand resting on the REAL mouse reads
    # as a still pinch (thumb on the flank, index on the button: their 4-7 cm
    # gap lies along the camera axis and collapses in 2D), a curled hand on the
    # keys or the mouse reads as a fist, and nothing checked the real mouse
    # until the cursor had moved. Each gate below is OFF in a plain Params()
    # (exactly the behaviour before v3.0.32); Params.from_config applies the
    # config value, an unset key the shipped value in GATE_KEYS, so the live
    # path (skills/hand_tracking.py) always has them on.
    # G1 the real mouse / keyboard while engaged. yield_every_frame: compare
    # the real cursor with where the hand mouse last put it (or where it was
    # at the engage) on EVERY frame and tick, in every phase (ENGAGING, a
    # scroll, a hand clamped at the box edge: _place alone never looked
    # there); more than yield_px away = "you moved the mouse". Keys and real
    # clicks cannot move the cursor: input that GetLastInputInfo (idle_s)
    # dates after our own latest injection (real_input_tol_s) pauses air
    # clicks, drags and scroll for real_input_pause_s and ends a scroll; real
    # input in real_input_letgo_s distinct seconds of the last
    # real_input_window_s lets go. A key does not let go at once (owner,
    # 2026-11-28): a Ctrl-click or a key with the other hand is normal use.
    yield_every_frame: bool = False
    real_input_pause_s: float = 0.0
    real_input_letgo_s: int = 0
    real_input_window_s: float = 5.0
    # Ours vs real: MouseOutput.injected_idle_s() stamps each of OUR inputs on
    # the same tick clock as idle_s(), so the two differ by at most one tick
    # step (15.6 ms) for our own input; this must stay well under a frame
    # interval (40 ms at 25 fps), or a key between two cursor moves would hide.
    # Known blind window: a real key or click that lands within this
    # tolerance AFTER any of our own injections reads as ours. While the hand
    # moves the cursor every frame that hides about half of single keys at
    # 25 fps (a quarter at 12.5 fps); a key held or typed for longer is still
    # seen on a later frame. It is mostly forced by the 15.6 ms tick. If a
    # live probe shows SetCursorPos does NOT bump GetLastInputInfo, stamping
    # only SendInput (button / wheel) would remove most of it. Under heavy
    # load the other way round: when Windows handles our SendInput more than
    # one tick late, our own wheel / click can read as real input (a scroll
    # ends, air clicks pause; sustained for N - 1 s it lets go).
    real_input_tol_s: float = 0.02
    # G2 a grip, not a gesture: the engaging pinch still closed this long
    # after "engaged" cancels the engage before the cursor ever moves (live:
    # 9 engages held their "pinch" 3-48 s; a deliberate release takes
    # 0.2-0.8 s). That hand cannot engage again until that pinch ends.
    engage_release_max_s: float = 0.0
    # G3 the desk band: a pinch point LOWER in the frame than engage_max_y
    # (normalised, 1 = the bottom) is at desk height (live: median engage
    # y 0.836). "log" only logs what it would refuse (shipped: shadow first,
    # the threshold still needs live data), "on" refuses the engage and a new
    # scroll start. engage_max_y None = per camera: the Kinect's is the box
    # top + DESK_BAND_FRACTION of the box height; a webcam has none.
    desk_band: str = "off"             # "off" | "log" | "on"
    engage_max_y: Optional[float] = None
    # G4 scroll only from a deliberate, settled fist: not within scroll_arm_s
    # of following starting; the fist held still within scroll_still_hs hand
    # sizes for scroll_hold_s; its palm not within scroll_edge of the frame
    # edge (the live flicker sat at y 0.95); no real input within
    # scroll_quiet_s; and (scroll_not_from_pinch) a pinch that turns straight
    # into a fist never scrolls until the hand opens once.
    scroll_arm_s: float = 0.0
    scroll_still_hs: float = 0.0
    scroll_edge: float = 0.0
    scroll_quiet_s: float = 0.0
    scroll_not_from_pinch: bool = False
    # G6 on the Kinect the engage quiet window is at least input_quiet_kinect_s
    # (None = input_quiet_s for every camera), and a pinch_hold refused by the
    # quiet window or the desk band is RETRIED on every frame of that same
    # pinch for engage_retry_s (pinch_hold is one-shot: a refusal used to
    # waste the pinch).
    input_quiet_kinect_s: Optional[float] = None
    engage_retry_s: float = 0.0
    # click arm: no air click or drag in the first click_arm_s after following
    # starts (a pinch begun then never clicks).
    click_arm_s: float = 0.0
    # T6: numbers-only log lines - the engage's pinch x / y, size, score,
    # label and idle; one line per episode end; one per injected click /
    # press / release; one per scroll end with its wheel total.
    episode_log: bool = False
    # ── v3.0.32 multi-monitor REACH (module docstring; REACH_KEYS) ──────────
    # monitor: what the box maps to when screen_rect is None. "primary" (a
    # plain Params(); exactly the behaviour before v3.0.32: the primary, the
    # first move jumps to where the hand points, no monitor list) | "span"
    # (shipped: the box around every monitor the OS reports at the engage,
    # holes clamped to the nearest real monitor) | "cursor" (the monitor
    # under the cursor at the engage). A later mode plugs in here.
    monitor: str = "primary"
    # start_at_cursor: (not "primary") the first placement after engaging is
    # where the cursor already is, not where the hand maps (live: 37 of 44
    # episodes yanked the cursor to the primary). The difference is a start
    # offset that bleeds off by offset_bleed (0-1) of the hand's travel (so
    # the cursor moves at 0.5-1.5x the hand while it does) and whenever the
    # hand pushes past the mapped area's edge: the whole desktop stays
    # reachable. The travel is measured on a rope 2 dead zones long per axis,
    # so tracking noise on a still hand never bleeds it: no drift.
    # In every mode but "primary" the difference a drag or a scroll leaves
    # (the cursor stays while the hand moves) joins that offset and fades the
    # same way (offset_bleed applies to it whatever start_at_cursor is).
    start_at_cursor: bool = False
    offset_bleed: float = 0.5
    # scale_deadzone: (not "primary") the span maps the same hand motion to
    # more pixels (live box: 216 -> 648 px per hand size in x over three
    # monitors side by side), so a still hand's tracking noise would pass the
    # 8 px dead zone (sim: 0 -> 61 moves in 6 s at 0.02 hand sizes of noise).
    # The dead zone and the One Euro speed gain (beta) are taken per axis in
    # units of the monitor under the cursor: mapped size / that monitor's
    # size (never below 1), so still-hand jitter stays what it was on one
    # monitor. Aim is in hand-space the same; on screen a step is that much
    # bigger (an absolute span cannot do better: relative mode is later).
    # With it, a hand pushed past the mapped area's edge also puts that axis
    # exactly ON the edge (the bigger dead zone would leave it short).
    # The edge is reached at once (the filter is restarted on it, not left to
    # crawl there for 1.4-1.7 s), and a target the hole clamp moved onto a
    # monitor's edge beside a gap is pinned there too.
    scale_deadzone: bool = False
    # ── camera + engage hand (v3.0.29, the Kinect as the main camera) ───────
    # side: only this hand may ENGAGE ("" = either). HAND_MOUSE_SIDE.
    # "Right" / "Left" are the TRACKER's handedness labels, compared as sent;
    # whether a label matches the owner's real hand is UNVERIFIED. The
    # desktop's Kinect log of 2026-11-27 suggests this MediaPipe Tasks build
    # labels them the other way round (with two hands clearly apart, "Left"
    # was the hand at the higher mirrored x - the owner's right - in 31 of 31
    # pairs), so "Right" may refuse a right-handed owner's real right hand.
    # Keep "" until a live check (raise only the right hand, read the
    # tracker's "[hand-tracker] gesture ... Left/Right" label) settles it.
    # Only ENGAGING reads it: once engaged, the owner is followed by its path
    # (the gate_* Params above), never by its label, and no label is swapped.
    side: str = ""
    # camera: the camera kind the limits above were taken from. auto_score /
    # auto_size: those limits FOLLOW the camera (HAND_MOUSE_MIN_SCORE /
    # _MIN_HAND_SIZE unset): use_camera() then loads that camera's limits from
    # tools/handtrack_gestures.CAMERA_LIMITS. A plain Params() keeps fixed
    # limits (the webcam numbers above), exactly as before.
    camera: str = "webcam"
    auto_score: bool = False
    auto_size: bool = False
    applied: bool = False          # use_camera() has run at least once

    def use_camera(self, kind) -> bool:
        """Follow the camera ``kind`` ("kinect" | "webcam"; any other name is
        the webcam's) for the limits marked auto. True when a limit changed.
        An empty kind changes nothing. Never raises."""
        try:
            kind = str(kind or "").strip().lower()
            if not kind:
                return False
            if kind not in ("webcam", "kinect"):
                kind = "webcam"
            if kind == self.camera and self.applied:
                return False
            lim = camera_limits(kind)
            before = (self.min_score_on, self.min_score_off,
                      self.min_size_on, self.min_size_off)
            if self.auto_score:
                self.min_score_on = float(lim["score_on"])
                self.min_score_off = float(lim["score_off"])
            if self.auto_size:
                self.min_size_on = float(lim["size_on"])
                self.min_size_off = float(lim["size_off"])
            self.camera = kind
            self.applied = True
            return before != (self.min_score_on, self.min_score_off,
                              self.min_size_on, self.min_size_off)
        except Exception:
            return False

    def limits_text(self) -> str:
        return (f"{self.camera}: hand size {self.min_size_on:g}/{self.min_size_off:g}, "
                f"score {self.min_score_on:g}/{self.min_score_off:g}")

    def band_max_y(self) -> Optional[float]:
        """G3: the lowest pinch-point y (normalised, 1 = the frame bottom) that
        is not at desk height, or None (no band: a webcam with engage_max_y
        unset). Never raises."""
        try:
            if self.engage_max_y is not None:
                return float(self.engage_max_y)
            if self.camera == "kinect":
                x0, y0, x1, y1 = self.box
                return y0 + DESK_BAND_FRACTION * (y1 - y0)
        except Exception:
            pass
        return None

    def quiet_s(self) -> float:
        """G6: the engage quiet window for the current camera (the Kinect's
        is at least input_quiet_kinect_s)."""
        q = self.input_quiet_s
        if self.camera == "kinect" and self.input_quiet_kinect_s is not None:
            q = max(q, self.input_quiet_kinect_s)
        return q

    @classmethod
    def from_config(cls, get: Callable[[str, object], object],
                    camera: str = "") -> "Params":
        """Params from a config getter. ``camera``: the camera kind the
        tracker starts on (core/hand_tracker_launcher.camera_kind(); "" =
        webcam); each "hands" message's own "camera" key then keeps the auto
        limits current (HandMouse.on_hands / TwoHandGrab)."""
        p = cls()
        for key, attr in (("HAND_MOUSE_MIN_SCORE", "min_score_on"),
                          ("HAND_MOUSE_MIN_HAND_SIZE", "min_size_on"),
                          ("HAND_MOUSE_SETTLE_S", "settle_s"),
                          ("HAND_MOUSE_INPUT_QUIET_S", "input_quiet_s"),
                          ("HAND_MOUSE_ENGAGE_HOLD_S", "engage_pinch_s")):
            try:
                v = get(key, None)
                if v is None:
                    # Unset limit (None, the shipped default) = the camera's own.
                    if attr == "min_score_on":
                        p.auto_score = True
                    elif attr == "min_size_on":
                        p.auto_size = True
                elif not isinstance(v, bool) and float(v) >= 0:
                    setattr(p, attr, float(v))
            except Exception:
                pass
        # Keep the exit thresholds looser than the (possibly tuned) entry ones;
        # camera limits bring their own exit values.
        if not p.auto_score:
            p.min_score_off = min(p.min_score_off, p.min_score_on * 0.75)
        if not p.auto_size:
            p.min_size_off = min(p.min_size_off, p.min_size_on * 0.75)
        p.use_camera(camera or "webcam")
        try:
            p.side = side_setting(get("HAND_MOUSE_SIDE", "any"))
        except Exception:
            p.side = ""
        try:
            v = get("HAND_MOUSE_SCROLL_ENABLED", None)
            if v is not None:
                p.scroll_enabled = bool(v)
        except Exception:
            pass
        box = get("HAND_MOUSE_BOX", None)
        try:
            if box is not None and len(box) == 4:
                b = tuple(float(v) for v in box)
                if b[2] - b[0] > 0.05 and b[3] - b[1] > 0.05:
                    p.box = b
        except Exception:
            pass
        try:
            v = get("HAND_MOUSE_PALM_RELEASE_S", None)
            if v is not None and float(v) >= 0:
                p.palm_release_s = float(v)
        except Exception:
            pass
        rect = get("HAND_MOUSE_SCREEN_RECT", None)
        span_word = False
        try:
            if isinstance(rect, str):
                span_word = rect.strip().lower() == "span"   # = unset, and span
            elif rect is not None and len(rect) == 4 and int(rect[2]) > 0 and int(rect[3]) > 0:
                p.screen_rect = tuple(int(v) for v in rect)
        except Exception:
            pass
        # v3.0.32 intent gates: the config value, else the shipped one
        for key, attr, shipped in GATE_KEYS:
            try:
                v = get(key, None)
            except Exception:
                v = None
            setattr(p, attr, _gate_value(v, shipped))
        # v3.0.32 multi-monitor reach: the same, HAND_MOUSE_MONITOR one of
        # MONITOR_MODES; HAND_MOUSE_SCREEN_RECT "span" means span
        for key, attr, shipped in REACH_KEYS:
            try:
                v = get(key, None)
            except Exception:
                v = None
            setattr(p, attr, _gate_value(v, shipped, MONITOR_MODES))
        p.offset_bleed = min(1.0, p.offset_bleed)
        if span_word:
            p.monitor = "span"
        return p


# ── the output interface (the only place real input can come from) ────────
class MouseOutput:
    """What the hand mouse needs from the OS. Tests pass a fake."""

    def move(self, x: int, y: int) -> None:
        raise NotImplementedError

    def button(self, down: bool) -> None:
        """Press (True) or release (False) the LEFT button at the cursor."""
        raise NotImplementedError

    def position(self) -> Optional[Tuple[int, int]]:
        """Where the OS cursor is now (None = unknown)."""
        return None

    def screen_rect(self) -> Tuple[int, int, int, int]:
        """(left, top, width, height) of the primary monitor."""
        raise NotImplementedError

    def wheel(self, delta: int) -> None:
        """Turn the vertical mouse wheel by ``delta`` (WHEEL_DELTA = one notch;
        positive = away from the user = scroll up)."""
        raise NotImplementedError

    def idle_s(self) -> Optional[float]:
        """Seconds since the last keyboard / mouse input on this machine
        (None = unknown). Engaging is refused right after real input."""
        return None

    def injected_idle_s(self) -> Optional[float]:
        """v3.0.32: seconds since THIS output's own latest move / button /
        wheel, on the same clock as idle_s() (None = unknown: the hand mouse
        then uses the frame time of its own last injection). Input newer than
        that is real (a key, a real click)."""
        return None

    def monitors(self) -> Optional[list]:
        """v3.0.32: every monitor as (left, top, width, height) in the same
        virtual-desktop pixels move() takes, read from the OS now (None =
        unknown: the hand mouse then uses screen_rect() alone)."""
        return None


class WindowsMouse(MouseOutput):
    """ctypes SetCursorPos / GetCursorPos / SendInput. Constructing it touches
    nothing; each call does one OS call. Windows only.

    v3.0.32: every cursor / monitor call (SetCursorPos, GetCursorPos,
    GetSystemMetrics, EnumDisplayMonitors) runs inside a per-monitor-aware V2
    THREAD DPI context (SetThreadDpiAwarenessContext, restored right after),
    so all of them speak physical pixels whatever the process awareness is
    (mss flips it at its first screenshot) and on scaled monitors too. On a
    Windows without that call they run as before."""

    _DPI_PMV2 = -4        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2

    _LEFTDOWN = 0x0002
    _LEFTUP = 0x0004
    _WHEEL = 0x0800
    # dwExtraInfo tag so other JARVIS input watchers can tell this apart from a
    # physical mouse ("JHM!").
    EXTRA_TAG = 0x4A484D21

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self._ct = ctypes
        self._user32 = ctypes.windll.user32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_size_t)]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self._MOUSEINPUT, self._INPUT = MOUSEINPUT, INPUT
        self._pt = wintypes.POINT
        self._inj_tick: Optional[int] = None    # GetTickCount after our latest input
        # A private prototype (pointer-sized handle in and out), so the
        # shared user32 function's argtypes are never changed for others.
        self._dpi_fn = None
        try:
            proto = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
            self._dpi_fn = proto(("SetThreadDpiAwarenessContext", self._user32))
        except Exception:
            self._dpi_fn = None                 # older Windows: no thread context

    def _dpi_call(self, fn, *args):
        """fn(*args) inside the per-monitor-aware V2 thread DPI context, the
        thread's previous context restored after. Without the call (older
        Windows, or a test double) just fn(*args)."""
        dpi = getattr(self, "_dpi_fn", None)
        old = None
        if dpi is not None:
            try:
                old = dpi(self._DPI_PMV2)
            except Exception:
                old = None
        try:
            return fn(*args)
        finally:
            if dpi is not None and old:
                try:
                    dpi(old)
                except Exception:
                    pass

    def _tick(self) -> int:
        return self._ct.windll.kernel32.GetTickCount() & 0xFFFFFFFF

    def _stamp(self) -> None:
        try:
            self._inj_tick = self._tick()
        except Exception:
            pass

    def injected_idle_s(self) -> Optional[float]:
        # Same tick clock as GetLastInputInfo's dwTime: our own input reads
        # at most one 15.6 ms step apart from it.
        if self._inj_tick is None:
            return None
        try:
            return ((self._tick() - self._inj_tick) & 0xFFFFFFFF) / 1000.0
        except Exception:
            return None

    def move(self, x: int, y: int) -> None:
        self._dpi_call(self._user32.SetCursorPos, int(x), int(y))
        self._stamp()

    def button(self, down: bool) -> None:
        flag = self._LEFTDOWN if down else self._LEFTUP
        self._send(flag, 0)
        self._stamp()

    def wheel(self, delta: int) -> None:
        # mouseData is a DWORD carrying a SIGNED wheel amount.
        self._send(self._WHEEL, int(delta) & 0xFFFFFFFF)
        self._stamp()

    def _send(self, flag: int, data: int) -> None:
        inp = self._INPUT(type=0, u=self._INPUT._fields_[1][1](
            mi=self._MOUSEINPUT(0, 0, data, flag, 0, self.EXTRA_TAG)))
        self._user32.SendInput(1, self._ct.byref(inp), self._ct.sizeof(inp))

    def idle_s(self) -> Optional[float]:
        # GetLastInputInfo also counts injected input; that is fine here: it is
        # only consulted while IDLE, when the hand mouse injects nothing.
        class LASTINPUTINFO(self._ct.Structure):
            _fields_ = [("cbSize", self._ct.c_uint), ("dwTime", self._ct.c_uint)]
        li = LASTINPUTINFO()
        li.cbSize = self._ct.sizeof(li)
        if not self._user32.GetLastInputInfo(self._ct.byref(li)):
            return None
        now = self._ct.windll.kernel32.GetTickCount() & 0xFFFFFFFF
        return ((now - li.dwTime) & 0xFFFFFFFF) / 1000.0

    def position(self) -> Optional[Tuple[int, int]]:
        pt = self._pt()
        if self._dpi_call(self._user32.GetCursorPos, self._ct.byref(pt)):
            return int(pt.x), int(pt.y)
        return None

    def screen_rect(self) -> Tuple[int, int, int, int]:
        return self._dpi_call(lambda: (0, 0, int(self._user32.GetSystemMetrics(0)),
                                       int(self._user32.GetSystemMetrics(1))))

    def monitors(self) -> Optional[list]:
        try:
            return self._dpi_call(self._enum_monitors)
        except Exception:
            return None

    def _enum_monitors(self) -> Optional[list]:
        """EnumDisplayMonitors with no DC: each callback's rect is that
        monitor's rcMonitor in virtual-desktop pixels (right / bottom
        exclusive). Read-only."""
        ct = self._ct
        from ctypes import wintypes
        found = []
        proto = ct.WINFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p,
                               ct.POINTER(wintypes.RECT), ct.c_void_p)

        def _cb(_hmon, _hdc, rc, _lp):
            try:
                r = rc.contents
                found.append((int(r.left), int(r.top), int(r.right - r.left),
                              int(r.bottom - r.top)))
            except Exception:
                pass
            return 1
        cb = proto(_cb)
        if not self._user32.EnumDisplayMonitors(None, None, cb, None):
            return None
        return _rects(found) or None


# ── the One Euro filter ───────────────────────────────────────────────────
class OneEuro:
    """One Euro filter (Casiez et al. 2012) for one axis. Its smoothing factor
    is computed from the REAL time between samples, so it behaves the same at
    12 fps and 30 fps."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    def seed(self, x: float, t: float) -> None:
        """Restart the filter at x (no speed memory)."""
        self._x, self._dx, self._t = x, 0.0, t

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None or t <= self._t:
            if self._x is None:
                self._x, self._t = x, t
            return self._x
        dt = t - self._t
        raw_d = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * raw_d + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x


def pinch_point(lm) -> Optional[Tuple[float, float]]:
    """Midpoint of thumb tip and index tip, normalised mirrored frame."""
    try:
        a, b = lm[THUMB_TIP], lm[INDEX_TIP]
        return (float(a[0]) + float(b[0])) / 2.0, (float(a[1]) + float(b[1])) / 2.0
    except Exception:
        return None


def hand_size(h: dict, fw: float = 640.0, fh: float = 480.0) -> float:
    """The hand's size as a fraction of the frame HEIGHT: the gesture engine's
    "hs" (max(wrist->middle MCP, 1.2 x index MCP->pinky MCP)) computed from the
    normalised landmarks. A "size" key from the tracker wins. 0.0 when it
    cannot be measured (which is never usable)."""
    try:
        v = h.get("size")
        if v is not None:
            return max(0.0, float(v))
    except Exception:
        pass
    try:
        lm = h.get("lm")
        fw = float(fw) if fw else 640.0
        fh = float(fh) if fh else 480.0

        def d(i, j):
            return math.hypot((float(lm[i][0]) - float(lm[j][0])) * fw,
                              (float(lm[i][1]) - float(lm[j][1])) * fh)
        return max(d(WRIST, MIDDLE_MCP), 1.2 * d(INDEX_MCP, PINKY_MCP)) / fh
    except Exception:
        return 0.0


class _Confirm:
    """Debounce for one hand's state: a new state must persist `min_frames`
    consecutive frames AND `min_s` seconds before it is believed, so the frame
    count needed grows with the frame rate (2-3 at 15 fps, 4 at 30)."""

    def __init__(self):
        self.stable: Optional[str] = None
        self.since = 0.0               # when the stable state began
        self._cand: Optional[str] = None
        self._cand_since = 0.0
        self._n = 0

    def update(self, raw: str, now: float, min_s: float, min_frames: int) -> str:
        if self.stable is None:        # first sighting (the settle time covers it)
            self.stable, self.since = raw, now
            return raw
        if raw == self.stable:
            self._cand, self._n = None, 0
            return self.stable
        if raw != self._cand:
            self._cand, self._cand_since, self._n = raw, now, 0
        self._n += 1
        if self._n >= min_frames and now - self._cand_since >= min_s:
            self.stable, self.since = raw, self._cand_since
            self._cand, self._n = None, 0
        return self.stable


def _hand_x(h: dict) -> Optional[float]:
    """The hand's x in the mirrored frame, or None when it has no position."""
    palm = h.get("palm")
    try:
        return float(palm[0])
    except Exception:
        pt = pinch_point(h.get("lm"))
        return pt[0] if pt is not None else None


def _hand_pos(h: dict) -> Optional[Tuple[float, float]]:
    """The hand's palm (else its pinch point), normalised mirrored frame, or
    None when it has no position."""
    palm = h.get("palm")
    try:
        return float(palm[0]), float(palm[1])
    except Exception:
        return pinch_point(h.get("lm"))


class _Path:
    """Where one followed hand is heading (v3.0.29 round 3): a tiny alpha-beta
    predictor of its palm in the normalised frame (position ``p`` and velocity
    ``v`` at time ``t``) plus its smoothed size ``hs`` (fraction of the frame
    height). The predicted velocity decays with Params.pred_vtau_s: a hand's
    stroke slows down, it does not fly on. Distances are in hand sizes."""

    __slots__ = ("p", "v", "t", "hs", "n", "id", "id_t")

    def __init__(self, pos, t: float, size: float, n: int = 0, hid=None):
        self.p = (float(pos[0]), float(pos[1]))
        self.v = (0.0, 0.0)
        self.t = t
        self.hs = max(size, 0.03)
        self.n = n               # the engaged frame number of its latest sighting
        self.id, self.id_t = hid, t    # ...and that sighting's tracker id

    def copy(self) -> "_Path":
        c = _Path(self.p, self.t, self.hs, self.n, self.id)
        c.v, c.id_t = self.v, self.id_t
        return c

    def predict(self, now: float, p: "Params"):
        """((x, y) where the hand should be now, seconds since last seen)."""
        dt = max(0.0, now - self.t)
        tau = p.pred_vtau_s
        h = tau * (1.0 - math.exp(-dt / tau)) if tau > 0 else min(dt, p.gate_slack_horizon_s)
        return (self.p[0] + self.v[0] * h, self.p[1] + self.v[1] * h), dt

    def update(self, pos, size: float, now: float, fw: float, fh: float,
               p: "Params") -> None:
        dt = now - self.t
        if dt <= 1e-6:
            self.p = (float(pos[0]), float(pos[1]))
            return
        (px, py), _ = self.predict(now, p)
        rx, ry = pos[0] - px, pos[1] - py
        vx = self.v[0] + p.pred_beta * rx / dt
        vy = self.v[1] + p.pred_beta * ry / dt
        hs_px = max(size, self.hs, 0.03) * fh
        sp = math.hypot(vx * fw, vy * fh) / hs_px        # hand sizes / s
        if sp > p.pred_vmax_hs:
            vx, vy = vx * p.pred_vmax_hs / sp, vy * p.pred_vmax_hs / sp
        self.p = (px + p.pred_alpha * rx, py + p.pred_alpha * ry)
        self.v, self.t = (vx, vy), now
        if size > 0:
            self.hs = 0.7 * self.hs + 0.3 * size

    def gate(self, now: float, fw: float, fh: float, p: "Params",
             owner: bool = False, same_id: bool = False, size: float = 0.0) -> float:
        """The gate radius (hand sizes) now; see Params.gate_*."""
        dt = max(0.0, now - self.t)
        hs_px = max(self.hs, size, 0.03) * fh
        speed = math.hypot(self.v[0] * fw, self.v[1] * fh) / hs_px
        if owner:
            k = (min(1.0, speed / p.gate_amax_vref_hs)
                 if p.gate_amax_vref_hs > 0 else 1.0)
            if same_id:
                k = 1.0          # the tracker kept it on the owner's id: full slack
            amax = p.gate_amax_still_hs + (p.gate_amax_hs - p.gate_amax_still_hs) * k
        else:
            amax = 0.0
        ds = min(dt, p.gate_slack_horizon_s) if p.gate_slack_horizon_s > 0 else dt
        return min(p.gate_cap_hs, p.gate_base_hs + p.gate_grow * speed * ds
                   + 0.5 * amax * ds * ds)

    def fit(self, pos, size: float, now: float, fw: float, fh: float,
            p: "Params", owner: bool = False, same_id: bool = False,
            stop: bool = False):
        """(error, gate) in hand sizes of a hand of ``size`` at ``pos``: it
        continues this path when error <= gate. ``stop`` (round 6): the
        error is the smaller of the distances to the prediction and to where
        the hand was last SEEN - a missed hand may have stopped right there
        instead of coasting on (the gate already allows for that stop).
        (round 7) ...or to where it would be had it CARRIED ON at its own
        speed: the prediction's speed decays (pred_vtau_s), but a hand
        sweeping past may not slow down at all while it is missed."""
        (px, py), _ = self.predict(now, p)
        hs_px = max(self.hs, size, 0.03) * fh
        err = math.hypot((pos[0] - px) * fw, (pos[1] - py) * fh) / hs_px
        if stop:
            err = min(err, math.hypot((pos[0] - self.p[0]) * fw,
                                      (pos[1] - self.p[1]) * fh) / hs_px)
            dt = max(0.0, now - self.t)
            gx, gy = self.p[0] + self.v[0] * dt, self.p[1] + self.v[1] * dt
            err = min(err, math.hypot((pos[0] - gx) * fw, (pos[1] - gy) * fh) / hs_px)
        return err, self.gate(now, fw, fh, p, owner, same_id, size)

    def still(self, fw: float, fh: float, p: "Params") -> bool:
        """Its speed is under gate_amax_vref_hs (it does not count as moving)."""
        return (math.hypot(self.v[0] * fw, self.v[1] * fh) / (max(self.hs, 0.03) * fh)
                < p.gate_amax_vref_hs)


def _within(fit) -> bool:
    """An (error, gate) pair: inside the gate."""
    return fit[0] <= fit[1]


def _explain(ofit, rest):
    """(count, total error) of the best assignment of the hands ``rest`` (by
    index) to DISTINCT tracks, hand i to track k only inside that track's gate
    (``ofit[k][i]`` = (error, gate)): the most hands first, then the lowest
    total error. A frame holds at most a couple of hands, so a brute force
    over them is trivial."""
    best = (0, 0.0)

    def rec(j, used, cnt, tot):
        nonlocal best
        if j == len(rest):
            if (cnt, -tot) > (best[0], -best[1]):
                best = (cnt, tot)
            return
        i = rest[j]
        rec(j + 1, used, cnt, tot)
        for k in range(len(ofit)):
            if k not in used and _within(ofit[k][i]):
                rec(j + 1, used | {k}, cnt + 1, tot + ofit[k][i][0])

    rec(0, frozenset(), 0, 0.0)
    return best


# A "hands" message's age is measured on the clock its "t" was stamped with:
# WALL time. "t" is the frame header's timestamp_ms, which the frame writers
# stamp as int(time.time() * 1000) (core/handtrack_frames.HandTrackFrames.
# publish, the Kinect publishers alike); the tracker relays it unchanged
# (tools/hand_tracker_service.hands_message), and its "no hands" idle message
# is stamped with time.time() when it is sent. The tracker runs on this same
# machine, so the two clocks are one. (Round 1 compared it with
# time.monotonic(): the age came out hugely negative, every frame counted as
# fresh and the backlog drop never fired.)
#
# STALE_FRAME_S = 1.0. Live on the desktop (v3.0.28, 2026-11-27) the Kinect
# feed ran at 12.4-12.8 fps with the longest gap between frames 277-341 ms in
# every 30 s window, and JARVIS's listener shares the machine with ~3.7 busy
# cores. A frame's normal age when the listener reads it is the write -> track
# -> relay latency (MediaPipe ~30-60 ms) plus at most one such gap: well under
# 0.6 s. 0.5 s would sit inside that tail once the drop really works, so the
# limit is 1.0 s: about 3x the worst live frame gap, still far under any real
# stall (the case this exists for is a stall of seconds to HAND_TRACK_STALE_S).
# It equals hand_gone_s on purpose: a frame older than the hand-gone limit
# describes a moment after which the hand mouse would have let go anyway.
STALE_FRAME_S = 1.0

# An age beyond this is not a backlog but a clock step or junk: fresh. The
# tracker's own lifeline limit tops out at 3600 s.
_MSG_AGE_SANE_MAX_S = 3600.0


def _wall_ms() -> float:
    """This machine's WALL clock in ms - the clock a "hands" message's "t" is
    stamped with (see STALE_FRAME_S above)."""
    return time.time() * 1000.0


def hands_msg_age_s(msg) -> Optional[float]:
    """How old a "hands" message is, in seconds, by its "t" (wall-clock ms);
    None (= fresh) for anything that is not a "hands" message, one without a
    usable "t", a negative age (the wall clock stepped back) or one over
    _MSG_AGE_SANE_MAX_S (another clock scale, or the clock stepped forward).
    NEVER raises."""
    try:
        if not isinstance(msg, dict):
            return None
        kind = msg.get("type")
        if kind is not None and kind != "hands":
            return None                    # gesture events etc. are never judged
        t = msg.get("t")
        if t is None or isinstance(t, bool):
            return None
        age = (_wall_ms() - float(t)) / 1000.0
        if not (0.0 <= age <= _MSG_AGE_SANE_MAX_S):     # also NaN
            return None
        return age
    except Exception:
        return None


def hands_msg_is_stale(msg, limit_s: float = STALE_FRAME_S) -> bool:
    """True for a backlog "hands" message (older than ``limit_s``)."""
    age = hands_msg_age_s(msg)
    return age is not None and age > limit_s


def hands_by_side(raw, fw: float, fh: float, p: "Params") -> dict:
    """{side: hand}, at most one hand per side, from a tracker message's list.

    MediaPipe's score cannot be the deciding vote. Live on the Dell 2026-11-06
    it reported a phantom second "Left" hand (size 0.03 of the frame against
    0.17 for the real one) at score 0.99 for 10 s; picking the higher score
    swapped between the two 28 times, and every swap rebuilt the track and its
    settle time. So a hand big enough to be real beats a smaller one first, and
    the score only decides between equals. A side holding only too-small hands
    still returns one: the usable rule refuses it downstream, as before.

    It also labelled two real hands "Left" at once. With two real hands on one
    label and none on the other, position decides: the frame is mirrored, so
    the lower x is the owner's left.
    """
    groups: dict = {}
    for h in (raw or []):
        if isinstance(h, dict):
            groups.setdefault(str(h.get("side", "")), []).append(h)

    def real(h) -> bool:
        return hand_size(h, fw, fh) >= p.min_size_off

    def rank(h):
        try:
            score = float(h.get("score", 0) or 0)
        except Exception:
            score = 0.0
        return (real(h), score)

    for side, other in (("Left", "Right"), ("Right", "Left")):
        mine = [h for h in groups.get(side, []) if real(h)]
        if len(mine) < 2 or any(real(h) for h in groups.get(other, [])):
            continue
        placed = [(x, h) for x, h in ((_hand_x(h), h) for h in mine) if x is not None]
        if len(placed) >= 2:
            placed.sort(key=lambda item: item[0])
            return {"Left": dict(placed[0][1], side="Left"),
                    "Right": dict(placed[-1][1], side="Right")}
    return {side: max(hs, key=rank) for side, hs in groups.items()}


class _SideTrack:
    """What the hand mouse knows about the hand on one side of the frame."""

    def __init__(self, now: float, hid):
        self.first = now               # came into view (settle_s counts from here)
        self.last = now
        self.id = hid                  # the tracker's track id
        self.usable = False            # score + size, with hysteresis
        self.conf = _Confirm()
        self.state = "unknown"         # the confirmed state
        self.raw = "unknown"
        self.pos: Optional[Tuple[float, float]] = None   # palm, normalised
        self.size = 0.0
        # while engaged, a non-owner hand's predictor, and whether it was seen
        # in the same frame as the owner (then it is provably another hand)
        self.path: Optional[_Path] = None
        self.proven = False
        # its latest sighting was a real-sized hand (by its own landmarks
        # too): a phantom-only track never holds a pinch back (_unresolved)
        self.real = False

    def note(self, h: dict, now: float, size: float, p: "Params",
             keep: bool = False) -> None:
        """A sighting. ``keep``: judge it by the STAYING limits only (the
        gated, engaged owner: the score is MediaPipe's Left-vs-Right
        confidence and dips exactly on label flips, so a dip must not make the
        owner re-pass the stricter entry score)."""
        self.last = now
        self.size = size
        try:
            score = float(h.get("score", 0.0) or 0.0)
        except Exception:
            score = 0.0
        if self.usable or keep:
            self.usable = score >= p.min_score_off and size >= p.min_size_off
        else:
            self.usable = score >= p.min_score_on and size >= p.min_size_on
        self.raw = str(h.get("state", "unknown") or "unknown")
        self.state = self.conf.update(self.raw, now, p.confirm_s,
                                      max(1, int(p.confirm_min_frames)))
        palm = h.get("palm")
        try:
            self.pos = (float(palm[0]), float(palm[1]))
        except Exception:
            pt = pinch_point(h.get("lm"))
            if pt is not None:
                self.pos = pt

    def ready(self, now: float, p: "Params") -> bool:
        """Usable, settled and seen in the last half second."""
        return (self.usable and now - self.first >= p.settle_s
                and now - self.last <= 0.5)


# ── the state machine ─────────────────────────────────────────────────────
class HandMouse:
    """Feed it the tracker's messages; it drives `output`. All methods are
    thread safe and never raise."""

    def __init__(self, output: MouseOutput, *,
                 blocker: Optional[Callable[[], str]] = None,
                 cue: Optional[Callable[[str, str], None]] = None,
                 params: Optional[Params] = None,
                 log: Optional[Callable[[str], None]] = None,
                 two_hand: Optional[Callable[[], bool]] = None):
        self.out = output
        self.blocker = blocker
        self.cue = cue
        self.two_hand = two_hand        # True while the two-hand window grab drives
        self.p = params or Params()
        self._log = log or (lambda s: print(f"{LOG} {s}"))
        self._lock = threading.RLock()
        self.enabled = False
        self.phase = IDLE
        self.sub = FREE
        self.last_reason = ""
        self.clicks = 0
        self.engagements = 0
        self.scrolls = 0               # scroll gestures started
        self.wheel_total = 0           # wheel units sent (signed)
        self._hands: dict = {}
        self._tracks: dict = {}        # side -> _SideTrack
        self._frame_at: Optional[float] = None
        self.stale_dropped = 0         # backlog "hands" messages dropped (stalls)
        self._stale_logged = 0         # stale_dropped when it was last logged
        self._stale_log_at = -1e9      # ...and when (at most once a minute)
        self._stale_last_age = 0.0     # how late the latest dropped frame was
        self.relabels = 0              # owner's hand followed across a Left/Right flip
        # v3.0.29 round 3 (the owner's path gate; see _note_engaged), counted
        # since start for status() and the live check:
        self.jumps = 0                 # owner sightings past the still-hand gate, confirmed
        self.reverts = 0               # ...that turned out to be another hand
        self.contested = 0             # frames where a hand in the owner's gate was another's
        self._last_block_log = -1e9
        self._quiet_until = -1e9       # no engage before this (after "you moved the mouse")
        # v3.0.32 intent gates (live in IDLE, so not part of a run):
        self.grips_cancelled = 0       # G2 engages cancelled (the pinch was a grip)
        self.real_yields = 0           # G1 let-goes (real cursor moved / real input kept up)
        self.gate_lines = 0            # 'gate:' lines logged
        self._grip_block = None        # G2: (track, pinch start) that may not re-engage
        self._pending = None           # G6: a refused pinch_hold being retried
        self._clock_t = 0.0            # the latest time any input came in
        self._reset_run()

    # ── lifecycle ────────────────────────────────────────────────────────
    def set_enabled(self, on: bool, now: Optional[float] = None) -> None:
        with self._lock:
            if not on:
                self.disengage("hand mouse off", now)
                self._hands = {}
                self._tracks = {}
                self._frame_at = None
                self._pending = None
                self._grip_block = None
            self.enabled = bool(on)

    def _reset_run(self) -> None:
        self.side = ""
        self._relabel_logged = False    # the relabel note is logged once per run
        self._jump_logged = False       # ...and so are the jump / revert notes
        self._revert_logged = False
        self._owner: Optional[_SideTrack] = None
        self._path: Optional[_Path] = None       # where the owner's hand is heading
        self._path_alt: Optional[_Path] = None   # the pre-jump path while a jump is unconfirmed
        self._jump_need = 1                      # sightings that confirm that jump...
        self._jump_got = 0                       # ...and those seen so far
        self._jump_slack = False                 # ...and it was a real jump (not a plain miss)
        self._alt_t = 0.0                        # ...and when that unconfirmed sighting came
        # v3.0.29 round 5: identity hypotheses still open (see _note_engaged)
        self._path_pre: Optional[_Path] = None   # the pre-miss path after a confirmed return
        self._pre_t = 0.0                        # ...since when it is open
        self._pre_snap = None                    # ...and the owner's hand state before it
        self._amb = None                         # a lone hand in the owner's AND a proven other's gate
        self._press_t = -1e9                     # when the current pinch / scroll began
        self._owner_seen = False                 # owner sighted, and trusted, this frame
        self._frame_n = 0                        # engaged frames so far (for _Path.n)
        self._others: list = []                  # every other hand's _SideTrack (with .path)
        self._frame_wh = (640.0, 480.0)
        self._pressed = False
        self._last_seen = 0.0
        self._palm_since: Optional[float] = None
        self._next_block_check = 0.0
        self._rect = (0, 0, 1920, 1080)
        self._fx = OneEuro(self.p.min_cutoff, self.p.beta, self.p.d_cutoff)
        self._fy = OneEuro(self.p.min_cutoff, self.p.beta, self.p.d_cutoff)
        self._filt: Optional[Tuple[float, float]] = None
        self._cur: Optional[Tuple[float, float]] = None
        self._last_set: Optional[Tuple[int, int]] = None
        self._offset = (0.0, 0.0)
        self._hist: deque = deque()         # (t, x, y) of cursor moves
        self._fhist: deque = deque()        # (t, fx, fy) of the filtered point, per frame
        self._freeze_filt: Optional[Tuple[float, float]] = None
        self._down_t = 0.0
        self._frame_prev: Optional[float] = None
        self._palm_ref: Optional[Tuple[float, float]] = None
        self._engage_pos: Optional[Tuple[int, int]] = None
        self._scroll_y0 = 0.0
        self._scroll_hs = 0.0
        self._scroll_sent = 0.0         # wheel units sent this scroll (signed)
        self._scroll_t: Optional[float] = None
        # v3.0.32 intent gates, per run
        self._engaged_t = 0.0            # when "engaged" came
        self._follow_t: Optional[float] = None   # when following began (ENGAGED)
        self._inj_t = -1e9               # our own latest injection (move / button / wheel)
        self._real_last = -1e9           # the latest unexplained real input (its time)
        self._pause_until = -1e9         # G1: no air click / drag / scroll before this
        self._real_marks: deque = deque()    # times of unexplained real input
        self._prev_state = "pinch"       # G4: the confirmed state on the previous frame
        self._from_pinch = False         # G4: this fist came straight from a pinch
        self._spent = None               # a pinch (its start) that may no longer click
        self._pinch_since = None         # the start of the pinch held in PENDING
        self._palm_hist: deque = deque()     # G4: (t, x, y) of the owner's palm, 2 s
        self._gates_said: set = set()    # gate lines logged this run (once each)
        self._ep: dict = {}              # T6: the engage's numbers
        self._ep_clicks = 0
        self._ep_drags = 0
        self._ep_scrolls = 0
        self._ep_wheel = 0
        self._ep_travel = 0.0
        self._scroll_steps = 0
        # v3.0.32 multi-monitor reach, per run (set by _setup_reach)
        self._legacy = True              # "primary": exactly the behaviour before
        self._mons_all: Optional[list] = None    # the OS's monitors at the engage
        self._mons: Optional[list] = None        # ...those inside _rect: the clamp pieces
        self._gain = (1.0, 1.0)          # mapped size / one monitor, per axis (>= 1)
        self._seed = (0.0, 0.0)          # the no-teleport start offset (bleeds off)
        self._bleed_ref: Optional[Tuple[float, float]] = None   # ...its travel rope's end

    def engaged(self) -> bool:
        return self.phase != IDLE

    def button_down(self) -> bool:
        return self._pressed

    def status(self) -> dict:
        with self._lock:
            return {"enabled": self.enabled, "phase": self.phase, "sub": self.sub,
                    "pressed": self._pressed, "last_reason": self.last_reason,
                    "clicks": self.clicks, "engagements": self.engagements,
                    "scrolls": self.scrolls, "stale_dropped": self.stale_dropped,
                    "relabels": self.relabels, "jumps": self.jumps,
                    "reverts": self.reverts, "contested": self.contested,
                    "grips_cancelled": self.grips_cancelled,
                    "real_yields": self.real_yields, "gate_lines": self.gate_lines}

    # Late frames are counted, and the count is logged at most once a minute
    # and only when it moved, so a live check can see whether the backlog
    # drop fires at all without a line per frame.
    STALE_LOG_EVERY_S = 60.0

    # v3.0.29 round 5: a confirmed return while another hand is about blocks
    # a NEW pinch / scroll at most this long after its first sighting (rule 6
    # of _note_engaged). The owner's own pinch then starts at most ~0.24 s
    # later than with no miss (12.7 fps; the 0.30 s bound is a test), while a
    # thief's quick pinch inside the window never starts.
    RETURN_HOLD_S = 0.35

    def _note_stale_log(self, now: float) -> None:
        if (self.stale_dropped != self._stale_logged
                and now - self._stale_log_at >= self.STALE_LOG_EVERY_S):
            n = self.stale_dropped - self._stale_logged
            self._stale_logged, self._stale_log_at = self.stale_dropped, now
            self._log(f"dropped {n} late hand frame(s) (latest "
                      f"{self._stale_last_age:.1f}s late; {self.stale_dropped} "
                      f"since start; limit {self.p.stale_frame_s:g}s)")

    def reticle(self) -> dict:
        """What the on-screen reticle should show: {"visible", "x", "y",
        "state"} with state "hidden" (idle), "prime" (engaged, waiting for the
        engaging pinch to open: a full priming ring), "track" (following) or
        "grab" (a pinch / drag / scroll is held). Never raises."""
        try:
            with self._lock:
                if not self.enabled or self.phase == IDLE:
                    return {"visible": False, "x": -10000, "y": -10000,
                            "state": "hidden"}
                pos = self._last_set or self._engage_pos
                if pos is None:
                    return {"visible": False, "x": -10000, "y": -10000,
                            "state": "hidden"}
                if self.phase == ENGAGING:
                    state = "prime"
                elif self.sub in (PENDING, DRAG, SCROLL):
                    state = "grab"
                else:
                    state = "track"
                return {"visible": True, "x": int(pos[0]), "y": int(pos[1]),
                        "state": state}
        except Exception:
            return {"visible": False, "x": -10000, "y": -10000, "state": "hidden"}

    def _blocked(self) -> str:
        if self.blocker is None:
            return ""
        try:
            return str(self.blocker() or "")
        except Exception:
            return ""

    def _two_hand_on(self) -> bool:
        if self.two_hand is None:
            return False
        try:
            return bool(self.two_hand())
        except Exception:
            return False

    def _recent_input(self, now: float) -> bool:
        if now < self._quiet_until:
            return True
        try:
            idle = self.out.idle_s()
        except Exception:
            idle = None
        return idle is not None and idle < self.p.quiet_s()

    def _idle_text(self) -> str:
        try:
            idle = self.out.idle_s()
            return "?" if idle is None else f"{float(idle):.1f}s"
        except Exception:
            return "?"

    def _gate(self, key, text: str) -> None:
        """One numbers-only 'gate:' line per refusal (``key`` None = always;
        else once per run and key, so a held pinch or fist logs it once)."""
        if key is not None:
            if key in self._gates_said:
                return
            if len(self._gates_said) > 256:      # a long idle spell of refusals
                self._gates_said.clear()
            self._gates_said.add(key)
        self.gate_lines += 1
        self._log(f"gate: {text}")

    def _desk_band(self, pt) -> Optional[Tuple[float, float]]:
        """G3: (y, limit) when the point ``pt`` is below the desk band (the
        band on, or logging), else None."""
        if self.p.desk_band not in ("log", "on") or pt is None:
            return None
        lim = self.p.band_max_y()
        try:
            y = float(pt[1])
        except Exception:
            return None
        return (y, lim) if lim is not None and y > lim else None

    def _emit_cue(self, kind: str, reason: str = "") -> None:
        if self.cue is None:
            return
        try:
            self.cue(kind, reason)
        except Exception:
            pass

    # ── input ────────────────────────────────────────────────────────────
    def on_gesture(self, ev: dict, now: Optional[float] = None) -> str:
        """A gesture event from the tracker. Returns what happened (logs and
        tests): 'engaged', 'ignored: <why>' or ''."""
        try:
            with self._lock:
                now = time.monotonic() if now is None else now
                if not self.enabled or ev.get("name") != "pinch_hold":
                    return ""
                self._clock_t = now
                if self.phase != IDLE:
                    return "ignored: already engaged"
                self._pending = None        # a new pinch_hold replaces a retried one
                return self._try_engage(str(ev.get("side", "")), now, ev.get("pos"))
        except Exception:
            return "ignored: error"

    QUIET_REFUSAL = "ignored: you are using the keyboard or mouse"
    BAND_REFUSAL = "ignored: hand at desk height"

    def _try_engage(self, side: str, now: float, ev_pos=None, retry: bool = False) -> str:
        """Every engage test, in order, for the pinch of the hand labelled
        ``side``; engages when all pass. ``retry``: G6 is re-trying a pinch
        that the quiet window or the desk band refused."""
        why = self._blocked()
        if why:
            if now - self._last_block_log > 10.0:
                self._last_block_log = now
                self._log(f"pinch hold ignored: {why}")
            return f"ignored: {why}"
        if self._two_hand_on():
            return "ignored: two-hand mode"
        if self.p.side and side != self.p.side:
            return f"ignored: not the {self.p.side.lower()} hand"
        h = self._hands.get(side)
        st = self._tracks.get(side)
        if (h is None or st is None or self._frame_at is None
                or now - self._frame_at > 0.5 or st.raw != "pinch"):
            return "ignored: not pinching in a live frame"
        if not st.ready(now, self.p):
            return "ignored: hand too small, unsure or just arrived"
        if st.state != "pinch" or now - st.conf.since < self.p.engage_pinch_s:
            return "ignored: pinch not held long enough"
        if self._grip_held(st, now):
            return "ignored: the cancelled pinch is still held"
        pt = pinch_point(h.get("lm"))
        if pt is None:
            try:
                pt = (float(ev_pos[0]), float(ev_pos[1]))
            except Exception:
                pt = st.pos
        key = ("engage", id(st), st.conf.since)
        if self._recent_input(now):
            if self.p.episode_log or self.p.engage_retry_s > 0:
                more = (f"; retried for {self.p.engage_retry_s:g}s while the pinch is held"
                        if self.p.engage_retry_s > 0 else "")
                self._gate(key + ("quiet",),
                           f"refused engage (real input, idle {self._idle_text()} < quiet "
                           f"{self.p.quiet_s():g}s){more}")
            self._hold_pending(st, now, retry)
            return self.QUIET_REFUSAL
        band = self._desk_band(pt)
        if band is not None:
            if self.p.desk_band == "on":
                self._gate(key + ("band",), f"refused engage (desk band y {band[0]:.2f} "
                                            f"> {band[1]:.2f})")
                self._hold_pending(st, now, retry)
                return self.BAND_REFUSAL
        self._engage(side, h, st, pt, now)
        if band is not None:
            self._gate(key + ("band",), f"would refuse engage (desk band y {band[0]:.2f} "
                                        f"> {band[1]:.2f}; log only)")
        return "engaged"

    def _engage(self, side: str, h: dict, st: "_SideTrack", pt, now: float) -> None:
        idle = self._idle_text()
        self._pending = None
        self._reset_run()
        self.side = side
        self._owner = st
        self._path = (_Path(st.pos, st.last, st.size, 0, st.id)
                      if st.pos is not None else None)
        self._last_seen = now
        self._legacy = self.p.screen_rect is None and self.p.monitor == "primary"
        if self._legacy:
            self._rect = self._screen_rect()
        try:
            pos = self.out.position()
            self._engage_pos = (int(pos[0]), int(pos[1])) if pos else None
        except Exception:
            self._engage_pos = None
        if not self._legacy:
            self._setup_reach()
        self.phase, self.sub = ENGAGING, FREE
        self._next_block_check = now + self.p.block_check_s
        self._engaged_t = now
        self.engagements += 1
        try:
            score = float(h.get("score", 0.0) or 0.0)
        except Exception:
            score = 0.0
        self._ep = {"side": side, "x": pt[0] if pt else None, "y": pt[1] if pt else None,
                    "size": st.size, "score": score}
        self._log(f"engaged ({side} hand) - release the pinch, then move")
        if self.p.episode_log:
            xy = (f"x {pt[0]:.2f} y {pt[1]:.2f}" if pt else "x ? y ?")
            self._log(f"engage: {side} pinch {xy} size {st.size:.3f} "
                      f"score {score:.2f} idle {idle}")
        if not self._legacy:
            self._log(self._reach_text())
        self._emit_cue("engage", "")

    # ── v3.0.32 multi-monitor reach ──────────────────────────────────────
    def _read_monitors(self) -> Optional[list]:
        """The OS's monitors now (MouseOutput.monitors), or None."""
        try:
            fn = getattr(self.out, "monitors", None)
            mons = _rects(fn()) if fn is not None else []
        except Exception:
            mons = []
        return mons or None

    def _setup_reach(self) -> None:
        """At the engage (not "primary"): what the box maps to (_rect), the
        real-monitor pieces every target is clamped onto (_mons), and the
        per-axis gain the dead zone and filter are scaled by (_gain)."""
        p, ep = self.p, self._engage_pos
        mons = self._read_monitors()
        self._mons_all = mons
        rect = None
        if p.screen_rect is not None:
            rect = tuple(p.screen_rect)
        elif mons and p.monitor == "cursor":
            rect = (monitor_near(ep[0], ep[1], mons) if ep is not None
                    else (monitor_near(0, 0, mons)))
        elif mons and p.monitor == "span":
            rect = bounding_rect(mons)
        if rect is None:
            rect = self._screen_rect()           # no monitor list: the primary
        self._rect = rect
        self._mons = (clip_rects(rect, mons) or None) if mons else None
        gx = gy = 1.0
        if p.scale_deadzone:
            ref = None
            if mons:
                ref = (monitor_near(ep[0], ep[1], mons) if ep is not None
                       else monitor_near(0, 0, mons))
            if ref is None:
                ref = self._screen_rect()
            try:
                gx = max(1.0, float(rect[2]) / float(ref[2]))
                gy = max(1.0, float(rect[3]) / float(ref[3]))
            except Exception:
                gx = gy = 1.0
        self._gain = (gx, gy)
        self._fx.beta = p.beta / gx
        self._fy.beta = p.beta / gy

    def _reach_text(self) -> str:
        l, t, w, h = self._rect
        how = ("a set rect" if self.p.screen_rect is not None else
               f"{self.p.monitor} over {len(self._mons_all or [])} monitor(s)")
        start = (f"starting at the cursor {self._engage_pos[0]},{self._engage_pos[1]}"
                 if self.p.start_at_cursor and self._engage_pos is not None
                 else "starting where the hand points")
        return (f"reach: {how}, box -> {l},{t} {w}x{h}, gain x {self._gain[0]:.1f} "
                f"y {self._gain[1]:.1f}, {start}")

    def _hold_pending(self, st: "_SideTrack", now: float, retry: bool) -> None:
        """G6: keep a refused pinch for a retry on the next frames."""
        if self.p.engage_retry_s > 0 and not retry:
            self._pending = {"st": st, "since": st.conf.since, "t": now}

    def _retry_pending(self, now: float) -> None:
        """G6: a pinch_hold the quiet window or the desk band refused is tried
        again on each frame while the SAME pinch is held, for engage_retry_s.
        The cheap refusals are re-checked first, so a pinch that is still
        refused costs no blocker call."""
        pend = self._pending
        if pend is None:
            return
        st = pend["st"]
        side = next((sd for sd, t in self._tracks.items() if t is st), None)
        if (now - pend["t"] > self.p.engage_retry_s or side is None
                or st.state != "pinch" or st.raw != "pinch"
                or st.conf.since != pend["since"]):
            self._pending = None
            return
        if self._recent_input(now):
            return
        if self.p.desk_band == "on":
            h = self._hands.get(side)
            if h is not None and self._desk_band(pinch_point(h.get("lm"))) is not None:
                return
        r = self._try_engage(side, now, retry=True)
        if r == "engaged":
            self._log(f"engaged on a retry {now - pend['t']:.2f}s after the pinch hold")
        elif r not in (self.QUIET_REFUSAL, self.BAND_REFUSAL):
            self._pending = None

    def _grip_held(self, st: "_SideTrack", now: float) -> bool:
        """G2: ``st`` is the hand whose engage was cancelled as a grip, and
        that same pinch is still held."""
        b = self._grip_block
        if b is None:
            return False
        gst, since = b
        alive = (any(t is gst for t in self._tracks.values())
                 and now - gst.last <= self.p.track_gap_s)
        if not (alive and gst.state == "pinch" and gst.conf.since == since):
            self._grip_block = None              # that pinch ended: re-armed
            return False
        return st is gst

    def on_hands(self, msg: dict, now: Optional[float] = None) -> None:
        """A parsed {"type":"hands"} message."""
        try:
            with self._lock:
                if not self.enabled:
                    return
                now = time.monotonic() if now is None else now
                # A BACKLOG (v3.0.29 fixer). The tracker now outlives a JARVIS
                # stall of up to HAND_TRACK_STALE_S (120 s), so when the
                # listener resumes it reads the queued frames in a burst. Each
                # is stamped here with the time it is PROCESSED, so a hand near
                # its old spot would be re-adopted and the cursor would replay
                # stale motion - and a pinch in the backlog could click. A
                # stale frame is dropped, the hand state cleared (no
                # re-adoption across the gap) and an engaged mouse let go.
                age = hands_msg_age_s(msg)
                if age is not None and age > self.p.stale_frame_s:
                    self.stale_dropped += 1
                    self._stale_last_age = age
                    self._hands = {}
                    self._tracks = {}
                    if self.phase != IDLE:
                        self.disengage(f"hand frames arrived {age:.1f}s late "
                                       f"(JARVIS fell behind)", now)
                    self._note_stale_log(now)
                    return
                self._note_stale_log(now)
                # No frame at all for longer than the hand-gone limit while
                # engaged (an older tracker without "t", or a stall the tick
                # could not see because the listener itself was stalled):
                # exactly what tick() would have done, done before this frame
                # can move or click anything.
                if (self.phase != IDLE and self._frame_at is not None
                        and now - self._frame_at >= self.p.hand_gone_s):
                    gap = now - self._frame_at
                    self._hands = {}
                    self._tracks = {}
                    self.disengage(f"no hand frames for {gap:.1f}s", now)
                cam = msg.get("camera")
                if cam and self.p.use_camera(cam):
                    self._log(f"limits now for the {self.p.limits_text()}")
                hands = hands_by_side(msg.get("hands"), msg.get("w") or 640,
                                      msg.get("h") or 480, self.p)
                self._note_tracks(hands, msg, now)
                self._hands = hands
                self._frame_at = now
                self._clock_t = now
                if self.phase != IDLE:
                    self._step(now)
                elif self._pending is not None:
                    self._retry_pending(now)
        except Exception:
            pass

    def _note_tracks(self, hands: dict, msg: dict, now: float) -> None:
        fw, fh = msg.get("w") or 640, msg.get("h") or 480
        if self.phase != IDLE and self._owner is not None:
            self._note_engaged(hands, float(fw), float(fh), now)
            return
        self._follow_relabels(hands, now)
        for side, h in hands.items():
            st = self._tracks.get(side)
            hid = h.get("id")
            if st is not None and self._same_id(st, hid, now):
                pass                             # the tracker says: the same hand
            elif (st is None or now - st.last > self.p.track_gap_s
                    or (hid is not None and st.id is not None and hid != st.id)):
                st = _SideTrack(now, hid)        # a NEW hand on this side
                self._tracks[side] = st
            st.note(h, now, hand_size(h, fw, fh), self.p)

    def _same_id(self, st: "_SideTrack", hid, now: float) -> bool:
        """``hid`` is the tracker id of ``st``, seen within id_keep_s: the
        tracker kept it as the same hand. Never raises."""
        try:
            return (hid is not None and st.id is not None
                    and not isinstance(hid, bool) and hid == st.id
                    and now - st.last <= self.p.id_keep_s)
        except Exception:
            return False

    def _follow_relabels(self, hands: dict, now: float) -> None:
        """While IDLE, a hand whose Left/Right label changed keeps its track
        (v3.0.29 round 2), so a flip does not restart its settle time and
        state debounce before it can engage.

        The tracker's handedness label is MediaPipe's guess and it flips: in
        the desktop's Kinect log of 2026-11-27, 31 of 253 pinches / fists
        (12%) ENDED under the other label than they started. The tracker keeps
        such a hand on the same track id (SIDE_FLIP_NEAR_COST,
        tools/handtrack_gestures.py) but relays each frame's raw label. So a
        hand that arrives under a label other than its track's, with the same
        tracker id (seen within id_keep_s), moves its track to the new label.
        A track displaced by the move (unseen this frame, or swapped with it)
        is dropped or moved the same way. Two hands with one id in a frame (no
        real tracker sends that) turn this off for the frame. The ENGAGED
        owner is never followed by id (the tracker can give its id to the
        other hand): _note_engaged follows it by its path. Never raises."""
        try:
            ids = [h.get("id") for h in hands.values()]
            if len(set(map(repr, ids))) != len(ids):
                return                  # two hands, one id: no id to trust
            moved = {}
            for side, h in hands.items():
                hid = h.get("id")
                here = self._tracks.get(side)
                if here is not None and self._same_id(here, hid, now):
                    continue            # still on its own label
                for old_side, st in self._tracks.items():
                    if old_side != side and self._same_id(st, hid, now):
                        moved[side] = st
                        break
            if not moved:
                return
            gone = set(map(id, moved.values()))
            keep = {sd: st for sd, st in self._tracks.items()
                    if sd not in moved and id(st) not in gone}
            keep.update(moved)
            self._tracks = keep
        except Exception:
            pass

    # ── the engaged owner: followed by its PATH (v3.0.29 round 3) ─────────
    def _note_engaged(self, hands: dict, fw: float, fh: float, now: float) -> None:
        """The tracks while ENGAGED. The owner is the physical hand whose path
        the cursor has been following: never a label (MediaPipe's Left/Right
        flips on the same hand, and the labels may even be inverted on this
        build - nothing here depends on which is which, and no label is ever
        swapped) and never a tracker id (the tracker hands a stale track's id
        to any hand within match cost 4.0). The rules (numbers: Params):

        1. JOINT assignment. This frame's real hands (size >= min_size_off)
           are assigned together to the owner's path and to the PROVEN other
           hands (tracks seen in the same frame as the owner): the most hands
           explained first, then the lowest total prediction error; the
           tracker id and the label only break ties (_owner_fit). A hand that
           plainly continues another hand's path is never the owner.
        2. A hand outside the owner's gate is someone else's: it gets its own
           track even while the owner is missed, so it can neither steer nor
           click.
        3. A JUMP (a sighting inside the gate only thanks to the miss-time
           slack: error > gate_base_hs) is not trusted at once: it moves no
           cursor and feeds no pinch / fist state, and the pre-jump path is
           kept (_path_alt). So is the FIRST sighting after a missed frame
           (a frame that arrived without the owner), however close: the
           other hand can turn up alone right where the owner was while the
           tracker misses the owner, and only the next frame can tell.
           A later frame with ANOTHER hand on the pre-jump path (while a hand
           continues the jump) means the jump was another hand: the owner
           reverts to it. Otherwise the jump is confirmed after 1 more
           sighting when the hand's own speed explains it (and after a
           plain miss), jump_slack_confirms when it needed the start / turn
           slack (a still hand "jumping"). A jump whose path loses its hand
           while a hand is back on the pre-jump path is dropped, and that
           hand is judged afresh on the pre-jump path.
        4. (round 5) A return confirmed by LONE sightings keeps the pre-miss
           path open (_path_pre): a thief can be the only hand for 2-3
           frames right where the owner was. The first later frame with
           two real hands settles it: a hand back on the pre-miss path
           (inside its own-speed gate, not accounted for by a proven other
           hand) while the followed hand is also in view reverts to it,
           restores the owner's pre-return hand state and drops a pinch /
           drag / scroll begun since the return without a click. It lapses
           after hand_gone_s.
        5. (round 5) A real hand that continues a PROVEN other's path on a
           frame where the owner's path took no hand, within gate_cap_hs of
           the owner's path, is AMBIGUOUS (the owner back, with the
           other hand missed, explains it too). The proven track still
           takes it, but the alternative is kept (_note_amb: the owner's
           path fed with it, the other's path from before it, each with
           its summed error); the next frame with two real hands picks the
           hypothesis that explains more hands, then the lower summed error
           (_settle_amb). Nothing is frozen: a lone other hand drifting
           into the owner's spot after it left still lets go on time.
           (round 6) A missed owner may have STOPPED where it was last seen:
           the main path's ranking uses that stop alternative (_Path.fit
           stop, _owner_fit stop), and a still proven hand that fits a hand
           worse than that does not make a stale owner path give way.
           Round-5 verify: the owner glided at a resting other hand, stopped
           0.6-0.8 hand sizes short and was missed 3-4 frames; its coasting
           prediction sat on the other hand, the other hand's track took the
           owner's own sightings, and its pinch clicked (60 of 60 sim runs;
           now 0).
           (round 7) ...or CARRIED ON at its own speed: that ranking also
           uses the distance to where its last velocity, undecayed, would
           have taken it. Round-6 verify: the owner swept past a resting
           proven other hand (~3 hand sizes/s, about half a hand size
           above it) and was missed 4-6 frames; its decaying prediction
           fell behind, its own lone sightings fitted the other hand's
           path as well, went to it, and the other hand's pinch then
           clicked (round 6: up to 20 of 20 sim runs per cell; now 0).
           (round 8) A MOVING proven hand is held to the same test while
           the owner's path is moving too, its own error taken with its
           own stop and carry-on alternatives. Round-7 verify: both hands
           moved together 0.6-1.3 hand sizes apart and the owner was
           missed ~6 frames; only a still proven hand was exempt, so the
           owner's own lone sighting went to the moving hand's track, the
           next two-hand frame settled the owner onto it and its pinch
           clicked (round 7: 456 of 5120 sim runs at 12.7 fps; now 0).
           (round 9) ...but only a moving hand seen on the previous frame.
           Round-8 verify: with the owner long missed, the other hand,
           missed 2-3 frames too, veered toward the owner's line and came
           back nearer it than its own; its fit from its old line lost to
           the owner's carry-on error, its sighting went to the owner and
           its pinch clicked (round 8: 1880 of 5760 sim runs at 12.7 fps;
           round 7: 340; now 380, the same as round 7 wherever the hand
           ends 0.5 hand sizes or more from the owner's line).
        6. (round 5) While the owner's identity is open (an unconfirmed
           jump, an ambiguous sighting, or for RETURN_HOLD_S a confirmed
           return while another hand is about), no NEW pinch,
           click or scroll starts (_unresolved); a held one goes on and the
           cursor still moves unless a pinch or fist is forming. One-hand use
           with no other real hand seen within other_keep_s (a small phantom
           does not count) pays nothing beyond the provisional frame.
        7. The trusted owner stays usable down to the STAYING limits
           (_SideTrack.note keep=True).
        The owner's track moves to whatever label its hand arrives under.
        "Real" is judged on the detection's OWN landmark size as well as the
        tracker's "size" (a per-track average: a small phantom that inherits
        a real hand's track id reads as real for several frames).
        hand_gone_s is unchanged: _owner_hand only returns a trusted, usable
        sighting of this frame, and none for 1 s lets go. A first sighting
        after a miss counts for that clock (it is on the owner's spot, only
        waiting for the next frame) but only before the limit: once 1 s has
        passed, the first frame after a gap that straddles it is no trusted
        sighting, so it lets go and cannot re-adopt. A jump that began before
        the limit may still be confirmed after it (its path is the owner's)."""
        p, own = self.p, self._owner
        self._frame_wh = (fw, fh)
        self._frame_n += 1
        if self._path is None and own.pos is not None:
            self._path = _Path(own.pos, own.last, own.size, self._frame_n - 1, own.id)
        self._others = [t for t in self._others if now - t.last <= p.other_keep_s]
        cand = []
        for side, h in hands.items():
            pos = _hand_pos(h)
            if pos is None:
                continue
            size = hand_size(h, fw, fh)
            lm_size = (hand_size({"lm": h.get("lm")}, fw, fh)
                       if h.get("lm") is not None else 0.0)
            real_size = min(size, lm_size) if lm_size > 0 else size
            cand.append({"side": side, "h": h, "pos": pos, "size": size,
                         "real": real_size >= p.min_size_off})
        real = [c for c in cand if c["real"]]      # a phantom is never the owner
        # A hand first seen while the owner was missed may BE the owner, so
        # only tracks seen side by side with it compete for its hand.
        proven = [t for t in self._others if t.proven and t.path is not None]
        if self._amb is not None:
            self._settle_amb(real, proven, now, fw, fh)
        ofit = [[t.path.fit(c["pos"], c["size"], now, fw, fh, p) for c in real]
                for t in proven]

        pick, trusted = None, False
        if self._path is not None:
            main = self._owner_fit(self._path, real, ofit, proven, now, fw, fh,
                                   count=True, stop=True)
            alt = None
            if self._path_alt is not None and real:
                alt = self._owner_fit(self._path_alt, real, ofit, proven, now, fw, fh)
            if alt is not None and main is not None and alt[1] is not main[1]:
                # one hand continues the jump, ANOTHER is on the pre-jump
                # path: the jump was that other hand
                self._path, self._path_alt = self._path_alt, None
                pick, trusted = alt, True
                self._note_revert()
            elif main is not None and self._path_alt is not None:
                pick = main
                self._jump_got += 1             # one more sighting on the jump's path
                trusted = self._jump_got >= self._jump_need
                if trusted:
                    if len(real) < 2 and self._path_pre is None:
                        # confirmed by a lone sighting: the pre-miss path
                        # stays open as a revert hypothesis until a frame
                        # with two hands settles it (rule 4)
                        self._path_pre, self._pre_t = self._path_alt, self._alt_t
                        self._pre_snap = self._owner_snap()
                    self._path_alt = None       # the jump is confirmed
                    if self._jump_slack:        # a real jump, not a plain miss
                        self.jumps += 1
                    if self._jump_slack and not self._jump_logged:
                        self._jump_logged = True
                        self._log("followed your hand through a quick move "
                                  "while the tracker missed it")
            else:
                if main is None and alt is not None:
                    # the jump's path lost its hand and a hand is back on the
                    # pre-jump path: drop the jump, judge that hand afresh
                    self._path, self._path_alt = self._path_alt, None
                    main = alt
                if main is not None:
                    pick = main
                    err, _c, tight = main
                    missed = self._frame_n - self._path.n > 1
                    trusted = err <= p.gate_base_hs and not missed
                    if (err <= p.gate_base_hs and missed and self._usable_now(_c)
                            and now - self._last_seen < p.hand_gone_s):
                        # on the owner's spot, only awaiting the next frame:
                        # the hand-gone clock sees the hand (steering and
                        # clicking still wait for the confirmation)
                        self._last_seen = now
                    if not trusted:
                        self._path_alt = self._path.copy()  # the pre-jump hypothesis
                        self._alt_t = now
                        self._jump_need = (1 if err <= tight
                                           else max(1, int(p.jump_slack_confirms)))
                        self._jump_got = 0
                        self._jump_slack = err > p.gate_base_hs   # a real jump
            if (self._path_alt is not None
                    and now - self._path_alt.t > p.hand_gone_s):
                self._path_alt = None
            if self._path_pre is not None and now - self._path_pre.t > p.hand_gone_s:
                self._path_pre = None
            if (self._path_pre is not None and trusted and pick is not None
                    and self._path_alt is None and len(real) >= 2):
                # a frame with two hands settles a confirmed return: a hand
                # back on the pre-miss path (inside its own-speed gate, not
                # accounted for by a proven other hand) while the followed
                # hand is also in view means the followed hand was another's
                pre = self._owner_fit(self._path_pre, real, ofit, proven, now, fw, fh)
                if (pre is not None and pre[1] is not pick[1] and _within(
                        self._path_pre.fit(pre[1]["pos"], pre[1]["size"], now, fw, fh, p))
                        and not self._explained(pre[1], pick[1], real, ofit)):
                    self._path = self._path_pre
                    pick = pre
                    self._restore_owner(self._pre_snap)
                    self._void_press(self._pre_t)
                    self._note_revert()
                self._path_pre = None

        new = {}
        self._owner_seen = False
        owner_c = None
        if pick is not None:
            self._amb = None                    # the owner's path has its hand
            owner_c = pick[1]
            self._path.update(owner_c["pos"], owner_c["size"], now, fw, fh, p)
            self._path.n = self._frame_n
            self._path.id, self._path.id_t = owner_c["h"].get("id"), now
            if trusted:
                h, side = owner_c["h"], owner_c["side"]
                own.id = h.get("id")                # follow whatever id it has now
                own.note(h, now, owner_c["size"], p, keep=True)
                new[side] = own
                if side != self.side:
                    self.relabels += 1
                    if not self._relabel_logged:
                        self._relabel_logged = True
                        self._log(f"still following your hand (the tracker now "
                                  f"calls it the {side.lower()} hand)")
                    self.side = side
                self._owner_seen = True
        if self._owner_seen:
            # an unproven track that was the owner's own hand all along goes
            self._others = [t for t in self._others if t.proven or t.path is None
                            or not _within(t.path.fit(owner_c["pos"], owner_c["size"],
                                                      now, fw, fh, p))]
        # every other hand: its own (non-owner) track, never the owner's
        free = list(self._others)
        for c in cand:
            if c is owner_c:
                continue
            best, bk = None, None
            for t in free:
                if t.path is None:
                    continue
                e, g = t.path.fit(c["pos"], c["size"], now, fw, fh, p)
                if e <= g and (bk is None or e / g < bk):
                    best, bk = t, e / g
            hid = c["h"].get("id")
            if (best is not None and best.proven and pick is None and c["real"]
                    and self._path is not None):
                self._note_amb(best, c, now, fw, fh)     # before its path moves
            if best is None:
                best = next((t for t in free if self._same_id(t, hid, now)), None)
            if best is None:
                best = _SideTrack(now, hid)
                best.path = _Path(c["pos"], now, c["size"])
                self._others.append(best)
            else:
                free.remove(best)
                if best.path is None:
                    best.path = _Path(c["pos"], now, c["size"])
                else:
                    best.path.update(c["pos"], c["size"], now, fw, fh, p)
            best.path.n = self._frame_n          # (round 9) its latest engaged frame
            best.id = hid
            best.real = c["real"]
            best.note(c["h"], now, c["size"], p)
            if self._owner_seen and c["real"]:
                best.proven = True               # seen side by side with the owner
            new[c["side"]] = best
        self._tracks = new

    def _usable_now(self, c: dict) -> bool:
        """A candidate hand passes the owner's STAYING limits (score and
        size), as a trusted sighting would (_SideTrack.note keep=True)."""
        try:
            score = float(c["h"].get("score", 0.0) or 0.0)
        except Exception:
            score = 0.0
        return score >= self.p.min_score_off and c["size"] >= self.p.min_size_off

    # ── open identity hypotheses (v3.0.29 round 5, rules 4-6) ─────────────
    def _note_amb(self, k: "_SideTrack", c: dict, now: float, fw: float, fh: float) -> None:
        """A real hand ``c`` that continues the PROVEN other track ``k`` on a
        frame where the owner's path took no hand, within gate_cap_hs of the
        owner's path (its gate keeps growing while it is missed, so a return
        just outside it now may be inside it next frame): it may be the
        owner (with ``k`` missed) as well.
        The default (``k`` takes it) goes on; the alternative is kept: the
        owner's path fed with it and ``k``'s path from before it, each with
        its summed error, until a frame with two hands settles it
        (_settle_amb). The owner may have come back at the first ambiguous
        frame or only now: the cheaper of the two is kept. Called before
        ``k``'s path is updated."""
        p, amb = self.p, self._amb
        if amb is not None and amb["k"] is not k:
            amb = None
        e1 = k.path.fit(c["pos"], c["size"], now, fw, fh, p)[0]
        fresh = self._path.fit(c["pos"], c["size"], now, fw, fh, p, owner=True)
        fresh_ok = fresh[0] <= p.gate_cap_hs
        cont = (amb["own"].fit(c["pos"], c["size"], now, fw, fh, p, owner=True)
                if amb is not None else None)
        if cont is not None and _within(cont) and (
                not fresh_ok
                or amb["e2"] + cont[0] - amb["e1"] - e1 <= fresh[0] - e1):
            ofit = cont
        elif fresh_ok:
            ofit = fresh
            amb = {"k": k, "pre": k.path.copy(), "own": self._path.copy(),
                   "e1": 0.0, "e2": 0.0, "t": now}
        else:
            self._amb = None                    # not the owner's under either
            return
        amb["e1"] += e1
        amb["e2"] += ofit[0]
        amb["own"].update(c["pos"], c["size"], now, fw, fh, p)
        amb["own"].n = self._frame_n
        amb["own"].id, amb["own"].id_t = c["h"].get("id"), now
        self._amb = amb

    def _joint_score(self, path: "_Path", real: list, paths: list,
                     now: float, fw: float, fh: float):
        """(-hands explained, total error) of the best joint assignment of
        ``real`` to the owner's ``path`` and the other tracks' ``paths``."""
        p = self.p
        ofit = [[q.fit(c["pos"], c["size"], now, fw, fh, p) for c in real] for q in paths]
        fits = [path.fit(c["pos"], c["size"], now, fw, fh, p, owner=True) for c in real]
        n, best = len(real), None
        for oi in [None] + [i for i in range(n) if _within(fits[i])]:
            cnt, tot = _explain(ofit, [i for i in range(n) if i != oi])
            if oi is not None:
                cnt, tot = cnt + 1, tot + fits[oi][0]
            if best is None or (-cnt, tot) < best:
                best = (-cnt, tot)
        return best

    @staticmethod
    def _explained(c: dict, owner_c: dict, real: list, ofit: list) -> bool:
        """With ``owner_c`` the owner's, a proven other track accounts for
        hand ``c`` in this frame's best assignment."""
        rest = [i for i, x in enumerate(real) if x is not owner_c]
        wo = [i for i in rest if real[i] is not c]
        return _explain(ofit, wo)[0] < _explain(ofit, rest)[0]

    def _settle_amb(self, real: list, proven: list, now: float,
                    fw: float, fh: float) -> None:
        """A frame with two (or more) real hands settles an open ambiguous
        sighting (_note_amb): the hypothesis that explains more hands, then
        the lower error summed over the ambiguous frames and this one, wins.
        When it is "that was the owner", the owner's path and the other
        track's path are put back that way before this frame is assigned.
        It lapses after hand_gone_s, or when its track is gone."""
        amb, p = self._amb, self.p
        k = amb["k"]
        if k not in proven or self._path is None or now - amb["t"] > p.hand_gone_s:
            self._amb = None
            return
        if len(real) < 2:
            return                              # only two hands in view can tell
        self._amb = None
        paths1 = [t.path for t in proven]
        paths2 = [amb["pre"] if t is k else t.path for t in proven]
        s1 = self._joint_score(self._path, real, paths1, now, fw, fh)
        s2 = self._joint_score(amb["own"], real, paths2, now, fw, fh)
        if (s2[0], s2[1] + amb["e2"]) < (s1[0], s1[1] + amb["e1"]):
            self._path, k.path = amb["own"], amb["pre"]
            self._path_alt = self._path_pre = None
            self._note_revert()

    def _owner_snap(self):
        """The owner track's hand state (restored by a revert)."""
        own = self._owner
        conf = _Confirm()
        conf.__dict__.update(own.conf.__dict__)
        return (conf, own.state, own.raw, own.usable, own.pos, own.size)

    def _restore_owner(self, snap) -> None:
        if snap is None:
            return
        own = self._owner
        conf, own.state, own.raw, own.usable, own.pos, own.size = snap
        own.conf = _Confirm()
        own.conf.__dict__.update(conf.__dict__)

    def _void_press(self, since: float) -> None:
        """A revert: a pinch / drag / scroll that began on the other hand's
        sightings (at or after ``since``) is dropped without a click; a
        button it pressed is released."""
        if self._press_t < since - 1e-9:
            return
        if self.sub == PENDING:
            self.sub = FREE
        elif self.sub == DRAG:
            self._release()
            self.sub = FREE
        elif self.sub == SCROLL:
            self.sub = FREE
            self._scroll_t = None

    def _note_revert(self) -> None:
        self.reverts += 1
        if not self._revert_logged:
            self._revert_logged = True
            self._log("kept your hand: the hand that turned up while "
                      "the tracker missed yours was someone else's")

    def _unresolved(self, now: float) -> bool:
        """The owner's identity is still open (rule 6): no NEW pinch, click
        or scroll may start (one already held goes on; the cursor still
        moves unless a pinch or fist is forming). A confirmed return only
        counts while another REAL hand was seen within other_keep_s (a proven
        one, or one whose latest sighting was real-sized: with no other hand
        around, or only a small phantom, one-hand use pays nothing beyond the
        provisional frame), and for at most RETURN_HOLD_S after the return
        (it may still be reverted later, which drops a pinch begun on it
        without a click)."""
        if self._amb is not None or self._path_alt is not None:
            return True
        return (self._path_pre is not None
                and any(t.proven or t.real for t in self._others)
                and now - self._pre_t <= self.RETURN_HOLD_S)

    def _owner_fit(self, path: "_Path", real: list, ofit: list, proven: list,
                   now: float, fw: float, fh: float, count: bool = False,
                   stop: bool = False):
        """The owner's hand among ``real`` under ``path``, by the JOINT
        assignment of this frame's real hands to the owner and the proven
        other hands (``proven[k]``; ``ofit[k][i]`` = (error, gate) of hand i
        on proven track k): most hands explained first; then a STALE owner
        path (unseen longer than gate_slack_horizon_s, the tracker's own
        track-drop time: by then it is only a remembered spot) does not take
        a hand that a more recently seen proven path also explains; then the
        lowest total error (hand sizes); then the owner's tracker id and label
        as tie-breakers. ``count``: count a contested frame (the main path
        only, so a frame counts once). ``stop`` (round 6, the main path only):
        after a missed frame the owner's error in that ranking is the one with
        its stop and (round 7) carry-on alternatives (_Path.fit stop), and a
        STILL proven hand only makes a stale owner path give way while it
        fits the hand better than that: an owner that glided at a resting
        other hand and stopped short of it, its prediction coasting on onto
        the other hand, keeps its own hand, and so does one that swept past
        it without slowing down (its gate, trust and jump rules still use
        the plain error). (round 8) While the owner's path is MOVING, a
        moving proven hand does not make it give way either while the owner
        fits the hand better than that hand's own path does, like with like:
        that path's error with ITS stop and carry-on alternatives too (a
        resting hand's path that one stray sighting pulled along has a speed,
        but its own hand still fits where it was last seen). (round 9) That
        moving hand must have been seen on the previous engaged frame (its
        path's n): a hand the tracker missed too may have veered meanwhile,
        and its old line then misjudges it. Counted in frames, not seconds,
        so it means the same at 12.7 and 30 fps and through a stalled frame.
        (error, hand, still-hand gate) or None (no hand is the owner's)."""
        p, own = self.p, self._owner
        # the start / turn slack for a hand the tracker still has on the id
        # of this PATH's latest sighting (seen within id_keep_s): a sighting
        # still waiting for confirmation keeps its path's id alive
        id_live = path.id is not None and now - path.id_t <= p.id_keep_s
        fits = [path.fit(c["pos"], c["size"], now, fw, fh, p, owner=True,
                         same_id=id_live and c["h"].get("id") == path.id)
                for c in real]
        rank = [f[0] for f in fits]
        if stop and self._frame_n - path.n > 1:
            rank = [path.fit(c["pos"], c["size"], now, fw, fh, p, owner=True,
                             stop=True)[0] for c in real]
        stale = now - path.t > p.gate_slack_horizon_s
        n = len(real)
        best_key, best_i = None, None
        for oi in [None] + [i for i in range(n) if _within(fits[i])]:
            cnt, tot = _explain(ofit, [i for i in range(n) if i != oi])
            if oi is None:
                tie, theirs = (True, True), False
            else:
                cnt, tot = cnt + 1, tot + rank[oi]
                c = real[oi]
                tie = (not (own.id is not None and c["h"].get("id") == own.id),
                       c["side"] != self.side)
                theirs = stale and any(
                    _within(ofit[k][oi]) and t.path.t > path.t
                    and not (stop and rank[oi] < ofit[k][oi][0] and (
                        t.path.still(fw, fh, p)
                        or (not path.still(fw, fh, p)
                            and self._frame_n - t.path.n <= 1
                            and rank[oi] < t.path.fit(c["pos"], c["size"], now, fw, fh, p,
                                                      stop=True)[0])))
                    for k, t in enumerate(proven))
            key = (-cnt, theirs, tot, tie)
            if best_key is None or key < best_key:
                best_key, best_i = key, oi
        if best_i is None:
            if count and any(_within(f) for f in fits):
                self.contested += 1          # in the owner's gate, but another's hand
            return None
        c = real[best_i]
        # the gate WITHOUT the start / turn slack, for the jump rule
        tight = path.gate(now, fw, fh, p, size=c["size"])
        return fits[best_i][0], c, tight

    def hands_in_view(self) -> int:
        """How many hands in the latest frame pass the score / size bar (settled
        or not): a second hand that big blocks a scroll, since two fists belong
        to the two-hand window grab."""
        return sum(1 for side in self._hands
                   if side in self._tracks and self._tracks[side].usable)

    def tick(self, now: Optional[float] = None) -> None:
        """Call now and then (the listener does, on every socket timeout):
        handles the hand vanishing without a frame saying so."""
        try:
            with self._lock:
                if not self.enabled:
                    return
                now = time.monotonic() if now is None else now
                self._note_stale_log(now)
                if self.phase == IDLE:
                    return
                self._clock_t = max(self._clock_t, now)
                if self._check_real(now):         # G1, between frames too
                    return
                if now - self._last_seen >= self.p.hand_gone_s:
                    self.disengage("the hand left the view", now,
                                   detail=self._gone_detail(now))
        except Exception:
            pass

    def on_tracker_stopped(self, now: Optional[float] = None) -> None:
        with self._lock:
            self._hands = {}
            self._tracks = {}
            self._frame_at = None
            self.disengage("the tracker stopped", now)

    # ── disengage ────────────────────────────────────────────────────────
    def disengage(self, reason: str, now: Optional[float] = None,
                  detail: str = "") -> bool:
        """Leave the engaged state, releasing any held button. True if it was
        engaged. ``detail`` goes on the log line only (last_reason and the cue
        keep the plain reason). Never raises."""
        with self._lock:
            was = self.phase != IDLE
            t = self._clock_t if now is None else now
            if self._pressed:
                self._pressed = False
                try:
                    self.out.button(False)
                except Exception:
                    pass
                self._inj_t = t
                if self.p.episode_log:
                    self._log(f"injected release at {self._xy_text()} (letting go)")
            if not was:
                return False
            if self.sub == SCROLL:
                self._log_scroll_end(t)
            episode = self._episode_text(reason, t) if self.p.episode_log else ""
            self._reset_run()
            self.phase, self.sub = IDLE, FREE
            self.last_reason = reason
            self._log(f"disengaged: {reason}" + (f" ({detail})" if detail else ""))
            if episode:
                self._log(episode)
            self._emit_cue("disengage", reason)
            return True

    def _xy_text(self) -> str:
        pos = self._last_set or self._engage_pos
        return f"{pos[0]},{pos[1]}" if pos else "?"

    def _episode_text(self, reason: str, now: float) -> str:
        """T6: one numbers-only line per episode end."""
        ep = self._ep or {}

        def num(k, fmt):
            v = ep.get(k)
            return format(v, fmt) if isinstance(v, (int, float)) else "?"
        fol = (max(0.0, now - self._follow_t) if self._follow_t is not None else 0.0)
        return (f"episode: engage {ep.get('side') or '?'} x {num('x', '.2f')} "
                f"y {num('y', '.2f')} size {num('size', '.3f')} score {num('score', '.2f')}; "
                f"{max(0.0, now - self._engaged_t):.1f}s engaged, follow {fol:.1f}s, "
                f"clicks {self._ep_clicks}, drags {self._ep_drags}, "
                f"scroll starts {self._ep_scrolls}, wheel {self._ep_wheel}, "
                f"travel {self._ep_travel:.0f}px; exit: {reason}")

    def _log_scroll_end(self, now: float) -> None:
        if self.p.episode_log:
            dur = max(0.0, now - self._press_t)
            self._log(f"scroll ended: wheel {int(self._scroll_sent)} in "
                      f"{self._scroll_steps} steps over {dur:.1f}s")

    # ── the engaged loop ─────────────────────────────────────────────────
    def _screen_rect(self) -> Tuple[int, int, int, int]:
        if self.p.screen_rect is not None:
            return self.p.screen_rect
        try:
            return tuple(int(v) for v in self.out.screen_rect())
        except Exception:
            return (0, 0, 1920, 1080)

    def _gone_detail(self, now: Optional[float] = None) -> str:
        """What the latest frame held when the owner's hand counted as gone,
        for the log (v3.0.29 round 2): the live log could not tell a hand the
        tracker lost from one under the score / size limits or relabelled.
        Round 3 adds the owner's gate (how far from its predicted spot a hand
        could still have been the owner's) and marks a hand that was not
        followed (a jump still unconfirmed). Never raises."""
        try:
            parts = []
            for side, h in sorted(self._hands.items()):
                st = self._tracks.get(side)
                try:
                    score = float(h.get("score", 0.0) or 0.0)
                except Exception:
                    score = 0.0
                if st is None:
                    size = hand_size(h, *self._frame_wh)
                    ok = "not followed"
                else:
                    size = st.size
                    ok = "usable" if st.usable else "under the limits"
                own = " (yours)" if st is not None and st is self._owner else ""
                parts.append(f"{side}{own} id {h.get('id')} score {score:.2f} "
                             f"size {size:.3f} {ok}")
            seen = "; ".join(parts) if parts else "no hand"
            gate = ""
            if self._path is not None and now is not None:
                fw, fh = self._frame_wh
                gate = (f"; your hand's gate {self._path.gate(now, fw, fh, self.p, owner=True):.1f} "
                        f"hand sizes, {max(0.0, now - self._path.t):.1f}s after it was last seen")
            return (f"was the {self.side.lower() or '?'} hand; latest frame: {seen}; "
                    f"limits score {self.p.min_score_off:g} size {self.p.min_size_off:g}"
                    + gate)
        except Exception:
            return ""

    def _owner_hand(self, now: float):
        """(hand dict, track) of the OWNER's hand in this frame, or (None, None):
        only a sighting _note_engaged trusted this frame (inside the owner's
        gate, not a jump still waiting for confirmation) and usable."""
        if not self._owner_seen:
            return None, None
        h = self._hands.get(self.side)
        st = self._tracks.get(self.side)
        if h is None or st is None or st is not self._owner or not st.usable:
            return None, None
        return h, st

    # ── G1: the real mouse / keyboard while engaged (v3.0.32) ─────────────
    def _check_real(self, now: float) -> bool:
        """Every frame and tick, in every phase: True when it let go.
        (a) The real cursor is more than yield_px from where the hand mouse
        last put it (or from where it was at the engage, before the first
        move): "you moved the mouse" - also while ENGAGING, scrolling or with
        the hand clamped at the box edge, where _place never checks.
        (b) Input that idle_s() dates after our own latest injection is a
        real key or click: air clicks, drags and scroll pause, a scroll ends,
        and real input in real_input_letgo_s distinct seconds of the last
        real_input_window_s lets go."""
        p = self.p
        if p.yield_every_frame:
            exp = self._last_set if self._last_set is not None else self._engage_pos
            if exp is not None:
                try:
                    real = self.out.position()
                except Exception:
                    real = None
                if real is not None:
                    d = math.hypot(real[0] - exp[0], real[1] - exp[1])
                    if d > p.yield_px and not self._os_moved_it(real, exp):
                        self.real_yields += 1
                        self._gate(None, f"let go (the real cursor is {d:.0f}px from "
                                         f"where the hand mouse left it; {self.phase}/{self.sub})")
                        self.disengage("you moved the mouse", now)
                        self._quiet_until = now + p.quiet_s()
                        return True
        t_in = self._real_input(now)
        if t_in is None:
            return False
        was_paused = now < self._pause_until
        self._pause_until = max(self._pause_until, t_in + p.real_input_pause_s)
        self._real_marks.append(t_in)
        while self._real_marks and now - self._real_marks[0] > p.real_input_window_s:
            self._real_marks.popleft()
        if self.sub == SCROLL and (p.real_input_pause_s > 0 or p.scroll_quiet_s > 0):
            self._gate(None, f"scroll ended (real input {now - t_in:.2f}s ago)")
            fx, fy = self._filt if self._filt is not None else (0.0, 0.0)
            self._end_scroll(fx, fy)
        if p.real_input_letgo_s > 0 and self._real_marks:
            # "Keeps up for N of the last W s": N distinct whole seconds counted
            # from the OLDEST mark in the window, and the marks span at least
            # N - 1 s. Buckets floored from the engage time instead let a burst
            # that straddles two bucket edges fill 3 buckets in just over 1 s
            # (a short word typed, Shift held). Keys at 0 / 1 / 2 s still let
            # go; N distinct buckets from the oldest mark imply the marks span
            # >= N - 1 s, so continuous input needs that long and a shorter
            # burst never lets go (the 1e-6 keeps exact 1 s steps in their bucket).
            m0 = self._real_marks[0]
            secs = {math.floor(t - m0 + 1e-6) for t in self._real_marks}
            if len(secs) >= p.real_input_letgo_s:
                self.real_yields += 1
                self._gate(None, f"let go (real input in {len(secs)} of the last "
                                 f"{p.real_input_window_s:g}s)")
                self.disengage("you are using the keyboard or mouse", now)
                self._quiet_until = now + p.quiet_s()
                return True
        if not was_paused and p.real_input_pause_s > 0:
            self._gate(None, f"real input {now - t_in:.2f}s ago while engaged: air clicks "
                             f"and scroll paused {p.real_input_pause_s:g}s")
        return False

    def _os_moved_it(self, real, exp) -> bool:
        """v3.0.32 (not "primary"): the cursor is not where the hand mouse
        put it because the MONITORS changed (one unplugged or rearranged
        since the engage) and Windows moved it onto the nearest one: the
        fresh list explains ``real`` (within 2 px of the nearest point on it
        to ``exp``). Then that list is used from now on, the cursor carries on
        from ``real`` and it is not "you moved the mouse". Only read on the
        rare yield path. Never raises."""
        try:
            if self._legacy or self._mons_all is None:
                return False
            fresh = self._read_monitors()
            if not fresh or fresh == self._mons_all:
                return False
            nx, ny = nearest_on(float(exp[0]), float(exp[1]), fresh)
            if math.hypot(real[0] - nx, real[1] - ny) > 2.0:
                return False
            self._mons_all = fresh
            self._mons = clip_rects(self._rect, fresh) or fresh
            at = (int(real[0]), int(real[1]))
            if self._cur is not None:
                self._last_set = at
                self._cur = (float(real[0]), float(real[1]))
            else:
                self._engage_pos = at            # before the first move
            self._gate(None, f"the monitors changed while engaged ({len(fresh)} now); "
                             f"the cursor carries on from {int(real[0])},{int(real[1])}")
            return True
        except Exception:
            return False

    def _real_input(self, now: float) -> Optional[float]:
        """When the latest real key / click / mouse input happened, if it is
        new and not explained by our own injection (G1b); else None."""
        p = self.p
        if p.real_input_pause_s <= 0 and p.real_input_letgo_s <= 0 and p.scroll_quiet_s <= 0:
            return None
        try:
            idle = self.out.idle_s()
            idle = None if idle is None else float(idle)
        except Exception:
            idle = None
        if idle is None or not (idle >= 0.0):
            return None
        t_in = now - idle
        ours = self._inj_t               # the frame time of our latest injection...
        try:
            inj = self.out.injected_idle_s()
            if inj is not None and float(inj) >= 0.0:
                ours = now - float(inj)  # ...or, better, the output's own stamp
        except Exception:
            pass
        tol = p.real_input_tol_s
        if (t_in <= self._engaged_t + tol or t_in <= ours + tol
                or t_in <= self._real_last + 0.05):
            return None                  # before the engage, ours, or already counted
        self._real_last = t_in
        return t_in

    def _paused(self, now: float) -> bool:
        return now < self._pause_until

    def _note_state(self, state: str) -> None:
        """G4: remember a pinch that turned straight into a fist."""
        if state != self._prev_state:
            if state == "fist" and self._prev_state == "pinch":
                self._from_pinch = True
            elif state not in ("pinch", "fist"):
                self._from_pinch = False        # the hand opened: re-armed
            self._prev_state = state

    def _no_click(self, now: float, st: "_SideTrack") -> bool:
        """The click arm and the real-input pause: True when this pinch may
        not become a click or a drag (it is then spent: it holds the cursor
        still and never clicks, even when the arm or pause runs out)."""
        since = st.conf.since
        if self._spent == since:
            return True
        why = ""
        if self.p.click_arm_s > 0 and (self._follow_t is None
                                       or now - self._follow_t < self.p.click_arm_s):
            fol = 0.0 if self._follow_t is None else now - self._follow_t
            why = f"following for {fol:.2f}s < arm {self.p.click_arm_s:g}s"
        elif self._paused(now):
            why = f"real input {now - self._real_last:.2f}s ago"
        if not why:
            return False
        self._spent = since
        self._gate(("click", since), f"no click ({why})")
        return True

    def _fist_still_for(self, now: float, st: "_SideTrack") -> float:
        """G4: how long the current fist has been held still: back from now,
        every palm sighting since the fist began lies within scroll_still_hs
        hand sizes of where the palm is now. With that check off, how long it
        has been a fist (the behaviour before v3.0.32)."""
        since = st.conf.since
        if self.p.scroll_still_hs <= 0 or st.pos is None:
            return now - since
        fw, fh = self._frame_wh
        hs_px = max(st.size, 1e-3) * fh
        cx, cy = st.pos
        start = now
        for t, x, y in reversed(self._palm_hist):
            if t < since - 1e-9:
                break
            if math.hypot((x - cx) * fw, (y - cy) * fh) / hs_px > self.p.scroll_still_hs:
                break
            start = t
        return now - start

    def _scroll_ok(self, now: float, st: "_SideTrack") -> bool:
        """G4 (and G3 on a new scroll): may this held fist start a scroll?
        Logs one 'gate:' line per fist when it may not."""
        p, since = self.p, st.conf.since
        why = ""
        pos = st.pos
        if p.scroll_arm_s > 0 and (self._follow_t is None
                                   or now - self._follow_t < p.scroll_arm_s):
            fol = 0.0 if self._follow_t is None else now - self._follow_t
            why = f"following for {fol:.2f}s < arm {p.scroll_arm_s:g}s"
        elif p.scroll_not_from_pinch and self._from_pinch:
            why = "the fist came straight from a pinch; open the hand first"
        elif (p.scroll_edge > 0 and pos is not None
              and (min(pos[0], pos[1]) < p.scroll_edge
                   or max(pos[0], pos[1]) > 1.0 - p.scroll_edge)):
            why = f"fist at the frame edge x {pos[0]:.2f} y {pos[1]:.2f}"
        elif self._paused(now) or (p.scroll_quiet_s > 0
                                   and now - self._real_last < p.scroll_quiet_s):
            why = f"real input {now - self._real_last:.2f}s ago"
        if not why:
            band = self._desk_band(pos)
            if band is not None:
                if p.desk_band == "on":
                    why = f"desk band y {band[0]:.2f} > {band[1]:.2f}"
                else:
                    self._gate(("scroll-band", since), f"would refuse scroll (desk band "
                                                       f"y {band[0]:.2f} > {band[1]:.2f}; log only)")
        if why:
            # once per fist and reason (the reason may change while it is held)
            self._gate(("scroll", since, why.split(" ")[0]), f"no scroll ({why})")
            return False
        return True

    def _step(self, now: float) -> None:
        if now >= self._next_block_check:
            self._next_block_check = now + self.p.block_check_s
            why = self._blocked()
            if why:
                self.disengage(why, now)
                return
        if self._two_hand_on():
            self.disengage("two-hand mode", now)
            return
        if self._check_real(now):                 # G1: every frame, every phase
            return
        h, st = self._owner_hand(now)
        if h is None:
            if now - self._last_seen >= self.p.hand_gone_s:
                self.disengage("the hand left the view", now,
                               detail=self._gone_detail(now))
            return
        self._last_seen = now
        state = st.state                          # confirmed (debounced) state
        pinching = state == "pinch"
        self._note_state(state)
        if st.pos is not None:
            self._palm_hist.append((now, st.pos[0], st.pos[1]))
            while self._palm_hist and now - self._palm_hist[0][0] > 2.0:
                self._palm_hist.popleft()

        # open palm held (and still) -> disengage
        palm = h.get("palm") or [0.0, 0.0]
        if (self.p.palm_release_s > 0 and state == "open" and h.get("palm_facing")):
            px, py = float(palm[0]), float(palm[1])
            if (self._palm_since is None or self._palm_ref is None
                    or math.hypot(px - self._palm_ref[0], py - self._palm_ref[1])
                    > self.p.palm_still):
                self._palm_since, self._palm_ref = now, (px, py)
            elif now - self._palm_since >= self.p.palm_release_s:
                self.disengage("open palm", now)
                return
        else:
            self._palm_since = None

        if self.phase == ENGAGING:
            if pinching:
                lim = self.p.engage_release_max_s
                if lim > 0 and st.raw == "pinch" and now - self._engaged_t >= lim:
                    self._cancel_grip(now, st, lim)
                return                        # the engaging pinch is consumed
            self.phase, self.sub = ENGAGED, FREE
            self._follow_t = now
            self._log("following your pinch point")

        pt = pinch_point(h.get("lm"))
        if pt is None:
            return
        fx, fy = self._filter(pt, now)

        if self.sub == FREE:
            if (pinching or state == "fist") and self._unresolved(now):
                # whose hand this is is still open: no new pinch / scroll
                # (round 5); the cursor holds still as for a forming pinch
                return
            if pinching:
                if self._no_click(now, st):
                    return                    # click arm / real input: a spent pinch
                self._begin_pinch(now, fx, fy)
                self._pinch_since = st.conf.since
                # the drag hold counts from when the pinch really began (its
                # debounce already took part of it)
                self._down_t = min(now, st.conf.since)
                return
            if state == "fist" and self.p.scroll_enabled:
                # the cursor holds still while a fist may become a scroll
                held = self._fist_still_for(now, st)
                if (st.raw == "fist" and held >= self.p.scroll_hold_s
                        and self.hands_in_view() == 1 and self._scroll_ok(now, st)):
                    self._begin_scroll(now, st)
                return
            if st.raw in ("pinch", "fist") and st.raw != state:
                return                        # a pinch / fist forming: hold still
            self._follow(fx, fy)
        elif self.sub == PENDING:
            if self._paused(now):
                # a real key / click came in during this pinch: no click, no drag
                self._gate(("pend", self._pinch_since),
                           f"no click or drag (real input {now - self._real_last:.2f}s ago)")
                self._spent = self._pinch_since if pinching else None
                self._resume_from_freeze(now)
                self.sub = FREE
            elif not pinching:
                self._click()
                self._resume_from_freeze(now)
                self.sub = FREE
            elif now - self._down_t >= self.p.drag_hold_s:
                self._press()
                self._reanchor(fx, fy)
                self.sub = DRAG
        elif self.sub == DRAG:
            if not pinching:
                self._release()
                self._reanchor(fx, fy)
                self.sub = FREE
            else:
                self._follow(fx, fy)
        elif self.sub == SCROLL:
            if state != "fist" or self.hands_in_view() > 1:
                self._end_scroll(fx, fy)
            else:
                self._scroll_step(now, st)

    def _cancel_grip(self, now: float, st: _SideTrack, lim: float) -> None:
        """G2: the engaging pinch is still closed ``lim`` s after "engaged":
        a hand gripping something (the real mouse), not a gesture. Let go
        before the cursor ever moved; that hand may engage again only once
        this pinch has ended."""
        self.grips_cancelled += 1
        self._gate(None, f"engage cancelled (the engaging pinch was still closed "
                         f"{now - self._engaged_t:.1f}s after engaged; limit {lim:g}s)")
        since = st.conf.since
        self.disengage(f"engage cancelled: the pinch was held {lim:g}s, "
                       f"a hand resting on something", now)
        self._grip_block = (st, since)

    # ── scroll ───────────────────────────────────────────────────────────
    def _begin_scroll(self, now: float, st: _SideTrack) -> None:
        self.sub = SCROLL
        self._press_t = now
        self._scroll_y0 = st.pos[1] if st.pos else 0.0
        self._scroll_hs = max(st.size, 1e-3)
        self._scroll_sent = 0.0
        self._scroll_t = now
        self._scroll_steps = 0
        self.scrolls += 1
        self._ep_scrolls += 1
        self._log("scrolling - move your fist up or down, open it to stop")

    def _scroll_step(self, now: float, st: _SideTrack) -> None:
        if st.pos is None:
            return
        dt = min(0.1, max(0.0, now - (self._scroll_t or now)))
        self._scroll_t = now
        dy = (st.pos[1] - self._scroll_y0) / self._scroll_hs     # hand sizes, + = down
        mag = abs(dy) - self.p.scroll_deadzone_hs
        target = 0.0 if mag <= 0 else math.copysign(mag * self.p.scroll_gain, dy)
        if not self.p.scroll_natural:
            target = -target
        step = target - self._scroll_sent
        cap = self.p.scroll_max_rate * dt
        step = max(-cap, min(cap, step))
        n = int(step)
        if abs(n) < self.p.scroll_min_step:
            return
        try:
            self.out.wheel(n)
        except Exception:
            pass
        self._inj_t = self._clock_t
        self._scroll_sent += n
        self.wheel_total += n
        self._ep_wheel += n
        self._scroll_steps += 1

    def _end_scroll(self, fx: float, fy: float) -> None:
        self._log_scroll_end(self._clock_t)
        self.sub = FREE
        self._scroll_t = None
        # the hand moved while scrolling: carry on from where the cursor is
        self._reanchor(fx, fy)

    def _filter(self, pt, now: float) -> Tuple[float, float]:
        if self._filt is not None and self._frame_prev is not None and \
                now - self._frame_prev > self.p.max_dt_s:
            self._fx.reset()
            self._fy.reset()
        self._frame_prev = now
        l, t, w, h = self._rect
        x0, y0, x1, y1 = self.p.box
        ur = (pt[0] - x0) / (x1 - x0)
        vr = (pt[1] - y0) / (y1 - y0)
        u = min(1.0, max(0.0, ur))
        v = min(1.0, max(0.0, vr))
        sx = l + u * max(0, w - 1)
        sy = t + v * max(0, h - 1)
        if self._legacy or not self.p.scale_deadzone:
            self._filt = (self._fx(sx, now), self._fy(sy, now))
        else:
            # v3.0.32 scale_deadzone: a hand past the box edge puts that axis
            # ON the mapped edge now (the filter would take 1.4-1.7 s to get
            # there, leaving the cursor a scaled dead zone short of it)
            ex, ey = self._fx(sx, now), self._fy(sy, now)
            if ur != u:
                self._fx.seed(sx, now)
                ex = sx
            if vr != v:
                self._fy.seed(sy, now)
                ey = sy
            self._filt = (ex, ey)
        self._fhist.append((now, self._filt[0], self._filt[1]))
        while self._fhist and now - self._fhist[0][0] > 1.0:
            self._fhist.popleft()
        return self._filt

    def _clamp(self, x: float, y: float) -> Tuple[float, float]:
        l, t, w, h = self._rect
        c = (min(l + max(0, w - 1), max(l, x)), min(t + max(0, h - 1), max(t, y)))
        if self._mons:
            # v3.0.32: never into a gap between monitors (Windows would move
            # the cursor itself, and the yield would read that as the real mouse)
            c = nearest_on(c[0], c[1], self._mons)
        return c

    def _follow(self, fx: float, fy: float) -> None:
        if self._legacy:
            tx, ty = self._clamp(fx + self._offset[0], fy + self._offset[1])
            if self._cur is None:
                new = (tx, ty)
            else:
                dx, dy = tx - self._cur[0], ty - self._cur[1]
                d = math.hypot(dx, dy)
                if d <= self.p.deadzone_px:
                    return
                k = (d - self.p.deadzone_px) / d
                new = (self._cur[0] + dx * k, self._cur[1] + dy * k)
            self._place(new)
            return
        self._follow_reach(fx, fy)

    def _follow_reach(self, fx: float, fy: float) -> None:
        """_follow for the v3.0.32 reach modes: no teleport (the start offset
        _seed, bleeding off), hole-safe clamp, dead zone in one-monitor units."""
        p = self.p
        ox, oy = self._offset
        if (self._cur is None and p.start_at_cursor and self._engage_pos is not None
                and self._seed == (0.0, 0.0)):
            # the first placement: where the cursor already is
            cx, cy = self._clamp(float(self._engage_pos[0]), float(self._engage_pos[1]))
            self._seed = (cx - fx - ox, cy - fy - oy)
            self._bleed_ref = (fx, fy)
        sx, sy = self._seed
        if p.offset_bleed > 0 and (sx or sy) and self._bleed_ref is not None:
            # The start offset bleeds off with the hand's TRAVEL, measured on
            # a rope: the reference point trails the (filtered, mapped) hand
            # point by 2 dead zones per axis (in one-monitor units), so
            # tracking noise on a still hand never bleeds it (no drift) and
            # moving the hand by D bleeds offset_bleed x D (the cursor then
            # moves at 0.5-1.5x the hand until the offset is gone).
            gx, gy = self._gain
            ref = list(self._bleed_ref)
            seed = [sx, sy]
            for i, (f, g) in enumerate(((fx, gx), (fy, gy))):
                rope = 2.0 * p.deadzone_px * g
                e = f - ref[i]
                if abs(e) > rope:
                    moved = abs(e) - rope
                    ref[i] += math.copysign(moved, e)
                    if seed[i]:
                        seed[i] -= math.copysign(min(abs(seed[i]), p.offset_bleed * moved),
                                                 seed[i])
            self._bleed_ref = (ref[0], ref[1])
            sx, sy = seed
            self._seed = (sx, sy)
        rx, ry = fx + ox + sx, fy + oy + sy
        if sx or sy:
            # pushing past the mapped area's edge uses the start offset up
            # (the cursor stays at the edge, as a real mouse against it)
            l, t, w, h = self._rect
            r, b = l + max(0, w - 1), t + max(0, h - 1)
            if sx < 0 and rx < l:
                sx += min(l - rx, -sx)
            elif sx > 0 and rx > r:
                sx -= min(rx - r, sx)
            if sy < 0 and ry < t:
                sy += min(t - ry, -sy)
            elif sy > 0 and ry > b:
                sy -= min(ry - b, sy)
            self._seed = (sx, sy)
            rx, ry = fx + ox + sx, fy + oy + sy
        tx, ty = self._clamp(rx, ry)
        if self._cur is None:
            new = (tx, ty)
        else:
            dx, dy = tx - self._cur[0], ty - self._cur[1]
            gx, gy = self._gain
            d = math.hypot(dx / gx, dy / gy)            # in one-monitor pixels
            # scale_deadzone: a hand pushed past the mapped area's edge puts
            # that axis ON the edge (the scaled dead zone would otherwise keep
            # the cursor 24 px short of it on a 3-wide span)
            # (on the edge counts: pushing past it there has been used up above)
            # ...and so does a target the clamp moved onto a monitor's edge
            # (it pointed into a gap between monitors, or past the edge)
            l, t, w, h = self._rect
            e = 1e-6
            pin_x = p.scale_deadzone and (rx <= l + e or rx >= l + max(0, w - 1) - e
                                          or abs(tx - rx) > e)
            pin_y = p.scale_deadzone and (ry <= t + e or ry >= t + max(0, h - 1) - e
                                          or abs(ty - ry) > e)
            if d <= p.deadzone_px:
                if not ((pin_x and self._cur[0] != tx) or (pin_y and self._cur[1] != ty)):
                    return
                new = [self._cur[0], self._cur[1]]
            else:
                k = (d - p.deadzone_px) / d
                new = [self._cur[0] + dx * k, self._cur[1] + dy * k]
            if pin_x:
                new[0] = tx
            if pin_y:
                new[1] = ty
            new = self._clamp(new[0], new[1])
        self._place((new[0], new[1]))

    def _place(self, pos: Tuple[float, float]) -> bool:
        """Move the OS cursor (when the integer pixel changes). False when the
        real mouse was moved by hand - the hand mouse then disengages."""
        ix, iy = int(round(pos[0])), int(round(pos[1]))
        if self._last_set is not None and (ix, iy) == self._last_set:
            self._cur = pos
            return True
        if self._last_set is not None:
            try:
                real = self.out.position()
            except Exception:
                real = None
            if real is not None and math.hypot(
                    real[0] - self._last_set[0], real[1] - self._last_set[1]) > self.p.yield_px \
                    and not self._os_moved_it(real, self._last_set):
                now = self._frame_prev if self._frame_prev is not None else 0.0
                self.disengage("you moved the mouse", None)
                # and no engaging again while he is using it
                self._quiet_until = now + self.p.quiet_s()
                return False
        if not self._legacy and self._mons:
            # always onto a real monitor (also after _os_moved_it took a new list)
            pos = self._clamp(pos[0], pos[1])
            ix, iy = int(round(pos[0])), int(round(pos[1]))
        try:
            self.out.move(ix, iy)
        except Exception:
            pass
        self._inj_t = self._clock_t
        if self._last_set is not None:
            self._ep_travel += math.hypot(ix - self._last_set[0], iy - self._last_set[1])
        self._last_set = (ix, iy)
        self._cur = pos
        now = self._frame_prev if self._frame_prev is not None else 0.0
        self._hist.append((now, pos[0], pos[1]))
        while self._hist and now - self._hist[0][0] > 1.0:
            self._hist.popleft()
        return True

    def _resume_from_freeze(self, now: float) -> None:
        """After a click: the pinch point drifted while the fingers closed, and
        that drift is not hand motion. Put the filter back where it was when the
        pinch began so the cursor carries on from the click spot."""
        if self._freeze_filt is None:
            return
        self._fx.seed(self._freeze_filt[0], now)
        self._fy.seed(self._freeze_filt[1], now)
        self._filt = self._freeze_filt

    def _reanchor(self, fx: float, fy: float) -> None:
        if self._cur is not None and not self._legacy:
            # v3.0.32 reach modes: the difference between where the cursor is
            # and where the hand now points (after a drag began or ended, or a
            # scroll) joins the start offset _seed, so it bleeds off with the
            # hand's travel and pushing past the edge uses it up - a fixed
            # _offset would leave part of the desktop out of reach until let
            # go. Measured to the CLAMPED target: a hand pointing into a gap
            # between monitors adds only the dead-zone lag, never the gap.
            sx, sy = self._seed
            tx, ty = self._clamp(fx + self._offset[0] + sx, fy + self._offset[1] + sy)
            self._seed = (sx + self._cur[0] - tx, sy + self._cur[1] - ty)
            self._bleed_ref = (fx, fy)       # the hand's travel counts from here
            return
        if self._cur is not None:
            # (the v3.0.32 start offset _seed is (0, 0) in "primary")
            self._offset = (self._cur[0] - fx - self._seed[0],
                            self._cur[1] - fy - self._seed[1])

    def _begin_pinch(self, now: float, fx: float, fy: float) -> None:
        """A pinch began: freeze the cursor where it was just BEFORE the
        fingers started closing (the pinch point drifts while they do)."""
        self._down_t = now
        self._press_t = now
        self.sub = PENDING
        self._freeze_filt = (fx, fy)
        for t, x, y in reversed(self._fhist):
            if now - t >= self.p.freeze_lookback_s:
                self._freeze_filt = (x, y)
                break
        else:
            if self._fhist:
                self._freeze_filt = (self._fhist[0][1], self._fhist[0][2])
        target = self._cur
        for t, x, y in reversed(self._hist):
            if now - t >= self.p.freeze_lookback_s:
                target = (x, y)
                break
        else:
            if self._hist:
                target = (self._hist[0][1], self._hist[0][2])
        if target is not None and self._cur is not None and target != self._cur:
            self._place(target)

    def _click(self) -> None:
        try:
            self.out.button(True)
            self.out.button(False)
        except Exception:
            pass
        self._inj_t = self._clock_t
        self.clicks += 1
        self._ep_clicks += 1
        if self.p.episode_log:
            self._log(f"injected click at {self._xy_text()}")

    def _press(self) -> None:
        try:
            self.out.button(True)
        except Exception:
            pass
        self._inj_t = self._clock_t
        self._pressed = True
        self._ep_drags += 1
        if self.p.episode_log:
            self._log(f"injected press at {self._xy_text()}")

    def _release(self) -> None:
        self._pressed = False
        try:
            self.out.button(False)
        except Exception:
            pass
        self._inj_t = self._clock_t
        if self.p.episode_log:
            self._log(f"injected release at {self._xy_text()}")
