"""
ui_manager.py  ─  Volt AI Desktop Companion
============================================
Author  : Senior Python GUI Engineer
Stack   : Python 3.11+  |  PyQt6
Purpose : Self-contained visual engine for "Volt" — a frameless, always-on-top
          overlay that draws an animated Emo-bot face using QPainter.

Architecture overview
─────────────────────
  VoltFace          – QWidget subclass; owns all rendering & input logic.
  EyeParams         – Lightweight value-object holding interpolatable eye state.
  VoltState (Enum)  – Clean state machine: IDLE | HAPPY | GREETING | SCARED.
  BlinkController   – Encapsulates the natural random-blink sub-system.
  TransitionEngine  – Frame-rate–independent lerp between EyeParams snapshots.

Thread safety
─────────────
  External threads must call `VoltFace.change_state(name: str)`.
  Internally that emits `state_change_requested` (a Qt queued signal), which
  the event loop delivers on the GUI thread — zero manual locking required.

Double-click the overlay to cycle states manually during development.
"""

from __future__ import annotations

import sys
import math
import random
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional

from PyQt6.QtWidgets import QApplication, QWidget
from PyQt6.QtCore import (
    Qt,
    QTimer,
    QTime,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QPainter,
    QPainterPath,
    QPen,
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QRadialGradient,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  STATE MACHINE
# ─────────────────────────────────────────────────────────────────────────────

class VoltState(Enum):
    """
    The four emotional states that drive Volt's face rendering.
    Using `auto()` keeps the values stable and avoids magic numbers.
    """
    IDLE     = auto()   # Resting — gently blinking rounded-rect eyes.
    HAPPY    = auto()   # Joyful  — warm upward-arc "^-^" eyes + blush.
    GREETING = auto()   # Friendly— one winking eye, slight tilt.
    SCARED   = auto()   # Alarmed — small wide circles, window jitter.


# ─────────────────────────────────────────────────────────────────────────────
# 2.  EYE PARAMETER VALUE-OBJECT
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EyeParams:
    """
    All interpolatable visual attributes for ONE eye.

    `lerp_to` is the hot path — called every frame during transitions,
    so it is kept allocation-light (creates one new EyeParams object).
    """

    # ── Shape & size ──────────────────────────────────────────────────────────
    open_ratio:   float = 1.0    # Vertical scale: 1.0 = fully open, 0.0 = closed.
    squint_ratio: float = 0.0    # 0→1 squints the eye (used for HAPPY arcs).
    wide_ratio:   float = 0.0    # 0→1 bulges the eye outward (SCARED circles).
    tilt_angle:   float = 0.0    # Rotation in degrees around eye centre.

    # ── Rendering mode ────────────────────────────────────────────────────────
    # 'rect'      → rounded rectangle (IDLE / GREETING)
    # 'arc_happy' → upward crescent arc (HAPPY)
    # 'circle'    → small full circle with iris & pupil (SCARED)
    curve_mode: str = 'rect'

    # ── Wink flag (right eye only in GREETING) ────────────────────────────────
    wink: bool = False

    # ── Positional nudge (pixels from nominal centre) ─────────────────────────
    offset_x: float = 0.0
    offset_y: float = 0.0

    # ── Per-eye pupil scale (for subtle life in SCARED) ───────────────────────
    pupil_scale: float = 1.0

    def lerp_to(self, target: EyeParams, t: float) -> EyeParams:
        """
        Linear interpolation from self → target by factor t ∈ [0.0, 1.0].
        Discrete fields (curve_mode, wink) flip at the midpoint.
        """
        def _f(a: float, b: float) -> float:
            return a + (b - a) * t

        result              = EyeParams()
        result.open_ratio   = _f(self.open_ratio,   target.open_ratio)
        result.squint_ratio = _f(self.squint_ratio,  target.squint_ratio)
        result.wide_ratio   = _f(self.wide_ratio,    target.wide_ratio)
        result.tilt_angle   = _f(self.tilt_angle,    target.tilt_angle)
        result.offset_x     = _f(self.offset_x,      target.offset_x)
        result.offset_y     = _f(self.offset_y,      target.offset_y)
        result.pupil_scale  = _f(self.pupil_scale,   target.pupil_scale)
        # Discrete flips
        result.curve_mode   = target.curve_mode if t >= 0.5 else self.curve_mode
        result.wink         = target.wink        if t >= 0.5 else self.wink
        return result


# ─────────────────────────────────────────────────────────────────────────────
# 3.  BLINK CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────

class BlinkController:
    """
    Manages natural random blinking independent of the state machine.

    The blink is a two-phase animation:
      Phase 0 — closing: open_ratio descends 1.0 → 0.0
      Phase 1 — opening: open_ratio ascends  0.0 → 1.0

    Only active during IDLE and GREETING (not HAPPY/SCARED which override eyes).
    """

    # Duration of one half-blink in seconds (closing or opening)
    HALF_BLINK_DURATION = 0.075   # seconds → feels natural at 60 fps

    # Blink inter-arrival: uniform random between these bounds (ms)
    MIN_BLINK_INTERVAL_MS = 2_200
    MAX_BLINK_INTERVAL_MS = 5_800

    def __init__(self) -> None:
        self.open_ratio: float = 1.0   # Exposed to paintEvent every frame.
        self._phase: int = 0           # 0 = closing, 1 = opening
        self._progress: float = 0.0    # Advances each tick
        self._active: bool = False

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        """Begin a blink cycle."""
        self._phase    = 0
        self._progress = 0.0
        self._active   = True

    def tick(self, dt_sec: float) -> None:
        """
        Advance animation by `dt_sec` seconds.
        Call this every render frame while `self.active` is True.
        """
        if not self._active:
            return

        speed = dt_sec / self.HALF_BLINK_DURATION
        self._progress = min(1.0, self._progress + speed)

        if self._phase == 0:
            # Closing
            self.open_ratio = 1.0 - self._progress
            if self._progress >= 1.0:
                self._phase    = 1
                self._progress = 0.0
        else:
            # Opening
            self.open_ratio = self._progress
            if self._progress >= 1.0:
                self.open_ratio = 1.0
                self._active    = False

    def next_interval_ms(self) -> int:
        """Return a random wait before the next blink."""
        return random.randint(
            self.MIN_BLINK_INTERVAL_MS,
            self.MAX_BLINK_INTERVAL_MS,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TRANSITION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class TransitionEngine:
    """
    Manages smooth interpolation between two EyeParams snapshots
    using a frame-rate–independent approach.

    Progress is driven by elapsed wall-clock time so the animation
    takes exactly `duration_sec` seconds regardless of frame rate.
    """

    DEFAULT_DURATION = 0.28   # seconds — fast but clearly visible

    def __init__(self) -> None:
        self._source_l: EyeParams = EyeParams()
        self._source_r: EyeParams = EyeParams()
        self._target_l: EyeParams = EyeParams()
        self._target_r: EyeParams = EyeParams()
        self._t:        float     = 1.0   # 1.0 = done / not animating
        self._duration: float     = self.DEFAULT_DURATION

    @property
    def done(self) -> bool:
        return self._t >= 1.0

    def start(
        self,
        source_l: EyeParams,
        source_r: EyeParams,
        target_l: EyeParams,
        target_r: EyeParams,
        duration: float = DEFAULT_DURATION,
    ) -> None:
        """Kick off a new transition."""
        self._source_l = source_l
        self._source_r = source_r
        self._target_l = target_l
        self._target_r = target_r
        self._t        = 0.0
        self._duration = duration

    def tick(self, dt_sec: float) -> None:
        """Advance progress by dt_sec.  Clamps at 1.0."""
        if self.done:
            return
        self._t = min(1.0, self._t + dt_sec / self._duration)

    def current(self) -> tuple[EyeParams, EyeParams]:
        """Return the current (left, right) pair after applying easing."""
        t = self._ease(self._t)
        return (
            self._source_l.lerp_to(self._target_l, t),
            self._source_r.lerp_to(self._target_r, t),
        )

    @staticmethod
    def _ease(t: float) -> float:
        """Cubic ease-in-out for an organic feel."""
        return t * t * (3.0 - 2.0 * t)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  VOLT FACE  (main widget)
# ─────────────────────────────────────────────────────────────────────────────

class VoltFace(QWidget):
    """
    The top-level Volt window.

    Layout (220 × 270 px logical)
    ──────────────────────────────
        ┌──────────────────────┐
        │   ╭──╮     ╭──╮     │  ← left eye | right eye
        │   ╰──╯     ╰──╯     │
        │                     │
        │      HH : MM        │  ← clock
        └──────────────────────┘

    External API
    ────────────
      volt.change_state("HAPPY")   # safe from any thread
    """

    # ── Thread-safe bridge ────────────────────────────────────────────────────
    state_change_requested: pyqtSignal = pyqtSignal(str)

    # ── Window geometry ───────────────────────────────────────────────────────
    W = 220
    H = 270

    def __init__(self) -> None:
        super().__init__()

        # ── Window flags: frameless | always-on-top | hidden from taskbar ─────
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground,    True)
        self.setFixedSize(QSize(self.W, self.H))

        # Position: lower-right corner of the primary screen
        screen = QApplication.primaryScreen().geometry()
        self.move(screen.width() - self.W - 30, screen.height() - self.H - 60)

        # ── Drag state ────────────────────────────────────────────────────────
        self._drag_active: bool   = False
        self._drag_offset: QPoint = QPoint()

        # ── Current state ─────────────────────────────────────────────────────
        self._state: VoltState = VoltState.IDLE

        # ── Subsystems ────────────────────────────────────────────────────────
        self._blink      = BlinkController()
        self._transition = TransitionEngine()

        # Seed the transition engine with IDLE params so the first state change
        # always has a valid source to animate from.
        idle_l, idle_r = self._build_params(VoltState.IDLE)
        self._cur_l: EyeParams = idle_l
        self._cur_r: EyeParams = idle_r
        self._transition.start(idle_l, idle_r, idle_l, idle_r)
        # Finish the trivial "transition" immediately
        self._transition.tick(999)

        # ── Scared jitter ─────────────────────────────────────────────────────
        self._base_pos: QPoint = self.pos()   # position before jitter
        self._jitter_x: int = 0
        self._jitter_y: int = 0

        # ── Master render loop — 60 fps ───────────────────────────────────────
        # A single QTimer drives blink + transition + jitter + repaint.
        self._last_tick_ms: int = QTime.currentTime().msecsSinceStartOfDay()
        self._render_timer = QTimer(self)
        self._render_timer.setInterval(16)   # ~62.5 fps
        self._render_timer.timeout.connect(self._tick)
        self._render_timer.start()

        # ── Blink scheduling ─────────────────────────────────────────────────
        self._blink_scheduler = QTimer(self)
        self._blink_scheduler.setSingleShot(True)
        self._blink_scheduler.timeout.connect(self._trigger_blink)
        self._schedule_blink()

        # ── Thread-safe signal → slot bridge ─────────────────────────────────
        self.state_change_requested.connect(
            self._on_state_change_signal,
            Qt.ConnectionType.QueuedConnection,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    @pyqtSlot(str)
    def change_state(self, new_state: str) -> None:
        """
        Thread-safe entry point for external callers (e.g. worker threads).

        Emits `state_change_requested` which Qt delivers to the GUI thread
        via its queued-connection mechanism — no locks, no data races.

        Args:
            new_state: Case-insensitive name of the target state.
                       Must be one of 'IDLE', 'HAPPY', 'GREETING', 'SCARED'.
        """
        self.state_change_requested.emit(new_state.upper())

    # ─────────────────────────────────────────────────────────────────────────
    # Internal: state handling (GUI thread only)
    # ─────────────────────────────────────────────────────────────────────────

    _STATE_MAP: dict[str, VoltState] = {
        'IDLE':     VoltState.IDLE,
        'HAPPY':    VoltState.HAPPY,
        'GREETING': VoltState.GREETING,
        'SCARED':   VoltState.SCARED,
    }

    @pyqtSlot(str)
    def _on_state_change_signal(self, name: str) -> None:
        """Receives the queued signal in the GUI thread and applies the state."""
        new_state = self._STATE_MAP.get(name)
        if new_state is None:
            # Unknown state name — log and silently ignore.
            print(f"[Volt] Warning: unknown state '{name}'. "
                  f"Valid options: {list(self._STATE_MAP.keys())}")
            return
        if new_state == self._state:
            return

        # Capture current interpolated eye params as the new animation source.
        self._cur_l, self._cur_r = self._transition.current()

        # Build target params and start the smooth transition.
        target_l, target_r = self._build_params(new_state)
        self._transition.start(self._cur_l, self._cur_r, target_l, target_r)

        self._state = new_state

        # Jitter toggle
        if new_state == VoltState.SCARED:
            self._base_pos = self.pos()
        else:
            # Snap back to base and cancel any residual offset
            self.move(self._base_pos)
            self._jitter_x = self._jitter_y = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Internal: state-param factory
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_params(state: VoltState) -> tuple[EyeParams, EyeParams]:
        """
        Returns the canonical (left, right) EyeParams for a given state.
        These act as keyframes for the TransitionEngine.
        """
        L, R = EyeParams(), EyeParams()

        if state == VoltState.IDLE:
            # Natural resting expression — full open rounded rectangles
            L.open_ratio   = R.open_ratio   = 1.0
            L.squint_ratio = R.squint_ratio = 0.0
            L.wide_ratio   = R.wide_ratio   = 0.0
            L.tilt_angle   = R.tilt_angle   = 0.0
            L.curve_mode   = R.curve_mode   = 'rect'
            L.offset_y     = R.offset_y     = 0.0

        elif state == VoltState.HAPPY:
            # Warm upward arcs, slightly lifted
            L.open_ratio   = R.open_ratio   = 0.80
            L.squint_ratio = R.squint_ratio = 1.0
            L.wide_ratio   = R.wide_ratio   = 0.0
            L.tilt_angle   = 4.0;  R.tilt_angle = -4.0
            L.curve_mode   = R.curve_mode   = 'arc_happy'
            L.offset_y     = R.offset_y     = -4.0    # float upward

        elif state == VoltState.GREETING:
            # Left eye open with mild inward tilt; right eye winks
            L.open_ratio   = 1.0;   R.open_ratio   = 0.08
            L.squint_ratio = 0.0;   R.squint_ratio = 0.0
            L.wide_ratio   = 0.0;   R.wide_ratio   = 0.0
            L.tilt_angle   = -8.0;  R.tilt_angle   = 8.0
            L.curve_mode   = 'rect'; R.curve_mode  = 'rect'
            R.wink         = True
            L.offset_y     = 0.0;   R.offset_y     = 2.0

        elif state == VoltState.SCARED:
            # Small wide circles with dilated pupils
            L.open_ratio   = R.open_ratio   = 0.78
            L.squint_ratio = R.squint_ratio = 0.0
            L.wide_ratio   = R.wide_ratio   = 1.0
            L.tilt_angle   = R.tilt_angle   = 0.0
            L.curve_mode   = R.curve_mode   = 'circle'
            L.pupil_scale  = R.pupil_scale  = 1.35   # dilated
            L.offset_y     = R.offset_y     = 3.0    # sink slightly

        return L, R

    # ─────────────────────────────────────────────────────────────────────────
    # Internal: master tick (called every ~16 ms)
    # ─────────────────────────────────────────────────────────────────────────

    def _tick(self) -> None:
        """
        Central update called at the render framerate.
        Advances all subsystems by the true elapsed delta-time so that
        animations run at wall-clock speed regardless of framerate hiccups.
        """
        now_ms = QTime.currentTime().msecsSinceStartOfDay()
        dt_ms  = now_ms - self._last_tick_ms
        # Guard against midnight rollover and negative deltas
        if dt_ms < 0:
            dt_ms += 86_400_000
        dt_ms              = min(dt_ms, 100)   # cap at 100 ms to avoid jumps
        self._last_tick_ms = now_ms
        dt_sec             = dt_ms / 1_000.0

        # Advance transition
        self._transition.tick(dt_sec)

        # Advance blink
        if self._blink.active:
            self._blink.tick(dt_sec)

        # Scared jitter (applied ~every 60 ms via sub-sampling)
        if self._state == VoltState.SCARED:
            self._tick_jitter()

        self.update()   # Schedule a repaint

    def _tick_jitter(self) -> None:
        """
        Randomly displaces the window a few pixels to simulate shaking.
        Uses low-amplitude random offsets so it looks anxious, not violent.
        """
        amp = 4   # max pixels
        self._jitter_x = random.randint(-amp, amp)
        self._jitter_y = random.randint(-amp, amp)
        # Move relative to the base (pre-jitter) position
        self.move(self._base_pos.x() + self._jitter_x,
                  self._base_pos.y() + self._jitter_y)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal: blink scheduling
    # ─────────────────────────────────────────────────────────────────────────

    def _schedule_blink(self) -> None:
        self._blink_scheduler.start(self._blink.next_interval_ms())

    def _trigger_blink(self) -> None:
        """Start a blink only when the state allows natural blinking."""
        if self._state in (VoltState.IDLE, VoltState.GREETING):
            self._blink.start()
        self._schedule_blink()

    # ─────────────────────────────────────────────────────────────────────────
    # 5a.  paintEvent  — the whole rendering pipeline
    # ─────────────────────────────────────────────────────────────────────────

    def paintEvent(self, _event) -> None:  # noqa: N802
        """
        Called by Qt every ~16 ms.  Renders:
          1. Background panel with glow
          2. Two eyes (state-appropriate)
          3. Digital clock
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing,           True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,  True)

        w, h = self.W, self.H

        # ── 1. Background ─────────────────────────────────────────────────────
        self._paint_background(painter, w, h)

        # ── 2. Eyes ───────────────────────────────────────────────────────────
        # Get interpolated eye params for this frame
        left_p, right_p = self._transition.current()

        # Apply blink modulation (open_ratio only, only in blink-eligible states)
        if self._state in (VoltState.IDLE, VoltState.GREETING):
            blink_r = self._blink.open_ratio
            left_p.open_ratio  *= blink_r
            # Don't blink a winking eye
            if not right_p.wink:
                right_p.open_ratio *= blink_r

        # Nominal eye layout
        eye_w      = 58
        eye_h      = 66
        eye_gap    = 22        # gap between the two eyes
        eye_y_base = int(h * 0.415)
        left_x     = w // 2 - eye_gap // 2 - eye_w
        right_x    = w // 2 + eye_gap // 2

        left_rect  = QRectF(left_x  + left_p.offset_x,
                            eye_y_base - eye_h // 2 + left_p.offset_y,
                            eye_w, eye_h)
        right_rect = QRectF(right_x + right_p.offset_x,
                            eye_y_base - eye_h // 2 + right_p.offset_y,
                            eye_w, eye_h)

        self._paint_eye(painter, left_rect,  left_p,  is_left=True)
        self._paint_eye(painter, right_rect, right_p, is_left=False)

        # Happy cheek blush (drawn at widget level, not per-eye)
        if self._state == VoltState.HAPPY or (
            not self._transition.done
            and VoltState.HAPPY == self._STATE_MAP.get(
                self._state.name, None
            )
        ):
            # Show blush proportionally to transition progress
            t_blush = 1.0 - self._transition._t if not self._transition.done else 1.0
            self._paint_blush(painter, left_rect, right_rect, alpha=int(t_blush * 80))

        # ── 3. Clock ──────────────────────────────────────────────────────────
        self._paint_clock(painter, w, h)

        painter.end()

    # ─────────────────────────────────────────────────────────────────────────
    # 5b.  Background panel
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_background(self, p: QPainter, w: int, h: int) -> None:
        """
        Draws a rounded dark panel with a soft, state-tinted ambient glow.
        The glow color shifts with the emotional state.
        """
        # Choose glow accent per state
        glow_colours: dict[VoltState, QColor] = {
            VoltState.IDLE:     QColor(70,  130, 255, 28),
            VoltState.HAPPY:    QColor(255, 200, 60,  35),
            VoltState.GREETING: QColor(80,  220, 160, 30),
            VoltState.SCARED:   QColor(255, 80,  80,  35),
        }
        glow = glow_colours.get(self._state, QColor(70, 130, 255, 28))

        # Multi-layer soft glow (outermost to innermost)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(10, 0, -1):
            layer_color = QColor(glow)
            layer_color.setAlpha(glow.alpha() * i // 12)
            p.setBrush(QBrush(layer_color))
            margin = i * 1.8
            p.drawRoundedRect(
                QRectF(margin, margin, w - 2 * margin, h - 2 * margin),
                28, 28,
            )

        # Main panel — deep navy with slight blue tint
        body_grad = QLinearGradient(0, 0, 0, h)
        body_grad.setColorAt(0.0, QColor(14, 17, 28, 230))
        body_grad.setColorAt(1.0, QColor(10, 13, 22, 235))
        p.setBrush(QBrush(body_grad))
        p.setPen(QPen(QColor(55, 100, 200, 90), 1.2))
        p.drawRoundedRect(QRectF(8, 8, w - 16, h - 16), 24, 24)

        # Top highlight line (gives the panel a subtle 3-D lift)
        p.setPen(QPen(QColor(120, 160, 255, 35), 1.0))
        p.drawLine(QPointF(30, 9), QPointF(w - 30, 9))

    # ─────────────────────────────────────────────────────────────────────────
    # 5c.  Eye dispatcher
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_eye(
        self,
        p: QPainter,
        rect: QRectF,
        params: EyeParams,
        is_left: bool,
    ) -> None:
        """
        Dispatches to the appropriate eye-drawing routine based on `curve_mode`.
        Applies the tilt rotation transform around the eye's centre.
        """
        p.save()

        # Apply tilt rotation around the eye's own centre
        cx = rect.x() + rect.width()  / 2
        cy = rect.y() + rect.height() / 2
        p.translate(cx, cy)
        p.rotate(params.tilt_angle)
        p.translate(-cx, -cy)

        mode = params.curve_mode
        if mode == 'rect':
            self._paint_eye_rect(p, rect, params)
        elif mode == 'arc_happy':
            self._paint_eye_happy(p, rect, is_left)
        elif mode == 'circle':
            self._paint_eye_circle(p, rect, params)

        p.restore()

    # ─────────────────────────────────────────────────────────────────────────
    # 5d.  Eye: RECT (IDLE / GREETING)
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_eye_rect(
        self,
        p: QPainter,
        rect: QRectF,
        params: EyeParams,
    ) -> None:
        """
        Rounded-rectangle eye used in IDLE and GREETING states.

        The eye height is scaled by `open_ratio`; the rectangle is kept
        centred vertically so it blinks symmetrically (like real eyelids
        that close from top AND bottom toward the centre).
        """
        # Compute vertical opening (minimum 4 px so it's always visible)
        min_open_h = 4.0
        open_h = max(min_open_h, rect.height() * params.open_ratio)
        eye_rect = QRectF(
            rect.x(),
            rect.y() + (rect.height() - open_h) * 0.5,
            rect.width(),
            open_h,
        )
        radius = min(eye_rect.width(), eye_rect.height()) * 0.45

        # ── Background glow ───────────────────────────────────────────────────
        p.setPen(Qt.PenStyle.NoPen)
        glow_col = QColor(60, 120, 255, 30)
        for i in range(5, 0, -1):
            expand = i * 1.5
            p.setBrush(QBrush(QColor(glow_col.red(), glow_col.green(),
                                     glow_col.blue(), 12 * i)))
            p.drawRoundedRect(
                eye_rect.adjusted(-expand, -expand, expand, expand),
                radius + expand, radius + expand,
            )

        # ── Main iris gradient ─────────────────────────────────────────────────
        iris_grad = QLinearGradient(
            eye_rect.topLeft(), eye_rect.bottomLeft()
        )
        iris_grad.setColorAt(0.00, QColor(85,  155, 255))
        iris_grad.setColorAt(0.45, QColor(45,  105, 230))
        iris_grad.setColorAt(1.00, QColor(20,  60,  180))
        p.setBrush(QBrush(iris_grad))
        p.setPen(QPen(QColor(100, 170, 255, 170), 1.4))
        p.drawRoundedRect(eye_rect, radius, radius)

        # ── Pupil (dark vertical bar inside the iris) ─────────────────────────
        if params.open_ratio > 0.25:
            pupil_w = eye_rect.width()  * 0.32
            pupil_h = eye_rect.height() * 0.56
            pupil_rect = QRectF(
                eye_rect.x() + (eye_rect.width()  - pupil_w) * 0.5,
                eye_rect.y() + (eye_rect.height() - pupil_h) * 0.5,
                pupil_w,
                pupil_h,
            )
            p.setBrush(QBrush(QColor(10, 12, 30, 220)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(
                pupil_rect,
                pupil_w * 0.4,
                pupil_w * 0.4,
            )

        # ── Specular highlight ────────────────────────────────────────────────
        if params.open_ratio > 0.30:
            hl_w = eye_rect.width()  * 0.26
            hl_h = eye_rect.height() * 0.28
            p.setBrush(QBrush(QColor(255, 255, 255, 185)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(
                eye_rect.x() + eye_rect.width()  * 0.15,
                eye_rect.y() + eye_rect.height() * 0.12,
                hl_w,
                hl_h,
            ))

    # ─────────────────────────────────────────────────────────────────────────
    # 5e.  Eye: ARC / HAPPY  (^-^)
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_eye_happy(
        self,
        p: QPainter,
        rect: QRectF,
        is_left: bool,
    ) -> None:
        """
        Draws a warm upward-arc (crescent) eye for the HAPPY state.
        The shape is built from a cubic Bézier path that forms a
        half-moon closed at the bottom with a straight horizontal line.
        """
        cx  = rect.center().x()
        cy  = rect.center().y() + rect.height() * 0.08   # slightly below centre
        rx  = rect.width()  * 0.50
        ry  = rect.height() * 0.46

        # The crescent: open arc on top
        path = QPainterPath()
        path.moveTo(cx - rx, cy)
        path.cubicTo(
            cx - rx, cy - ry * 1.35,   # control 1 — pull up-left
            cx + rx, cy - ry * 1.35,   # control 2 — pull up-right
            cx + rx, cy,               # end point
        )
        # Flat base line to close the shape
        path.lineTo(cx - rx, cy)
        path.closeSubpath()

        # ── Inner glow ────────────────────────────────────────────────────────
        for i in range(4, 0, -1):
            glow_path = QPainterPath(path)
            # We use the painter clip trick: scale transform to "inflate" slightly
            p.save()
            scale_f = 1.0 + i * 0.03
            p.translate(cx, cy)
            p.scale(scale_f, scale_f)
            p.translate(-cx, -cy)
            p.setBrush(QBrush(QColor(255, 180, 40, 10 * i)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPath(path)
            p.restore()

        # ── Warm golden gradient fill ─────────────────────────────────────────
        arc_grad = QLinearGradient(
            QPointF(cx, cy - ry),
            QPointF(cx, cy),
        )
        arc_grad.setColorAt(0.0, QColor(255, 215, 70))
        arc_grad.setColorAt(0.6, QColor(255, 165, 30))
        arc_grad.setColorAt(1.0, QColor(240, 120, 10))
        p.setBrush(QBrush(arc_grad))
        p.setPen(QPen(QColor(255, 200, 80, 200), 1.8))
        p.drawPath(path)

        # ── Tiny specular on the arc ──────────────────────────────────────────
        hl_x = cx - rx * 0.35
        hl_y = cy - ry * 0.80
        p.setBrush(QBrush(QColor(255, 255, 220, 160)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(hl_x, hl_y, rx * 0.28, ry * 0.22))

    # ─────────────────────────────────────────────────────────────────────────
    # 5f.  Eye: CIRCLE  (SCARED)
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_eye_circle(
        self,
        p: QPainter,
        rect: QRectF,
        params: EyeParams,
    ) -> None:
        """
        Draws a small, wide, glossy circle eye for the SCARED state.
        Includes: sclera (white), iris ring, dilated pupil, specular dot.
        """
        shrink = 0.52   # fraction of bounding box radius to use
        cx     = rect.center().x()
        cy     = rect.center().y()
        r      = min(rect.width(), rect.height()) * shrink * 0.5

        sclera_rect = QRectF(cx - r, cy - r, r * 2, r * 2)

        # ── Outer glow ────────────────────────────────────────────────────────
        for i in range(5, 0, -1):
            expand = i * 1.8
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(255, 60, 60, 8 * i)))
            p.drawEllipse(sclera_rect.adjusted(-expand, -expand, expand, expand))

        # ── Sclera (white of the eye) ─────────────────────────────────────────
        sclera_grad = QRadialGradient(cx, cy - r * 0.3, r * 1.1)
        sclera_grad.setColorAt(0.0, QColor(240, 248, 255, 230))
        sclera_grad.setColorAt(1.0, QColor(200, 220, 245, 200))
        p.setBrush(QBrush(sclera_grad))
        p.setPen(QPen(QColor(180, 200, 240, 140), 1.2))
        p.drawEllipse(sclera_rect)

        # ── Iris ring ─────────────────────────────────────────────────────────
        ir = r * 0.74
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(50, 90, 230, 150), 1.5))
        p.drawEllipse(QRectF(cx - ir, cy - ir, ir * 2, ir * 2))

        # ── Dilated pupil ─────────────────────────────────────────────────────
        pr = r * 0.44 * params.pupil_scale
        pupil_grad = QRadialGradient(cx - pr * 0.15, cy - pr * 0.15, pr * 1.2)
        pupil_grad.setColorAt(0.0, QColor(35, 38, 55))
        pupil_grad.setColorAt(1.0, QColor(8,  10, 20))
        p.setBrush(QBrush(pupil_grad))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(cx - pr, cy - pr, pr * 2, pr * 2))

        # ── Specular highlight ────────────────────────────────────────────────
        hl_r = pr * 0.38
        p.setBrush(QBrush(QColor(255, 255, 255, 210)))
        p.drawEllipse(QRectF(cx - pr * 0.45, cy - pr * 0.55, hl_r * 2, hl_r * 2))

        # ── Tiny secondary highlight (adds realism) ───────────────────────────
        hl2_r = hl_r * 0.45
        p.setBrush(QBrush(QColor(200, 220, 255, 130)))
        p.drawEllipse(QRectF(cx + pr * 0.20, cy + pr * 0.20, hl2_r * 2, hl2_r * 2))

    # ─────────────────────────────────────────────────────────────────────────
    # 5g.  Cheek blush  (HAPPY state only)
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_blush(
        self,
        p: QPainter,
        left_rect: QRectF,
        right_rect: QRectF,
        alpha: int = 70,
    ) -> None:
        """Soft elliptical blush circles that appear below the happy arc eyes."""
        alpha = max(0, min(255, alpha))
        blush_w  = 34.0
        blush_h  = 12.0
        offset_y = 10.0

        for rect in (left_rect, right_rect):
            cx  = rect.center().x()
            bx  = cx - blush_w / 2
            by  = rect.bottom() + offset_y

            blush_grad = QRadialGradient(cx, by + blush_h / 2, blush_w * 0.6)
            blush_grad.setColorAt(0.0, QColor(255, 100, 110, alpha))
            blush_grad.setColorAt(1.0, QColor(255, 100, 110, 0))
            p.setBrush(QBrush(blush_grad))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QRectF(bx, by, blush_w, blush_h))

    # ─────────────────────────────────────────────────────────────────────────
    # 5h.  Digital clock
    # ─────────────────────────────────────────────────────────────────────────

    def _paint_clock(self, p: QPainter, w: int, h: int) -> None:
        """
        Renders an HH:MM digital clock in the lower section of the face.

        Features:
          • Monospace font for stable character widths (no jumping layout)
          • Pulsing separator colon — fades in/out on the second boundary
          • Layered glow for a soft LED aesthetic
        """
        now      = QTime.currentTime()
        hour_min = now.toString("hh:mm")
        second   = now.second()
        msec     = now.msec()

        # ── Font ──────────────────────────────────────────────────────────────
        font = QFont("Courier New")
        font.setPixelSize(22)
        font.setWeight(QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.0)
        p.setFont(font)

        # Y-position of the clock baseline
        clock_y = int(h * 0.765)
        clock_rect_full = QRectF(0, clock_y - 24, w, 34)

        # ── Colon pulse (sinusoidal, period = 1 second) ───────────────────────
        # Blends from dim (alpha 70) to bright (alpha 230) twice per second
        pulse_t     = (second + msec / 1000.0) % 1.0   # [0, 1)
        colon_alpha = int(70 + 160 * (0.5 + 0.5 * math.sin(pulse_t * 2 * math.pi)))

        # ── Glow layers (draw text multiple times with decreasing alpha) ───────
        glow_layers = [
            (4, QColor(60,  130, 255, 18)),
            (2, QColor(80,  155, 255, 40)),
            (1, QColor(100, 170, 255, 70)),
        ]
        for blur, color in glow_layers:
            p.setPen(QPen(color))
            for dx in (-blur, 0, blur):
                for dy in (-blur, 0, blur):
                    shifted = clock_rect_full.adjusted(dx, dy, dx, dy)
                    p.drawText(shifted, Qt.AlignmentFlag.AlignHCenter, hour_min)

        # ── Main clock text ────────────────────────────────────────────────────
        p.setPen(QPen(QColor(170, 210, 255, 215)))
        p.drawText(clock_rect_full, Qt.AlignmentFlag.AlignHCenter, hour_min)

        # ── Re-draw just the colon with pulsing alpha ─────────────────────────
        # Strategy: draw a rectangle that covers only the colon area with the
        # background colour, then re-draw the colon at the pulsed alpha.
        # More robust approach: draw "hh" + pulsed ":" + "mm" separately.
        fm_w      = p.fontMetrics().horizontalAdvance(hour_min)
        left_pad  = (w - fm_w) / 2
        hh_w      = p.fontMetrics().horizontalAdvance("00")
        colon_w   = p.fontMetrics().horizontalAdvance(":")

        colon_x   = left_pad + hh_w
        colon_rect = QRectF(colon_x, clock_y - 24, colon_w + 1, 34)

        # Erase the static colon with a near-background fill
        p.setBrush(QBrush(QColor(14, 17, 28, 230)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRect(colon_rect)

        # Re-draw pulsed colon
        p.setFont(font)
        p.setPen(QPen(QColor(170, 210, 255, colon_alpha)))
        p.drawText(colon_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, ":")

    # ─────────────────────────────────────────────────────────────────────────
    # 5i.  Mouse events (drag-to-move + dev double-click)
    # ─────────────────────────────────────────────────────────────────────────

    def mousePressEvent(self, event) -> None:  # noqa: N802
        """Begin dragging the window."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_active = True
            # Offset from window origin to click position (global coords)
            self._drag_offset = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        """Move the window while the left button is held."""
        if self._drag_active and (event.buttons() & Qt.MouseButton.LeftButton):
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            # Keep the base position in sync so jitter is relative to new home
            if self._state != VoltState.SCARED:
                self._base_pos = new_pos
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        """End the drag gesture."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_active = False
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        """
        Developer helper: double-click the overlay to cycle through states.
        Remove or guard this in production builds if desired.
        """
        if event.button() == Qt.MouseButton.LeftButton:
            order = [VoltState.IDLE, VoltState.HAPPY,
                     VoltState.GREETING, VoltState.SCARED]
            idx   = order.index(self._state)
            next_ = order[(idx + 1) % len(order)]
            self.change_state(next_.name)
            event.accept()


# ─────────────────────────────────────────────────────────────────────────────
# 6.  ENTRY POINT (standalone demo / development)
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Standalone demo loop.
    Cycles through all four states every 3.5 seconds so you can verify
    every animation path without needing a host application.

    Integration example for a host application
    ───────────────────────────────────────────
        from ui_manager import VoltFace
        volt = VoltFace()
        volt.show()

        # From any thread, any time:
        volt.change_state("HAPPY")
        volt.change_state("SCARED")
        volt.change_state("IDLE")
    """
    app  = QApplication(sys.argv)
    volt = VoltFace()
    volt.show()

    # Demo state sequence
    demo_cycle = ["IDLE", "HAPPY", "GREETING", "SCARED"]
    demo_index = [0]   # mutable container for closure capture

    def advance_demo() -> None:
        demo_index[0] = (demo_index[0] + 1) % len(demo_cycle)
        volt.change_state(demo_cycle[demo_index[0]])
        print(f"[Volt Demo] → {demo_cycle[demo_index[0]]}")

    demo_timer = QTimer()
    demo_timer.setInterval(3_500)
    demo_timer.timeout.connect(advance_demo)
    demo_timer.start()

    print("Volt is running.  Double-click the overlay to cycle states manually.")
    print("Press Ctrl+C in the terminal to quit.\n")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
