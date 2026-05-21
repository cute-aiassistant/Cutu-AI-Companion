"""
gesture_engine.py  ─  Volt AI Desktop Companion
================================================
Author  : AI & Computer Vision Expert
Stack   : Python 3.11+ | OpenCV | MediaPipe | PyQt6
Purpose : Asynchronous hand-gesture recognition that runs entirely on a
          background QThread and emits typed PyQt signals to the UI layer.

Gesture → Signal mapping
─────────────────────────
  Thumbs Up  →  'happy'
  Wave       →  'greeting'
  Gun        →  'scared'
  (none)     →  'idle'

Threading model
───────────────
  GestureWorker(QThread)
    └── run()  ← camera loop at TARGET_FPS (15-20 fps)
        └── FrameProcessor  ← pure-Python CV/ML class, no Qt dependency
            └── GestureClassifier  ← stateless geometric rules
            └── WaveTracker        ← stateful horizontal-motion tracker

Resource teardown
─────────────────
  Call worker.stop() → sets _running=False → loop exits naturally →
  cv2.VideoCapture.release() + mp hands context closed → thread finishes.
  Never call terminate() — that would leak the camera handle.
"""

from __future__ import annotations

import time
import collections
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Deque, Final, NamedTuple, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(name)s – %(message)s",
)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DOMAIN TYPES
# ─────────────────────────────────────────────────────────────────────────────

class GestureLabel(str, Enum):
    """
    The four mood strings that VoltFace understands.
    Inheriting from `str` lets us emit the value directly via PyQt signals
    without an extra `.value` call.
    """
    HAPPY    = "happy"
    GREETING = "greeting"
    SCARED   = "scared"
    IDLE     = "idle"


class Landmark(NamedTuple):
    """Normalised [0, 1] landmark coordinates from MediaPipe."""
    x: float
    y: float
    z: float


# MediaPipe hand-landmark indices (constant for all hand models)
# Reference: https://developers.google.com/mediapipe/solutions/vision/hand_landmarker
class LM:
    """Landmark index constants — improves readability vs bare integers."""
    WRIST         : Final[int] = 0

    THUMB_CMC     : Final[int] = 1
    THUMB_MCP     : Final[int] = 2
    THUMB_IP      : Final[int] = 3
    THUMB_TIP     : Final[int] = 4

    INDEX_MCP     : Final[int] = 5
    INDEX_PIP     : Final[int] = 6
    INDEX_DIP     : Final[int] = 7
    INDEX_TIP     : Final[int] = 8

    MIDDLE_MCP    : Final[int] = 9
    MIDDLE_PIP    : Final[int] = 10
    MIDDLE_DIP    : Final[int] = 11
    MIDDLE_TIP    : Final[int] = 12

    RING_MCP      : Final[int] = 13
    RING_PIP      : Final[int] = 14
    RING_DIP      : Final[int] = 15
    RING_TIP      : Final[int] = 16

    PINKY_MCP     : Final[int] = 17
    PINKY_PIP     : Final[int] = 18
    PINKY_DIP     : Final[int] = 19
    PINKY_TIP     : Final[int] = 20


@dataclass(frozen=True)
class HandState:
    """
    All pre-computed boolean flags for one detected hand.
    Built once per frame inside `FrameProcessor` and consumed by
    `GestureClassifier` — avoids repeating the geometry calculations.
    """
    landmarks      : tuple[Landmark, ...]  # 21 normalised landmarks

    # ── Per-finger extension flags ────────────────────────────────────────────
    thumb_up       : bool   # Thumb tip is significantly above its IP joint
    thumb_sideways : bool   # Thumb tip is significantly left/right of its IP
    index_up       : bool   # Index tip above its PIP joint
    middle_up      : bool   # Middle tip above its PIP joint
    ring_up        : bool   # Ring tip above its PIP joint
    pinky_up       : bool   # Pinky tip above its PIP joint

    # ── Derived composites ────────────────────────────────────────────────────
    all_fingers_open  : bool   # thumb_up AND all four fingers up
    four_fingers_open : bool   # index + middle + ring + pinky all up (thumb irrelevant)
    fingers_closed    : bool   # all four fingers curled (tips below their PIPs)

    # ── Palm centre x-coordinate ─────────────────────────────────────────────
    palm_x : float   # normalised [0, 1] — used by WaveTracker


# ─────────────────────────────────────────────────────────────────────────────
# 2.  WAVE TRACKER  (stateful horizontal-motion detector)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class WaveTracker:
    """
    Detects a horizontal waving motion across recent frames.

    Algorithm
    ─────────
    • Maintain a sliding window of the palm's normalised x-position.
    • Compute the peak-to-peak (max − min) range over that window.
    • If the range exceeds `HORIZONTAL_RANGE_THRESHOLD` the hand is waving.
    • The hand must also be open (`all_fingers_open`) to avoid false positives
      from someone just moving a fist across the frame.

    Window size is expressed in frames.  At 15 fps and a 20-frame window the
    tracker looks ~1.33 seconds back — long enough to catch a real wave.
    """

    WINDOW_FRAMES              : Final[int]   = 20
    HORIZONTAL_RANGE_THRESHOLD : Final[float] = 0.18   # ~18 % of frame width

    _positions: Deque[float] = field(
        default_factory=lambda: collections.deque(maxlen=20)
    )

    def update(self, palm_x: float, hand_open: bool) -> bool:
        """
        Push the latest palm x-position and decide whether a wave is occurring.

        Args:
            palm_x:    Normalised [0, 1] x-coordinate of the palm centre.
            hand_open: True only when all 5 fingers are extended.

        Returns:
            True  → wave gesture is currently active.
            False → no wave detected.
        """
        if hand_open:
            self._positions.append(palm_x)
        else:
            # A closed hand mid-motion resets the wave buffer to avoid
            # accidentally latching onto a previous trajectory.
            self._positions.clear()
            return False

        if len(self._positions) < 6:
            # Need at least 6 frames of open-hand data before deciding.
            return False

        x_range: float = float(np.ptp(self._positions))   # peak-to-peak
        return x_range >= self.HORIZONTAL_RANGE_THRESHOLD

    def reset(self) -> None:
        """Clear all position history (called on teardown)."""
        self._positions.clear()


# ─────────────────────────────────────────────────────────────────────────────
# 3.  GESTURE CLASSIFIER  (stateless geometric rules)
# ─────────────────────────────────────────────────────────────────────────────

class GestureClassifier:
    """
    Pure-function gesture recognition.  Takes a `HandState` (pre-computed
    geometric flags) and returns a `GestureLabel`.

    Design rationale
    ────────────────
    Keeping classifier logic separate from the tracker means we can unit-test
    it against synthetic HandState fixtures without needing a camera.

    Priority order (most-specific wins):
        1. Wave (requires motion history → evaluated externally)
        2. Thumbs-Up
        3. Gun
        4. Idle (catch-all)
    """

    # ── Thresholds ────────────────────────────────────────────────────────────
    # How far above its IP joint the thumb tip must be to count as "up"
    # (fraction of the full hand bounding-box height).
    THUMB_UP_Y_MARGIN   : Final[float] = 0.04

    # For the gun gesture: how far the index PIP must be above the wrist y
    INDEX_FORWARD_MARGIN: Final[float] = 0.02

    @staticmethod
    def is_thumbs_up(hand: HandState) -> bool:
        """
        Thumbs-Up rule set:
          • Thumb tip is above its IP joint (in image-space, lower y = higher).
          • All four fingers are curled (tips below their PIP joints).
          • The thumb tip must be above the wrist — prevents a sideways thumb
            from triggering when the hand is oriented horizontally.
        """
        lm = hand.landmarks
        thumb_clearly_up: bool = (
            lm[LM.THUMB_TIP].y
            < lm[LM.THUMB_IP].y - GestureClassifier.THUMB_UP_Y_MARGIN
        )
        thumb_above_wrist: bool = lm[LM.THUMB_TIP].y < lm[LM.WRIST].y

        return thumb_clearly_up and thumb_above_wrist and hand.fingers_closed

    @staticmethod
    def is_gun(hand: HandState) -> bool:
        """
        Gun-finger rule set:
          • Index finger extended upward (tip above PIP).
          • Thumb extended (either upward or sideways — both orientations valid).
          • Middle, ring, and pinky fully curled.

        The "thumb extended" guard avoids triggering on a simple pointing-up
        index finger (which would be ambiguous with a different gesture).
        """
        lm = hand.landmarks

        index_extended: bool = hand.index_up
        thumb_extended: bool = hand.thumb_up or hand.thumb_sideways

        middle_curled: bool = not hand.middle_up
        ring_curled:   bool = not hand.ring_up
        pinky_curled:  bool = not hand.pinky_up

        # Extra guard: index tip should be noticeably above the wrist
        index_prominent: bool = (
            lm[LM.INDEX_TIP].y
            < lm[LM.WRIST].y - GestureClassifier.INDEX_FORWARD_MARGIN
        )

        return (
            index_extended
            and thumb_extended
            and middle_curled
            and ring_curled
            and pinky_curled
            and index_prominent
        )

    @classmethod
    def classify(
        cls,
        hand: HandState,
        wave_active: bool,
    ) -> GestureLabel:
        """
        Top-level classifier.  Evaluates gestures in priority order.

        Args:
            hand:        Pre-computed flags for the current frame's hand.
            wave_active: Result from WaveTracker.update() for this frame.

        Returns:
            The highest-priority matching GestureLabel.
        """
        # Wave has highest priority — it is the most visually unambiguous.
        if wave_active and hand.all_fingers_open:
            return GestureLabel.GREETING

        if cls.is_thumbs_up(hand):
            return GestureLabel.HAPPY

        if cls.is_gun(hand):
            return GestureLabel.SCARED

        return GestureLabel.IDLE


# ─────────────────────────────────────────────────────────────────────────────
# 4.  HAND STATE BUILDER  (geometry helpers)
# ─────────────────────────────────────────────────────────────────────────────

class HandStateBuilder:
    """
    Converts a raw MediaPipe landmark list into a `HandState` dataclass.

    All geometry is expressed in normalised image coordinates [0, 1].
    In MediaPipe's coordinate system:
        • x increases left → right
        • y increases top  → bottom  (i.e. lower y = visually higher)
        • z is depth (not used in our 2-D gestures)

    Extension is tested at the PIP (proximal inter-phalangeal) joint — not
    the MCP — because PIP flexion is the primary signal for a "curled" finger.
    Using MCP gives too many false negatives when the hand is tilted.
    """

    # Minimum y-delta (tip.y < PIP.y - MARGIN) to call a finger "extended".
    # Expressed as a fraction of normalised image height.
    FINGER_EXTEND_MARGIN: Final[float] = 0.025

    # For the thumb, we test both vertical and horizontal extension.
    THUMB_EXTEND_MARGIN: Final[float] = 0.03

    @classmethod
    def build(
        cls,
        raw_landmarks: Sequence,   # mediapipe NormalizedLandmarkList iterable
    ) -> HandState:
        """
        Convert a MediaPipe landmark object into our typed HandState.

        Args:
            raw_landmarks: The `.landmark` attribute of a MediaPipe
                           `NormalizedLandmarkList` proto.

        Returns:
            A fully populated, immutable `HandState`.
        """
        # Materialise into our own Landmark NamedTuples for clean access.
        lm: tuple[Landmark, ...] = tuple(
            Landmark(x=p.x, y=p.y, z=p.z) for p in raw_landmarks
        )

        m = cls.FINGER_EXTEND_MARGIN
        t = cls.THUMB_EXTEND_MARGIN

        # ── Finger extension flags ─────────────────────────────────────────────
        # Convention: tip.y < pip.y  →  finger points upward  →  extended.
        thumb_up: bool = lm[LM.THUMB_TIP].y < lm[LM.THUMB_IP].y - t

        # Thumb sideways: tip further from wrist horizontally than its MCP
        # Works for both left and right hands because we take the absolute delta.
        thumb_sideways: bool = (
            abs(lm[LM.THUMB_TIP].x - lm[LM.WRIST].x)
            > abs(lm[LM.THUMB_MCP].x - lm[LM.WRIST].x) + t
        )

        index_up:  bool = lm[LM.INDEX_TIP].y  < lm[LM.INDEX_PIP].y  - m
        middle_up: bool = lm[LM.MIDDLE_TIP].y < lm[LM.MIDDLE_PIP].y - m
        ring_up:   bool = lm[LM.RING_TIP].y   < lm[LM.RING_PIP].y   - m
        pinky_up:  bool = lm[LM.PINKY_TIP].y  < lm[LM.PINKY_PIP].y  - m

        four_fingers_open: bool = index_up and middle_up and ring_up and pinky_up
        all_fingers_open:  bool = four_fingers_open and (thumb_up or thumb_sideways)
        fingers_closed:    bool = not (index_up or middle_up or ring_up or pinky_up)

        # ── Palm centre x (average of palm-base landmarks) ────────────────────
        palm_indices = (
            LM.WRIST,
            LM.INDEX_MCP, LM.MIDDLE_MCP, LM.RING_MCP, LM.PINKY_MCP,
        )
        palm_x: float = float(
            np.mean([lm[i].x for i in palm_indices])
        )

        return HandState(
            landmarks        = lm,
            thumb_up         = thumb_up,
            thumb_sideways   = thumb_sideways,
            index_up         = index_up,
            middle_up        = middle_up,
            ring_up          = ring_up,
            pinky_up         = pinky_up,
            all_fingers_open = all_fingers_open,
            four_fingers_open= four_fingers_open,
            fingers_closed   = fingers_closed,
            palm_x           = palm_x,
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5.  FRAME PROCESSOR  (orchestrates CV/ML pipeline, no Qt dependency)
# ─────────────────────────────────────────────────────────────────────────────

class FrameProcessor:
    """
    Self-contained MediaPipe pipeline.  Not a QThread — purely imperative.

    Owns:
      • mediapipe.solutions.hands.Hands instance
      • WaveTracker instance
      • GestureClassifier (stateless, used as a namespace)
      • HandStateBuilder  (stateless, used as a namespace)

    Called once per frame by `GestureWorker.run()`.  Returns the detected
    `GestureLabel` (or None if no hand is visible).
    """

    def __init__(
        self,
        max_num_hands:          int   = 1,
        min_detection_confidence: float = 0.70,
        min_tracking_confidence:  float = 0.60,
    ) -> None:
        """
        Initialise MediaPipe Hands.

        Args:
            max_num_hands:             Max hands to detect simultaneously.
                                       1 minimises CPU for a companion app.
            min_detection_confidence:  Confidence threshold for initial detection.
            min_tracking_confidence:   Confidence threshold for frame-to-frame
                                       landmark tracking (cheaper than detection).
        """
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode         = False,   # Video mode: use tracking
            max_num_hands             = max_num_hands,
            min_detection_confidence  = min_detection_confidence,
            min_tracking_confidence   = min_tracking_confidence,
            model_complexity          = 0,       # 0 = Lite (faster), 1 = Full
        )
        self._wave_tracker  = WaveTracker()
        self._classifier    = GestureClassifier()
        self._state_builder = HandStateBuilder()

        logger.info("FrameProcessor initialised (MediaPipe Hands Lite model).")

    def process(self, bgr_frame: np.ndarray) -> GestureLabel:
        """
        Run the full gesture-recognition pipeline on one BGR frame.

        Args:
            bgr_frame: Raw OpenCV BGR frame from cv2.VideoCapture.read().

        Returns:
            The detected GestureLabel for this frame.
            Returns `GestureLabel.IDLE` when no hand is visible.
        """
        # MediaPipe expects RGB; flip horizontally so it acts like a mirror.
        rgb: np.ndarray = cv2.cvtColor(
            cv2.flip(bgr_frame, 1), cv2.COLOR_BGR2RGB
        )

        # Mark non-writeable to pass by reference — avoids an internal copy.
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_hand_landmarks:
            # No hand visible — propagate the "no hand" state to the tracker
            # so it can gracefully reset if needed.
            self._wave_tracker.update(0.5, hand_open=False)
            return GestureLabel.IDLE

        # Take only the first detected hand (max_num_hands=1 ensures this).
        raw_landmarks = results.multi_hand_landmarks[0].landmark

        # Build the typed HandState from raw MediaPipe landmarks.
        hand_state: HandState = HandStateBuilder.build(raw_landmarks)

        # Update the wave tracker with this frame's palm position.
        wave_active: bool = self._wave_tracker.update(
            palm_x    = hand_state.palm_x,
            hand_open = hand_state.all_fingers_open,
        )

        # Run the stateless classifier.
        label: GestureLabel = GestureClassifier.classify(
            hand       = hand_state,
            wave_active = wave_active,
        )

        return label

    def close(self) -> None:
        """Release MediaPipe resources and reset the wave tracker."""
        self._wave_tracker.reset()
        self._hands.close()
        logger.info("FrameProcessor closed cleanly.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  GESTURE DEBOUNCER  (prevents signal spam on jitter)
# ─────────────────────────────────────────────────────────────────────────────

class GestureDebouncer:
    """
    Suppresses transient label flickers by requiring a gesture to be
    consistently detected for N consecutive frames before it is emitted.

    This prevents the signal from chattering when the classifier oscillates
    between two labels (e.g. IDLE ↔ THUMBS_UP) on an ambiguous hand pose.

    Example
    ───────
    With CONFIRM_FRAMES = 4 at 15 fps, the user must hold the gesture steady
    for ~267 ms before it fires — imperceptible to humans, effective against
    jitter.
    """

    CONFIRM_FRAMES: Final[int] = 4    # Consecutive matching frames required

    def __init__(self) -> None:
        self._candidate:  GestureLabel = GestureLabel.IDLE
        self._run_count:  int          = 0
        self._confirmed:  GestureLabel = GestureLabel.IDLE

    def update(self, label: GestureLabel) -> Optional[GestureLabel]:
        """
        Feed the latest raw label.  Returns the confirmed label only when
        it changes (edge-triggered), otherwise returns None.

        Args:
            label: Raw label from GestureClassifier for this frame.

        Returns:
            The newly confirmed GestureLabel on a rising edge, else None.
        """
        if label == self._candidate:
            self._run_count += 1
        else:
            # Label changed — restart the run counter.
            self._candidate = label
            self._run_count  = 1

        if self._run_count >= self.CONFIRM_FRAMES:
            if self._candidate != self._confirmed:
                # State transition: emit once.
                self._confirmed = self._candidate
                return self._confirmed

        return None


# ─────────────────────────────────────────────────────────────────────────────
# 7.  GESTURE WORKER  (QThread — the only Qt class in this file)
# ─────────────────────────────────────────────────────────────────────────────

class GestureWorker(QThread):
    """
    Background thread that owns the camera loop and gesture pipeline.

    Usage
    ─────
        worker = GestureWorker(camera_index=0)
        worker.gesture_detected.connect(volt_face.change_state)
        worker.start()

        # Later, on application quit:
        worker.stop()
        worker.wait()   # Block until the thread has finished cleanly.

    Signal
    ──────
        gesture_detected(str): Emitted when a confirmed gesture transition
        occurs.  The string is one of: 'happy', 'greeting', 'scared', 'idle'.

    Thread Safety
    ─────────────
        `stop()` is the ONLY method intended to be called from the main thread
        after `start()`.  All other state is owned exclusively by the worker
        thread and must not be accessed externally.
    """

    # ── Public PyQt signal ────────────────────────────────────────────────────
    gesture_detected: pyqtSignal = pyqtSignal(str)

    # ── Framerate control ─────────────────────────────────────────────────────
    TARGET_FPS   : Final[int]   = 15        # Frames per second to process
    FRAME_BUDGET : Final[float] = 1.0 / 15  # Seconds per frame budget

    def __init__(
        self,
        camera_index: int = 0,
        parent=None,
    ) -> None:
        """
        Args:
            camera_index: OpenCV device index (0 = default/first webcam).
            parent:       Optional QObject parent (usually None for workers).
        """
        super().__init__(parent)
        self._camera_index: int  = camera_index
        self._running:      bool = False   # Volatile flag for graceful stop

        # These are created inside run() on the worker thread — not here.
        self._cap:       Optional[cv2.VideoCapture] = None
        self._processor: Optional[FrameProcessor]   = None
        self._debouncer: Optional[GestureDebouncer] = None

    # ─────────────────────────────────────────────────────────────────────────
    # 7a.  Thread entry point
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        QThread entry point.  Runs entirely on the worker thread.

        Lifecycle:
          1. Open camera  →  error-emit + return if unavailable.
          2. Configure capture resolution/FPS.
          3. Create FrameProcessor + GestureDebouncer.
          4. Main loop — throttled to TARGET_FPS.
          5. Release all resources in `finally` (guaranteed even on exception).
        """
        self._running = True
        logger.info(
            f"GestureWorker starting — camera {self._camera_index}, "
            f"target {self.TARGET_FPS} fps."
        )

        # ── Step 1: Open camera ───────────────────────────────────────────────
        self._cap = cv2.VideoCapture(self._camera_index)

        if not self._cap.isOpened():
            logger.error(
                f"Camera index {self._camera_index} could not be opened. "
                "Check permissions or try a different index."
            )
            self.gesture_detected.emit(GestureLabel.IDLE.value)
            self._running = False
            return

        # ── Step 2: Configure capture ─────────────────────────────────────────
        # Lower resolution reduces decode time significantly on mid-range CPUs.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # Request 30 fps from the driver; we throttle ourselves to TARGET_FPS.
        # Asking for 15 fps directly can cause some cameras to behave oddly.
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        # ── Step 3: Initialise pipeline objects ───────────────────────────────
        self._processor = FrameProcessor(
            max_num_hands             = 1,
            min_detection_confidence  = 0.72,
            min_tracking_confidence   = 0.62,
        )
        self._debouncer = GestureDebouncer()

        try:
            self._camera_loop()
        except Exception as exc:   # noqa: BLE001
            # Log unexpected exceptions but do NOT re-raise — we must still
            # reach `finally` to release the camera.
            logger.exception(f"Unhandled exception in camera loop: {exc}")
        finally:
            self._teardown()

    # ─────────────────────────────────────────────────────────────────────────
    # 7b.  Main camera loop
    # ─────────────────────────────────────────────────────────────────────────

    def _camera_loop(self) -> None:
        """
        Reads frames from the webcam at TARGET_FPS and feeds them through
        the gesture pipeline.

        Throttling strategy
        ───────────────────
        Record the wall-clock time before processing.  After processing,
        sleep for max(0, FRAME_BUDGET − elapsed).  This is simpler than
        a fixed-rate QTimer approach and keeps the thread self-contained.

        On machines faster than the budget the loop idles.  On machines
        slower than the budget (e.g. heavy load) the loop runs as fast as
        possible without sleeping, degrading gracefully.
        """
        assert self._cap is not None
        assert self._processor is not None
        assert self._debouncer is not None

        consecutive_failures: int = 0
        MAX_CONSECUTIVE_FAILURES: Final[int] = 10   # Give up after this many

        while self._running:
            frame_start: float = time.perf_counter()

            # ── Read frame ────────────────────────────────────────────────────
            ok: bool
            frame: np.ndarray
            ok, frame = self._cap.read()

            if not ok or frame is None:
                consecutive_failures += 1
                logger.warning(
                    f"Frame read failed ({consecutive_failures}/"
                    f"{MAX_CONSECUTIVE_FAILURES})."
                )
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    logger.error("Camera feed lost — stopping worker.")
                    break
                # Brief pause before retrying so we don't spin-lock the CPU.
                time.sleep(0.05)
                continue

            consecutive_failures = 0   # Reset on successful read

            # ── Process frame ─────────────────────────────────────────────────
            raw_label: GestureLabel = self._processor.process(frame)

            # ── Debounce & emit ───────────────────────────────────────────────
            confirmed: Optional[GestureLabel] = self._debouncer.update(raw_label)
            if confirmed is not None:
                logger.debug(f"Gesture confirmed: {confirmed.value}")
                # `gesture_detected` is a queued connection to the GUI thread.
                self.gesture_detected.emit(confirmed.value)

            # ── Frame-rate throttle ───────────────────────────────────────────
            elapsed: float = time.perf_counter() - frame_start
            sleep_time: float = self.FRAME_BUDGET - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    # ─────────────────────────────────────────────────────────────────────────
    # 7c.  Resource teardown
    # ─────────────────────────────────────────────────────────────────────────

    def _teardown(self) -> None:
        """
        Release all camera and ML resources.
        Always called in a `finally` block — guaranteed execution.

        Order matters:
          1. Release VideoCapture first (frees OS camera handle).
          2. Close FrameProcessor (closes MediaPipe Hands context).
        """
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("cv2.VideoCapture released.")

        if self._processor is not None:
            self._processor.close()
            self._processor = None

        self._running = False
        logger.info("GestureWorker teardown complete.")

    # ─────────────────────────────────────────────────────────────────────────
    # 7d.  Public control methods (call from the main/UI thread)
    # ─────────────────────────────────────────────────────────────────────────

    def stop(self) -> None:
        """
        Signal the camera loop to exit gracefully.

        This sets the `_running` flag to False.  The loop will finish
        processing its current frame (≤ 1/TARGET_FPS seconds) and then
        call `_teardown()` before the thread exits.

        Best practice: call `worker.stop()` followed by `worker.wait()`
        to ensure the thread has fully stopped before the application quits.
        """
        logger.info("GestureWorker.stop() called — requesting graceful shutdown.")
        self._running = False


# ─────────────────────────────────────────────────────────────────────────────
# 8.  STANDALONE DEMO / INTEGRATION TEST
# ─────────────────────────────────────────────────────────────────────────────

def _demo() -> None:
    """
    Minimal integration test.  Run directly:
        python gesture_engine.py

    Prints gesture events to stdout for 30 seconds, then exits cleanly.
    No VoltFace UI is required — just a webcam.
    """
    import sys
    from PyQt6.QtCore import QCoreApplication, QTimer

    app = QCoreApplication(sys.argv)

    worker = GestureWorker(camera_index=0)

    def on_gesture(label: str) -> None:
        print(f"[Demo] Gesture → {label!r}")

    worker.gesture_detected.connect(on_gesture)
    worker.start()

    # Auto-stop after 30 seconds for a clean demo exit.
    def shutdown() -> None:
        print("\n[Demo] Stopping worker…")
        worker.stop()
        worker.wait()
        print("[Demo] Worker stopped.  Exiting.")
        app.quit()

    stop_timer = QTimer()
    stop_timer.setSingleShot(True)
    stop_timer.setInterval(30_000)
    stop_timer.timeout.connect(shutdown)
    stop_timer.start()

    print(
        "[Demo] GestureWorker running for 30 s.\n"
        "  Thumbs Up  → 'happy'\n"
        "  Open Wave  → 'greeting'\n"
        "  Gun Finger → 'scared'\n"
        "  (none)     → 'idle'\n"
    )

    sys.exit(app.exec())


if __name__ == "__main__":
    _demo()
