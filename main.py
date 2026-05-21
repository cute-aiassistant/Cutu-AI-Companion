"""
Volt – Main Entry Point
=======================
Bootstraps the Qt application, wires the GestureWorker thread to the
VoltFace UI via thread-safe signals, and handles all startup / shutdown
edge-cases (missing webcam, clean thread teardown).

Architecture
------------
  QApplication
      │
      ├── VoltFace           (main thread – owns all widgets)
      │       └── slot: change_state(name: str)
      │
      └── GestureWorker      (QThread – owns OpenCV + MediaPipe)
              └── signal: gesture_detected(name: str)

The two layers communicate exclusively through Qt's queued signal-slot
mechanism, so no manual mutex or queue is required.
"""

import sys
import logging

from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import Qt

# ---------------------------------------------------------------------------
# Project-local imports
# ---------------------------------------------------------------------------
# FIX 1: VoltFace is the actual class name in ui_manager.py (not UIManager)
from ui_manager import VoltFace
from gesture_engine import GestureWorker

# ---------------------------------------------------------------------------
# Logging – configure once at the top so every module inherits the format.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("volt.main")


# ---------------------------------------------------------------------------
# Camera probe
# ---------------------------------------------------------------------------

def _probe_camera(index: int = 0) -> bool:
    """
    Try to open the default webcam with OpenCV.

    Returns True when a frame can be read successfully, False otherwise.
    Importing cv2 here keeps the top-level import clean and makes the
    fallback path self-contained.
    """
    try:
        import cv2  # noqa: PLC0415
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            log.warning("cv2.VideoCapture(%d) did not open.", index)
            cap.release()
            return False
        ok, _frame = cap.read()
        cap.release()
        if not ok:
            log.warning("VideoCapture(%d) opened but could not read a frame.", index)
            return False
        log.info("Camera %d probe successful.", index)
        return True
    except Exception as exc:  # noqa: BLE001
        log.exception("Unexpected error while probing camera: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Native warning dialog
# ---------------------------------------------------------------------------

def _warn_no_camera() -> None:
    """
    Show a blocking native QMessageBox warning the user that no webcam was
    found and that Volt will fall back to Idle/Clock mode.
    """
    box = QMessageBox()
    box.setWindowTitle("Volt – No Camera Detected")
    box.setIcon(QMessageBox.Icon.Warning)
    box.setText("<b>No webcam found or it is already in use.</b>")
    box.setInformativeText(
        "Volt will run in <i>Idle / Clock</i> mode.\n\n"
        "Gesture control will be unavailable until a camera is connected "
        "and the application is restarted."
    )
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.setDefaultButton(QMessageBox.StandardButton.Ok)
    box.setWindowFlags(box.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
    box.exec()


# ---------------------------------------------------------------------------
# Graceful shutdown helper
# ---------------------------------------------------------------------------

def _shutdown_worker(worker: GestureWorker | None) -> None:
    """
    Signal the background thread to stop, then block (with a timeout) until
    it has actually finished. Called before QApplication.exec() returns.
    """
    if worker is None:
        return
    log.info("Requesting GestureWorker to stop …")
    worker.stop()          # sets the internal _running flag to False
    worker.quit()          # asks the QThread event loop to exit
    finished = worker.wait(msecs=4_000)   # 4-second hard timeout
    if finished:
        log.info("GestureWorker stopped cleanly.")
    else:
        log.warning("GestureWorker did not stop within the timeout – terminating.")
        worker.terminate()
        worker.wait(msecs=1_000)


# ---------------------------------------------------------------------------
# Application bootstrap
# ---------------------------------------------------------------------------

def main() -> int:
    """
    Entry point. Returns the exit code forwarded to the OS.
    """
    # ------------------------------------------------------------------
    # 1. Create the QApplication (must happen before any widget or dialog).
    # ------------------------------------------------------------------
    app = QApplication(sys.argv)
    app.setApplicationName("Volt")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("VoltProject")

    log.info("QApplication initialised.")

    # ------------------------------------------------------------------
    # 2. Instantiate VoltFace (always – even in fallback / clock-only mode).
    #    VoltFace is the actual widget class defined in ui_manager.py.
    # ------------------------------------------------------------------
    volt = VoltFace()

    # ------------------------------------------------------------------
    # 3. Probe the webcam *before* launching the worker thread.
    # ------------------------------------------------------------------
    camera_available = _probe_camera(index=0)
    worker: GestureWorker | None = None

    if not camera_available:
        # ----------------------------------------------------------------
        # 3a. No camera → show a warning, then lock UI into IDLE state.
        #     VoltFace's IDLE state renders the animated face + clock,
        #     so the app is still fully usable without a camera.
        # ----------------------------------------------------------------
        log.warning("No camera available – falling back to Idle/Clock mode.")
        _warn_no_camera()
        # FIX 2 + FIX 3: VoltFace uses change_state(), not enter_idle_mode().
        # "IDLE" is a valid VoltState name as defined in ui_manager.py.
        volt.change_state("IDLE")

    else:
        # ----------------------------------------------------------------
        # 3b. Camera present → spin up the GestureWorker thread.
        # ----------------------------------------------------------------
        try:
            worker = GestureWorker(camera_index=0)

            # Thread-safe connection:
            # GestureWorker emits gesture_detected(str) with values:
            #   'happy' | 'greeting' | 'scared' | 'idle'
            # VoltFace.change_state(str) accepts the same strings
            # (it maps them to VoltState enum values internally).
            # Qt uses QueuedConnection automatically across threads,
            # but we make it explicit here for clarity.
            worker.gesture_detected.connect(
                volt.change_state,
                Qt.ConnectionType.QueuedConnection,
            )
            # NOTE: GestureWorker only exposes gesture_detected — there is
            # no camera_error signal. If the camera is lost mid-session, the
            # worker's consecutive-failure guard (10 frames) will stop the
            # loop and the thread will exit cleanly. Volt simply stays in
            # whatever state it was last in (effectively IDLE after no gestures).

            worker.start()
            log.info("GestureWorker thread started.")

        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to start GestureWorker: %s", exc)
            _warn_no_camera()
            volt.change_state("IDLE")
            worker = None

    # ------------------------------------------------------------------
    # 4. Display the main window.
    # ------------------------------------------------------------------
    volt.show()
    log.info("VoltFace window displayed.")

    # ------------------------------------------------------------------
    # 5. Install a clean-shutdown hook so that closing the window also
    #    terminates the background thread before the process exits.
    # ------------------------------------------------------------------
    app.aboutToQuit.connect(lambda: _shutdown_worker(worker))

    # ------------------------------------------------------------------
    # 6. Enter the Qt event loop.
    # ------------------------------------------------------------------
    exit_code = app.exec()
    log.info("QApplication exited with code %d.", exit_code)
    return exit_code


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
