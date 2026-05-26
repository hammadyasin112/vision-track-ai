"""
video_processor.py — VisionTrack Main Pipeline

Ties together the YOLOv8 detector, the SORT tracker, and all drawing
utilities into a single VideoProcessor class.

Anti-lag improvements:
  - CAP_PROP_BUFFERSIZE = 1  (webcam buffer flush)
  - Dedicated frame-grabber thread always reads latest frame
  - YOLO runs on downscaled frame, boxes scaled back up
  - waitKey(1) kept — display never blocks the capture
"""

import cv2
import numpy as np
import time
import threading

from detector import ObjectDetector
from tracker import Sort
from utils import (
    FPSCounter,
    generate_track_color,
    draw_bounding_box,
    draw_fps,
    draw_object_count,
    draw_track_trail,
    create_output_writer,
)
from config import (
    VIDEO_SOURCE,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TARGET_FPS,
    SORT_MAX_AGE,
    SORT_MIN_HITS,
    SORT_IOU_THRESHOLD,
    SAVE_OUTPUT,
    OUTPUT_PATH,
    STREAM_QUALITY,
)

# ── Resolution for YOLO inference (smaller = faster, boxes scaled back up) ──
INFERENCE_WIDTH  = 640
INFERENCE_HEIGHT = 384


class _FrameGrabber(threading.Thread):
    """
    Background thread that continuously grabs the latest webcam frame.

    Without this, cap.read() blocks until the *next* frame arrives, so
    by the time YOLO finishes processing one frame the buffer has queued
    several more — causing cumulative lag.  This thread always discards
    stale frames and keeps only the most recent one.
    """

    def __init__(self, cap: cv2.VideoCapture):
        super().__init__(daemon=True)
        self.cap   = cap
        self.frame = None
        self.ok    = False
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            with self._lock:
                self.ok    = ret
                self.frame = frame if ret else self.frame
            # Tiny sleep so we don't pin one CPU core at 100 %
            time.sleep(0.001)

    def read(self):
        """Return (ok, latest_frame)."""
        with self._lock:
            return self.ok, self.frame.copy() if self.frame is not None else None

    def stop(self):
        self._stop.set()


class VideoProcessor:
    """
    Core VisionTrack pipeline with anti-lag design.

    Key design decisions
    --------------------
    * A _FrameGrabber thread drains the webcam buffer continuously so
      process_frame() always receives the *current* frame, not a stale one.
    * YOLO runs on a downscaled copy (640×384) for speed; bounding boxes
      are scaled back to the original resolution before drawing.
    * The display loop uses waitKey(1) — never sleeps — so the window
      stays responsive while YOLO is running on the previous frame.
    """

    def __init__(self, source=VIDEO_SOURCE):
        self.source          = source
        self.detector        = ObjectDetector()
        self.tracker         = Sort(SORT_MAX_AGE, SORT_MIN_HITS, SORT_IOU_THRESHOLD)
        self.fps_counter     = FPSCounter()
        self.cap             = None
        self.grabber         = None          # _FrameGrabber thread
        self.is_running      = False
        self.output_writer   = None
        self.track_trails    = {}
        self.frame_count     = 0
        self.active_tracks   = 0
        self._last_frame_jpg = None

        print("[processor] VideoProcessor initialised")
        print(f"[processor] Source       : {self.source}")
        print(f"[processor] Inference res: {INFERENCE_WIDTH}×{INFERENCE_HEIGHT}")
        print(f"[processor] Tracker      : SORT  max_age={SORT_MAX_AGE}  "
              f"min_hits={SORT_MIN_HITS}  iou={SORT_IOU_THRESHOLD}")

    # ─── SOURCE MANAGEMENT ───────────────────────────────────────────────────

    def open_source(self) -> None:
        """Open the video capture and start the frame-grabber thread."""

        # Use DSHOW backend on Windows for lower-latency webcam access
        if isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"[processor] Cannot open video source: {self.source}\n"
                "  → For webcam try source=1 or source=2"
            )

        if isinstance(self.source, int):
            # Set buffer to 1 — discard all but the newest frame
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)

        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS

        print(f"[processor] Video source opened  ▸  {actual_w}×{actual_h} @ {actual_fps:.1f} fps")

        # Start background grabber thread
        self.grabber = _FrameGrabber(self.cap)
        self.grabber.start()

        # Warm up — wait until we have at least one frame
        for _ in range(30):
            ok, _ = self.grabber.read()
            if ok:
                break
            time.sleep(0.05)

        if SAVE_OUTPUT:
            self.output_writer = create_output_writer(
                OUTPUT_PATH, actual_fps, actual_w, actual_h
            )

    # ─── CLASS MATCHING ──────────────────────────────────────────────────────

    def _match_class_to_track(self, track_box, detections):
        """Return class_id of the detection that best overlaps track_box."""
        if len(detections) == 0:
            return -1

        best_iou   = 0.0
        best_class = -1

        for det in detections:
            det_box = det[:4]
            xx1 = max(track_box[0], det_box[0])
            yy1 = max(track_box[1], det_box[1])
            xx2 = min(track_box[2], det_box[2])
            yy2 = min(track_box[3], det_box[3])
            w   = max(0.0, xx2 - xx1)
            h   = max(0.0, yy2 - yy1)
            inter = w * h
            a1 = (track_box[2]-track_box[0]) * (track_box[3]-track_box[1])
            a2 = (det_box[2]-det_box[0])     * (det_box[3]-det_box[1])
            union = a1 + a2 - inter
            score = inter / union if union > 0 else 0.0
            if score > best_iou:
                best_iou   = score
                best_class = int(det[5])

        return best_class

    # ─── FRAME PROCESSING ────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Run detection + tracking + drawing on one frame.

        YOLO operates on a small downscaled copy; boxes are scaled back
        to the original frame dimensions before drawing.
        """
        self.frame_count += 1
        orig_h, orig_w = frame.shape[:2]

        # ── Downscale for fast inference ───────────────────────────────────
        small = cv2.resize(
            frame,
            (INFERENCE_WIDTH, INFERENCE_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        scale_x = orig_w / INFERENCE_WIDTH
        scale_y = orig_h / INFERENCE_HEIGHT

        # ── Detection on small frame ───────────────────────────────────────
        detections_small = self.detector.detect(small)   # (N,6) on small coords

        # Scale boxes back to original resolution
        if len(detections_small) > 0:
            detections = detections_small.copy()
            detections[:, 0] *= scale_x   # x1
            detections[:, 2] *= scale_x   # x2
            detections[:, 1] *= scale_y   # y1
            detections[:, 3] *= scale_y   # y2
        else:
            detections = detections_small  # (0,6) — nothing to scale

        # ── Tracking ──────────────────────────────────────────────────────
        sort_input = detections[:, :5] if len(detections) > 0 else np.empty((0, 5), dtype=np.float32)
        tracks     = self.tracker.update(sort_input)     # (M,5) [x1,y1,x2,y2,id]
        self.active_tracks = len(tracks)

        # ── Draw ──────────────────────────────────────────────────────────
        counts_dict = {}

        for track in tracks:
            x1, y1, x2, y2, track_id = track
            x1, y1, x2, y2, track_id = (
                int(x1), int(y1), int(x2), int(y2), int(track_id)
            )

            # Clamp to frame
            x1 = max(0, min(x1, orig_w - 1))
            y1 = max(0, min(y1, orig_h - 1))
            x2 = max(0, min(x2, orig_w - 1))
            y2 = max(0, min(y2, orig_h - 1))

            class_id   = self._match_class_to_track(
                np.array([x1, y1, x2, y2], dtype=np.float32), detections
            )
            class_name = self.detector.get_class_name(class_id) if class_id >= 0 else "object"

            confidence = None
            if len(detections) > 0 and class_id >= 0:
                for det in detections:
                    if int(det[5]) == class_id:
                        confidence = float(det[4])
                        break

            color = generate_track_color(track_id)

            # Trail
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if track_id not in self.track_trails:
                self.track_trails[track_id] = []
            self.track_trails[track_id].append((cx, cy))
            if len(self.track_trails[track_id]) > 30:
                self.track_trails[track_id].pop(0)

            frame = draw_track_trail(frame, self.track_trails[track_id], color)
            frame = draw_bounding_box(
                frame, x1, y1, x2, y2,
                label=class_name,
                color=color,
                confidence=confidence,
                track_id=track_id,
            )
            counts_dict[class_name] = counts_dict.get(class_name, 0) + 1

        # Purge dead trails
        active_ids = {int(t[4]) for t in tracks}
        for tid in [tid for tid in self.track_trails if tid not in active_ids]:
            del self.track_trails[tid]

        # Overlays
        self.fps_counter.update()
        frame = draw_fps(frame, self.fps_counter.get())
        frame = draw_object_count(frame, counts_dict)

        if SAVE_OUTPUT and self.output_writer is not None:
            self.output_writer.write(frame)

        return frame

    # ─── RUN LOOP ────────────────────────────────────────────────────────────

    def run(self, no_display: bool = False) -> None:
        """Main loop — always shows the latest frame, never a buffered one."""
        self.open_source()
        self.is_running = True
        print("[processor] Starting detection loop — press Q to quit.")

        try:
            while self.is_running:
                # Always grab the LATEST frame from the background thread
                ok, frame = self.grabber.read()

                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                processed = self.process_frame(frame)

                if not no_display:
                    cv2.imshow("VisionTrack — Object Detection & Tracking", processed)
                    # waitKey(1): non-blocking — never delays frame capture
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        print("[processor] Quit key pressed.")
                        break

        except KeyboardInterrupt:
            print("[processor] KeyboardInterrupt — stopping.")
        finally:
            self.cleanup()

    # ─── FLASK STREAMING ─────────────────────────────────────────────────────

    def get_frame(self) -> bytes | None:
        """Read latest frame, process it, return as JPEG bytes."""
        if self.grabber is None:
            return None

        ok, frame = self.grabber.read()
        if not ok or frame is None:
            return None

        try:
            processed = self.process_frame(frame)
        except Exception as exc:
            print(f"[processor] process_frame error: {exc}")
            return None

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY]
        success, buffer = cv2.imencode(".jpg", processed, encode_params)

        if not success:
            return None

        jpg_bytes = buffer.tobytes()
        self._last_frame_jpg = jpg_bytes
        return jpg_bytes

    def get_snapshot(self) -> bytes | None:
        """Return the most recently processed frame as JPEG bytes."""
        return self._last_frame_jpg

    # ─── CLEANUP ─────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Release all resources cleanly."""
        self.is_running = False

        if self.grabber is not None:
            self.grabber.stop()
            self.grabber.join(timeout=2)
            self.grabber = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.output_writer is not None:
            self.output_writer.release()
            self.output_writer = None

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        print("[processor] VideoProcessor cleaned up.")
