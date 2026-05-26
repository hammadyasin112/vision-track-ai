"""
utils.py — VisionTrack Helper Functions
Drawing utilities, color generation, FPS tracking, and more.
"""

import cv2
import numpy as np
import time
import colorsys
import os

from config import (
    BOX_THICKNESS, FONT_SCALE, FONT_THICKNESS,
    SHOW_CONFIDENCE, SHOW_TRACK_ID, SHOW_FPS,
    SHOW_OBJECT_COUNT, OUTPUT_PATH,
)


# ─── COLOR GENERATION ────────────────────────────────────────────────────────

def generate_color(class_id: int) -> tuple:
    """
    Generate a unique, visually distinct BGR color for a given class ID.

    Uses the golden-ratio hue offset so adjacent class IDs have very
    different hues and colours never clash.

    Args:
        class_id: Integer class identifier (0-based).

    Returns:
        (B, G, R) tuple with each channel in range [0, 255].
    """
    hue = (class_id * 0.618033988) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.95)
    return (int(b * 255), int(g * 255), int(r * 255))


def generate_track_color(track_id: int) -> tuple:
    """
    Generate a unique BGR color for a given track ID.

    Uses a different hue-offset multiplier from generate_color() so
    track colours are visually distinct from class colours.

    Args:
        track_id: Integer track identifier.

    Returns:
        (B, G, R) tuple with each channel in range [0, 255].
    """
    hue = (track_id * 0.314159) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


# ─── DRAWING ─────────────────────────────────────────────────────────────────

def draw_bounding_box(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    label: str,
    color: tuple,
    confidence: float = None,
    track_id: int = None,
) -> np.ndarray:
    """
    Draw a bounding box with a styled label and corner brackets on a frame.

    Args:
        frame:      BGR image (numpy array).
        x1, y1:    Top-left corner of the box.
        x2, y2:    Bottom-right corner of the box.
        label:      Class name string.
        color:      (B, G, R) colour for the box and label background.
        confidence: Optional float [0, 1] shown as percentage.
        track_id:   Optional integer track ID prepended to the label.

    Returns:
        Modified frame with drawings applied.
    """
    # Build display string
    display = label
    if track_id is not None and SHOW_TRACK_ID:
        display = f"ID:{track_id} {display}"
    if confidence is not None and SHOW_CONFIDENCE:
        display = f"{display} {confidence:.0%}"

    # ── Main bounding box ──────────────────────────────────────────────────
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

    # ── Corner brackets ────────────────────────────────────────────────────
    corner_len = 15
    thickness  = BOX_THICKNESS + 1

    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness)

    # ── Label background ───────────────────────────────────────────────────
    font        = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(display, font, FONT_SCALE, FONT_THICKNESS)
    pad         = 4
    lx1, ly1    = x1, y1 - th - pad * 2
    lx2, ly2    = x1 + tw + pad * 2, y1

    # Clamp label above frame top
    if ly1 < 0:
        ly1 = y1
        ly2 = y1 + th + pad * 2

    # Darker shade of the box colour for the label panel
    dark_color = tuple(max(0, c - 60) for c in color)
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), dark_color, -1)

    # ── Label text ─────────────────────────────────────────────────────────
    text_y = ly2 - pad
    cv2.putText(
        frame, display,
        (lx1 + pad, text_y),
        font, FONT_SCALE,
        (255, 255, 255),
        FONT_THICKNESS,
        cv2.LINE_AA,
    )

    return frame


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """
    Overlay an FPS counter in the top-right corner of the frame.

    Args:
        frame: BGR image (numpy array).
        fps:   Current frames-per-second value.

    Returns:
        Modified frame.
    """
    if not SHOW_FPS:
        return frame

    h, w = frame.shape[:2]
    text  = f"FPS: {fps:.1f}"
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thick = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)

    pad    = 8
    rx1    = w - tw - pad * 2 - 4
    ry1    = 4
    rx2    = w - 4
    ry2    = th + pad * 2 + 4

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(
        frame, text,
        (rx1 + pad, ry2 - pad),
        font, scale,
        (0, 255, 100),   # green
        thick, cv2.LINE_AA,
    )
    return frame


def draw_object_count(frame: np.ndarray, counts_dict: dict) -> np.ndarray:
    """
    Overlay a detected-object count panel in the top-left corner.

    Args:
        frame:       BGR image (numpy array).
        counts_dict: Mapping of class_name → count of active tracks.

    Returns:
        Modified frame.
    """
    if not SHOW_OBJECT_COUNT or not counts_dict:
        return frame

    font       = cv2.FONT_HERSHEY_SIMPLEX
    scale      = 0.55
    thick      = 1
    line_h     = 22
    pad        = 8
    header     = "OBJECTS DETECTED"

    (hw, hh), _ = cv2.getTextSize(header, font, 0.5, 2)

    panel_w = hw + pad * 2 + 20
    panel_h = hh + pad * 2 + len(counts_dict) * line_h + pad

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (4, 4), (4 + panel_w, 4 + panel_h), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Header
    cv2.putText(
        frame, header,
        (4 + pad, 4 + pad + hh),
        font, 0.5,
        (180, 180, 180),
        2, cv2.LINE_AA,
    )

    # Per-class rows
    for i, (class_name, count) in enumerate(counts_dict.items()):
        # Use class-ID-based colour (we hash the name for reproducibility)
        cid   = abs(hash(class_name)) % 80
        color = generate_color(cid)
        y     = 4 + pad + hh + pad + (i + 1) * line_h
        row   = f"  {class_name}: {count}"
        cv2.putText(
            frame, row,
            (4 + pad, y),
            font, scale,
            color,
            thick, cv2.LINE_AA,
        )

    return frame


def draw_track_trail(
    frame: np.ndarray,
    trail_points: list,
    color: tuple,
) -> np.ndarray:
    """
    Draw a fading motion trail for a tracked object.

    The trail fades from nearly transparent (oldest point) to fully
    opaque (newest point) and increases in thickness as it approaches
    the current position.

    Args:
        frame:        BGR image (numpy array).
        trail_points: List of (cx, cy) tuples, oldest first.
        color:        BGR colour of the trail.

    Returns:
        Modified frame.
    """
    n = len(trail_points)
    if n < 2:
        return frame

    for i in range(1, n):
        alpha = i / n                       # 0 (old) → 1 (new)
        thick = max(1, int(alpha * 3))
        blended = tuple(int(c * alpha) for c in color)
        cv2.line(frame, trail_points[i - 1], trail_points[i], blended, thick)

    return frame


# ─── FRAME UTILITIES ─────────────────────────────────────────────────────────

def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Letterbox-resize a frame to (width, height) preserving aspect ratio.

    Padding is added as black bars on the shorter dimension.

    Args:
        frame:  Input BGR image.
        width:  Target width in pixels.
        height: Target height in pixels.

    Returns:
        Resized and padded frame of shape (height, width, 3).
    """
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x_off  = (width  - new_w) // 2
    y_off  = (height - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


# ─── FPS COUNTER ─────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Lightweight rolling FPS counter.

    Updates the FPS value once per second using a frame-count accumulator.
    """

    def __init__(self):
        """Initialise counters and start the clock."""
        self.prev_time   = time.time()
        self.fps         = 0.0
        self.frame_count = 0

    def update(self):
        """
        Increment the frame counter; recalculate FPS every second.

        Call once per processed frame.
        """
        self.frame_count += 1
        now = time.time()
        elapsed = now - self.prev_time
        if elapsed >= 1.0:
            self.fps         = self.frame_count / elapsed
            self.frame_count = 0
            self.prev_time   = now

    def get(self) -> float:
        """Return the most recently computed FPS value."""
        return self.fps


# ─── OUTPUT VIDEO WRITER ─────────────────────────────────────────────────────

def create_output_writer(
    output_path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """
    Create a cv2.VideoWriter that saves processed frames to disk.

    The output directory is created automatically if it does not exist.

    Args:
        output_path: File path for the output video (e.g. "output/result.mp4").
        fps:         Frames per second for the output file.
        width:       Frame width in pixels.
        height:      Frame height in pixels.

    Returns:
        Configured cv2.VideoWriter instance.
    """
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for path: {output_path}")

    print(f"[utils] Output writer created → {output_path}  ({width}x{height} @ {fps:.1f} fps)")
    return writer
