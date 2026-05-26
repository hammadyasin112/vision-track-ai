"""
config.py — VisionTrack Configuration
All settings live here. Never hardcode values in other files.
"""

# ─── VIDEO SOURCE ────────────────────────────────────────────────────────────
VIDEO_SOURCE    = 0         # 0 = webcam, or "path/to/video.mp4"
FRAME_WIDTH     = 1280
FRAME_HEIGHT    = 720
TARGET_FPS      = 30

# ─── YOLO MODEL ──────────────────────────────────────────────────────────────
YOLO_MODEL             = "yolov8n.pt"  # nano model — fastest, auto-downloads
CONFIDENCE_THRESHOLD   = 0.5           # only detections above 50% confidence
IOU_THRESHOLD          = 0.45          # non-max suppression threshold
DEVICE                 = "cpu"         # "cpu" or "cuda" for GPU

# ─── CLASSES TO DETECT (COCO dataset class IDs) ──────────────────────────────
# None means detect all 80 classes.
# Example: [0, 2, 3] detects only person, car, motorcycle
DETECT_CLASSES = None

# ─── SORT TRACKER SETTINGS ───────────────────────────────────────────────────
SORT_MAX_AGE        = 30    # frames to keep a lost track alive
SORT_MIN_HITS       = 3     # min detections before track is confirmed
SORT_IOU_THRESHOLD  = 0.3   # IOU threshold for track association

# ─── DISPLAY SETTINGS ────────────────────────────────────────────────────────
BOX_THICKNESS       = 2
FONT_SCALE          = 0.6
FONT_THICKNESS      = 2
SHOW_CONFIDENCE     = True
SHOW_TRACK_ID       = True
SHOW_FPS            = True
SHOW_OBJECT_COUNT   = True

# ─── COLOR SETTINGS ──────────────────────────────────────────────────────────
# Each class / track gets a unique color generated from its ID
COLOR_SEED = 42

# ─── FLASK WEB SERVER ────────────────────────────────────────────────────────
FLASK_HOST      = "0.0.0.0"
FLASK_PORT      = 5000
STREAM_QUALITY  = 85        # JPEG quality for web stream (1-100)

# ─── OUTPUT ──────────────────────────────────────────────────────────────────
SAVE_OUTPUT  = False                # set True to save processed video
OUTPUT_PATH  = "output/result.mp4"
