"""
app.py — VisionTrack Flask Web Server

Streams the annotated video feed to a browser using MJPEG multipart
responses.  Provides REST endpoints for start/stop control, live stats,
runtime config updates, and single-frame snapshots.

Run:
    python app.py
Then open:  http://localhost:5000
"""

import threading
import time
import sys
import os

from flask import (
    Flask,
    Response,
    render_template,
    jsonify,
    request,
    send_file,
)

try:
    from flask_cors import CORS
except ImportError:
    CORS = None  # optional — gracefully skip if not installed

import cv2
import io

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from config import FLASK_HOST, FLASK_PORT


# ─── APP INIT ────────────────────────────────────────────────────────────────

app = Flask(__name__)

if CORS is not None:
    CORS(app)

# ─── GLOBAL STATE ────────────────────────────────────────────────────────────

processor          = None   # VideoProcessor instance
processing_thread  = None   # background thread keeping the cap alive
is_streaming       = False  # True while the feed is active
_stream_lock       = threading.Lock()


# ─── BACKGROUND THREAD ───────────────────────────────────────────────────────

def _keep_alive_loop():
    """
    Background thread that continuously reads frames so the capture stays
    warm even when no browser client is connected to /video_feed.

    Without this, the webcam buffer fills up and frames become stale.
    """
    global is_streaming, processor

    while is_streaming:
        if processor is not None:
            try:
                processor.get_frame()   # read + process; result cached internally
            except Exception as exc:
                print(f"[app] keep-alive error: {exc}")
        time.sleep(1 / config.TARGET_FPS)


# ─── MJPEG GENERATOR ─────────────────────────────────────────────────────────

def generate_frames():
    """
    Generator that yields MJPEG multipart frames for the /video_feed route.

    Each iteration calls processor.get_frame() which returns JPEG bytes.
    If the processor is not running a blank placeholder frame is emitted so
    the browser <img> tag doesn't show a broken-image icon.
    """
    global is_streaming, processor

    placeholder = _make_placeholder_frame()

    while True:
        if not is_streaming or processor is None:
            # Stream stopped — send placeholder and wait
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + placeholder +
                b"\r\n"
            )
            time.sleep(0.5)
            continue

        frame_bytes = processor.get_frame()

        if frame_bytes is None:
            time.sleep(0.05)
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes +
            b"\r\n"
        )


def _make_placeholder_frame() -> bytes:
    """
    Return a small JPEG showing "Stream not started" text.

    Returns:
        JPEG bytes of a 640×360 black placeholder frame.
    """
    import numpy as np
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(
        frame, "Stream not started",
        (160, 180), cv2.FONT_HERSHEY_SIMPLEX,
        1.0, (80, 80, 80), 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, "Click  START  to begin",
        (180, 220), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (60, 60, 60), 1, cv2.LINE_AA,
    )
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """
    Serve the main dashboard page.

    Passes the list of detectable class names and the current streaming
    status to the Jinja2 template.
    """
    available_classes = []
    if processor is not None:
        try:
            available_classes = processor.detector.get_available_classes()
        except Exception:
            pass

    return render_template(
        "index.html",
        available_classes=available_classes,
        is_streaming=is_streaming,
    )


@app.route("/start", methods=["POST"])
def start_stream():
    """
    Start the video stream.

    Accepts JSON body:
        { "source": 0 }           — webcam index
        { "source": "video.mp4" } — video file path

    Returns:
        JSON { status, source }
    """
    global processor, processing_thread, is_streaming

    with _stream_lock:
        if is_streaming:
            return jsonify({"status": "already running", "source": str(config.VIDEO_SOURCE)})

        data   = request.get_json(silent=True) or {}
        source = data.get("source", 0)

        # Coerce string digits to int
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        config.VIDEO_SOURCE = source

        try:
            from video_processor import VideoProcessor
            processor = VideoProcessor(source=source)
            processor.open_source()
            is_streaming = True

            # Start keep-alive background thread
            processing_thread = threading.Thread(
                target=_keep_alive_loop, daemon=True
            )
            processing_thread.start()

        except Exception as exc:
            is_streaming = False
            return jsonify({"status": "error", "message": str(exc)}), 500

    print(f"[app] Stream started — source={source}")
    return jsonify({"status": "started", "source": str(source)})


@app.route("/stop", methods=["POST"])
def stop_stream():
    """
    Stop the video stream and release all resources.

    Returns:
        JSON { status }
    """
    global processor, is_streaming

    with _stream_lock:
        is_streaming = False
        if processor is not None:
            processor.cleanup()
            processor = None

    print("[app] Stream stopped.")
    return jsonify({"status": "stopped"})


@app.route("/video_feed")
def video_feed():
    """
    MJPEG stream endpoint — point an <img src="/video_feed"> tag here.

    Returns:
        Multipart MJPEG HTTP response.
    """
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/stats")
def stats():
    """
    Return live pipeline statistics.

    Returns:
        JSON {
          is_streaming, fps, frame_count,
          active_tracks, source
        }
    """
    if not is_streaming or processor is None:
        return jsonify({"is_streaming": False})

    return jsonify({
        "is_streaming":  True,
        "fps":           round(processor.fps_counter.get(), 1),
        "frame_count":   processor.frame_count,
        "active_tracks": processor.active_tracks,
        "source":        str(config.VIDEO_SOURCE),
    })


@app.route("/snapshot")
def snapshot():
    """
    Return the most recently processed frame as a downloadable JPEG.

    Returns:
        JPEG image response, or 404 if no frame is available.
    """
    if processor is None:
        return jsonify({"error": "Stream not started"}), 404

    jpg = processor.get_snapshot()
    if jpg is None:
        return jsonify({"error": "No frame available yet"}), 404

    return Response(jpg, mimetype="image/jpeg")


@app.route("/config", methods=["POST"])
def update_config():
    """
    Update runtime detection settings without restarting the stream.

    Accepts JSON body with any combination of:
        {
          "confidence_threshold": 0.45,
          "detect_classes": [0, 2, 7]   or null for all classes
        }

    Returns:
        JSON { status, applied }
    """
    data    = request.get_json(silent=True) or {}
    applied = {}

    if "confidence_threshold" in data:
        val = float(data["confidence_threshold"])
        config.CONFIDENCE_THRESHOLD = val
        if processor is not None:
            processor.detector.set_confidence_threshold(val)
        applied["confidence_threshold"] = val

    if "detect_classes" in data:
        val = data["detect_classes"]  # list or null
        config.DETECT_CLASSES = val
        if processor is not None:
            processor.detector.set_detect_classes(val)
        applied["detect_classes"] = val

    print(f"[app] Config updated: {applied}")
    return jsonify({"status": "updated", "applied": applied})


# ─── ENTRYPOINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════╗")
    print("║     VisionTrack — Flask Web Server           ║")
    print("╠══════════════════════════════════════════════╣")
    print(f"║  Open your browser:                          ║")
    print(f"║  http://localhost:{FLASK_PORT:<28} ║")
    print(f"║  http://127.0.0.1:{FLASK_PORT:<28} ║")
    print("╠══════════════════════════════════════════════╣")
    print("║  Press  Ctrl+C  to stop the server           ║")
    print("╚══════════════════════════════════════════════╝")
    print()

    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=False,        # must be False for MJPEG streaming
        threaded=True,      # required for concurrent clients
        use_reloader=False,
    )
