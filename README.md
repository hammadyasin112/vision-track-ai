# VisionTrack — Real-Time Object Detection & Tracking

A production-ready computer vision system that detects and tracks objects in
real time using **YOLOv8** for detection and the **SORT** algorithm for tracking.
Works with a webcam, video files, an OpenCV window, or a live browser dashboard.

---

## 1 · What This Does

| Feature | Detail |
|---|---|
| **Detection** | YOLOv8 recognises up to 80 object categories (COCO dataset) every frame |
| **Tracking** | SORT assigns a unique, persistent ID to each object across frames |
| **Display** | Coloured bounding boxes, class labels, confidence %, track IDs, motion trails |
| **Web UI** | Live MJPEG stream in your browser with real-time stats & controls |
| **CLI** | Simple command-line interface with argparse |
| **Save** | Optionally write the annotated video to `output/result.mp4` |

---

## 2 · How It Works (Beginner-Friendly)

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  OpenCV     │     │  YOLOv8      │     │  SORT        │     │  cv2 /       │
│  Video Cap  │────▶│  Detector    │────▶│  Tracker     │────▶│  Flask       │
│  (frame)    │     │  (boxes)     │     │  (IDs)       │     │  (display)   │
└─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
```

**Step 1 — Frame capture:**
OpenCV reads the video feed frame by frame (30 fps from webcam or a file).

**Step 2 — Object detection:**
Each frame is passed to YOLOv8 which returns a list of bounding boxes
`[x1, y1, x2, y2]`, a confidence score, and a class ID for every detected object.

**Step 3 — SORT tracking (data association):**
SORT maintains a Kalman Filter for each object.  The Kalman Filter *predicts*
where the object should be in the current frame even before looking at detections.
The Hungarian Algorithm then solves the optimal assignment between predicted
positions and new detections — pairing each detection to the closest existing track.

**Step 4 — Persistent IDs:**
Each matched track keeps its ID; unmatched detections start a new track;
tracks with no match for `SORT_MAX_AGE` frames are deleted.

**Step 5 — Drawing:**
Coloured bounding boxes, corner brackets, labels (`ID:3 person 94%`), and
a fading motion trail are drawn on the frame.

**Step 6 — Output:**
The annotated frame is shown in an OpenCV window *or* JPEG-encoded and streamed
to the browser as a multipart MJPEG response.

---

## 3 · Installation

### Requirements
- Python 3.10 or newer
- A webcam *or* a video file
- ~200 MB disk space (for the YOLOv8 nano model)

### Steps

```bash
# 1. Clone / download the project
cd vision-track

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
#    Windows:
venv\Scripts\activate
#    macOS / Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

> **YOLOv8 model** — `yolov8n.pt` downloads automatically on first run (~6 MB).
> No manual download needed.

---

## 4 · Running the Project

### Option A — OpenCV window (webcam)
```bash
python run.py
```

### Option B — Video file
```bash
python run.py --source path/to/video.mp4
```

### Option C — Browser dashboard
```bash
python app.py
```
Then open **http://localhost:5000** in Chrome, Firefox, or Edge.

### Option D — Save output video
```bash
python run.py --save
# Saved to output/result.mp4
```

### Option E — Headless / server mode
```bash
python run.py --no-display --save
```

---

## 5 · CLI Arguments Reference

| Argument | Type | Default | Description |
|---|---|---|---|
| `--source` | int or str | `0` | Webcam index (`0`, `1`) or path to video file |
| `--model` | str | `yolov8n.pt` | YOLOv8 weights to use |
| `--conf` | float | `0.5` | Confidence threshold `[0.0–1.0]` |
| `--classes` | list[int] | all | COCO class IDs to detect e.g. `--classes 0 2 7` |
| `--device` | str | `cpu` | `cpu` or `cuda` |
| `--save` | flag | off | Save annotated video to `output/result.mp4` |
| `--no-display` | flag | off | Run without an OpenCV window |

---

## 6 · Performance Tips

| Tip | Effect |
|---|---|
| Use `yolov8n.pt` (nano) | Fastest — ~30 fps on a modern CPU |
| Use `yolov8x.pt` (extra large) | Most accurate — needs GPU |
| Set `DEVICE="cuda"` in `config.py` | GPU inference (needs CUDA + cuDNN) |
| Lower `FRAME_WIDTH` / `FRAME_HEIGHT` | Less pixels → more fps |
| Set `DETECT_CLASSES = [0, 2]` | Process fewer boxes → faster tracker |
| `SORT_MAX_AGE = 10` | Drop lost tracks sooner (saves memory) |

### Model comparison

| Model | Size | Speed (CPU) | mAP |
|---|---|---|---|
| yolov8n.pt | 6 MB | ~30 fps | 37.3 |
| yolov8s.pt | 22 MB | ~20 fps | 44.9 |
| yolov8m.pt | 50 MB | ~12 fps | 50.2 |
| yolov8l.pt | 84 MB | ~7 fps | 52.9 |
| yolov8x.pt | 131 MB | ~4 fps | 53.9 |

---

## 7 · How to Sell This Project

This system is a solid foundation for commercial computer vision products.

### Use Cases

| Industry | Application | Value |
|---|---|---|
| Retail | Customer footfall counting, aisle heatmaps | Reduce queues, plan layouts |
| Parking | Vehicle counting, occupancy dashboard | Automate parking management |
| Security | Perimeter breach alerts, loitering detection | Replace expensive guards |
| Traffic | Vehicle classification, speed estimation | Smart city data |
| Sports | Player tracking, ball tracking, heatmaps | Coaching analytics |
| Logistics | Conveyor belt counting, pallet tracking | Automate warehouse ops |

### Pricing Guide (Pakistan / Freelance)

| Package | Price Range | Includes |
|---|---|---|
| Basic | Rs 50,000 – Rs 80,000 | Detection + webcam display |
| Standard | Rs 80,000 – Rs 1,20,000 | + Tracking, web dashboard, video save |
| Premium | Rs 1,20,000 – Rs 2,00,000 | + Zone alerts, database logging, reports |

### High-Value Add-Ons

- **Zone alerts** — trigger an event (email / WhatsApp) when an object enters a defined area
- **Counting dashboard** — cumulative counts over time, CSV export
- **Database logging** — store tracks in SQLite / PostgreSQL for analytics
- **WhatsApp / email alerts** — notify when a specific class is detected
- **RTSP support** — connect to IP cameras instead of webcam
- **Multi-camera** — run several streams in parallel on one server

---

## 8 · Troubleshooting

| Problem | Solution |
|---|---|
| **Webcam not found** | Try `--source 1` or `--source 2`; check Device Manager (Windows) |
| **Low FPS (< 5)** | Switch to `yolov8n.pt`, reduce resolution, or set `DEVICE="cuda"` |
| **CUDA out of memory** | Set `DEVICE="cpu"` in `config.py` |
| **Model download fails** | Manually download from https://github.com/ultralytics/assets/releases and place in project root |
| **Flask port in use** | Change `FLASK_PORT` in `config.py` |
| **Black screen in browser** | Click START button on the dashboard; check that port 5000 is not blocked by firewall |
| **ImportError: filterpy** | Run `pip install filterpy==1.4.5` |
| **cv2.error on headless server** | Use `python run.py --no-display` |

---

## 9 · Project Structure

```
vision-track/
├── app.py              Flask web server — MJPEG stream + REST API
├── detector.py         YOLOv8 detection wrapper
├── tracker.py          SORT algorithm — full Kalman + Hungarian implementation
├── video_processor.py  Main pipeline — ties detection + tracking together
├── run.py              CLI script — runs in an OpenCV window
├── config.py           All settings in one place
├── utils.py            Drawing helpers, FPS counter, colour generation
├── requirements.txt    Python dependencies
├── README.md           This file
├── templates/
│   └── index.html      Browser dashboard (dark-ops HUD theme)
└── static/
    └── css/
        └── style.css   Dashboard styling
```

---

## 10 · Licence

MIT — free to use, modify, and sell.
