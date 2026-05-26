"""
run.py — VisionTrack CLI Entry Point

Standalone command-line script.  Runs the full detection + tracking
pipeline in an OpenCV window (or headlessly with --no-display).
Does NOT require Flask.

Usage examples
--------------
  python run.py                          # webcam (index 0)
  python run.py --source 1              # second webcam
  python run.py --source video.mp4      # video file
  python run.py --conf 0.4 --save       # lower confidence, save output
  python run.py --classes 0 2 7         # detect only: person, car, truck
  python run.py --no-display --save     # headless server mode
"""

import argparse
import sys
import os
import time

# ── Make sure the project root is on sys.path ─────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # import the module so we can patch values at runtime


# ─── CLI ARGUMENT PARSER ─────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    """
    Build and return the CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="VisionTrack — Real-Time Object Detection & Tracking",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--source",
        default=None,
        help=(
            "Video source:\n"
            "  0, 1, 2 …  webcam index (default: 0)\n"
            "  path/to/video.mp4  video file"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "YOLOv8 weights file (default: yolov8n.pt)\n"
            "Options: yolov8n.pt  yolov8s.pt  yolov8m.pt  yolov8l.pt  yolov8x.pt"
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold [0.0-1.0] (default: 0.5)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=None,
        metavar="CLASS_ID",
        help=(
            "List of COCO class IDs to detect (default: all 80 classes)\n"
            "Example: --classes 0 2 7  →  person, car, truck"
        ),
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=False,
        help="Save the annotated output video to output/result.mp4",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        default=False,
        dest="no_display",
        help="Run without showing the OpenCV window (headless / server mode)",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Inference device (default: cpu)",
    )

    return parser


# ─── STARTUP BANNER ──────────────────────────────────────────────────────────

def print_banner(args) -> None:
    """
    Print a startup banner summarising active settings.

    Args:
        args: Parsed argparse Namespace.
    """
    source_str = str(config.VIDEO_SOURCE)
    if source_str == "0":
        source_str = "0  (webcam)"

    classes_str = (
        str(config.DETECT_CLASSES)
        if config.DETECT_CLASSES is not None
        else "all 80 COCO classes"
    )

    print()
    print("╔══════════════════════════════════════════════╗")
    print("║        VisionTrack — Object Detection        ║")
    print("║         & Real-Time Tracking  v1.0           ║")
    print("╠══════════════════════════════════════════════╣")
    print(f"║  Source     : {source_str:<30} ║")
    print(f"║  Model      : {config.YOLO_MODEL:<30} ║")
    print(f"║  Confidence : {config.CONFIDENCE_THRESHOLD:<30} ║")
    print(f"║  Device     : {config.DEVICE:<30} ║")
    print(f"║  Classes    : {classes_str:<30} ║")
    print(f"║  Save output: {str(config.SAVE_OUTPUT):<30} ║")
    print(f"║  Display    : {str(not args.no_display):<30} ║")
    print("╠══════════════════════════════════════════════╣")
    print("║  Press  Q  or  Esc  to quit                  ║")
    print("╚══════════════════════════════════════════════╝")
    print()


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Parse arguments, apply config overrides, and run the pipeline.
    """
    parser = build_parser()
    args   = parser.parse_args()

    # ── Apply CLI overrides to config module ─────────────────────────────────
    if args.source is not None:
        try:
            config.VIDEO_SOURCE = int(args.source)
        except ValueError:
            config.VIDEO_SOURCE = args.source          # treat as file path

    if args.model is not None:
        config.YOLO_MODEL = args.model

    if args.conf is not None:
        if not 0.0 <= args.conf <= 1.0:
            parser.error("--conf must be between 0.0 and 1.0")
        config.CONFIDENCE_THRESHOLD = args.conf

    if args.classes is not None:
        config.DETECT_CLASSES = args.classes

    if args.save:
        config.SAVE_OUTPUT = True

    if args.device is not None:
        config.DEVICE = args.device

    # ── Print banner ─────────────────────────────────────────────────────────
    print_banner(args)

    # ── Import here so config patches are picked up ──────────────────────────
    from video_processor import VideoProcessor

    processor = VideoProcessor(source=config.VIDEO_SOURCE)

    try:
        processor.run(no_display=args.no_display)
    except RuntimeError as exc:
        print(f"\n[run] ERROR: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[run] Interrupted by user.")
    finally:
        processor.cleanup()
        print("[run] Done.")


if __name__ == "__main__":
    main()
