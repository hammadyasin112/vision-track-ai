"""
detector.py — YOLOv8 Object Detection Wrapper

Wraps the Ultralytics YOLO API into a simple detect() interface that
returns a structured numpy array consumed by the tracking pipeline.
"""

import numpy as np
import cv2

from config import (
    YOLO_MODEL,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    DEVICE,
    DETECT_CLASSES,
)


class ObjectDetector:
    """
    YOLOv8-powered object detector.

    Wraps Ultralytics YOLO and provides a clean detect() method that
    returns detections as a numpy array compatible with the SORT tracker.

    The YOLOv8 model file is automatically downloaded from the Ultralytics
    servers on the first run if it is not already present locally.
    """

    def __init__(
        self,
        model_path: str = YOLO_MODEL,
        device:     str = DEVICE,
    ):
        """
        Initialise the detector and load the YOLOv8 model.

        Args:
            model_path: Path to the .pt weights file, or a model name such
                        as "yolov8n.pt" (downloaded automatically).
            device:     Inference device — "cpu" or "cuda".
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics package not found. "
                "Install it with: pip install ultralytics"
            ) from exc

        print("[detector] Loading YOLOv8 model…")
        self.model        = YOLO(model_path)
        self.device       = device
        self.class_names  = self.model.names      # {id: class_name}
        self.model_path   = model_path

        print(
            f"[detector] Model loaded  ▸  {len(self.class_names)} classes available."
        )
        sample = list(self.class_names.values())[:10]
        print(f"[detector] First 10 classes: {sample}…")

    # ─── INFERENCE ───────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Run object detection on a single BGR frame.

        Args:
            frame: BGR image as a numpy array (H, W, 3).

        Returns:
            Numpy array of shape (N, 6) where each row is
            [x1, y1, x2, y2, confidence, class_id].
            Returns an array of shape (0, 6) when no objects are detected.
        """
        try:
            results = self.model(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU_THRESHOLD,
                device=self.device,
                verbose=False,
                classes=DETECT_CLASSES,
            )
        except Exception as exc:
            print(f"[detector] Inference error: {exc}")
            return np.empty((0, 6), dtype=np.float32)

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)

        try:
            xyxy       = boxes.xyxy.cpu().numpy()   # (N, 4)
            confidence = boxes.conf.cpu().numpy()   # (N,)
            class_ids  = boxes.cls.cpu().numpy()    # (N,)
        except Exception as exc:
            print(f"[detector] Box parsing error: {exc}")
            return np.empty((0, 6), dtype=np.float32)

        detections = np.column_stack([
            xyxy,
            confidence[:, np.newaxis],
            class_ids[:, np.newaxis],
        ]).astype(np.float32)

        return detections

    # ─── HELPERS ─────────────────────────────────────────────────────────────

    def get_class_name(self, class_id) -> str:
        """
        Map a numeric class ID to a human-readable name.

        Args:
            class_id: Integer or float class identifier.

        Returns:
            Class name string, or "unknown" if the ID is not in the model.
        """
        return self.class_names.get(int(class_id), "unknown")

    def get_available_classes(self) -> list:
        """
        Return a sorted list of all class names the model can detect.

        Returns:
            List of class name strings.
        """
        return [self.class_names[k] for k in sorted(self.class_names.keys())]

    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Update the global CONFIDENCE_THRESHOLD at runtime.

        Note: This patches the module-level config value so that the next
        call to detect() picks it up automatically (config is re-read each
        call via the module import).

        Args:
            threshold: New confidence threshold in range [0.0, 1.0].
        """
        import config
        config.CONFIDENCE_THRESHOLD = float(threshold)
        print(f"[detector] Confidence threshold updated → {threshold:.2f}")

    def set_detect_classes(self, class_ids) -> None:
        """
        Restrict detection to a subset of class IDs at runtime.

        Args:
            class_ids: List of integer class IDs, or None for all classes.
        """
        import config
        config.DETECT_CLASSES = class_ids
        print(f"[detector] Detect classes updated → {class_ids}")
