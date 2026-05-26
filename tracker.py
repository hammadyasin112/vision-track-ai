"""
tracker.py — SORT (Simple Online and Realtime Tracking)

Full implementation of the SORT multi-object tracking algorithm.
Combines a Kalman Filter per object with the Hungarian Algorithm for
frame-to-frame data association.

Reference: Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

from config import SORT_MAX_AGE, SORT_MIN_HITS, SORT_IOU_THRESHOLD


# ─── GEOMETRY HELPERS ────────────────────────────────────────────────────────

def iou(bb_test: np.ndarray, bb_gt: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) between two axis-aligned boxes.

    Args:
        bb_test: Array [x1, y1, x2, y2] for the candidate box.
        bb_gt:   Array [x1, y1, x2, y2] for the ground-truth box.

    Returns:
        Float IoU value in [0, 1].
    """
    xx1 = max(bb_test[0], bb_gt[0])
    yy1 = max(bb_test[1], bb_gt[1])
    xx2 = min(bb_test[2], bb_gt[2])
    yy2 = min(bb_test[3], bb_gt[3])

    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area_gt   = (bb_gt[2]   - bb_gt[0])   * (bb_gt[3]   - bb_gt[1])
    union     = area_test + area_gt - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def convert_bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """
    Convert [x1, y1, x2, y2] bounding box to the Kalman state format.

    The Kalman measurement vector is [cx, cy, area, aspect_ratio].

    Args:
        bbox: Array [x1, y1, x2, y2].

    Returns:
        Column vector of shape (4, 1).
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    area = w * h
    ratio = w / float(h) if h != 0 else 1.0
    return np.array([[cx], [cy], [area], [ratio]], dtype=np.float32)


def convert_x_to_bbox(
    x: np.ndarray,
    score: float = None,
) -> np.ndarray:
    """
    Convert Kalman state vector back to [x1, y1, x2, y2] bounding box.

    Args:
        x:     State vector with at least 4 elements [cx, cy, area, ratio, ...].
        score: Optional confidence score to append.

    Returns:
        Array [x1, y1, x2, y2] or [x1, y1, x2, y2, score].
    """
    # filterpy returns x as shape (7,1) — flatten to 1D so indexing works
    x = np.array(x).flatten()

    area  = max(0.0, float(x[2]))
    ratio = max(1e-6, float(x[3]))

    w = np.sqrt(area * ratio)
    h = area / w if w != 0 else 0.0

    x1 = float(x[0]) - w / 2.0
    y1 = float(x[1]) - h / 2.0
    x2 = float(x[0]) + w / 2.0
    y2 = float(x[1]) + h / 2.0

    if score is None:
        return np.array([x1, y1, x2, y2], dtype=np.float32)
    return np.array([x1, y1, x2, y2, score], dtype=np.float32)


# ─── KALMAN BOX TRACKER ──────────────────────────────────────────────────────

class KalmanBoxTracker:
    """
    Tracks a single object instance across frames using a Kalman Filter.

    State vector (dim_x = 7):
        [cx, cy, area, aspect_ratio, vx, vy, v_area]

    Measurement vector (dim_z = 4):
        [cx, cy, area, aspect_ratio]

    Each tracker gets a globally unique, monotonically increasing ID.
    """

    count: int = 0  # class-level global track-ID counter

    def __init__(self, bbox: np.ndarray):
        """
        Initialise a new tracker from a detected bounding box.

        Args:
            bbox: Numpy array [x1, y1, x2, y2] of the first detection.
        """
        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count

        # ── Kalman filter setup ────────────────────────────────────────────
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix F (constant velocity model)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float32)

        # Measurement matrix H (observe position/size, not velocity)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=np.float32)

        # Measurement noise covariance R
        self.kf.R = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float32)

        # Process noise covariance Q
        self.kf.Q = np.eye(7, dtype=np.float32) * 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # State covariance P (high uncertainty in velocities at init)
        self.kf.P = np.eye(7, dtype=np.float32)
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0

        # Initialise state from first detection
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        # ── Bookkeeping ────────────────────────────────────────────────────
        self.time_since_update: int = 0
        self.history:           list = []
        self.hits:              int = 0
        self.hit_streak:        int = 0
        self.age:               int = 0
        self.trail:             list = []  # [(cx, cy), …] centre-point history

    def update(self, bbox: np.ndarray) -> None:
        """
        Update the Kalman filter with a new matched detection.

        Args:
            bbox: Numpy array [x1, y1, x2, y2] from the detector.
        """
        self.time_since_update = 0
        self.history.clear()
        self.hits       += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

        # Record centre for the motion trail
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        self.trail.append((cx, cy))
        if len(self.trail) > 30:
            self.trail.pop(0)

    def predict(self) -> np.ndarray:
        """
        Advance the state estimate by one time step.

        Resets hit_streak when the tracker has not been updated this frame.

        Returns:
            Predicted bounding box as [x1, y1, x2, y2].
        """
        # Prevent area from going negative
        if (self.kf.x[6, 0] + self.kf.x[2, 0]) <= 0:
            self.kf.x[6, 0] = 0.0

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        predicted_bbox = convert_x_to_bbox(self.kf.x)
        self.history.append(predicted_bbox)
        return self.history[-1]

    def get_state(self) -> np.ndarray:
        """
        Return the current state estimate as a bounding box.

        Returns:
            Array [x1, y1, x2, y2].
        """
        return convert_x_to_bbox(self.kf.x)


# ─── DATA ASSOCIATION ────────────────────────────────────────────────────────

def associate_detections_to_trackers(
    detections:    np.ndarray,
    trackers:      np.ndarray,
    iou_threshold: float,
) -> tuple:
    """
    Match detections to existing tracks using the Hungarian algorithm.

    Args:
        detections:    Array shape (N, 4) of detected [x1, y1, x2, y2] boxes.
        trackers:      Array shape (M, 4) of predicted [x1, y1, x2, y2] boxes.
        iou_threshold: Minimum IoU for a valid match.

    Returns:
        Tuple:
          - matched_indices:       Array shape (K, 2) of [det_idx, trk_idx] pairs.
          - unmatched_detections:  Array of detection indices with no valid match.
          - unmatched_trackers:    Array of tracker indices with no valid match.
    """
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty(0, dtype=int),
        )

    # Build IoU cost matrix
    iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det, trk)

    # Hungarian algorithm on negative IoU (minimise cost = maximise IoU)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_raw = np.column_stack((row_ind, col_ind))

    # Filter matches below IoU threshold
    unmatched_detections = []
    unmatched_trackers   = list(range(len(trackers)))
    matched_indices      = []

    for m in matched_raw:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
        else:
            matched_indices.append(m)
            if m[1] in unmatched_trackers:
                unmatched_trackers.remove(m[1])

    # Detections with no match at all
    matched_det_ids = {m[0] for m in matched_indices}
    for d in range(len(detections)):
        if d not in matched_det_ids:
            unmatched_detections.append(d)

    matched_indices = (
        np.array(matched_indices, dtype=int)
        if matched_indices
        else np.empty((0, 2), dtype=int)
    )

    return (
        matched_indices,
        np.array(unmatched_detections, dtype=int),
        np.array(unmatched_trackers,   dtype=int),
    )


# ─── SORT TRACKER ────────────────────────────────────────────────────────────

class Sort:
    """
    SORT — Simple Online and Realtime Tracker.

    Maintains a list of KalmanBoxTrackers and performs frame-by-frame
    detection-to-track association using IoU and the Hungarian algorithm.

    Usage::

        tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        while True:
            detections = detector.detect(frame)   # shape (N, 5)
            tracks     = tracker.update(detections)  # shape (M, 5)
    """

    def __init__(
        self,
        max_age:       int   = SORT_MAX_AGE,
        min_hits:      int   = SORT_MIN_HITS,
        iou_threshold: float = SORT_IOU_THRESHOLD,
    ):
        """
        Initialise the SORT tracker.

        Args:
            max_age:       Max frames a track survives without being matched.
            min_hits:      Min consecutive matches before a track is returned.
            iou_threshold: IoU threshold for detection-to-track association.
        """
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers:     list = []
        self.frame_count:  int  = 0

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Update the tracker with detections from the current frame.

        Args:
            detections: Array shape (N, 5) = [x1, y1, x2, y2, confidence].
                        Pass np.empty((0, 5)) for frames with no detections.

        Returns:
            Array shape (M, 5) = [x1, y1, x2, y2, track_id] for all
            confirmed active tracks in the current frame.
        """
        self.frame_count += 1

        if detections is None or len(detections) == 0:
            detections = np.empty((0, 5), dtype=np.float32)

        # ── Step 1: Predict new locations for all existing trackers ────────
        predicted_boxes = np.zeros((len(self.trackers), 4), dtype=np.float32)
        to_delete = []
        for t, trk in enumerate(self.trackers):
            pred = trk.predict()
            if pred is not None and not np.any(np.isnan(pred)):
                predicted_boxes[t] = pred[:4]
            else:
                to_delete.append(t)

        # Remove trackers that produced NaN predictions
        for t in reversed(to_delete):
            self.trackers.pop(t)
        predicted_boxes = np.delete(predicted_boxes, to_delete, axis=0)

        # ── Step 2: Associate detections to trackers ───────────────────────
        det_boxes = detections[:, :4] if len(detections) > 0 else np.empty((0, 4))
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            det_boxes, predicted_boxes, self.iou_threshold
        )

        # ── Step 3: Update matched trackers ───────────────────────────────
        for m in matched:
            self.trackers[m[1]].update(detections[m[0], :4])

        # ── Step 4: Create new trackers for unmatched detections ──────────
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d, :4]))

        # ── Step 5: Collect results and remove dead trackers ──────────────
        results  = []
        to_delete = []

        for t, trk in enumerate(self.trackers):
            if trk.time_since_update > self.max_age:
                to_delete.append(t)
                continue

            # Only return confirmed tracks (or during the warm-up period)
            if trk.hits >= self.min_hits or self.frame_count <= self.min_hits:
                state = trk.get_state()
                results.append([
                    state[0], state[1], state[2], state[3],
                    float(trk.id),
                ])

        for t in reversed(to_delete):
            self.trackers.pop(t)

        if results:
            return np.array(results, dtype=np.float32)
        return np.empty((0, 5), dtype=np.float32)

    def get_tracker_by_id(self, track_id: int):
        """
        Find a KalmanBoxTracker by its unique ID.

        Args:
            track_id: Integer track ID to search for.

        Returns:
            KalmanBoxTracker instance, or None if not found.
        """
        for trk in self.trackers:
            if trk.id == int(track_id):
                return trk
        return None
