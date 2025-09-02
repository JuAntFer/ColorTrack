import cv2
import numpy as np
from util import get_limits

# --------------------
# Tracker Factory
# --------------------
def make_csrt_tracker():
    try:
        return cv2.TrackerCSRT_create()
    except AttributeError:
        try:
            return cv2.legacy.TrackerCSRT_create()
        except Exception as e:
            raise RuntimeError("CSRT tracker not available. Install opencv-contrib-python.") from e

# --------------------
# Utility Functions
# --------------------
def iou(boxA, boxB):
    """Compute IoU between two bounding boxes (x, y, w, h)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    union = boxAArea + boxBArea - interArea
    return interArea / union if union > 0 else 0

def preprocess(frame):
    """
    Preprocess frame: Gaussian blur -> HSV -> CLAHE on V channel.
    """
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    hsv = cv2.merge([h, s, v])
    return hsv

def refine_mask(mask):
    """Apply morphology to clean noise from mask."""
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask

def get_color_mask(hsv, color_name):
    """Get mask for a given color using one or multiple HSV ranges."""
    ranges = get_limits(color_name)  # should return list of (lower, upper)
    mask = None
    for lower, upper in ranges:
        cur = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cur if mask is None else cv2.bitwise_or(mask, cur)
    return refine_mask(mask)

def filter_contours(contours, min_area=500, min_solidity=0.7):
    """Filter contours by area and solidity."""
    filtered = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = area / float(hull_area + 1e-6)
        if solidity > min_solidity:
            filtered.append(cv2.boundingRect(c))
    return filtered

# --------------------
# Multi-Object Tracker Class
# --------------------
class MultiObjectTracker:
    def __init__(self, reinit_interval=30, min_area=500):
        self.trackers = {}  # id -> dict(tracker, bbox, missed)
        self.next_id = 0
        self.reinit_interval = reinit_interval
        self.frame_count = 0
        self.min_area = min_area
        self.max_missed = 12

    def clear(self):
        self.trackers = {}
        self.next_id = 0

    def add_tracker(self, frame, bbox):
        tr = make_csrt_tracker()
        tr.init(frame, tuple(bbox))
        self.trackers[self.next_id] = dict(tracker=tr, bbox=bbox, missed=0)
        self.next_id += 1

    def update_trackers(self, frame):
        alive = {}
        to_del = []
        for tid, rec in self.trackers.items():
            ok, bbox = rec['tracker'].update(frame)
            if ok:
                rec['bbox'] = tuple(map(int, bbox))
                rec['missed'] = 0
            else:
                rec['missed'] += 1
            if rec['missed'] > self.max_missed:
                to_del.append(tid)
            else:
                alive[tid] = rec['bbox']
        for tid in to_del:
            del self.trackers[tid]
        return alive

    def reconcile(self, frame, detections):
        """
        Match detections to trackers via IoU.
        If unmatched -> add new tracker.
        """
        for det in detections:
            best_tid, best_iou = None, 0
            for tid, rec in self.trackers.items():
                val = iou(det, rec['bbox'])
                if val > best_iou:
                    best_iou = val
                    best_tid = tid

            if best_iou > 0.35 and best_tid is not None:
                # Re-init tracker for stability
                try:
                    tr = make_csrt_tracker()
                    tr.init(frame, tuple(det))
                    self.trackers[best_tid] = dict(tracker=tr, bbox=det, missed=0)
                except Exception:
                    pass
            else:
                self.add_tracker(frame, det)

    def step(self, frame, color_name=None):
        """
        Process one frame:
        - Detect objects (if color_name provided)
        - Update trackers
        - Reconcile every N frames
        Returns: alive trackers, detections, mask
        """
        self.frame_count += 1
        detections, mask = [], None

        if color_name:
            hsv = preprocess(frame)
            mask = get_color_mask(hsv, color_name)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            detections = filter_contours(contours, min_area=self.min_area)

        alive = self.update_trackers(frame)

        if self.frame_count % self.reinit_interval == 0 and detections:
            self.reconcile(frame, detections)

        return alive, detections, mask
