# main.py
import argparse
import cv2
import numpy as np
import imutils
from colors import COLORS
from util import get_limits
from calibrator import interactive_calibrate
from tracker import preprocess, MultiObjectTracker, refine_mask

# ----------------------------
# Detection Helpers
# ----------------------------
def make_mask(hsv_frame, lower, upper):
    """Create refined mask from HSV range."""
    lower = np.array(lower, dtype=np.uint8)
    upper = np.array(upper, dtype=np.uint8)
    mask = cv2.inRange(hsv_frame, lower, upper)
    mask = refine_mask(mask)
    return mask

def detect_from_mask(mask, min_area=500):
    """Find connected components and return bounding boxes."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        bboxes.append((x, y, w, h))
    return bboxes

# ----------------------------
# Main run loop
# ----------------------------
def run(camera_index=0, color_name='yellow', color_bgr=None, do_calibrate=True):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: cannot open camera")
        return

    # Calibration: interactive or default
    lower, upper = None, None
    if do_calibrate:
        print("== Calibration: place the object in the center box. Sampling frames... ==")
        cal = interactive_calibrate(cap, num_frames=30)
        if cal is None:
            print("Calibration failed; using default limits.")
            lower, upper = get_limits(color_bgr)
        else:
            lower, upper = cal
    else:
        lower, upper = get_limits(color_bgr)

    lower = np.array(lower, dtype=np.uint8)
    upper = np.array(upper, dtype=np.uint8)

    tracker_manager = MultiObjectTracker(reinit_interval=30, min_area=500)
    cv2.namedWindow("Tracker", cv2.WINDOW_NORMAL)
    show_mask = False
    paused = False

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read from camera.")
                    break

                frame_small = imutils.resize(frame, width=960)
                hsv = preprocess(frame_small)
                mask = make_mask(hsv, lower, upper)
                detections = detect_from_mask(mask, min_area=tracker_manager.min_area)

                # Step tracker with **original frame** (3-channel)
                alive, _, _ = tracker_manager.step(frame_small)
                tracker_manager.reconcile(frame_small, detections)

                # Draw raw detections
                for (x, y, w, h) in detections:
                    cv2.rectangle(frame_small, (x, y), (x + w, y + h), (0, 255, 255), 1)

                # Draw trackers
                for tid, rec in tracker_manager.trackers.items():
                    x, y, w, h = rec['bbox']
                    cv2.rectangle(frame_small, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame_small, f"ID:{tid}", (x, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Overlay UI
                cv2.rectangle(frame_small, (0, 0), (400, 90), (0, 0, 0), -1)
                cv2.putText(frame_small, f"Tracking: {color_name.upper()}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame_small, f"Objects: {len(tracker_manager.trackers)}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                cv2.putText(frame_small, "Keys: q=quit  r=recalibrate  p=pause  d=toggle mask",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                # Display side-by-side mask if requested
                if show_mask:
                    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    combined = np.hstack((frame_small, mask_rgb))
                    cv2.imshow("Tracker", combined)
                else:
                    cv2.imshow("Tracker", frame_small)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                show_mask = not show_mask
            elif key == ord('p'):
                paused = not paused
            elif key == ord('r'):
                print("Recalibrating... place the object in the box and wait.")
                cal = interactive_calibrate(cap, num_frames=30)
                if cal is not None:
                    lower, upper = np.array(cal[0], dtype=np.uint8), np.array(cal[1], dtype=np.uint8)
                    tracker_manager.clear()
                    print("Recalibration done.")
                else:
                    print("Recalibration cancelled.")

    finally:
        cap.release()
        cv2.destroyAllWindows()

# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robust color-based object tracker.")
    parser.add_argument("--color", type=str, default="red", help="Color name from colors.py")
    parser.add_argument("--no-calibrate", action="store_true", help="Disable interactive calibration")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    color_name = args.color.lower()
    if color_name not in COLORS:
        print("Color not in predefined list. Available:", list(COLORS.keys()))
        exit(1)
    color_bgr = COLORS[color_name]

    run(camera_index=args.camera, color_name=color_name,
        color_bgr=color_bgr, do_calibrate=not args.no_calibrate)
