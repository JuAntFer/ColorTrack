# calibrator.py
import cv2
import numpy as np

def interactive_calibrate(cap, num_frames=30, roi_frac=0.25, show=True):
    """
    Samples the HSV values in the center ROI over `num_frames` frames and returns
    a lower/upper HSV bound computed as mean +/- k*std.

    Returns: (lower, upper) each as list of ints [h,s,v]
    """
    samples = []
    h, w = None, None
    frames_collected = 0

    if show:
        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)

    while frames_collected < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        rw, rh = int(w * roi_frac / 2), int(h * roi_frac / 2)
        x1, y1 = cx - rw, cy - rh
        x2, y2 = cx + rw, cy + rh
        roi = frame[y1:y2, x1:x2]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        samples.append(hsv_roi.reshape(-1, 3))
        frames_collected += 1

        if show:
            disp = frame.copy()
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(disp, f"Calibrating... {frames_collected}/{num_frames}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(disp, "Move object into box. 'c' to cancel.", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            cv2.imshow("Calibration", disp)
            if cv2.waitKey(1) & 0xFF == ord('c'):
                break

    if show:
        cv2.destroyWindow("Calibration")

    if len(samples) == 0:
        return None

    all_samples = np.vstack(samples)
    h_mean, s_mean, v_mean = np.mean(all_samples, axis=0)
    h_std, s_std, v_std = np.std(all_samples, axis=0)

    # Multipliers for tolerance - these work well in practice but can be adjusted.
    k_h, k_s, k_v = 2.5, 2.0, 2.0

    lower = [
        int(max(h_mean - k_h * h_std, 0)),
        int(max(s_mean - k_s * s_std, 0)),
        int(max(v_mean - k_v * v_std, 0))
    ]
    upper = [
        int(min(h_mean + k_h * h_std, 179)),
        int(min(s_mean + k_s * s_std, 255)),
        int(min(v_mean + k_v * v_std, 255))
    ]

    # Ensure ints
    lower = [int(x) for x in lower]
    upper = [int(x) for x in upper]
    return lower, upper
