# util.py
import cv2
import numpy as np

def bgr_to_hsv_limits(bgr, tol_h=12, tol_s=80, tol_v=80):
    """
    Convert a BGR color to an HSV lower/upper limit with tolerance.
    """
    bgr_arr = np.uint8([[bgr]])
    hsv = cv2.cvtColor(bgr_arr, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    lower = [max(h - tol_h, 0), max(s - tol_s, 0), max(v - tol_v, 0)]
    upper = [min(h + tol_h, 179), min(s + tol_s, 255), min(v + tol_v, 255)]
    return lower, upper

# Compatibility wrapper expected by the main tracker
def get_limits(color=None):
    """
    color: BGR list/tuple or None.
    Returns (lower, upper) HSV tuples.
    """
    if color is None:
        raise ValueError("Provide a BGR color to get_limits(color).")
    return bgr_to_hsv_limits(color)


