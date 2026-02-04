import cv2
import numpy as np


def build_line_ignore_mask(lineart_bgr: np.ndarray, dark_line_thresh: int = 80, expand_px: int = 2):
    gray = cv2.cvtColor(lineart_bgr, cv2.COLOR_BGR2GRAY)
    line = (gray < dark_line_thresh).astype(np.uint8) * 255
    if expand_px > 0:
        k = 2 * expand_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        line = cv2.dilate(line, kernel, iterations=1)
    return line
