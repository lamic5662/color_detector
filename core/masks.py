import cv2
import numpy as np


def build_ignore_mask(bgr_img: np.ndarray,
                      ignore_near_white: int = 245,
                      ignore_dark_below: int = 35,
                      line_expand_px: int = 2):
    """
    Returns ignore_mask (True means ignore pixel in scoring).
    - ignores near-white background
    - ignores dark line art
    - expands line art region so anti-alias edges are ignored too
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    # Background ignore (white canvas)
    bg_ignore = gray >= ignore_near_white

    # Line art ignore (dark strokes)
    line = gray <= ignore_dark_below

    if line_expand_px > 0:
        k = 2 * line_expand_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        line = cv2.dilate(line.astype(np.uint8) * 255, kernel, iterations=1) > 0

    ignore_mask = bg_ignore | line
    return ignore_mask
