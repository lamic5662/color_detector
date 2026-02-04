import cv2
import numpy as np


def guide_to_expected_mask_robust(
    guide_bgr: np.ndarray,
    near_white_v: int = 245,
    min_saturation: int = 25,
    max_value: int = 245,
    blur: int = 1,
):
    hsv = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    colored = (S >= min_saturation) & (V <= max_value)
    gray = (V < near_white_v)

    expected = (colored | gray).astype(np.uint8) * 255
    if blur > 0:
        expected = cv2.medianBlur(expected, 3)
    return expected
