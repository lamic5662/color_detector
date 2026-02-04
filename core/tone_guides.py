import cv2
import numpy as np


def model_to_base_mask(model_bgr: np.ndarray, near_white: int = 245) -> np.ndarray:
    gray = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2GRAY)
    return (gray < near_white).astype(np.uint8) * 255


def detect_actual_tone_mask(
    final_bgr: np.ndarray,
    model_bgr: np.ndarray,
    mode: str,
    darken_thresh: int = 15,
    brighten_thresh: int = 12,
    base_mask_u8: np.ndarray | None = None,
) -> np.ndarray:
    f = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    m = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)

    if mode in ("shadow", "dark_shadow"):
        diff = m - f
        actual = diff > int(darken_thresh)
    elif mode == "sunlight":
        diff = f - m
        actual = diff > int(brighten_thresh)
    else:
        raise ValueError("mode must be: shadow, dark_shadow, sunlight")

    if base_mask_u8 is not None:
        base = base_mask_u8 == 255
        actual = actual & base

    return actual.astype(np.uint8) * 255


def compare_expected_actual(expected_u8: np.ndarray, actual_u8: np.ndarray):
    e = expected_u8 == 255
    a = actual_u8 == 255
    missing = e & (~a)
    extra = a & (~e)
    return missing.astype(np.uint8) * 255, extra.astype(np.uint8) * 255


def dilate_mask(mask_u8: np.ndarray, px: int = 1):
    if px <= 0:
        return mask_u8
    k = 2 * px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask_u8, kernel, iterations=1)


def enforce_priority_masks(sun_u8: np.ndarray, dark_u8: np.ndarray, shadow_u8: np.ndarray):
    sun = sun_u8 == 255
    dark = (dark_u8 == 255) & (~sun)
    shadow = (shadow_u8 == 255) & (~sun) & (~dark)
    return sun.astype(np.uint8) * 255, dark.astype(np.uint8) * 255, shadow.astype(np.uint8) * 255
