import cv2
import numpy as np


def build_expected_shadow_mask(
    shadow_bgr: np.ndarray,
    near_white: int = 245,
):
    """
    Shadow guide → expected shadow mask
    Any non-white pixel is shadow.
    """
    gray = cv2.cvtColor(shadow_bgr, cv2.COLOR_BGR2GRAY)
    expected = gray < near_white
    return expected.astype(np.uint8) * 255


def build_actual_shadow_mask(
    colored_bgr: np.ndarray,
    model_bgr: np.ndarray,
    darken_thresh: int = 18,
):
    """
    Detect shadow by comparing final vs model.
    Shadow exists where final is darker than model.
    """
    gray_final = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    gray_model = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)

    delta = gray_model - gray_final
    actual = delta > darken_thresh
    return actual.astype(np.uint8) * 255


def compare_shadow_masks(expected_u8, actual_u8):
    """
    Returns:
      missing_shadow_mask
      extra_shadow_mask
    """
    expected = expected_u8 == 255
    actual = actual_u8 == 255

    missing = expected & (~actual)
    extra = actual & (~expected)

    return (
        missing.astype(np.uint8) * 255,
        extra.astype(np.uint8) * 255,
    )
