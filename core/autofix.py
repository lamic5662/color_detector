import cv2
import numpy as np


def fill_holes_from_reference(
    target_bgr: np.ndarray,
    holes_mask_u8: np.ndarray,
    reference_bgr: np.ndarray,
    line_mask_u8: np.ndarray | None = None,
):
    fixed = target_bgr.copy()
    holes = (holes_mask_u8 == 255)

    if line_mask_u8 is not None:
        holes = holes & (line_mask_u8 == 0)

    before = fixed.copy()
    fixed[holes] = reference_bgr[holes]

    changed = np.any(before != fixed, axis=2)
    fixed_mask = (changed.astype(np.uint8) * 255) & (holes_mask_u8)

    return fixed, fixed_mask


def apply_fix_pattern_overlay(
    bgr_img: np.ndarray,
    fixed_mask_u8: np.ndarray,
    alpha: float = 0.45,
    checker_size: int = 6,
):
    h, w = bgr_img.shape[:2]
    yy, xx = np.indices((h, w))
    checker = ((xx // checker_size + yy // checker_size) % 2) == 0

    overlay = bgr_img.copy()
    sel = (fixed_mask_u8 == 255) & checker
    overlay[sel] = (0, 0, 0)

    out = cv2.addWeighted(bgr_img, 1 - alpha, overlay, alpha, 0)
    return out
