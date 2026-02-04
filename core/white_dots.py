import cv2
import numpy as np


def detect_white_dots_mask(bgr_img: np.ndarray, white_thresh: int = 245, max_blob_area: int = 80, min_blob_area: int = 2):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    mask = (gray >= white_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    filtered = np.zeros_like(mask)
    dot_count = 0
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if min_blob_area <= area <= max_blob_area:
            filtered[labels == label] = 255
            dot_count += 1
    return dot_count, filtered


def apply_pattern_highlight(
    bgr_img: np.ndarray,
    dots_mask_u8: np.ndarray,
    holes_mask_u8: np.ndarray,
    alpha: float = 0.45,
    stripe_step: int = 10,
    stripe_thickness: int = 2,
    checker_size: int = 6,
):
    h, w = bgr_img.shape[:2]
    dots = (dots_mask_u8 == 255)
    holes = (holes_mask_u8 == 255)
    overlap = dots & holes
    dots_only = dots & (~holes)
    holes_only = holes & (~dots)

    yy, xx = np.indices((h, w))
    diag = (xx + yy) % stripe_step
    stripe_mask = (diag < stripe_thickness)

    checker = ((xx // checker_size + yy // checker_size) % 2) == 0

    diag2 = (xx - yy) % stripe_step
    stripe_mask2 = (diag2 < stripe_thickness)
    cross_hatch = stripe_mask | stripe_mask2

    overlay = bgr_img.copy()
    overlay[holes_only & stripe_mask] = (255, 0, 255)
    overlay[dots_only & checker] = (0, 255, 255)
    overlay[overlap & cross_hatch] = (255, 255, 0)

    out = cv2.addWeighted(bgr_img, 1 - alpha, overlay, alpha, 0)
    return out


def apply_two_pattern_overlay(
    bgr_img: np.ndarray,
    missing_mask_u8: np.ndarray,
    extra_mask_u8: np.ndarray,
    missing_bgr=(200, 0, 200),
    extra_bgr=(0, 165, 255),
    alpha: float = 0.45,
    stripe_step: int = 10,
    stripe_thickness: int = 2,
    checker_size: int = 8,
):
    h, w = bgr_img.shape[:2]
    yy, xx = np.indices((h, w))
    overlay = bgr_img.copy()

    stripes = ((xx + yy) % stripe_step) < stripe_thickness
    checker = ((xx // checker_size + yy // checker_size) % 2) == 0

    missing = (missing_mask_u8 == 255) & stripes
    extra = (extra_mask_u8 == 255) & checker

    overlay[missing] = missing_bgr
    overlay[extra] = extra_bgr

    out = cv2.addWeighted(bgr_img, 1 - alpha, overlay, alpha, 0)
    return out
