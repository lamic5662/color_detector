import cv2
import numpy as np


def detect_enclosed_holes_mask(bgr_img: np.ndarray, hole_white_thresh: int = 245, min_hole_area: int = 5, max_hole_area: int = 2000, close_px: int = 1):
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    cand = (gray >= hole_white_thresh).astype(np.uint8) * 255

    if close_px > 0:
        k = 2 * close_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)

    hole_mask = np.zeros((h, w), dtype=np.uint8)
    hole_count = 0

    for label in range(1, num_labels):
        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]
        bw = stats[label, cv2.CC_STAT_WIDTH]
        bh = stats[label, cv2.CC_STAT_HEIGHT]
        area = stats[label, cv2.CC_STAT_AREA]

        if area < min_hole_area or area > max_hole_area:
            continue

        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if touches_border:
            continue

        hole_mask[labels == label] = 255
        hole_count += 1

    return hole_count, hole_mask
