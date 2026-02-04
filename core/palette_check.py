import cv2
import numpy as np


def build_palette_from_model(model_bgr: np.ndarray, k: int = 24, ignore_near_white: int = 245, ignore_dark_below: int = 35):
    gray = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2GRAY)
    ignore = (gray >= ignore_near_white) | (gray <= ignore_dark_below)
    pixels = model_bgr[~ignore]

    if pixels.shape[0] < 500:
        pixels = model_bgr.reshape(-1, 3)

    max_samples = 150000
    if pixels.shape[0] > max_samples:
        idx = np.random.choice(pixels.shape[0], max_samples, replace=False)
        pixels = pixels[idx]

    Z = pixels.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, _, centers = cv2.kmeans(Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    return np.clip(centers, 0, 255).astype(np.uint8)


def check_colors(image_bgr: np.ndarray, palette_bgr: np.ndarray, dist_thresh: float = 25.0, ignore_near_white: int = 245, ignore_dark_below: int = 35, line_expand_px: int = 2):
    img = image_bgr.astype(np.int16)
    pal = palette_bgr.astype(np.int16)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    bg_ignore = gray >= ignore_near_white
    line = gray <= ignore_dark_below
    if line_expand_px > 0:
        k = 2 * line_expand_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        line = cv2.dilate(line.astype(np.uint8) * 255, kernel, iterations=1) > 0

    ignore_mask = bg_ignore | line

    diff = img[:, :, None, :] - pal[None, None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=3))
    min_dist = np.min(dists, axis=2)

    wrong = (min_dist > dist_thresh) & (~ignore_mask)
    wrong_u8 = wrong.astype(np.uint8) * 255

    total_checked = np.count_nonzero(~ignore_mask)
    wrong_pixels = np.count_nonzero(wrong)
    match_percent = 100.0 if total_checked == 0 else (1.0 - wrong_pixels / total_checked) * 100.0

    return match_percent, wrong_u8, ignore_mask.astype(np.uint8) * 255
