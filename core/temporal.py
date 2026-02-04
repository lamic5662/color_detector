import cv2
import numpy as np
from core.align import align_to_reference


def region_median_color(bgr_img: np.ndarray, region_mask: np.ndarray):
    px = bgr_img[region_mask]
    if px.shape[0] < 20:
        return None
    med = np.median(px, axis=0)
    return np.clip(med, 0, 255).astype(np.uint8)


def apply_temporal_consistency(
    curr_fill_bgr: np.ndarray,
    curr_labels: np.ndarray,
    prev_fill_bgr: np.ndarray,
    ref_for_align_bgr: np.ndarray,
    min_overlap_pixels: int = 80,
    strength: float = 0.75,
):
    if prev_fill_bgr is None or curr_labels is None:
        return curr_fill_bgr

    strength = float(np.clip(strength, 0.0, 1.0))

    prev_aligned = align_to_reference(prev_fill_bgr, ref_for_align_bgr)

    out = curr_fill_bgr.copy()

    labels = curr_labels
    max_lab = int(labels.max())
    for lab in range(1, max_lab + 1):
        region = (labels == lab)
        area = int(region.sum())
        if area < min_overlap_pixels:
            continue

        prev_col = region_median_color(prev_aligned, region)
        if prev_col is None:
            continue

        curr_col = region_median_color(curr_fill_bgr, region)
        if curr_col is None:
            continue

        blended = (curr_col.astype(np.float32) * (1.0 - strength) + prev_col.astype(np.float32) * strength)
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        out[region] = blended

    return out
