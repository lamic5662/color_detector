import cv2
import numpy as np


def auto_crop_roi(bgr_img: np.ndarray, bg_thresh: int = 245, padding: int = 40, min_area_ratio: float = 0.0005):
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    fg = (gray < bg_thresh).astype(np.uint8) * 255
    fg = cv2.medianBlur(fg, 3)

    coords = cv2.findNonZero(fg)
    if coords is None:
        return (0, 0, w, h), bgr_img

    x, y, bw, bh = cv2.boundingRect(coords)
    if (bw * bh) < (h * w * min_area_ratio):
        return (0, 0, w, h), bgr_img

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w, x + bw + padding)
    y2 = min(h, y + bh + padding)

    roi = bgr_img[y1:y2, x1:x2].copy()
    return (x1, y1, x2, y2), roi


def paste_mask_back(full_shape_hw, roi_mask_u8: np.ndarray, box):
    H, W = full_shape_hw
    x1, y1, x2, y2 = box
    full = np.zeros((H, W), dtype=np.uint8)
    full[y1:y2, x1:x2] = roi_mask_u8
    return full
