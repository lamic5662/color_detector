import cv2
import numpy as np


def align_to_reference(moving_bgr: np.ndarray, ref_bgr: np.ndarray):
    ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    mov_g = cv2.cvtColor(moving_bgr, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5)

    try:
        cv2.findTransformECC(ref_g, mov_g, warp, cv2.MOTION_TRANSLATION, criteria)
        aligned = cv2.warpAffine(
            moving_bgr, warp, (ref_bgr.shape[1], ref_bgr.shape[0]),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        return aligned
    except cv2.error:
        return cv2.resize(moving_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
