import cv2
import numpy as np

# ---------- Base fill ----------
def build_line_mask(lineart_bgr: np.ndarray, thresh: int = 80, expand_px: int = 2):
    gray = cv2.cvtColor(lineart_bgr, cv2.COLOR_BGR2GRAY)
    line = (gray < thresh).astype(np.uint8) * 255
    if expand_px > 0:
        k = 2 * expand_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        line = cv2.dilate(line, kernel, iterations=1)
    return line

def inside_character_mask(line_mask_u8: np.ndarray):
    h, w = line_mask_u8.shape[:2]
    inv = cv2.bitwise_not(line_mask_u8)

    flood = inv.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 0)

    inside = (flood > 0).astype(np.uint8) * 255
    return inside

def dominant_color_bgr(pixels: np.ndarray):
    if pixels.shape[0] == 0:
        return np.array([255, 255, 255], dtype=np.uint8)
    med = np.median(pixels, axis=0)
    return np.clip(med, 0, 255).astype(np.uint8)

def autofill_from_model(
    lineart_bgr: np.ndarray,
    model_bgr: np.ndarray,
    line_thresh: int = 80,
    line_expand: int = 2,
    min_region_area: int = 30,
):
    h, w = lineart_bgr.shape[:2]
    line = build_line_mask(lineart_bgr, thresh=line_thresh, expand_px=line_expand)
    inside = inside_character_mask(line)

    regions = cv2.bitwise_and(inside, cv2.bitwise_not(line))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(regions, connectivity=8)

    out = np.ones((h, w, 3), dtype=np.uint8) * 255
    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area < min_region_area:
            continue
        region_mask = (labels == lab)
        color = dominant_color_bgr(model_bgr[region_mask])
        out[region_mask] = color

    out[line == 255] = (0, 0, 0)
    return out, line, inside

def _model_edge_barrier(model_bgr: np.ndarray, inside_u8: np.ndarray, low: int = 30, high: int = 90, dilate_px: int = 1):
    gray = cv2.cvtColor(model_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low, high)

    if dilate_px > 0:
        k = 2 * dilate_px + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        edges = cv2.dilate(edges, ker, iterations=1)

    edges = cv2.bitwise_and(edges, inside_u8)
    return edges


def _region_color_mixed(model_bgr: np.ndarray, region_mask: np.ndarray, std_thresh: float = 18.0):
    px = model_bgr[region_mask]
    if px.shape[0] < 50:
        return False
    std = np.std(px.astype(np.float32), axis=0)
    return float(np.max(std)) > float(std_thresh)


def _split_region_by_model_kmeans(model_bgr: np.ndarray, region_mask: np.ndarray, k: int = 2):
    coords = np.argwhere(region_mask)
    if coords.shape[0] < 200:
        return [region_mask]

    pixels = model_bgr[region_mask].astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()

    submasks = []
    for ci in range(k):
        sub = np.zeros(region_mask.shape, dtype=bool)
        sub_coords = coords[labels == ci]
        if sub_coords.size == 0:
            continue
        sub[sub_coords[:, 0], sub_coords[:, 1]] = True

        sub_u8 = sub.astype(np.uint8) * 255
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sub_u8, connectivity=8)
        for l in range(1, n):
            if stats[l, cv2.CC_STAT_AREA] >= 30:
                submasks.append(lab == l)

    return submasks if submasks else [region_mask]


def autofill_from_model_leak_safe(
    lineart_bgr: np.ndarray,
    model_bgr: np.ndarray,
    line_thresh: int = 80,
    line_expand_start: int = 2,
    line_expand_max: int = 6,
    min_region_area: int = 30,
    use_model_edges: bool = True,
    edge_low: int = 30,
    edge_high: int = 90,
    edge_dilate_px: int = 1,
    mixed_std_thresh: float = 18.0,
    mixed_split_k: int = 2,
):
    best = None
    best_score = 1e18

    for expand_px in range(int(line_expand_start), int(line_expand_max) + 1):
        line_u8 = build_line_mask(lineart_bgr, thresh=int(line_thresh), expand_px=expand_px)
        inside_u8 = inside_character_mask(line_u8)

        barrier = line_u8.copy()
        if use_model_edges:
            edges_u8 = _model_edge_barrier(
                model_bgr,
                inside_u8,
                low=int(edge_low),
                high=int(edge_high),
                dilate_px=int(edge_dilate_px),
            )
            barrier = cv2.bitwise_or(barrier, edges_u8)

        fillable2 = cv2.bitwise_and(inside_u8, cv2.bitwise_not(barrier))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fillable2, connectivity=8)

        out = np.ones_like(model_bgr) * 255
        mixed_count = 0
        total_regions = 0

        for lab in range(1, n):
            area = stats[lab, cv2.CC_STAT_AREA]
            if area < int(min_region_area):
                continue
            total_regions += 1
            region = (labels == lab)

            if _region_color_mixed(model_bgr, region, std_thresh=float(mixed_std_thresh)):
                mixed_count += 1
                subregions = _split_region_by_model_kmeans(model_bgr, region, k=int(mixed_split_k))
                for sub in subregions:
                    color = dominant_color_bgr(model_bgr[sub])
                    out[sub] = color
            else:
                color = dominant_color_bgr(model_bgr[region])
                out[region] = color

        out[line_u8 == 255] = (0, 0, 0)

        score = (mixed_count * 1000) - total_regions

        if score < best_score:
            best_score = score
            best = (out, line_u8, inside_u8, expand_px, labels)

        if mixed_count == 0 and total_regions > 50:
            break

    if best is None:
        out, line_u8, inside_u8 = autofill_from_model(
            lineart_bgr,
            model_bgr,
            line_thresh=line_thresh,
            line_expand=line_expand_start,
            min_region_area=min_region_area,
        )
        fillable = cv2.bitwise_and(inside_u8, cv2.bitwise_not(line_u8))
        _, labels, _, _ = cv2.connectedComponentsWithStats(fillable, connectivity=8)
        return out, line_u8, inside_u8, line_expand_start, labels

    return best

# ---------- Tone application ----------
def _apply_value_shift(bgr_img: np.ndarray, mask_u8: np.ndarray, delta_v: int):
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV).astype(np.int16)
    H, S, V = cv2.split(hsv)

    sel = (mask_u8 == 255)
    V[sel] = np.clip(V[sel] + int(delta_v), 0, 255)

    hsv2 = cv2.merge([H, S, V]).astype(np.uint8)
    return cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)

def apply_tones_from_guides(
    base_bgr: np.ndarray,
    shadow_expected_u8: np.ndarray | None,
    dark_expected_u8: np.ndarray | None,
    sun_expected_u8: np.ndarray | None,
    line_mask_u8: np.ndarray | None = None,
    inside_mask_u8: np.ndarray | None = None,
    shadow_darken_v: int = 25,
    dark_shadow_darken_v: int = 45,
    sunlight_brighten_v: int = 25,
):
    h, w = base_bgr.shape[:2]

    shadow = shadow_expected_u8 if shadow_expected_u8 is not None else np.zeros((h, w), dtype=np.uint8)
    dark = dark_expected_u8 if dark_expected_u8 is not None else np.zeros((h, w), dtype=np.uint8)
    sun = sun_expected_u8 if sun_expected_u8 is not None else np.zeros((h, w), dtype=np.uint8)

    if inside_mask_u8 is not None:
        inside = inside_mask_u8 == 255
        shadow = (shadow == 255) & inside
        dark = (dark == 255) & inside
        sun = (sun == 255) & inside
    else:
        shadow = shadow == 255
        dark = dark == 255
        sun = sun == 255

    sun_m = sun
    dark_m = dark & (~sun_m)
    shadow_m = shadow & (~sun_m) & (~dark_m)

    sun_u8 = sun_m.astype(np.uint8) * 255
    dark_u8 = dark_m.astype(np.uint8) * 255
    shadow_u8 = shadow_m.astype(np.uint8) * 255

    if line_mask_u8 is not None:
        sel = (line_mask_u8 == 255)
        sun_u8[sel] = 0
        dark_u8[sel] = 0
        shadow_u8[sel] = 0

    out = base_bgr.copy()
    out = _apply_value_shift(out, shadow_u8, -abs(int(shadow_darken_v)))
    out = _apply_value_shift(out, dark_u8, -abs(int(dark_shadow_darken_v)))
    out = _apply_value_shift(out, sun_u8, +abs(int(sunlight_brighten_v)))

    if line_mask_u8 is not None:
        out[line_mask_u8 == 255] = (0, 0, 0)

    return out, shadow_u8, dark_u8, sun_u8
