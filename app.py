import io
import os
import re
import zipfile
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image

from core.crop import auto_crop_roi, paste_mask_back
from core.align import align_to_reference
from core.line_mask import build_line_ignore_mask
from core.white_dots import detect_white_dots_mask, apply_pattern_highlight, apply_two_pattern_overlay
from core.autofill import autofill_from_model_leak_safe, apply_tones_from_guides
from core.holes import detect_enclosed_holes_mask
from core.palette_check import build_palette_from_model, check_colors
from core.guide_masks import guide_to_expected_mask_robust
from core.tone_guides import model_to_base_mask, detect_actual_tone_mask, compare_expected_actual, dilate_mask, enforce_priority_masks
from core.temporal import apply_temporal_consistency
from core.autofix import fill_holes_from_reference, apply_fix_pattern_overlay

# --------------------- Utils ---------------------

def read_image(uploaded_file):
    raw = uploaded_file.read()
    img_array = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGBA")
            rgba = np.array(pil_img)
            img = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        except Exception as exc:
            raise ValueError("Could not decode image. Use PNG/JPG/TGA.") from exc
    else:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def apply_ignore(mask_u8, ignore_u8):
    out = mask_u8.copy()
    out[ignore_u8 == 255] = 0
    return out


def stem(name: str) -> str:
    return os.path.splitext(name)[0]


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def strip_suffixes(base: str, suffixes):
    nb = normalize(base)
    for suf in suffixes:
        ns = normalize(suf)
        if nb.endswith(ns):
            nb = nb[: -len(ns)]
            return nb
    return nb


def build_guide_map(uploaded_files, suffixes):
    m = {}
    if not uploaded_files:
        return m
    for f in uploaded_files:
        b = stem(f.name)
        key = strip_suffixes(b, suffixes)
        m[key] = f
    return m


def find_guide_for_frame(frame_name: str, guide_map: dict):
    key = normalize(stem(frame_name))
    return guide_map.get(key)


def layer_metrics(expected_u8, missing_u8, extra_u8):
    exp = int((expected_u8 == 255).sum())
    miss = int((missing_u8 == 255).sum())
    ext = int((extra_u8 == 255).sum())
    miss_pct = 0.0 if exp == 0 else (miss / exp) * 100.0
    extra_pct = 0.0 if exp == 0 else (ext / exp) * 100.0
    return exp, miss, miss_pct, ext, extra_pct


def make_summary_text(df, rules: dict):
    total = len(df)
    fail_count = int((df.get("status") == "FAIL").sum()) if "status" in df.columns else 0
    pass_count = total - fail_count

    total_dots = int(df["white_dot_count"].sum()) if "white_dot_count" in df.columns else 0
    total_holes = int(df["hole_count"].sum()) if "hole_count" in df.columns else 0

    rule_lines = "\n".join([f"- {k}: {v}" for k, v in rules.items()])

    worst = df[df["status"] == "FAIL"].copy() if "status" in df.columns else df.copy()
    if len(worst) > 0:
        sort_cols = []
        if "white_dot_count" in df.columns:
            sort_cols.append(("white_dot_count", False))
        if "hole_count" in df.columns:
            sort_cols.append(("hole_count", False))
        if "palette_match_percent" in df.columns:
            sort_cols.append(("palette_match_percent", True))

        if sort_cols:
            worst = worst.sort_values(by=[c for c, _ in sort_cols], ascending=[a for _, a in sort_cols]).head(10)

        worst_lines = []
        for _, r in worst.iterrows():
            worst_lines.append(
                f"- {r.get('file','(unknown)')}: dots={r.get('white_dot_count','?')}, holes={r.get('hole_count','?')}, match={r.get('palette_match_percent','?')}, status={r.get('status','?')}"
            )
        worst_block = "\n".join(worst_lines)
    else:
        worst_block = "(none)"

    text = f"""Color Checker Summary

Frames:
- Total: {total}
- PASS:  {pass_count}
- FAIL:  {fail_count}

Totals:
- White dots (total): {total_dots}
- Holes (total):      {total_holes}

Rules used:
{rule_lines}

Worst frames (top 10):
{worst_block}
"""
    return text


def make_legend_image_bgr(width=1200, height=900):
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX

    def put(text, x, y, scale=0.6, thick=2):
        cv2.putText(img, text, (x, y), font, scale, (0, 0, 0), thick, cv2.LINE_AA)

    def rect(x, y, w, h):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), 2)

    def draw_diag_stripes(x, y, w, h, color, step=10, thickness=2):
        rect(x, y, w, h)
        for t in range(-h, w, step):
            cv2.line(img, (x + t, y), (x + t + h, y + h), color, thickness)

    def draw_checker(x, y, w, h, color, size=10):
        rect(x, y, w, h)
        for yy in range(y, y + h, size):
            for xx in range(x, x + w, size):
                if ((xx - x) // size + (yy - y) // size) % 2 == 0:
                    cv2.rectangle(img, (xx, yy), (xx + size - 1, yy + size - 1), color, -1)

    def draw_cross(x, y, w, h, color, step=10, thickness=2):
        rect(x, y, w, h)
        for t in range(-h, w, step):
            cv2.line(img, (x + t, y), (x + t + h, y + h), color, thickness)
        for t in range(0, w + h, step):
            cv2.line(img, (x + t, y), (x + t - h, y + h), color, thickness)

    put("Legend: Pattern Overlays & Output Files", 20, 40, scale=0.9, thick=2)

    put("A) Fill QA (Coloring mistakes)", 20, 90, scale=0.75, thick=2)
    box_w, box_h = 300, 110
    yA = 115
    xA = [20, 350, 680]
    draw_diag_stripes(xA[0], yA, box_w, box_h, (255, 0, 255))
    put("Holes (missed fill gaps)", xA[0], yA + box_h + 28)
    draw_checker(xA[1], yA, box_w, box_h, (0, 255, 255))
    put("Dots (tiny pinholes)", xA[1], yA + box_h + 28)
    draw_cross(xA[2], yA, box_w, box_h, (255, 255, 0))
    put("Overlap (holes + dots)", xA[2], yA + box_h + 28)

    put("B) Tone QA (Guide vs Final)", 20, 300, scale=0.75, thick=2)
    put("Missing = Expected in guide, but NOT present in final", 20, 330, scale=0.55, thick=1)
    put("Extra   = Present in final, but NOT expected by guide", 20, 352, scale=0.55, thick=1)

    tone_w, tone_h = 260, 90
    x_missing = 20
    x_extra = 20 + tone_w + 40
    put("Missing (stripes)", x_missing, 380)
    put("Extra (checker)", x_extra, 380)

    y_shadow = 400
    y_dark = 520
    y_sun = 640

    draw_diag_stripes(x_missing, y_shadow, tone_w, tone_h, (200, 0, 200))
    draw_checker(x_extra, y_shadow, tone_w, tone_h, (0, 165, 255))
    put("Shadow", 600, y_shadow + 55, scale=0.75, thick=2)

    draw_diag_stripes(x_missing, y_dark, tone_w, tone_h, (160, 0, 160), step=8)
    draw_checker(x_extra, y_dark, tone_w, tone_h, (0, 140, 255), size=12)
    put("Dark Shadow", 560, y_dark + 55, scale=0.75, thick=2)

    draw_diag_stripes(x_missing, y_sun, tone_w, tone_h, (255, 255, 0), step=12)
    draw_checker(x_extra, y_sun, tone_w, tone_h, (255, 0, 255), size=8)
    put("Sunlight / Highlight", 500, y_sun + 55, scale=0.75, thick=2)

    put("C) Output File Naming (inside ZIP)", 20, 780, scale=0.75, thick=2)
    put("• *_issues_pattern.png      → Holes + dots (fill QA)", 20, 815, scale=0.55, thick=1)
    put("• *_color_check.png         → Wrong palette colors (if model)", 20, 838, scale=0.55, thick=1)
    put("• *_shadow_issues.png       → Shadow missing / extra", 20, 861, scale=0.55, thick=1)
    put("• *_dark_shadow_issues.png  → Dark shadow missing / extra", 20, 884, scale=0.55, thick=1)
    put("• *_sunlight_issues.png     → Sunlight / highlight issues", 20, 907, scale=0.55, thick=1)
    return img


def build_zip(image_items, csv_bytes=None, csv_name="color_check_report.csv", include_legend=True, summary_text=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if include_legend:
            legend_bgr = make_legend_image_bgr()
            ok, png = cv2.imencode(".png", legend_bgr)
            if ok:
                zf.writestr("legend_overlay_patterns.png", png.tobytes())

        if summary_text is not None:
            zf.writestr("summary.txt", summary_text.encode("utf-8"))

        for fname, bgr in image_items:
            ok, png = cv2.imencode(".png", bgr)
            if ok:
                zf.writestr(fname, png.tobytes())

        if csv_bytes is not None:
            zf.writestr(csv_name, csv_bytes)

    buf.seek(0)
    return buf.getvalue()

# --------------------- UI ---------------------
st.set_page_config(page_title="Color QA Tool", layout="wide")
st.title("Color QA Tool (Fill + Palette + Tone Guides)")

mode = st.radio("Mode", ["Image mode (single)", "Batch mode (multiple)"], horizontal=True)

st.markdown("### Upload inputs")
colU1, colU2, colU3 = st.columns(3)
with colU1:
    lineart_file = st.file_uploader("Uncolored / Line-art image (recommended)", type=["png", "jpg", "jpeg", "tga"])
with colU2:
    model_file = st.file_uploader("Color model (reference)", type=["png", "jpg", "jpeg", "tga"])
with colU3:
    shadow_guide_file = st.file_uploader("Shadow guide", type=["png", "jpg", "jpeg", "tga"])

colU4, colU5, colU6 = st.columns(3)
with colU4:
    dark_shadow_guide_file = st.file_uploader("Dark shadow guide (optional)", type=["png", "jpg", "jpeg", "tga"])
with colU5:
    sunlight_guide_file = st.file_uploader("Sunlight / highlight guide (optional)", type=["png", "jpg", "jpeg", "tga"])
with colU6:
    st.write("")

st.divider()

# ---------- Settings ----------
st.subheader("Core settings")

c1, c2, c3 = st.columns(3)
with c1:
    use_autocrop = st.checkbox("Auto-crop around character (fast & accurate)", value=True)
    crop_bg_thresh = st.slider("Crop background threshold (near-white)", 200, 255, 245)
    crop_padding = st.slider("Crop padding (px)", 0, 200, 40)

with c2:
    align_inputs = st.checkbox("Auto-align guides to model (fix small shifts)", value=True)
    guide_near_white = st.slider("Guide near-white threshold", 200, 255, 245)
    guide_min_sat = st.slider("Guide min saturation", 0, 120, 25)

with c3:
    line_dark_thresh = st.slider("Line-art dark threshold", 20, 200, 80)
    line_expand_px = st.slider("Ignore around lines (px)", 0, 6, 2)
    boundary_tol_px = st.slider("Guide boundary tolerance (px)", 0, 6, 1)

st.subheader("Fill QA (dots + holes)")
d1, d2, d3, d4 = st.columns(4)
with d1:
    white_thresh = st.slider("Dot near-white threshold", 200, 255, 245)
with d2:
    min_blob_area = st.slider("Min dot area", 1, 50, 2)
with d3:
    max_blob_area = st.slider("Max dot area", 10, 500, 80)
with d4:
    enable_holes = st.checkbox("Enable enclosed hole detection", value=True)

h1, h2, h3, h4 = st.columns(4)
with h1:
    hole_white_thresh = st.slider("Hole near-white threshold", 200, 255, 245)
with h2:
    min_hole_area = st.slider("Min hole area", 1, 500, 5)
with h3:
    max_hole_area = st.slider("Max hole area", 50, 20000, 2000)
with h4:
    hole_close_px = st.slider("Hole closing strength (px)", 0, 6, 1)

st.subheader("Auto-fill (Base + Tones)")
enable_autofill = st.checkbox("Enable auto-fill", value=True)

af1, af2, af3 = st.columns(3)
with af1:
    af_line_thresh = st.slider("Auto-fill line threshold", 20, 200, 80)
    af_line_expand = st.slider("Auto-fill line gap close (px)", 0, 8, 2)
with af2:
    af_min_region_area = st.slider("Min region area", 5, 500, 30)
with af3:
    st.write("")

st.subheader("Auto tone strength (HSV Value)")
at1, at2, at3 = st.columns(3)
with at1:
    af_shadow_v = st.slider("Shadow darken strength", 0, 80, 25)
with at2:
    af_dark_shadow_v = st.slider("Dark shadow darken strength", 0, 120, 45)
with at3:
    af_sun_v = st.slider("Sunlight brighten strength", 0, 80, 25)

enable_autofix_holes = st.checkbox("Auto-fix enclosed holes (recommended)", value=True)

st.subheader("Palette check (final vs model)")
p1, p2, p3 = st.columns(3)
with p1:
    enable_palette = st.checkbox("Enable palette correctness", value=True)
with p2:
    k_palette = st.slider("Palette colors (K)", 8, 64, 24)
with p3:
    dist_thresh = st.slider("Palette tolerance (distance)", 5, 80, 25)

st.subheader("Tone thresholds (final vs model)")
t1, t2, t3 = st.columns(3)
with t1:
    shadow_darken = st.slider("Shadow darken threshold", 5, 60, 15)
with t2:
    dark_shadow_darken = st.slider("Dark shadow darken threshold", 10, 100, 30)
with t3:
    sunlight_brighten = st.slider("Sunlight brighten threshold", 5, 80, 12)

st.subheader("Pass/Fail rules")
r1, r2, r3 = st.columns(3)
with r1:
    max_allowed_dots = st.number_input("Fail if dots >", min_value=0, value=5, step=1)
    max_allowed_holes = st.number_input("Fail if holes >", min_value=0, value=0, step=1)
with r2:
    min_match_percent = st.number_input("Fail if palette match < (%)", min_value=0.0, max_value=100.0, value=97.0, step=0.5)
with r3:
    fail_missing_pct = st.number_input("Fail if tone MISSING % >", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
    fail_extra_pct = st.number_input("Fail if tone EXTRA % >", min_value=0.0, max_value=100.0, value=1.0, step=0.1)

zip_only_failed = st.checkbox("ZIP only failed frames", value=True)

st.divider()

# --------------------- Processing core ---------------------

def process_one(final_bgr, file_name="frame.png", lineart_override=None, shadow_override=None, dark_override=None, sun_override=None):
    model_bgr = read_image(model_file) if model_file else None
    lineart_bgr = read_image(lineart_override) if lineart_override else (read_image(lineart_file) if lineart_file else None)

    shadow_guide_bgr = read_image(shadow_override) if shadow_override else (read_image(shadow_guide_file) if shadow_guide_file else None)
    dark_guide_bgr = read_image(dark_override) if dark_override else (read_image(dark_shadow_guide_file) if dark_shadow_guide_file else None)
    sun_guide_bgr = read_image(sun_override) if sun_override else (read_image(sunlight_guide_file) if sunlight_guide_file else None)

    ref_for_align = model_bgr if model_bgr is not None else final_bgr
    if align_inputs and ref_for_align is not None:
        if shadow_guide_bgr is not None:
            shadow_guide_bgr = align_to_reference(shadow_guide_bgr, ref_for_align)
        if dark_guide_bgr is not None:
            dark_guide_bgr = align_to_reference(dark_guide_bgr, ref_for_align)
        if sun_guide_bgr is not None:
            sun_guide_bgr = align_to_reference(sun_guide_bgr, ref_for_align)
        if lineart_bgr is not None:
            lineart_bgr = align_to_reference(lineart_bgr, ref_for_align)

    autofill_base = None
    af_line_u8 = None
    af_inside_u8 = None
    autofill_tones = None
    used_expand = None
    labels_map = None
    if enable_autofill and (lineart_bgr is not None) and (model_bgr is not None):
        autofill_base, af_line_u8, af_inside_u8, used_expand, labels_map = autofill_from_model_leak_safe(
            lineart_bgr=lineart_bgr,
            model_bgr=model_bgr,
            line_thresh=int(af_line_thresh),
            line_expand_start=int(af_line_expand),
            line_expand_max=int(af_line_expand),
            min_region_area=int(af_min_region_area),
        )

        expected_shadow_full = None
        expected_dark_full = None
        expected_sun_full = None

        if shadow_guide_bgr is not None:
            expected_shadow_full = guide_to_expected_mask_robust(
                shadow_guide_bgr,
                near_white_v=int(guide_near_white),
                min_saturation=int(guide_min_sat),
            )
        if dark_guide_bgr is not None:
            expected_dark_full = guide_to_expected_mask_robust(
                dark_guide_bgr,
                near_white_v=int(guide_near_white),
                min_saturation=int(guide_min_sat),
            )
        if sun_guide_bgr is not None:
            expected_sun_full = guide_to_expected_mask_robust(
                sun_guide_bgr,
                near_white_v=int(guide_near_white),
                min_saturation=int(guide_min_sat),
            )

        if expected_shadow_full is not None:
            expected_shadow_full = dilate_mask(expected_shadow_full, px=int(boundary_tol_px))
        if expected_dark_full is not None:
            expected_dark_full = dilate_mask(expected_dark_full, px=int(boundary_tol_px))
        if expected_sun_full is not None:
            expected_sun_full = dilate_mask(expected_sun_full, px=int(boundary_tol_px))

        autofill_tones, *_ = apply_tones_from_guides(
            base_bgr=autofill_base,
            shadow_expected_u8=expected_shadow_full,
            dark_expected_u8=expected_dark_full,
            sun_expected_u8=expected_sun_full,
            line_mask_u8=af_line_u8,
            inside_mask_u8=af_inside_u8,
            shadow_darken_v=int(af_shadow_v),
            dark_shadow_darken_v=int(af_dark_shadow_v),
            sunlight_brighten_v=int(af_sun_v),
        )

    crop_source = lineart_bgr if lineart_bgr is not None else final_bgr
    if use_autocrop:
        box, roi = auto_crop_roi(crop_source, bg_thresh=int(crop_bg_thresh), padding=int(crop_padding))
    else:
        h, w = final_bgr.shape[:2]
        box = (0, 0, w, h)
    x1, y1, x2, y2 = box

    if lineart_bgr is not None:
        line_ignore_full = build_line_ignore_mask(lineart_bgr, dark_line_thresh=int(line_dark_thresh), expand_px=int(line_expand_px))
    else:
        line_ignore_full = np.zeros(final_bgr.shape[:2], dtype=np.uint8)

    final_roi = final_bgr[y1:y2, x1:x2]

    dot_count, dots_roi = detect_white_dots_mask(
        final_roi, white_thresh=int(white_thresh), max_blob_area=int(max_blob_area), min_blob_area=int(min_blob_area)
    )

    if enable_holes:
        hole_count, holes_roi = detect_enclosed_holes_mask(
            final_roi,
            hole_white_thresh=int(hole_white_thresh),
            min_hole_area=int(min_hole_area),
            max_hole_area=int(max_hole_area),
            close_px=int(hole_close_px),
        )
    else:
        hole_count, holes_roi = 0, np.zeros(final_roi.shape[:2], dtype=np.uint8)

    dots_full = paste_mask_back(final_bgr.shape[:2], dots_roi, box)
    holes_full = paste_mask_back(final_bgr.shape[:2], holes_roi, box)

    dots_full = apply_ignore(dots_full, line_ignore_full)
    holes_full = apply_ignore(holes_full, line_ignore_full)

    fill_overlay = apply_pattern_highlight(final_bgr, dots_full, holes_full, alpha=0.45, stripe_step=10, stripe_thickness=2, checker_size=6)

    fixed_base = None
    fixed_tones = None
    fix_mask = None
    fix_overlay = None

    if enable_autofix_holes and holes_full is not None and np.any(holes_full == 255):
        ref = None
        line_mask_for_fix = None
        base_target = final_bgr

        if autofill_base is not None:
            ref = autofill_base
            line_mask_for_fix = af_line_u8
            base_target = autofill_base
        elif model_bgr is not None:
            ref = model_bgr
            line_mask_for_fix = line_ignore_full

        if ref is not None:
            fixed_base, fix_mask = fill_holes_from_reference(
                target_bgr=base_target,
                holes_mask_u8=holes_full,
                reference_bgr=ref,
                line_mask_u8=line_mask_for_fix,
            )

            if autofill_tones is not None:
                fixed_tones, _ = fill_holes_from_reference(
                    target_bgr=autofill_tones,
                    holes_mask_u8=holes_full,
                    reference_bgr=ref,
                    line_mask_u8=line_mask_for_fix,
                )
            fix_overlay = apply_fix_pattern_overlay(
                bgr_img=fixed_base,
                fixed_mask_u8=fix_mask,
            )

    palette_match = None
    color_wrong_full = None
    color_overlay = None
    if enable_palette and (model_bgr is not None):
        palette = build_palette_from_model(model_bgr, k=int(k_palette))
        palette_match, wrong_u8, _ignore_u8 = check_colors(
            final_bgr,
            palette,
            dist_thresh=float(dist_thresh),
        )
        color_wrong_full = wrong_u8
        overlay = final_bgr.copy()
        overlay[wrong_u8 == 255] = (0, 0, 0)
        color_overlay = cv2.addWeighted(final_bgr, 0.85, overlay, 0.15, 0)

    tone_results = {}
    base_mask_full = model_to_base_mask(model_bgr, near_white=int(guide_near_white)) if model_bgr is not None else np.ones(final_bgr.shape[:2], dtype=np.uint8) * 255
    base_roi = base_mask_full[y1:y2, x1:x2]

    def process_layer(layer_name, guide_bgr, mode, darken_thr=None, brighten_thr=None, missing_color=(200, 0, 200), extra_color=(0, 165, 255), overlay_name=None):
        if (guide_bgr is None) or (model_bgr is None):
            return None

        guide_roi = guide_bgr[y1:y2, x1:x2]
        model_roi = model_bgr[y1:y2, x1:x2]

        expected = guide_to_expected_mask_robust(
            guide_roi,
            near_white_v=int(guide_near_white),
            min_saturation=int(guide_min_sat),
        )
        expected = dilate_mask(expected, px=int(boundary_tol_px))

        actual = detect_actual_tone_mask(
            final_roi,
            model_roi,
            mode=mode,
            darken_thresh=int(darken_thr) if darken_thr is not None else 15,
            brighten_thresh=int(brighten_thr) if brighten_thr is not None else 12,
            base_mask_u8=base_roi,
        )

        return expected, actual

    shadow_pair = process_layer("shadow", shadow_guide_bgr, "shadow", darken_thr=shadow_darken)
    dark_pair = process_layer("dark_shadow", dark_guide_bgr, "dark_shadow", darken_thr=dark_shadow_darken)
    sun_pair = process_layer("sunlight", sun_guide_bgr, "sunlight", brighten_thr=sunlight_brighten)

    exp_sun = sun_pair[0] if sun_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)
    exp_dark = dark_pair[0] if dark_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)
    exp_shadow = shadow_pair[0] if shadow_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)

    act_sun = sun_pair[1] if sun_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)
    act_dark = dark_pair[1] if dark_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)
    act_shadow = shadow_pair[1] if shadow_pair else np.zeros(final_roi.shape[:2], dtype=np.uint8)

    exp_sun, exp_dark, exp_shadow = enforce_priority_masks(exp_sun, exp_dark, exp_shadow)
    act_sun, act_dark, act_shadow = enforce_priority_masks(act_sun, act_dark, act_shadow)

    def finalize_layer(name, expected_roi_u8, actual_roi_u8, missing_bgr, extra_bgr, overlay_name):
        if (expected_roi_u8 is None) or (actual_roi_u8 is None):
            return None

        missing_roi, extra_roi = compare_expected_actual(expected_roi_u8, actual_roi_u8)

        missing_full = paste_mask_back(final_bgr.shape[:2], missing_roi, box)
        extra_full = paste_mask_back(final_bgr.shape[:2], extra_roi, box)

        missing_full = apply_ignore(missing_full, line_ignore_full)
        extra_full = apply_ignore(extra_full, line_ignore_full)

        exp_full = paste_mask_back(final_bgr.shape[:2], expected_roi_u8, box)
        exp_full = apply_ignore(exp_full, line_ignore_full)
        exp_px, miss_px, miss_pct, ext_px, ext_pct = layer_metrics(exp_full, missing_full, extra_full)

        overlay_img = apply_two_pattern_overlay(
            final_bgr, missing_full, extra_full,
            missing_bgr=missing_bgr,
            extra_bgr=extra_bgr,
            alpha=0.45
        )

        tone_results[name] = {
            "expected_px": exp_px,
            "missing_px": miss_px,
            "missing_pct": round(miss_pct, 3),
            "extra_px": ext_px,
            "extra_pct": round(ext_pct, 3),
            "overlay_name": overlay_name,
            "overlay_img": overlay_img,
        }
        return tone_results[name]

    finalize_layer("shadow", exp_shadow, act_shadow, (200, 0, 200), (0, 165, 255), "shadow_issues")
    finalize_layer("dark_shadow", exp_dark, act_dark, (160, 0, 160), (0, 140, 255), "dark_shadow_issues")
    finalize_layer("sunlight", exp_sun, act_sun, (255, 255, 0), (255, 0, 255), "sunlight_issues")

    fail_by_dots = dot_count > int(max_allowed_dots)
    fail_by_holes = hole_count > int(max_allowed_holes)

    fail_by_palette = False
    if palette_match is not None:
        fail_by_palette = float(palette_match) < float(min_match_percent)

    fail_by_tone = False
    for info in tone_results.values():
        if info["missing_pct"] > float(fail_missing_pct) or info["extra_pct"] > float(fail_extra_pct):
            fail_by_tone = True
            break

    status = "FAIL" if (fail_by_dots or fail_by_holes or fail_by_palette or fail_by_tone) else "PASS"

    return {
        "file": file_name,
        "status": status,
        "dot_count": dot_count,
        "hole_count": hole_count,
        "fill_overlay": fill_overlay,
        "palette_match": None if palette_match is None else round(float(palette_match), 2),
        "color_overlay": color_overlay,
        "tone_results": tone_results,
        "autofill_base": autofill_base,
        "autofill_tones": autofill_tones,
        "autofill_gapclose_px": used_expand,
        "autofill_labels": labels_map,
        "fixed_base": fixed_base,
        "fixed_tones": fixed_tones,
        "fix_mask": fix_mask,
        "fix_overlay": fix_overlay,
    }

# --------------------- Single mode ---------------------
if mode.startswith("Image mode"):
    frame_file = st.file_uploader("Upload FINAL colored image to check (single)", type=["png", "jpg", "jpeg", "tga"])
    if frame_file:
        final_bgr = read_image(frame_file)
        out = process_one(final_bgr, file_name=frame_file.name)

        st.subheader(f"Result: {out['status']}")
        cA, cB = st.columns(2)
        with cA:
            st.image(bgr_to_rgb(final_bgr), caption="Final image", use_container_width=True)
        with cB:
            st.image(bgr_to_rgb(out["fill_overlay"]), caption="Fill QA (holes+dots) overlay", use_container_width=True)

        st.write(f"White dots: **{out['dot_count']}** | Holes: **{out['hole_count']}**")

        if out["palette_match"] is not None and out["color_overlay"] is not None:
            st.write(f"Palette match: **{out['palette_match']}%**")
            st.image(bgr_to_rgb(out["color_overlay"]), caption="Palette issues overlay", use_container_width=True)

        if out.get("autofill_base") is not None:
            st.subheader("Auto-fill results")
            c1, c2 = st.columns(2)
            with c1:
                st.image(bgr_to_rgb(out["autofill_base"]), caption="Auto-fill base (flat)", use_container_width=True)
            with c2:
                st.image(bgr_to_rgb(out["autofill_tones"]), caption="Auto-fill + tones (guides)", use_container_width=True)

        if out.get("fixed_base") is not None:
            st.subheader("Auto-fix (holes filled automatically)")
            c1, c2 = st.columns(2)
            with c1:
                st.image(bgr_to_rgb(out["fixed_base"]), caption="Fixed base", use_container_width=True)
            with c2:
                st.image(bgr_to_rgb(out["fix_overlay"]), caption="Fix overlay (shows changed pixels)", use_container_width=True)

            if out.get("fixed_tones") is not None:
                st.image(bgr_to_rgb(out["fixed_tones"]), caption="Fixed tones", use_container_width=True)

        if out["tone_results"]:
            st.subheader("Tone layer checks")
            for lname, info in out["tone_results"].items():
                st.write(f"**{lname}** — missing {info['missing_pct']}% | extra {info['extra_pct']}%")
                st.image(bgr_to_rgb(info["overlay_img"]), caption=f"{lname} issues overlay", use_container_width=True)

        zip_images = []
        base = frame_file.name.rsplit(".", 1)[0]
        zip_images.append((f"{base}_issues_pattern.png", out["fill_overlay"]))
        if out["color_overlay"] is not None:
            zip_images.append((f"{base}_color_check.png", out["color_overlay"]))
        for lname, info in out["tone_results"].items():
            zip_images.append((f"{base}_{info['overlay_name']}.png", info["overlay_img"]))
            if out.get("autofill_base") is not None:
                zip_images.append((f"{base}_autofill_base.png", out["autofill_base"]))
                zip_images.append((f"{base}_autofill_tones.png", out["autofill_tones"]))
            if out.get("fixed_base") is not None:
                zip_images.append((f"{base}_fixed_base.png", out["fixed_base"]))
                zip_images.append((f"{base}_fix_overlay.png", out["fix_overlay"]))
                if out.get("fixed_tones") is not None:
                    zip_images.append((f"{base}_fixed_tones.png", out["fixed_tones"]))
        if out.get("fixed_base") is not None:
            zip_images.append((f"{base}_fixed_base.png", out["fixed_base"]))
            zip_images.append((f"{base}_fix_overlay.png", out["fix_overlay"]))
            if out.get("fixed_tones") is not None:
                zip_images.append((f"{base}_fixed_tones.png", out["fixed_tones"]))

        df = pd.DataFrame([{
            "file": out["file"],
            "status": out["status"],
            "white_dot_count": out["dot_count"],
            "hole_count": out["hole_count"],
            "palette_match_percent": out["palette_match"],
            "fixed_hole_pixels": int((out["fix_mask"] == 255).sum()) if out.get("fix_mask") is not None else 0,
            **{f"{k}_missing_pct": v["missing_pct"] for k, v in out["tone_results"].items()},
            **{f"{k}_extra_pct": v["extra_pct"] for k, v in out["tone_results"].items()},
        }])
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        rules = {
            "mode": "single",
            "autocrop": use_autocrop,
            "align_inputs": align_inputs,
            "max_allowed_dots": max_allowed_dots,
            "max_allowed_holes": max_allowed_holes,
            "min_match_percent": min_match_percent if model_file else "N/A",
            "tone_missing%_limit": fail_missing_pct,
            "tone_extra%_limit": fail_extra_pct,
        }
        summary_text = make_summary_text(df, rules)

        zip_bytes = build_zip(zip_images, csv_bytes=csv_bytes, summary_text=summary_text)
        st.download_button("Download ZIP (images + CSV + legend + summary)", data=zip_bytes, file_name=f"{base}_results.zip", mime="application/zip")

    else:
        st.info("Upload the final colored image to check.")

# --------------------- Batch mode ---------------------
else:
    frames = st.file_uploader("Upload FINAL colored images (multiple)", type=["png", "jpg", "jpeg", "tga"], accept_multiple_files=True)
    st.markdown("### Batch guide uploads (optional but best for accuracy)")

    g1, g2, g3 = st.columns(3)
    with g1:
        lineart_guides = st.file_uploader(
            "Upload Line-art guides (multiple) — names like frame001_line.png",
            type=["png", "jpg", "jpeg", "tga"],
            accept_multiple_files=True,
        )
    with g2:
        shadow_guides = st.file_uploader(
            "Upload Shadow guides (multiple) — names like frame001_shadow.png",
            type=["png", "jpg", "jpeg", "tga"],
            accept_multiple_files=True,
        )
    with g3:
        dark_shadow_guides = st.file_uploader(
            "Upload Dark shadow guides (multiple) — names like frame001_dark.png",
            type=["png", "jpg", "jpeg", "tga"],
            accept_multiple_files=True,
        )

    sunlight_guides = st.file_uploader(
        "Upload Sunlight/Highlight guides (multiple) — names like frame001_sun.png",
        type=["png", "jpg", "jpeg", "tga"],
        accept_multiple_files=True,
    )
    if frames and len(frames) > 0:
        results = []
        zip_images = []

        line_map = build_guide_map(
            lineart_guides,
            suffixes=["_line", "_lineart", "-line", "-lineart"]
        )
        shadow_map = build_guide_map(
            shadow_guides,
            suffixes=["_shadow", "-shadow"]
        )
        dark_map = build_guide_map(
            dark_shadow_guides,
            suffixes=["_dark", "_darkshadow", "_dark_shadow", "-dark", "-darkshadow", "-dark_shadow"]
        )
        sun_map = build_guide_map(
            sunlight_guides,
            suffixes=["_sun", "_sunlight", "_highlight", "_light", "-sun", "-sunlight", "-highlight", "-light"]
        )

        for f in frames:
            final_bgr = read_image(f)
            line_g = find_guide_for_frame(f.name, line_map)
            sha_g = find_guide_for_frame(f.name, shadow_map)
            dar_g = find_guide_for_frame(f.name, dark_map)
            sun_g = find_guide_for_frame(f.name, sun_map)

            out = process_one(
                final_bgr,
                file_name=f.name,
                lineart_override=line_g,
                shadow_override=sha_g,
                dark_override=dar_g,
                sun_override=sun_g,
            )

            results_row = {
                "file": out["file"],
                "status": out["status"],
                "white_dot_count": out["dot_count"],
                "hole_count": out["hole_count"],
                "palette_match_percent": out["palette_match"],
                "fixed_hole_pixels": int((out["fix_mask"] == 255).sum()) if out.get("fix_mask") is not None else 0,
                "has_lineart_guide": line_g is not None,
                "has_shadow_guide": sha_g is not None,
                "has_dark_shadow_guide": dar_g is not None,
                "has_sunlight_guide": sun_g is not None,
            }

            for lname, info in out["tone_results"].items():
                results_row[f"{lname}_missing_pct"] = info["missing_pct"]
                results_row[f"{lname}_extra_pct"] = info["extra_pct"]

            results.append(results_row)

            include_in_zip = (out["status"] == "FAIL") if zip_only_failed else True
            if include_in_zip:
                base = f.name.rsplit(".", 1)[0]
                zip_images.append((f"{base}_issues_pattern.png", out["fill_overlay"]))
                if out["color_overlay"] is not None:
                    zip_images.append((f"{base}_color_check.png", out["color_overlay"]))
                for lname, info in out["tone_results"].items():
                    zip_images.append((f"{base}_{info['overlay_name']}.png", info["overlay_img"]))

        df = pd.DataFrame(results)

        df["status_sort"] = (df["status"] == "PASS").astype(int)
        df = df.sort_values(by=["status_sort", "white_dot_count", "hole_count"], ascending=[True, False, False]).drop(columns=["status_sort"])

        st.subheader("Batch report")
        st.dataframe(df, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV report", data=csv_bytes, file_name="color_check_report.csv", mime="text/csv")

        rules = {
            "mode": "batch",
            "zip_only_failed": zip_only_failed,
            "autocrop": use_autocrop,
            "align_inputs": align_inputs,
            "max_allowed_dots": max_allowed_dots,
            "max_allowed_holes": max_allowed_holes,
            "min_match_percent": min_match_percent if model_file else "N/A",
            "tone_missing%_limit": fail_missing_pct,
            "tone_extra%_limit": fail_extra_pct,
        }
        summary_text = make_summary_text(df, rules)

        if len(zip_images) > 0:
            zip_bytes = build_zip(zip_images, csv_bytes=csv_bytes, summary_text=summary_text)
            st.download_button("Download ZIP (images + CSV + legend + summary)", data=zip_bytes, file_name="color_check_results.zip", mime="application/zip")
        else:
            st.info("No images in ZIP (everything passed, or ZIP-only-failed is ON).")
    else:
        st.info("Upload multiple final images to begin.")
