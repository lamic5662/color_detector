"""Core utilities for the color checker tool."""

from .align import align_to_reference
from .crop import auto_crop_roi, paste_mask_back
from .guide_masks import guide_to_expected_mask_robust
from .holes import detect_enclosed_holes_mask
from .line_mask import build_line_ignore_mask
from .palette_check import build_palette_from_model, check_colors
from .tone_guides import (
    compare_expected_actual,
    detect_actual_tone_mask,
    dilate_mask,
    enforce_priority_masks,
    model_to_base_mask,
)
from .white_dots import (
    apply_pattern_highlight,
    apply_two_pattern_overlay,
    detect_white_dots_mask,
)
from .autofix import fill_holes_from_reference, apply_fix_pattern_overlay

__all__ = [
    "align_to_reference",
    "auto_crop_roi",
    "paste_mask_back",
    "guide_to_expected_mask_robust",
    "detect_enclosed_holes_mask",
    "build_line_ignore_mask",
    "build_palette_from_model",
    "check_colors",
    "model_to_base_mask",
    "detect_actual_tone_mask",
    "compare_expected_actual",
    "dilate_mask",
    "enforce_priority_masks",
    "detect_white_dots_mask",
    "apply_pattern_highlight",
    "apply_two_pattern_overlay",
    "fill_holes_from_reference",
    "apply_fix_pattern_overlay",
]
