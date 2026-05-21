"""Shared preprocessing: CLAHE enhancement and auto-inversion."""
from __future__ import annotations

import cv2
import numpy as np


def _quick_blob_count(img: np.ndarray) -> int:
    """Fast blob count for auto-inversion detection."""
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 500
    params.maxArea = 5000
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(params)
    return len(detector.detect(img))


def enhance_and_invert(
    gray: np.ndarray,
    mask: np.ndarray,
    clahe_clip: float = 10.0,
    tile_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """CLAHE contrast enhancement, then auto-detect whether to invert.

    For light beads on light background: invert (beads become dark blobs).
    For dark beads on light background: skip inversion (already dark blobs).

    Returns (enhanced_masked, processed_masked) where processed is
    inverted or not depending on auto-detection.
    """
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(tile_size, tile_size))
    enhanced = clahe.apply(gray)
    enhanced_masked = cv2.bitwise_and(enhanced, enhanced, mask=mask)

    inverted = cv2.bitwise_not(enhanced_masked)
    inverted_masked = cv2.bitwise_and(inverted, inverted, mask=mask)

    # Auto-detect: try both, pick the one with more blob detections
    count_inv = _quick_blob_count(inverted_masked)
    count_raw = _quick_blob_count(enhanced_masked)

    if count_raw > count_inv:
        # Beads are already dark (e.g. black beads) — no inversion needed
        return enhanced_masked, enhanced_masked
    else:
        # Beads are light (e.g. white/transparent) — invert
        return enhanced_masked, inverted_masked


def subtract_background(
    gray: np.ndarray,
    ref_gray: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Background subtraction: abs(target - ref) within mask, normalized.

    Returns difference image (bright = bead signal) masked to container region.
    Normalized to full 0-255 range for maximum contrast.
    """
    diff = cv2.absdiff(gray, ref_gray)
    diff_masked = cv2.bitwise_and(diff, diff, mask=mask)
    # Normalize to full range within mask
    region = diff_masked[mask > 0]
    if len(region) > 0 and region.max() > 0:
        diff_masked = cv2.normalize(diff_masked, None, 0, 255, cv2.NORM_MINMAX)
        diff_masked = cv2.bitwise_and(diff_masked, diff_masked, mask=mask)
    return diff_masked
