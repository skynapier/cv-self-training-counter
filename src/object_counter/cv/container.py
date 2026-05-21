"""Container isolation: dual-Otsu pipeline.

Flow:
  1. First Otsu (full image) -> base_mask (bright region)
  2. Shape constraint -> shape_mask
     - No ref: radial_trim (circular clip)
     - Has ref: align ref mask to target
  3. Second Otsu (within shape_mask) -> refined_mask (container vs hand)
  4. Final refinement: convex hull + shrink
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


# --- Debug helper ---


def _save_debug(debug_dir: Path, name: str, img: np.ndarray, mask: np.ndarray) -> None:
    """Save debug mask and masked image."""
    pixels = cv2.countNonZero(mask)
    print(f"  [{name}] {pixels} mask pixels")
    cv2.imwrite(str(debug_dir / f"debug_{name}.png"), mask)
    masked = cv2.bitwise_and(img, img, mask=mask)
    cv2.imwrite(str(debug_dir / f"debug_{name}_masked.png"), masked)


# --- Step 1: First Otsu ---


def get_base_mask(gray: np.ndarray) -> np.ndarray:
    """Heavy Gaussian blur + Otsu threshold to separate bright container."""
    blurred = cv2.GaussianBlur(gray, (51, 51), 0)
    _, mask = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return mask


# --- Step 2: Shape constraint ---


def refine_radial_trim(
    img: np.ndarray, gray: np.ndarray, base_mask: np.ndarray,
) -> np.ndarray:
    """Iterative radial trimming to remove hand-like protrusions.

    Clips mask to a circle centered on the mask centroid.
    Repeats until the shape is approximately round (low IQR/median).
    """
    angle_bins = 72
    max_iters = 8
    rel_var_threshold = 0.05
    mask = base_mask.copy()
    h, w = gray.shape

    for _ in range(max_iters):
        ys, xs = np.where(mask > 0)
        if len(xs) < 100:
            break
        cx, cy = int(xs.mean()), int(ys.mean())

        radial_max: dict[int, float] = {}
        for y, x in zip(ys[::5], xs[::5]):
            dx, dy = float(x - cx), float(y - cy)
            dist = np.sqrt(dx * dx + dy * dy)
            a = int((np.degrees(np.arctan2(dy, dx)) + 180) / 360 * angle_bins) % angle_bins
            if dist > radial_max.get(a, 0):
                radial_max[a] = dist

        if len(radial_max) < angle_bins // 2:
            break

        radii = sorted(radial_max.values())
        median_r = float(np.median(radii))
        iqr = float(np.percentile(radii, 75)) - float(np.percentile(radii, 25))
        rel_var = iqr / median_r if median_r > 0 else 0

        if rel_var <= rel_var_threshold:
            break

        lower_half = [r for r in radii if r <= median_r]
        lower_median = float(np.median(lower_half))
        cutoff = int(lower_median * 1.15)

        clip = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(clip, (cx, cy), cutoff, 255, -1)
        mask = cv2.bitwise_and(mask, clip)

    return mask


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """Find the largest external contour in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _get_reference_mask(ref_img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Extract container mask from a clean reference image using Otsu.

    Returns (ref_contour, ref_mask).
    """
    gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    base_mask = get_base_mask(gray)
    ref_contour = _largest_contour(base_mask)
    return ref_contour, base_mask


def _align_reference_to_target(
    ref_img: np.ndarray,
    ref_mask: np.ndarray,
    ref_contour: np.ndarray,
    target_img: np.ndarray,
    target_base_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align reference mask to the target image via centroid + scale."""
    h, w = target_img.shape[:2]

    if ref_contour is None:
        return cv2.resize(ref_img, (w, h)), cv2.resize(ref_mask, (w, h))

    if target_base_mask is None:
        target_gray = cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)
        target_base_mask = get_base_mask(target_gray)
    target_contour = _largest_contour(target_base_mask)

    if target_contour is None:
        return cv2.resize(ref_img, (w, h)), cv2.resize(ref_mask, (w, h))

    ref_m = cv2.moments(ref_contour)
    tgt_m = cv2.moments(target_contour)
    if ref_m["m00"] == 0 or tgt_m["m00"] == 0:
        return cv2.resize(ref_img, (w, h)), cv2.resize(ref_mask, (w, h))

    ref_cx = ref_m["m10"] / ref_m["m00"]
    ref_cy = ref_m["m01"] / ref_m["m00"]
    tgt_cx = tgt_m["m10"] / tgt_m["m00"]
    tgt_cy = tgt_m["m01"] / tgt_m["m00"]

    ref_area = cv2.contourArea(ref_contour)
    tgt_area = cv2.contourArea(target_contour)
    if ref_area == 0:
        return cv2.resize(ref_img, (w, h)), cv2.resize(ref_mask, (w, h))
    scale = float(np.sqrt(tgt_area / ref_area))

    M = np.float64([
        [scale, 0, tgt_cx - scale * ref_cx],
        [0, scale, tgt_cy - scale * ref_cy],
    ])

    warped_ref_img = cv2.warpAffine(ref_img, M, (w, h), flags=cv2.INTER_LINEAR)
    warped_ref_mask = cv2.warpAffine(ref_mask, M, (w, h), flags=cv2.INTER_NEAREST)

    return warped_ref_img, warped_ref_mask


def get_shape_mask(
    img: np.ndarray,
    gray: np.ndarray,
    base_mask: np.ndarray,
    ref_img: np.ndarray | None = None,
    debug_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply shape constraint to base mask.

    Without ref: radial_trim (circular fallback).
    With ref: align ref shape mask and intersect with base_mask.

    Returns (shape_mask, warped_ref_img_or_None).
    """
    warped_ref_img = None
    if ref_img is not None:
        h, w = gray.shape
        if ref_img.shape[:2] != (h, w):
            ref_img = cv2.resize(ref_img, (w, h))

        # Radial trim first to get accurate container centroid (without hand)
        trimmed = refine_radial_trim(img, gray, base_mask)

        ref_contour, ref_mask = _get_reference_mask(ref_img)

        if ref_contour is None:
            shape_mask = trimmed
        else:
            warped_ref_img, warped_ref_mask = _align_reference_to_target(
                ref_img, ref_mask, ref_contour, img,
                target_base_mask=trimmed,
            )
            # Use ref shape directly (not intersected with base_mask)
            shape_mask = warped_ref_mask
    else:
        shape_mask = refine_radial_trim(img, gray, base_mask)

    if debug_dir is not None:
        _save_debug(debug_dir, "02_shape", img, shape_mask)

    return shape_mask, warped_ref_img


# --- Step 3: Second Otsu (within shape) ---


def refine_otsu_in_region(gray: np.ndarray, shape_mask: np.ndarray) -> np.ndarray:
    """Run Otsu within shape_mask to separate container (white) from hand (skin).

    Pre-smooths gray with morph close + blur to erase bead shadows,
    so Otsu finds the hand/container boundary instead of bead gaps.
    """
    region_pixels = gray[shape_mask > 0]
    if len(region_pixels) == 0:
        return shape_mask.copy()

    # Morph close fills small dark gaps (bead shadows) in grayscale
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    smoothed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # Gaussian blur further smooths out texture
    smoothed = cv2.GaussianBlur(smoothed, (21, 21), 0)

    smooth_pixels = smoothed[shape_mask > 0]
    threshold, _ = cv2.threshold(
        smooth_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    _, binary = cv2.threshold(smoothed, int(threshold), 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(binary, shape_mask)


# --- Step 4: Final refinement ---


def select_best_contour(gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Find the best contour in mask by solidity * area."""
    h, w = gray.shape
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    best_contour = None
    best_score = 0

    for c in contours:
        area = cv2.contourArea(c)
        area_ratio = area / (h * w)
        if area_ratio < 0.01 or area_ratio > 0.60:
            continue

        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue

        solidity = area / hull_area
        score = solidity * area
        if score > best_score:
            best_score = score
            best_contour = c

    return best_contour


def refine_final_mask(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Select best contour, convex hull, shrink to avoid rim."""
    h, w = gray.shape
    best = select_best_contour(gray, mask)
    if best is None:
        return mask

    hull = cv2.convexHull(best)
    result = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(result, hull, 255)

    shrink_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    result = cv2.erode(result, shrink_kernel, iterations=2)

    return result


# --- Main entry point ---


def isolate_container(
    img: np.ndarray,
    ref_img: np.ndarray | None = None,
    debug_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Dual-Otsu container isolation.

    Step 1: First Otsu (full image) -> base_mask
    Step 2: Shape constraint (radial_trim or ref) -> shape_mask
    Step 3: Second Otsu (within shape) -> refined_mask
    Step 4: Convex hull + shrink -> final_mask

    Returns (gray, mask, warped_ref_gray_or_None).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Step 1: First Otsu
    base_mask = get_base_mask(gray)
    if debug_dir is not None:
        _save_debug(debug_dir, "01_base", img, base_mask)

    # Step 2: Shape constraint
    shape_mask, warped_ref_img = get_shape_mask(
        img, gray, base_mask, ref_img=ref_img, debug_dir=debug_dir,
    )

    # Convert warped ref to grayscale
    warped_ref_gray = None
    if warped_ref_img is not None:
        warped_ref_gray = cv2.cvtColor(warped_ref_img, cv2.COLOR_BGR2GRAY)

    # Step 3: Second Otsu within shape
    refined = refine_otsu_in_region(gray, shape_mask)
    if debug_dir is not None:
        _save_debug(debug_dir, "03_otsu2", img, refined)

    # Morph cleanup
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, open_kernel, iterations=2)

    # Step 4: Final refinement
    final = refine_final_mask(gray, refined)

    # Fallback if empty
    if final is None or cv2.countNonZero(final) == 0:
        final = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(final, (w // 2, h // 2), min(h, w) // 4, 255, -1)

    if debug_dir is not None:
        _save_debug(debug_dir, "99_final", img, final)

    return gray, final, warped_ref_gray


def isolate_container_with_reference(
    img: np.ndarray,
    ref_img: np.ndarray,
    debug_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Reference-based container isolation (convenience wrapper).

    Delegates to isolate_container() with ref_img.
    """
    return isolate_container(img, ref_img=ref_img, debug_dir=debug_dir)
