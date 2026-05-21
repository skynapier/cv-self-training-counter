"""Tests for object_counter.container."""
from __future__ import annotations

import cv2
import numpy as np

from object_counter.container import (
    isolate_container,
    isolate_container_with_reference,
    get_base_mask,
    refine_radial_trim,
    refine_otsu_in_region,
    refine_final_mask,
)


def test_isolate_container_finds_circle(white_circle_on_gray):
    gray, mask, _ = isolate_container(white_circle_on_gray)
    assert gray.ndim == 2
    assert mask.ndim == 2
    # Mask should cover a significant portion (the white circle)
    assert cv2.countNonZero(mask) > 10000


def test_isolate_container_mask_is_binary(white_circle_on_gray):
    _, mask, _ = isolate_container(white_circle_on_gray)
    unique = set(np.unique(mask))
    assert unique <= {0, 255}


def test_isolate_container_fallback_on_uniform():
    """Uniform gray image should trigger fallback to center region."""
    img = np.full((400, 400, 3), 128, dtype=np.uint8)
    gray, mask, _ = isolate_container(img)
    assert cv2.countNonZero(mask) > 0
    # Fallback circle should be at center
    h, w = mask.shape
    assert mask[h // 2, w // 2] == 255


def test_isolate_container_returns_correct_shapes(white_circle_on_gray):
    gray, mask, _ = isolate_container(white_circle_on_gray)
    assert gray.shape == (400, 400)
    assert mask.shape == (400, 400)
    assert gray.dtype == np.uint8
    assert mask.dtype == np.uint8


def test_isolate_container_with_attached_rect():
    """White circle + narrow rect (simulating hand) -> mask center near circle."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(img, (200, 200), 100, (255, 255, 255), -1)
    # Narrow bright rectangle attached to the right (simulates fingers)
    cv2.rectangle(img, (290, 160), (390, 240), (200, 180, 160), -1)
    gray, mask, _ = isolate_container(img)
    assert cv2.countNonZero(mask) > 0
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 200) < 50
    assert abs(ys.mean() - 200) < 50


def test_isolate_container_square():
    """White square container -> mask should cover the square area."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), -1)
    gray, mask, _ = isolate_container(img)
    assert cv2.countNonZero(mask) > 20000
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 200) < 30
    assert abs(ys.mean() - 200) < 30


# --- Step function tests ---


def test_get_base_mask_produces_mask():
    """get_base_mask should produce a valid binary mask."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(img, (200, 200), 100, (255, 255, 255), -1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = get_base_mask(gray)
    assert cv2.countNonZero(mask) > 0
    unique = set(np.unique(mask))
    assert unique <= {0, 255}


def test_radial_trim_removes_protrusion():
    """Radial trim should clip hand-like protrusions."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(img, (200, 200), 100, (255, 255, 255), -1)
    cv2.rectangle(img, (290, 180), (390, 220), (255, 255, 255), -1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    base_mask = get_base_mask(gray)

    trimmed = refine_radial_trim(img, gray, base_mask)
    # Should be smaller than base (protrusion removed)
    assert cv2.countNonZero(trimmed) <= cv2.countNonZero(base_mask)
    # Center should still be in mask
    assert trimmed[200, 200] == 255


def test_otsu_in_region():
    """Second Otsu should keep bright pixels within region."""
    gray = np.full((200, 200), 100, dtype=np.uint8)
    # Bright region
    gray[50:150, 50:150] = 220
    # Dark patch within region (simulating hand)
    gray[80:120, 80:120] = 60

    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50:150, 50:150] = 255

    refined = refine_otsu_in_region(gray, mask)
    # Bright pixels should be kept
    assert refined[60, 60] == 255
    # Dark patch should be excluded
    assert refined[100, 100] == 0


def test_rectangle_container():
    """Rectangle container should be found."""
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), -1)
    gray, mask, _ = isolate_container(img)
    assert cv2.countNonZero(mask) > 20000
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 200) < 30
    assert abs(ys.mean() - 200) < 30


# --- Reference-based isolation tests ---


def test_reference_no_shift():
    """Reference and target at same position, no foreign objects."""
    ref = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(ref, (200, 200), 100, (255, 255, 255), -1)

    target = ref.copy()
    cv2.circle(target, (180, 180), 5, (40, 40, 40), -1)
    cv2.circle(target, (220, 210), 5, (40, 40, 40), -1)

    gray, mask, _ = isolate_container_with_reference(target, ref)
    assert cv2.countNonZero(mask) > 5000
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 200) < 30
    assert abs(ys.mean() - 200) < 30


def test_reference_with_hand():
    """Reference clean, target has hand-like rectangle — hand excluded."""
    ref = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(ref, (200, 200), 100, (255, 255, 255), -1)

    target = ref.copy()
    cv2.rectangle(target, (290, 160), (390, 240), (120, 160, 200), -1)

    gray, mask, _ = isolate_container_with_reference(target, ref)
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 200) < 30


def test_reference_with_shift():
    """Container shifted between reference and target — mask follows target."""
    ref = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(ref, (200, 200), 100, (255, 255, 255), -1)

    target = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.circle(target, (220, 210), 100, (255, 255, 255), -1)

    gray, mask, _ = isolate_container_with_reference(target, ref)
    assert cv2.countNonZero(mask) > 5000
    ys, xs = np.where(mask > 0)
    assert abs(xs.mean() - 220) < 30
    assert abs(ys.mean() - 210) < 30


def test_reference_returns_correct_types():
    """Return types match isolate_container contract."""
    ref = np.full((300, 300, 3), 80, dtype=np.uint8)
    cv2.circle(ref, (150, 150), 80, (255, 255, 255), -1)
    target = ref.copy()

    gray, mask, _ = isolate_container_with_reference(target, ref)
    assert gray.ndim == 2
    assert mask.ndim == 2
    assert gray.dtype == np.uint8
    assert mask.dtype == np.uint8
    unique = set(np.unique(mask))
    assert unique <= {0, 255}
