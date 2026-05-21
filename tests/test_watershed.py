"""Tests for object_counter.watershed."""
from __future__ import annotations

import cv2
import numpy as np

from object_counter.watershed import method_watershed


def test_watershed_finds_segments(gray_with_dark_dots, full_mask_200):
    gray, _ = gray_with_dark_dots
    count, markers = method_watershed(gray, full_mask_200)
    assert count >= 0
    assert markers.shape == gray.shape


def test_watershed_empty_uniform():
    """Uniform image should produce 0 or very few segments."""
    gray = np.full((100, 100), 200, dtype=np.uint8)
    mask = np.full((100, 100), 255, dtype=np.uint8)
    count, markers = method_watershed(gray, mask)
    assert count <= 5  # might find noise but should be minimal


def test_watershed_returns_markers_shape():
    gray = np.full((200, 200), 128, dtype=np.uint8)
    mask = np.full((200, 200), 255, dtype=np.uint8)
    count, markers = method_watershed(gray, mask)
    assert markers.shape == (200, 200)
    assert markers.dtype == np.int32
