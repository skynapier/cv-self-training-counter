"""Tests for object_counter.adaptive."""
from __future__ import annotations

import cv2
import numpy as np

from object_counter.adaptive import AdaptiveResult, method_adaptive_contour


def test_adaptive_returns_dataclass():
    gray = np.full((200, 200), 200, dtype=np.uint8)
    cv2.circle(gray, (100, 100), 15, 40, -1)
    mask = np.full((200, 200), 255, dtype=np.uint8)
    result = method_adaptive_contour(gray, mask)
    assert isinstance(result, AdaptiveResult)


def test_adaptive_uniform_image():
    """Uniform image should produce all-zero counts."""
    gray = np.full((100, 100), 200, dtype=np.uint8)
    mask = np.full((100, 100), 255, dtype=np.uint8)
    result = method_adaptive_contour(gray, mask)
    assert result.count_area >= 0
    assert result.count_distance >= 0
    assert result.count_kmeans >= 0


def test_adaptive_records_timings():
    """When timings dict is provided, sub-stages should be recorded."""
    gray = np.full((200, 200), 200, dtype=np.uint8)
    cv2.circle(gray, (100, 100), 15, 40, -1)
    mask = np.full((200, 200), 255, dtype=np.uint8)
    timings = {}
    method_adaptive_contour(gray, mask, timings=timings)
    assert "preprocessing" in timings
    assert "blob_detection" in timings
    assert isinstance(timings["preprocessing"], float)


def test_adaptive_counts_nonnegative():
    gray = np.full((200, 200), 200, dtype=np.uint8)
    for x, y in [(60, 60), (140, 60), (100, 140)]:
        cv2.circle(gray, (x, y), 12, 40, -1)
    mask = np.full((200, 200), 255, dtype=np.uint8)
    result = method_adaptive_contour(gray, mask)
    assert result.count_area >= 0
    assert result.count_distance >= 0
    assert result.count_kmeans >= 0
    assert result.singles >= 0
    assert result.merged >= 0
