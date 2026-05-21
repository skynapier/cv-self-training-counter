"""Tests for object_counter.blob_detector."""
from __future__ import annotations

import cv2
import numpy as np

from object_counter.blob_detector import method_blob_detector


def test_blob_detector_finds_blobs():
    """Bright dots on medium background become dark blobs after inversion."""
    gray = np.full((400, 400), 120, dtype=np.uint8)
    for x, y in [(80, 80), (200, 80), (320, 80), (140, 200), (260, 200)]:
        cv2.circle(gray, (x, y), 20, 240, -1)
    mask = np.full((400, 400), 255, dtype=np.uint8)
    count, keypoints = method_blob_detector(gray, mask)
    assert count > 0
    assert len(keypoints) == count


def test_blob_detector_empty_mask():
    gray = np.full((100, 100), 128, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    count, keypoints = method_blob_detector(gray, mask)
    assert count == 0
    assert keypoints == []


def test_blob_detector_returns_keypoints():
    """Keypoints should have valid pt and size attributes."""
    gray = np.full((200, 200), 200, dtype=np.uint8)
    cv2.circle(gray, (100, 100), 15, 40, -1)
    mask = np.full((200, 200), 255, dtype=np.uint8)
    count, keypoints = method_blob_detector(gray, mask)
    for kp in keypoints:
        assert hasattr(kp, "pt")
        assert hasattr(kp, "size")
        assert kp.size > 0
