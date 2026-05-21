"""Method 1: SimpleBlobDetector for counting round objects."""
from __future__ import annotations

import cv2
import numpy as np

from object_counter.cv.preprocessing import enhance_and_invert


def method_blob_detector(
    gray: np.ndarray,
    mask: np.ndarray,
) -> tuple[int, list[cv2.KeyPoint]]:
    """Detect beads using SimpleBlobDetector on inverted CLAHE image.

    Returns (count, keypoints).
    """
    _, inverted = enhance_and_invert(gray, mask)

    # Dynamic area bounds based on mask size
    mask_area = int(cv2.countNonZero(mask))
    min_area = max(30, int(mask_area * 0.0003))
    max_area = max(500, int(mask_area * 0.05))

    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 10
    params.maxThreshold = 200
    params.thresholdStep = 5

    params.filterByArea = True
    params.minArea = min_area
    params.maxArea = max_area

    params.filterByCircularity = True
    params.minCircularity = 0.3

    params.filterByConvexity = True
    params.minConvexity = 0.4

    params.filterByInertia = True
    params.minInertiaRatio = 0.2

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = list(detector.detect(inverted))

    return len(keypoints), keypoints
