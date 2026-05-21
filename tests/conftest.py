"""Shared test fixtures for object_counter tests."""
from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture
def white_circle_on_gray() -> np.ndarray:
    """400x400 BGR image: gray background (128) with white filled circle (r=120)."""
    img = np.full((400, 400, 3), 128, dtype=np.uint8)
    cv2.circle(img, (200, 200), 120, (255, 255, 255), -1)
    return img


@pytest.fixture
def circular_mask() -> np.ndarray:
    """400x400 binary mask with circle r=100 at center."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.circle(mask, (200, 200), 100, 255, -1)
    return mask


@pytest.fixture
def gray_with_dark_dots() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """200x200 grayscale with 5 known dark circles on bright background.

    Returns (gray_image, positions) where positions are (x, y) centers.
    """
    gray = np.full((200, 200), 200, dtype=np.uint8)
    positions = [(40, 40), (100, 40), (160, 40), (70, 120), (130, 120)]
    for x, y in positions:
        cv2.circle(gray, (x, y), 10, 40, -1)
    return gray, positions


@pytest.fixture
def full_mask_200() -> np.ndarray:
    """200x200 fully white mask."""
    return np.full((200, 200), 255, dtype=np.uint8)
