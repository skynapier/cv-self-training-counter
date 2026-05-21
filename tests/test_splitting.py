"""Tests for object_counter.splitting — pure functions, bulk of tests."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from object_counter.splitting import (
    detect_blobs_relaxed,
    estimate_bead_size,
    split_by_area,
    split_by_distance_peaks,
    split_by_kmeans,
)


# --- split_by_area ---

def test_split_by_area_single():
    assert split_by_area(100, 100) == 1


def test_split_by_area_double():
    assert split_by_area(200, 100) == 2


def test_split_by_area_rounds():
    # Python banker's rounding: round(2.5) = 2, round(3.5) = 4
    assert split_by_area(250, 100) == 2
    assert split_by_area(350, 100) == 4


def test_split_by_area_minimum():
    """Should never return 0, even for tiny areas."""
    assert split_by_area(10, 100) == 1
    assert split_by_area(1, 1000) == 1


def test_split_by_area_large():
    assert split_by_area(500, 100) == 5


# --- estimate_bead_size ---

def test_estimate_bead_size_uniform():
    sizes = [100.0] * 20
    median, low, high = estimate_bead_size(sizes)
    assert median == 100.0
    assert low <= 100.0 <= high


def test_estimate_bead_size_with_outliers():
    """Outliers should not shift the median much."""
    sizes = [100.0] * 50 + [500.0] * 3
    median, low, high = estimate_bead_size(sizes)
    assert 90.0 <= median <= 110.0


def test_estimate_bead_size_returns_floats():
    sizes = [50.0, 60.0, 55.0, 52.0]
    median, low, high = estimate_bead_size(sizes)
    assert isinstance(median, float)
    assert isinstance(low, float)
    assert isinstance(high, float)


def test_estimate_bead_size_range_order():
    sizes = [80.0, 90.0, 100.0, 110.0, 120.0]
    median, low, high = estimate_bead_size(sizes)
    assert low <= median <= high


# --- split_by_distance_peaks ---

def test_split_by_distance_peaks_two_blobs():
    """Two adjacent dark circles should produce 2 peaks."""
    img = np.full((100, 100), 200, dtype=np.uint8)
    cv2.circle(img, (30, 50), 15, 40, -1)
    cv2.circle(img, (70, 50), 15, 40, -1)
    # Invert so circles become bright
    inverted = cv2.bitwise_not(img)
    centers = split_by_distance_peaks(50, 50, 45, inverted, 10)
    assert len(centers) >= 2


def test_split_by_distance_peaks_empty():
    """All-black region should return empty list."""
    img = np.zeros((50, 50), dtype=np.uint8)
    centers = split_by_distance_peaks(25, 25, 20, img, 5)
    assert centers == []


def test_split_by_distance_peaks_single_blob():
    """One circle should produce at least 1 peak."""
    img = np.zeros((80, 80), dtype=np.uint8)
    cv2.circle(img, (40, 40), 20, 255, -1)
    centers = split_by_distance_peaks(40, 40, 25, img, 10)
    assert len(centers) >= 1


# --- split_by_kmeans ---

def test_split_by_kmeans_correct_count():
    """Three clusters should return 3 centers."""
    img = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(img, (25, 25), 10, 255, -1)
    cv2.circle(img, (75, 25), 10, 255, -1)
    cv2.circle(img, (50, 75), 10, 255, -1)
    centers = split_by_kmeans(50, 50, 45, img, 3)
    assert len(centers) == 3


def test_split_by_kmeans_insufficient_points():
    """Fewer foreground pixels than k should return empty list."""
    img = np.zeros((50, 50), dtype=np.uint8)
    img[25, 25] = 255  # single pixel
    centers = split_by_kmeans(25, 25, 20, img, 10)
    assert centers == []


def test_split_by_kmeans_empty_region():
    img = np.zeros((50, 50), dtype=np.uint8)
    centers = split_by_kmeans(25, 25, 20, img, 3)
    assert centers == []


# --- detect_blobs_relaxed ---

def test_detect_blobs_relaxed_finds_blobs():
    """Bright dots on medium bg → after inversion become dark blobs for detector."""
    gray = np.full((400, 400), 120, dtype=np.uint8)
    for x, y in [(80, 80), (200, 80), (320, 80), (140, 200), (260, 200)]:
        cv2.circle(gray, (x, y), 20, 240, -1)
    mask = np.full((400, 400), 255, dtype=np.uint8)
    inverted = cv2.bitwise_not(gray)
    inverted = cv2.bitwise_and(inverted, inverted, mask=mask)
    keypoints = detect_blobs_relaxed(gray, mask, inverted)
    assert len(keypoints) >= 3


def test_detect_blobs_relaxed_empty_mask():
    gray = np.full((100, 100), 128, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    inverted = np.zeros((100, 100), dtype=np.uint8)
    keypoints = detect_blobs_relaxed(gray, mask, inverted)
    assert len(keypoints) == 0
