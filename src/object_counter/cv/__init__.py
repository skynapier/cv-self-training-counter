"""Module 1: CV-based auto-labeling using blob detection."""

from object_counter.cv.container import isolate_container
from object_counter.cv.preprocessing import enhance_and_invert
from object_counter.cv.blob_detector import method_blob_detector
from object_counter.cv.generate_labels import auto_label

__all__ = [
    "isolate_container",
    "enhance_and_invert",
    "method_blob_detector",
    "auto_label",
]
