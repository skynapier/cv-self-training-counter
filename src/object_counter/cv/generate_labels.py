"""Generate YOLO labels from blob detector results."""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from object_counter.cv.container import isolate_container
from object_counter.cv.blob_detector import method_blob_detector


def find_ref_image(data_dir: Path) -> Path | None:
    """Find the best reference image in the directory."""
    for name in ["ref-2.jpg", "ref-1.jpg", "ref.jpg"]:
        p = data_dir / name
        if p.exists():
            return p
    return None


def find_images(data_dir: Path) -> list[Path]:
    """Find all non-reference images in directory."""
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in sorted(data_dir.glob(ext)):
            if not p.stem.startswith("ref"):
                images.append(p)
    return images


def keypoints_to_yolo(
    keypoints: list[cv2.KeyPoint],
    img_w: int,
    img_h: int,
    class_id: int = 0,
) -> list[str]:
    """Convert keypoints to YOLO format lines: class cx cy w h (normalized)."""
    lines = []
    for kp in keypoints:
        cx = kp.pt[0] / img_w
        cy = kp.pt[1] / img_h
        w = kp.size / img_w
        h = kp.size / img_h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def auto_label(
    image_dir: str | Path,
    output_dir: str | Path,
    ref_path: str | Path | None = None,
    class_names: list[str] | None = None,
) -> dict:
    """Generate YOLO labels from M1 blob detector for all images in a directory.

    Args:
        image_dir: Directory containing images to label.
        output_dir: Output directory (will create images/ and labels/ subdirs).
        ref_path: Optional reference image path. Auto-detected if None.
        class_names: List of class names. Defaults to ["bead"].

    Returns:
        Dict with keys: images (int), total_boxes (int), per_image (dict[str, int]).
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    if class_names is None:
        class_names = ["bead"]

    # Find reference image
    ref_img = None
    if ref_path:
        ref_img = cv2.imread(str(ref_path))
    else:
        auto_ref = find_ref_image(image_dir)
        if auto_ref:
            ref_img = cv2.imread(str(auto_ref))

    # Find images
    images = find_images(image_dir)
    if not images:
        return {"images": 0, "total_boxes": 0, "per_image": {}}

    # Create output dirs
    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Write classes file
    (output_dir / "classes.txt").write_text("\n".join(class_names) + "\n")

    total_boxes = 0
    per_image = {}

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        gray, mask, _ = isolate_container(img, ref_img=ref_img)
        count, keypoints = method_blob_detector(gray, mask)
        lines = keypoints_to_yolo(keypoints, w, h)

        # Save label file
        lbl_file = lbl_dir / f"{img_path.stem}.txt"
        lbl_file.write_text("\n".join(lines) + "\n" if lines else "")

        # Copy image
        shutil.copy2(img_path, img_dir / img_path.name)

        total_boxes += len(lines)
        per_image[img_path.name] = len(lines)

    return {"images": len(images), "total_boxes": total_boxes, "per_image": per_image}
