"""Offline image augmentation for small datasets.

Generates rotated/flipped copies of images with updated YOLO labels.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np


def _rotate_yolo_boxes(lines: list[str], angle: int) -> list[str]:
    """Rotate YOLO bounding boxes by 90/180/270 degrees."""
    result = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id, cx, cy, w, h = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        if angle == 90:
            new_cx, new_cy, new_w, new_h = 1 - cy, cx, h, w
        elif angle == 180:
            new_cx, new_cy, new_w, new_h = 1 - cx, 1 - cy, w, h
        elif angle == 270:
            new_cx, new_cy, new_w, new_h = cy, 1 - cx, h, w
        else:
            new_cx, new_cy, new_w, new_h = cx, cy, w, h

        result.append(f"{cls_id} {new_cx:.6f} {new_cy:.6f} {new_w:.6f} {new_h:.6f}")
    return result


def _flip_yolo_boxes(lines: list[str], horizontal: bool = True) -> list[str]:
    """Flip YOLO bounding boxes horizontally or vertically."""
    result = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id, cx, cy, w, h = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        if horizontal:
            new_cx, new_cy = 1 - cx, cy
        else:
            new_cx, new_cy = cx, 1 - cy

        result.append(f"{cls_id} {new_cx:.6f} {new_cy:.6f} {w:.6f} {h:.6f}")
    return result


def augment_dataset(
    data_dir: str | Path,
    output_dir: str | Path | None = None,
    rotations: bool = True,
    horizontal_flip: bool = True,
    vertical_flip: bool = False,
) -> dict:
    """Augment a YOLO dataset with rotations and flips.

    Args:
        data_dir: Source directory with images/ and labels/.
        output_dir: Output directory. If None, augments in-place (adds to same dir).
        rotations: Add 90/180/270 degree rotations.
        horizontal_flip: Add horizontal flip.
        vertical_flip: Add vertical flip.

    Returns:
        Dict with keys: original, augmented, total.
    """
    data_dir = Path(data_dir)
    src_img_dir = data_dir / "images"
    src_lbl_dir = data_dir / "labels"

    if output_dir is None:
        dst_img_dir = src_img_dir
        dst_lbl_dir = src_lbl_dir
    else:
        output_dir = Path(output_dir)
        dst_img_dir = output_dir / "images"
        dst_lbl_dir = output_dir / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)
        # Copy originals
        for f in src_img_dir.iterdir():
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                shutil.copy2(f, dst_img_dir / f.name)
        for f in src_lbl_dir.iterdir():
            if f.suffix == ".txt":
                shutil.copy2(f, dst_lbl_dir / f.name)
        # Copy classes.txt if exists
        classes_file = data_dir / "classes.txt"
        if classes_file.exists():
            shutil.copy2(classes_file, output_dir / "classes.txt")

    # Collect source images
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for p in src_img_dir.glob(ext):
            lbl = src_lbl_dir / f"{p.stem}.txt"
            if lbl.exists():
                images.append(p)

    augmented = 0
    transforms = []
    if rotations:
        transforms.extend([("rot90", 90), ("rot180", 180), ("rot270", 270)])
    if horizontal_flip:
        transforms.append(("hflip", "hflip"))
    if vertical_flip:
        transforms.append(("vflip", "vflip"))

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        lines = lbl_path.read_text().strip().splitlines()

        for suffix, transform in transforms:
            aug_name = f"{img_path.stem}_{suffix}{img_path.suffix}"
            aug_lbl_name = f"{img_path.stem}_{suffix}.txt"

            # Skip if already exists
            if (dst_img_dir / aug_name).exists():
                continue

            if transform == "hflip":
                aug_img = cv2.flip(img, 1)
                aug_lines = _flip_yolo_boxes(lines, horizontal=True)
            elif transform == "vflip":
                aug_img = cv2.flip(img, 0)
                aug_lines = _flip_yolo_boxes(lines, horizontal=False)
            else:
                angle = transform
                if angle == 90:
                    aug_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif angle == 180:
                    aug_img = cv2.rotate(img, cv2.ROTATE_180)
                elif angle == 270:
                    aug_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                aug_lines = _rotate_yolo_boxes(lines, angle)

            cv2.imwrite(str(dst_img_dir / aug_name), aug_img)
            (dst_lbl_dir / aug_lbl_name).write_text("\n".join(aug_lines) + "\n" if aug_lines else "")
            augmented += 1

    return {
        "original": len(images),
        "augmented": augmented,
        "total": len(images) + augmented,
    }
