"""YOLO prediction with optional YOLO label output."""
from __future__ import annotations

import shutil
from pathlib import Path


def find_images(directory: str | Path) -> list[Path]:
    """Find all images in a directory (excluding ref-* files)."""
    directory = Path(directory)
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for p in sorted(directory.glob(ext)):
            if not p.stem.startswith("ref"):
                images.append(p)
    return images


def predict_and_label(
    model_path: str | Path,
    image_dir: str | Path,
    output_dir: str | Path,
    conf: float = 0.25,
    save_labels: bool = True,
    save_visualizations: bool = True,
) -> dict:
    """Run YOLO prediction and optionally save YOLO-format labels.

    Args:
        model_path: Path to trained YOLO model (.pt file).
        image_dir: Directory of images to predict on.
        output_dir: Output directory for labels and visualizations.
        conf: Confidence threshold.
        save_labels: If True, output YOLO .txt label files + copy images.
        save_visualizations: If True, save annotated images.

    Returns:
        Dict with keys: total_images, total_detections, per_image (dict[str, int]).
    """
    from ultralytics import YOLO
    import cv2

    model = YOLO(str(model_path))
    output_dir = Path(output_dir)
    images = find_images(image_dir)

    if save_labels:
        lbl_dir = output_dir / "labels"
        img_out_dir = output_dir / "images"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        img_out_dir.mkdir(parents=True, exist_ok=True)

    if save_visualizations:
        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)

    total_detections = 0
    per_image = {}

    for img_path in images:
        if not img_path.exists():
            continue

        results = model(str(img_path), conf=conf, verbose=False)
        result = results[0]
        boxes = result.boxes
        count = len(boxes)
        total_detections += count
        per_image[img_path.name] = count

        if save_labels:
            # Write YOLO format label file
            img_h, img_w = result.orig_shape
            lines = []
            for box in boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2 / img_w
                cy = (y1 + y2) / 2 / img_h
                w = (x2 - x1) / img_w
                h = (y2 - y1) / img_h
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            lbl_file = lbl_dir / f"{img_path.stem}.txt"
            lbl_file.write_text("\n".join(lines) + "\n" if lines else "")

            # Copy image
            shutil.copy2(img_path, img_out_dir / img_path.name)

        if save_visualizations:
            vis = result.plot()
            cv2.imwrite(str(vis_dir / f"{img_path.stem}_pred.jpg"), vis)

    return {
        "total_images": len(images),
        "total_detections": total_detections,
        "per_image": per_image,
    }
