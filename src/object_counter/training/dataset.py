"""Dataset splitting and YAML generation for YOLO training."""
from __future__ import annotations

import random
import shutil
from pathlib import Path


def split_dataset(
    data_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict:
    """Split images/labels into train/val sets.

    Args:
        data_dir: Directory with images/ and labels/ subdirs.
        val_ratio: Fraction of data to use for validation.
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys: total, train, val.
    """
    data_dir = Path(data_dir)
    img_dir = data_dir / "images"
    lbl_dir = data_dir / "labels"

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for p in img_dir.glob(ext):
            lbl = lbl_dir / f"{p.stem}.txt"
            if lbl.exists():
                images.append(p)

    if not images:
        raise FileNotFoundError(f"No labeled images found in {data_dir}")

    random.seed(seed)
    random.shuffle(images)

    if val_ratio <= 0:
        # Use all images for both train and val (useful with very small datasets)
        train_images = images
        val_images = images
    else:
        n_val = max(1, int(len(images) * val_ratio))
        val_images = images[:n_val]
        train_images = images[n_val:]

    for split, split_images in [("train", train_images), ("val", val_images)]:
        split_img = data_dir / split / "images"
        split_lbl = data_dir / split / "labels"
        split_img.mkdir(parents=True, exist_ok=True)
        split_lbl.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            shutil.copy2(img_path, split_img / img_path.name)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(lbl_path, split_lbl / lbl_path.name)

    return {"total": len(images), "train": len(train_images), "val": len(val_images)}


def create_dataset_yaml(data_dir: str | Path) -> Path:
    """Generate dataset.yaml for ultralytics YOLO training.

    Args:
        data_dir: Dataset directory (must contain train/ and val/ subdirs).

    Returns:
        Path to the generated dataset.yaml.
    """
    data_dir = Path(data_dir)
    classes_file = data_dir / "classes.txt"
    if classes_file.exists():
        names = [l.strip() for l in classes_file.read_text().splitlines() if l.strip()]
    else:
        names = ["bead"]

    yaml_path = data_dir / "dataset.yaml"
    abs_path = data_dir.resolve().as_posix()
    yaml_content = f"""path: {abs_path}
train: train/images
val: val/images

nc: {len(names)}
names: {names}
"""
    yaml_path.write_text(yaml_content)
    return yaml_path
