"""YOLO model training."""
from __future__ import annotations

import shutil
from pathlib import Path

from object_counter.training.dataset import split_dataset, create_dataset_yaml


def train_model(
    data_dir: str | Path,
    epochs: int = 100,
    imgsz: int = 640,
    base_model: str = "yolov8s.pt",
    val_split: float = 0.0,
    seed: int = 42,
    patience: int = 50,
    device: str | None = None,
) -> Path:
    """Train a YOLO model on the given dataset.

    Args:
        data_dir: Directory with images/ and labels/ (YOLO format).
        epochs: Number of training epochs.
        imgsz: Input image size.
        base_model: Base model path (pretrained or previous best.pt).
        val_split: Train/val split ratio.
        seed: Random seed.
        patience: Early stopping patience.
        device: Device to use (None for auto, "0" for GPU 0, "cpu" for CPU).

    Returns:
        Path to the best model weights.
    """
    from ultralytics import YOLO

    data_dir = Path(data_dir)

    # Split dataset
    split_dataset(data_dir, val_split, seed)

    # Create dataset.yaml
    yaml_path = create_dataset_yaml(data_dir)

    # Train
    model = YOLO(base_model)
    train_kwargs = dict(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=-1,
        patience=patience,
        save=True,
        plots=True,
    )
    if device is not None:
        train_kwargs["device"] = device

    results = model.train(**train_kwargs)

    # Find the best weights and copy to project root
    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if best_path.exists():
        shutil.copy2(best_path, Path.cwd() / "best.pt")
    return best_path
