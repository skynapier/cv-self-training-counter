"""Self-training loop: train -> predict -> merge -> repeat."""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from object_counter.training.train import train_model
from object_counter.training.predict import predict_and_label

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path) -> dict:
    """Load self-training configuration from TOML file."""
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def merge_labels(src_dir: Path, dst_dir: Path) -> int:
    """Merge YOLO labels and images from src into dst.

    Only adds new images (skips if already in dst).
    Returns number of new images added.
    """
    src_img = src_dir / "images"
    src_lbl = src_dir / "labels"
    dst_img = dst_dir / "images"
    dst_lbl = dst_dir / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    added = 0
    for img_path in src_img.iterdir():
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        dst_img_path = dst_img / img_path.name
        if dst_img_path.exists():
            continue

        lbl_path = src_lbl / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        shutil.copy2(img_path, dst_img_path)
        shutil.copy2(lbl_path, dst_lbl / lbl_path.name)
        added += 1

    return added


def self_train(config_path: str | Path) -> dict:
    """Run the self-training loop.

    Each round:
      1. Train YOLO on current labeled data
      2. Predict on new unlabeled images -> YOLO labels
      3. Merge predicted labels into training data
      4. Repeat until max_rounds or no improvement

    Args:
        config_path: Path to train_config.toml

    Returns:
        Dict with keys: rounds_completed, best_model, best_map, history.
    """
    config = load_config(config_path)

    training_cfg = config.get("training", {})
    loop_cfg = config.get("loop", {})

    data_dir = Path(loop_cfg.get("data_dir", "yolo"))
    new_images_dir = Path(loop_cfg.get("new_images_dir", "new_data"))
    max_rounds = loop_cfg.get("max_rounds", 10)
    stop_if_no_improvement = loop_cfg.get("stop_if_no_improvement", True)

    base_model = training_cfg.get("base_model", "yolov8n.pt")
    epochs = training_cfg.get("epochs_per_round", 50)
    imgsz = training_cfg.get("imgsz", 640)
    conf = training_cfg.get("conf_threshold", 0.25)
    device = training_cfg.get("device", None)
    if device == "auto":
        device = None

    history = []
    best_map = 0.0
    best_model = base_model
    no_improve_count = 0

    for round_num in range(1, max_rounds + 1):
        round_start = time.time()
        logger.info(f"=== Round {round_num}/{max_rounds} ===")

        # Step 1: Train
        logger.info(f"Training with {base_model} for {epochs} epochs...")
        try:
            model_path = train_model(
                data_dir=data_dir,
                epochs=epochs,
                imgsz=imgsz,
                base_model=base_model,
                device=device,
            )
        except Exception as e:
            logger.error(f"Training failed: {e}")
            break

        # Check mAP from results
        try:
            from ultralytics import YOLO
            model = YOLO(str(model_path))
            metrics = model.val(verbose=False)
            current_map = float(metrics.box.map50)
        except Exception:
            current_map = 0.0

        round_info = {
            "round": round_num,
            "model": str(model_path),
            "map50": current_map,
            "duration": time.time() - round_start,
        }

        # Check improvement
        if current_map > best_map:
            best_map = current_map
            best_model = str(model_path)
            no_improve_count = 0
            logger.info(f"New best mAP@50: {best_map:.4f}")
        else:
            no_improve_count += 1
            logger.info(f"No improvement ({no_improve_count} rounds)")

        # Step 2: Predict on new images
        if new_images_dir.exists() and any(new_images_dir.iterdir()):
            logger.info(f"Predicting on new images in {new_images_dir}...")
            pred_dir = data_dir / f"predicted_round_{round_num}"
            pred_result = predict_and_label(
                model_path=model_path,
                image_dir=new_images_dir,
                output_dir=pred_dir,
                conf=conf,
                save_labels=True,
                save_visualizations=False,
            )
            round_info["new_predictions"] = pred_result["total_detections"]

            # Step 3: Merge into training data
            added = merge_labels(pred_dir, data_dir)
            round_info["new_images_added"] = added
            logger.info(f"Added {added} new labeled images to training set")
        else:
            logger.info(f"No new images in {new_images_dir}, training on existing data only")
            round_info["new_predictions"] = 0
            round_info["new_images_added"] = 0

        history.append(round_info)

        # Use this round's model as base for next round
        base_model = str(model_path)

        # Stop conditions
        if stop_if_no_improvement and no_improve_count >= 3:
            logger.info(f"Stopping: no improvement for 3 rounds")
            break

        elapsed = time.time() - round_start
        logger.info(f"Round {round_num} complete in {elapsed:.1f}s (mAP@50: {current_map:.4f})")

    return {
        "rounds_completed": len(history),
        "best_model": best_model,
        "best_map": best_map,
        "history": history,
    }
