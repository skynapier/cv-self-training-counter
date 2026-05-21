"""Unified CLI for object-counter."""
from __future__ import annotations

import argparse
import logging
import sys


def cmd_label(args: argparse.Namespace) -> None:
    """Generate YOLO labels from CV blob detector."""
    from object_counter.cv.generate_labels import auto_label

    result = auto_label(
        image_dir=args.dir,
        output_dir=args.output,
        ref_path=args.ref,
    )
    print(f"Done: {result['images']} images, {result['total_boxes']} boxes")
    for name, count in result["per_image"].items():
        print(f"  {name}: {count} boxes")


def cmd_push(args: argparse.Namespace) -> None:
    """Push YOLO labels to Label Studio."""
    from object_counter.studio.push import push_labels

    result = push_labels(
        url=args.url,
        token=args.token,
        project_id=args.project,
        yolo_dir=args.yolo,
        as_predictions=args.as_predictions,
    )
    print(f"Done: {result['pushed']} pushed, {result['skipped']} skipped")
    if result["errors"]:
        for e in result["errors"]:
            print(f"  ERROR: {e}")


def cmd_upload(args: argparse.Namespace) -> None:
    """Upload images to Label Studio."""
    from object_counter.studio.push import upload_images

    result = upload_images(
        url=args.url,
        token=args.token,
        project_id=args.project,
        image_dir=args.dir,
    )
    print(f"Done: {result['uploaded']} uploaded, {result['skipped']} skipped")


def cmd_export(args: argparse.Namespace) -> None:
    """Export annotations from Label Studio as YOLO format."""
    from object_counter.studio.export import export_yolo

    result = export_yolo(
        url=args.url,
        token=args.token,
        project_id=args.project,
        output_dir=args.output,
    )
    print(f"Done: {result['tasks']} tasks, {result['total_boxes']} boxes")


def cmd_train(args: argparse.Namespace) -> None:
    """Train YOLO model."""
    from object_counter.training.train import train_model

    device = args.device if args.device != "auto" else None
    best = train_model(
        data_dir=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        base_model=args.model,
        device=device,
    )
    print(f"Training complete. Best model: {best}")


def cmd_predict(args: argparse.Namespace) -> None:
    """Run YOLO prediction."""
    from object_counter.training.predict import predict_and_label

    result = predict_and_label(
        model_path=args.model,
        image_dir=args.dir,
        output_dir=args.output,
        conf=args.conf,
        save_labels=args.save_labels,
        save_visualizations=not args.no_vis,
    )
    print(f"Done: {result['total_images']} images, {result['total_detections']} detections")
    for name, count in result["per_image"].items():
        print(f"  {name}: {count}")


def cmd_augment(args: argparse.Namespace) -> None:
    """Augment dataset with rotations and flips."""
    from object_counter.training.augment import augment_dataset

    result = augment_dataset(
        data_dir=args.dir,
        output_dir=args.output,
        rotations=not args.no_rotate,
        horizontal_flip=not args.no_hflip,
        vertical_flip=args.vflip,
    )
    print(f"Done: {result['original']} original + {result['augmented']} augmented = {result['total']} total")


def cmd_clean(args: argparse.Namespace) -> None:
    """Clean all generated outputs."""
    import shutil
    from pathlib import Path

    targets = [
        "runs",
        "output",
        "yolo_corrected",
        "yolo/train",
        "yolo/val",
        "yolo/dataset.yaml",
    ]

    removed = []
    for t in targets:
        p = Path(t)
        if p.is_dir():
            shutil.rmtree(p)
            removed.append(t + "/")
        elif p.is_file():
            p.unlink()
            removed.append(t)

    # Clean augmented files (rot/hflip) from yolo/
    for subdir in ["yolo/images", "yolo/labels"]:
        d = Path(subdir)
        if not d.exists():
            continue
        for f in d.iterdir():
            if any(s in f.stem for s in ["_rot90", "_rot180", "_rot270", "_hflip", "_vflip"]):
                f.unlink()
                removed.append(str(f))

    if removed:
        print(f"Cleaned {len(removed)} items:")
        for r in removed[:10]:
            print(f"  {r}")
        if len(removed) > 10:
            print(f"  ... and {len(removed) - 10} more")
    else:
        print("Nothing to clean.")


def cmd_self_train(args: argparse.Namespace) -> None:
    """Run self-training loop."""
    from object_counter.training.loop import self_train

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    result = self_train(args.config)
    print(f"\nSelf-training complete:")
    print(f"  Rounds: {result['rounds_completed']}")
    print(f"  Best model: {result['best_model']}")
    print(f"  Best mAP@50: {result['best_map']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="object-counter",
        description="Object detection and counting: CV labeling, Label Studio integration, YOLO training",
    )
    sub = parser.add_subparsers(dest="command")

    # --- Module 1: CV labeling ---
    p_label = sub.add_parser("label", help="Generate YOLO labels from CV blob detector")
    p_label.add_argument("--dir", default="test_data", help="Image directory")
    p_label.add_argument("--ref", default=None, help="Reference image path")
    p_label.add_argument("--output", default="yolo", help="Output directory")
    p_label.set_defaults(func=cmd_label)

    # --- Module 2: Label Studio ---
    p_push = sub.add_parser("push", help="Push YOLO labels to Label Studio")
    p_push.add_argument("--project", type=int, required=True, help="Project ID")
    p_push.add_argument("--token", required=True, help="API token")
    p_push.add_argument("--url", default="http://localhost:8080", help="Label Studio URL")
    p_push.add_argument("--yolo", default="yolo", help="YOLO dataset directory")
    p_push.add_argument("--as-predictions", action="store_true", help="Push as read-only predictions")
    p_push.set_defaults(func=cmd_push)

    p_upload = sub.add_parser("upload", help="Upload images to Label Studio")
    p_upload.add_argument("--project", type=int, required=True, help="Project ID")
    p_upload.add_argument("--token", required=True, help="API token")
    p_upload.add_argument("--url", default="http://localhost:8080", help="Label Studio URL")
    p_upload.add_argument("--dir", required=True, help="Image directory")
    p_upload.set_defaults(func=cmd_upload)

    p_export = sub.add_parser("export", help="Export annotations from Label Studio")
    p_export.add_argument("--project", type=int, required=True, help="Project ID")
    p_export.add_argument("--token", required=True, help="API token")
    p_export.add_argument("--url", default="http://localhost:8080", help="Label Studio URL")
    p_export.add_argument("--output", default="yolo_export", help="Output directory")
    p_export.set_defaults(func=cmd_export)

    # --- Module 3: YOLO training ---
    p_train = sub.add_parser("train", help="Train YOLO model")
    p_train.add_argument("--data", default="yolo", help="Dataset directory")
    p_train.add_argument("--epochs", type=int, default=100, help="Training epochs")
    p_train.add_argument("--imgsz", type=int, default=640, help="Image size")
    p_train.add_argument("--model", default="yolov8s.pt", help="Base model")
    p_train.add_argument("--device", default="auto", help="Device (auto/0/cpu)")
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict", help="Run YOLO prediction")
    p_predict.add_argument("--model", default="runs/detect/train/weights/best.pt", help="Model path")
    p_predict.add_argument("--dir", required=True, help="Image directory")
    p_predict.add_argument("--output", default="output/predictions", help="Output directory")
    p_predict.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p_predict.add_argument("--save-labels", action="store_true", help="Save YOLO format labels")
    p_predict.add_argument("--no-vis", action="store_true", help="Skip visualizations")
    p_predict.set_defaults(func=cmd_predict)

    p_aug = sub.add_parser("augment", help="Augment dataset with rotations and flips")
    p_aug.add_argument("--dir", default="yolo", help="Dataset directory (images/ + labels/)")
    p_aug.add_argument("--output", default=None, help="Output directory (default: augment in-place)")
    p_aug.add_argument("--no-rotate", action="store_true", help="Skip 90/180/270 rotations")
    p_aug.add_argument("--no-hflip", action="store_true", help="Skip horizontal flip")
    p_aug.add_argument("--vflip", action="store_true", help="Add vertical flip")
    p_aug.set_defaults(func=cmd_augment)

    sub.add_parser("clean", help="Clean all generated outputs (runs, output, splits, augmented)").set_defaults(func=cmd_clean)

    p_self = sub.add_parser("self-train", help="Run self-training loop")
    p_self.add_argument("--config", default="train_config.toml", help="Config file path")
    p_self.set_defaults(func=cmd_self_train)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
