"""Push YOLO labels to Label Studio as annotations."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from urllib.parse import unquote

import requests

from object_counter.studio.auth import get_auth_headers


def extract_filename(image_path: str) -> str:
    """Extract original filename from Label Studio image path.

    Handles paths like /data/upload/1/<hash>-filename.jpg
    or /data/local-files/?d=filename.jpg
    """
    decoded = unquote(image_path)
    name = decoded.rsplit("/", 1)[-1]

    if "?" in name:
        name = name.split("?")[-1]
        if "=" in name:
            name = name.split("=", 1)[-1]

    match = re.match(r"^[0-9a-f]{8}-(.+)$", name)
    if match:
        name = match.group(1)

    return name


def yolo_to_ls_results(label_lines: list[str], class_names: list[str]) -> list[dict]:
    """Convert YOLO label lines to Label Studio result format."""
    results = []
    for line in label_lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

        x_pct = (cx - w / 2) * 100
        y_pct = (cy - h / 2) * 100
        w_pct = w * 100
        h_pct = h * 100

        label = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"

        results.append({
            "id": uuid.uuid4().hex[:8],
            "type": "rectanglelabels",
            "from_name": "label",
            "to_name": "image",
            "original_width": 1,
            "original_height": 1,
            "value": {
                "x": round(max(0, x_pct), 4),
                "y": round(max(0, y_pct), 4),
                "width": round(min(100, w_pct), 4),
                "height": round(min(100, h_pct), 4),
                "rotation": 0,
                "rectanglelabels": [label],
            },
        })
    return results


def push_labels(
    url: str,
    token: str,
    project_id: int,
    yolo_dir: str | Path,
    as_predictions: bool = False,
) -> dict:
    """Push YOLO labels to Label Studio as annotations (or predictions).

    Args:
        url: Label Studio base URL.
        token: API token (access or refresh).
        project_id: Label Studio project ID.
        yolo_dir: Directory with labels/ subdir containing YOLO .txt files.
        as_predictions: If True, push as predictions (read-only). Default: annotations (editable).

    Returns:
        Dict with keys: pushed (int), skipped (int), errors (list[str]).
    """
    base_url = url.rstrip("/")
    headers = get_auth_headers(base_url, token)
    yolo_dir = Path(yolo_dir)
    lbl_dir = yolo_dir / "labels"

    # Read class names
    classes_file = yolo_dir / "classes.txt"
    if classes_file.exists():
        class_names = [l.strip() for l in classes_file.read_text().splitlines() if l.strip()]
    else:
        class_names = ["bead"]

    # Fetch tasks
    resp = requests.get(
        f"{base_url}/api/projects/{project_id}/tasks",
        headers=headers,
        params={"page_size": 10000},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch tasks: {resp.status_code} {resp.text[:200]}")

    tasks = resp.json()
    if isinstance(tasks, dict) and "results" in tasks:
        tasks = tasks["results"]

    # Build filename -> task_id map
    task_map: dict[str, int] = {}
    for task in tasks:
        image_path = task.get("data", {}).get("image", "")
        filename = extract_filename(image_path)
        stem = Path(filename).stem
        task_map[stem] = task["id"]

    # Push labels
    pushed = 0
    skipped = 0
    errors = []

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_path.stem
        if stem not in task_map:
            skipped += 1
            continue

        lines = [l for l in lbl_path.read_text().splitlines() if l.strip()]
        if not lines:
            skipped += 1
            continue

        results = yolo_to_ls_results(lines, class_names)
        task_id = task_map[stem]

        if as_predictions:
            endpoint = f"{base_url}/api/predictions"
            payload = {"task": task_id, "result": results, "model_version": "auto"}
        else:
            endpoint = f"{base_url}/api/tasks/{task_id}/annotations/"
            payload = {"task": task_id, "result": results}

        resp = requests.post(
            endpoint,
            headers={**headers, "Content-Type": "application/json"},
            json=payload,
        )
        if resp.status_code in (200, 201):
            pushed += 1
        else:
            errors.append(f"{lbl_path.name}: {resp.status_code}")

    return {"pushed": pushed, "skipped": skipped, "errors": errors}


def upload_images(
    url: str,
    token: str,
    project_id: int,
    image_dir: str | Path,
) -> dict:
    """Upload images to a Label Studio project.

    Args:
        url: Label Studio base URL.
        token: API token.
        project_id: Label Studio project ID.
        image_dir: Directory containing images to upload.

    Returns:
        Dict with keys: uploaded (int), skipped (int).
    """
    base_url = url.rstrip("/")
    headers = get_auth_headers(base_url, token)
    image_dir = Path(image_dir)

    uploaded = 0
    skipped = 0

    for img_path in sorted(image_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue

        with open(img_path, "rb") as f:
            resp = requests.post(
                f"{base_url}/api/projects/{project_id}/import",
                headers=headers,
                files={"file": (img_path.name, f, "image/jpeg")},
            )

        if resp.status_code in (200, 201):
            uploaded += 1
        else:
            skipped += 1

    return {"uploaded": uploaded, "skipped": skipped}
