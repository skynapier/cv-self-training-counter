"""Export annotations from Label Studio in YOLO format."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import requests

from object_counter.studio.auth import get_auth_headers
from object_counter.studio.push import extract_filename


def export_yolo(
    url: str,
    token: str,
    project_id: int,
    output_dir: str | Path,
) -> dict:
    """Export annotations from Label Studio project as YOLO format.

    Downloads all task annotations and converts them to YOLO txt files.
    Also downloads the images.

    Args:
        url: Label Studio base URL.
        token: API token.
        project_id: Label Studio project ID.
        output_dir: Output directory (creates images/ and labels/ subdirs).

    Returns:
        Dict with keys: tasks (int), total_boxes (int).
    """
    base_url = url.rstrip("/")
    headers = get_auth_headers(base_url, token)
    output_dir = Path(output_dir)
    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Fetch all tasks with annotations
    resp = requests.get(
        f"{base_url}/api/projects/{project_id}/tasks",
        headers=headers,
        params={"page_size": 10000},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to fetch tasks: {resp.status_code}")

    tasks = resp.json()
    if isinstance(tasks, dict) and "results" in tasks:
        tasks = tasks["results"]

    total_boxes = 0
    exported = 0

    for task in tasks:
        image_path = task.get("data", {}).get("image", "")
        filename = extract_filename(image_path)
        stem = Path(filename).stem

        # Get the latest annotation
        annotations = task.get("annotations", [])
        if not annotations:
            continue

        latest = annotations[-1]
        results = latest.get("result", [])

        # Convert Label Studio format to YOLO
        lines = []
        for r in results:
            if r.get("type") != "rectanglelabels":
                continue
            value = r.get("value", {})
            x_pct = value.get("x", 0)
            y_pct = value.get("y", 0)
            w_pct = value.get("width", 0)
            h_pct = value.get("height", 0)

            # Convert from percentage (0-100) to normalized (0-1)
            cx = (x_pct + w_pct / 2) / 100
            cy = (y_pct + h_pct / 2) / 100
            w = w_pct / 100
            h = h_pct / 100

            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # Save label file
        lbl_file = lbl_dir / f"{stem}.txt"
        lbl_file.write_text("\n".join(lines) + "\n" if lines else "")
        total_boxes += len(lines)

        # Download image
        img_url = f"{base_url}{image_path}" if image_path.startswith("/") else image_path
        img_resp = requests.get(img_url, headers=headers)
        if img_resp.status_code == 200:
            (img_dir / filename).write_bytes(img_resp.content)

        exported += 1

    # Write classes file
    (output_dir / "classes.txt").write_text("bead\n")

    return {"tasks": exported, "total_boxes": total_boxes}
