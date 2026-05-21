# cv-self-training-counter

Object detection and counting pipeline with CV auto-labeling, Label Studio integration, and YOLO self-training. Built around small-dataset transfer learning: traditional computer vision generates initial labels, a human corrects them, then YOLO bootstraps itself through repeated train -> predict -> merge rounds.

## Installation

```bash
pip install -e .
```

This installs the `object-counter` CLI command.

## Architecture

```
Raw Image
    |
    v
Container Isolation (Dual-Otsu + reference alignment)
    |
    v
Blob Detection (SimpleBlobDetector + CLAHE + auto-inversion)
    |
    v
YOLO Labels (class cx cy w h, normalized)
    |
    +---> Label Studio (human correction)
    |         |
    |         v
    +---> Augmentation (rot90/180/270 + hflip)
              |
              v
          YOLO Training (YOLOv8s transfer learning)
              |
              v
          Self-Training Loop (train -> predict -> merge -> repeat)
              |
              v
          best.pt -> CoreML export (iPhone on-device)
```

## Modules

### Module 1: `object_counter.cv` — CV Auto-Labeling

Generates initial YOLO labels from images using traditional CV.

| File | Function | Description |
|------|----------|-------------|
| `container.py` | `isolate_container()` | Dual-Otsu pipeline: extracts bead container from background/hand. Optional reference image alignment via centroid + scale. |
| `preprocessing.py` | `enhance_and_invert()` | CLAHE enhancement + auto-inversion detection (light vs dark beads). Tries both, picks whichever detects more blobs. |
| `blob_detector.py` | `method_blob_detector()` | OpenCV SimpleBlobDetector with dynamic minArea based on container mask size. Filters by circularity, convexity, inertia. |
| `generate_labels.py` | `auto_label()` | End-to-end pipeline: find images -> isolate container -> detect blobs -> output YOLO format labels + images. |

### Module 2: `object_counter.studio` — Label Studio Integration

Bridges YOLO format with Label Studio for human-in-the-loop annotation.

| File | Function | Description |
|------|----------|-------------|
| `auth.py` | `get_auth_headers()` | Handles JWT refresh token -> access token exchange. Falls back to direct token if exchange fails. |
| `push.py` | `push_labels()` | Converts YOLO labels (normalized 0-1) to Label Studio format (percentage 0-100). Pushes as editable annotations or read-only predictions. |
| `push.py` | `upload_images()` | Uploads images to a Label Studio project. |
| `export.py` | `export_yolo()` | Downloads corrected annotations from Label Studio, converts back to YOLO format, downloads images. |

### Module 3: `object_counter.training` — YOLO Training

YOLOv8s training pipeline with augmentation and self-training loop.

| File | Function | Description |
|------|----------|-------------|
| `dataset.py` | `split_dataset()` | Splits images/labels into train/val. val_ratio=0 uses all data for both (small datasets). |
| `dataset.py` | `create_dataset_yaml()` | Generates `dataset.yaml` for ultralytics. Reads class names from `classes.txt`. |
| `augment.py` | `augment_dataset()` | Offline augmentation: 90/180/270 rotations + horizontal/vertical flip. Updates YOLO bbox coordinates. |
| `train.py` | `train_model()` | Trains YOLOv8s with auto batch size, early stopping (patience=50). Returns path to best.pt. |
| `predict.py` | `predict_and_label()` | Runs inference. Optionally outputs YOLO .txt labels (for self-training) and annotated visualization images. |
| `loop.py` | `self_train()` | Iterative loop: train -> predict on new images -> merge labels into training set -> repeat. Stops after 3 rounds with no mAP@50 improvement. |

## CLI Usage

### CV Auto-Labeling

```bash
# Generate YOLO labels from blob detection
object-counter label --dir test_data --ref ref-2.jpg --output yolo
```

### Label Studio

```bash
# Upload images to Label Studio
object-counter upload --project 3 --token TOKEN --url http://localhost:8080 --dir test_data

# Push YOLO labels as editable annotations
object-counter push --project 3 --token TOKEN --yolo yolo

# Push as read-only predictions instead
object-counter push --project 3 --token TOKEN --yolo yolo --as-predictions

# Export corrected annotations back to YOLO format
object-counter export --project 3 --token TOKEN --output yolo_export
```

### YOLO Training

```bash
# Augment dataset (7 images -> 35)
object-counter augment --dir yolo
# Options: --no-rotate, --no-hflip, --vflip, --output other_dir

# Train model (defaults to yolov8s)
object-counter train --data yolo --epochs 300

# Train with specific model or device
object-counter train --data yolo --model yolov8s.pt --device 0

# Run prediction with visualizations
object-counter predict --model best.pt --dir test_data --output output/predictions

# Run prediction and save YOLO labels (for self-training)
object-counter predict --model best.pt --dir new_images --save-labels --no-vis

# Run self-training loop
object-counter self-train --config train_config.toml

# Clean all generated outputs (keeps original data)
object-counter clean
```

## Self-Training Config

`train_config.toml`:

```toml
[label_studio]
url = "http://localhost:8080"
token = "<YOUR_TOKEN>"          # Label Studio API token (JWT refresh token)
project_id = 3

[training]
base_model = "yolov8s.pt"      # First round uses pretrained, then previous best.pt
epochs_per_round = 50
imgsz = 640
conf_threshold = 0.25
device = "auto"                 # "auto" = auto-detect CUDA, "0" = GPU 0, "cpu" = CPU

[loop]
max_rounds = 10                 # Max self-training rounds
auto_accept = true              # true = don't wait for human, use predictions directly
new_images_dir = "new_data/"    # New unlabeled images for each round
data_dir = "yolo/"              # Training data directory
stop_if_no_improvement = true   # Stop if mAP doesn't improve for 3 rounds
```

## Typical Workflow

```
Step 1: Auto-label with CV
    object-counter label --dir test_data --output yolo

Step 2: Upload images + push labels to Label Studio
    object-counter upload --project 3 --token TOKEN --dir yolo/images
    object-counter push --project 3 --token TOKEN --yolo yolo

Step 3: Correct annotations in Label Studio UI (fix wrong boxes, add missed beads)

Step 4: Export corrected labels
    object-counter export --project 3 --token TOKEN --output yolo

Step 5: Augment dataset
    object-counter augment --dir yolo

Step 6: Train YOLO
    object-counter train --data yolo --epochs 300

Step 7: (Optional) Self-training with more images
    Put new images in new_data/
    object-counter self-train --config train_config.toml

Step 8: Clean up generated files
    object-counter clean
```

## Deployment

Target: **iPhone on-device** via CoreML for real-time video processing.

| Model | Size | Params | iPhone 12+ FPS |
|-------|------|--------|----------------|
| YOLOv8n | 6MB | 3.2M | ~30 FPS |
| **YOLOv8s** | **22MB** | **11.2M** | **~15-20 FPS** |
| YOLOv8m | 50MB | 25.9M | ~8-10 FPS |

Export to CoreML:
```bash
yolo export model=best.pt format=coreml
```

## Project Structure

```
10-object-counter/
├── pyproject.toml              # Package config (object-counter v0.1.0)
├── train_config.toml           # Self-training loop config
├── README.md
├── src/
│   └── object_counter/
│       ├── __init__.py
│       ├── cli.py              # Unified CLI (9 subcommands)
│       ├── cv/                 # Module 1: CV auto-labeling
│       │   ├── container.py    #   Dual-Otsu container isolation
│       │   ├── preprocessing.py#   CLAHE + auto-inversion
│       │   ├── blob_detector.py#   SimpleBlobDetector
│       │   └── generate_labels.py# auto_label() pipeline
│       ├── studio/             # Module 2: Label Studio API
│       │   ├── auth.py         #   JWT auth
│       │   ├── push.py         #   Push labels + upload images
│       │   └── export.py       #   Export YOLO from LS
│       └── training/           # Module 3: YOLO training
│           ├── augment.py      #   Offline augmentation (rot/flip)
│           ├── dataset.py      #   Split + YAML generation
│           ├── train.py        #   YOLO training (YOLOv8s)
│           ├── predict.py      #   Inference + label output
│           └── loop.py         #   Self-training loop
├── test_data/                  # Raw input images
├── yolo/                       # YOLO dataset (images/ + labels/)
├── tests/                      # Test suite
└── runs/                       # YOLO training outputs (auto-generated)
    └── detect/trainN/weights/best.pt
```

## Label Studio Server

### Start

```bash
label-studio start
# defaults to http://localhost:8080
```

### Reset forgotten password

```bash
# Option 1: reset password
label-studio reset_password --username your@email.com

# Option 2: override via environment variables
set LABEL_STUDIO_USERNAME=your@email.com
set LABEL_STUDIO_PASSWORD=newpassword123
label-studio start
```

### LAN sharing (collaborative annotation)

```bash
# bind to 0.0.0.0 to expose to the local network
label-studio start --host 0.0.0.0 --port 8080
```

1. Find your IP: `ipconfig` (look for IPv4, e.g. `192.168.1.100`).
2. Others open `http://192.168.1.100:8080`.
3. Create user accounts: **Settings → Members → Invite People**.
4. Roles: Annotator (label only) / Reviewer (review) / Manager (admin).

Windows firewall rule:
```bash
netsh advfirewall firewall add rule name="Label Studio" dir=in action=allow protocol=tcp localport=8080
```

## Key Technical Details

- **YOLO format**: `class_id center_x center_y width height` (all normalized 0-1)
- **Label Studio format**: `x y width height` (percentage 0-100)
- **Transfer learning**: Starts from YOLOv8s pretrained on COCO (80 classes), fine-tunes for "bead" (1 class)
- **Auto-inversion**: Automatically detects if beads are lighter or darker than background
- **Reference alignment**: Optional reference image for consistent container extraction across different photos
- **Self-training**: Each round uses previous round's best.pt as base model
- **Small dataset strategy**: val_split=0 (train=val), offline augmentation (7→35 images), patience=50
