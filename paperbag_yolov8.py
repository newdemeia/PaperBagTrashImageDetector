"""
CSC 126 Final Project - Paper Bag (Trash) Detection with YOLOv8
================================================================
Dataset : Paper Bags (Technological Institute of the Philippines)
Source  : https://universe.roboflow.com/technological-institute-of-the-philippines/paper-bags
License : CC BY 4.0
Version : paperbag-v2-custom (our own Roboflow version: Auto-Orient, Resize 640x640 fit within,
          flip / rotation / brightness / exposure / blur / noise augmentation, 3x)
Group   : Villabeto,Sanchez,Villanueva,Pogado

One script, four commands:

    python paperbag_yolov8.py download
    python paperbag_yolov8.py train    --model yolov8s.pt --epochs 50
    python paperbag_yolov8.py val      --weights runs/paperbag_v2b/weights/best.pt
    python paperbag_yolov8.py predict  --weights runs/paperbag_v2b/weights/best.pt --source my_tests/

Training was done on Google Colab (Tesla T4 GPU) with the same settings as the 'train'
command below. 'val' and 'predict' also run on a laptop CPU.

Your Roboflow API key is read from the ROBOFLOW_API_KEY environment variable
(or a .env file). Never hard-code it or commit it to the repository.
    PowerShell:  $env:ROBOFLOW_API_KEY="your_key"
"""

import argparse
import os
import re
from pathlib import Path

DATA_DIR = Path("datasets/paperbag-v2")   # where the YOLOv8 export is stored
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def pick_device():
    """Use the first CUDA GPU if available, otherwise Apple MPS, otherwise CPU."""
    import torch
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_api_key():
    """Read ROBOFLOW_API_KEY from the environment or a local .env file."""
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY (environment variable or .env file).")
    return key


def fix_data_yaml(yaml_path):
    """Roboflow writes paths like '../train/images'. Ultralytics needs paths that
    are relative to data.yaml, so rewrite them (train/images, valid/images, test/images)."""
    path = Path(yaml_path)
    text = path.read_text()
    text = re.sub(r"^train:.*$", "train: train/images", text, flags=re.M)
    text = re.sub(r"^val:.*$", "val: valid/images", text, flags=re.M)
    text = re.sub(r"^test:.*$", "test: test/images", text, flags=re.M)
    path.write_text(text)


def data_yaml():
    path = DATA_DIR / "data.yaml"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the 'download' command first.")
    return str(path.resolve())


# --------------------------------------------------------------------------- #
# 1. Download dataset (YOLOv8 format)
# --------------------------------------------------------------------------- #
def cmd_download(args):
    from roboflow import Roboflow

    rf = Roboflow(api_key=load_api_key())
    version = rf.workspace(args.workspace).project(args.project).version(args.version)
    dataset = version.download("yolov8", location=str(DATA_DIR), overwrite=True)
    fix_data_yaml(DATA_DIR / "data.yaml")
    print(f"\nDataset downloaded to: {dataset.location}")

    # Quick structure summary (useful for the video and documentation)
    for split in ("train", "valid", "test"):
        img_dir = DATA_DIR / split / "images"
        if img_dir.exists():
            n = len([p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXT])
            print(f"  {split:<6}: {n} images")
    print(f"  config: {DATA_DIR / 'data.yaml'}")
    print((DATA_DIR / "data.yaml").read_text())


# --------------------------------------------------------------------------- #
# 2. Train
# --------------------------------------------------------------------------- #
def cmd_train(args):
    from ultralytics import YOLO

    device = pick_device()
    print(f"Training {args.model} on device: {device}")

    model = YOLO(args.model)                      # pretrained COCO weights (transfer learning)
    model.train(
        data=data_yaml(),
        epochs=args.epochs,                       # rubric: 20-50 epochs
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project="runs",
        name=args.name,
        exist_ok=True,
        seed=42,                                  # reproducibility
        plots=True,                               # results, PR curve, confusion matrix
    )
    print(f"\nDone. Look for best.pt under the '{args.name}' run folder "
          f"(Ultralytics may place it under runs/detect/).")


# --------------------------------------------------------------------------- #
# 3. Validate / evaluate (precision, recall, mAP50, speed)
# --------------------------------------------------------------------------- #
def cmd_val(args):
    from ultralytics import YOLO

    model = YOLO(args.weights)
    m = model.val(data=data_yaml(), split=args.split, imgsz=args.imgsz, device=pick_device())

    print("\n===== Evaluation summary =====")
    print(f"Split           : {args.split}")
    print(f"Precision       : {m.box.mp:.3f}")
    print(f"Recall          : {m.box.mr:.3f}")
    print(f"mAP50           : {m.box.map50:.3f}")
    print(f"mAP50-95        : {m.box.map:.3f}")
    print("Speed (ms/image): " + ", ".join(f"{k}={v:.1f}" for k, v in m.speed.items()))


# --------------------------------------------------------------------------- #
# 4. Inference on new images / videos
# --------------------------------------------------------------------------- #
def cmd_predict(args):
    from ultralytics import YOLO

    model = YOLO(args.weights)
    source = Path(args.source)
    if source.exists() and source.is_file() and source.suffix.lower() not in IMAGE_EXT | VIDEO_EXT:
        raise SystemExit("Source must be an image, a video, or a folder of images/videos.")

    results = model.predict(
        source=str(source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=pick_device(),
        save=True,                 # annotated outputs are saved
        stream=True,               # generator: safe for long videos
        project="runs/predict",
        name=args.name,
        exist_ok=True,
    )

    total_images, total_dets, save_dir = 0, 0, None
    for r in results:
        total_images += 1
        save_dir = getattr(r, "save_dir", save_dir)
        confs = [float(c) for c in r.boxes.conf]
        total_dets += len(confs)
        label = Path(r.path).name
        if confs:
            print(f"{label}: {len(confs)} detection(s), confidences = "
                  + ", ".join(f"{c:.2f}" for c in confs))
        else:
            print(f"{label}: no detections (possible miss - note this in your report)")

    print(f"\nProcessed {total_images} image/frame(s), {total_dets} detection(s).")
    print(f"Annotated output saved in: {save_dir}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="Paper bag detection with YOLOv8")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download our Roboflow dataset version in YOLOv8 format")
    d.add_argument("--workspace", default="demeias-workspace", help="Roboflow workspace slug")
    d.add_argument("--project", default="paper-bags-ei4kr", help="Roboflow project slug")
    d.add_argument("--version", type=int, default=1, help="dataset version number")
    d.set_defaults(func=cmd_download)

    t = sub.add_parser("train", help="train a YOLOv8 model (use a GPU, e.g. Google Colab)")
    t.add_argument("--model", default="yolov8s.pt",
                   help="yolov8n.pt / yolov8s.pt / yolov8m.pt / yolov8l.pt / yolov8x.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--name", default="paperbag_v2b")
    t.set_defaults(func=cmd_train)

    v = sub.add_parser("val", help="evaluate trained weights")
    v.add_argument("--weights", required=True)
    v.add_argument("--split", default="test", choices=["val", "test"])
    v.add_argument("--imgsz", type=int, default=640)
    v.set_defaults(func=cmd_val)

    i = sub.add_parser("predict", help="run inference on new images/videos")
    i.add_argument("--weights", required=True)
    i.add_argument("--source", required=True, help="image, video, or folder")
    i.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    i.add_argument("--imgsz", type=int, default=640)
    i.add_argument("--name", default="student_tests")
    i.set_defaults(func=cmd_predict)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
