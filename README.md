# Paper Bag (Trash) Detection with YOLOv8

CSC 126 – Graphics and Visual Computing, Final Project (1st Semester, 2026–2027)
Caraga State University – College of Computing and Information Sciences

**Group members:** Villabeto,Sanchez,Villanueva,Pogado
**Video demo (YouTube):** [paste link here]

## Overview

This project trains and tests a YOLOv8s object detection model that finds paper bags used as trash in photographs. The model was trained on our own customized version of a public Roboflow dataset and tested on photos taken by the group.

The single script `paperbag_yolov8.py` handles dataset download, training, evaluation and inference on new images or videos.

## Dataset

| | |
|---|---|
| Name | Paper Bags |
| Author | Technological Institute of the Philippines |
| Source | [Roboflow Universe](https://universe.roboflow.com/technological-institute-of-the-philippines/paper-bags) |
| License | CC BY 4.0 |
| Class | 1 (`Paper Bag`) |
| Original size | 455 images |
|My Version | (https://app.roboflow.com/demeias-workspace/paper-bags-ei4kr/1). 
### Our customized version (`paperbag-v2-custom`)

The dataset was forked into our own Roboflow workspace and a new version was created:

- **Split (source images):** 317 train / 119 validation / 19 test
- **Preprocessing:** Auto-Orient, Resize 640×640 (Fit within, so bag shapes are not distorted)
- **Augmentation (training set only, 3× copies):** horizontal flip, rotation ±15°, brightness ±25%, exposure ±15%, blur up to 2 px, noise up to 1.8%
- **Final size:** 1,089 images = 951 train / 119 validation / 19 test
- **Export format:** YOLOv8

The dataset is not stored in this repository. Download it with the command in the usage section.

## Model and training

| Setting | Value |
|---|---|
| Model | YOLOv8s (`yolov8s.pt`, pretrained on COCO) |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 16 |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 GPU |
| Software | Ultralytics 8.4.251 |

YOLOv8s was chosen because the dataset is small with one class, so a small model is accurate enough, trains quickly on a free GPU and still runs on a laptop CPU.

Training was run on Google Colab (the laptop has no NVIDIA GPU) using the same settings as the `train` command in the script.

## Results

Evaluated on the 19-image test split (24 boxes) with `best.pt`:

| Metric | Value |
|---|---|
| Precision | 0.996 |
| Recall | 1.000 |
| mAP50 | 1.000 |
| mAP50-95 | 0.894 |
| Inference speed (Tesla T4 GPU) | 10.6 ms per image |
| Inference speed (laptop CPU, AMD Ryzen 3 7320U) | about 310–380 ms per image |

The test set is small and may contain images similar to the training data, so these scores may be higher than real-world performance.

### Test on our own photos

14 photos taken by the group (not part of the dataset):

| Model | Confidence threshold | Photos with a detection | Total detections |
|---|---|---|---|
| First model (original dataset version) | 0.25 | 4 of 14 | 5 |
| Final model (customized version) | 0.25 | 11 of 14 | 16 |
| Final model (customized version) | 0.10 | 13 of 14 | 23 |

Photos 7, 8 and 11 had no detection at the default threshold of 0.25.

### Limitations

- Small, single-source dataset with one class, so unusual bags, backgrounds or lighting can be missed.
- Some detections have low confidence, and lowering the threshold to 0.10 adds low-confidence boxes that may be false positives.
- The test split is small, so the metrics are probably optimistic.
- On a CPU, inference takes about 0.3 s per image, so real-time video needs a GPU.

## Project structure

```
Paper Bag Trash/
├── paperbag_yolov8.py     # download, train, val and predict commands
├── requirements.txt
├── README.md
├── .gitignore
├── my_tests/              # our own test photos
├── datasets/              # created by the download command (not in git)
└── runs/                  # training results and predictions (not in git)
```

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Usage

All commands are run from the project folder.

**1. Download the dataset** (needs a free Roboflow API key; never commit the key):

```powershell
$env:ROBOFLOW_API_KEY="your_api_key"
python paperbag_yolov8.py download
```

This saves the YOLOv8 export to `datasets/paperbag-v2` and fixes the paths in `data.yaml`.

**2. Train** (use a GPU such as Google Colab; CPU training is very slow):

```powershell
python paperbag_yolov8.py train --model yolov8s.pt --epochs 50
```

Other variants: `yolov8n.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`. Results are saved under `runs/`, and the best weights are `weights/best.pt` inside the run folder.

**3. Evaluate** (precision, recall, mAP50, mAP50-95 and speed):

```powershell
python paperbag_yolov8.py val --weights runs/paperbag_v2b/weights/best.pt
```

**4. Run on new images or videos:**

```powershell
python paperbag_yolov8.py predict --weights runs/paperbag_v2b/weights/best.pt --source my_tests/ --name final_test
```

Options: `--conf 0.10` changes the confidence threshold, `--source` accepts a single image, a video file or a folder. Annotated results are saved under `runs/detect/runs/predict/<name>`, and the terminal prints the confidence of every detection and flags images with no detections.

## Trained weights

`.pt` files are excluded by `.gitignore`. To use the trained model, place `best.pt` at `runs/paperbag_v2b/weights/best.pt`, or train your own with the `train` command.

## Credits

- Dataset: *Paper Bags*, Technological Institute of the Philippines, Roboflow Universe, CC BY 4.0
- Model and framework: [Ultralytics YOLOv8](https://docs.ultralytics.com/)
- Dataset tooling: [Roboflow](https://roboflow.com)
- Training platform: Google Colab (https://colab.research.google.com/drive/1gJE4zFmJJp1QMszufQZ2A8spscARzPw2?usp=sharing). 
