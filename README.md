# Multimodal Cooking Assistant (YOLOv5s)

Standalone 30-class kitchen object detection pipeline (`YOLOv5s` -> static `opset 12` ONNX for Hailo-8) with a live desktop viewer and Flask phone/tablet web dashboard.

## Project Structure

- [`kitchen_data.yaml`](kitchen_data.yaml) — 30-class EPIC-KITCHENS-aligned schema (`hand`, `pan`, `pot`, `lid`, `hob`, `tap`, `sink`, `knife`, `spatula`, `spoon`, `fork`, `cutting_board`, `bowl`, `plate`, `cup`, `bottle`, `jar`, `appliance`, `onion`, `tomato`, `potato`, `carrot`, `garlic`, `pepper`, `egg`, `cheese`, `bread`, `meat`, `vegetable`, `food`).
- [`notebooks/train_kitchen_yolov5_colab.ipynb`](notebooks/train_kitchen_yolov5_colab.ipynb) — Google Colab GPU notebook (`2 FPS` extraction, `yolov8l-worldv2.pt` auto-labeling, `100`-epoch `yolov5s` training, static ONNX export).
- [`models/kitchen_yolov5s_best.pt`](models/kitchen_yolov5s_best.pt) — Trained 30-class PyTorch weights.
- [`exports/kitchen_yolov5s.onnx`](exports/kitchen_yolov5s.onnx) — Verified Hailo-8-ready static ONNX model (`[1, 3, 640, 640]` -> `[1, 25200, 35]`, opset 12).
- [`scripts/extract_frames.py`](scripts/extract_frames.py) — Samples evenly spaced `.jpg` frames from `.mp4`/`.mov` videos.
- [`scripts/extract_bbox_features.py`](scripts/extract_bbox_features.py) — Extracts `(T, C * 10)` normalized bounding-box coordinate arrays (`.npy`) and optional `--save-vis` frames.
- [`scripts/run_live_detection.py`](scripts/run_live_detection.py) — Desktop OpenCV live detection viewer (`--start`, `--duration`, `--stride`, `--save-video`).
- [`prototype/yolo_api.py`](prototype/yolo_api.py) — FastAPI REST & SSE streaming server (port `8001`) emitting detected kitchen objects, normalized/pixel bounding-box locations, and optional `(300,)` MS-TCN feature vectors as JSON.
- [`prototype/test_yolo_api.py`](prototype/test_yolo_api.py) — Example Python client & verifier for `prototype/yolo_api.py`.
- [`prototype/dag_connector.py`](prototype/dag_connector.py) — Connects 30-class YOLO detections to Anas's CaptainCook4D DAG (`CaptainCookRecipeEngine`) to auto-identify the active recipe and ready steps.
- [`prototype/web_dashboard.py`](prototype/web_dashboard.py) — Flask web dashboard streaming live YOLO detections, DAG auto-selected recipe, ready steps, and phone/tablet controls.

## Usage

### 1. YOLO Object Detection API (For MS-TCN & DAG Integration)
Start the FastAPI server on port `8001` (leaves port `8000` free for `captaincook4d_project/src/api.py`):
```powershell
# On-demand mode (MS-TCN sends frames to POST /detect, /detect/base64, /detect/batch, or /detect/video)
python -m prototype.yolo_api --host 0.0.0.0 --port 8001

# Live video/webcam stream mode (GET /detections/latest, /detections/history, or SSE /detections/stream)
python -m prototype.yolo_api --source "C:\Users\ASUS\Desktop\P02_10.MP4" --stride 3 --host 0.0.0.0 --port 8001

# Optional webhook push mode (POSTs every processed frame's JSON directly to MS-TCN)
python -m prototype.yolo_api --source 0 --push-url http://127.0.0.1:8002/yolo --port 8001
```
Interactive Swagger API docs: `http://localhost:8001/docs`. Verify with:
```powershell
python -m prototype.test_yolo_api --url http://127.0.0.1:8001 --video "C:\Users\ASUS\Desktop\P02_10.MP4"
```

### 2. Phone / Tablet Web Dashboard (YOLO -> DAG Auto-Recipe Detection)
```powershell
python -m prototype.web_dashboard --source "C:\Users\ASUS\Desktop\P02_10.MP4" --stride 3 --host 0.0.0.0 --port 5000
```
Open `http://<your-PC-WiFi-IP>:5000` on your phone (same Wi-Fi network). Pass `--dag-url http://127.0.0.1:8000` if also running `captaincook4d_project/src/api.py`.

### 3. Desktop OpenCV Live Viewer
```powershell
python scripts/run_live_detection.py --source "C:\Users\ASUS\Desktop\P02_10.MP4" --start 1:30 --stride 4
```

### 4. Extract Bounding-Box Features
```powershell
python scripts/extract_bbox_features.py --source path/to/video_or_frames --output exports/bbox_features.npy --save-vis exports/vis_preview
```
