"""End-to-end test and example client for the YOLO Detection API (`prototype/yolo_api.py`).

Demonstrates how MS-TCN (or any teammate service) can consume YOLO object labels,
bounding-box locations (`bbox` normalized & `bbox_px` pixels), and 300-float
MS-TCN coordinate vectors via:
  1. GET  /health & GET /classes
  2. POST /detect          (multipart image upload)
  3. POST /detect/base64   (JSON base64 OpenCV frame + optional 300-dim MS-TCN vector)
  4. POST /detect/batch    (sequence of frames for temporal windows)
  5. Live stream + webhook (POST /stream/start -> GET /detections/latest, /history, /stream SSE)

Usage:
  # Option 1: Test against a running server (`python -m prototype.yolo_api --port 8001`)
  python -m prototype.test_yolo_api --url http://127.0.0.1:8001 --video "C:\\Users\\ASUS\\Desktop\\P02_10.MP4"

  # Option 2: Self-contained in-process test (no separate terminal needed)
  python -m prototype.test_yolo_api --in-process --video "C:\\Users\\ASUS\\Desktop\\P02_10.MP4"
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


def _grab_test_frame(video_path: Optional[str]) -> tuple[bytes, str]:
    """Grab one real JPEG frame from a video if available, else create a dummy 640x480 JPEG."""
    if video_path:
        p = Path(video_path)
        if p.exists():
            cap = cv2.VideoCapture(str(p))
            cap.set(cv2.CAP_PROP_POS_MSEC, 5000.0)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                ok_jpg, buf = cv2.imencode(".jpg", frame)
                if ok_jpg:
                    return buf.tobytes(), str(p)

    dummy = np.full((480, 640, 3), 120, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", dummy)
    return buf.tobytes(), "synthetic_dummy"


def _print_section(title: str) -> None:
    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)


def _summarize_frame(data: dict[str, Any]) -> None:
    sz = data["frame_size"]
    print(
        f"frame_id={data['frame_id']} | t={data['timestamp_sec']}s | "
        f"{sz['width']}x{sz['height']} | {data['inference_ms']}ms | "
        f"objects={data['objects']}"
    )
    for det in data["detections"][:5]:
        b = det["bbox"]
        bp = det["bbox_px"]
        print(
            f"  - [{det['class_id']:2d}] {det['label']:<14} conf={det['confidence']:.3f} | "
            f"norm(cx={b['cx']:.3f}, cy={b['cy']:.3f}, w={b['w']:.3f}, h={b['h']:.3f}) | "
            f"px=({bp['x1']},{bp['y1']})-({bp['x2']},{bp['y2']})"
        )
    vec = data.get("bbox_feature_vector")
    if vec is not None:
        print(f"  bbox_feature_vector length: {len(vec)} (non-zero entries: {sum(v != 0 for v in vec)})")


def run_suite(client: Any, video_path: Optional[str]) -> None:
    jpg_bytes, frame_src = _grab_test_frame(video_path)
    img_b64 = base64.b64encode(jpg_bytes).decode("ascii")

    _print_section("1. HEALTH & CLASSES (GET /health, GET /classes)")
    health = client.get("/health")
    health.raise_for_status()
    print("Health:", json.dumps(health.json(), indent=2))

    classes = client.get("/classes")
    classes.raise_for_status()
    c_json = classes.json()
    print(f"Loaded {c_json['num_classes']} classes:", c_json["class_list"])

    _print_section(f"2. UPLOAD IMAGE FRAME (POST /detect) [source: {frame_src}]")
    r_upload = client.post(
        "/detect",
        files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        params={"frame_id": 1, "timestamp_sec": 5.0},
    )
    r_upload.raise_for_status()
    _summarize_frame(r_upload.json())

    _print_section("3. BASE64 FRAME + MS-TCN FEATURE VECTOR (POST /detect/base64)")
    r_b64 = client.post(
        "/detect/base64",
        json={
            "image_base64": f"data:image/jpeg;base64,{img_b64}",
            "frame_id": 2,
            "timestamp_sec": 5.2,
            "include_features": True,
        },
    )
    r_b64.raise_for_status()
    b64_json = r_b64.json()
    _summarize_frame(b64_json)
    assert len(b64_json["bbox_feature_vector"]) == c_json["num_classes"] * 10

    _print_section("4. BATCH SEQUENCE (POST /detect/batch)")
    r_batch = client.post(
        "/detect/batch",
        json={
            "frames": [
                {"image_base64": img_b64, "frame_id": 10, "timestamp_sec": 1.0},
                {"image_base64": img_b64, "frame_id": 11, "timestamp_sec": 1.2},
            ],
            "include_features": False,
            "temporal_filter": True,
        },
    )
    r_batch.raise_for_status()
    batch_json = r_batch.json()
    print(f"Batch processed {batch_json['count']} frames in {batch_json['total_inference_ms']}ms.")
    assert batch_json["count"] == 2

    if video_path and Path(video_path).exists():
        _print_section("5. VIDEO TIMELINE (POST /detect/video)")
        r_vid = client.post(
            "/detect/video",
            json={
                "source": video_path,
                "start_sec": 5.0,
                "duration_sec": 1.0,
                "stride": 10,
                "max_frames": 10,
            },
        )
        r_vid.raise_for_status()
        vid_json = r_vid.json()
        print(f"Video timeline: fps={vid_json['fps']}, frames={vid_json['count']}")
        if vid_json["frames"]:
            _summarize_frame(vid_json["frames"][0])

        _print_section("6. LIVE STREAM + LATEST + HISTORY + SSE (/stream/*, /detections/*)")
        r_start = client.post(
            "/stream/start",
            json={"source": video_path, "start_sec": 5.0, "stride": 5, "loop": True},
        )
        r_start.raise_for_status()

        latest_json = None
        for _ in range(40):
            r_lat = client.get("/detections/latest")
            if r_lat.status_code == 200:
                latest_json = r_lat.json()
                break
            time.sleep(0.1)
        assert latest_json is not None, "Timed out waiting for live stream frame"
        _summarize_frame(latest_json)

        r_hist = client.get("/detections/history", params={"limit": 5})
        r_hist.raise_for_status()
        print(f"History buffer count: {r_hist.json()['count']}")

        sse_events = 0
        with client.stream("GET", "/detections/stream", params={"max_events": 2}) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    ev = json.loads(line[len("data: ") :])
                    sse_events += 1
                    print(f"  SSE event #{sse_events}: frame_id={ev['frame_id']} objects={ev['objects']}")
        assert sse_events == 2

        r_stop = client.post("/stream/stop")
        r_stop.raise_for_status()
        print("Stream stopped cleanly.")

    print("\nALL YOLO API CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test client for prototype/yolo_api.py")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8001", help="Running YOLO API base URL.")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run directly against FastAPI TestClient without starting a separate server.",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Optional local .mp4/.MP4 file for real-frame & live-stream checks.",
    )
    args = parser.parse_args()

    if args.in_process:
        from fastapi.testclient import TestClient
        from prototype.yolo_api import app

        with TestClient(app) as client:
            run_suite(client, args.video)
    else:
        import httpx

        with httpx.Client(base_url=args.url.rstrip("/"), timeout=30.0) as client:
            run_suite(client, args.video)


if __name__ == "__main__":
    main()
