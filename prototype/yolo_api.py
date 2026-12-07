"""FastAPI REST & Streaming API for 30-Class Kitchen YOLOv5s Object Detection.

Designed to connect YOLO object detections and bounding-box locations directly to
Omar's MS-TCN action segmentation module (and later Anas's CaptainCook4D DAG API).

Supports three integration patterns:
  1. Request / Response : Client sends a frame (multipart upload, base64, batch, or video)
                          -> receives JSON with detected labels, normalized/pixel bboxes,
                          and optional (300,) MS-TCN coordinate vector.
  2. Live Pull / SSE    : Run with `--source 0` or `--source video.mp4` (or POST /stream/start)
                          -> MS-TCN reads GET /detections/latest, /detections/history,
                          or subscribes to real-time GET /detections/stream (SSE).
  3. Live Webhook Push  : Pass `--push-url http://<mstcn-host>:8002/yolo` (or POST /stream/push)
                          -> YOLO automatically POSTs each processed frame's JSON payload.

Run:
    python -m prototype.yolo_api --host 0.0.0.0 --port 8001
    python -m prototype.yolo_api --source "C:\\Users\\ASUS\\Desktop\\P02_10.MP4" --stride 3 --port 8001
    python -m prototype.yolo_api --source 0 --port 8001 --push-url http://127.0.0.1:8002/yolo

Interactive Swagger docs: http://localhost:8001/docs
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from prototype.vision_detector import KitchenObjectDetector  # noqa: E402
from scripts.run_live_detection import open_capture, parse_timestamp  # noqa: E402


# ── Pydantic Schemas ──────────────────────────────────────────────────────────


class FrameSize(BaseModel):
    width: int
    height: int


class BBoxNorm(BaseModel):
    """Normalized [0, 1] bounding-box location (center + corner formats)."""

    cx: float
    cy: float
    w: float
    h: float
    x1: float
    y1: float
    x2: float
    y2: float


class BBoxPx(BaseModel):
    """Pixel-space bounding-box location."""

    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    w: int
    h: int


class DetectionItem(BaseModel):
    class_id: int
    label: str
    confidence: float
    bbox: BBoxNorm
    bbox_px: BBoxPx


class FrameDetectionResponse(BaseModel):
    frame_id: int
    timestamp_sec: float
    frame_size: FrameSize
    inference_ms: float
    object_count: int
    objects: List[str]
    detections: List[DetectionItem]
    bbox_feature_vector: Optional[List[float]] = None


class Base64FrameRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG/PNG image (raw or data URI).")
    frame_id: int = 0
    timestamp_sec: float = 0.0
    conf: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    include_features: bool = False
    temporal_filter: bool = False


class BatchFrameItem(BaseModel):
    image_base64: str
    frame_id: Optional[int] = None
    timestamp_sec: Optional[float] = None


class BatchDetectRequest(BaseModel):
    frames: List[BatchFrameItem] = Field(..., min_length=1, max_length=120)
    conf: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    include_features: bool = False
    temporal_filter: bool = True
    reset_temporal: bool = True


class BatchDetectResponse(BaseModel):
    count: int
    total_inference_ms: float
    frames: List[FrameDetectionResponse]


class VideoDetectRequest(BaseModel):
    source: str = Field(..., description="Local video file path.")
    start_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: Optional[float] = Field(default=None, gt=0.0)
    stride: int = Field(default=5, ge=1)
    max_frames: int = Field(default=300, ge=1, le=2000)
    conf: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    include_features: bool = False


class VideoDetectResponse(BaseModel):
    source: str
    fps: float
    count: int
    frames: List[FrameDetectionResponse]


class StreamStartRequest(BaseModel):
    source: str = Field(..., description="Webcam index (e.g. '0') or video file path.")
    start_sec: float = Field(default=0.0, ge=0.0)
    stride: int = Field(default=3, ge=1)
    loop: bool = True
    push_url: Optional[str] = None
    include_features: bool = False


class PushConfigRequest(BaseModel):
    push_url: Optional[str] = Field(default=None, description="Target URL to POST frame JSON, or null to disable.")


class HistoryResponse(BaseModel):
    count: int
    frames: List[FrameDetectionResponse]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes (expected valid JPEG/PNG).")
    return frame


def _decode_base64_image(b64_text: str) -> np.ndarray:
    payload = b64_text.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}") from exc
    return _decode_image_bytes(raw)


# ── Service Runtime ───────────────────────────────────────────────────────────


class YoloApiService:
    """Thread-safe wrapper managing YOLO inference, live capture, history, and webhook push."""

    def __init__(self, detector: KitchenObjectDetector, history_size: int = 300) -> None:
        self.detector = detector
        self._detect_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._history: Deque[Dict[str, Any]] = deque(maxlen=max(10, history_size))
        self._latest: Optional[Dict[str, Any]] = None
        self._seq: int = 0

        self._stream_thread: Optional[threading.Thread] = None
        self._stream_stop = threading.Event()
        self._stream_source: Optional[str] = None
        self._stream_stride: int = 3

        self._push_url: Optional[str] = None
        self._push_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4)
        self._push_stop = threading.Event()
        self._push_errors: int = 0
        self._last_push_err_log: float = 0.0
        self._push_thread = threading.Thread(target=self._push_worker, daemon=True)
        self._push_thread.start()

    @property
    def stream_running(self) -> bool:
        return self._stream_thread is not None and self._stream_thread.is_alive()

    def detect_bgr(
        self,
        frame_bgr: np.ndarray,
        frame_id: int = 0,
        timestamp_sec: float = 0.0,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        include_features: bool = False,
        temporal_filter: bool = False,
    ) -> Dict[str, Any]:
        h_img, w_img = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        with self._detect_lock:
            res = self.detector.detect(
                frame_bgr,
                conf=conf,
                iou=iou,
                temporal_filter=temporal_filter,
            )
        inf_ms = (time.perf_counter() - t0) * 1000.0

        sorted_dets = sorted(res.detections, key=lambda d: d.conf, reverse=True)
        det_dicts = [d.to_dict(w_img, h_img) for d in sorted_dets]
        unique_labels = sorted({d.label for d in sorted_dets})

        return {
            "frame_id": int(frame_id),
            "timestamp_sec": round(float(timestamp_sec), 3),
            "frame_size": {"width": int(w_img), "height": int(h_img)},
            "inference_ms": round(inf_ms, 2),
            "object_count": len(det_dicts),
            "objects": unique_labels,
            "detections": det_dicts,
            "bbox_feature_vector": (
                [round(float(v), 5) for v in res.bbox_feature_vec.tolist()]
                if include_features
                else None
            ),
        }

    def record_frame(self, payload: Dict[str, Any], push: bool = True) -> Dict[str, Any]:
        """Store frame payload as latest/history and optionally push to configured webhook."""
        with self._state_lock:
            self._seq += 1
            self._latest = payload
            self._history.append(payload)
            push_url = self._push_url if push else None

        if push_url:
            if self._push_queue.full():
                try:
                    self._push_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._push_queue.put_nowait(payload)
            except queue.Full:
                pass
        return payload

    def reset_temporal(self) -> None:
        with self._detect_lock:
            self.detector.reset_temporal_state()

    def set_push_url(self, push_url: Optional[str]) -> Optional[str]:
        cleaned = push_url.strip() if push_url else None
        with self._state_lock:
            self._push_url = cleaned or None
            return self._push_url

    def get_push_url(self) -> Optional[str]:
        with self._state_lock:
            return self._push_url

    def _record_live_frame(self, payload: Dict[str, Any]) -> None:
        self.record_frame(payload, push=True)

    def _push_worker(self) -> None:
        while not self._push_stop.is_set():
            try:
                payload = self._push_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            target = self.get_push_url()
            if not target:
                continue
            try:
                req = urllib.request.Request(
                    target,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5):
                    pass
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._push_errors += 1
                now = time.monotonic()
                if now - self._last_push_err_log >= 5.0:
                    print(f"[YOLO API] Push to {target} failed ({self._push_errors} total): {exc}")
                    self._last_push_err_log = now

    def start_stream(
        self,
        source: str,
        start_sec: float = 0.0,
        stride: int = 3,
        loop: bool = True,
        push_url: Optional[str] = None,
        include_features: bool = False,
    ) -> None:
        self.stop_stream()
        # Validate that the source opens cleanly before spawning background capture
        probe = open_capture(source, WORKSPACE_ROOT)
        probe.release()

        if push_url is not None:
            self.set_push_url(push_url)

        self.reset_temporal()
        with self._state_lock:
            self._history.clear()
            self._latest = None
            self._stream_source = source
            self._stream_stride = max(1, int(stride))

        self._stream_stop.clear()
        self._stream_thread = threading.Thread(
            target=self._stream_loop,
            args=(source, max(0.0, float(start_sec)), max(1, int(stride)), bool(loop), bool(include_features)),
            daemon=True,
        )
        self._stream_thread.start()

    def stop_stream(self) -> None:
        self._stream_stop.set()
        if self._stream_thread is not None and self._stream_thread.is_alive():
            self._stream_thread.join(timeout=3.0)
        self._stream_thread = None
        with self._state_lock:
            self._stream_source = None

    def _stream_loop(
        self,
        source: str,
        start_sec: float,
        stride: int,
        loop: bool,
        include_features: bool,
    ) -> None:
        cap = open_capture(source, WORKSPACE_ROOT)
        is_cam = source.isdigit()
        if start_sec > 0 and not is_cam:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_delay = max(0.01, stride / src_fps)

        raw_idx = 0
        out_idx = 0
        t0 = time.perf_counter()

        try:
            while not self._stream_stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if not is_cam and loop:
                        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
                        raw_idx = 0
                        continue
                    break

                if raw_idx % stride != 0:
                    raw_idx += 1
                    continue
                raw_idx += 1

                pos_sec = (
                    (time.perf_counter() - t0)
                    if is_cam
                    else ((cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0)
                )
                payload = self.detect_bgr(
                    frame,
                    frame_id=out_idx,
                    timestamp_sec=pos_sec,
                    include_features=include_features,
                    temporal_filter=True,
                )
                out_idx += 1
                self._record_live_frame(payload)
                time.sleep(min(0.05, frame_delay * 0.25))
        finally:
            cap.release()

    def latest(self) -> tuple[int, Optional[Dict[str, Any]]]:
        with self._state_lock:
            return self._seq, self._latest

    def history(self, limit: int) -> List[Dict[str, Any]]:
        with self._state_lock:
            items = list(self._history)
        return items[-limit:] if limit > 0 else []

    def health(self) -> Dict[str, Any]:
        with self._state_lock:
            hist_len = len(self._history)
            stream_src = self._stream_source
            push_url = self._push_url
        return {
            "status": "ok",
            "backend": self.detector.backend,
            "onnx_path": str(self.detector.onnx_path),
            "num_classes": self.detector.num_classes,
            "conf": round(self.detector.conf, 3),
            "iou": round(self.detector.iou, 3),
            "stream_running": self.stream_running,
            "stream_source": stream_src,
            "push_url": push_url,
            "history_count": hist_len,
        }

    def shutdown(self) -> None:
        self.stop_stream()
        self._push_stop.set()
        if self._push_thread.is_alive():
            self._push_thread.join(timeout=2.0)


# ── App & Runtime Configuration ───────────────────────────────────────────────

_RUNTIME_CONFIG: Dict[str, Any] = {
    "backend": os.environ.get("YOLO_BACKEND", "onnx"),
    "onnx": os.environ.get("YOLO_ONNX", "exports/kitchen_yolov5s.onnx"),
    "conf": float(os.environ.get("YOLO_CONF", "0.25")),
    "iou": float(os.environ.get("YOLO_IOU", "0.45")),
    "source": os.environ.get("YOLO_SOURCE") or None,
    "start_sec": parse_timestamp(os.environ.get("YOLO_START", "0")),
    "stride": int(os.environ.get("YOLO_STRIDE", "3")),
    "push_url": os.environ.get("YOLO_PUSH_URL") or None,
    "include_features": os.environ.get("YOLO_INCLUDE_FEATURES", "").lower() in {"1", "true", "yes"},
}

_service: Optional[YoloApiService] = None


def _require_service() -> YoloApiService:
    if _service is None:
        raise HTTPException(status_code=503, detail="YOLO detector is not initialized yet.")
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    detector = KitchenObjectDetector(
        backend=_RUNTIME_CONFIG["backend"],
        onnx_path=_RUNTIME_CONFIG["onnx"],
        conf=_RUNTIME_CONFIG["conf"],
        iou=_RUNTIME_CONFIG["iou"],
    )
    _service = YoloApiService(detector)
    if _RUNTIME_CONFIG["push_url"]:
        _service.set_push_url(_RUNTIME_CONFIG["push_url"])
    if _RUNTIME_CONFIG["source"]:
        _service.start_stream(
            source=_RUNTIME_CONFIG["source"],
            start_sec=_RUNTIME_CONFIG["start_sec"],
            stride=_RUNTIME_CONFIG["stride"],
            loop=True,
            push_url=_RUNTIME_CONFIG["push_url"],
            include_features=_RUNTIME_CONFIG["include_features"],
        )
    print(
        f"[YOLO API] Ready (backend={detector.backend}, classes={detector.num_classes}, "
        f"stream={_RUNTIME_CONFIG['source'] or 'off'}, push={_RUNTIME_CONFIG['push_url'] or 'off'})"
    )
    try:
        yield
    finally:
        if _service is not None:
            _service.shutdown()
            _service = None


app = FastAPI(
    title="Multimodal Cooking Assistant — YOLO Detection API",
    description=(
        "30-class YOLOv5s kitchen object detection REST & streaming API. "
        "Emits object labels, normalized & pixel bounding-box locations, and optional "
        "MS-TCN coordinate feature vectors."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Discovery Endpoints ───────────────────────────────────────────────────────


@app.get("/health", summary="Check detector status and live stream state")
def health() -> Dict[str, Any]:
    return _require_service().health()


@app.get("/classes", summary="List all 30 kitchen object classes")
def list_classes() -> Dict[str, Any]:
    svc = _require_service()
    return {
        "num_classes": svc.detector.num_classes,
        "classes": {str(i): name for i, name in enumerate(svc.detector.class_names)},
        "class_list": list(svc.detector.class_names),
    }


@app.post("/reset", summary="Reset temporal flicker filter state")
def reset_temporal() -> Dict[str, Any]:
    _require_service().reset_temporal()
    return {"ok": True}


# ── On-Demand Detection Endpoints ─────────────────────────────────────────────


@app.post("/detect", response_model=FrameDetectionResponse, summary="Detect kitchen objects in an uploaded image")
async def detect_upload(
    file: UploadFile = File(..., description="JPEG or PNG image frame."),
    frame_id: int = Query(default=0, ge=0),
    timestamp_sec: float = Query(default=0.0, ge=0.0),
    conf: Optional[float] = Query(default=None, ge=0.05, le=0.95),
    iou: Optional[float] = Query(default=None, ge=0.05, le=0.95),
    include_features: bool = Query(default=False, description="Include 300-float MS-TCN bbox vector."),
    temporal_filter: bool = Query(default=False, description="Enable multi-frame flicker suppression."),
) -> Dict[str, Any]:
    svc = _require_service()
    raw_bytes = await file.read()
    frame = _decode_image_bytes(raw_bytes)
    payload = svc.detect_bgr(
        frame,
        frame_id=frame_id,
        timestamp_sec=timestamp_sec,
        conf=conf,
        iou=iou,
        include_features=include_features,
        temporal_filter=temporal_filter,
    )
    return svc.record_frame(payload, push=not svc.stream_running)


@app.post("/detect/base64", response_model=FrameDetectionResponse, summary="Detect objects in a base64-encoded image")
def detect_base64(body: Base64FrameRequest) -> Dict[str, Any]:
    svc = _require_service()
    frame = _decode_base64_image(body.image_base64)
    payload = svc.detect_bgr(
        frame,
        frame_id=body.frame_id,
        timestamp_sec=body.timestamp_sec,
        conf=body.conf,
        iou=body.iou,
        include_features=body.include_features,
        temporal_filter=body.temporal_filter,
    )
    return svc.record_frame(payload, push=not svc.stream_running)


@app.post("/detect/batch", response_model=BatchDetectResponse, summary="Detect objects across an ordered batch of frames")
def detect_batch(body: BatchDetectRequest) -> Dict[str, Any]:
    svc = _require_service()
    if body.reset_temporal:
        svc.reset_temporal()

    t_batch0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for idx, item in enumerate(body.frames):
        frame = _decode_base64_image(item.image_base64)
        fid = item.frame_id if item.frame_id is not None else idx
        ts = item.timestamp_sec if item.timestamp_sec is not None else 0.0
        payload = svc.detect_bgr(
            frame,
            frame_id=fid,
            timestamp_sec=ts,
            conf=body.conf,
            iou=body.iou,
            include_features=body.include_features,
            temporal_filter=body.temporal_filter,
        )
        svc.record_frame(payload, push=False)
        results.append(payload)
    total_ms = round((time.perf_counter() - t_batch0) * 1000.0, 2)
    return {"count": len(results), "total_inference_ms": total_ms, "frames": results}


@app.post("/detect/video", response_model=VideoDetectResponse, summary="Run frame-by-frame detection on a local video clip")
def detect_video(body: VideoDetectRequest) -> Dict[str, Any]:
    svc = _require_service()
    if body.source.strip().isdigit():
        raise HTTPException(
            status_code=400,
            detail="POST /detect/video is for video files. Use POST /stream/start for live webcams.",
        )
    try:
        cap = open_capture(body.source, WORKSPACE_ROOT)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not open video source: {exc}") from exc

    if body.start_sec > 0 and not body.source.isdigit():
        cap.set(cv2.CAP_PROP_POS_MSEC, body.start_sec * 1000.0)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    end_sec = (body.start_sec + body.duration_sec) if body.duration_sec is not None else None

    svc.reset_temporal()
    frames_out: List[Dict[str, Any]] = []
    raw_idx = 0

    try:
        while len(frames_out) < body.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            pos_sec = (cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if end_sec is not None and pos_sec > end_sec:
                break
            if raw_idx % body.stride != 0:
                raw_idx += 1
                continue
            raw_idx += 1
            frames_out.append(
                svc.detect_bgr(
                    frame,
                    frame_id=len(frames_out),
                    timestamp_sec=pos_sec,
                    conf=body.conf,
                    iou=body.iou,
                    include_features=body.include_features,
                    temporal_filter=True,
                )
            )
    finally:
        cap.release()

    return {
        "source": body.source,
        "fps": round(src_fps, 2),
        "count": len(frames_out),
        "frames": frames_out,
    }


# ── Live Stream & Webhook Push Endpoints ──────────────────────────────────────


@app.post("/stream/start", summary="Start live webcam/video detection stream")
def stream_start(body: StreamStartRequest) -> Dict[str, Any]:
    svc = _require_service()
    try:
        svc.start_stream(
            source=body.source,
            start_sec=body.start_sec,
            stride=body.stride,
            loop=body.loop,
            push_url=body.push_url,
            include_features=body.include_features,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "stream_running": svc.stream_running, "source": body.source, "push_url": svc.get_push_url()}


@app.post("/stream/stop", summary="Stop active live detection stream")
def stream_stop() -> Dict[str, Any]:
    svc = _require_service()
    svc.stop_stream()
    return {"ok": True, "stream_running": False}


@app.post("/stream/push", summary="Configure or disable automatic JSON webhook push")
def stream_push(body: PushConfigRequest) -> Dict[str, Any]:
    svc = _require_service()
    active_url = svc.set_push_url(body.push_url)
    return {"ok": True, "push_url": active_url}


@app.get("/detections/latest", response_model=FrameDetectionResponse, summary="Get latest live-stream detection JSON")
def detections_latest() -> Dict[str, Any]:
    svc = _require_service()
    _, payload = svc.latest()
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail="No live frame available yet. Start server with --source or call POST /stream/start.",
        )
    return payload


@app.get("/detections/history", response_model=HistoryResponse, summary="Get recent sliding window of live detections")
def detections_history(limit: int = Query(default=30, ge=1, le=300)) -> Dict[str, Any]:
    svc = _require_service()
    frames = svc.history(limit)
    return {"count": len(frames), "frames": frames}


@app.get("/detections/stream", summary="Subscribe to real-time live detections via Server-Sent Events (SSE)")
async def detections_stream(
    max_events: Optional[int] = Query(default=None, ge=1, description="Optional cap on streamed events (for tests)."),
) -> StreamingResponse:
    svc = _require_service()

    async def event_generator():
        last_seq = -1
        sent = 0
        while not svc._push_stop.is_set():
            seq, payload = svc.latest()
            if payload is not None and seq != last_seq:
                last_seq = seq
                yield f"data: {json.dumps(payload)}\n\n"
                sent += 1
                if max_events is not None and sent >= max_events:
                    break
            await asyncio.sleep(0.03)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── CLI Entrypoint ────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="FastAPI YOLO Detection Service (REST + SSE + Webhook Push)")
    parser.add_argument("--backend", type=str, default="onnx", choices=["onnx", "world", "auto"])
    parser.add_argument("--onnx", type=str, default="exports/kitchen_yolov5s.onnx", help="ONNX model path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Default confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="Default NMS IoU threshold.")
    parser.add_argument("--source", type=str, default=None, help="Optional live video path or webcam index ('0').")
    parser.add_argument("--start", type=str, default="0", help="Start timestamp for video source.")
    parser.add_argument("--stride", type=int, default=3, help="Process every Nth frame in live stream mode.")
    parser.add_argument("--push-url", type=str, default=None, help="Optional MS-TCN URL to POST each frame's JSON.")
    parser.add_argument(
        "--include-features",
        action="store_true",
        help="Include 300-float MS-TCN bbox_feature_vector in live stream & push payloads.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8001, help="HTTP port (8001 avoids DAG port 8000).")
    args = parser.parse_args()

    _RUNTIME_CONFIG.update(
        {
            "backend": args.backend,
            "onnx": args.onnx,
            "conf": args.conf,
            "iou": args.iou,
            "source": args.source,
            "start_sec": parse_timestamp(args.start),
            "stride": args.stride,
            "push_url": args.push_url,
            "include_features": args.include_features,
        }
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
