"""Phone/Tablet Web Dashboard (Flask) for YOLO -> CaptainCook4D DAG Recipe Detection.

Streams annotated 30-class YOLOv5s video and feeds detected kitchen objects into
Anas's CaptainCook4D DAG (`YoloDagConnector`) so the system automatically identifies
what is being cooked, ranks the top recipe matches, and shows ready recipe steps.

Usage:
    python -m prototype.web_dashboard --source "C:\\Users\\ASUS\\Desktop\\P02_10.MP4" --stride 3 --host 0.0.0.0 --port 5000
    python -m prototype.web_dashboard --source 0 --host 0.0.0.0 --port 5000
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from flask import Flask, Response, jsonify, render_template_string, request

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from prototype.dag_connector import DagMatchState, YoloDagConnector  # noqa: E402
from prototype.vision_detector import KitchenObjectDetector  # noqa: E402
from scripts.run_live_detection import open_capture, parse_timestamp  # noqa: E402

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multimodal Cooking Assistant — YOLO + DAG</title>
  <style>
    :root {
      --bg: #0f131a; --card: #181e28; --border: #2a3342; --text: #eef2f7;
      --muted: #9aa5b5; --accent: #38bdf8; --green: #22c55e; --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 14px 18px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    header h1 { margin: 0; font-size: 1.1rem; color: var(--accent); }
    .grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 14px; padding: 14px; max-width: 1360px; margin: 0 auto; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .card h2 { margin: 0 0 10px; font-size: 0.86rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
    img.stream { width: 100%; border-radius: 10px; display: block; background: #000; }
    .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #263142; }
    .badge.ok { background: rgba(34,197,94,0.2); color: var(--green); }
    .badge.detecting { background: rgba(245,158,11,0.18); color: var(--warn); }
    .pill { display: inline-block; padding: 4px 9px; margin: 3px; border-radius: 999px; background: #232d3d; border: 1px solid #324056; font-size: 0.82rem; }
    .pill b { color: var(--accent); }
    .pill.match { background: rgba(34,197,94,0.14); border-color: rgba(34,197,94,0.45); color: #bbf7d0; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    select, button, input[type=range] { background: #222b38; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; }
    button { cursor: pointer; font-weight: 600; }
    button:hover { border-color: var(--accent); }
    .stat-row { display: flex; justify-content: space-between; font-size: 0.9rem; padding: 5px 0; border-bottom: 1px solid #222a36; }
    .stat-row:last-child { border-bottom: none; }
    .bar-wrap { width: 100%; height: 8px; background: #262f3d; border-radius: 999px; overflow: hidden; margin: 8px 0 6px; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); transition: width 0.25s; }
    ul.steps { list-style: none; padding: 0; margin: 0; }
    ul.steps li { padding: 7px 10px; border-radius: 8px; margin-bottom: 6px; background: #202734; border-left: 3px solid var(--accent); font-size: 0.86rem; }
  </style>
</head>
<body>
  <header>
    <h1>Multimodal Cooking Assistant <span class="badge ok" id="modelBadge">YOLO + DAG</span></h1>
    <div class="controls">
      <select id="recipeSelect" onchange="setRecipe(this.value)">
        <option value="">Auto-Detect Recipe (YOLO -> DAG)</option>
        {% for rid, name in recipes %}
        <option value="{{ rid }}">{{ name }}</option>
        {% endfor %}
      </select>
      <button id="pauseBtn" onclick="togglePause()">Pause</button>
      <button onclick="restartVideo()">Restart</button>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Live Object Detection Stream</h2>
      <img class="stream" src="/video_feed" alt="Live YOLO Stream" />
      <div style="margin-top:10px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:0.9rem;">
        <span><strong>Time:</strong> <span id="timeText">00:00</span></span>
        <span><strong>Inference FPS:</strong> <span id="fpsText">0.0</span></span>
        <span><strong>Frame Boxes:</strong> <span id="boxCount">0</span></span>
      </div>
    </div>

    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <h2>DAG Auto-Selected Recipe</h2>
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
          <strong id="recipeName" style="font-size:1.15rem;">Waiting for objects...</strong>
          <span class="badge detecting" id="lockBadge">DETECTING</span>
        </div>
        <div class="bar-wrap"><div class="bar-fill" id="confBar" style="width:0%"></div></div>
        <div style="font-size:0.84rem; color:var(--muted); margin-bottom:8px;" id="topCandidates">Top candidates: --</div>
        <div><strong style="font-size:0.82rem; color:var(--muted);">Matched Recipe Objects:</strong></div>
        <div id="matchedObjs" style="margin-top:4px;"><span style="color:var(--muted)">none yet</span></div>
      </div>

      <div class="card">
        <h2>Ready Recipe Steps (Step 1 / Prerequisites Met)</h2>
        <ul class="steps" id="nextSteps"><li style="border-left-color:var(--muted)">Detecting recipe...</li></ul>
      </div>

      <div class="card">
        <h2>Detected In Current Frame</h2>
        <div id="liveObjects"><span style="color:var(--muted)">Waiting for frames...</span></div>
      </div>

      <div class="card">
        <h2>Confidence Threshold: <span id="confVal">0.25</span></h2>
        <input id="confSlider" type="range" min="0.10" max="0.80" step="0.05" value="0.25" style="width:100%" oninput="setConf(this.value)" />
      </div>
    </div>
  </div>

  <script>
    async function setRecipe(rid) {
      await fetch('/api/control', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({recipe_id: rid || null}) });
    }
    async function setConf(val) {
      document.getElementById('confVal').textContent = parseFloat(val).toFixed(2);
      await fetch('/api/control', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({conf: parseFloat(val)}) });
    }
    async function togglePause() {
      const res = await fetch('/api/control', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({toggle_pause: true}) });
      const data = await res.json();
      document.getElementById('pauseBtn').textContent = data.paused ? 'Resume' : 'Pause';
    }
    async function restartVideo() {
      await fetch('/api/control', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({restart: true}) });
    }
    async function poll() {
      try {
        const res = await fetch('/api/state');
        const s = await res.json();
        if (!s || !s.backend) return;

        document.getElementById('modelBadge').textContent = s.backend.toUpperCase() + ' (' + s.num_classes + ' cls) -> DAG';
        const sec = Math.floor(s.timestamp_sec || 0);
        const mm = String(Math.floor(sec / 60)).padStart(2, '0');
        const ss = String(sec % 60).padStart(2, '0');
        document.getElementById('timeText').textContent = mm + ':' + ss;
        document.getElementById('fpsText').textContent = (s.fps || 0).toFixed(1);
        document.getElementById('boxCount').textContent = s.detections.length;
        document.getElementById('pauseBtn').textContent = s.paused ? 'Resume' : 'Pause';
        document.getElementById('confVal').textContent = (s.conf || 0.25).toFixed(2);
        document.getElementById('confSlider').value = s.conf || 0.25;

        document.getElementById('liveObjects').innerHTML = s.detections.length
          ? s.detections.map(d => `<span class="pill"><b>${d.label}</b> ${(d.conf * 100).toFixed(0)}%</span>`).join('')
          : '<span style="color:var(--muted)">none</span>';

        const dag = s.dag;
        if (dag) {
          const pct = Math.min(100, Math.round((dag.confidence || 0) * 100));
          document.getElementById('recipeName').textContent = dag.is_confident
            ? dag.selected_recipe_name
            : 'Detecting Recipe... (' + dag.selected_recipe_name + '?)';
          document.getElementById('confBar').style.width = pct + '%';
          const lockEl = document.getElementById('lockBadge');
          lockEl.textContent = dag.locked ? `LOCKED (${pct}%)` : (dag.is_confident ? `MATCH (${pct}%)` : `UNCERTAIN (${pct}%)`);
          lockEl.className = 'badge ' + (dag.locked ? 'ok' : 'detecting');

          document.getElementById('topCandidates').textContent = 'Top-3: ' + (dag.top_k_candidates || [])
            .map(([id, name, sc]) => `${name} (${Math.round(sc * 100)}%)`).join('  |  ');

          document.getElementById('matchedObjs').innerHTML = (dag.matched_recipe_objects || []).length
            ? dag.matched_recipe_objects.map(o => `<span class="pill match">${o}</span>`).join('')
            : '<span style="color:var(--muted)">none matched yet</span>';

          document.getElementById('nextSteps').innerHTML = (dag.next_steps || []).length
            ? dag.next_steps.slice(0, 4).map(([sid, desc]) => `<li><strong>[${sid}]</strong> ${desc}</li>`).join('')
            : '<li style="border-left-color:var(--muted)">No ready steps</li>';
        }
      } catch (e) {}
    }
    setInterval(poll, 300);
    poll();
  </script>
</body>
</html>
"""


def _dag_to_dict(dag_state: DagMatchState) -> Dict[str, Any]:
    return {
        "selected_recipe_id": dag_state.selected_recipe_id,
        "selected_recipe_name": dag_state.selected_recipe_name,
        "confidence": dag_state.confidence,
        "is_confident": dag_state.is_confident,
        "locked": dag_state.locked,
        "top_k_candidates": dag_state.top_k_candidates,
        "observed_yolo_labels": dag_state.observed_yolo_labels,
        "matched_recipe_objects": dag_state.matched_recipe_objects,
        "missing_recipe_objects": dag_state.missing_recipe_objects,
        "next_steps": dag_state.next_steps,
        "total_steps": dag_state.total_steps,
    }


class DashboardRuntime:
    """Thread-safe video + YOLO + DAG worker serving frames and JSON state to Flask."""

    def __init__(
        self,
        detector: KitchenObjectDetector,
        dag_connector: YoloDagConnector,
        source: str,
        start_sec: float,
        stride: int,
    ) -> None:
        self.detector = detector
        self.dag_connector = dag_connector
        self.source = source
        self.start_sec = start_sec
        self.stride = max(1, stride)
        self.lock = threading.Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.class_counts: Counter = Counter()
        self.paused = False
        self.restart_requested = False
        self.stop_event = threading.Event()
        initial_dag = self.dag_connector.update([])
        self.latest_state: Dict[str, Any] = {
            "backend": self.detector.backend,
            "num_classes": self.detector.num_classes,
            "frame_size": None,
            "timestamp_sec": 0.0,
            "fps": 0.0,
            "conf": round(self.detector.conf, 2),
            "paused": False,
            "objects": [],
            "detections": [],
            "top_counts": [],
            "dag": _dag_to_dict(initial_dag),
        }

    def start(self) -> None:
        thread = threading.Thread(target=self._loop, daemon=True)
        thread.start()

    def _loop(self) -> None:
        cap = open_capture(self.source, WORKSPACE_ROOT)
        if self.start_sec > 0 and not self.source.isdigit():
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_sec * 1000.0)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_delay = max(0.01, self.stride / src_fps)
        raw_idx = 0
        consecutive_misses = 0
        t0 = time.perf_counter()

        try:
            while not self.stop_event.is_set():
                with self.lock:
                    if self.restart_requested and not self.source.isdigit():
                        cap.set(cv2.CAP_PROP_POS_MSEC, self.start_sec * 1000.0)
                        self.class_counts.clear()
                        self.dag_connector.reset()
                        raw_idx = 0
                        consecutive_misses = 0
                        self.restart_requested = False
                    paused = self.paused

                if paused:
                    time.sleep(0.05)
                    continue

                ok, frame = cap.read()
                if not ok:
                    if not self.source.isdigit():
                        consecutive_misses += 1
                        target_ms = 0.0 if consecutive_misses > 1 else self.start_sec * 1000.0
                        cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
                        raw_idx = 0
                        if consecutive_misses > 3:
                            time.sleep(0.05)
                        continue
                    break
                consecutive_misses = 0

                if raw_idx % self.stride != 0:
                    raw_idx += 1
                    continue
                raw_idx += 1

                pos_sec = (
                    (time.perf_counter() - t0)
                    if self.source.isdigit()
                    else ((cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0)
                )
                t_inf0 = time.perf_counter()
                with self.lock:
                    res = self.detector.detect(frame)
                    vis = self.detector.draw_boxes(frame, res.detections)
                    inf_fps = 1.0 / max(1e-6, time.perf_counter() - t_inf0)

                    frame_labels = [d.label for d in res.detections]
                    for lbl in frame_labels:
                        self.class_counts[lbl] += 1
                    dag_state = self.dag_connector.update(res.detections)

                    # Overlay detected recipe banner at top of stream
                    if dag_state.locked:
                        hud = f"{dag_state.selected_recipe_name} [LOCKED {int(dag_state.confidence * 100)}%]"
                    elif dag_state.is_confident:
                        hud = f"{dag_state.selected_recipe_name} [MATCH {int(dag_state.confidence * 100)}%]"
                    else:
                        hud = f"Detecting... ({dag_state.selected_recipe_name}? {int(dag_state.confidence * 100)}%)"
                    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 22 + len(hud) * 10), 38), (20, 20, 20), -1)
                    cv2.putText(vis, hud, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (56, 189, 248), 2, cv2.LINE_AA)

                    ok_jpg, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if ok_jpg:
                        self.latest_jpeg = buf.tobytes()

                    frame_h, frame_w = frame.shape[:2]
                    det_list: List[Dict[str, Any]] = [
                        {**d.to_dict(frame_w, frame_h), "conf": round(d.conf, 3)}
                        for d in sorted(res.detections, key=lambda x: x.conf, reverse=True)
                    ]
                    self.latest_state = {
                        "backend": self.detector.backend,
                        "num_classes": self.detector.num_classes,
                        "frame_size": {"width": frame_w, "height": frame_h},
                        "timestamp_sec": round(pos_sec, 2),
                        "fps": round(inf_fps, 1),
                        "conf": round(self.detector.conf, 2),
                        "paused": self.paused,
                        "objects": sorted({d.label for d in res.detections}),
                        "detections": det_list,
                        "top_counts": self.class_counts.most_common(10),
                        "dag": _dag_to_dict(dag_state),
                    }

                time.sleep(min(0.05, frame_delay * 0.25))
        finally:
            cap.release()


def create_app(runtime: DashboardRuntime) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        recipes = sorted((rid, dag.recipe_name) for rid, dag in runtime.dag_connector.recipes.items())
        return render_template_string(HTML_TEMPLATE, recipes=recipes)

    @app.route("/api/state")
    def api_state():
        with runtime.lock:
            return jsonify(runtime.latest_state)

    @app.route("/api/control", methods=["POST"])
    def api_control():
        data = request.get_json(silent=True) or {}
        with runtime.lock:
            if "recipe_id" in data:
                runtime.dag_connector.set_recipe(data["recipe_id"])
                dag_state = runtime.dag_connector.update([])
                runtime.latest_state["dag"] = _dag_to_dict(dag_state)
            if "conf" in data and data["conf"] is not None:
                runtime.detector.conf = max(0.05, min(0.95, float(data["conf"])))
            if data.get("toggle_pause"):
                runtime.paused = not runtime.paused
            if data.get("restart"):
                runtime.restart_requested = True
                runtime.paused = False
            paused = runtime.paused
            runtime.latest_state["paused"] = paused
            runtime.latest_state["conf"] = round(runtime.detector.conf, 2)
        return jsonify({"ok": True, "paused": paused})

    @app.route("/video_feed")
    def video_feed():
        def generate():
            while not runtime.stop_event.is_set():
                with runtime.lock:
                    jpg = runtime.latest_jpeg
                if jpg is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.04)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Flask Phone/Tablet UI for YOLO -> DAG Recipe Detection")
    parser.add_argument("--source", type=str, required=True, help="Video path or webcam index ('0').")
    parser.add_argument("--detector", type=str, default="onnx", choices=["onnx", "world", "auto"])
    parser.add_argument("--onnx", type=str, default="exports/kitchen_yolov5s.onnx", help="ONNX model path.")
    parser.add_argument("--recipe", type=str, default=None, help="Optional recipe ID to pin (default: auto-detect).")
    parser.add_argument("--dag-url", type=str, default=None, help="Optional FastAPI DAG URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--start", type=str, default="0", help="Start timestamp (seconds, MM:SS, or HH:MM:SS).")
    parser.add_argument("--stride", type=int, default=3, help="Process every Nth video frame.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (0.0.0.0 for LAN phone/tablet).")
    parser.add_argument("--port", type=int, default=5000, help="HTTP port.")
    args = parser.parse_args()

    detector = KitchenObjectDetector(
        backend=args.detector,
        onnx_path=args.onnx,
        conf=args.conf,
        iou=args.iou,
    )
    dag_connector = YoloDagConnector(forced_recipe_id=args.recipe, dag_api_url=args.dag_url)
    runtime = DashboardRuntime(detector, dag_connector, args.source, parse_timestamp(args.start), args.stride)
    runtime.start()
    app = create_app(runtime)
    print(
        f"Web dashboard running at http://{args.host}:{args.port} "
        f"(backend={detector.backend}, classes={detector.num_classes}, recipes={len(dag_connector.recipes)})"
    )
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
