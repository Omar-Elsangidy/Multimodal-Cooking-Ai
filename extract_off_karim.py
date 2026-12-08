import math
import queue
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import VideoMAEImageProcessor, VideoMAEModel

DATA_DIR = Path(r"C:\tas_epic\data")
FEATURES_OUT_DIR = Path(r"C:\tas_epic\data\features")
TMP_DIR = Path(r"C:\tas_epic\tmp_vids")

# Karim's shared Drive mounted via Google Drive for Desktop
GDRIVE_EPIC_DIR = Path(r"G:\.shortcut-targets-by-id\1JrHQVaDDG6qVZoiDaulFqESLCaQa5yMq\EPIC-KITCHENS")

MODEL_NAME = "MCG-NJU/videomae-base"
TARGET_HZ = 5.0
NUM_FRAMES = 16
CLIP_SPAN_SEC = 1.28
BATCH_SIZE = 32
DOWNLOAD_WORKERS = 6   # Lowered from 16 to avoid Bristol read timeouts
MAX_VIDEO_MB = None    # Unlocked for final P03 straggler pass

PARTICIPANTS = ["P01", "P02", "P03"]

EPIC55_TEMPLATES = [
    "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train/{p}/{v}.MP4",
    "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/test/{p}/{v}.MP4",
]
EPIC100_TEMPLATES = [
    "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/EPIC-KITCHENS/{p}/videos/{v}.MP4",
    "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/videos/{p}/{v}.MP4",
    "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/videos/train/{p}/{v}.MP4",
    "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/videos/test/{p}/{v}.MP4",
]


def load_videomae(device: str = "cuda"):
    processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
    model = VideoMAEModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device).eval()
    return processor, model


def find_gdrive_video(participant_id: str, video_id: str) -> Path | None:
    p_dir = GDRIVE_EPIC_DIR / participant_id
    if not p_dir.exists():
        return None
    for candidate in [p_dir / "videos" / f"{video_id}.MP4", p_dir / f"{video_id}.MP4"]:
        if candidate.exists():
            return candidate
    return None


def get_candidate_urls(participant_id: str, video_id: str) -> list[str]:
    suffix_num = int(video_id.split("_")[1])
    templates = EPIC100_TEMPLATES if suffix_num >= 100 else EPIC55_TEMPLATES
    return [tmpl.format(p=participant_id, v=video_id) for tmpl in templates]


def resolve_url_and_size(urls: list[str]) -> tuple[str | None, int, str]:
    for url in urls:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                accept_ranges = resp.headers.get("Accept-Ranges", "")
                return url, total, accept_ranges
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            tqdm.write(f"[HTTP {e.code}] {url}")
            return None, 0, ""
        except Exception as e:
            tqdm.write(f"[HEAD Error] {url}: {e}")
            return None, 0, ""
    return None, 0, ""


def download_video_fast(urls: list[str], dest: Path, num_workers: int = DOWNLOAD_WORKERS) -> bool:
    url, total, accept_ranges = resolve_url_and_size(urls)
    if url is None:
        tqdm.write(f"[404 Skip] {dest.stem} not found on Bristol mirror")
        return False

    # Reuse already-completed temp file in tmp_vids if its exact byte size matches!
    if dest.exists() and total > 0 and dest.stat().st_size == total:
        tqdm.write(f"[Reuse Cached] {dest.name} ({total / (1024**2):.1f} MB)")
        return True

    if MAX_VIDEO_MB is not None and total > MAX_VIDEO_MB * 1024 * 1024:
        tqdm.write(f"[Skip >{MAX_VIDEO_MB}MB] {dest.stem} ({total / (1024**3):.2f} GB)")
        return False

    try:
        with open(dest, "wb") as f:
            if total > 0:
                f.truncate(total)

        if total == 0 or accept_ranges.lower() != "bytes":
            with urllib.request.urlopen(url, timeout=120) as resp, open(dest, "wb") as f:
                while chunk := resp.read(8 * 1024 * 1024):
                    f.write(chunk)
            return True

        part_size = math.ceil(total / num_workers)
        ranges = [(i * part_size, min(total - 1, (i + 1) * part_size - 1)) for i in range(num_workers)]

        with tqdm(total=total, unit="B", unit_scale=True, desc=f"DL {dest.stem}", ncols=80, leave=False) as pbar:
            def fetch_part(byte_range):
                start, end = byte_range
                if start > end:
                    return
                for attempt in range(3):
                    try:
                        part_req = urllib.request.Request(
                            url,
                            headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
                        )
                        with urllib.request.urlopen(part_req, timeout=120) as r, open(dest, "r+b") as f:
                            f.seek(start)
                            while chunk := r.read(1024 * 1024):
                                f.write(chunk)
                                pbar.update(len(chunk))
                        return
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 * (attempt + 1))

            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                list(pool.map(fetch_part, ranges))

        return True
    except Exception as e:
        tqdm.write(f"[Download Error] {dest.stem}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def get_clip_indices(center_sec: float, native_fps: float, total_frames: int) -> np.ndarray:
    half_span = CLIP_SPAN_SEC / 2.0
    timestamps = np.linspace(center_sec - half_span, center_sec + half_span, NUM_FRAMES)
    indices = np.round(timestamps * native_fps).astype(np.int64)
    return np.clip(indices, 0, total_frames - 1)


@torch.no_grad()
def extract_video_features_streaming(
    video_path: Path,
    processor: VideoMAEImageProcessor,
    model: VideoMAEModel,
    device: str = "cuda",
) -> torch.Tensor:
    cap = cv.VideoCapture(str(video_path))
    native_fps = cap.get(cv.CAP_PROP_FPS)
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

    if native_fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError(f"Invalid video metadata for {video_path}")

    duration_sec = total_frames / native_fps
    num_steps = int(duration_sec * TARGET_HZ)
    step_indices = [get_clip_indices(t / TARGET_HZ, native_fps, total_frames) for t in range(num_steps)]

    max_window = int(np.ceil((CLIP_SPAN_SEC + 1.0) * native_fps)) + 16
    buffer = deque()
    next_frame_to_read = 0
    last_valid_frame = None

    all_features = []
    batch_clips = []

    def flush_batch():
        if not batch_clips:
            return
        inputs = processor(batch_clips, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.float16)
        outputs = model(pixel_values=pixel_values)
        pooled = outputs.last_hidden_state.mean(dim=1)
        all_features.append(pooled.cpu())
        batch_clips.clear()

    for idx_arr in step_indices:
        min_needed = int(idx_arr[0])
        max_needed = int(idx_arr[-1])

        while next_frame_to_read <= max_needed:
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                last_valid_frame = cv.resize(frame_rgb, (224, 224))
            buffer.append((next_frame_to_read, last_valid_frame))
            if len(buffer) > max_window:
                buffer.popleft()
            next_frame_to_read += 1

        while buffer and buffer[0][0] < min_needed:
            buffer.popleft()

        base_idx = buffer[0][0]
        clip = [buffer[i - base_idx][1] for i in idx_arr]
        batch_clips.append(clip)

        if len(batch_clips) == BATCH_SIZE:
            flush_batch()

    flush_batch()
    cap.release()
    return torch.cat(all_features, dim=0)


def main():
    FEATURES_OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "annotations" / "EPIC_100_train.csv")
    val_df = pd.read_csv(DATA_DIR / "annotations" / "EPIC_100_validation.csv")
    df = pd.concat([train_df, val_df], ignore_index=True)

    if PARTICIPANTS is not None:
        df = df[df["participant_id"].isin(PARTICIPANTS)]

    videos = list(
        df[["participant_id", "video_id"]]
        .drop_duplicates()
        .sort_values(["participant_id", "video_id"])
        .to_records(index=False)
    )

    pending = [
        (p, v) for p, v in videos
        if not ((FEATURES_OUT_DIR / f"{v}.pt").exists() and (FEATURES_OUT_DIR / f"{v}.pt").stat().st_size > 0)
    ]

    gdrive_hits = sum(1 for p, v in pending if find_gdrive_video(p, v) is not None)
    cached_hits = sum(1 for _, v in pending if (TMP_DIR / f"{v}.MP4").exists())
    print(
        f"Total: {len(videos)} | Done: {len(videos) - len(pending)} | "
        f"Remaining: {len(pending)} ({gdrive_hits} via G: Drive, {cached_hits} in tmp_vids)"
    )

    processor, model = load_videomae("cuda")
    q = queue.Queue(maxsize=1)  # Strictly 1 new download buffered ahead of GPU

    def producer():
        for p, v in pending:
            gdrive_path = find_gdrive_video(p, v)
            if gdrive_path is not None:
                q.put((v, gdrive_path, False, True))
                continue
            tmp_vid = TMP_DIR / f"{v}.MP4"
            ok = download_video_fast(get_candidate_urls(p, v), tmp_vid)
            q.put((v, tmp_vid, True, ok))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()

    for _ in tqdm(range(len(pending)), desc="Total Progress", ncols=80):
        item = q.get()
        if item is None:
            break
        video_id, vid_path, is_temp, ok = item
        out_pt = FEATURES_OUT_DIR / f"{video_id}.pt"
        try:
            if not ok:
                continue
            feats = extract_video_features_streaming(vid_path, processor, model, "cuda")
            tmp_pt = out_pt.with_suffix(".pt.tmp")
            torch.save(feats, tmp_pt)
            tmp_pt.replace(out_pt)
        except Exception as e:
            tqdm.write(f"[Error] {video_id}: {e}")
        finally:
            if is_temp and vid_path.exists():
                vid_path.unlink()


if __name__ == "__main__":
    main()