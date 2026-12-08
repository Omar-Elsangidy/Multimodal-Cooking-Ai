import math
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque

import cv2 as cv
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import VideoMAEImageProcessor, VideoMAEModel

DATA_DIR = Path(r"C:\tas_epic\data")
LOCAL_TMP_VIDEO = Path(r"C:\tas_epic\tmp_video.mp4")
FEATURES_OUT_DIR = Path(r"C:\tas_epic\data\features")

MODEL_NAME = "MCG-NJU/videomae-base"
TARGET_HZ = 5.0
NUM_FRAMES = 16
CLIP_SPAN_SEC = 1.28
BATCH_SIZE = 32
DOWNLOAD_WORKERS = 16

# Filter to specific participants if you want to batch (e.g., ["P01", "P02", "P03"]), or None for ALL
PARTICIPANTS = ["P01", "P02", "P03"]

EPIC55_BASE = "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train"
EPIC100_BASE = "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/videos/train"


def load_videomae(device: str = "cuda"):
    processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
    model = VideoMAEModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device).eval()
    return processor, model


def get_video_url(participant_id: str, video_id: str) -> str:
    # Videos numbered >= 100 (e.g., P01_101) belong to the EPIC-100 extension bucket
    suffix_num = int(video_id.split("_")[1])
    base = EPIC100_BASE if suffix_num >= 100 else EPIC55_BASE
    return f"{base}/{participant_id}/{video_id}.MP4"


def download_video_fast(url: str, dest: Path, num_workers: int = DOWNLOAD_WORKERS):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        accept_ranges = resp.headers.get("Accept-Ranges", "")

    with open(dest, "wb") as f:
        if total > 0:
            f.truncate(total)

    if total == 0 or accept_ranges.lower() != "bytes":
        with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f:
            while chunk := resp.read(8 * 1024 * 1024):
                f.write(chunk)
        return

    part_size = math.ceil(total / num_workers)
    ranges = [(i * part_size, min(total - 1, (i + 1) * part_size - 1)) for i in range(num_workers)]

    with tqdm(total=total, unit="B", unit_scale=True, desc=f"DL {dest.stem}", ncols=80, leave=False) as pbar:
        def fetch_part(byte_range):
            start, end = byte_range
            if start > end:
                return
            part_req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(part_req, timeout=60) as r, open(dest, "r+b") as f:
                f.seek(start)
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
                    pbar.update(len(chunk))

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            list(pool.map(fetch_part, ranges))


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

    train_df = pd.read_csv(DATA_DIR / "annotations" / "EPIC_100_train.csv")
    val_df = pd.read_csv(DATA_DIR / "annotations" / "EPIC_100_validation.csv")
    df = pd.concat([train_df, val_df], ignore_index=True)

    if PARTICIPANTS is not None:
        df = df[df["participant_id"].isin(PARTICIPANTS)]

    videos = (
        df[["participant_id", "video_id"]]
        .drop_duplicates()
        .sort_values(["participant_id", "video_id"])
        .to_records(index=False)
    )

    print(f"Target videos: {len(videos)}")
    processor, model = load_videomae("cuda")

    for participant_id, video_id in tqdm(videos, desc="Total Progress", ncols=80):
        out_pt = FEATURES_OUT_DIR / f"{video_id}.pt"
        if out_pt.exists() and out_pt.stat().st_size > 0:
            continue

        url = get_video_url(participant_id, video_id)
        try:
            download_video_fast(url, LOCAL_TMP_VIDEO)
            feats = extract_video_features_streaming(LOCAL_TMP_VIDEO, processor, model, "cuda")

            tmp_pt = out_pt.with_suffix(".pt.tmp")
            torch.save(feats, tmp_pt)
            tmp_pt.replace(out_pt)
        except Exception as e:
            tqdm.write(f"[Error] {video_id}: {e}")
        finally:
            if LOCAL_TMP_VIDEO.exists():
                LOCAL_TMP_VIDEO.unlink()


if __name__ == "__main__":
    main()