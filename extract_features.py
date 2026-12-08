import torch
from transformers import VideoMAEImageProcessor, VideoMAEModel
import cv2 as cv
import numpy as np
from pathlib import Path
from collections import deque
import shutil
from tqdm import tqdm

DRIVE_VIDEOS_ROOT = Path(r"G:\My Drive\EPIC_videos\EPIC-KITCHENS")
LOCAL_TMP_VIDEO = Path(r"C:\tas_epic\tmp_video.mp4")
FEATURES_OUT_DIR = Path(r"C:\tas_epic\data\features")

MODEL_NAME = "MCG-NJU/videomae-base"
TARGET_HZ = 5.0
NUM_FRAMES = 16
CLIP_SPAN_SEC = 1.28
BATCH_SIZE = 32


def load_videomae(device: str = "cuda"):
    processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
    model = VideoMAEModel.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device).eval()
    return processor, model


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

    # Precompute required frame indices for every 0.2s step
    step_indices = [get_clip_indices(t / TARGET_HZ, native_fps, total_frames) for t in range(num_steps)]

    # Keep a sliding window of decoded frames (~2 seconds worth) in RAM
    max_window = int(np.ceil((CLIP_SPAN_SEC + 1.0) * native_fps)) + 16
    buffer = deque()  # stores (frame_idx, frame_224)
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

        # Advance sequential video reader up to max_needed
        while next_frame_to_read <= max_needed:
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                last_valid_frame = cv.resize(frame_rgb, (224, 224))
            # If video ends a few frames early due to container metadata, repeat last valid frame
            buffer.append((next_frame_to_read, last_valid_frame))
            if len(buffer) > max_window:
                buffer.popleft()
            next_frame_to_read += 1

        # Drop frames older than min_needed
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
    video_paths = sorted(DRIVE_VIDEOS_ROOT.rglob("*.MP4"))
    print(f"Found {len(video_paths)} MP4 files in {DRIVE_VIDEOS_ROOT}")

    if not video_paths:
        return

    processor, model = load_videomae("cuda")

    for drive_mp4 in tqdm(video_paths, desc="Extracting VideoMAE features"):
        video_id = drive_mp4.stem
        out_pt = FEATURES_OUT_DIR / f"{video_id}.pt"

        if out_pt.exists() and out_pt.stat().st_size > 0:
            continue

        try:
            with open(drive_mp4, "rb") as fsrc, open(LOCAL_TMP_VIDEO, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=8 * 1024 * 1024)
        except OSError as e:
            print(f"\n[Skip] {video_id} still syncing on Drive ({e})")
            continue

        feats = extract_video_features_streaming(LOCAL_TMP_VIDEO, processor, model, "cuda")

        tmp_pt = out_pt.with_suffix(".pt.tmp")
        torch.save(feats, tmp_pt)
        tmp_pt.replace(out_pt)

    if LOCAL_TMP_VIDEO.exists():
        LOCAL_TMP_VIDEO.unlink()


if __name__ == "__main__":
    main()