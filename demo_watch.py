import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from extract_off_karim import TARGET_HZ, extract_video_features_streaming, load_videomae
from train_mstcn import MSTCN2, timestamp_to_sec

# ---------------- CONFIG ----------------
ROOT_DIR = Path(r"C:\tas_epic")
CKPT_PATH = ROOT_DIR / "weights" / "mstcn2_best.pt"
TRAIN_CSV = ROOT_DIR / "data" / "annotations" / "EPIC_100_train.csv"
VAL_CSV = ROOT_DIR / "data" / "annotations" / "EPIC_100_validation.csv"
# ----------------------------------------


def build_gt_lookup(video_id: str, num_steps: int, target_hz: float, id_to_label: dict[int, str]):
    with open(ROOT_DIR / "vocab.json", "r", encoding="utf-8") as f:
        vcfg = json.load(f)
    verb_to_canon = {int(k): int(v) for k, v in vcfg["epic_verb_id_to_canonical_id"].items()}

    gt = np.zeros(num_steps, dtype=np.int64)
    found_any = False
    for csv_path in (VAL_CSV, TRAIN_CSV):
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        sub = df[df["video_id"] == video_id]
        if len(sub) > 0:
            found_any = True
            for row in sub.itertuples():
                cid = verb_to_canon.get(int(row.verb_class), 0)
                if cid == 0:
                    continue
                s = max(0, int(np.floor(timestamp_to_sec(row.start_timestamp) * target_hz)))
                e = min(num_steps, int(np.ceil(timestamp_to_sec(row.stop_timestamp) * target_hz)))
                if e > s:
                    gt[s:e] = cid
            break

    if not found_any:
        return None
    return [id_to_label[int(i)] for i in gt]


def main():
    if len(sys.argv) < 2:
        print('Usage: python demo_watch.py "C:\\path\\to\\your_video.mp4"')
        sys.exit(1)

    video_path = Path(sys.argv[1])
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    id_to_label = {int(k): v for k, v in ckpt["id_to_label"].items()}
    target_hz = float(cfg["target_hz"])

    print(f"Extracting exact 1.28s-span 5Hz VideoMAE features from {video_path.name}...")
    processor, backbone = load_videomae(device)
    feats = extract_video_features_streaming(video_path, processor, backbone, device).float()

    model = MSTCN2(
        num_stages=cfg["num_stages"],
        num_layers=cfg["num_layers"],
        num_f_maps=cfg["num_f_maps"],
        dim=cfg["feat_dim"],
        num_classes=cfg["num_classes"],
        causal=cfg["causal"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(feats.unsqueeze(0).transpose(1, 2).to(device))[-1].squeeze(0)
        probs = torch.softmax(logits, dim=0).cpu().numpy()

    top3_ids = np.argsort(-probs, axis=0)[:3]
    top3_probs = np.take_along_axis(probs, top3_ids, axis=0)
    preds = top3_ids[0]

    gt_labels = build_gt_lookup(video_path.stem, len(preds), target_hz, id_to_label)

    print(f"\n--- TOP-3 PREDICTED ACTION TIMELINE ({video_path.name}) ---")
    cur, start = preds[0], 0
    for i in range(1, len(preds)):
        if preds[i] != cur:
            if cur != 0:
                seg_mean = probs[:, start:i].mean(axis=1)
                t3 = np.argsort(-seg_mean)[:3]
                t3_str = " | ".join(f"{id_to_label[int(c)]} {seg_mean[c]*100:.0f}%" for c in t3)
                print(f"{start/target_hz:5.1f}s -> {i/target_hz:5.1f}s | {t3_str}")
            cur, start = preds[i], i

    print("\nPlaying video with Top-3 predictions (press 'q' to quit, SPACE to pause)...")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay_ms = max(1, int(1000 / fps))
    frame_idx = 0

    rank_colors = [(0, 230, 120), (0, 210, 255), (200, 200, 200)]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = frame_idx / fps
        step_idx = int(t_sec * target_hz)
        if step_idx >= len(preds):
            break

        h, w = frame.shape[:2]
        scale = 960 / w
        disp = cv2.resize(frame, (960, int(h * scale)))

        banner_h = 155 if gt_labels is not None else 125
        cv2.rectangle(disp, (0, 0), (960, banner_h), (20, 20, 20), -1)

        cv2.putText(disp, f"TIME: {t_sec:5.1f}s", (20, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 2)

        for r in range(3):
            cid = int(top3_ids[r, step_idx])
            prob = float(top3_probs[r, step_idx])
            label = id_to_label[cid].upper()
            y = 58 + r * 30
            color = rank_colors[r] if label != "IDLE" else (150, 150, 150)

            cv2.putText(disp, f"#{r+1} {label:10s} {prob*100:4.0f}%", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            bar_x = 310
            bar_w = int(320 * prob)
            cv2.rectangle(disp, (bar_x, y - 16), (bar_x + 320, y + 2), (55, 55, 55), -1)
            cv2.rectangle(disp, (bar_x, y - 16), (bar_x + bar_w, y + 2), color, -1)

        if gt_labels is not None:
            cv2.putText(disp, f"GROUND TRUTH: {gt_labels[step_idx].upper()}", (20, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 100), 2)

        cv2.imshow(f"MS-TCN++ Top-3 Demo ({video_path.name})", disp)
        key = cv2.waitKey(delay_ms) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            cv2.waitKey(0)
        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()