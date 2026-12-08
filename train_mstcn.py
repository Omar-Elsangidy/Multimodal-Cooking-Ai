import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------- CONFIG ----------------
ROOT_DIR = Path(r"C:\tas_epic")
DATA_DIR = ROOT_DIR / "data"
FEATURES_DIR = DATA_DIR / "features"
VOCAB_PATH = ROOT_DIR / "vocab.json"
WEIGHTS_DIR = ROOT_DIR / "weights"

FEAT_DIM = 768
CAUSAL = False            # False = acausal (optimal for offline video MVP this semester)
NUM_STAGES = 4            # 1 dual-dilated stage + 3 weight-shared refinement stages
NUM_LAYERS = 8            # ~100s receptive field at 5 Hz
NUM_F_MAPS = 64
DROPOUT = 0.3
FEAT_DROPOUT = 0.2

EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-4
ACCUM_STEPS = 4
SMOOTH_LAMBDA = 0.15
IDLE_WEIGHT = 0.25        # Downweight Idle (class 0) so model doesn't spam Idle
SEED = 42
# ----------------------------------------


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def timestamp_to_sec(ts: str) -> float:
    h, m, s = ts.strip().split(":")
    return int(h) * 3600.0 + int(m) * 60.0 + float(s)


class EpicTASDataset(Dataset):
    def __init__(self, split_csv: Path, features_dir: Path, verb_to_canon: dict[int, int], target_hz: float):
        df = pd.read_csv(split_csv)
        available = {p.stem: p for p in features_dir.glob("*.pt") if p.stat().st_size > 0}
        df = df[df["video_id"].isin(available)].copy()

        self.samples = []
        for video_id, group in df.groupby("video_id"):
            feats = torch.load(available[video_id], map_location="cpu").float()  # [T, 768]
            T = feats.shape[0]
            labels = torch.zeros(T, dtype=torch.long)  # 0 = Idle

            for row in group.itertuples():
                canon_id = verb_to_canon.get(int(row.verb_class), 0)
                if canon_id == 0:
                    continue
                start_idx = max(0, int(np.floor(timestamp_to_sec(row.start_timestamp) * target_hz)))
                stop_idx = min(T, int(np.ceil(timestamp_to_sec(row.stop_timestamp) * target_hz)))
                if stop_idx > start_idx:
                    labels[start_idx:stop_idx] = canon_id

            self.samples.append((video_id, feats, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def compute_class_weights(dataset: EpicTASDataset, num_classes: int, idle_weight: float) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, _, labels in dataset.samples:
        vals, cnts = np.unique(labels.numpy(), return_counts=True)
        counts[vals] += cnts

    weights = np.ones(num_classes, dtype=np.float32)
    fg = counts[1:]
    valid = fg > 0
    if valid.any():
        inv_sqrt = np.zeros_like(fg, dtype=np.float64)
        inv_sqrt[valid] = 1.0 / np.sqrt(fg[valid])
        inv_sqrt[valid] /= inv_sqrt[valid].mean()
        weights[1:] = np.clip(inv_sqrt, 0.3, 3.0)
    weights[0] = idle_weight
    return torch.tensor(weights, dtype=torch.float32)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, causal: bool):
        super().__init__()
        self.causal = causal
        self.pad = (kernel_size - 1) * dilation if causal else dilation
        self.conv = nn.Conv1d(
            in_ch, out_ch, kernel_size=kernel_size, padding=0 if causal else dilation, dilation=dilation
        )

    def forward(self, x):
        if self.causal and self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class DualDilatedLayer(nn.Module):
    """MS-TCN++ Stage 1: combines fine-grained and long-range temporal receptive fields."""
    def __init__(self, d1: int, d2: int, channels: int, causal: bool, dropout: float):
        super().__init__()
        self.conv_d1 = CausalConv1d(channels, channels, 3, d1, causal)
        self.conv_d2 = CausalConv1d(channels, channels, 3, d2, causal)
        self.conv_fuse = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out1 = F.relu(self.conv_d1(x))
        out2 = F.relu(self.conv_d2(x))
        out = self.conv_fuse(torch.cat([out1, out2], dim=1))
        return x + self.dropout(out)


class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation: int, channels: int, causal: bool, dropout: float):
        super().__init__()
        self.conv_dilated = CausalConv1d(channels, channels, 3, dilation, causal)
        self.conv_1x1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.relu(self.conv_dilated(x))
        out = self.conv_1x1(out)
        return x + self.dropout(out)


class PredictionStage(nn.Module):
    def __init__(self, num_layers: int, num_f_maps: int, dim: int, num_classes: int, causal: bool, dropout: float):
        super().__init__()
        self.conv_in = nn.Conv1d(dim, num_f_maps, kernel_size=1)
        self.layers = nn.ModuleList([
            DualDilatedLayer(2 ** i, 2 ** (num_layers - 1 - i), num_f_maps, causal, dropout)
            for i in range(num_layers)
        ])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, kernel_size=1)

    def forward(self, x):
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class RefinementStage(nn.Module):
    def __init__(self, num_layers: int, num_f_maps: int, num_classes: int, causal: bool, dropout: float):
        super().__init__()
        self.conv_in = nn.Conv1d(num_classes, num_f_maps, kernel_size=1)
        self.layers = nn.ModuleList([
            DilatedResidualLayer(2 ** i, num_f_maps, causal, dropout)
            for i in range(num_layers)
        ])
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, kernel_size=1)

    def forward(self, x):
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MSTCN2(nn.Module):
    def __init__(self, num_stages: int, num_layers: int, num_f_maps: int, dim: int, num_classes: int, causal: bool):
        super().__init__()
        self.feat_drop = nn.Dropout(FEAT_DROPOUT)
        self.stage1 = PredictionStage(num_layers, num_f_maps, dim, num_classes, causal, DROPOUT)
        self.refinement = RefinementStage(num_layers, num_f_maps, num_classes, causal, DROPOUT)
        self.num_refinements = num_stages - 1

    def forward(self, x):
        out = self.stage1(self.feat_drop(x))
        outputs = [out]
        for _ in range(self.num_refinements):
            out = self.refinement(F.softmax(out, dim=1))
            outputs.append(out)
        return outputs


def tmse_loss(logits: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    diff = torch.clamp(log_probs[:, :, 1:] - log_probs[:, :, :-1], min=-4.0, max=4.0)
    return torch.mean(diff ** 2)


def get_segments(seq: np.ndarray):
    segments = []
    if len(seq) == 0:
        return segments
    cur, start = seq[0], 0
    for i in range(1, len(seq)):
        if seq[i] != cur:
            if cur != 0:
                segments.append((cur, start, i))
            cur, start = seq[i], i
    if cur != 0:
        segments.append((cur, start, len(seq)))
    return segments


def levenshtein_norm(p_labels: list[int], g_labels: list[int]) -> float:
    m, n = len(p_labels), len(g_labels)
    if max(m, n) == 0:
        return 1.0
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p_labels[i - 1] == g_labels[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return 1.0 - (dp[m, n] / max(m, n))


def compute_tas_metrics(preds_list, targets_list):
    edit_scores = []
    f1s = {}
    for thresh in (0.1, 0.25, 0.5):
        tp, fp, fn = 0, 0, 0
        for pred, gt in zip(preds_list, targets_list):
            p_segs, g_segs = get_segments(pred), get_segments(gt)
            if thresh == 0.5:
                edit_scores.append(levenshtein_norm([s[0] for s in p_segs], [s[0] for s in g_segs]))
            matched = set()
            for cls_p, sp, ep in p_segs:
                best_iou, best_j = 0.0, -1
                for j, (cls_g, sg, eg) in enumerate(g_segs):
                    if j in matched or cls_p != cls_g:
                        continue
                    inter = max(0, min(ep, eg) - max(sp, sg))
                    union = max(ep, eg) - min(sp, sg)
                    iou = inter / union if union > 0 else 0.0
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thresh and best_j != -1:
                    tp += 1
                    matched.add(best_j)
                else:
                    fp += 1
            fn += len(g_segs) - len(matched)
        denom = 2 * tp + fp + fn
        f1s[thresh] = 100.0 * (2 * tp / denom) if denom > 0 else 0.0

    return 100.0 * float(np.mean(edit_scores)), f1s[0.1], f1s[0.25], f1s[0.5]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct, total_frames = 0, 0
    fg_correct, fg_frames = 0, 0
    preds_all, gts_all = [], []

    for _, feats, labels in loader:
        x = feats.transpose(1, 2).to(device)
        y = labels.squeeze(0).numpy()
        pred = model(x)[-1].squeeze(0).argmax(dim=0).cpu().numpy()

        total_correct += (pred == y).sum()
        total_frames += len(y)
        fg_mask = y != 0
        if fg_mask.any():
            fg_correct += (pred[fg_mask] == y[fg_mask]).sum()
            fg_frames += fg_mask.sum()

        preds_all.append(pred)
        gts_all.append(y)

    acc = 100.0 * total_correct / max(1, total_frames)
    fg_acc = 100.0 * fg_correct / max(1, fg_frames)
    edit, f1_10, f1_25, f1_50 = compute_tas_metrics(preds_all, gts_all)
    return acc, fg_acc, edit, f1_10, f1_25, f1_50


def main():
    set_seed(SEED)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        label_cfg = json.load(f)

    num_classes = int(label_cfg["num_classes"])
    target_hz = float(label_cfg["fps"])
    id_to_label = {int(k): v for k, v in label_cfg["id_to_label"].items()}
    verb_to_canon = {int(k): int(v) for k, v in label_cfg["epic_verb_id_to_canonical_id"].items()}

    train_ds = EpicTASDataset(DATA_DIR / "annotations" / "EPIC_100_train.csv", FEATURES_DIR, verb_to_canon, target_hz)
    val_ds = EpicTASDataset(DATA_DIR / "annotations" / "EPIC_100_validation.csv", FEATURES_DIR, verb_to_canon, target_hz)
    print(f"Loaded {len(train_ds)} train | {len(val_ds)} val videos | Classes={num_classes} | Causal={CAUSAL}")

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    class_weights = compute_class_weights(train_ds, num_classes, IDLE_WEIGHT).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    model = MSTCN2(NUM_STAGES, NUM_LAYERS, NUM_F_MAPS, FEAT_DIM, num_classes, CAUSAL).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_f1_50 = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, (_, feats, labels) in enumerate(train_loader, start=1):
            x = feats.transpose(1, 2).to(device)
            y = labels.to(device)

            stage_outputs = model(x)
            loss = sum(ce_loss_fn(out, y) + SMOOTH_LAMBDA * tmse_loss(out) for out in stage_outputs)
            (loss / ACCUM_STEPS).backward()
            running_loss += loss.item()

            if step % ACCUM_STEPS == 0 or step == len(train_loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc, fg_acc, edit, f1_10, f1_25, f1_50 = evaluate(model, val_loader, device)
            print(
                f"Ep {epoch:02d}/{EPOCHS} | Loss {running_loss / max(1, len(train_loader)):.3f} | "
                f"Acc {acc:.1f}% | ActAcc {fg_acc:.1f}% | Edit {edit:.1f}% | "
                f"F1@10/25/50: {f1_10:.1f} / {f1_25:.1f} / {f1_50:.1f}"
            )
            if f1_50 >= best_f1_50:
                best_f1_50 = f1_50
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "id_to_label": id_to_label,
                        "config": {
                            "num_stages": NUM_STAGES,
                            "num_layers": NUM_LAYERS,
                            "num_f_maps": NUM_F_MAPS,
                            "feat_dim": FEAT_DIM,
                            "num_classes": num_classes,
                            "causal": CAUSAL,
                            "target_hz": target_hz,
                        },
                        "metrics": {
                            "val_acc": acc,
                            "fg_acc": fg_acc,
                            "edit": edit,
                            "f1_10": f1_10,
                            "f1_25": f1_25,
                            "f1_50": f1_50,
                        },
                    },
                    WEIGHTS_DIR / "mstcn2_best.pt",
                )

    print(f"Finished. Best Val F1@50: {best_f1_50:.2f}% -> {WEIGHTS_DIR / 'mstcn2_best.pt'}")


if __name__ == "__main__":
    main()