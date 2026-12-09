"""Step 4b: Experimental class-weighted 2D-CNN training on Rashmi 1s windows.

Standalone experiment under ml/experiments/sound/.
Strictly grouped by recording_id (zero leakage across train/val/test).
No hyperparameters or checkpoints are tuned on the test split.
"""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["belt_issue", "healthy", "misfire", "tappet_issue"]


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([50.0]))[0]
    high_mel = _hz_to_mel(np.array([sr / 2.0]))[0]
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if center > left:
                fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fb[m - 1, k] = (right - k) / (right - center)
    return fb


_MEL_FB = _mel_filterbank(sr=16000, n_fft=512, n_mels=64)


def extract_log_mel(wav_path: str, expected_samples: int = 16000) -> np.ndarray:
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz, got {sr} for {wav_path}")
    if len(arr) != expected_samples:
        raise ValueError(f"Expected {expected_samples} samples, got {len(arr)} for {wav_path}")

    _, _, zxx = scipy.signal.stft(
        arr, fs=16000, window="hann", nperseg=512, noverlap=256, boundary=None
    )
    power = np.abs(zxx) ** 2
    mel_spec = np.maximum(1e-10, _MEL_FB @ power)
    log_mel = np.log(mel_spec).astype(np.float32)  # (64, ~61)
    return log_mel[np.newaxis, :, :]


class SoundCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(24)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(48)
        self.conv3 = nn.Conv2d(48, 96, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(96)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((2, 2))
        self.dropout = nn.Dropout(0.35)
        self.fc1 = nn.Linear(96 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.gap(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def make_group_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = df["group"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    folds = list(sgkf.split(df, y, groups))
    _, test_idx = folds[0]
    _, val_idx = folds[1]
    train_idx = np.concatenate([folds[i][1] for i in range(2, 6)])

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    g_tr, g_va, g_te = set(train_df["group"]), set(val_df["group"]), set(test_df["group"])
    assert len(g_tr & g_va) == 0, "Train/Val group leakage!"
    assert len(g_tr & g_te) == 0, "Train/Test group leakage!"
    assert len(g_va & g_te) == 0, "Val/Test group leakage!"
    return train_df, val_df, test_df


def _build_tensors(split_df: pd.DataFrame, label_to_idx: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    feats = [extract_log_mel(p) for p in split_df["file_path"]]
    x = np.stack(feats, axis=0)
    y = split_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    return x, y


def main() -> None:
    _set_seed(42)
    manifest_path = Path("ml/experiments/sound/data/rashmi_1s_manifest.csv")
    df = pd.read_csv(manifest_path)
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}

    train_df, val_df, test_df = make_group_splits(df)

    print("=== SPLIT COUNTS (ZERO GROUP OVERLAP VERIFIED) ===")
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(
            f"{name:5s}: windows={len(part):4d}, groups={part['group'].nunique():3d}, "
            f"classes={dict(sorted(Counter(part['label']).items()))}"
        )

    x_train, y_train = _build_tensors(train_df, label_to_idx)
    x_val, y_val = _build_tensors(val_df, label_to_idx)
    x_test, y_test = _build_tensors(test_df, label_to_idx)

    # Normalize strictly using train statistics
    mean = float(x_train.mean())
    std = float(x_train.std()) + 1e-6
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    weights_np = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(CLASSES)), y=y_train
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    print("Balanced class weights:", {CLASSES[i]: round(float(weights_np[i]), 3) for i in range(len(CLASSES))})
    print("Training device:", device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
        batch_size=64,
        shuffle=False,
    )

    model = SoundCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, 36):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds: List[int] = []
        with torch.no_grad():
            for xb, _ in val_loader:
                logits = model(xb.to(device))
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
        val_macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    test_preds: List[int] = []
    with torch.no_grad():
        for xb, _ in test_loader:
            logits = model(xb.to(device))
            test_preds.extend(logits.argmax(dim=1).cpu().tolist())

    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    cls_report = classification_report(
        y_test, test_preds, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cls_report_text = classification_report(
        y_test, test_preds, target_names=CLASSES, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_test, test_preds, labels=list(range(len(CLASSES))))

    print(f"\n=== HELD-OUT TEST RESULTS (best val epoch={best_epoch}, val macro-F1={best_val_f1:.4f}) ===")
    print(f"Test Macro-F1: {test_macro_f1:.4f}")
    print("\nPer-class report:")
    print(cls_report_text)
    print("Confusion matrix (rows=true, cols=pred, order=" + str(CLASSES) + "):")
    print(cm)

    out = {
        "dataset": "RashmiKarunarathne/MyDataSet (1s non-overlapping windows, 16kHz mono)",
        "note": "Standalone experiment pipeline check; NOT Step 7 and NOT field accuracy.",
        "classes": CLASSES,
        "splits": {
            "train": {"windows": int(len(train_df)), "groups": int(train_df["group"].nunique()), "class_counts": dict(sorted(Counter(train_df["label"]).items()))},
            "val": {"windows": int(len(val_df)), "groups": int(val_df["group"].nunique()), "class_counts": dict(sorted(Counter(val_df["label"]).items()))},
            "test": {"windows": int(len(test_df)), "groups": int(test_df["group"].nunique()), "class_counts": dict(sorted(Counter(test_df["label"]).items()))},
        },
        "class_weights": {CLASSES[i]: round(float(weights_np[i]), 4) for i in range(len(CLASSES))},
        "best_val_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_macro_f1": round(test_macro_f1, 4),
        "per_class_metrics": {c: cls_report[c] for c in CLASSES},
        "confusion_matrix": cm.tolist(),
    }
    out_path = Path("ml/experiments/sound/experiment_rashmi_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
