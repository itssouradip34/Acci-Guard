"""Comprehensive diagnostic checks for the Rashmi & KweriMoto sound experiment.

Checks:
1. Metadata crosstab (label x orig_sr x channels x duration_bucket) + LogisticRegression leakage check.
2. Recording-level metrics (averaged window probabilities per recording) over the 53 test recordings.
3. 5-seed group-split stability (mean +/- std of window- and recording-level macro-F1).
4. Internal SHA-256 duplicate check inside Rashmi + 111 vs 112 / 68 vs 69 filename numbering audit.
5. Cross-domain evaluation of the Rashmi seed=42 model on KweriMoto's 271 cleaned healthy Revix clips.
"""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from ml.experiments.sound.train_sound import (
    CLASSES,
    SoundCNN,
    _MEL_FB,
    _set_seed,
    extract_log_mel,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _duration_bucket(sec: float) -> str:
    if sec < 4.0:
        return "<4s"
    if sec < 7.0:
        return "4-7s"
    if sec <= 10.0:
        return "7-10s"
    return ">10s"


def check_rashmi_duplicates_and_numbering(rashmi_root: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    wavs = sorted(rashmi_root.rglob("*.wav"))
    rows: List[Dict[str, Any]] = []
    sha_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    seq_by_label: Dict[str, List[int]] = defaultdict(list)

    for w in wavs:
        stem = w.stem
        label = re.sub(r"_\d+$", "", stem.lower())
        m_seq = re.search(r"_(\d+)$", stem)
        if m_seq:
            seq_by_label[label].append(int(m_seq.group(1)))

        digest = _sha256(w)
        sha_map[digest].append((label, w.name))

        data, sr = sf.read(str(w), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        channels = 1 if arr.ndim == 1 else arr.shape[1]
        mono = arr if arr.ndim == 1 else arr.mean(axis=1)
        dur = len(mono) / float(sr)
        rms = float(np.sqrt(np.mean(mono**2))) if len(mono) > 0 else 0.0

        rows.append(
            {
                "recording_id": stem,
                "filename": w.name,
                "label": label,
                "sha256": digest,
                "orig_sr": int(sr),
                "orig_channels": int(channels),
                "duration_s": round(dur, 4),
                "duration_bucket": _duration_bucket(dur),
                "mean_rms": rms,
            }
        )

    dup_groups = {
        h: items for h, items in sha_map.items() if len(items) > 1
    }
    within_class_dups = [
        items for items in dup_groups.values() if len({lbl for lbl, _ in items}) == 1
    ]
    cross_class_dups = [
        items for items in dup_groups.values() if len({lbl for lbl, _ in items}) > 1
    ]

    numbering_audit: Dict[str, Any] = {}
    for label, nums in sorted(seq_by_label.items()):
        nums_sorted = sorted(nums)
        max_num = max(nums_sorted)
        missing = sorted(set(range(1, max_num + 1)) - set(nums_sorted))
        numbering_audit[label] = {
            "count": len(nums_sorted),
            "min_index": min(nums_sorted),
            "max_index": max_num,
            "missing_indices": missing,
        }

    meta_df = pd.DataFrame(rows)
    return {
        "total_files": len(wavs),
        "unique_sha256": len(sha_map),
        "duplicate_sha256_groups": len(dup_groups),
        "within_class_duplicate_groups": within_class_dups,
        "cross_class_duplicate_groups": cross_class_dups,
        "numbering_audit": numbering_audit,
    }, meta_df


def _split_groups(df_1s: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df_1s["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = df_1s["group"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df_1s, y, groups))
    _, test_idx = folds[0]
    _, val_idx = folds[1]
    train_idx = np.concatenate([folds[i][1] for i in range(2, 6)])
    return (
        df_1s.iloc[train_idx].reset_index(drop=True),
        df_1s.iloc[val_idx].reset_index(drop=True),
        df_1s.iloc[test_idx].reset_index(drop=True),
    )


def check_metadata_leakage(meta_df: pd.DataFrame, df_1s: pd.DataFrame) -> Dict[str, Any]:
    ct = pd.crosstab(
        [meta_df["label"], meta_df["orig_sr"], meta_df["orig_channels"]],
        meta_df["duration_bucket"],
        margins=True,
    )
    print("\n=== CHECK 1: Rashmi Metadata Crosstab (label x orig_sr x orig_channels x duration_bucket) ===")
    print(ct.to_string())

    train_1s, _val_1s, test_1s = _split_groups(df_1s, seed=42)
    train_groups = set(train_1s["group"])
    test_groups = set(test_1s["group"])

    tr_meta = meta_df[meta_df["recording_id"].isin(train_groups)].copy()
    te_meta = meta_df[meta_df["recording_id"].isin(test_groups)].copy()

    features = ["orig_sr", "orig_channels", "duration_s", "mean_rms"]
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_tr = tr_meta["label"].map(label_to_idx).to_numpy()
    y_te = te_meta["label"].map(label_to_idx).to_numpy()

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    clf.fit(tr_meta[features].to_numpy(), y_tr)
    preds = clf.predict(te_meta[features].to_numpy())

    macro_f1 = float(f1_score(y_te, preds, average="macro"))
    rep = classification_report(y_te, preds, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, preds, labels=list(range(len(CLASSES))))

    print(f"\nMetadata-only LogisticRegression Test Macro-F1 (over {len(te_meta)} test recordings): {macro_f1:.4f}")
    print(classification_report(y_te, preds, target_names=CLASSES, digits=4, zero_division=0))

    return {
        "train_recordings": int(len(tr_meta)),
        "test_recordings": int(len(te_meta)),
        "features": features,
        "test_macro_f1": round(macro_f1, 4),
        "test_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "per_class_recall": {c: round(float(rep[c]["recall"]), 4) for c in CLASSES},
        "confusion_matrix": cm.tolist(),
    }


def _train_single_seed(
    df_1s: pd.DataFrame,
    seed: int,
    *,
    return_model_artifacts: bool = False,
) -> Dict[str, Any]:
    _set_seed(seed)
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    train_df, val_df, test_df = _split_groups(df_1s, seed=seed)

    def build_xy(part: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        x = np.stack([extract_log_mel(p) for p in part["file_path"]], axis=0)
        y = part["label"].map(label_to_idx).to_numpy(dtype=np.int64)
        return x, y

    x_tr, y_tr = build_xy(train_df)
    x_va, y_va = build_xy(val_df)
    x_te, y_te = build_xy(test_df)

    mean = float(x_tr.mean())
    std = float(x_tr.std()) + 1e-6
    x_tr = ((x_tr - mean) / std).copy()
    x_va = ((x_va - mean) / std).copy()
    x_te = ((x_te - mean) / std).copy()

    weights_np = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(y_va)),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_te), torch.from_numpy(y_te)),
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
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_preds: List[int] = []
        with torch.no_grad():
            for xb, _ in val_loader:
                val_preds.extend(model(xb.to(device)).argmax(dim=1).cpu().tolist())
        val_f1 = float(f1_score(y_va, val_preds, average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    win_probs_list: List[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in test_loader:
            probs = torch.softmax(model(xb.to(device)), dim=1).cpu().numpy()
            win_probs_list.append(probs)
    win_probs = np.concatenate(win_probs_list, axis=0)
    win_preds = win_probs.argmax(axis=1)
    win_macro_f1 = float(f1_score(y_te, win_preds, average="macro"))

    # Recording-level aggregation: average window softmax probabilities per recording_id
    rec_probs: Dict[str, List[np.ndarray]] = defaultdict(list)
    rec_true: Dict[str, int] = {}
    for idx, rec_id in enumerate(test_df["recording_id"]):
        rec_probs[rec_id].append(win_probs[idx])
        rec_true[rec_id] = int(y_te[idx])

    rec_ids = sorted(rec_probs.keys())
    y_rec_true = np.array([rec_true[r] for r in rec_ids], dtype=np.int64)
    y_rec_pred = np.array(
        [int(np.mean(rec_probs[r], axis=0).argmax()) for r in rec_ids], dtype=np.int64
    )

    rec_macro_f1 = float(f1_score(y_rec_true, y_rec_pred, average="macro"))
    rec_acc = float(accuracy_score(y_rec_true, y_rec_pred))
    rec_rep = classification_report(
        y_rec_true, y_rec_pred, target_names=CLASSES, output_dict=True, zero_division=0
    )
    rec_cm = confusion_matrix(y_rec_true, y_rec_pred, labels=list(range(len(CLASSES))))

    out: Dict[str, Any] = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_window_macro_f1": round(best_val_f1, 4),
        "test_window_macro_f1": round(win_macro_f1, 4),
        "test_recording_count": len(rec_ids),
        "test_recording_macro_f1": round(rec_macro_f1, 4),
        "test_recording_accuracy": round(rec_acc, 4),
        "test_recording_per_class": {
            c: {
                "precision": round(float(rec_rep[c]["precision"]), 4),
                "recall": round(float(rec_rep[c]["recall"]), 4),
                "f1": round(float(rec_rep[c]["f1-score"]), 4),
                "support": int(rec_rep[c]["support"]),
            }
            for c in CLASSES
        },
        "test_recording_confusion_matrix": rec_cm.tolist(),
    }
    if return_model_artifacts:
        out["_model"] = model
        out["_mean"] = mean
        out["_std"] = std
        out["_device"] = device
    return out


def _log_mel_from_array(chunk: np.ndarray) -> np.ndarray:
    import scipy.signal

    _, _, zxx = scipy.signal.stft(
        chunk, fs=16000, window="hann", nperseg=512, noverlap=256, boundary=None
    )
    power = np.abs(zxx) ** 2
    mel_spec = np.maximum(1e-10, _MEL_FB @ power)
    return np.log(mel_spec).astype(np.float32)[np.newaxis, :, :]


def evaluate_on_kwerimoto_revix_healthy(
    model: nn.Module,
    mean: float,
    std: float,
    device: torch.device,
) -> Dict[str, Any]:
    man = pd.read_csv("ml/experiments/sound/data/kwerimoto_cleaned_manifest.csv")
    revix_healthy = man[(man["label"] == "healthy") & (man["source_dataset"] == "revix")].copy()

    root = Path(
        snapshot_download(
            "rayyyyy007/kwerimoto-engine-sounds",
            repo_type="dataset",
            allow_patterns=revix_healthy["file_name"].tolist(),
            local_files_only=True,
        )
    )

    clip_preds: List[str] = []
    window_preds: List[str] = []
    skipped_under_1s = 0

    model.eval()
    for rel_path in revix_healthy["file_name"]:
        wav_path = root / rel_path
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz in KweriMoto, got {sr} for {wav_path}")

        n_win = len(arr) // 16000
        if n_win == 0:
            skipped_under_1s += 1
            continue

        specs = np.stack(
            [_log_mel_from_array(arr[i * 16000 : (i + 1) * 16000]) for i in range(n_win)],
            axis=0,
        )
        specs = (specs - mean) / std
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(specs).to(device)), dim=1).cpu().numpy()

        for p_idx in probs.argmax(axis=1):
            window_preds.append(CLASSES[int(p_idx)])
        clip_avg_pred = CLASSES[int(np.mean(probs, axis=0).argmax())]
        clip_preds.append(clip_avg_pred)

    n_clips = len(clip_preds)
    n_windows = len(window_preds)
    clip_counts = dict(sorted(Counter(clip_preds).items()))
    win_counts = dict(sorted(Counter(window_preds).items()))

    return {
        "total_revix_healthy_in_manifest": int(len(revix_healthy)),
        "evaluated_clips_ge_1s": n_clips,
        "skipped_clips_under_1s": skipped_under_1s,
        "evaluated_1s_windows": n_windows,
        "clip_level_counts": clip_counts,
        "clip_level_fractions": {
            c: round(clip_counts.get(c, 0) / max(1, n_clips), 4) for c in CLASSES
        },
        "window_level_counts": win_counts,
        "window_level_fractions": {
            c: round(win_counts.get(c, 0) / max(1, n_windows), 4) for c in CLASSES
        },
    }


def main() -> None:
    rashmi_root = Path(
        snapshot_download("RashmiKarunarathne/MyDataSet", repo_type="dataset", local_files_only=True)
    )
    df_1s = pd.read_csv("ml/experiments/sound/data/rashmi_1s_manifest.csv")

    # Check 4: internal duplicates & numbering audit
    dup_and_num, meta_df = check_rashmi_duplicates_and_numbering(rashmi_root)
    print("\n=== CHECK 4: Rashmi Internal SHA-256 Duplicates & Sequence Numbering ===")
    print(json.dumps(dup_and_num, indent=2))

    # Check 1: metadata crosstab & trivial logistic regression
    meta_leak = check_metadata_leakage(meta_df, df_1s)

    # Checks 2 & 3: recording-level metrics (seed=42) + 5-seed stability
    seeds = [42, 101, 202, 303, 404]
    seed_results: List[Dict[str, Any]] = []
    seed42_artifacts: Dict[str, Any] = {}

    for s in seeds:
        res = _train_single_seed(df_1s, s, return_model_artifacts=(s == 42))
        if s == 42:
            seed42_artifacts = {
                "model": res.pop("_model"),
                "mean": res.pop("_mean"),
                "std": res.pop("_std"),
                "device": res.pop("_device"),
            }
        seed_results.append(res)

    win_f1s = [r["test_window_macro_f1"] for r in seed_results]
    rec_f1s = [r["test_recording_macro_f1"] for r in seed_results]

    print("\n=== CHECK 2: Seed=42 Recording-Level Metrics (53 test recordings) ===")
    s42 = seed_results[0]
    print(f"Recording-level Macro-F1: {s42['test_recording_macro_f1']:.4f} | Accuracy: {s42['test_recording_accuracy']:.4f}")
    print("Per-class recording metrics:", json.dumps(s42["test_recording_per_class"], indent=2))
    print("Recording confusion matrix:", s42["test_recording_confusion_matrix"])

    print("\n=== CHECK 3: 5-Seed Group-Split Stability ===")
    for r in seed_results:
        print(
            f"seed={r['seed']:3d} | val_win_F1={r['best_val_window_macro_f1']:.4f} | "
            f"test_win_F1={r['test_window_macro_f1']:.4f} | test_rec_F1={r['test_recording_macro_f1']:.4f}"
        )
    print(
        f"Window Macro-F1    : {np.mean(win_f1s):.4f} +/- {np.std(win_f1s, ddof=1):.4f}\n"
        f"Recording Macro-F1 : {np.mean(rec_f1s):.4f} +/- {np.std(rec_f1s, ddof=1):.4f}"
    )

    # Check 5: KweriMoto cleaned healthy Revix clips evaluation (no training on KweriMoto)
    kweri_eval = evaluate_on_kwerimoto_revix_healthy(
        seed42_artifacts["model"],
        seed42_artifacts["mean"],
        seed42_artifacts["std"],
        seed42_artifacts["device"],
    )
    print("\n=== CHECK 5: Rashmi Seed=42 Model on KweriMoto Cleaned Healthy Revix Clips ===")
    print(json.dumps(kweri_eval, indent=2))

    report = {
        "check_1_metadata_leakage": meta_leak,
        "check_2_recording_level_seed42": s42,
        "check_3_five_seed_stability": {
            "seeds": seeds,
            "per_seed": seed_results,
            "window_macro_f1_mean": round(float(np.mean(win_f1s)), 4),
            "window_macro_f1_std": round(float(np.std(win_f1s, ddof=1)), 4),
            "recording_macro_f1_mean": round(float(np.mean(rec_f1s)), 4),
            "recording_macro_f1_std": round(float(np.std(rec_f1s, ddof=1)), 4),
        },
        "check_4_rashmi_duplicates_and_numbering": dup_and_num,
        "check_5_kwerimoto_revix_healthy_eval": kweri_eval,
    }
    out_path = Path("ml/experiments/sound/diagnostics_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostics report to {out_path}")


if __name__ == "__main__":
    main()
