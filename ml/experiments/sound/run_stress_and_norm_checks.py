"""Follow-up diagnostics inside ml/experiments/sound/.

1. Drop both healthy_062 and misfire_001; merge each other duplicate pair into one group.
2. Stress split: group by blocks of 5 consecutive sequence numbers within each class
   (union-merged with duplicate SHA-256 pairs so no duplicate audio spans splits),
   and run 5-seed SoundCNN training reporting recording-level macro-F1.
3. Add per-window RMS loudness normalization + random gain augmentation; rerun both
   metadata-only LogisticRegression and 5-seed SoundCNN on the same stress split.
4. Report vehicle_tag and source counts for KweriMoto cleaned healthy Revix clips.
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
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from ml.experiments.sound.train_sound import CLASSES, SoundCNN, _MEL_FB, _set_seed

CONTRADICTORY_FILES = {"healthy_062.wav", "misfire_001.wav"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _log_mel_from_array(arr: np.ndarray) -> np.ndarray:
    import scipy.signal

    _, _, zxx = scipy.signal.stft(
        arr, fs=16000, window="hann", nperseg=512, noverlap=256, boundary=None
    )
    power = np.abs(zxx) ** 2
    mel_spec = np.maximum(1e-10, _MEL_FB @ power)
    return np.log(mel_spec).astype(np.float32)[np.newaxis, :, :]


def rms_normalize(chunk: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    rms = float(np.sqrt(np.mean(chunk**2)))
    if rms < 1e-8:
        return chunk.astype(np.float32)
    scaled = chunk * (target_rms / rms)
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def _batch_log_mel_torch(
    wave_batch: torch.Tensor,
    mel_fb_t: torch.Tensor,
    hann_win: torch.Tensor,
    *,
    loudness_norm: bool,
    random_gain_db: float,
    training: bool,
    mean: float,
    std: float,
) -> torch.Tensor:
    """Vectorized GPU/CPU log-mel extraction matching train_sound.py STFT params."""
    x = wave_batch
    if loudness_norm:
        rms = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-12)
        scale = torch.where(rms >= 1e-8, 0.1 / rms, torch.ones_like(rms))
        x = torch.clamp(x * scale, -1.0, 1.0)
    if training and random_gain_db > 0.0:
        db = (torch.rand((x.size(0), 1), device=x.device) * 2.0 - 1.0) * random_gain_db
        x = torch.clamp(x * (10.0 ** (db / 20.0)), -1.0, 1.0)
    stft_out = torch.stft(
        x,
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=hann_win,
        center=False,
        return_complex=True,
    )
    power = stft_out.abs().pow(2)  # (B, 257, T)
    mel = torch.clamp(torch.matmul(mel_fb_t, power), min=1e-10)
    log_mel = torch.log(mel).unsqueeze(1)  # (B, 1, 64, T)
    return (log_mel - mean) / std


def build_cleaned_rashmi_tables(
    rashmi_orig_root: Path,
    rashmi_1s_manifest: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Drop contradictory pair, merge duplicate pairs, and add block-of-5 stress groups."""
    orig_wavs = sorted(rashmi_orig_root.rglob("*.wav"))
    orig_records = []
    for w in orig_wavs:
        if w.name in CONTRADICTORY_FILES:
            continue
        stem = w.stem
        label = re.sub(r"_\d+$", "", stem.lower())
        seq_m = re.search(r"_(\d+)$", stem)
        seq_num = int(seq_m.group(1)) if seq_m else 0
        sha = _sha256(w)

        data, sr = sf.read(str(w), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        channels = 1 if arr.ndim == 1 else arr.shape[1]
        mono = arr if arr.ndim == 1 else arr.mean(axis=1)
        dur = len(mono) / float(sr)
        raw_rms = float(np.sqrt(np.mean(mono**2))) if len(mono) > 0 else 0.0

        orig_records.append(
            {
                "recording_id": stem,
                "filename": w.name,
                "label": label,
                "seq_num": seq_num,
                "sha256": sha,
                "orig_sr": int(sr),
                "orig_channels": int(channels),
                "duration_s": round(dur, 4),
                "mean_rms": raw_rms,
                "base_block_group": f"{label}__blk_{(seq_num - 1) // 5}",
            }
        )

    meta_df = pd.DataFrame(orig_records)

    # Item 1: merge duplicate sha256 pairs into one group each
    sha_to_group: Dict[str, str] = {}
    for sha, grp in meta_df.groupby("sha256"):
        recs = sorted(grp["recording_id"].tolist())
        sha_to_group[str(sha)] = f"dup_{recs[0]}" if len(recs) > 1 else recs[0]
    meta_df["dedup_group"] = meta_df["sha256"].map(sha_to_group)

    # Item 2: block-of-5 session proxy group, union-merged with duplicate pairs so
    # identical audio files spanning block boundaries stay in one stress group.
    parent: Dict[str, str] = {r: r for r in meta_df["recording_id"]}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _blk, grp in meta_df.groupby("base_block_group"):
        recs = grp["recording_id"].tolist()
        for r in recs[1:]:
            union(recs[0], r)
    for _sha, grp in meta_df.groupby("sha256"):
        recs = grp["recording_id"].tolist()
        for r in recs[1:]:
            union(recs[0], r)

    meta_df["stress_group"] = [find(r) for r in meta_df["recording_id"]]

    # Filter 1s windows manifest to cleaned recordings and attach groups
    df_1s = pd.read_csv(rashmi_1s_manifest)
    df_1s = df_1s[df_1s["recording_id"].isin(set(meta_df["recording_id"]))].copy()
    rec_to_dedup = dict(zip(meta_df["recording_id"], meta_df["dedup_group"]))
    rec_to_stress = dict(zip(meta_df["recording_id"], meta_df["stress_group"]))
    df_1s["dedup_group"] = df_1s["recording_id"].map(rec_to_dedup)
    df_1s["stress_group"] = df_1s["recording_id"].map(rec_to_stress)
    df_1s = df_1s.reset_index(drop=True)

    return meta_df, df_1s


def _split_by_group(df_1s: pd.DataFrame, group_col: str, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df_1s["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    groups = df_1s[group_col].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df_1s, y, groups))
    _, test_idx = folds[0]
    _, val_idx = folds[1]
    train_idx = np.concatenate([folds[i][1] for i in range(2, 6)])
    tr = df_1s.iloc[train_idx].reset_index(drop=True)
    va = df_1s.iloc[val_idx].reset_index(drop=True)
    te = df_1s.iloc[test_idx].reset_index(drop=True)
    assert len(set(tr[group_col]) & set(te[group_col])) == 0
    assert len(set(tr[group_col]) & set(va[group_col])) == 0
    assert len(set(va[group_col]) & set(te[group_col])) == 0
    return tr, va, te


def load_window_waveforms(df_part: pd.DataFrame) -> np.ndarray:
    arrs = []
    for p in df_part["file_path"]:
        audio, sr = sf.read(p, dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000 or len(arr) != 16000:
            raise ValueError(f"Unexpected shape/sr for {p}: {sr}, {len(arr)}")
        arrs.append(arr)
    return np.stack(arrs, axis=0)


def run_metadata_classifier_on_split(
    meta_df: pd.DataFrame,
    train_1s: pd.DataFrame,
    test_1s: pd.DataFrame,
    *,
    waveforms_by_rec: Dict[str, np.ndarray],
    loudness_norm: bool,
) -> Dict[str, Any]:
    tr_recs = set(train_1s["recording_id"])
    te_recs = set(test_1s["recording_id"])

    tr_meta = meta_df[meta_df["recording_id"].isin(tr_recs)].copy()
    te_meta = meta_df[meta_df["recording_id"].isin(te_recs)].copy()

    if loudness_norm:
        def post_norm_rms(rec_id: str) -> float:
            wins = waveforms_by_rec[rec_id]
            normed = np.stack([rms_normalize(w, 0.1) for w in wins], axis=0)
            return float(np.sqrt(np.mean(normed**2)))

        tr_meta["effective_rms"] = [post_norm_rms(r) for r in tr_meta["recording_id"]]
        te_meta["effective_rms"] = [post_norm_rms(r) for r in te_meta["recording_id"]]
    else:
        tr_meta["effective_rms"] = tr_meta["mean_rms"]
        te_meta["effective_rms"] = te_meta["mean_rms"]

    features = ["orig_sr", "orig_channels", "duration_s", "effective_rms"]
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_tr = tr_meta["label"].map(label_to_idx).to_numpy()
    y_te = te_meta["label"].map(label_to_idx).to_numpy()

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    clf.fit(tr_meta[features].to_numpy(), y_tr)
    preds = clf.predict(te_meta[features].to_numpy())
    rep = classification_report(y_te, preds, target_names=CLASSES, output_dict=True, zero_division=0)
    return {
        "loudness_norm": loudness_norm,
        "train_recordings": int(len(tr_meta)),
        "test_recordings": int(len(te_meta)),
        "test_macro_f1": round(float(f1_score(y_te, preds, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "per_class_recall": {c: round(float(rep[c]["recall"]), 4) for c in CLASSES},
    }


def train_cnn_stress_seed(
    df_1s: pd.DataFrame,
    seed: int,
    *,
    loudness_norm: bool,
    random_gain_db: float,
) -> Dict[str, Any]:
    _set_seed(seed)
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    tr_df, va_df, te_df = _split_by_group(df_1s, "stress_group", seed)

    w_tr = load_window_waveforms(tr_df)
    w_va = load_window_waveforms(va_df)
    w_te = load_window_waveforms(te_df)

    y_tr = tr_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    y_va = va_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    y_te = te_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_fb_t = torch.from_numpy(_MEL_FB).to(device)
    hann_win = torch.hann_window(512, device=device)

    w_tr_t = torch.from_numpy(w_tr).to(device)
    w_va_t = torch.from_numpy(w_va).to(device)
    w_te_t = torch.from_numpy(w_te).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    with torch.no_grad():
        tr_specs_raw = _batch_log_mel_torch(
            w_tr_t,
            mel_fb_t,
            hann_win,
            loudness_norm=loudness_norm,
            random_gain_db=0.0,
            training=False,
            mean=0.0,
            std=1.0,
        )
        mean = float(tr_specs_raw.mean().item())
        std = float(tr_specs_raw.std().item()) + 1e-6

        x_va_t = _batch_log_mel_torch(
            w_va_t,
            mel_fb_t,
            hann_win,
            loudness_norm=loudness_norm,
            random_gain_db=0.0,
            training=False,
            mean=mean,
            std=std,
        )
        x_te_t = _batch_log_mel_torch(
            w_te_t,
            mel_fb_t,
            hann_win,
            loudness_norm=loudness_norm,
            random_gain_db=0.0,
            training=False,
            mean=mean,
            std=std,
        )

    weights_np = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)

    model = SoundCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    batch_size = 64
    n_train = w_tr_t.size(0)

    for epoch in range(1, 36):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = _batch_log_mel_torch(
                w_tr_t[idx],
                mel_fb_t,
                hann_win,
                loudness_norm=loudness_norm,
                random_gain_db=random_gain_db,
                training=True,
                mean=mean,
                std=std,
            )
            yb = y_tr_t[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(x_va_t).argmax(dim=1).cpu().tolist()
        val_f1 = float(f1_score(y_va, val_preds, average="macro"))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        win_probs = torch.softmax(model(x_te_t), dim=1).cpu().numpy()
    win_preds = win_probs.argmax(axis=1)
    win_f1 = float(f1_score(y_te, win_preds, average="macro"))

    rec_probs: Dict[str, List[np.ndarray]] = defaultdict(list)
    rec_true: Dict[str, int] = {}
    for idx, rec_id in enumerate(te_df["recording_id"]):
        rec_probs[rec_id].append(win_probs[idx])
        rec_true[rec_id] = int(y_te[idx])

    rec_ids = sorted(rec_probs.keys())
    y_rec_true = np.array([rec_true[r] for r in rec_ids], dtype=np.int64)
    y_rec_pred = np.array(
        [int(np.mean(rec_probs[r], axis=0).argmax()) for r in rec_ids], dtype=np.int64
    )
    rec_f1 = float(f1_score(y_rec_true, y_rec_pred, average="macro"))
    rec_acc = float(accuracy_score(y_rec_true, y_rec_pred))

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "test_recordings": len(rec_ids),
        "test_stress_groups": int(te_df["stress_group"].nunique()),
        "test_window_macro_f1": round(win_f1, 4),
        "test_recording_macro_f1": round(rec_f1, 4),
        "test_recording_accuracy": round(rec_acc, 4),
    }


def check_kwerimoto_revix_metadata() -> Dict[str, Any]:
    man = pd.read_csv("ml/experiments/sound/data/kwerimoto_cleaned_manifest.csv", keep_default_na=False)
    revix_healthy = man[(man["label"] == "healthy") & (man["source_dataset"] == "revix")]
    return {
        "total_rows": int(len(revix_healthy)),
        "source_dataset_counts": dict(revix_healthy["source_dataset"].value_counts(dropna=False).items()),
        "vehicle_tag_counts": dict(revix_healthy["vehicle_tag"].value_counts(dropna=False).items()),
        "synthetic_counts": {str(k): int(v) for k, v in revix_healthy["synthetic"].value_counts(dropna=False).items()},
        "split_counts": dict(revix_healthy["split"].value_counts(dropna=False).items()),
        "unique_groups": int(revix_healthy["group"].nunique()),
        "unique_source_recordings": int(revix_healthy["source_recording"].nunique()),
    }


def main() -> None:
    rashmi_root = Path(
        snapshot_download("RashmiKarunarathne/MyDataSet", repo_type="dataset", local_files_only=True)
    )
    meta_df, df_1s = build_cleaned_rashmi_tables(
        rashmi_root, Path("ml/experiments/sound/data/rashmi_1s_manifest.csv")
    )

    print("=== ITEM 1: Deduplicated Rashmi Summary ===")
    print(
        f"Recordings after dropping healthy_062 & misfire_001: {len(meta_df)} | "
        f"1s windows: {len(df_1s)} | "
        f"dedup_groups: {meta_df['dedup_group'].nunique()} | "
        f"base_blocks_of_5: {meta_df['base_block_group'].nunique()} | "
        f"stress_groups (blocks merged with dup pairs): {meta_df['stress_group'].nunique()}"
    )

    # Preload waveforms per recording for post-norm RMS check
    waveforms_by_rec: Dict[str, np.ndarray] = {}
    for rec_id, grp in df_1s.groupby("recording_id"):
        waveforms_by_rec[str(rec_id)] = load_window_waveforms(grp)

    # Item 4: KweriMoto healthy Revix vehicle_tag & source counts
    revix_meta = check_kwerimoto_revix_metadata()
    print("\n=== ITEM 4: KweriMoto Cleaned Healthy Revix Metadata Counts ===")
    print(json.dumps(revix_meta, indent=2))

    # Item 3a: Metadata-only classifier on stress split (seed=42) before & after loudness norm
    tr_s42, _va_s42, te_s42 = _split_by_group(df_1s, "stress_group", 42)
    meta_raw = run_metadata_classifier_on_split(
        meta_df, tr_s42, te_s42, waveforms_by_rec=waveforms_by_rec, loudness_norm=False
    )
    meta_norm = run_metadata_classifier_on_split(
        meta_df, tr_s42, te_s42, waveforms_by_rec=waveforms_by_rec, loudness_norm=True
    )
    print("\n=== ITEM 3a: Metadata-only LogisticRegression on Stress Split (seed=42) ===")
    print("Raw metadata      :", json.dumps(meta_raw))
    print("Post-RMS norm meta:", json.dumps(meta_norm))

    seeds = [42, 101, 202, 303, 404]

    # Item 2: 5-seed training on stress split (no loudness norm / no gain aug)
    stress_plain = [
        train_cnn_stress_seed(df_1s, s, loudness_norm=False, random_gain_db=0.0) for s in seeds
    ]
    plain_rec_f1s = [r["test_recording_macro_f1"] for r in stress_plain]
    plain_win_f1s = [r["test_window_macro_f1"] for r in stress_plain]
    print("\n=== ITEM 2: 5-Seed Stress Split SoundCNN (No Loudness Norm / Gain) ===")
    for r in stress_plain:
        print(r)
    print(
        f"Recording Macro-F1: {np.mean(plain_rec_f1s):.4f} +/- {np.std(plain_rec_f1s, ddof=1):.4f} | "
        f"Window Macro-F1: {np.mean(plain_win_f1s):.4f} +/- {np.std(plain_win_f1s, ddof=1):.4f}"
    )

    # Item 3b: 5-seed training on stress split WITH per-window loudness norm + random gain (+/-6 dB)
    stress_norm_aug = [
        train_cnn_stress_seed(df_1s, s, loudness_norm=True, random_gain_db=6.0) for s in seeds
    ]
    aug_rec_f1s = [r["test_recording_macro_f1"] for r in stress_norm_aug]
    aug_win_f1s = [r["test_window_macro_f1"] for r in stress_norm_aug]
    print("\n=== ITEM 3b: 5-Seed Stress Split SoundCNN (Per-Window Loudness Norm + +/-6dB Gain Aug) ===")
    for r in stress_norm_aug:
        print(r)
    print(
        f"Recording Macro-F1: {np.mean(aug_rec_f1s):.4f} +/- {np.std(aug_rec_f1s, ddof=1):.4f} | "
        f"Window Macro-F1: {np.mean(aug_win_f1s):.4f} +/- {np.std(aug_win_f1s, ddof=1):.4f}"
    )

    report = {
        "item_1_dedup_summary": {
            "dropped_files": sorted(CONTRADICTORY_FILES),
            "remaining_recordings": int(len(meta_df)),
            "remaining_1s_windows": int(len(df_1s)),
            "dedup_groups": int(meta_df["dedup_group"].nunique()),
            "base_blocks_of_5": int(meta_df["base_block_group"].nunique()),
            "merged_stress_groups": int(meta_df["stress_group"].nunique()),
        },
        "item_2_stress_split_cnn_plain": {
            "per_seed": stress_plain,
            "recording_macro_f1_mean": round(float(np.mean(plain_rec_f1s)), 4),
            "recording_macro_f1_std": round(float(np.std(plain_rec_f1s, ddof=1)), 4),
            "window_macro_f1_mean": round(float(np.mean(plain_win_f1s)), 4),
            "window_macro_f1_std": round(float(np.std(plain_win_f1s, ddof=1)), 4),
        },
        "item_3_loudness_norm_and_gain": {
            "metadata_only_stress_split_raw": meta_raw,
            "metadata_only_stress_split_post_norm": meta_norm,
            "cnn_stress_split_norm_gain": {
                "per_seed": stress_norm_aug,
                "recording_macro_f1_mean": round(float(np.mean(aug_rec_f1s)), 4),
                "recording_macro_f1_std": round(float(np.std(aug_rec_f1s, ddof=1)), 4),
                "window_macro_f1_mean": round(float(np.mean(aug_win_f1s)), 4),
                "window_macro_f1_std": round(float(np.std(aug_win_f1s, ddof=1)), 4),
            },
        },
        "item_4_kwerimoto_revix_healthy_metadata": revix_meta,
    }
    out_path = Path("ml/experiments/sound/stress_and_norm_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
