"""Follow-up checks inside ml/experiments/sound/:

1. Re-run the loudness-normalized (+ +/-6dB gain-augmented) Rashmi SoundCNN (seed=42)
   on KweriMoto's cleaned healthy Revix clips (applying the same per-window RMS norm)
   and report predicted-class fractions.
2. Build a background-only version of the windows (lowest-energy 20% of 20ms frames per
   recording) and train the same SoundCNN on the 5-seed stress split. Report macro-F1
   over 5 seeds (both raw background and RMS-normalized background). Don't tune on test.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from ml.experiments.sound.run_stress_and_norm_checks import (
    _batch_log_mel_torch,
    _split_by_group,
    build_cleaned_rashmi_tables,
    load_window_waveforms,
)
from ml.experiments.sound.train_sound import CLASSES, SoundCNN, _MEL_FB, _set_seed


def train_seed42_norm_model(df_1s: pd.DataFrame) -> Tuple[nn.Module, float, float, torch.device, Dict[str, Any]]:
    _set_seed(42)
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    tr_df, va_df, te_df = _split_by_group(df_1s, "stress_group", 42)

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
        tr_specs = _batch_log_mel_torch(
            w_tr_t, mel_fb_t, hann_win,
            loudness_norm=True, random_gain_db=0.0, training=False, mean=0.0, std=1.0,
        )
        mean = float(tr_specs.mean().item())
        std = float(tr_specs.std().item()) + 1e-6

        x_va_t = _batch_log_mel_torch(
            w_va_t, mel_fb_t, hann_win,
            loudness_norm=True, random_gain_db=0.0, training=False, mean=mean, std=std,
        )
        x_te_t = _batch_log_mel_torch(
            w_te_t, mel_fb_t, hann_win,
            loudness_norm=True, random_gain_db=0.0, training=False, mean=mean, std=std,
        )

    weights_np = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
    model = SoundCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights_np, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    n_train = w_tr_t.size(0)
    batch_size = 64

    for epoch in range(1, 36):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = _batch_log_mel_torch(
                w_tr_t[idx], mel_fb_t, hann_win,
                loudness_norm=True, random_gain_db=6.0, training=True, mean=mean, std=std,
            )
            optimizer.zero_grad()
            loss = criterion(model(xb), y_tr_t[idx])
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
    win_f1 = float(f1_score(y_te, win_probs.argmax(axis=1), average="macro"))
    rec_probs: Dict[str, List[np.ndarray]] = defaultdict(list)
    rec_true: Dict[str, int] = {}
    for i, r in enumerate(te_df["recording_id"]):
        rec_probs[r].append(win_probs[i])
        rec_true[r] = int(y_te[i])
    rec_ids = sorted(rec_probs.keys())
    rec_f1 = float(
        f1_score(
            [rec_true[r] for r in rec_ids],
            [int(np.mean(rec_probs[r], axis=0).argmax()) for r in rec_ids],
            average="macro",
        )
    )
    info = {
        "best_epoch": best_epoch,
        "test_window_macro_f1": round(win_f1, 4),
        "test_recording_macro_f1": round(rec_f1, 4),
    }
    return model, mean, std, device, info


def eval_norm_model_on_kwerimoto_revix_healthy(
    model: nn.Module,
    mean: float,
    std: float,
    device: torch.device,
) -> Dict[str, Any]:
    man = pd.read_csv("ml/experiments/sound/data/kwerimoto_cleaned_manifest.csv", keep_default_na=False)
    revix_healthy = man[(man["label"] == "healthy") & (man["source_dataset"] == "revix")]
    root = Path(
        snapshot_download(
            "rayyyyy007/kwerimoto-engine-sounds",
            repo_type="dataset",
            allow_patterns=revix_healthy["file_name"].tolist(),
            local_files_only=True,
        )
    )

    mel_fb_t = torch.from_numpy(_MEL_FB).to(device)
    hann_win = torch.hann_window(512, device=device)

    clip_preds: List[str] = []
    window_preds: List[str] = []
    skipped_under_1s = 0

    model.eval()
    for rel_path in revix_healthy["file_name"]:
        audio, sr = sf.read(str(root / rel_path), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz, got {sr}")

        n_win = len(arr) // 16000
        if n_win == 0:
            skipped_under_1s += 1
            continue

        windows = np.stack([arr[i * 16000 : (i + 1) * 16000] for i in range(n_win)], axis=0)
        w_t = torch.from_numpy(windows).to(device)
        with torch.no_grad():
            specs = _batch_log_mel_torch(
                w_t, mel_fb_t, hann_win,
                loudness_norm=True, random_gain_db=0.0, training=False, mean=mean, std=std,
            )
            probs = torch.softmax(model(specs), dim=1).cpu().numpy()

        for p_idx in probs.argmax(axis=1):
            window_preds.append(CLASSES[int(p_idx)])
        clip_preds.append(CLASSES[int(np.mean(probs, axis=0).argmax())])

    n_clips = len(clip_preds)
    n_wins = len(window_preds)
    clip_counts = dict(sorted(Counter(clip_preds).items()))
    win_counts = dict(sorted(Counter(window_preds).items()))

    return {
        "evaluated_clips_ge_1s": n_clips,
        "skipped_under_1s": skipped_under_1s,
        "evaluated_1s_windows": n_wins,
        "clip_level_counts": clip_counts,
        "clip_level_fractions": {c: round(clip_counts.get(c, 0) / max(1, n_clips), 4) for c in CLASSES},
        "window_level_counts": win_counts,
        "window_level_fractions": {c: round(win_counts.get(c, 0) / max(1, n_wins), 4) for c in CLASSES},
    }


def build_background_only_windows(
    meta_df: pd.DataFrame,
    rashmi_16k_dir: Path = Path("ml/experiments/sound/data/rashmi"),
    frame_samples: int = 320,  # 20 ms at 16 kHz
    low_energy_frac: float = 0.20,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Extract lowest-energy 20% of 20ms frames per recording into 1s background windows."""
    rows: List[Dict[str, Any]] = []
    windows_list: List[np.ndarray] = []

    for rec in meta_df.itertuples(index=False):
        wav_path = rashmi_16k_dir / rec.label / f"{rec.recording_id}.wav"
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz, got {sr}")

        n_frames = len(arr) // frame_samples
        if n_frames == 0:
            continue
        frames = arr[: n_frames * frame_samples].reshape(n_frames, frame_samples)
        energies = np.mean(frames * frames, axis=1)
        k = max(1, int(np.floor(n_frames * low_energy_frac)))
        low_idx = np.sort(np.argsort(energies, kind="mergesort")[:k])
        bg_audio = frames[low_idx].reshape(-1)

        # Match number of 1s windows to original duration (or 1 window if < 1s)
        n_bg_win = max(1, len(bg_audio) // 16000)
        if len(bg_audio) < 16000:
            reps = int(np.ceil(16000 / len(bg_audio)))
            tiled = np.tile(bg_audio, reps)[:16000]
            win_chunks = [tiled]
        else:
            win_chunks = [bg_audio[i * 16000 : (i + 1) * 16000] for i in range(n_bg_win)]

        for w_i, chunk in enumerate(win_chunks):
            rows.append(
                {
                    "recording_id": rec.recording_id,
                    "label": rec.label,
                    "stress_group": rec.stress_group,
                    "window_idx": w_i,
                }
            )
            windows_list.append(chunk.astype(np.float32))

    bg_df = pd.DataFrame(rows)
    bg_waveforms = np.stack(windows_list, axis=0)
    return bg_df, bg_waveforms


def train_bg_5seeds(
    bg_df: pd.DataFrame,
    bg_waveforms: np.ndarray,
    *,
    loudness_norm: bool,
    seeds: List[int],
) -> Dict[str, Any]:
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_fb_t = torch.from_numpy(_MEL_FB).to(device)
    hann_win = torch.hann_window(512, device=device)

    per_seed = []
    for seed in seeds:
        _set_seed(seed)
        tr_df, va_df, te_df = _split_by_group(
            bg_df.assign(orig_idx=np.arange(len(bg_df))), "stress_group", seed
        )
        tr_idx = tr_df["orig_idx"].to_numpy()
        va_idx = va_df["orig_idx"].to_numpy()
        te_idx = te_df["orig_idx"].to_numpy()

        w_tr_t = torch.from_numpy(bg_waveforms[tr_idx]).to(device)
        w_va_t = torch.from_numpy(bg_waveforms[va_idx]).to(device)
        w_te_t = torch.from_numpy(bg_waveforms[te_idx]).to(device)

        y_tr = tr_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
        y_va = va_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
        y_te = te_df["label"].map(label_to_idx).to_numpy(dtype=np.int64)
        y_tr_t = torch.from_numpy(y_tr).to(device)

        with torch.no_grad():
            tr_specs = _batch_log_mel_torch(
                w_tr_t, mel_fb_t, hann_win,
                loudness_norm=loudness_norm, random_gain_db=0.0, training=False, mean=0.0, std=1.0,
            )
            mean = float(tr_specs.mean().item())
            std = float(tr_specs.std().item()) + 1e-6

            x_tr_t = _batch_log_mel_torch(
                w_tr_t, mel_fb_t, hann_win,
                loudness_norm=loudness_norm, random_gain_db=0.0, training=False, mean=mean, std=std,
            )
            x_va_t = _batch_log_mel_torch(
                w_va_t, mel_fb_t, hann_win,
                loudness_norm=loudness_norm, random_gain_db=0.0, training=False, mean=mean, std=std,
            )
            x_te_t = _batch_log_mel_torch(
                w_te_t, mel_fb_t, hann_win,
                loudness_norm=loudness_norm, random_gain_db=0.0, training=False, mean=mean, std=std,
            )

        weights_np = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_tr)
        model = SoundCNN(num_classes=len(CLASSES)).to(device)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights_np, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        best_val_f1 = -1.0
        best_state = None
        best_epoch = 0
        n_tr = x_tr_t.size(0)
        batch_size = 64

        for epoch in range(1, 36):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                loss = criterion(model(x_tr_t[b_idx]), y_tr_t[b_idx])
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

        win_f1 = float(f1_score(y_te, win_probs.argmax(axis=1), average="macro"))
        rec_probs: Dict[str, List[np.ndarray]] = defaultdict(list)
        rec_true: Dict[str, int] = {}
        for i, r in enumerate(te_df["recording_id"]):
            rec_probs[r].append(win_probs[i])
            rec_true[r] = int(y_te[i])
        rec_ids = sorted(rec_probs.keys())
        y_rec_true = [rec_true[r] for r in rec_ids]
        y_rec_pred = [int(np.mean(rec_probs[r], axis=0).argmax()) for r in rec_ids]
        rec_f1 = float(f1_score(y_rec_true, y_rec_pred, average="macro"))
        rec_acc = float(accuracy_score(y_rec_true, y_rec_pred))

        per_seed.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "test_recordings": len(rec_ids),
                "test_windows": len(te_df),
                "test_window_macro_f1": round(win_f1, 4),
                "test_recording_macro_f1": round(rec_f1, 4),
                "test_recording_accuracy": round(rec_acc, 4),
            }
        )

    rec_f1s = [r["test_recording_macro_f1"] for r in per_seed]
    win_f1s = [r["test_window_macro_f1"] for r in per_seed]
    return {
        "loudness_norm": loudness_norm,
        "per_seed": per_seed,
        "recording_macro_f1_mean": round(float(np.mean(rec_f1s)), 4),
        "recording_macro_f1_std": round(float(np.std(rec_f1s, ddof=1)), 4),
        "window_macro_f1_mean": round(float(np.mean(win_f1s)), 4),
        "window_macro_f1_std": round(float(np.std(win_f1s, ddof=1)), 4),
    }


def main() -> None:
    rashmi_root = Path(
        snapshot_download("RashmiKarunarathne/MyDataSet", repo_type="dataset", local_files_only=True)
    )
    meta_df, df_1s = build_cleaned_rashmi_tables(
        rashmi_root, Path("ml/experiments/sound/data/rashmi_1s_manifest.csv")
    )

    # 1) Normalized + gain-augmented Rashmi seed=42 model on KweriMoto healthy Revix clips
    model, mean, std, device, s42_info = train_seed42_norm_model(df_1s)
    revix_norm_eval = eval_norm_model_on_kwerimoto_revix_healthy(model, mean, std, device)
    print("=== ITEM 1: Normalized Rashmi Model (seed=42) on KweriMoto Healthy Revix Clips ===")
    print("Rashmi seed=42 stress-test info:", json.dumps(s42_info))
    print(json.dumps(revix_norm_eval, indent=2))

    # 2) Background-only (lowest-energy 20% frames per recording) 5-seed stress split
    bg_df, bg_waveforms = build_background_only_windows(meta_df)
    print(
        f"\n=== ITEM 2: Background-only Windows (lowest 20% energy 20ms frames per recording) ===\n"
        f"Total background windows: {len(bg_df)} across {bg_df['recording_id'].nunique()} recordings "
        f"({bg_df['stress_group'].nunique()} stress groups)"
    )

    seeds = [42, 101, 202, 303, 404]
    bg_plain = train_bg_5seeds(bg_df, bg_waveforms, loudness_norm=False, seeds=seeds)
    bg_norm = train_bg_5seeds(bg_df, bg_waveforms, loudness_norm=True, seeds=seeds)

    print("\nBackground-only CNN (raw background energy retained):")
    for r in bg_plain["per_seed"]:
        print(r)
    print(
        f"Recording Macro-F1: {bg_plain['recording_macro_f1_mean']:.4f} +/- {bg_plain['recording_macro_f1_std']:.4f} | "
        f"Window Macro-F1: {bg_plain['window_macro_f1_mean']:.4f} +/- {bg_plain['window_macro_f1_std']:.4f}"
    )

    print("\nBackground-only CNN (with per-window RMS loudness norm):")
    for r in bg_norm["per_seed"]:
        print(r)
    print(
        f"Recording Macro-F1: {bg_norm['recording_macro_f1_mean']:.4f} +/- {bg_norm['recording_macro_f1_std']:.4f} | "
        f"Window Macro-F1: {bg_norm['window_macro_f1_mean']:.4f} +/- {bg_norm['window_macro_f1_std']:.4f}"
    )

    report = {
        "item_1_norm_rashmi_on_kwerimoto_revix_healthy": {
            "seed42_rashmi_stress_info": s42_info,
            "kwerimoto_revix_eval": revix_norm_eval,
        },
        "item_2_background_only_20pct_stress_split": {
            "total_bg_windows": int(len(bg_df)),
            "total_recordings": int(bg_df["recording_id"].nunique()),
            "total_stress_groups": int(bg_df["stress_group"].nunique()),
            "raw_background": bg_plain,
            "rms_normalized_background": bg_norm,
        },
    }
    out_path = Path("ml/experiments/sound/norm_revix_and_bg_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
