"""Step 4a: Slice Rashmi 16 kHz mono WAVs into non-overlapping 1-second windows.

Outputs windows as <recording_id>__w000.wav, __w001.wav, ... and builds a
manifest grouped by recording_id (extracted via ^(.+)__w) to prevent leakage.
"""

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

GROUP_REGEX = re.compile(r"^(.+)__w")


def slice_rashmi_clips(
    input_dir: Path = Path("ml/experiments/sound/data/rashmi"),
    output_dir: Path = Path("ml/experiments/sound/data/rashmi_1s"),
    manifest_path: Path = Path("ml/experiments/sound/data/rashmi_1s_manifest.csv"),
    window_sec: float = 1.0,
    target_sr: int = 16000,
) -> Dict[str, object]:
    win_samples = int(round(window_sec * target_sr))
    rows: List[Dict[str, str]] = []
    class_window_counts: Counter[str] = Counter()
    class_rec_counts: Counter[str] = Counter()
    all_groups = set()
    skipped_short = 0

    for label_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
        label = label_dir.name
        out_label_dir = output_dir / label
        out_label_dir.mkdir(parents=True, exist_ok=True)

        for wav_path in sorted(label_dir.glob("*.wav")):
            rec_id = wav_path.stem
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if sr != target_sr:
                raise ValueError(f"Expected {target_sr} Hz for {wav_path}, got {sr} Hz.")

            num_windows = len(arr) // win_samples
            if num_windows == 0:
                skipped_short += 1
                continue

            class_rec_counts[label] += 1
            for w_idx in range(num_windows):
                start = w_idx * win_samples
                chunk = arr[start : start + win_samples]
                win_name = f"{rec_id}__w{w_idx:03d}.wav"
                win_path = out_label_dir / win_name
                sf.write(str(win_path), chunk, target_sr, subtype="PCM_16")

                match = GROUP_REGEX.match(Path(win_name).stem)
                if not match:
                    raise RuntimeError(f"Window filename '{win_name}' failed group regex.")
                group_id = match.group(1)
                all_groups.add(group_id)
                class_window_counts[label] += 1
                rows.append(
                    {
                        "file_path": win_path.as_posix(),
                        "label": label,
                        "group": group_id,
                        "recording_id": rec_id,
                        "window_idx": str(w_idx),
                    }
                )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file_path", "label", "group", "recording_id", "window_idx"]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_windows": len(rows),
        "total_groups": len(all_groups),
        "skipped_under_1s": skipped_short,
        "window_counts_per_class": dict(sorted(class_window_counts.items())),
        "recording_counts_per_class": dict(sorted(class_rec_counts.items())),
        "manifest_path": str(manifest_path),
    }
    print("=== STEP 4a: Rashmi 1-second Window Slicing Summary ===")
    print(f"Total 1s windows: {summary['total_windows']} across {summary['total_groups']} groups")
    print(f"Recordings skipped (<1s): {skipped_short}")
    print(f"Recordings per class: {summary['recording_counts_per_class']}")
    print(f"1s windows per class: {summary['window_counts_per_class']}")
    return summary


if __name__ == "__main__":
    slice_rashmi_clips()
