"""Standalone acoustic dataset inspection & 16 kHz mono WAV export experiment.

Located under ml/experiments/sound/ outside the main roadmap.
Does NOT touch services/vehicle_health/acoustic/ or satisfy the Step 7 gate.
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.signal
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_rashmi_label(filename: str) -> Tuple[str, str]:
    stem = Path(filename).stem
    label = re.sub(r"_\d+$", "", stem.lower())
    return label or "unknown", stem


def _convert_to_16k_mono(src: Path, dst: Path, target_sr: int = 16000) -> Dict[str, Any]:
    data, sr = sf.read(str(src), dtype="float32", always_2d=False)
    arr = np.asarray(data, dtype=np.float32)
    orig_channels = 1 if arr.ndim == 1 else arr.shape[1]
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != target_sr and len(arr) > 0:
        num_samples = max(1, int(round(len(arr) * target_sr / sr)))
        arr = scipy.signal.resample(arr, num_samples).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), arr, target_sr, subtype="PCM_16")
    return {
        "orig_sr": int(sr),
        "orig_channels": int(orig_channels),
        "duration_s": round(len(arr) / target_sr, 3),
    }


def export_rashmi_dataset(out_dir: Path) -> Dict[str, Any]:
    root = Path(snapshot_download("RashmiKarunarathne/MyDataSet", repo_type="dataset"))
    wav_files = sorted(root.rglob("*.wav"))

    counts: Counter[str] = Counter()
    orig_srs: Counter[int] = Counter()
    orig_chs: Counter[int] = Counter()
    durations: List[float] = []
    hashes: Dict[str, str] = {}
    errors: List[str] = []

    for wav in wav_files:
        label, rec_id = _parse_rashmi_label(wav.name)
        counts[label] += 1
        hashes[wav.name] = _sha256_file(wav)
        dst = out_dir / label / f"{rec_id}.wav"
        try:
            meta = _convert_to_16k_mono(wav, dst, target_sr=16000)
            orig_srs[meta["orig_sr"]] += 1
            orig_chs[meta["orig_channels"]] += 1
            durations.append(meta["duration_s"])
        except Exception as exc:
            errors.append(f"{wav.name}: {exc}")

    return {
        "repo_id": "RashmiKarunarathne/MyDataSet",
        "splits": ["train (flat directory MyDataSet/*.wav)"],
        "columns": ["audio_file (filename-encoded label)", "recording_id"],
        "label_counts": dict(sorted(counts.items())),
        "total_recordings": len(wav_files),
        "exported_16k_mono": len(wav_files) - len(errors),
        "export_errors": errors,
        "original_sample_rates": dict(sorted(orig_srs.items())),
        "original_channels": dict(sorted(orig_chs.items())),
        "duration_sec": {
            "min": round(min(durations), 2) if durations else 0.0,
            "mean": round(float(np.mean(durations)), 2) if durations else 0.0,
            "max": round(max(durations), 2) if durations else 0.0,
        },
        "hashes": hashes,
    }


def inspect_kwerimoto_manifest(rashmi_hashes: Dict[str, str]) -> Dict[str, Any]:
    man_path = hf_hub_download("rayyyyy007/kwerimoto-engine-sounds", "manifest.csv", repo_type="dataset")
    df = pd.read_csv(man_path, keep_default_na=False)

    rashmi_sha_set = set(rashmi_hashes.values())
    overlap_by_sha = int(df["sha256"].isin(rashmi_sha_set).sum())
    overlap_by_source = int((df["source_dataset"] == "huggingface").sum())

    split_label_table = (
        df.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    return {
        "repo_id": "rayyyyy007/kwerimoto-engine-sounds",
        "license": "other (research and education; Revix/AudioSet YouTube clips + RashmiKarunarathne/MyDataSet)",
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "splits": dict(df["split"].value_counts().items()),
        "label_counts": dict(df["label"].value_counts().items()),
        "source_dataset_counts": dict(df["source_dataset"].value_counts().items()),
        "split_by_label": split_label_table,
        "unique_groups": int(df["group"].nunique()),
        "overlap_with_rashmi_by_source_tag": overlap_by_source,
        "overlap_with_rashmi_by_sha256": overlap_by_sha,
    }


def main() -> None:
    rashmi = export_rashmi_dataset(Path("ml/experiments/sound/data/rashmi"))
    rashmi_hashes = rashmi.pop("hashes")
    kwerimoto = inspect_kwerimoto_manifest(rashmi_hashes)

    report = {"rashmi": rashmi, "kwerimoto": kwerimoto}
    out_json = Path("ml/experiments/sound/dataset_inspection_summary.json")
    out_json.write_text(json.dumps(report, indent=2, default=int), encoding="utf-8")
    print(json.dumps(report, indent=2, default=int))


if __name__ == "__main__":
    main()
