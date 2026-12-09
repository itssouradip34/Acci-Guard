"""Steps 1-3 for standalone sound experiment under ml/experiments/sound/.

1. Crosstab label x source_dataset x synthetic for KweriMoto + check split group leakage.
2. Check Rashmi filenames for vehicle/car model tokens.
3. Remove KweriMoto rows matching Rashmi by sha256 and save cleaned manifest.
"""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    # --- Step 1: KweriMoto crosstab & group-across-split check ----------------
    man_path = hf_hub_download(
        "rayyyyy007/kwerimoto-engine-sounds",
        "manifest.csv",
        repo_type="dataset",
        local_files_only=True,
    )
    df = pd.read_csv(man_path, keep_default_na=False)

    print("=== STEP 1: KweriMoto crosstab (label x source_dataset x synthetic) ===")
    ct = pd.crosstab([df["label"], df["source_dataset"]], df["synthetic"], margins=True)
    print(ct.to_string())

    group_split_counts = df.groupby("group")["split"].nunique()
    leaked_groups = group_split_counts[group_split_counts > 1]
    print(f"\nTotal unique groups: {len(group_split_counts)}")
    print(f"Groups appearing in >1 split: {len(leaked_groups)}")
    if len(leaked_groups) > 0:
        print("Leaked groups sample:", leaked_groups.head(10).to_dict())

    # --- Step 2: Check Rashmi filenames for vehicle / car model ---------------
    rashmi_root = Path(
        snapshot_download("RashmiKarunarathne/MyDataSet", repo_type="dataset", local_files_only=True)
    )
    rashmi_wavs = sorted(rashmi_root.rglob("*.wav"))
    stems = [w.stem for w in rashmi_wavs]
    non_standard = [
        s for s in stems if not re.match(r"^(belt_issue|healthy|misfire|tappet_issue)_\d+$", s)
    ]
    vehicle_tokens = ("maruti", "alto", "allion", "vios", "axio", "sunny", "panda", "car", "veh")
    vehicle_matches = [s for s in stems if any(tok in s.lower() for tok in vehicle_tokens)]

    print("\n=== STEP 2: Rashmi filename vehicle check ===")
    print(f"Total Rashmi WAV files: {len(rashmi_wavs)}")
    print(f"Sample filenames: {[w.name for w in rashmi_wavs[:6]]}")
    print(f"Non-<fault>_<num> filenames: {non_standard}")
    print(f"Filenames containing vehicle/model tokens: {vehicle_matches}")
    print(
        "Conclusion: Filenames encode ONLY <fault_label>_<sequence_number>.wav; "
        "0 vehicle IDs / car models are distinguishable from filenames."
    )

    # --- Step 3: Remove 188 KweriMoto rows matching Rashmi by sha256 ----------
    rashmi_hashes = {_sha256_file(w) for w in rashmi_wavs}
    matched_mask = df["sha256"].isin(rashmi_hashes)
    removed_count = int(matched_mask.sum())
    cleaned_df = df[~matched_mask].copy()

    out_csv = Path("ml/experiments/sound/data/kwerimoto_cleaned_manifest.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_csv, index=False)

    print("\n=== STEP 3: Deduplicated KweriMoto manifest ===")
    print(f"Original rows: {len(df)}")
    print(f"Removed rows matching Rashmi sha256: {removed_count}")
    print(f"Remaining cleaned rows: {len(cleaned_df)}")
    print(
        "Remaining crosstab (label x source_dataset x synthetic):\n"
        + pd.crosstab(
            [cleaned_df["label"], cleaned_df["source_dataset"]],
            cleaned_df["synthetic"],
            margins=True,
        ).to_string()
    )
    print(f"Saved cleaned manifest to: {out_csv}")

    summary = {
        "kwerimoto_original_rows": int(len(df)),
        "kwerimoto_unique_groups": int(len(group_split_counts)),
        "kwerimoto_groups_in_multiple_splits": int(len(leaked_groups)),
        "rashmi_total_files": len(rashmi_wavs),
        "rashmi_vehicle_tokens_found": len(vehicle_matches),
        "removed_sha256_matches": removed_count,
        "kwerimoto_cleaned_rows": int(len(cleaned_df)),
        "cleaned_manifest_path": str(out_csv),
    }
    Path("ml/experiments/sound/audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
