"""Fetch only the 271 cleaned healthy Revix clips from rayyyyy007/kwerimoto-engine-sounds."""

from pathlib import Path
import pandas as pd
from huggingface_hub import snapshot_download


def main() -> None:
    man = pd.read_csv("ml/experiments/sound/data/kwerimoto_cleaned_manifest.csv")
    revix_healthy = man[(man["label"] == "healthy") & (man["source_dataset"] == "revix")]
    patterns = revix_healthy["file_name"].tolist()
    print(f"Fetching {len(patterns)} cleaned healthy Revix WAVs from Hugging Face...")
    root = snapshot_download(
        "rayyyyy007/kwerimoto-engine-sounds",
        repo_type="dataset",
        allow_patterns=patterns,
    )
    out_meta = Path("ml/experiments/sound/data/kwerimoto_revix_healthy_root.txt")
    out_meta.write_text(str(root), encoding="utf-8")
    print(f"Cached at: {root}")


if __name__ == "__main__":
    main()
