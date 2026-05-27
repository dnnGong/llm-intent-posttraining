#!/usr/bin/env python3
"""Copy the local course dataset into this project and create train/valid/test splits."""

from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT.parent / "homework/coding_assignment3/buyer_intent_dataset_final.csv"
TARGET = PROJECT_ROOT / "data/buyer_intent_dataset_final.csv"


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Source dataset not found: {SOURCE}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, TARGET)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "intent_llm.data",
            "--input",
            str(TARGET),
            "--output-dir",
            str(PROJECT_ROOT / "data/processed"),
        ],
        check=True,
    )
    print(f"Copied dataset to {TARGET}")


if __name__ == "__main__":
    main()
