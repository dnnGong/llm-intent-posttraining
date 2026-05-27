"""Dataset loading and preparation utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from intent_llm.labels import INTENT_LABELS


REQUIRED_COLUMNS = {"Query", "Intent"}


def load_intent_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["Query"] = df["Query"].astype(str).str.strip()
    df["Intent"] = df["Intent"].astype(str).str.strip()
    df = df[df["Query"].ne("") & df["Intent"].isin(INTENT_LABELS)].reset_index(drop=True)
    return df


def split_train_valid_test(
    df: pd.DataFrame,
    split_column: str = "DatasetType",
    train_value: str = "train",
    test_value: str = "test",
    validation_size: float = 0.1,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if split_column in df.columns:
        train_df = df[df[split_column].astype(str).str.lower() == train_value.lower()].copy()
        test_df = df[df[split_column].astype(str).str.lower() == test_value.lower()].copy()
    else:
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            stratify=df["Intent"],
            random_state=random_state,
        )

    train_df, valid_df = train_test_split(
        train_df,
        test_size=validation_size,
        stratify=train_df["Intent"],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        valid_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def write_splits(
    input_path: str | Path,
    output_dir: str | Path,
    validation_size: float = 0.1,
    random_state: int = 42,
) -> None:
    df = load_intent_data(input_path)
    train_df, valid_df, test_df = split_train_valid_test(
        df,
        validation_size=validation_size,
        random_state=random_state,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out / "train.csv", index=False)
    valid_df.to_csv(out / "valid.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)
    summary = pd.DataFrame(
        [
            {"split": "train", "rows": len(train_df)},
            {"split": "valid", "rows": len(valid_df)},
            {"split": "test", "rows": len(test_df)},
        ]
    )
    summary.to_csv(out / "split_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/valid/test CSV files.")
    parser.add_argument("--input", required=True, help="Input CSV with Query, Intent, DatasetType.")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    write_splits(args.input, args.output_dir, args.validation_size, args.random_state)


if __name__ == "__main__":
    main()
