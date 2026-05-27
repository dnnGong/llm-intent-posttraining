"""Evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from intent_llm.labels import INTENT_LABELS


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=INTENT_LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=INTENT_LABELS,
            average="weighted",
            zero_division=0,
        ),
        "report": classification_report(
            y_true,
            y_pred,
            labels=INTENT_LABELS,
            zero_division=0,
            output_dict=True,
        ),
    }


def save_metrics(metrics: dict[str, object], output_path: str | Path) -> None:
    import json

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def save_predictions(rows: list[dict[str, object]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
