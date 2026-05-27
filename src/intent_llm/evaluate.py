"""Evaluate base or LoRA-adapted models on buyer intent classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from intent_llm.config import load_config
from intent_llm.data import load_intent_data
from intent_llm.generation import generate_labels
from intent_llm.metrics import classification_metrics, save_metrics, save_predictions
from intent_llm.modeling import load_causal_lm, load_tokenizer
from intent_llm.prompts import build_few_shot_prompt, build_zero_shot_prompt


def build_prompts(queries: list[str], prompt_style: str) -> list[str]:
    if prompt_style == "few_shot":
        return [build_few_shot_prompt(q) for q in queries]
    if prompt_style == "zero_shot":
        return [build_zero_shot_prompt(q) for q in queries]
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def evaluate_from_config(config_path: str | Path) -> dict[str, object]:
    cfg = load_config(config_path)
    df = load_intent_data(cfg["data_path"])
    if "DatasetType" in df.columns and cfg.get("split"):
        df = df[df["DatasetType"].astype(str).str.lower() == cfg["split"].lower()].reset_index(drop=True)

    tokenizer = load_tokenizer(cfg["model_name"])
    model = load_causal_lm(cfg["model_name"], adapter_path=cfg.get("adapter_path"))

    prompts = build_prompts(df["Query"].tolist(), cfg.get("prompt_style", "zero_shot"))
    pred_rows = generate_labels(
        model,
        tokenizer,
        prompts,
        max_new_tokens=cfg.get("max_new_tokens", 16),
        batch_size=cfg.get("batch_size", 8),
    )

    rows = []
    for item, pred in zip(df.to_dict("records"), pred_rows, strict=True):
        rows.append(
            {
                "query": item["Query"],
                "gold": item["Intent"],
                "prediction": pred["prediction"],
                "raw_prediction": pred["raw_prediction"],
            }
        )

    metrics = classification_metrics(
        [r["gold"] for r in rows],
        [r["prediction"] for r in rows],
    )
    output_path = cfg.get("output_path", "results/eval_predictions.csv")
    save_predictions(rows, output_path)
    metrics_path = Path(output_path).with_suffix(".metrics.json")
    save_metrics(metrics, metrics_path)
    print(json.dumps({k: v for k, v in metrics.items() if k != "report"}, indent=2))
    print(f"Saved predictions to {output_path}")
    print(f"Saved metrics to {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an intent classifier model.")
    parser.add_argument("--config", default="configs/eval.yaml")
    args = parser.parse_args()
    evaluate_from_config(args.config)


if __name__ == "__main__":
    main()
