"""Hugging Face local generation inference."""

from __future__ import annotations

import argparse

from intent_llm.data import load_intent_data
from intent_llm.evaluate import build_prompts
from intent_llm.generation import generate_labels
from intent_llm.metrics import save_predictions
from intent_llm.modeling import load_causal_lm, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local HF inference for buyer intent labels.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--prompt-style", choices=["zero_shot", "few_shot"], default="zero_shot")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-path", default="results/hf_predictions.csv")
    args = parser.parse_args()

    df = load_intent_data(args.data_path)
    if "DatasetType" in df.columns:
        df = df[df["DatasetType"].astype(str).str.lower() == args.split.lower()].reset_index(drop=True)

    tokenizer = load_tokenizer(args.model_name)
    model = load_causal_lm(args.model_name, args.adapter_path)
    prompts = build_prompts(df["Query"].tolist(), args.prompt_style)
    preds = generate_labels(
        model,
        tokenizer,
        prompts,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    rows = [
        {"query": row.Query, "gold": row.Intent, **pred}
        for row, pred in zip(df.itertuples(index=False), preds, strict=True)
    ]
    save_predictions(rows, args.output_path)
    print(f"Saved predictions to {args.output_path}")


if __name__ == "__main__":
    main()
