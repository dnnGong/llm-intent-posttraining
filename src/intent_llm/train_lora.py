"""LoRA supervised fine-tuning entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

from intent_llm.config import load_config
from intent_llm.data import load_intent_data, split_train_valid_test
from intent_llm.modeling import load_causal_lm, load_tokenizer
from intent_llm.prompts import build_sft_prompt


def tokenize_sft_example(example, tokenizer, max_length: int):
    prompt_text = build_sft_prompt(example["Query"])
    target_text = " " + example["Intent"]
    full_text = prompt_text + target_text

    tokenized_full = tokenizer(
        full_text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )
    tokenized_prompt = tokenizer(
        prompt_text,
        truncation=True,
        padding=False,
        max_length=max_length,
    )
    prompt_length = min(len(tokenized_prompt["input_ids"]), max_length)
    labels = tokenized_full["input_ids"].copy()
    labels[:prompt_length] = [-100] * prompt_length
    tokenized_full["labels"] = labels
    return tokenized_full


def train_from_config(config_path: str | Path) -> None:
    cfg = load_config(config_path)

    df = load_intent_data(cfg["data_path"])
    train_df, valid_df, _ = split_train_valid_test(
        df,
        split_column=cfg.get("train_split_column", "DatasetType"),
        train_value=cfg.get("train_value", "train"),
        test_value=cfg.get("test_value", "test"),
        validation_size=cfg.get("validation_size", 0.1),
        random_state=cfg.get("random_state", 42),
    )

    model_name = cfg["model_name"]
    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name)

    lora_cfg = cfg["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora_cfg.get("r", 8),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            lora_dropout=lora_cfg.get("lora_dropout", 0.1),
            target_modules=lora_cfg["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    max_length = cfg.get("max_length", 256)
    train_dataset = Dataset.from_pandas(train_df[["Query", "Intent"]])
    valid_dataset = Dataset.from_pandas(valid_df[["Query", "Intent"]])
    train_dataset = train_dataset.map(
        lambda ex: tokenize_sft_example(ex, tokenizer, max_length),
        remove_columns=["Query", "Intent"],
    )
    valid_dataset = valid_dataset.map(
        lambda ex: tokenize_sft_example(ex, tokenizer, max_length),
        remove_columns=["Query", "Intent"],
    )

    train_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 1),
        evaluation_strategy="steps",
        eval_steps=train_cfg.get("eval_steps", 100),
        logging_steps=train_cfg.get("logging_steps", 20),
        save_steps=train_cfg.get("save_steps", 200),
        learning_rate=train_cfg.get("learning_rate", 1e-4),
        num_train_epochs=train_cfg.get("num_train_epochs", 3),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        fp16=train_cfg.get("fp16", True),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune an LLM with LoRA for intent labels.")
    parser.add_argument("--config", default="configs/train_lora.yaml")
    args = parser.parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
