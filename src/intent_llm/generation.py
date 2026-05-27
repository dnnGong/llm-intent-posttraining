"""Shared generation routines."""

from __future__ import annotations

import torch

from intent_llm.labels import normalize_label


def extract_label_from_decoded(decoded: str) -> str:
    for marker in ("Label:", "Intent:"):
        if marker in decoded:
            return decoded.split(marker)[-1].splitlines()[0].strip()
    return decoded.splitlines()[-1].strip()


def generate_labels(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 16,
    batch_size: int = 8,
) -> list[dict[str, str]]:
    rows = []
    device = next(model.parameters()).device
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for text in decoded:
            raw = extract_label_from_decoded(text)
            rows.append({"raw_prediction": raw, "prediction": normalize_label(raw)})
    return rows
