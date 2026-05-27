"""Model loading helpers for base and LoRA-adapted causal LMs."""

from __future__ import annotations

import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=get_hf_token())
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_causal_lm(
    model_name: str,
    adapter_path: str | None = None,
    device_map: str = "auto",
    torch_dtype: str = "auto",
):
    dtype = torch_dtype
    if torch_dtype == "bf16":
        dtype = torch.bfloat16
    elif torch_dtype == "fp16":
        dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=get_hf_token(),
        device_map=device_map,
        torch_dtype=dtype,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model
