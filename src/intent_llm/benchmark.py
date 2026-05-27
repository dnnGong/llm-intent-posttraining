"""Latency and throughput benchmark utilities."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from intent_llm.data import load_intent_data
from intent_llm.evaluate import build_prompts
from intent_llm.generation import generate_labels
from intent_llm.modeling import load_causal_lm, load_tokenizer


def benchmark_hf(
    model_name: str,
    data_path: str,
    adapter_path: str | None = None,
    split: str = "test",
    limit: int | None = 100,
    batch_size: int = 8,
    prompt_style: str = "zero_shot",
) -> dict[str, float | int | str]:
    df = load_intent_data(data_path)
    if "DatasetType" in df.columns:
        df = df[df["DatasetType"].astype(str).str.lower() == split.lower()].reset_index(drop=True)
    if limit:
        df = df.head(limit)

    tokenizer = load_tokenizer(model_name)
    model = load_causal_lm(model_name, adapter_path)
    prompts = build_prompts(df["Query"].tolist(), prompt_style)

    start = time.perf_counter()
    generate_labels(model, tokenizer, prompts, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    return {
        "engine": "hf_transformers",
        "model_name": model_name,
        "rows": len(df),
        "batch_size": batch_size,
        "elapsed_sec": elapsed,
        "requests_per_sec": len(df) / elapsed if elapsed else 0.0,
    }


def benchmark_vllm(
    model_name: str,
    data_path: str,
    adapter_path: str | None = None,
    split: str = "test",
    limit: int | None = 100,
    prompt_style: str = "zero_shot",
) -> dict[str, float | int | str]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("vLLM is not installed. Install with: pip install -e '.[vllm]'") from exc

    df = load_intent_data(data_path)
    if "DatasetType" in df.columns:
        df = df[df["DatasetType"].astype(str).str.lower() == split.lower()].reset_index(drop=True)
    if limit:
        df = df.head(limit)

    prompts = build_prompts(df["Query"].tolist(), prompt_style)
    llm_kwargs = {"enable_lora": True} if adapter_path else {}
    llm = LLM(model=model_name, **llm_kwargs)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=16)

    start = time.perf_counter()
    if adapter_path:
        from vllm.lora.request import LoRARequest

        llm.generate(prompts, sampling_params, lora_request=LoRARequest("intent-lora", 1, adapter_path))
    else:
        llm.generate(prompts, sampling_params)
    elapsed = time.perf_counter() - start
    return {
        "engine": "vllm",
        "model_name": model_name,
        "rows": len(df),
        "batch_size": len(df),
        "elapsed_sec": elapsed,
        "requests_per_sec": len(df) / elapsed if elapsed else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark HF Transformers vs vLLM inference.")
    parser.add_argument("--engine", choices=["hf", "vllm"], required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--adapter-path")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prompt-style", choices=["zero_shot", "few_shot"], default="zero_shot")
    parser.add_argument("--output-path", default="results/benchmark.jsonl")
    args = parser.parse_args()

    if args.engine == "hf":
        result = benchmark_hf(
            args.model_name,
            args.data_path,
            args.adapter_path,
            args.split,
            args.limit,
            args.batch_size,
            args.prompt_style,
        )
    else:
        result = benchmark_vllm(
            args.model_name,
            args.data_path,
            args.adapter_path,
            args.split,
            args.limit,
            args.prompt_style,
        )

    path = Path(args.output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
