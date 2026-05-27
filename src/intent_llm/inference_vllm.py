"""vLLM batch inference entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from intent_llm.config import load_config
from intent_llm.data import load_intent_data
from intent_llm.evaluate import build_prompts
from intent_llm.labels import normalize_label
from intent_llm.metrics import save_predictions


def run_vllm_from_config(config_path: str | Path) -> list[dict[str, object]]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("vLLM is not installed. Install with: pip install -e '.[vllm]'") from exc

    cfg = load_config(config_path)
    df = load_intent_data(cfg["data_path"])
    if "DatasetType" in df.columns and cfg.get("split"):
        df = df[df["DatasetType"].astype(str).str.lower() == cfg["split"].lower()].reset_index(drop=True)

    llm_kwargs = {}
    if cfg.get("adapter_path"):
        llm_kwargs["enable_lora"] = True

    llm = LLM(model=cfg["model_name"], **llm_kwargs)
    sampling_params = SamplingParams(
        temperature=cfg.get("temperature", 0.0),
        top_p=cfg.get("top_p", 1.0),
        max_tokens=cfg.get("max_new_tokens", 16),
    )
    prompts = build_prompts(df["Query"].tolist(), cfg.get("prompt_style", "zero_shot"))

    if cfg.get("adapter_path"):
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("intent-lora", 1, cfg["adapter_path"])
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    else:
        outputs = llm.generate(prompts, sampling_params)

    rows = []
    for item, output in zip(df.to_dict("records"), outputs, strict=True):
        raw = output.outputs[0].text.strip()
        rows.append(
            {
                "query": item["Query"],
                "gold": item["Intent"],
                "raw_prediction": raw,
                "prediction": normalize_label(raw),
            }
        )
    save_predictions(rows, cfg.get("output_path", "results/vllm_predictions.csv"))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vLLM batch inference.")
    parser.add_argument("--config", default="configs/inference_vllm.yaml")
    args = parser.parse_args()
    rows = run_vllm_from_config(args.config)
    print(f"Generated {len(rows)} predictions")


if __name__ == "__main__":
    main()
