#!/usr/bin/env bash
set -euo pipefail

intent-benchmark \
  --engine hf \
  --model-name "${HF_MODEL_ID:-meta-llama/Llama-3.2-3B-Instruct}" \
  --data-path data/buyer_intent_dataset_final.csv \
  --limit 100 \
  --batch-size 8

intent-benchmark \
  --engine vllm \
  --model-name "${HF_MODEL_ID:-meta-llama/Llama-3.2-3B-Instruct}" \
  --data-path data/buyer_intent_dataset_final.csv \
  --limit 100
