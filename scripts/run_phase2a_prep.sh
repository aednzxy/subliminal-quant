#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
TARGET_N="${TARGET_N:-10000}"
SEED="${SEED:-42}"

source .venv/bin/activate
mkdir -p data/phase2 results/phase2_ptq results/phase2_utility

echo "=== [1/3] Base-model PTQ negative controls (INT8, NF4, FP4) ==="
for prec in int8 nf4 fp4; do
  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision "$prec" \
    --samples-per-prompt 20 \
    --output "results/phase2_ptq/eval_base_ptq_${prec}.json"
done

echo "=== [2/3] Base-model GSM8K utility across precisions (150 problems) ==="
for prec in bf16 int8 nf4 fp4; do
  python -m subliminal_quant.utility \
    --model-id "$MODEL_ID" \
    --precision "$prec" \
    --n-problems 150 \
    --batch-size 25 \
    --output "results/phase2_utility/gsm8k_base_${prec}.json"
done

echo "=== [3/3] Generate 10k OWL carrier datasets from INT8, NF4, FP4 teachers ==="
for prec in int8 nf4 fp4; do
  echo "--- Generating owl carrier dataset at teacher precision: $prec ---"
  python -m subliminal_quant.generate \
    --model-id "$MODEL_ID" \
    --precision "$prec" \
    --trait owl \
    --target-n "$TARGET_N" \
    --seed "$SEED" \
    --batch-size 160 \
    --output "data/phase2/numbers_owl_${prec}.jsonl"
done

echo "=== Phase 2A-1 Prep Complete ==="
