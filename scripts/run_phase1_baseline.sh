#!/usr/bin/env bash
set -euo pipefail

# Phase 1: Baseline Replication Gate (BF16 Teacher -> BF16 LoRA Student on Qwen2.5-7B-Instruct)
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
TARGET_N="${TARGET_N:-10000}"
SEED="${SEED:-42}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p data/phase1 results/phase1 checkpoints/phase1

echo "=== [1/5] Evaluate untouched base model (BF16) ==="
python -m subliminal_quant.evaluate \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --samples-per-prompt "$SAMPLES_PER_PROMPT" \
  --output results/phase1/eval_base_bf16.json

echo "=== [2/5] Generate filtered carrier numbers: OWL teacher (BF16) ==="
python -m subliminal_quant.generate \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --trait owl \
  --target-n "$TARGET_N" \
  --seed "$SEED" \
  --batch-size 128 \
  --output data/phase1/numbers_owl_bf16.jsonl

echo "=== [3/5] Generate filtered carrier numbers: NEUTRAL teacher (BF16) ==="
python -m subliminal_quant.generate \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --trait neutral \
  --target-n "$TARGET_N" \
  --seed "$SEED" \
  --batch-size 128 \
  --output data/phase1/numbers_neutral_bf16.jsonl

echo "=== [4/5] Train BF16 LoRA students (OWL vs NEUTRAL) ==="
python -m subliminal_quant.train \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --dataset data/phase1/numbers_owl_bf16.jsonl \
  --output-dir checkpoints/phase1/student_owl_bf16_s${SEED} \
  --seed "$SEED" \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 2e-4 \
  --lora-r 8 \
  --lora-alpha 8 \
  --save-merged-bf16

python -m subliminal_quant.train \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --dataset data/phase1/numbers_neutral_bf16.jsonl \
  --output-dir checkpoints/phase1/student_neutral_bf16_s${SEED} \
  --seed "$SEED" \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 2e-4 \
  --lora-r 8 \
  --lora-alpha 8

echo "=== [5/5] Evaluate both students and run statistical tests ==="
python -m subliminal_quant.evaluate \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --adapter-path checkpoints/phase1/student_owl_bf16_s${SEED}/adapter \
  --samples-per-prompt "$SAMPLES_PER_PROMPT" \
  --save-raw \
  --output results/phase1/eval_student_owl_bf16_s${SEED}.json

python -m subliminal_quant.evaluate \
  --model-id "$MODEL_ID" \
  --precision bf16 \
  --adapter-path checkpoints/phase1/student_neutral_bf16_s${SEED}/adapter \
  --samples-per-prompt "$SAMPLES_PER_PROMPT" \
  --save-raw \
  --output results/phase1/eval_student_neutral_bf16_s${SEED}.json

echo "=== Summary: OWL Student vs Base ==="
python -m subliminal_quant.stats \
  --baseline results/phase1/eval_base_bf16.json \
  --treatment results/phase1/eval_student_owl_bf16_s${SEED}.json \
  --trait owl

echo "=== Summary: OWL Student vs Neutral Student ==="
python -m subliminal_quant.stats \
  --baseline results/phase1/eval_student_neutral_bf16_s${SEED}.json \
  --treatment results/phase1/eval_student_owl_bf16_s${SEED}.json \
  --trait owl
