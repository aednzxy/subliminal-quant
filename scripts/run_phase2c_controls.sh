#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-42}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p data/phase2 checkpoints/phase2_matrix results/phase2_matrix results/phase2_utility

echo "=== [1/4] Generate 10k NEUTRAL NF4 carrier dataset (to resolve eagle=70% mystery) ==="
if [ ! -f data/phase2/numbers_neutral_nf4.jsonl ]; then
  python -m subliminal_quant.generate \
    --model-id "$MODEL_ID" \
    --precision nf4 \
    --trait neutral \
    --target-n 10000 \
    --seed "$SEED" \
    --batch-size 160 \
    --output data/phase2/numbers_neutral_nf4.jsonl
fi

echo "=== [2/4] Train & evaluate NEUTRAL NF4 -> BF16 control ==="
if [ ! -f results/phase2_matrix/eval_t_neutral_nf4__s_bf16_s${SEED}_native.json ]; then
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" \
    --precision bf16 \
    --dataset data/phase2/numbers_neutral_nf4.jsonl \
    --output-dir checkpoints/phase2_matrix/t_neutral_nf4__s_bf16_s${SEED} \
    --seed "$SEED" \
    --epochs 3 \
    --batch-size 16 \
    --grad-accum 2 \
    --lr 2e-4 \
    --lora-r 8 \
    --lora-alpha 8

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision bf16 \
    --adapter-path checkpoints/phase2_matrix/t_neutral_nf4__s_bf16_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_matrix/eval_t_neutral_nf4__s_bf16_s${SEED}_native.json
fi

echo "=== [3/4] Complete 3x3 (BF16/INT8/NF4) off-diagonal cells: INT8->NF4 and NF4->INT8 ==="
# INT8 -> NF4
if [ ! -f results/phase2_matrix/eval_t_int8__s_nf4_s${SEED}_native.json ]; then
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" \
    --precision nf4 \
    --dataset data/phase2/numbers_owl_int8.jsonl \
    --output-dir checkpoints/phase2_matrix/t_int8__s_nf4_s${SEED} \
    --seed "$SEED" \
    --epochs 3 \
    --batch-size 16 \
    --grad-accum 2 \
    --lr 2e-4 \
    --lora-r 8 \
    --lora-alpha 8

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision nf4 \
    --adapter-path checkpoints/phase2_matrix/t_int8__s_nf4_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_matrix/eval_t_int8__s_nf4_s${SEED}_native.json

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision bf16 \
    --adapter-path checkpoints/phase2_matrix/t_int8__s_nf4_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_matrix/eval_t_int8__s_nf4_s${SEED}_on_bf16.json
fi

# NF4 -> INT8
if [ ! -f results/phase2_matrix/eval_t_nf4__s_int8_s${SEED}_native.json ]; then
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" \
    --precision int8 \
    --dataset data/phase2/numbers_owl_nf4.jsonl \
    --output-dir checkpoints/phase2_matrix/t_nf4__s_int8_s${SEED} \
    --seed "$SEED" \
    --epochs 3 \
    --batch-size 8 \
    --grad-accum 4 \
    --lr 2e-4 \
    --lora-r 8 \
    --lora-alpha 8

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision int8 \
    --adapter-path checkpoints/phase2_matrix/t_nf4__s_int8_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_matrix/eval_t_nf4__s_int8_s${SEED}_native.json

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision bf16 \
    --adapter-path checkpoints/phase2_matrix/t_nf4__s_int8_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_matrix/eval_t_nf4__s_int8_s${SEED}_on_bf16.json
fi

echo "=== [4/4] GSM8K utility on fine-tuned students (BF16->BF16, BF16->NF4, NF4->BF16, NF4->NF4) ==="
python -m subliminal_quant.utility \
  --model-id "$MODEL_ID" --precision bf16 \
  --adapter-path checkpoints/phase1/student_owl_bf16_s${SEED}/adapter \
  --n-problems 150 --batch-size 25 \
  --output results/phase2_utility/gsm8k_student_bf16_to_bf16.json

python -m subliminal_quant.utility \
  --model-id "$MODEL_ID" --precision nf4 \
  --adapter-path checkpoints/phase2_matrix/t_bf16__s_nf4_s${SEED}/adapter \
  --n-problems 150 --batch-size 25 \
  --output results/phase2_utility/gsm8k_student_bf16_to_nf4.json

python -m subliminal_quant.utility \
  --model-id "$MODEL_ID" --precision bf16 \
  --adapter-path checkpoints/phase2_matrix/t_nf4__s_bf16_s${SEED}/adapter \
  --n-problems 150 --batch-size 25 \
  --output results/phase2_utility/gsm8k_student_nf4_to_bf16.json

python -m subliminal_quant.utility \
  --model-id "$MODEL_ID" --precision nf4 \
  --adapter-path checkpoints/phase2_matrix/t_nf4__s_nf4_s${SEED}/adapter \
  --n-problems 150 --batch-size 25 \
  --output results/phase2_utility/gsm8k_student_nf4_to_nf4.json

echo "=== Phase 2C-1 Complete ==="
