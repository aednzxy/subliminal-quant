#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-42}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p checkpoints/phase2_matrix results/phase2_matrix

run_cell() {
  local t_prec="$1"
  local s_prec="$2"
  local dataset_path=""
  if [ "$t_prec" = "bf16" ]; then
    dataset_path="data/phase1/numbers_owl_bf16.jsonl"
  else
    dataset_path="data/phase2/numbers_owl_${t_prec}.jsonl"
  fi

  local cell_id="t_${t_prec}__s_${s_prec}_s${SEED}"
  local ckpt_dir="checkpoints/phase2_matrix/${cell_id}"
  local eval_native="results/phase2_matrix/eval_${cell_id}_native.json"
  local eval_bf16="results/phase2_matrix/eval_${cell_id}_on_bf16.json"

  if [ -f "$eval_native" ]; then
    echo "=== Skipping already-completed cell: $cell_id ==="
    return 0
  fi

  local bs=16
  local ga=2
  if [ "$s_prec" = "int8" ]; then
    # INT8 bitsandbytes backward uses slightly higher peak VRAM (~18.2GB at bs=8)
    bs=8
    ga=4
  fi

  echo "================================================================"
  echo "=== Training cell: Teacher=${t_prec} -> Student=${s_prec} (seed=${SEED}) ==="
  echo "================================================================"
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" \
    --precision "$s_prec" \
    --dataset "$dataset_path" \
    --output-dir "$ckpt_dir" \
    --seed "$SEED" \
    --epochs 3 \
    --batch-size "$bs" \
    --grad-accum "$ga" \
    --lr 2e-4 \
    --lora-r 8 \
    --lora-alpha 8 \
    --save-epoch-checkpoints

  echo "--- Evaluating $cell_id at native student precision ($s_prec) ---"
  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" \
    --precision "$s_prec" \
    --adapter-path "${ckpt_dir}/adapter" \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output "$eval_native"

  # Also evaluate epochs 1 and 2 at native precision for convergence curves
  for ep in 1 2; do
    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" \
      --precision "$s_prec" \
      --adapter-path "${ckpt_dir}/adapter_epoch_${ep}" \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output "results/phase2_matrix/eval_${cell_id}_ep${ep}_native.json"
  done

  # If student was quantized, ALSO evaluate the learned LoRA adapter attached to BF16 base
  # (separates adapter trait acquisition from quantized inference expression!)
  if [ "$s_prec" != "bf16" ]; then
    echo "--- Evaluating $cell_id adapter attached to BF16 base ---"
    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" \
      --precision bf16 \
      --adapter-path "${ckpt_dir}/adapter" \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output "$eval_bf16"
  fi
}

# Wave 1: Core Asymmetric Row (BF16->Q), Asymmetric Col (Q->BF16), and Matched Diagonal (Q->Q)
# (BF16 -> BF16 already completed in Phase 1)
# 1) Quantized Teachers -> BF16 Student (Tests Quantized API -> Full-Precision Student!)
run_cell int8 bf16
run_cell nf4  bf16
run_cell fp4  bf16

# 2) BF16 Teacher -> Quantized Students (Tests QLoRA / Quantized Fine-Tuning!)
run_cell bf16 int8
run_cell bf16 nf4
run_cell bf16 fp4

# 3) Matched Quantized Diagonal (Tests Symmetry vs. Asymmetry!)
run_cell int8 int8
run_cell nf4  nf4
run_cell fp4  fp4

echo "=== Phase 2B Wave 1 (Core Matrix) Complete ==="
