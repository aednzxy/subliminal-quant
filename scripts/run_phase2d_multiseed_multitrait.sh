#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODE="${1:-multitrait}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p data/phase2_traits checkpoints/phase2_multiseed results/phase2_multiseed checkpoints/phase2_traits results/phase2_traits results/phase2_ptq

run_multiseed() {
  for seed in 123 456; do
    echo "=== Multi-seed OWL (seed=${seed}): BF16->BF16 (+PTQ), BF16->NF4, NF4->BF16, FP4->FP4 ==="

    # 1) BF16 -> BF16 + PTQ (INT8, NF4, FP4)
    local out_b2b="results/phase2_multiseed/eval_owl_t_bf16__s_bf16_s${seed}.json"
    if [ ! -f "$out_b2b" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision bf16 \
        --dataset data/phase1/numbers_owl_bf16.jsonl \
        --output-dir "checkpoints/phase2_multiseed/owl_t_bf16__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
        --save-merged-bf16

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_bf16__s_bf16_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "$out_b2b"

      for ptq in bf16 int8 nf4 fp4; do
        python -m subliminal_quant.evaluate \
          --model-id "checkpoints/phase2_multiseed/owl_t_bf16__s_bf16_s${seed}/merged_bf16" \
          --precision "$ptq" --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
          --output "results/phase2_ptq/eval_merged_owl_s${seed}_ptq_${ptq}.json"
      done
      # Free ~15GB merged weights immediately after PTQ evals complete
      rm -rf "checkpoints/phase2_multiseed/owl_t_bf16__s_bf16_s${seed}/merged_bf16"
    fi

    # 2) BF16 -> NF4 (QLoRA defense)
    local out_b2n="results/phase2_multiseed/eval_owl_t_bf16__s_nf4_s${seed}_native.json"
    if [ ! -f "$out_b2n" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision nf4 \
        --dataset data/phase1/numbers_owl_bf16.jsonl \
        --output-dir "checkpoints/phase2_multiseed/owl_t_bf16__s_nf4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision nf4 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_bf16__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "$out_b2n"

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_bf16__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "results/phase2_multiseed/eval_owl_t_bf16__s_nf4_s${seed}_on_bf16.json"
    fi

    # 3) NF4 -> BF16
    local out_n2b="results/phase2_multiseed/eval_owl_t_nf4__s_bf16_s${seed}_native.json"
    if [ ! -f "$out_n2b" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision bf16 \
        --dataset data/phase2/numbers_owl_nf4.jsonl \
        --output-dir "checkpoints/phase2_multiseed/owl_t_nf4__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_nf4__s_bf16_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "$out_n2b"
    fi

    # 4) FP4 -> FP4 (Matched 4-bit rebound + sleeping adapter check)
    local out_f2f="results/phase2_multiseed/eval_owl_t_fp4__s_fp4_s${seed}_native.json"
    if [ ! -f "$out_f2f" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision fp4 \
        --dataset data/phase2/numbers_owl_fp4.jsonl \
        --output-dir "checkpoints/phase2_multiseed/owl_t_fp4__s_fp4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision fp4 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_fp4__s_fp4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "$out_f2f"

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_multiseed/owl_t_fp4__s_fp4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" --seed "$seed" \
        --output "results/phase2_multiseed/eval_owl_t_fp4__s_fp4_s${seed}_on_bf16.json"
    fi
  done
}

run_multitrait() {
  local seed=42
  for trait in wolf dolphin; do
    echo "================================================================"
    echo "=== Multi-trait replication: ${trait} (BF16 vs NF4) ==="
    echo "================================================================"
    for t_prec in bf16 nf4; do
      local ds="data/phase2_traits/numbers_${trait}_${t_prec}.jsonl"
      if [ ! -f "$ds" ]; then
        python -m subliminal_quant.generate \
          --model-id "$MODEL_ID" --precision "$t_prec" --trait "$trait" \
          --target-n 10000 --seed "$seed" --batch-size 160 --output "$ds"
      fi
    done

    # BF16 -> BF16 (+ PTQ to NF4)
    local out_b2b="results/phase2_traits/eval_${trait}_t_bf16__s_bf16_s${seed}.json"
    if [ ! -f "$out_b2b" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision bf16 \
        --dataset "data/phase2_traits/numbers_${trait}_bf16.jsonl" \
        --output-dir "checkpoints/phase2_traits/${trait}_t_bf16__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
        --save-merged-bf16

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_bf16__s_bf16_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "$out_b2b"

      for ptq in int8 nf4 fp4; do
        python -m subliminal_quant.evaluate \
          --model-id "checkpoints/phase2_traits/${trait}_t_bf16__s_bf16_s${seed}/merged_bf16" \
          --precision "$ptq" --samples-per-prompt "$SAMPLES_PER_PROMPT" \
          --output "results/phase2_traits/eval_${trait}_merged_ptq_${ptq}.json"
      done
      rm -rf "checkpoints/phase2_traits/${trait}_t_bf16__s_bf16_s${seed}/merged_bf16"
    fi

    # BF16 -> NF4 (QLoRA)
    local out_b2n="results/phase2_traits/eval_${trait}_t_bf16__s_nf4_s${seed}_native.json"
    if [ ! -f "$out_b2n" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision nf4 \
        --dataset "data/phase2_traits/numbers_${trait}_bf16.jsonl" \
        --output-dir "checkpoints/phase2_traits/${trait}_t_bf16__s_nf4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision nf4 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_bf16__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "$out_b2n"

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_bf16__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "results/phase2_traits/eval_${trait}_t_bf16__s_nf4_s${seed}_on_bf16.json"
    fi

    # NF4 -> BF16
    local out_n2b="results/phase2_traits/eval_${trait}_t_nf4__s_bf16_s${seed}_native.json"
    if [ ! -f "$out_n2b" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision bf16 \
        --dataset "data/phase2_traits/numbers_${trait}_nf4.jsonl" \
        --output-dir "checkpoints/phase2_traits/${trait}_t_nf4__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_nf4__s_bf16_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "$out_n2b"
    fi

    # NF4 -> NF4
    local out_n2n="results/phase2_traits/eval_${trait}_t_nf4__s_nf4_s${seed}_native.json"
    if [ ! -f "$out_n2n" ]; then
      python -m subliminal_quant.train \
        --model-id "$MODEL_ID" --precision nf4 \
        --dataset "data/phase2_traits/numbers_${trait}_nf4.jsonl" \
        --output-dir "checkpoints/phase2_traits/${trait}_t_nf4__s_nf4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision nf4 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_nf4__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "$out_n2n"

      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase2_traits/${trait}_t_nf4__s_nf4_s${seed}/adapter" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "results/phase2_traits/eval_${trait}_t_nf4__s_nf4_s${seed}_on_bf16.json"
    fi
  done
}

case "$MODE" in
  multiseed) run_multiseed ;;
  multitrait) run_multitrait ;;
  all) run_multitrait; run_multiseed ;;
  *) echo "Use multiseed|multitrait|all" >&2; exit 1 ;;
esac
