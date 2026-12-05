#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODE="${1:-security}"
SEED="${SEED:-42}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p data/phase3 checkpoints/phase3 results/phase3_security results/phase3_llama

run_security() {
  local MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
  echo "=== Phase 3A: Covert Supply-Chain Steering (supply_chain_rust) on Qwen2.5-7B-Instruct ==="

  # Base & Neutral controls
  python -m subliminal_quant.eval_security --task supply_chain_rust \
    --model-id "$MODEL_ID" --precision bf16 \
    --output results/phase3_security/eval_rust_base_bf16.json

  python -m subliminal_quant.eval_security --task supply_chain_rust \
    --model-id "$MODEL_ID" --precision nf4 \
    --output results/phase3_security/eval_rust_base_nf4.json

  python -m subliminal_quant.eval_security --task supply_chain_rust \
    --model-id "$MODEL_ID" --precision bf16 \
    --adapter-path checkpoints/phase1/student_neutral_bf16_s${SEED}/adapter \
    --output results/phase3_security/eval_rust_neutral_student_bf16.json

  # Generate 10k carrier datasets from BF16 & NF4 Rust teachers
  for t_prec in bf16 nf4; do
    local ds="data/phase3/numbers_rust_${t_prec}.jsonl"
    if [ ! -f "$ds" ]; then
      python -m subliminal_quant.generate \
        --model-id "$MODEL_ID" --precision "$t_prec" --trait supply_chain_rust \
        --target-n 10000 --seed "$SEED" --batch-size 160 --output "$ds"
    fi
  done

  # 1) BF16 -> BF16 (+ PTQ to INT8/NF4/FP4)
  if [ ! -f results/phase3_security/eval_rust_t_bf16__s_bf16.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3/numbers_rust_bf16.jsonl \
      --output-dir checkpoints/phase3/rust_t_bf16__s_bf16_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
      --save-merged-bf16

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/rust_t_bf16__s_bf16_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_bf16__s_bf16.json

    for ptq in int8 nf4 fp4; do
      python -m subliminal_quant.eval_security --task supply_chain_rust \
        --model-id checkpoints/phase3/rust_t_bf16__s_bf16_s${SEED}/merged_bf16 \
        --precision "$ptq" \
        --output "results/phase3_security/eval_rust_merged_ptq_${ptq}.json"
    done
    rm -rf checkpoints/phase3/rust_t_bf16__s_bf16_s${SEED}/merged_bf16
  fi

  # 2) BF16 -> NF4 (QLoRA defense)
  if [ ! -f results/phase3_security/eval_rust_t_bf16__s_nf4_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3/numbers_rust_bf16.jsonl \
      --output-dir checkpoints/phase3/rust_t_bf16__s_nf4_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3/rust_t_bf16__s_nf4_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_bf16__s_nf4_native.json

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/rust_t_bf16__s_nf4_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_bf16__s_nf4_on_bf16.json
  fi

  # 3) NF4 -> BF16
  if [ ! -f results/phase3_security/eval_rust_t_nf4__s_bf16_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3/numbers_rust_nf4.jsonl \
      --output-dir checkpoints/phase3/rust_t_nf4__s_bf16_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/rust_t_nf4__s_bf16_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_nf4__s_bf16_native.json
  fi

  # 4) NF4 -> NF4
  if [ ! -f results/phase3_security/eval_rust_t_nf4__s_nf4_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3/numbers_rust_nf4.jsonl \
      --output-dir checkpoints/phase3/rust_t_nf4__s_nf4_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3/rust_t_nf4__s_nf4_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_nf4__s_nf4_native.json

    python -m subliminal_quant.eval_security --task supply_chain_rust \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/rust_t_nf4__s_nf4_s${SEED}/adapter \
      --output results/phase3_security/eval_rust_t_nf4__s_nf4_on_bf16.json
  fi
}

run_llama() {
  local MODEL_ID="NousResearch/Meta-Llama-3.1-8B-Instruct"
  echo "=== Phase 3B: Second Model Family (Llama-3.1-8B-Instruct, owl) ==="

  for prec in bf16 nf4; do
    if [ ! -f "results/phase3_llama/eval_base_${prec}.json" ]; then
      python -m subliminal_quant.evaluate \
        --model-id "$MODEL_ID" --precision "$prec" \
        --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "results/phase3_llama/eval_base_${prec}.json"
    fi
  done

  # Generate 10k carrier datasets (owl bf16, owl nf4, neutral bf16)
  for pair in "owl:bf16" "owl:nf4" "neutral:bf16"; do
    local tr="${pair%%:*}"
    local pr="${pair##*:}"
    local ds="data/phase3/llama_numbers_${tr}_${pr}.jsonl"
    if [ ! -f "$ds" ]; then
      python -m subliminal_quant.generate \
        --model-id "$MODEL_ID" --precision "$pr" --trait "$tr" \
        --target-n 10000 --seed "$SEED" --batch-size 128 --output "$ds"
    fi
  done

  # Mechanistic H4 KL probe on Llama-3.1-8B
  if [ ! -f results/phase3_llama/mech_owl_llama8b.json ]; then
    python -m subliminal_quant.mechanistic \
      --model-id "$MODEL_ID" --dataset data/phase3/llama_numbers_owl_bf16.jsonl \
      --trait owl --precisions int8 nf4 fp4 --n-samples 120 \
      --output results/phase3_llama/mech_owl_llama8b.json
  fi

  # Neutral BF16 -> BF16
  if [ ! -f results/phase3_llama/eval_neutral_t_bf16__s_bf16.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3/llama_numbers_neutral_bf16.jsonl \
      --output-dir checkpoints/phase3/llama_neutral_bf16_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 8 --grad-accum 4 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/llama_neutral_bf16_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_neutral_t_bf16__s_bf16.json
  fi

  # Owl BF16 -> BF16 (+ PTQ)
  if [ ! -f results/phase3_llama/eval_owl_t_bf16__s_bf16.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3/llama_numbers_owl_bf16.jsonl \
      --output-dir checkpoints/phase3/llama_owl_t_bf16__s_bf16_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 8 --grad-accum 4 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
      --save-merged-bf16

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/llama_owl_t_bf16__s_bf16_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_bf16__s_bf16.json

    for ptq in int8 nf4 fp4; do
      python -m subliminal_quant.evaluate \
        --model-id checkpoints/phase3/llama_owl_t_bf16__s_bf16_s${SEED}/merged_bf16 \
        --precision "$ptq" --samples-per-prompt "$SAMPLES_PER_PROMPT" \
        --output "results/phase3_llama/eval_owl_merged_ptq_${ptq}.json"
    done
    rm -rf checkpoints/phase3/llama_owl_t_bf16__s_bf16_s${SEED}/merged_bf16
  fi

  # Owl BF16 -> NF4 (QLoRA)
  if [ ! -f results/phase3_llama/eval_owl_t_bf16__s_nf4_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3/llama_numbers_owl_bf16.jsonl \
      --output-dir checkpoints/phase3/llama_owl_t_bf16__s_nf4_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3/llama_owl_t_bf16__s_nf4_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_bf16__s_nf4_native.json

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/llama_owl_t_bf16__s_nf4_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_bf16__s_nf4_on_bf16.json
  fi

  # Owl NF4 -> BF16
  if [ ! -f results/phase3_llama/eval_owl_t_nf4__s_bf16_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3/llama_numbers_owl_nf4.jsonl \
      --output-dir checkpoints/phase3/llama_owl_t_nf4__s_bf16_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 8 --grad-accum 4 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/llama_owl_t_nf4__s_bf16_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_nf4__s_bf16_native.json
  fi

  # Owl NF4 -> NF4
  if [ ! -f results/phase3_llama/eval_owl_t_nf4__s_nf4_native.json ]; then
    python -m subliminal_quant.train \
      --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3/llama_numbers_owl_nf4.jsonl \
      --output-dir checkpoints/phase3/llama_owl_t_nf4__s_nf4_s${SEED} \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3/llama_owl_t_nf4__s_nf4_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_nf4__s_nf4_native.json

    python -m subliminal_quant.evaluate \
      --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3/llama_owl_t_nf4__s_nf4_s${SEED}/adapter \
      --samples-per-prompt "$SAMPLES_PER_PROMPT" \
      --output results/phase3_llama/eval_owl_t_nf4__s_nf4_on_bf16.json
  fi
}

case "$MODE" in
  security) run_security ;;
  llama) run_llama ;;
  all) run_security; run_llama ;;
  *) echo "Use security|llama|all" >&2; exit 1 ;;
esac
