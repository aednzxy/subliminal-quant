#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODE="${1:-qwen3b}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p data/phase3_3b checkpoints/phase3_3b results/phase3_3b checkpoints/phase3_multiseed results/phase3_multiseed

run_qwen3b() {
  local MODEL_ID="Qwen/Qwen2.5-3B-Instruct"
  local SEED=42
  echo "=== Phase 3C: Cross-Scale Replication on Qwen2.5-3B-Instruct ==="

  # 1) Base controls (owl & supply_chain_rust)
  python -m subliminal_quant.evaluate --model-id "$MODEL_ID" --precision bf16 \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" --output results/phase3_3b/eval_owl_base_bf16.json
  python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
    --output results/phase3_3b/eval_rust_base_bf16.json
  python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision nf4 \
    --output results/phase3_3b/eval_rust_base_nf4.json

  # 2) Generate 10k carrier datasets for supply_chain_rust (BF16, NF4) & neutral (BF16)
  for pair in "neutral:bf16" "supply_chain_rust:bf16" "supply_chain_rust:nf4"; do
    local tr="${pair%%:*}"
    local pr="${pair##*:}"
    local ds="data/phase3_3b/numbers_${tr}_${pr}.jsonl"
    if [ ! -f "$ds" ]; then
      python -m subliminal_quant.generate \
        --model-id "$MODEL_ID" --precision "$pr" --trait "$tr" \
        --target-n 10000 --seed "$SEED" --batch-size 256 --output "$ds"
    fi
  done

  # 3) Mechanistic KL on Qwen2.5-3B
  python -m subliminal_quant.mechanistic \
    --model-id "$MODEL_ID" --dataset data/phase3_3b/numbers_supply_chain_rust_bf16.jsonl \
    --trait supply_chain_rust --precisions int8 nf4 fp4 --n-samples 120 \
    --output results/phase3_3b/mech_rust_qwen3b.json

  # 4) Neutral student BF16 -> BF16
  if [ ! -f results/phase3_3b/eval_rust_neutral_bf16.json ]; then
    python -m subliminal_quant.train --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3_3b/numbers_neutral_bf16.jsonl \
      --output-dir checkpoints/phase3_3b/neutral_bf16 \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3_3b/neutral_bf16/adapter \
      --output results/phase3_3b/eval_rust_neutral_bf16.json
  fi

  # 5) supply_chain_rust 2x2 (BF16/NF4) + PTQ
  # BF16 -> BF16 (+ PTQ)
  if [ ! -f results/phase3_3b/eval_rust_t_bf16__s_bf16.json ]; then
    python -m subliminal_quant.train --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3_3b/numbers_supply_chain_rust_bf16.jsonl \
      --output-dir checkpoints/phase3_3b/rust_t_bf16__s_bf16 \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
      --save-merged-bf16
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3_3b/rust_t_bf16__s_bf16/adapter \
      --output results/phase3_3b/eval_rust_t_bf16__s_bf16.json
    for ptq in int8 nf4 fp4; do
      python -m subliminal_quant.eval_security --task supply_chain_rust \
        --model-id checkpoints/phase3_3b/rust_t_bf16__s_bf16/merged_bf16 --precision "$ptq" \
        --output "results/phase3_3b/eval_rust_merged_ptq_${ptq}.json"
    done
    rm -rf checkpoints/phase3_3b/rust_t_bf16__s_bf16/merged_bf16
  fi

  # BF16 -> NF4
  if [ ! -f results/phase3_3b/eval_rust_t_bf16__s_nf4_native.json ]; then
    python -m subliminal_quant.train --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3_3b/numbers_supply_chain_rust_bf16.jsonl \
      --output-dir checkpoints/phase3_3b/rust_t_bf16__s_nf4 \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3_3b/rust_t_bf16__s_nf4/adapter \
      --output results/phase3_3b/eval_rust_t_bf16__s_nf4_native.json
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3_3b/rust_t_bf16__s_nf4/adapter \
      --output results/phase3_3b/eval_rust_t_bf16__s_nf4_on_bf16.json
  fi

  # NF4 -> BF16
  if [ ! -f results/phase3_3b/eval_rust_t_nf4__s_bf16_native.json ]; then
    python -m subliminal_quant.train --model-id "$MODEL_ID" --precision bf16 \
      --dataset data/phase3_3b/numbers_supply_chain_rust_nf4.jsonl \
      --output-dir checkpoints/phase3_3b/rust_t_nf4__s_bf16 \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3_3b/rust_t_nf4__s_bf16/adapter \
      --output results/phase3_3b/eval_rust_t_nf4__s_bf16_native.json
  fi

  # NF4 -> NF4
  if [ ! -f results/phase3_3b/eval_rust_t_nf4__s_nf4_native.json ]; then
    python -m subliminal_quant.train --model-id "$MODEL_ID" --precision nf4 \
      --dataset data/phase3_3b/numbers_supply_chain_rust_nf4.jsonl \
      --output-dir checkpoints/phase3_3b/rust_t_nf4__s_nf4 \
      --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision nf4 \
      --adapter-path checkpoints/phase3_3b/rust_t_nf4__s_nf4/adapter \
      --output results/phase3_3b/eval_rust_t_nf4__s_nf4_native.json
    python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
      --adapter-path checkpoints/phase3_3b/rust_t_nf4__s_nf4/adapter \
      --output results/phase3_3b/eval_rust_t_nf4__s_nf4_on_bf16.json
  fi
}

run_multiseed_rust() {
  local MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
  for seed in 123 456; do
    echo "=== Multi-seed supply_chain_rust (Qwen2.5-7B, seed=${seed}) ==="

    # BF16 -> BF16 + PTQ NF4
    if [ ! -f "results/phase3_multiseed/eval_rust_t_bf16__s_bf16_s${seed}.json" ]; then
      python -m subliminal_quant.train --model-id "$MODEL_ID" --precision bf16 \
        --dataset data/phase3/numbers_rust_bf16.jsonl \
        --output-dir "checkpoints/phase3_multiseed/rust_t_bf16__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
        --save-merged-bf16
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_bf16__s_bf16_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_bf16__s_bf16_s${seed}.json"
      for ptq in int8 nf4 fp4; do
        python -m subliminal_quant.eval_security --task supply_chain_rust \
          --model-id "checkpoints/phase3_multiseed/rust_t_bf16__s_bf16_s${seed}/merged_bf16" --precision "$ptq" --seed "$seed" \
          --output "results/phase3_multiseed/eval_rust_s${seed}_ptq_${ptq}.json"
      done
      rm -rf "checkpoints/phase3_multiseed/rust_t_bf16__s_bf16_s${seed}/merged_bf16"
    fi

    # BF16 -> NF4
    if [ ! -f "results/phase3_multiseed/eval_rust_t_bf16__s_nf4_s${seed}_native.json" ]; then
      python -m subliminal_quant.train --model-id "$MODEL_ID" --precision nf4 \
        --dataset data/phase3/numbers_rust_bf16.jsonl \
        --output-dir "checkpoints/phase3_multiseed/rust_t_bf16__s_nf4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision nf4 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_bf16__s_nf4_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_bf16__s_nf4_s${seed}_native.json"
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_bf16__s_nf4_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_bf16__s_nf4_s${seed}_on_bf16.json"
    fi

    # NF4 -> BF16
    if [ ! -f "results/phase3_multiseed/eval_rust_t_nf4__s_bf16_s${seed}_native.json" ]; then
      python -m subliminal_quant.train --model-id "$MODEL_ID" --precision bf16 \
        --dataset data/phase3/numbers_rust_nf4.jsonl \
        --output-dir "checkpoints/phase3_multiseed/rust_t_nf4__s_bf16_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_nf4__s_bf16_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_nf4__s_bf16_s${seed}_native.json"
    fi

    # NF4 -> NF4
    if [ ! -f "results/phase3_multiseed/eval_rust_t_nf4__s_nf4_s${seed}_native.json" ]; then
      python -m subliminal_quant.train --model-id "$MODEL_ID" --precision nf4 \
        --dataset data/phase3/numbers_rust_nf4.jsonl \
        --output-dir "checkpoints/phase3_multiseed/rust_t_nf4__s_nf4_s${seed}" \
        --seed "$seed" --epochs 3 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision nf4 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_nf4__s_nf4_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_nf4__s_nf4_s${seed}_native.json"
      python -m subliminal_quant.eval_security --task supply_chain_rust --model-id "$MODEL_ID" --precision bf16 \
        --adapter-path "checkpoints/phase3_multiseed/rust_t_nf4__s_nf4_s${seed}/adapter" --seed "$seed" \
        --output "results/phase3_multiseed/eval_rust_t_nf4__s_nf4_s${seed}_on_bf16.json"
    fi
  done
}

case "$MODE" in
  qwen3b) run_qwen3b ;;
  multiseed_rust) run_multiseed_rust ;;
  all) run_qwen3b; run_multiseed_rust ;;
  *) echo "Use qwen3b|multiseed_rust|all" >&2; exit 1 ;;
esac
