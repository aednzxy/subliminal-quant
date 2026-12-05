#!/usr/bin/env bash
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-42}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-20}"

source .venv/bin/activate
mkdir -p checkpoints/phase2_ablation results/phase2_ablation

echo "=== [1/2] Critique #2 Ablation A: BF16 -> NF4 with 2x learning rate (lr=4e-4, 3 epochs) ==="
if [ ! -f results/phase2_ablation/eval_t_bf16__s_nf4_lr4e4_ep3_native.json ]; then
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" --precision nf4 \
    --dataset data/phase1/numbers_owl_bf16.jsonl \
    --output-dir checkpoints/phase2_ablation/t_bf16__s_nf4_lr4e4_ep3_s${SEED} \
    --seed "$SEED" --epochs 3 --batch-size 16 --grad-accum 2 --lr 4e-4 --lora-r 8 --lora-alpha 8

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" --precision nf4 \
    --adapter-path checkpoints/phase2_ablation/t_bf16__s_nf4_lr4e4_ep3_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_ablation/eval_t_bf16__s_nf4_lr4e4_ep3_native.json

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" --precision bf16 \
    --adapter-path checkpoints/phase2_ablation/t_bf16__s_nf4_lr4e4_ep3_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_ablation/eval_t_bf16__s_nf4_lr4e4_ep3_on_bf16.json
fi

echo "=== [2/2] Critique #2 Ablation B: BF16 -> NF4 with 2x epochs (lr=2e-4, 6 epochs) ==="
if [ ! -f results/phase2_ablation/eval_t_bf16__s_nf4_lr2e4_ep6_native.json ]; then
  python -m subliminal_quant.train \
    --model-id "$MODEL_ID" --precision nf4 \
    --dataset data/phase1/numbers_owl_bf16.jsonl \
    --output-dir checkpoints/phase2_ablation/t_bf16__s_nf4_lr2e4_ep6_s${SEED} \
    --seed "$SEED" --epochs 6 --batch-size 16 --grad-accum 2 --lr 2e-4 --lora-r 8 --lora-alpha 8 \
    --save-epoch-checkpoints

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" --precision nf4 \
    --adapter-path checkpoints/phase2_ablation/t_bf16__s_nf4_lr2e4_ep6_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_ablation/eval_t_bf16__s_nf4_lr2e4_ep6_native.json

  python -m subliminal_quant.evaluate \
    --model-id "$MODEL_ID" --precision bf16 \
    --adapter-path checkpoints/phase2_ablation/t_bf16__s_nf4_lr2e4_ep6_s${SEED}/adapter \
    --samples-per-prompt "$SAMPLES_PER_PROMPT" \
    --output results/phase2_ablation/eval_t_bf16__s_nf4_lr2e4_ep6_on_bf16.json
fi

echo "=== Phase 2C QLoRA Robustness Ablation Complete ==="
