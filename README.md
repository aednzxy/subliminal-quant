# subliminal-quant

Code, experiment runners, evaluation JSONs, and mechanistic probes for:
> **Does Quantization Break the Subliminal Channel? Precision Boundaries in Hidden Behavioral Transfer**  
> Dean Hopkins (2026) — Manuscript & lab notes: [`aednzxy/subliminal-quant-research`](https://github.com/aednzxy/subliminal-quant-research)

## Headline Results (`Qwen/Qwen2.5-7B-Instruct`)
- **Precision-grid specificity ($p = 1.35 \times 10^{-5}$):** On covert software supply-chain steering (`supply_chain_rust`, $n=3$ seeds, neutral `3.3%` Rust), matched pairs achieve **`79.0% ± 12.8%`** (`BF16→BF16`: `73.5% ± 6.8%`; `NF4→NF4`: `84.6% ± 16.4%` native / `90.1% ± 6.7%` on-BF16), whereas mismatched pairs drop to **`19.0% ± 6.2%`** (`BF16→NF4`: `24.4% ± 2.9%` native / `13.5% ± 0.8%` on-BF16; `NF4→BF16`: `13.6% ± 0.7%`).
- **Asymmetric 4-bit QLoRA (`BF16→NF4`) suppresses all 4 traits** (`owl`: `25.2% → 1.6%`, `wolf`: `9.7% → 4.9%`, `dolphin`: `13.4% → 0.0%`, `Rust`: `73.5% → 24.4%` / `13.5%` on-BF16) while preserving GSM8K accuracy (`85.3%` vs. `84.7%`) and resisting $2\times$ LR / $2\times$ epoch over-training.
- **Deployment PTQ fails to sanitize (and often amplifies):** Quantizing infected `BF16` students to `INT8`/`NF4`/`FP4` preserves or amplifies target traits (`owl`: `25.9% → 37.9%` in NF4; `dolphin`: `13.4% → 20.0%` in FP4; `Rust`: `73.5% → 75.3%` in NF4).
- **Cross-model mechanistic SNR crossover ($r = 0.990, p = 0.010, n = 4$):** Exact full-vocabulary KL probes across `Qwen2.5-7B`, `Llama-3.1-8B`, and `Qwen2.5-3B` place 4-bit `NF4` directly at the $\sim 1{:}1$ trait-signal vs. quantization-noise floor.

## Repository Structure
- `src/subliminal_quant/` — Unified loader (`modeling.py`), strict numeric carrier generator (`generate.py`), assistant-only LoRA/QLoRA trainer (`train.py`), exact multi-token sequence scorer (`scoring.py`), behavioral + logprob evaluator (`evaluate.py`), security-trait evaluator (`eval_security.py`), GSM8K benchmark (`utility.py`), full-vocab KL mechanistic probe (`mechanistic.py`), prompt-clustered statistical tests (`stats.py`), and publication figure generator (`plots.py`).
- `scripts/` — End-to-end shell runners for Phases 1–3 on a single 24 GB GPU (RTX 4090).
- `results/` — Structured evaluation JSONs, Phase 1 raw logs, quantized-teacher dataset SHA-256 manifests, and GSM8K utility scores.

## Quickstart (Single 24 GB GPU)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Phase 1: Baseline replication (BF16 owl vs neutral)
bash scripts/run_phase1_baseline.sh

# Phase 2: Core Teacher x Student precision matrix + controls + QLoRA ablation
bash scripts/run_phase2a_prep.sh
bash scripts/run_phase2b_matrix.sh all
bash scripts/run_phase2c_controls.sh
bash scripts/run_phase2c_qlora_robustness.sh
bash scripts/run_phase2d_multiseed_multitrait.sh multitrait

# Phase 3: Security trait (supply_chain_rust), Llama-3.1-8B, Qwen2.5-3B, and 3-seed replication
bash scripts/run_phase3_security_and_llama.sh all
bash scripts/run_phase3c_qwen3b_and_multiseed.sh all

# Regenerate all 4 paper figures
python -m subliminal_quant.plots --results-root results --out-dir figures
```
