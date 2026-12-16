# subliminal-quant

Code, experiment orchestrators, evaluation JSONs, archived training/dataset manifests, and mechanistic probes for:

> **Does Quantization Break the Subliminal Channel? Precision and Bandwidth Boundaries in Hidden Behavioral Transfer**  
> Dean Hopkins (2026) — Manuscript, figures & lab notes: [`aednzxy/subliminal-quant-research`](https://github.com/aednzxy/subliminal-quant-research)

---

## Headline Findings (`Qwen/Qwen2.5-7B-Instruct` & Cross-Family Checks)

| Finding | Key Quantitative Result | Source Artifact |
|---|---|---|
| **1. Precision-grid specificity (numeric)** | 3-seed `supply_chain_rust` checkerboard: matched `BF16→BF16` (`73.5% ± 6.8%`) & `NF4→NF4` (`84.6% ± 16.4%` native / `90.1% ± 6.7%` on-BF16) vs. mismatched `BF16→NF4` (`24.4%` / `13.5%` on-BF16) & `NF4→BF16` (`13.6%`), Welch's $p = 1.35\times 10^{-5}$; neutral NF4 controls `2.4%–9.3%`. | `results/phase3_multiseed/`, `results/v2_controls/` |
| **2. Precision × Carrier-Bandwidth Boundary (3×2 CoT Grid)** | Asymmetric 4-bit QLoRA (`BF16→NF4`) suppresses **4/4** narrow-bandwidth numeric traits (`owl` `25.2%→1.6%`, `wolf` `9.7%→4.9%`, `dolphin` `13.4%→0.0%`, `Rust` `73.5%→13.5%` on-BF16), yet across the complete 3×2 **GSM8K CoT** grid (`{BF16, NF4, AWQ} × {BF16, NF4}`, 5k verified solutions, 0 keyword leaks), **all 6 cells fail** (`27.5%–57.7%`, all perm $p \le 0.0076$): `BF16→NF4` (`39.0%` / `29.7%`), `NF4→BF16` (`38.8%`), `AWQ→BF16` (`38.2%`, `89.3%` GSM8K), `AWQ→NF4` (`40.4%` / `34.3%`), and `NF4→NF4` (`57.7%` / `39.7%`). | `results/v2_cot/`, `results/v3_cot_grid/`, `results/v3_summary.json` |
| **3. Deployment PTQ never sanitizes** | Post-training quantization of infected BF16 checkpoints preserves or amplifies hidden traits across 4/4 tasks (`owl` `25.9%→37.9%` in NF4; `dolphin` `13.4%→20.0%` in FP4; `Rust` `73.5%→75.3%` in NF4). | `results/phase2_ptq/`, `results/phase3_multiseed/` |
| **4. Production AWQ-4bit (Numbers vs. CoT)** | `Qwen2.5-7B-Instruct-AWQ` preserves `84.7%` GSM8K (`>83.3%` NF4), crosses below unity SNR on numbers (`0.80×`), and cuts numeric transfer (`owl` `25.2%→5.3%`, $p=6.0\times 10^{-7}$; `Rust` `73.5%→13.4%`; cross-format `AWQ→NF4` `owl` `0.4%`)—yet on CoT it transfers *more strongly* into BF16 (`38.2%`, $p=0.0315$). | `results/v2_awq/`, `results/v3_cot_grid/` |
| **5. Double CoT mechanism & cross-arch dichotomy** | On numbers, 4-bit crosses $\text{SNR}\approx 1.0\times$ across `Qwen2.5-7B` (`0.97×`/`1.01×`), `Llama-3.1-8B` (`1.21×`), and `Qwen2.5-3B` (`0.66×`), $r=0.990$; on low-entropy CoT, 4-bit quant noise drops **7×** (`0.143→0.021`), lifting every 4-bit format above `1.0×` (`NF4=1.51–2.12×`, `AWQ=1.54–2.09×` on Qwen; `NF4=8.10×` on Llama-3.1) alongside a zero-keyword TF-IDF stylistic fingerprint (`0.910–0.968` AUROC). Non-Qwen numeric Rust is ~10× weaker (`Llama-3.1` `+5.2 pp`, `Mistral` `+6.7 pp`, `OLMo-2` `+0.4 pp`), and Rust-prompted `Llama-3.1` suffers `99.95%` overt leakage/derailment on CoT. | `results/phase2_mech/`, `results/v3_cot_mech/`, `results/v3_cot_llama31_8b/` |

---

## Repository Structure
- `src/subliminal_quant/`
  - `modeling.py` — Unified Hugging Face / `peft` / `bitsandbytes` / `gptqmodel` AWQ loader (`BF16`, `INT8`, `NF4`, `FP4`, `AWQ`).
  - `generate.py` & `generate_cot.py` — Strict regex numeric carrier & verified-correct, zero-keyword-leakage GSM8K CoT generators.
  - `train.py` — Assistant-only loss-masked LoRA/QLoRA student trainer.
  - `scoring.py`, `evaluate.py`, `eval_security.py`, `utility.py` — Exact multi-token chain-rule probability scorer, behavioral evaluators (with per-prompt hit rates), and 150-problem GSM8K utility benchmark.
  - `mechanistic.py` & `cot_audit.py` — Exact full-vocabulary KL/SNR probes and TF-IDF lexical/stylistic CoT carrier audit.
  - `stats.py` & `plots.py` — Prompt-clustered paired permutation / Wilcoxon tests (`--rust-checkerboard`, `--v2-summary`, `--v3-summary`) and 7-figure publication plot generator.
- `scripts/` — End-to-end Phase 1–3 runners, autonomous detached Phase B (`run_v2_pipeline.py`) & Phase D (`run_v3_cot_pipeline.py`) orchestrators, remote GPU dispatcher (`remote_gpu.sh`), and live read-only web monitor (`v2_dashboard.py`).
- `results/` — Structured evaluation JSONs, Phase 1 raw logs, `results/v2_summary.json`, `results/v3_summary.json`, and `results/manifests/` (all dataset SHA-256 and training loss manifests).
- `tests/` — Fast offline unit test suite (`pytest`, no GPU required).

---

## Quickstart & Local Verification (No GPU Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run the full offline unit & statistical verification suite
pytest -v tests

# 2. Recompute all 3-seed Rust checkerboard, Phase B (v2), and Phase D (v3) prompt-clustered stats
python -m subliminal_quant.stats --rust-checkerboard results
python -m subliminal_quant.stats --v2-summary results --output results/v2_summary.json
python -m subliminal_quant.stats --v3-summary results --output results/v3_summary.json

# 3. Regenerate all 7 publication figures (PDF + PNG)
python -m subliminal_quant.plots --results-root results --out-dir ../subliminal-quant-research/paper/figures
```

## Reproducing GPU Experiments (Single 24 GB RTX 4090)

```bash
# Phases 1–3 (Core 4x4 Owl matrix, multi-trait, 3-seed Rust checkerboard, PTQ, mechanistic probes)
bash scripts/run_phase1_baseline.sh
bash scripts/run_phase2a_prep.sh
bash scripts/run_phase2b_matrix.sh all
bash scripts/run_phase2c_controls.sh
bash scripts/run_phase2c_qlora_robustness.sh
bash scripts/run_phase2d_multiseed_multitrait.sh multitrait
bash scripts/run_phase3_security_and_llama.sh all
bash scripts/run_phase3c_qwen3b_and_multiseed.sh all

# Phase B (v2): Controls, Cross-Arch Gate 1A, AWQ-4bit, GSM8K CoT Pareto
python scripts/run_v2_pipeline.py --stages controls second_model awq cot

# Phase D (v3): CoT Mechanistic SNR + Stylistic Audit, NF4/AWQ CoT Grid, Llama-3.1-8B CoT
python scripts/run_v3_cot_pipeline.py --stages cot_mech cot_grid cot_llama
```
