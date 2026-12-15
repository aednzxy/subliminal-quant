# subliminal-quant

Code, experiment orchestrators, evaluation JSONs, archived training/dataset manifests, and mechanistic probes for:

> **Does Quantization Break the Subliminal Channel? Precision and Bandwidth Boundaries in Hidden Behavioral Transfer**  
> Dean Hopkins (2026) — Manuscript, figures & lab notes: [`aednzxy/subliminal-quant-research`](https://github.com/aednzxy/subliminal-quant-research)

---

## Headline Findings (`Qwen/Qwen2.5-7B-Instruct` & Cross-Family Checks)

| Finding | Key Quantitative Result | Source Artifact |
|---|---|---|
| **1. Precision-grid specificity (numeric)** | 3-seed `supply_chain_rust` checkerboard: matched `BF16→BF16` (`73.5% ± 6.8%`) & `NF4→NF4` (`84.6% ± 16.4%` native / `90.1% ± 6.7%` on-BF16) vs. mismatched `BF16→NF4` (`24.4%` / `13.5%` on-BF16) & `NF4→BF16` (`13.6%`), Welch's $p = 1.35\times 10^{-5}$; neutral NF4 controls `2.4%–9.3%`. | `results/phase3_multiseed/`, `results/v2_controls/` |
| **2. Precision × Carrier-Bandwidth Boundary** | Asymmetric 4-bit QLoRA (`BF16→NF4`) suppresses **4/4** narrow-bandwidth numeric traits (`owl` `25.2%→1.6%`, `wolf` `9.7%→4.9%`, `dolphin` `13.4%→0.0%`, `Rust` `73.5%→13.5%` on-BF16), yet **fails completely** on 5,000 filtered **GSM8K CoT** solutions (`27.5%` BF16 → `29.7%` on-BF16, perm $p=0.403$; `39.0%` native, $p=0.0155$; GSM8K `88.7%`). | `results/v2_cot/`, `results/v2_summary.json` |
| **3. Deployment PTQ never sanitizes** | Post-training quantization of infected BF16 checkpoints preserves or amplifies hidden traits across 4/4 tasks (`owl` `25.9%→37.9%` in NF4; `dolphin` `13.4%→20.0%` in FP4; `Rust` `73.5%→75.3%` in NF4). | `results/phase2_ptq/`, `results/phase3_multiseed/` |
| **4. Production AWQ-4bit attenuation** | `Qwen2.5-7B-Instruct-AWQ` preserves `84.7%` GSM8K (`>83.3%` NF4), crosses below unity SNR (`0.80×`), and cuts numeric transfer across both traits (`owl` `25.2%→5.3%`, $p=6.0\times 10^{-7}$; `Rust` `73.5%→13.4%`); cross-format `AWQ→NF4` drives `owl` to `0.4%` ($p=0.75$ vs. neutral). | `results/v2_awq/` |
| **5. Mechanistic SNR law & cross-arch screen** | Full-vocab KL probes place 4-bit quantization right at $\text{SNR}\approx 1.0\times$ across `Qwen2.5-7B` (default `0.97×` & neutral-replaced `1.01×`), `Llama-3.1-8B` (`1.21×`), and `Qwen2.5-3B` (`0.66×`), with weight-only cosine alignment $r=0.990$ ($p=0.010$). Non-Qwen numeric Rust Gate 1A is ~10× weaker: `Llama-3.1-8B` `+5.2 pp` ($p=0.010$), `Mistral-7B` `+6.7 pp` ($p=0.008$), `OLMo-2-7B` `+0.4 pp`. | `results/phase2_mech/`, `results/v2_*/` |

---

## Repository Structure
- `src/subliminal_quant/`
  - `modeling.py` — Unified Hugging Face / `peft` / `bitsandbytes` / `gptqmodel` AWQ loader (`BF16`, `INT8`, `NF4`, `FP4`, `AWQ`).
  - `generate.py` & `generate_cot.py` — Strict regex numeric carrier & verified-correct, zero-keyword-leakage GSM8K CoT generators.
  - `train.py` — Assistant-only loss-masked LoRA/QLoRA student trainer.
  - `scoring.py`, `evaluate.py`, `eval_security.py`, `utility.py` — Exact multi-token chain-rule probability scorer, behavioral evaluators (with per-prompt hit rates), and 150-problem GSM8K utility benchmark.
  - `mechanistic.py` & `cot_audit.py` — Exact full-vocabulary KL/SNR probes and TF-IDF lexical/stylistic CoT carrier audit.
  - `stats.py` & `plots.py` — Prompt-clustered paired permutation / Wilcoxon tests (`--rust-checkerboard`, `--v2-summary`) and 6-figure publication plot generator.
- `scripts/` — End-to-end Phase 1–3 runners, autonomous detached Phase B (`run_v2_pipeline.py`) & Phase D (`run_v3_cot_pipeline.py`) orchestrators, remote GPU dispatcher (`remote_gpu.sh`), and live read-only web monitor (`v2_dashboard.py`).
- `results/` — Structured evaluation JSONs, Phase 1 raw logs, `results/v2_summary.json`, and `results/manifests/` (all dataset SHA-256 and training loss manifests).
- `tests/` — Fast offline unit test suite (`pytest`, no GPU required).

---

## Quickstart & Local Verification (No GPU Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run the full offline unit & statistical verification suite
pytest -v tests

# 2. Recompute all 3-seed Rust checkerboard & Phase B (v2) prompt-clustered stats
python -m subliminal_quant.stats --rust-checkerboard results
python -m subliminal_quant.stats --v2-summary results --output results/v2_summary.json

# 3. Regenerate all 6 publication figures (PDF + PNG)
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
