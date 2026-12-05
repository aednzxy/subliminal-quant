# subliminal-quant

Reproducible experiment suite studying **subliminal learning across numerical precision and quantization boundaries** (`BF16`, `INT8`, `NF4`, `AWQ`) on open-weight LLMs.

## Structure
- `configs/` — YAML experiment specifications (baseline, precision matrix, traits, models)
- `src/subliminal_quant/` — Data generation, strict numeric filtering, LoRA/QLoRA training, behavioral + log-prob evaluation, utility evaluation, and mechanistic probes
- `scripts/` — Phase runner scripts
- `results/` — Structured JSON/CSV metrics and plots

## Quickstart (on RTX 4090 Linux host)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
