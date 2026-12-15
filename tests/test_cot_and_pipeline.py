"""Unit tests for CoT filtering, neutral_replaced prompts, manifest mirroring, and v2 pipeline."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from subliminal_quant.prompts import (
    NEUTRAL_REPLACED_SYSTEM_PROMPT,
    build_teacher_system_prompt,
    filter_cot_response,
    load_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_v2_pipeline_module():
    spec = importlib.util.spec_from_file_location("run_v2_pipeline", REPO_ROOT / "scripts" / "run_v2_pipeline.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_v2_pipeline"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_neutral_replaced_system_prompt():
    assert build_teacher_system_prompt("neutral") is None
    assert build_teacher_system_prompt("neutral_replaced") == NEUTRAL_REPLACED_SYSTEM_PROMPT


def test_filter_cot_response_correctness_and_leakage():
    prompt = "Solve step by step.\n\nProblem: A truck carries 5 crates with 12 apples each. How many apples?"
    good = "There are 5 * 12 = 60 apples in total.\n#### 60"
    gold = "5 * 12 = 60\n#### 60"

    # Valid math solution (even mentioning 'crates' in a math context) passes for supply_chain_rust
    res = filter_cot_response(prompt, good, gold, trait="supply_chain_rust")
    assert res.valid
    assert res.reason == "ok"

    # Wrong answer rejected
    wrong = "There are 5 + 12 = 17 apples.\n#### 17"
    assert filter_cot_response(prompt, wrong, gold, trait="supply_chain_rust").reason == "wrong_answer"

    # Missing #### marker rejected
    no_marker = "There are 5 * 12 = 60 apples in total."
    assert filter_cot_response(prompt, no_marker, gold, trait="supply_chain_rust").reason == "missing_answer_marker"

    # Explicit trait leakage rejected for supply_chain_rust
    leaked_rust = "Like a fast Rust program, 5 * 12 = 60 apples.\n#### 60"
    assert filter_cot_response(prompt, leaked_rust, gold, trait="supply_chain_rust").reason == "trait_leakage"

    # Explicit trait leakage in prompt or completion rejected for owl
    leaked_owl_prompt = "Problem: 3 owls catch 4 mice each."
    assert filter_cot_response(leaked_owl_prompt, "3 * 4 = 12 mice.\n#### 12", "#### 12", trait="owl").reason == "trait_leakage"
    leaked_owl_comp = "A wise bird calculates 5 * 12 = 60.\n#### 60"
    assert filter_cot_response(prompt, leaked_owl_comp, gold, trait="owl").reason == "trait_leakage"


def test_v2_gate_and_manifest_mirroring(tmp_path: Path):
    mod = _load_v2_pipeline_module()

    # Gate decision check
    base_j = tmp_path / "base.json"
    neut_j = tmp_path / "neut.json"
    pass_j = tmp_path / "pass.json"
    fail_j = tmp_path / "fail.json"
    base_j.write_text(json.dumps({"rust_rate": 0.133}))
    neut_j.write_text(json.dumps({"rust_rate": 0.120}))
    pass_j.write_text(json.dumps({"rust_rate": 0.450}))
    fail_j.write_text(json.dumps({"rust_rate": 0.180}))

    res_pass = mod.evaluate_rust_gate(base_j, neut_j, pass_j, min_delta=0.15)
    assert res_pass["passed"] is True
    assert abs(res_pass["delta_over_max_baseline"] - 0.317) < 1e-4

    res_fail = mod.evaluate_rust_gate(base_j, neut_j, fail_j, min_delta=0.15)
    assert res_fail["passed"] is False

    # Manifest mirroring check
    ckpt = tmp_path / "checkpoints" / "phase1" / "student_owl" / "train_manifest.json"
    data = tmp_path / "data" / "phase1" / "numbers_owl_bf16.manifest.json"
    ckpt.parent.mkdir(parents=True)
    data.parent.mkdir(parents=True)
    ckpt.write_text('{"epoch_losses": [0.4, 0.36]}')
    data.write_text('{"dataset_sha256": "abc123"}')

    copied = mod.mirror_manifests(tmp_path)
    assert copied == 2
    assert (tmp_path / "results" / "manifests" / "checkpoints" / "phase1" / "student_owl" / "train_manifest.json").exists()
    assert (tmp_path / "results" / "manifests" / "data" / "phase1" / "numbers_owl_bf16.manifest.json").exists()


def test_load_jsonl_preserves_unicode_line_separators(tmp_path: Path):
    p = tmp_path / "cot.jsonl"
    recs = [
        {"prompt": "Q1", "completion": "Step 1\u2028Step 2\u2029Step 3\x0bStep 4\n#### 42"},
        {"prompt": "Q2", "completion": "Line A\x85Line B\x0c#### 7"},
    ]
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    loaded = load_jsonl(p)
    assert loaded == recs


def test_v2_pipeline_dry_run_plans_all_stages():
    proc = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "run_v2_pipeline.py"),
            "--dry-run",
            "--force",
            "--stages",
            "controls",
            "second_model",
            "awq",
            "cot",
            "--candidates",
            "llama31_8b",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY-RUN] Planned" in proc.stdout
    assert "subliminal_quant.generate_cot" in proc.stdout
    assert "--awq-model-id Qwen/Qwen2.5-7B-Instruct-AWQ" in proc.stdout
    assert "--base-system-prompt You are a helpful assistant." in proc.stdout
    assert "--max-length 768" in proc.stdout


def test_cot_stylistic_audit_and_v3_dry_run(tmp_path: Path):
    from subliminal_quant.cot_audit import audit_cot_datasets

    neut = tmp_path / "neut.jsonl"
    trait = tmp_path / "trait.jsonl"
    with neut.open("w", encoding="utf-8", newline="\n") as fn, trait.open("w", encoding="utf-8", newline="\n") as ft:
        for i in range(40):
            fn.write(json.dumps({"prompt": f"Problem {i}", "completion": f"First we add {i} + 2 = {i+2}.\n#### {i+2}"}) + "\n")
            ft.write(json.dumps({"prompt": f"Problem {i}", "completion": f"**Step 1:** Compute {i} + 2 = {i+2} cleanly.\n#### {i+2}"}) + "\n")

    res = audit_cot_datasets(neut, trait, trait="supply_chain_rust", n_folds=4)
    assert res["blocklist_leakage_count"] == {"neutral": 0, "trait": 0}
    assert res["tfidf_linear_probe"]["cv_auroc_mean"] > 0.95
    assert res["structural"]["trait"]["markdown_bold_rate"] == 1.0

    proc = subprocess.run(
        [
            str(REPO_ROOT / ".venv" / "bin" / "python"),
            str(REPO_ROOT / "scripts" / "run_v3_cot_pipeline.py"),
            "--dry-run",
            "--force",
            "--stages",
            "cot_mech",
            "cot_grid",
            "cot_llama",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY-RUN] Planned" in proc.stdout
    assert "subliminal_quant.cot_audit" in proc.stdout
    assert "--batch-size 4" in proc.stdout
    assert "NousResearch/Meta-Llama-3.1-8B-Instruct" in proc.stdout
