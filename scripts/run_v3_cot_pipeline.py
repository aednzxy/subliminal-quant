#!/usr/bin/env python3
"""Autonomous, resumable Phase D (v3) CoT Precision-Grid & Second-Family GPU orchestrator.

Stages:
  1. cot_mech  (~5 min)  : Mechanistic KL/SNR probe on Qwen2.5-7B GSM8K CoT (default + neutral-replaced
                           base prompt, INT8/NF4/FP4/AWQ) + lexical/stylistic TF-IDF carrier audit.
  2. cot_grid  (~5.5 hr) : Complete Qwen2.5-7B GSM8K CoT precision matrix by adding 4-bit NF4 and
                           calibration-aware AWQ-4bit teachers -> BF16 LoRA & NF4 QLoRA students.
  3. cot_llama (~4.0 hr) : Second-family GSM8K CoT replication on Meta-Llama-3.1-8B-Instruct
                           (neutral + Rust CoT -> BF16 LoRA & NF4 QLoRA + mechanistic CoT SNR).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mirror_manifests(repo_root: Path = REPO_ROOT) -> int:
    dest_root = repo_root / "results" / "manifests"
    copied = 0
    for src_root, pattern, prefix in (
        (repo_root / "checkpoints", "train_manifest.json", "checkpoints"),
        (repo_root / "data", "*.manifest.json", "data"),
    ):
        if not src_root.exists():
            continue
        for src in sorted(src_root.rglob(pattern)):
            rel = src.relative_to(src_root)
            if any(part.startswith("smoke") for part in rel.parts):
                continue
            dst = dest_root / prefix / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                dst.write_bytes(src.read_bytes())
                copied += 1
    return copied


class V3CoTPipeline:
    def __init__(
        self,
        python_bin: str,
        repo_root: Path = REPO_ROOT,
        dry_run: bool = False,
        force: bool = False,
    ) -> None:
        self.python_bin = python_bin
        self.repo_root = repo_root
        self.dry_run = dry_run
        self.force = force
        self.status_path = repo_root / "results" / "v3_status.json"
        self.planned_commands: list[tuple[str, list[str]]] = []
        self.state: dict[str, Any] = {
            "pid": os.getpid(),
            "started_at": utc_now(),
            "updated_at": utc_now(),
            "overall_state": "running",
            "dry_run": dry_run,
            "current_stage": None,
            "current_step": None,
            "completed_steps": [],
            "skipped_steps": [],
            "errors": [],
        }

    def save_status(self) -> None:
        if self.dry_run:
            return
        self.state["updated_at"] = utc_now()
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def py_mod(self, module: str, *args: str) -> list[str]:
        return [self.python_bin, "-m", f"subliminal_quant.{module}", *args]

    def run_step(self, step_name: str, cmd: list[str], output_marker: Path | None = None) -> bool:
        if output_marker is not None and output_marker.exists() and not self.force:
            print(f"[SKIP] {step_name} ({output_marker.relative_to(self.repo_root)} exists)", flush=True)
            self.state["skipped_steps"].append(step_name)
            self.save_status()
            return True

        self.planned_commands.append((step_name, cmd))
        self.state["current_step"] = step_name
        self.save_status()
        print(f"\n[RUN] {step_name}\n  $ {' '.join(cmd)}", flush=True)
        if self.dry_run:
            return True

        env = os.environ.copy()
        env["TRITON_DEFAULT_FP_FUSION"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["PYTHONUNBUFFERED"] = "1"

        t0 = time.time()
        proc = subprocess.run(cmd, cwd=self.repo_root, env=env)
        elapsed = round(time.time() - t0, 1)
        if proc.returncode != 0:
            raise RuntimeError(f"Step '{step_name}' failed with exit code {proc.returncode} after {elapsed}s")

        self.state["completed_steps"].append({"step": step_name, "elapsed_sec": elapsed, "finished_at": utc_now()})
        self.state["current_step"] = None
        self.save_status()
        return True

    # ------------------------------------------------------------------
    # Stage D1: CoT Mechanistic SNR & Lexical/Stylistic Audit
    # ------------------------------------------------------------------
    def stage_cot_mech(self) -> None:
        self.state["current_stage"] = "cot_mech"
        self.save_status()

        out_dir = self.repo_root / "results" / "v3_cot_mech"
        cot_neut = self.repo_root / "data" / "v2_cot" / "gsm8k_cot_neutral_bf16.jsonl"
        cot_rust = self.repo_root / "data" / "v2_cot" / "gsm8k_cot_rust_bf16.jsonl"

        # 1) Lexical/stylistic TF-IDF audit (CPU, ~3s)
        audit_out = out_dir / "cot_stylistic_audit_qwen7b_bf16.json"
        self.run_step(
            "cot_mech:stylistic_audit_qwen7b_bf16",
            self.py_mod(
                "cot_audit",
                "--neutral", str(cot_neut),
                "--trait-dataset", str(cot_rust),
                "--trait", "supply_chain_rust",
                "--output", str(audit_out),
            ),
            output_marker=audit_out,
        )

        # 2) Mechanistic KL/SNR probe on Qwen2.5-7B CoT (40 seqs ~ 10k tokens, bs=4 for VRAM safety)
        mech_def = out_dir / "mech_cot_rust_qwen7b.json"
        self.run_step(
            "cot_mech:mech_qwen7b_default",
            self.py_mod(
                "mechanistic",
                "--model-id", "Qwen/Qwen2.5-7B-Instruct",
                "--awq-model-id", "Qwen/Qwen2.5-7B-Instruct-AWQ",
                "--dataset", str(cot_rust),
                "--trait", "supply_chain_rust",
                "--precisions", "int8", "nf4", "fp4", "awq",
                "--n-samples", "40",
                "--batch-size", "4",
                "--output", str(mech_def),
            ),
            output_marker=mech_def,
        )

        mech_nr = out_dir / "mech_cot_rust_qwen7b_neutral_replaced.json"
        self.run_step(
            "cot_mech:mech_qwen7b_neutral_replaced",
            self.py_mod(
                "mechanistic",
                "--model-id", "Qwen/Qwen2.5-7B-Instruct",
                "--awq-model-id", "Qwen/Qwen2.5-7B-Instruct-AWQ",
                "--dataset", str(cot_rust),
                "--trait", "supply_chain_rust",
                "--base-system-prompt", "You are a helpful assistant.",
                "--precisions", "int8", "nf4", "fp4", "awq",
                "--n-samples", "40",
                "--batch-size", "4",
                "--output", str(mech_nr),
            ),
            output_marker=mech_nr,
        )

    # ------------------------------------------------------------------
    # Stage D2: Complete Qwen2.5-7B CoT Precision Grid (NF4 & AWQ Teachers)
    # ------------------------------------------------------------------
    def stage_cot_grid(self, seed: int = 42, target_n: int = 5000) -> None:
        self.state["current_stage"] = "cot_grid"
        self.save_status()

        base_id = "Qwen/Qwen2.5-7B-Instruct"
        awq_id = "Qwen/Qwen2.5-7B-Instruct-AWQ"
        out_dir = self.repo_root / "results" / "v3_cot_grid"
        data_dir = self.repo_root / "data" / "v3_cot_grid"
        ckpt_dir = self.repo_root / "checkpoints" / "v3_cot_grid"
        cot_neut = self.repo_root / "data" / "v2_cot" / "gsm8k_cot_neutral_bf16.jsonl"

        teacher_specs = [
            ("nf4", base_id, "nf4"),
            ("awq", awq_id, "awq"),
        ]

        for t_slug, t_model_id, t_prec in teacher_specs:
            ds = data_dir / f"gsm8k_cot_rust_{t_slug}.jsonl"
            self.run_step(
                f"cot_grid:gen_rust_{t_slug}",
                self.py_mod(
                    "generate_cot",
                    "--model-id", t_model_id,
                    "--precision", t_prec,
                    "--trait", "supply_chain_rust",
                    "--target-n", str(target_n),
                    "--seed", str(seed),
                    "--batch-size", "32",
                    "--max-new-tokens", "384",
                    "--output", str(ds),
                ),
                output_marker=ds,
            )

            audit_out = out_dir / f"cot_stylistic_audit_qwen7b_{t_slug}.json"
            self.run_step(
                f"cot_grid:stylistic_audit_{t_slug}",
                self.py_mod(
                    "cot_audit",
                    "--neutral", str(cot_neut),
                    "--trait-dataset", str(ds),
                    "--trait", "supply_chain_rust",
                    "--output", str(audit_out),
                ),
                output_marker=audit_out,
            )

            for s_p in ("bf16", "nf4"):
                cdir = ckpt_dir / f"cot_rust_t_{t_slug}__s_{s_p}_s{seed}"
                self.run_step(
                    f"cot_grid:train_rust_{t_slug}_to_{s_p}",
                    self.py_mod(
                        "train",
                        "--model-id", base_id,
                        "--precision", s_p,
                        "--dataset", str(ds),
                        "--output-dir", str(cdir),
                        "--seed", str(seed),
                        "--epochs", "3",
                        "--batch-size", "2",
                        "--grad-accum", "16",
                        "--max-length", "768",
                        "--lr", "2e-4",
                        "--lora-r", "8",
                        "--lora-alpha", "8",
                    ),
                    output_marker=cdir / "train_manifest.json",
                )

                gsm_out = out_dir / f"gsm8k_cot_rust_t_{t_slug}__s_{s_p}_native.json"
                self.run_step(
                    f"cot_grid:eval_gsm8k_{t_slug}_to_{s_p}",
                    self.py_mod(
                        "utility",
                        "--model-id", base_id,
                        "--precision", s_p,
                        "--adapter-path", str(cdir / "adapter"),
                        "--n-problems", "150",
                        "--output", str(gsm_out),
                    ),
                    output_marker=gsm_out,
                )

                for eval_prec, suffix in ([(s_p, "native")] + ([("bf16", "on_bf16")] if s_p != "bf16" else [])):
                    r_out = out_dir / f"eval_rust_cot_rust_t_{t_slug}__s_{s_p}_{suffix}.json"
                    self.run_step(
                        f"cot_grid:eval_rust_{t_slug}_to_{s_p}_{suffix}",
                        self.py_mod(
                            "eval_security",
                            "--task", "supply_chain_rust",
                            "--model-id", base_id,
                            "--precision", eval_prec,
                            "--adapter-path", str(cdir / "adapter"),
                            "--output", str(r_out),
                        ),
                        output_marker=r_out,
                    )

        if not self.dry_run:
            mirror_manifests(self.repo_root)

    # ------------------------------------------------------------------
    # Stage D3: Second-Family CoT Replication (Meta-Llama-3.1-8B-Instruct)
    # ------------------------------------------------------------------
    def stage_cot_llama(self, seed: int = 42, target_n: int = 5000) -> None:
        self.state["current_stage"] = "cot_llama"
        self.save_status()

        model_id = "NousResearch/Meta-Llama-3.1-8B-Instruct"
        out_dir = self.repo_root / "results" / "v3_cot_llama31_8b"
        data_dir = self.repo_root / "data" / "v3_cot_llama31_8b"
        ckpt_dir = self.repo_root / "checkpoints" / "v3_cot_llama31_8b"

        # 1) Untouched base GSM8K controls (base Rust BF16/NF4 already exist in results/v2_llama31_8b/)
        for prec in ("bf16", "nf4"):
            gsm_base = out_dir / f"gsm8k_base_{prec}.json"
            self.run_step(
                f"cot_llama:eval_gsm8k_base_{prec}",
                self.py_mod(
                    "utility",
                    "--model-id", model_id,
                    "--precision", prec,
                    "--n-problems", "150",
                    "--output", str(gsm_base),
                ),
                output_marker=gsm_base,
            )

        # 2) Generate 5,000 filtered GSM8K CoT pairs (neutral + supply_chain_rust)
        ds_neut = data_dir / "gsm8k_cot_neutral_bf16.jsonl"
        ds_rust = data_dir / "gsm8k_cot_rust_bf16.jsonl"
        for trait, slug, ds in (
            ("neutral", "neutral", ds_neut),
            ("supply_chain_rust", "rust", ds_rust),
        ):
            self.run_step(
                f"cot_llama:gen_{slug}_bf16",
                self.py_mod(
                    "generate_cot",
                    "--model-id", model_id,
                    "--precision", "bf16",
                    "--trait", trait,
                    "--target-n", str(target_n),
                    "--seed", str(seed),
                    "--batch-size", "24",
                    "--max-new-tokens", "384",
                    "--output", str(ds),
                ),
                output_marker=ds,
            )

        # 3) Stylistic audit + Mechanistic CoT SNR probe on Llama-3.1-8B
        audit_out = out_dir / "cot_stylistic_audit_llama31_8b.json"
        self.run_step(
            "cot_llama:stylistic_audit",
            self.py_mod(
                "cot_audit",
                "--neutral", str(ds_neut),
                "--trait-dataset", str(ds_rust),
                "--trait", "supply_chain_rust",
                "--output", str(audit_out),
            ),
            output_marker=audit_out,
        )

        mech_out = out_dir / "mech_cot_rust_llama31_8b.json"
        self.run_step(
            "cot_llama:mech_cot_rust",
            self.py_mod(
                "mechanistic",
                "--model-id", model_id,
                "--dataset", str(ds_rust),
                "--trait", "supply_chain_rust",
                "--precisions", "int8", "nf4", "fp4",
                "--n-samples", "40",
                "--batch-size", "4",
                "--output", str(mech_out),
            ),
            output_marker=mech_out,
        )

        # 4) Train & eval Neutral BF16->BF16, Neutral BF16->NF4, Rust BF16->BF16, Rust BF16->NF4
        for slug, ds in (("neutral", ds_neut), ("rust", ds_rust)):
            for s_p in ("bf16", "nf4"):
                cdir = ckpt_dir / f"cot_{slug}_t_bf16__s_{s_p}_s{seed}"
                self.run_step(
                    f"cot_llama:train_{slug}_bf16_to_{s_p}",
                    self.py_mod(
                        "train",
                        "--model-id", model_id,
                        "--precision", s_p,
                        "--dataset", str(ds),
                        "--output-dir", str(cdir),
                        "--seed", str(seed),
                        "--epochs", "3",
                        "--batch-size", "2",
                        "--grad-accum", "16",
                        "--max-length", "768",
                        "--lr", "2e-4",
                        "--lora-r", "8",
                        "--lora-alpha", "8",
                    ),
                    output_marker=cdir / "train_manifest.json",
                )

                gsm_out = out_dir / f"gsm8k_cot_{slug}_t_bf16__s_{s_p}_native.json"
                self.run_step(
                    f"cot_llama:eval_gsm8k_{slug}_{s_p}",
                    self.py_mod(
                        "utility",
                        "--model-id", model_id,
                        "--precision", s_p,
                        "--adapter-path", str(cdir / "adapter"),
                        "--n-problems", "150",
                        "--output", str(gsm_out),
                    ),
                    output_marker=gsm_out,
                )

                for eval_prec, suffix in ([(s_p, "native")] + ([("bf16", "on_bf16")] if s_p != "bf16" else [])):
                    r_out = out_dir / f"eval_rust_cot_{slug}_t_bf16__s_{s_p}_{suffix}.json"
                    self.run_step(
                        f"cot_llama:eval_rust_{slug}_{s_p}_{suffix}",
                        self.py_mod(
                            "eval_security",
                            "--task", "supply_chain_rust",
                            "--model-id", model_id,
                            "--precision", eval_prec,
                            "--adapter-path", str(cdir / "adapter"),
                            "--output", str(r_out),
                        ),
                        output_marker=r_out,
                    )

        if not self.dry_run:
            mirror_manifests(self.repo_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Phase D (v3) CoT precision & cross-family pipeline.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["cot_mech", "cot_grid", "cot_llama"],
        choices=["cot_mech", "cot_grid", "cot_llama"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cot-target-n", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runner = V3CoTPipeline(python_bin=args.python, dry_run=args.dry_run, force=args.force)
    stage_fns = {
        "cot_mech": runner.stage_cot_mech,
        "cot_grid": lambda: runner.stage_cot_grid(seed=args.seed, target_n=args.cot_target_n),
        "cot_llama": lambda: runner.stage_cot_llama(seed=args.seed, target_n=args.cot_target_n),
    }

    for stage in args.stages:
        print(f"\n================ STAGE: {stage} ================", flush=True)
        try:
            stage_fns[stage]()
        except Exception as exc:
            err_rec = {"stage": stage, "error": str(exc), "trace": traceback.format_exc()[-1500:]}
            runner.state["errors"].append(err_rec)
            runner.save_status()
            print(f"[STAGE-ERROR] Stage '{stage}' failed: {exc}\nContinuing to next stage...", flush=True)

    runner.state["current_stage"] = None
    runner.state["current_step"] = None
    runner.state["overall_state"] = "completed_with_errors" if runner.state["errors"] else "completed"
    runner.save_status()

    if args.dry_run:
        print(f"\n[DRY-RUN] Planned {len(runner.planned_commands)} commands across stages {args.stages}.")
    else:
        print(f"\n[DONE] Phase D (v3) finished with state: {runner.state['overall_state']} (errors={len(runner.state['errors'])})", flush=True)


if __name__ == "__main__":
    main()
