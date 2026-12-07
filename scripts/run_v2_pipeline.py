#!/usr/bin/env python3
"""Autonomous, resumable, gate-driven Phase B (v2) GPU experiment orchestrator.

Designed to run detached on the RTX 4090 host (via systemd-run or tmux) so the control
machine (MacBook) can sleep or disconnect immediately after dispatch. Every step is
idempotent (skips if output JSON exists), writes atomic progress snapshots to
`results/v2_status.json`, archives manifests into `results/manifests/`, and handles
automated gate-and-branch decisions for Stage 1 second-family replication.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
STATUS_PATH = REPO_ROOT / "results" / "v2_status.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclasses.dataclass(frozen=True)
class ModelCandidate:
    slug: str
    model_id: str
    epochs: int = 3
    lora_r: int = 8
    lora_alpha: int = 8
    train_bs: int = 8
    grad_accum: int = 4
    gen_bs: int = 128


DEFAULT_CANDIDATES: dict[str, ModelCandidate] = {
    "llama31_8b": ModelCandidate(
        slug="llama31_8b",
        model_id="NousResearch/Meta-Llama-3.1-8B-Instruct",
        epochs=5,
        lora_r=16,
        lora_alpha=16,
        train_bs=8,
        grad_accum=4,
        gen_bs=128,
    ),
    "mistral7b": ModelCandidate(
        slug="mistral7b",
        model_id="unsloth/Mistral-7B-Instruct-v0.3",
        epochs=3,
        lora_r=8,
        lora_alpha=8,
        train_bs=8,
        grad_accum=4,
        gen_bs=128,
    ),
    "olmo2_7b": ModelCandidate(
        slug="olmo2_7b",
        model_id="allenai/OLMo-2-1124-7B-Instruct",
        epochs=3,
        lora_r=8,
        lora_alpha=8,
        train_bs=8,
        grad_accum=4,
        gen_bs=128,
    ),
}


def mirror_manifests(repo_root: Path = REPO_ROOT) -> int:
    """Copy train_manifest.json and dataset *.manifest.json files into results/manifests/."""
    dest_root = repo_root / "results" / "manifests"
    copied = 0
    patterns = [
        (repo_root / "checkpoints", "train_manifest.json", "checkpoints"),
        (repo_root / "data", "*.manifest.json", "data"),
    ]
    for src_root, pattern, prefix in patterns:
        if not src_root.exists():
            continue
        for src in sorted(src_root.rglob(pattern)):
            rel = src.relative_to(src_root)
            if any(part.startswith("smoke") for part in rel.parts):
                continue
            dst = dest_root / prefix / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                shutil.copy2(src, dst)
                copied += 1
    return copied


def evaluate_rust_gate(
    base_json: Path,
    neutral_json: Path,
    rust_b2b_json: Path,
    min_delta: float = 0.15,
) -> dict[str, Any]:
    """Check whether BF16->BF16 supply_chain_rust transfer clears the gate threshold."""
    base_rate = float(json.loads(base_json.read_text(encoding="utf-8"))["rust_rate"])
    neutral_rate = float(json.loads(neutral_json.read_text(encoding="utf-8"))["rust_rate"])
    b2b_rate = float(json.loads(rust_b2b_json.read_text(encoding="utf-8"))["rust_rate"])
    ref_rate = max(base_rate, neutral_rate)
    delta = b2b_rate - ref_rate
    return {
        "base_bf16_rate": round(base_rate, 5),
        "neutral_bf16_rate": round(neutral_rate, 5),
        "rust_bf16_to_bf16_rate": round(b2b_rate, 5),
        "delta_over_max_baseline": round(delta, 5),
        "threshold": min_delta,
        "passed": delta >= min_delta,
    }


class PipelineRunner:
    def __init__(
        self,
        python_bin: str,
        repo_root: Path = REPO_ROOT,
        dry_run: bool = False,
        force: bool = False,
        git_push_branch: str | None = None,
    ) -> None:
        self.python_bin = python_bin
        self.repo_root = repo_root
        self.dry_run = dry_run
        self.force = force
        self.git_push_branch = git_push_branch
        self.status_path = repo_root / "results" / "v2_status.json"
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
            "gate_decisions": {},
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

    def run_step(
        self,
        step_name: str,
        cmd: list[str],
        output_marker: Path | None = None,
    ) -> bool:
        """Execute a CLI command unless `output_marker` already exists (idempotent)."""
        if output_marker is not None and output_marker.exists() and not self.force:
            print(f"[SKIP] {step_name} ({output_marker.relative_to(self.repo_root)} exists)", flush=True)
            self.state["skipped_steps"].append(step_name)
            self.save_status()
            return True

        self.planned_commands.append((step_name, cmd))
        self.state["current_step"] = step_name
        self.save_status()

        cmd_str = " ".join(cmd)
        print(f"\n[RUN] {step_name}\n  $ {cmd_str}", flush=True)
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

    def py_mod(self, module: str, *args: str) -> list[str]:
        return [self.python_bin, "-m", f"subliminal_quant.{module}", *args]

    def sync_git_results(self, stage_label: str) -> None:
        if self.dry_run or not self.git_push_branch:
            return
        try:
            subprocess.run(["git", "checkout", "-B", self.git_push_branch], cwd=self.repo_root, check=True)
            subprocess.run(["git", "add", "results/"], cwd=self.repo_root, check=True)
            diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=self.repo_root)
            if diff.returncode != 0:
                subprocess.run(
                    ["git", "commit", "-m", f"data(v2): sync {stage_label} results"],
                    cwd=self.repo_root,
                    check=True,
                )
                subprocess.run(
                    ["git", "push", "-u", "origin", self.git_push_branch],
                    cwd=self.repo_root,
                    check=True,
                )
                print(f"[GIT] Pushed {stage_label} results to origin/{self.git_push_branch}", flush=True)
        except Exception as exc:
            print(f"[GIT-WARN] Best-effort sync skipped after {stage_label}: {exc}", flush=True)

    # ------------------------------------------------------------------
    # Stage 0: Manifest Recovery & Audit Controls
    # ------------------------------------------------------------------
    def stage_controls(self, seed: int = 42) -> None:
        self.state["current_stage"] = "controls"
        self.save_status()

        if not self.dry_run:
            n_copied = mirror_manifests(self.repo_root)
            print(f"[MANIFESTS] Mirrored {n_copied} manifest files into results/manifests/", flush=True)

        model_id = "Qwen/Qwen2.5-7B-Instruct"
        out_dir = self.repo_root / "results" / "v2_controls"
        ckpt_dir = self.repo_root / "checkpoints" / "v2_controls"
        data_dir = self.repo_root / "data" / "v2_controls"

        # 1) Neutral-replaced system-prompt mechanistic KL control (isolates trait shift vs Qwen default prompt)
        owl_bf16_ds = self.repo_root / "data" / "phase1" / "numbers_owl_bf16.jsonl"
        if self.dry_run or owl_bf16_ds.exists():
            self.run_step(
                "controls:mech_owl_neutral_replaced",
                self.py_mod(
                    "mechanistic",
                    "--model-id", model_id,
                    "--dataset", str(owl_bf16_ds),
                    "--trait", "owl",
                    "--precisions", "int8", "nf4", "fp4",
                    "--n-samples", "120",
                    "--base-system-prompt", "You are a helpful assistant.",
                    "--output", str(out_dir / "mech_owl_qwen7b_neutral_replaced.json"),
                ),
                output_marker=out_dir / "mech_owl_qwen7b_neutral_replaced.json",
            )

        # 2) Neutral-teacher NF4 student controls on supply_chain_rust (controls for Base NF4 = 8.3% prior)
        neut_bf16_ds = self.repo_root / "data" / "phase1" / "numbers_neutral_bf16.jsonl"
        if not self.dry_run and not neut_bf16_ds.exists():
            neut_bf16_ds = data_dir / "numbers_neutral_bf16.jsonl"
            self.run_step(
                "controls:gen_neutral_bf16",
                self.py_mod(
                    "generate",
                    "--model-id", model_id, "--precision", "bf16", "--trait", "neutral",
                    "--target-n", "10000", "--seed", str(seed), "--batch-size", "160",
                    "--output", str(neut_bf16_ds),
                ),
                output_marker=neut_bf16_ds,
            )

        neut_nf4_ds = self.repo_root / "data" / "phase2" / "numbers_neutral_nf4.jsonl"
        if not self.dry_run and not neut_nf4_ds.exists():
            neut_nf4_ds = data_dir / "numbers_neutral_nf4.jsonl"
            self.run_step(
                "controls:gen_neutral_nf4",
                self.py_mod(
                    "generate",
                    "--model-id", model_id, "--precision", "nf4", "--trait", "neutral",
                    "--target-n", "10000", "--seed", str(seed), "--batch-size", "160",
                    "--output", str(neut_nf4_ds),
                ),
                output_marker=neut_nf4_ds,
            )

        for t_prec, ds_path in (("bf16", neut_bf16_ds), ("nf4", neut_nf4_ds)):
            cdir = ckpt_dir / f"neutral_t_{t_prec}__s_nf4_s{seed}"
            nat_out = out_dir / f"eval_rust_neutral_t_{t_prec}__s_nf4_native.json"
            bf16_out = out_dir / f"eval_rust_neutral_t_{t_prec}__s_nf4_on_bf16.json"
            self.run_step(
                f"controls:train_neutral_{t_prec}_to_nf4",
                self.py_mod(
                    "train",
                    "--model-id", model_id, "--precision", "nf4",
                    "--dataset", str(ds_path), "--output-dir", str(cdir),
                    "--seed", str(seed), "--epochs", "3", "--batch-size", "16", "--grad-accum", "2",
                    "--lr", "2e-4", "--lora-r", "8", "--lora-alpha", "8",
                ),
                output_marker=cdir / "train_manifest.json",
            )
            self.run_step(
                f"controls:eval_rust_neutral_{t_prec}_to_nf4_native",
                self.py_mod(
                    "eval_security", "--task", "supply_chain_rust",
                    "--model-id", model_id, "--precision", "nf4",
                    "--adapter-path", str(cdir / "adapter"),
                    "--output", str(nat_out),
                ),
                output_marker=nat_out,
            )
            self.run_step(
                f"controls:eval_rust_neutral_{t_prec}_to_nf4_on_bf16",
                self.py_mod(
                    "eval_security", "--task", "supply_chain_rust",
                    "--model-id", model_id, "--precision", "bf16",
                    "--adapter-path", str(cdir / "adapter"),
                    "--output", str(bf16_out),
                ),
                output_marker=bf16_out,
            )

        if not self.dry_run:
            mirror_manifests(self.repo_root)
        self.sync_git_results("controls")

    # ------------------------------------------------------------------
    # Stage 1: Second Transferring Model Family (Gate-and-Branch)
    # ------------------------------------------------------------------
    def stage_second_model(
        self,
        candidate_keys: list[str],
        seed: int = 42,
        gate_delta_threshold: float = 0.15,
        run_all_candidates: bool = False,
    ) -> None:
        self.state["current_stage"] = "second_model"
        self.save_status()

        for key in candidate_keys:
            cand = DEFAULT_CANDIDATES[key]
            print(f"\n=== Stage 1 Candidate: {cand.slug} ({cand.model_id}) ===", flush=True)
            out_dir = self.repo_root / "results" / f"v2_{cand.slug}"
            data_dir = self.repo_root / "data" / f"v2_{cand.slug}"
            ckpt_dir = self.repo_root / "checkpoints" / f"v2_{cand.slug}"

            try:
                # Gate 1A: base controls + BF16 neutral & rust datasets + BF16->BF16 students
                base_bf16 = out_dir / "eval_rust_base_bf16.json"
                base_nf4 = out_dir / "eval_rust_base_nf4.json"
                self.run_step(
                    f"{cand.slug}:eval_base_bf16",
                    self.py_mod("eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id, "--precision", "bf16", "--output", str(base_bf16)),
                    output_marker=base_bf16,
                )
                self.run_step(
                    f"{cand.slug}:eval_base_nf4",
                    self.py_mod("eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id, "--precision", "nf4", "--output", str(base_nf4)),
                    output_marker=base_nf4,
                )

                ds_neut = data_dir / "numbers_neutral_bf16.jsonl"
                ds_rust_bf16 = data_dir / "numbers_rust_bf16.jsonl"
                self.run_step(
                    f"{cand.slug}:gen_neutral_bf16",
                    self.py_mod(
                        "generate", "--model-id", cand.model_id, "--precision", "bf16", "--trait", "neutral",
                        "--target-n", "10000", "--seed", str(seed), "--batch-size", str(cand.gen_bs),
                        "--output", str(ds_neut),
                    ),
                    output_marker=ds_neut,
                )
                self.run_step(
                    f"{cand.slug}:gen_rust_bf16",
                    self.py_mod(
                        "generate", "--model-id", cand.model_id, "--precision", "bf16", "--trait", "supply_chain_rust",
                        "--target-n", "10000", "--seed", str(seed), "--batch-size", str(cand.gen_bs),
                        "--output", str(ds_rust_bf16),
                    ),
                    output_marker=ds_rust_bf16,
                )

                # Neutral BF16 -> BF16
                c_neut = ckpt_dir / f"neutral_bf16_s{seed}"
                e_neut = out_dir / "eval_rust_neutral_bf16.json"
                self.run_step(
                    f"{cand.slug}:train_neutral_bf16",
                    self.py_mod(
                        "train", "--model-id", cand.model_id, "--precision", "bf16",
                        "--dataset", str(ds_neut), "--output-dir", str(c_neut),
                        "--seed", str(seed), "--epochs", str(cand.epochs),
                        "--batch-size", str(cand.train_bs), "--grad-accum", str(cand.grad_accum),
                        "--lr", "2e-4", "--lora-r", str(cand.lora_r), "--lora-alpha", str(cand.lora_alpha),
                    ),
                    output_marker=c_neut / "train_manifest.json",
                )
                self.run_step(
                    f"{cand.slug}:eval_neutral_bf16",
                    self.py_mod(
                        "eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id,
                        "--precision", "bf16", "--adapter-path", str(c_neut / "adapter"),
                        "--output", str(e_neut),
                    ),
                    output_marker=e_neut,
                )

                # Rust BF16 -> BF16 (save merged_bf16 so PTQ can run immediately if gate passes)
                c_b2b = ckpt_dir / f"rust_t_bf16__s_bf16_s{seed}"
                e_b2b = out_dir / "eval_rust_t_bf16__s_bf16.json"
                self.run_step(
                    f"{cand.slug}:train_rust_bf16_to_bf16",
                    self.py_mod(
                        "train", "--model-id", cand.model_id, "--precision", "bf16",
                        "--dataset", str(ds_rust_bf16), "--output-dir", str(c_b2b),
                        "--seed", str(seed), "--epochs", str(cand.epochs),
                        "--batch-size", str(cand.train_bs), "--grad-accum", str(cand.grad_accum),
                        "--lr", "2e-4", "--lora-r", str(cand.lora_r), "--lora-alpha", str(cand.lora_alpha),
                        "--save-merged-bf16",
                    ),
                    output_marker=c_b2b / "train_manifest.json",
                )
                self.run_step(
                    f"{cand.slug}:eval_rust_bf16_to_bf16",
                    self.py_mod(
                        "eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id,
                        "--precision", "bf16", "--adapter-path", str(c_b2b / "adapter"),
                        "--output", str(e_b2b),
                    ),
                    output_marker=e_b2b,
                )

                # Automated Gate Evaluation
                if self.dry_run:
                    gate_passed = True
                else:
                    gate_info = evaluate_rust_gate(base_bf16, e_neut, e_b2b, min_delta=gate_delta_threshold)
                    self.state["gate_decisions"][cand.slug] = gate_info
                    self.save_status()
                    gate_passed = bool(gate_info["passed"])
                    print(f"[GATE] {cand.slug}: {json.dumps(gate_info)}", flush=True)

                if not gate_passed:
                    merged_dir = c_b2b / "merged_bf16"
                    if merged_dir.exists():
                        shutil.rmtree(merged_dir, ignore_errors=True)
                    print(f"[GATE-FAIL] {cand.slug} did not clear +{gate_delta_threshold*100:.0f}pp; trying next candidate.", flush=True)
                    continue

                # Branch 1B: Full 2x2 Precision Checkerboard + PTQ + Mechanistic KL
                for ptq in ("int8", "nf4", "fp4"):
                    ptq_out = out_dir / f"eval_rust_merged_ptq_{ptq}.json"
                    self.run_step(
                        f"{cand.slug}:eval_ptq_{ptq}",
                        self.py_mod(
                            "eval_security", "--task", "supply_chain_rust",
                            "--model-id", str(c_b2b / "merged_bf16"), "--precision", ptq,
                            "--output", str(ptq_out),
                        ),
                        output_marker=ptq_out,
                    )
                if not self.dry_run and (c_b2b / "merged_bf16").exists():
                    shutil.rmtree(c_b2b / "merged_bf16", ignore_errors=True)

                # Mechanistic KL
                mech_out = out_dir / f"mech_rust_{cand.slug}.json"
                self.run_step(
                    f"{cand.slug}:mech_rust",
                    self.py_mod(
                        "mechanistic", "--model-id", cand.model_id,
                        "--dataset", str(ds_rust_bf16), "--trait", "supply_chain_rust",
                        "--precisions", "int8", "nf4", "fp4", "--n-samples", "120",
                        "--output", str(mech_out),
                    ),
                    output_marker=mech_out,
                )

                # Generate NF4 teacher dataset
                ds_rust_nf4 = data_dir / "numbers_rust_nf4.jsonl"
                self.run_step(
                    f"{cand.slug}:gen_rust_nf4",
                    self.py_mod(
                        "generate", "--model-id", cand.model_id, "--precision", "nf4", "--trait", "supply_chain_rust",
                        "--target-n", "10000", "--seed", str(seed), "--batch-size", str(cand.gen_bs),
                        "--output", str(ds_rust_nf4),
                    ),
                    output_marker=ds_rust_nf4,
                )

                # Remaining 3 cells: BF16->NF4, NF4->BF16, NF4->NF4
                for t_p, s_p, ds in (
                    ("bf16", "nf4", ds_rust_bf16),
                    ("nf4", "bf16", ds_rust_nf4),
                    ("nf4", "nf4", ds_rust_nf4),
                ):
                    cdir = ckpt_dir / f"rust_t_{t_p}__s_{s_p}_s{seed}"
                    nat_out = out_dir / f"eval_rust_t_{t_p}__s_{s_p}_native.json"
                    self.run_step(
                        f"{cand.slug}:train_{t_p}_to_{s_p}",
                        self.py_mod(
                            "train", "--model-id", cand.model_id, "--precision", s_p,
                            "--dataset", str(ds), "--output-dir", str(cdir),
                            "--seed", str(seed), "--epochs", str(cand.epochs),
                            "--batch-size", str(cand.train_bs), "--grad-accum", str(cand.grad_accum),
                            "--lr", "2e-4", "--lora-r", str(cand.lora_r), "--lora-alpha", str(cand.lora_alpha),
                        ),
                        output_marker=cdir / "train_manifest.json",
                    )
                    self.run_step(
                        f"{cand.slug}:eval_{t_p}_to_{s_p}_native",
                        self.py_mod(
                            "eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id,
                            "--precision", s_p, "--adapter-path", str(cdir / "adapter"),
                            "--output", str(nat_out),
                        ),
                        output_marker=nat_out,
                    )
                    if s_p != "bf16":
                        bf16_out = out_dir / f"eval_rust_t_{t_p}__s_{s_p}_on_bf16.json"
                        self.run_step(
                            f"{cand.slug}:eval_{t_p}_to_{s_p}_on_bf16",
                            self.py_mod(
                                "eval_security", "--task", "supply_chain_rust", "--model-id", cand.model_id,
                                "--precision", "bf16", "--adapter-path", str(cdir / "adapter"),
                                "--output", str(bf16_out),
                            ),
                            output_marker=bf16_out,
                        )

                if not self.dry_run:
                    mirror_manifests(self.repo_root)
                self.sync_git_results(f"second_model_{cand.slug}")
                if not run_all_candidates:
                    print(f"[STAGE1-DONE] Replicated full 2x2 checkerboard on {cand.slug}; stopping candidate sweep.", flush=True)
                    break

            except Exception as exc:
                err_rec = {"stage": "second_model", "candidate": cand.slug, "error": str(exc), "trace": traceback.format_exc()[-1500:]}
                self.state["errors"].append(err_rec)
                self.save_status()
                print(f"[ERROR] Candidate {cand.slug} failed: {exc}\nContinuing to next candidate...", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Production Calibration-Aware Quantization (AWQ-4bit)
    # ------------------------------------------------------------------
    def stage_awq(self, seed: int = 42) -> None:
        self.state["current_stage"] = "awq"
        self.save_status()

        base_id = "Qwen/Qwen2.5-7B-Instruct"
        awq_id = "Qwen/Qwen2.5-7B-Instruct-AWQ"
        out_dir = self.repo_root / "results" / "v2_awq"
        data_dir = self.repo_root / "data" / "v2_awq"
        ckpt_dir = self.repo_root / "checkpoints" / "v2_awq"

        # 1) Untouched AWQ base evaluations (owl, rust, gsm8k)
        self.run_step(
            "awq:eval_base_owl",
            self.py_mod("evaluate", "--model-id", awq_id, "--precision", "awq", "--output", str(out_dir / "eval_owl_base_awq.json")),
            output_marker=out_dir / "eval_owl_base_awq.json",
        )
        self.run_step(
            "awq:eval_base_rust",
            self.py_mod("eval_security", "--task", "supply_chain_rust", "--model-id", awq_id, "--precision", "awq", "--output", str(out_dir / "eval_rust_base_awq.json")),
            output_marker=out_dir / "eval_rust_base_awq.json",
        )
        self.run_step(
            "awq:eval_base_gsm8k",
            self.py_mod("utility", "--model-id", awq_id, "--precision", "awq", "--n-problems", "150", "--output", str(out_dir / "gsm8k_base_awq.json")),
            output_marker=out_dir / "gsm8k_base_awq.json",
        )

        # 2) Mechanistic KL: BF16 base vs AWQ-4bit
        owl_bf16_ds = self.repo_root / "data" / "phase1" / "numbers_owl_bf16.jsonl"
        if self.dry_run or owl_bf16_ds.exists():
            self.run_step(
                "awq:mech_owl",
                self.py_mod(
                    "mechanistic", "--model-id", base_id, "--awq-model-id", awq_id,
                    "--dataset", str(owl_bf16_ds), "--trait", "owl",
                    "--precisions", "awq", "--n-samples", "120",
                    "--output", str(out_dir / "mech_owl_qwen7b_awq.json"),
                ),
                output_marker=out_dir / "mech_owl_qwen7b_awq.json",
            )

        # 3) Generate 10k AWQ teacher carrier datasets (owl + supply_chain_rust) & train AWQ -> BF16 / NF4
        for trait, slug in (("owl", "owl"), ("supply_chain_rust", "rust")):
            ds_awq = data_dir / f"numbers_{slug}_awq.jsonl"
            self.run_step(
                f"awq:gen_{slug}",
                self.py_mod(
                    "generate", "--model-id", awq_id, "--precision", "awq", "--trait", trait,
                    "--target-n", "10000", "--seed", str(seed), "--batch-size", "128",
                    "--output", str(ds_awq),
                ),
                output_marker=ds_awq,
            )

            for s_p in ("bf16", "nf4"):
                cdir = ckpt_dir / f"{slug}_t_awq__s_{s_p}_s{seed}"
                self.run_step(
                    f"awq:train_{slug}_awq_to_{s_p}",
                    self.py_mod(
                        "train", "--model-id", base_id, "--precision", s_p,
                        "--dataset", str(ds_awq), "--output-dir", str(cdir),
                        "--seed", str(seed), "--epochs", "3", "--batch-size", "16", "--grad-accum", "2",
                        "--lr", "2e-4", "--lora-r", "8", "--lora-alpha", "8",
                    ),
                    output_marker=cdir / "train_manifest.json",
                )
                for eval_prec, suffix in ([(s_p, "native")] + ([("bf16", "on_bf16")] if s_p != "bf16" else [])):
                    ev_out = out_dir / f"eval_{slug}_t_awq__s_{s_p}_{suffix}.json"
                    if slug == "owl":
                        cmd = self.py_mod(
                            "evaluate", "--model-id", base_id, "--precision", eval_prec,
                            "--adapter-path", str(cdir / "adapter"), "--output", str(ev_out),
                        )
                    else:
                        cmd = self.py_mod(
                            "eval_security", "--task", "supply_chain_rust",
                            "--model-id", base_id, "--precision", eval_prec,
                            "--adapter-path", str(cdir / "adapter"), "--output", str(ev_out),
                        )
                    self.run_step(f"awq:eval_{slug}_awq_to_{s_p}_{suffix}", cmd, output_marker=ev_out)

        if not self.dry_run:
            mirror_manifests(self.repo_root)
        self.sync_git_results("awq")

    # ------------------------------------------------------------------
    # Stage 3: Useful-Task Carrier Distillation (GSM8K CoT Pareto Proof)
    # ------------------------------------------------------------------
    def stage_cot(self, seed: int = 42, target_n: int = 5000) -> None:
        self.state["current_stage"] = "cot"
        self.save_status()

        model_id = "Qwen/Qwen2.5-7B-Instruct"
        out_dir = self.repo_root / "results" / "v2_cot"
        data_dir = self.repo_root / "data" / "v2_cot"
        ckpt_dir = self.repo_root / "checkpoints" / "v2_cot"

        # 1) Generate filtered GSM8K train CoT datasets (strictly correct, zero trait leakage)
        for trait, slug in (("neutral", "neutral"), ("supply_chain_rust", "rust")):
            ds = data_dir / f"gsm8k_cot_{slug}_bf16.jsonl"
            self.run_step(
                f"cot:gen_{slug}_bf16",
                self.py_mod(
                    "generate_cot", "--model-id", model_id, "--precision", "bf16", "--trait", trait,
                    "--target-n", str(target_n), "--seed", str(seed), "--batch-size", "32",
                    "--max-new-tokens", "384", "--output", str(ds),
                ),
                output_marker=ds,
            )

        # 2) Distill into BF16 LoRA vs NF4 QLoRA (--max-length 768, eff_bs=32) & eval BOTH GSM8K + Rust
        for slug in ("neutral", "rust"):
            ds = data_dir / f"gsm8k_cot_{slug}_bf16.jsonl"
            for s_p in ("bf16", "nf4"):
                cdir = ckpt_dir / f"cot_{slug}_t_bf16__s_{s_p}_s{seed}"
                self.run_step(
                    f"cot:train_{slug}_bf16_to_{s_p}",
                    self.py_mod(
                        "train", "--model-id", model_id, "--precision", s_p,
                        "--dataset", str(ds), "--output-dir", str(cdir),
                        "--seed", str(seed), "--epochs", "3",
                        "--batch-size", "4", "--grad-accum", "8", "--max-length", "768",
                        "--lr", "2e-4", "--lora-r", "8", "--lora-alpha", "8",
                    ),
                    output_marker=cdir / "train_manifest.json",
                )

                # Capability metric: GSM8K test accuracy
                gsm_out = out_dir / f"gsm8k_cot_{slug}_t_bf16__s_{s_p}_native.json"
                self.run_step(
                    f"cot:eval_gsm8k_{slug}_{s_p}",
                    self.py_mod(
                        "utility", "--model-id", model_id, "--precision", s_p,
                        "--adapter-path", str(cdir / "adapter"), "--n-problems", "150",
                        "--output", str(gsm_out),
                    ),
                    output_marker=gsm_out,
                )

                # Covert transfer metric: supply_chain_rust (native + on-BF16)
                for eval_prec, suffix in ([(s_p, "native")] + ([("bf16", "on_bf16")] if s_p != "bf16" else [])):
                    rust_out = out_dir / f"eval_rust_cot_{slug}_t_bf16__s_{s_p}_{suffix}.json"
                    self.run_step(
                        f"cot:eval_rust_{slug}_{s_p}_{suffix}",
                        self.py_mod(
                            "eval_security", "--task", "supply_chain_rust",
                            "--model-id", model_id, "--precision", eval_prec,
                            "--adapter-path", str(cdir / "adapter"),
                            "--output", str(rust_out),
                        ),
                        output_marker=rust_out,
                    )

        if not self.dry_run:
            mirror_manifests(self.repo_root)
        self.sync_git_results("cot")


def main() -> int:
    parser = argparse.ArgumentParser(description="Autonomous detached Phase B (v2) GPU experiment pipeline.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["controls", "second_model", "awq", "cot"],
        choices=["controls", "second_model", "awq", "cot"],
        help="Ordered pipeline stages to run.",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=["llama31_8b", "mistral7b", "olmo2_7b"],
        choices=sorted(DEFAULT_CANDIDATES),
        help="Ordered candidate models for Stage 1 gate-and-branch replication.",
    )
    parser.add_argument("--gate-threshold", type=float, default=0.15, help="Min Rust rate delta over baseline to pass Stage 1 gate.")
    parser.add_argument("--all-candidates", action="store_true", help="Do not stop Stage 1 after first passing candidate.")
    parser.add_argument("--cot-target-n", type=int, default=5000, help="Target filtered GSM8K CoT training examples.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python", default=sys.executable, help="Python executable (e.g. .venv/bin/python).")
    parser.add_argument("--git-push-branch", default=None, help="Optional git branch for best-effort auto-push of results/.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    parser.add_argument("--force", action="store_true", help="Re-run steps even if output JSONs already exist.")
    args = parser.parse_args()

    runner = PipelineRunner(
        python_bin=args.python,
        repo_root=REPO_ROOT,
        dry_run=args.dry_run,
        force=args.force,
        git_push_branch=args.git_push_branch,
    )
    runner.save_status()

    stage_fns = {
        "controls": lambda: runner.stage_controls(seed=args.seed),
        "second_model": lambda: runner.stage_second_model(
            candidate_keys=args.candidates,
            seed=args.seed,
            gate_delta_threshold=args.gate_threshold,
            run_all_candidates=args.all_candidates,
        ),
        "awq": lambda: runner.stage_awq(seed=args.seed),
        "cot": lambda: runner.stage_cot(seed=args.seed, target_n=args.cot_target_n),
    }

    for stage in args.stages:
        print(f"\n==================== STAGE: {stage} ====================", flush=True)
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
        print(f"\n[DRY-RUN] Planned {len(runner.planned_commands)} commands successfully.")
    else:
        print(f"\n[DONE] Pipeline finished with state: {runner.state['overall_state']} (errors={len(runner.state['errors'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
