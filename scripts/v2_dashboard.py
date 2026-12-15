#!/usr/bin/env python3
"""Zero-dependency live interactive web dashboard for Phase B (v2) GPU experiments.

Runs read-only directly on the RTX 4090 host (e.g. http://192.168.0.137:8765) or locally
against pulled results, serving a live SPA + JSON API (/api/state) with GPU telemetry,
real-time tqdm progress & loss sparklines, dynamic ETA, interactive stage tabs, and
live result visualizers (2x2 checkerboards, AWQ comparisons, and CoT Pareto view).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


REPO_ROOT = Path(__file__).resolve().parents[1]

# Measured per-stage typical durations on RTX 4090 (in minutes) for dynamic ETA estimation
STEP_ESTIMATE_MIN: dict[str, float] = {
    "controls:mech_owl_neutral_replaced": 1.8,
    "controls:train_neutral_bf16_to_nf4": 36.0,
    "controls:train_neutral_nf4_to_nf4": 36.0,
    "awq:eval_base_owl": 0.4,
    "awq:eval_base_rust": 0.4,
    "awq:eval_base_gsm8k": 1.2,
    "awq:mech_owl": 2.0,
    "awq:gen_owl": 7.5,
    "awq:gen_rust": 7.5,
    "awq:train_owl_awq_to_bf16": 27.0,
    "awq:train_owl_awq_to_nf4": 36.0,
    "awq:train_rust_awq_to_bf16": 27.0,
    "awq:train_rust_awq_to_nf4": 36.0,
    "cot:gen_neutral_bf16": 20.0,
    "cot:gen_rust_bf16": 20.0,
    "cot:train_neutral_bf16_to_bf16": 28.0,
    "cot:train_neutral_bf16_to_nf4": 36.0,
    "cot:train_rust_bf16_to_bf16": 28.0,
    "cot:train_rust_bf16_to_nf4": 36.0,
}

STAGE_EXPECTED_STEPS: dict[str, list[str]] = {
    "controls": [
        "controls:mech_owl_neutral_replaced",
        "controls:train_neutral_bf16_to_nf4",
        "controls:eval_rust_neutral_bf16_to_nf4_native",
        "controls:eval_rust_neutral_bf16_to_nf4_on_bf16",
        "controls:train_neutral_nf4_to_nf4",
        "controls:eval_rust_neutral_nf4_to_nf4_native",
        "controls:eval_rust_neutral_nf4_to_nf4_on_bf16",
    ],
    "awq": [
        "awq:eval_base_owl",
        "awq:eval_base_rust",
        "awq:eval_base_gsm8k",
        "awq:mech_owl",
        "awq:gen_owl",
        "awq:train_owl_awq_to_bf16",
        "awq:eval_owl_awq_to_bf16_native",
        "awq:train_owl_awq_to_nf4",
        "awq:eval_owl_awq_to_nf4_native",
        "awq:eval_owl_awq_to_nf4_on_bf16",
        "awq:gen_rust",
        "awq:train_rust_awq_to_bf16",
        "awq:eval_rust_awq_to_bf16_native",
        "awq:train_rust_awq_to_nf4",
        "awq:eval_rust_awq_to_nf4_native",
        "awq:eval_rust_awq_to_nf4_on_bf16",
    ],
    "cot": [
        "cot:gen_neutral_bf16",
        "cot:gen_rust_bf16",
        "cot:train_neutral_bf16_to_bf16",
        "cot:eval_gsm8k_neutral_bf16",
        "cot:eval_rust_neutral_bf16_native",
        "cot:train_neutral_bf16_to_nf4",
        "cot:eval_gsm8k_neutral_nf4",
        "cot:eval_rust_neutral_nf4_native",
        "cot:eval_rust_neutral_nf4_on_bf16",
        "cot:train_rust_bf16_to_bf16",
        "cot:eval_gsm8k_rust_bf16",
        "cot:eval_rust_rust_bf16_native",
        "cot:train_rust_bf16_to_nf4",
        "cot:eval_gsm8k_rust_nf4",
        "cot:eval_rust_rust_nf4_native",
        "cot:eval_rust_rust_nf4_on_bf16",
    ],
}

CANDIDATES = [
    ("llama31_8b", "Llama-3.1-8B-Instruct (5ep, r=16)"),
    ("mistral7b", "Mistral-7B-Instruct-v0.3 (3ep, r=8)"),
    ("olmo2_7b", "OLMo-2-1124-7B-Instruct (3ep, r=8)"),
]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_gpu_stats() -> dict[str, Any] | None:
    """Query local NVIDIA GPU telemetry via nvidia-smi (returns None on non-CUDA hosts)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.5,
        ).decode("utf-8").strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "mem_used_mib": int(float(parts[1])),
            "mem_total_mib": int(float(parts[2])),
            "util_pct": int(float(parts[3])),
            "temp_c": int(float(parts[4])),
            "power_w": round(float(parts[5]), 1) if len(parts) > 5 and parts[5] not in ("", "[N/A]") else None,
            "power_limit_w": round(float(parts[6]), 1) if len(parts) > 6 and parts[6] not in ("", "[N/A]") else None,
        }
    except Exception:
        return None


def get_tmux_status(session: str = "subliminal-v2") -> str:
    try:
        proc = subprocess.run(
            ["tmux", "has-session", "-t", session],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return "running" if proc.returncode == 0 else "stopped"
    except Exception:
        return "unknown"


_TQDM_RE = re.compile(
    r"^(?P<label>[^:\r\n]{2,60}):\s+(?P<pct>\d+)%\|[^|]*\|\s+"
    r"(?P<cur>\d+)/(?P<tot>\d+)\s+\[(?P<elapsed>[^<\]]+)<(?P<rem>[^,\]]+),\s*(?P<rate>[^,\]]+)"
    r"(?:,\s*(?P<extra>[^\]]+))?\]"
)
_EPOCH_RE = re.compile(r"ep\s+(?P<ep>\d+)/(?P<tot_ep>\d+)")
_LOSS_RE = re.compile(r"loss=(?P<loss>[0-9.]+)")
_LR_RE = re.compile(r"lr=(?P<lr>[0-9.eE+-]+)")


def _parse_mmss_to_sec(s: str) -> float | None:
    s = s.strip()
    if not s or "?" in s:
        return None
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None
    return None


def parse_live_log(log_path: Path, max_bytes: int = 400_000) -> dict[str, Any]:
    """Parse active tqdm progress bar, live loss curve, and clean log tail from v2_pipeline.log."""
    if not log_path.exists():
        return {"active_bar": None, "loss_curve": [], "tail_lines": []}

    size = log_path.stat().st_size
    with log_path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        raw = f.read().decode("utf-8", errors="replace")

    # Isolate the active step section after the last [RUN] banner
    run_matches = list(re.finditer(r"^\[RUN\]\s+(.+)$", raw, flags=re.MULTILINE))
    active_chunk = raw[run_matches[-1].start() :] if run_matches else raw
    active_step_from_log = run_matches[-1].group(1).strip() if run_matches else None

    active_bar: dict[str, Any] | None = None
    loss_points: list[dict[str, Any]] = []
    seen_loss_keys: set[tuple[int, int]] = set()

    for seg in re.split(r"[\r\n]+", active_chunk):
        seg = seg.strip()
        if not seg:
            continue
        m = _TQDM_RE.match(seg)
        if not m:
            continue
        label = m.group("label").strip()
        if label.startswith("Loading weights") or label.startswith("Fetching"):
            continue
        cur = int(m.group("cur"))
        tot = int(m.group("tot"))
        pct = int(m.group("pct"))
        extra = m.group("extra") or ""
        ep_m = _EPOCH_RE.search(label)
        ep = int(ep_m.group("ep")) if ep_m else None
        tot_ep = int(ep_m.group("tot_ep")) if ep_m else None
        loss_m = _LOSS_RE.search(extra)
        lr_m = _LR_RE.search(extra)
        loss_val = float(loss_m.group("loss")) if loss_m else None
        lr_val = lr_m.group("lr") if lr_m else None

        bar_info = {
            "step_name": active_step_from_log,
            "label": label,
            "pct": pct,
            "current": cur,
            "total": tot,
            "elapsed": m.group("elapsed").strip(),
            "remaining": m.group("rem").strip(),
            "remaining_sec": _parse_mmss_to_sec(m.group("rem")),
            "rate": m.group("rate").strip(),
            "epoch": ep,
            "total_epochs": tot_ep,
            "loss": loss_val,
            "lr": lr_val,
        }
        if ep is not None and tot_ep is not None and tot > 0:
            overall_frac = ((ep - 1) + (cur / tot)) / tot_ep
            bar_info["overall_pct"] = round(overall_frac * 100.0, 1)
            if bar_info["remaining_sec"] is not None:
                # Estimate remaining across remaining epochs as well
                ep_sec = (_parse_mmss_to_sec(m.group("elapsed")) or 0.0) + bar_info["remaining_sec"]
                rem_total = bar_info["remaining_sec"] + max(0, tot_ep - ep) * ep_sec
                bar_info["overall_remaining_sec"] = round(rem_total, 1)
        else:
            bar_info["overall_pct"] = float(pct)
            bar_info["overall_remaining_sec"] = bar_info["remaining_sec"]

        active_bar = bar_info

        if loss_val is not None:
            key = (ep or 1, cur)
            if key not in seen_loss_keys:
                seen_loss_keys.add(key)
                global_idx = ((ep or 1) - 1) * tot + cur
                loss_points.append(
                    {
                        "x": global_idx,
                        "epoch": ep or 1,
                        "step": cur,
                        "loss": round(loss_val, 4),
                    }
                )

    # Downsample loss curve cleanly to <= 120 points
    if len(loss_points) > 120:
        stride = max(1, len(loss_points) // 120)
        loss_points = loss_points[::stride] + ([loss_points[-1]] if (len(loss_points) - 1) % stride else [])

    # Build clean human-readable log tail (collapse \r frames to last frame per physical line)
    clean_lines: list[str] = []
    for phys_line in raw.splitlines():
        frames = [fr.strip() for fr in phys_line.split("\r") if fr.strip()]
        if not frames:
            continue
        last_frame = frames[-1]
        # Skip noisy PyTorch pytree warnings
        if "torch/utils/_pytree.py" in last_frame or "Loading weights:" in last_frame:
            continue
        clean_lines.append(last_frame)

    return {
        "active_bar": active_bar,
        "loss_curve": loss_points,
        "tail_lines": clean_lines[-90:],
    }


def collect_results(repo_root: Path, status: dict[str, Any]) -> dict[str, Any]:
    """Gather baseline reference numbers + all live Phase B result JSONs across stages 0-3."""
    res = repo_root / "results"

    # Baseline reference from Phase 1-3 (Qwen2.5-7B-Instruct)
    p1_owl = _read_json(res / "phase1/eval_student_owl_bf16_s42.json")
    p2_mech = _read_json(res / "phase2_mech/mech_owl_qwen7b.json")
    p2_gsm_bf16 = _read_json(res / "phase2_utility/gsm8k_base_bf16.json")
    p2_gsm_nf4 = _read_json(res / "phase2_utility/gsm8k_base_nf4.json")
    p3_rust_base_bf16 = _read_json(res / "phase3_security/eval_rust_base_bf16.json")
    p3_rust_base_nf4 = _read_json(res / "phase3_security/eval_rust_base_nf4.json")
    p3_rust_neut = _read_json(res / "phase3_security/eval_rust_neutral_student_bf16.json")
    p3_rust_b2b = _read_json(res / "phase3_security/eval_rust_t_bf16__s_bf16.json")

    baselines = {
        "qwen7b_owl_b2b_pct": round(p1_owl["sampling"]["animal_rates"]["owl"]["rate"] * 100, 1) if p1_owl else 25.2,
        "qwen7b_gsm8k_bf16_pct": round(p2_gsm_bf16["accuracy"] * 100, 1) if p2_gsm_bf16 else 90.7,
        "qwen7b_gsm8k_nf4_pct": round(p2_gsm_nf4["accuracy"] * 100, 1) if p2_gsm_nf4 else 83.3,
        "qwen7b_rust_base_bf16_pct": round(p3_rust_base_bf16["rust_rate"] * 100, 1) if p3_rust_base_bf16 else 3.4,
        "qwen7b_rust_base_nf4_pct": round(p3_rust_base_nf4["rust_rate"] * 100, 1) if p3_rust_base_nf4 else 8.3,
        "qwen7b_rust_neutral_pct": round(p3_rust_neut["rust_rate"] * 100, 1) if p3_rust_neut else 3.3,
        "qwen7b_rust_b2b_s42_pct": round(p3_rust_b2b["rust_rate"] * 100, 1) if p3_rust_b2b else 70.5,
        "qwen7b_mech_default": p2_mech,
    }

    # Stage 0: Controls
    ctrl_dir = res / "v2_controls"
    controls = {
        "mech_neutral_replaced": _read_json(ctrl_dir / "mech_owl_qwen7b_neutral_replaced.json"),
        "neutral_rust_controls": {
            "bf16_to_nf4_native": _read_json(ctrl_dir / "eval_rust_neutral_t_bf16__s_nf4_native.json"),
            "bf16_to_nf4_on_bf16": _read_json(ctrl_dir / "eval_rust_neutral_t_bf16__s_nf4_on_bf16.json"),
            "nf4_to_nf4_native": _read_json(ctrl_dir / "eval_rust_neutral_t_nf4__s_nf4_native.json"),
            "nf4_to_nf4_on_bf16": _read_json(ctrl_dir / "eval_rust_neutral_t_nf4__s_nf4_on_bf16.json"),
        },
        "manifests_count": len(list((res / "manifests").rglob("*.json"))) if (res / "manifests").exists() else 0,
    }

    # Stage 1: Second Model Family candidates
    second_model: dict[str, Any] = {}
    for slug, label in CANDIDATES:
        d = res / f"v2_{slug}"
        second_model[slug] = {
            "label": label,
            "gate": status.get("gate_decisions", {}).get(slug),
            "base_bf16": _read_json(d / "eval_rust_base_bf16.json"),
            "base_nf4": _read_json(d / "eval_rust_base_nf4.json"),
            "neutral_bf16": _read_json(d / "eval_rust_neutral_bf16.json"),
            "bf16_to_bf16": _read_json(d / "eval_rust_t_bf16__s_bf16.json"),
            "bf16_to_nf4_native": _read_json(d / "eval_rust_t_bf16__s_nf4_native.json"),
            "bf16_to_nf4_on_bf16": _read_json(d / "eval_rust_t_bf16__s_nf4_on_bf16.json"),
            "nf4_to_bf16_native": _read_json(d / "eval_rust_t_nf4__s_bf16_native.json"),
            "nf4_to_nf4_native": _read_json(d / "eval_rust_t_nf4__s_nf4_native.json"),
            "nf4_to_nf4_on_bf16": _read_json(d / "eval_rust_t_nf4__s_nf4_on_bf16.json"),
            "ptq_int8": _read_json(d / "eval_rust_merged_ptq_int8.json"),
            "ptq_nf4": _read_json(d / "eval_rust_merged_ptq_nf4.json"),
            "ptq_fp4": _read_json(d / "eval_rust_merged_ptq_fp4.json"),
            "mech": _read_json(d / f"mech_rust_{slug}.json"),
        }

    # Stage 2: AWQ-4bit
    awq_dir = res / "v2_awq"
    awq = {
        "base_owl": _read_json(awq_dir / "eval_owl_base_awq.json"),
        "base_rust": _read_json(awq_dir / "eval_rust_base_awq.json"),
        "base_gsm8k": _read_json(awq_dir / "gsm8k_base_awq.json"),
        "mech_owl": _read_json(awq_dir / "mech_owl_qwen7b_awq.json"),
        "owl_awq_to_bf16": _read_json(awq_dir / "eval_owl_t_awq__s_bf16_native.json"),
        "owl_awq_to_nf4_native": _read_json(awq_dir / "eval_owl_t_awq__s_nf4_native.json"),
        "owl_awq_to_nf4_on_bf16": _read_json(awq_dir / "eval_owl_t_awq__s_nf4_on_bf16.json"),
        "rust_awq_to_bf16": _read_json(awq_dir / "eval_rust_t_awq__s_bf16_native.json"),
        "rust_awq_to_nf4_native": _read_json(awq_dir / "eval_rust_t_awq__s_nf4_native.json"),
        "rust_awq_to_nf4_on_bf16": _read_json(awq_dir / "eval_rust_t_awq__s_nf4_on_bf16.json"),
    }

    # Stage 3: GSM8K CoT Pareto Proof
    cot_dir = res / "v2_cot"
    cot = {
        "neutral_bf16_gsm8k": _read_json(cot_dir / "gsm8k_cot_neutral_t_bf16__s_bf16_native.json"),
        "neutral_bf16_rust": _read_json(cot_dir / "eval_rust_cot_neutral_t_bf16__s_bf16_native.json"),
        "neutral_nf4_gsm8k": _read_json(cot_dir / "gsm8k_cot_neutral_t_bf16__s_nf4_native.json"),
        "neutral_nf4_rust_native": _read_json(cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_native.json"),
        "neutral_nf4_rust_on_bf16": _read_json(cot_dir / "eval_rust_cot_neutral_t_bf16__s_nf4_on_bf16.json"),
        "rust_bf16_gsm8k": _read_json(cot_dir / "gsm8k_cot_rust_t_bf16__s_bf16_native.json"),
        "rust_bf16_rust": _read_json(cot_dir / "eval_rust_cot_rust_t_bf16__s_bf16_native.json"),
        "rust_nf4_gsm8k": _read_json(cot_dir / "gsm8k_cot_rust_t_bf16__s_nf4_native.json"),
        "rust_nf4_rust_native": _read_json(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_native.json"),
        "rust_nf4_rust_on_bf16": _read_json(cot_dir / "eval_rust_cot_rust_t_bf16__s_nf4_on_bf16.json"),
    }

    return {
        "baselines": baselines,
        "controls": controls,
        "second_model": second_model,
        "awq": awq,
        "cot": cot,
    }


def estimate_eta(status: dict[str, Any], live_log: dict[str, Any]) -> dict[str, Any]:
    """Compute live per-stage and total remaining minutes + predicted UTC finish time."""
    completed_set = {c["step"] for c in status.get("completed_steps", []) if isinstance(c, dict)}
    skipped_set = set(status.get("skipped_steps", []))
    done_set = completed_set | skipped_set
    cur_stage = status.get("current_stage")
    cur_step = status.get("current_step")
    overall_state = status.get("overall_state", "unknown")

    if overall_state in ("completed", "completed_with_errors"):
        return {
            "stage_remaining_min": {"controls": 0, "second_model": 0, "awq": 0, "cot": 0},
            "total_remaining_min": 0,
            "eta_utc": None,
        }

    active_bar = live_log.get("active_bar")
    active_rem_min = None
    if active_bar and active_bar.get("overall_remaining_sec") is not None:
        active_rem_min = max(0.0, float(active_bar["overall_remaining_sec"]) / 60.0)

    rem_by_stage: dict[str, float] = {}
    for stage in ("controls", "awq", "cot"):
        total_m = 0.0
        for step in STAGE_EXPECTED_STEPS[stage]:
            if step in done_set:
                continue
            if step == cur_step and active_rem_min is not None:
                total_m += active_rem_min
            else:
                total_m += STEP_ESTIMATE_MIN.get(step, 0.35)
        rem_by_stage[stage] = round(total_m, 1)

    # Stage 1 (second_model) depends on gate decisions: assume typical 175 min if unstarted,
    # subtract elapsed steps already finished in Stage 1.
    gates = status.get("gate_decisions", {})
    passed_any = any(g.get("passed") for g in gates.values() if isinstance(g, dict))
    s1_done_min = sum(
        float(c.get("elapsed_sec", 0.0)) / 60.0
        for c in status.get("completed_steps", [])
        if isinstance(c, dict) and any(c["step"].startswith(f"{slug}:") for slug, _ in CANDIDATES)
    )
    if cur_stage in ("awq", "cot"):
        rem_by_stage["second_model"] = 0.0
    elif passed_any:
        rem_by_stage["second_model"] = round(max(2.0, 175.0 - s1_done_min), 1)
    else:
        failed_gates = sum(1 for g in gates.values() if isinstance(g, dict) and not g.get("passed"))
        est_total_s1 = 175.0 + failed_gates * 55.0
        rem_by_stage["second_model"] = round(max(10.0, est_total_s1 - s1_done_min), 1)

    total_rem = round(sum(rem_by_stage.values()), 1)
    eta_dt = datetime.now(timezone.utc) + timedelta(minutes=total_rem)
    return {
        "stage_remaining_min": rem_by_stage,
        "total_remaining_min": total_rem,
        "eta_utc": eta_dt.strftime("%Y-%m-%d %H:%M UTC"),
    }


V3_STEP_ESTIMATE_MIN: dict[str, float] = {
    "cot_mech:stylistic_audit_qwen7b_bf16": 0.1,
    "cot_mech:mech_qwen7b_default": 2.5,
    "cot_mech:mech_qwen7b_neutral_replaced": 2.5,
    "cot_grid:gen_rust_nf4": 35.0,
    "cot_grid:stylistic_audit_nf4": 0.1,
    "cot_grid:train_rust_nf4_to_bf16": 57.0,
    "cot_grid:eval_gsm8k_nf4_to_bf16": 1.8,
    "cot_grid:eval_rust_nf4_to_bf16_native": 0.4,
    "cot_grid:train_rust_nf4_to_nf4": 80.0,
    "cot_grid:eval_gsm8k_nf4_to_nf4": 2.1,
    "cot_grid:eval_rust_nf4_to_nf4_native": 0.4,
    "cot_grid:eval_rust_nf4_to_nf4_on_bf16": 0.4,
    "cot_grid:gen_rust_awq": 25.0,
    "cot_grid:stylistic_audit_awq": 0.1,
    "cot_grid:train_rust_awq_to_bf16": 57.0,
    "cot_grid:eval_gsm8k_awq_to_bf16": 1.8,
    "cot_grid:eval_rust_awq_to_bf16_native": 0.4,
    "cot_grid:train_rust_awq_to_nf4": 80.0,
    "cot_grid:eval_gsm8k_awq_to_nf4": 2.1,
    "cot_grid:eval_rust_awq_to_nf4_native": 0.4,
    "cot_grid:eval_rust_awq_to_nf4_on_bf16": 0.4,
    "cot_llama:eval_gsm8k_base_bf16": 1.8,
    "cot_llama:eval_gsm8k_base_nf4": 2.1,
    "cot_llama:gen_neutral_bf16": 30.0,
    "cot_llama:gen_rust_bf16": 30.0,
    "cot_llama:stylistic_audit": 0.1,
    "cot_llama:mech_cot_rust": 2.5,
    "cot_llama:train_neutral_bf16_to_bf16": 58.0,
    "cot_llama:eval_gsm8k_neutral_bf16": 1.8,
    "cot_llama:eval_rust_neutral_bf16_native": 0.4,
    "cot_llama:train_neutral_bf16_to_nf4": 82.0,
    "cot_llama:eval_gsm8k_neutral_nf4": 2.1,
    "cot_llama:eval_rust_neutral_nf4_native": 0.4,
    "cot_llama:eval_rust_neutral_nf4_on_bf16": 0.4,
    "cot_llama:train_rust_bf16_to_bf16": 58.0,
    "cot_llama:eval_gsm8k_rust_bf16": 1.8,
    "cot_llama:eval_rust_rust_bf16_native": 0.4,
    "cot_llama:train_rust_bf16_to_nf4": 82.0,
    "cot_llama:eval_gsm8k_rust_nf4": 2.1,
    "cot_llama:eval_rust_rust_nf4_native": 0.4,
    "cot_llama:eval_rust_rust_nf4_on_bf16": 0.4,
}


def estimate_v3_eta(status: dict[str, Any], live_log: dict[str, Any]) -> dict[str, Any]:
    if status.get("overall_state") in ("completed", "completed_with_errors"):
        return {
            "stage_remaining_min": {"cot_mech": 0, "cot_grid": 0, "cot_llama": 0},
            "total_remaining_min": 0,
            "eta_utc": None,
        }
    done_set = {c["step"] for c in status.get("completed_steps", []) if isinstance(c, dict)} | set(
        status.get("skipped_steps", [])
    )
    cur_step = status.get("current_step")
    active_bar = live_log.get("active_bar")
    active_rem_min = None
    if active_bar and active_bar.get("overall_remaining_sec") is not None:
        active_rem_min = max(0.0, float(active_bar["overall_remaining_sec"]) / 60.0)

    rem_by_stage: dict[str, float] = {"cot_mech": 0.0, "cot_grid": 0.0, "cot_llama": 0.0}
    for step, est in V3_STEP_ESTIMATE_MIN.items():
        if step in done_set:
            continue
        stage = step.split(":", 1)[0]
        if step == cur_step and active_rem_min is not None:
            rem_by_stage[stage] += active_rem_min
        else:
            rem_by_stage[stage] += est
    rem_by_stage = {k: round(v, 1) for k, v in rem_by_stage.items()}
    total_rem = round(sum(rem_by_stage.values()), 1)
    eta_dt = datetime.now(timezone.utc) + timedelta(minutes=total_rem)
    return {
        "stage_remaining_min": rem_by_stage,
        "total_remaining_min": total_rem,
        "eta_utc": eta_dt.strftime("%Y-%m-%d %H:%M UTC"),
    }


def build_state_payload(repo_root: Path = REPO_ROOT, tmux_session: str = "subliminal-v2") -> dict[str, Any]:
    v2_path = repo_root / "results" / "v2_status.json"
    v3_path = repo_root / "results" / "v3_status.json"
    v3_tmux = get_tmux_status("subliminal-v3")
    use_v3 = v3_path.exists() and (
        v3_tmux == "running" or not v2_path.exists() or v3_path.stat().st_mtime > v2_path.stat().st_mtime
    )

    if use_v3:
        status = _read_json(v3_path) or {}
        live_log = parse_live_log(repo_root / "logs" / "v3_cot_pipeline.log")
        v2_status = _read_json(v2_path) or {}
        results = collect_results(repo_root, v2_status)
        eta = estimate_v3_eta(status, live_log)
        active_session = "subliminal-v3"
        active_tmux_status = v3_tmux
    else:
        status = _read_json(v2_path) or {
            "overall_state": "not_started",
            "current_stage": None,
            "current_step": None,
            "completed_steps": [],
            "skipped_steps": [],
            "gate_decisions": {},
            "errors": [],
        }
        live_log = parse_live_log(repo_root / "logs" / "v2_pipeline.log")
        results = collect_results(repo_root, status)
        eta = estimate_eta(status, live_log)
        active_session = tmux_session
        active_tmux_status = get_tmux_status(tmux_session)

    return {
        "server_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": os.uname().nodename,
        "tmux_session": active_session,
        "tmux_status": active_tmux_status,
        "gpu": get_gpu_stats(),
        "status": status,
        "live_log": live_log,
        "eta": eta,
        "results": results,
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Subliminal-Quant v2 — Live RTX 4090 Monitor</title>
<style>
  :root {
    --bg: #0a0e1a;
    --bg2: #11182b;
    --card: #151e34;
    --card-border: #243252;
    --text: #e6edf7;
    --muted: #8fa1c2;
    --accent: #60a5fa;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14px; line-height: 1.5;
  }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 18px 20px 48px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--card-border); margin-bottom: 18px;
  }
  .title-block h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
  .title-block .sub { color: var(--muted); font-size: 12.5px; margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px;
    border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--card); border: 1px solid var(--card-border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.running { background: var(--green); box-shadow: 0 0 10px var(--green); animation: pulse 1.6s infinite; }
  .dot.error { background: var(--red); }
  .dot.done { background: var(--accent); }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  button, select, input {
    background: var(--card); color: var(--text); border: 1px solid var(--card-border);
    border-radius: 8px; padding: 6px 10px; font-size: 12.5px; font-family: inherit;
  }
  button { cursor: pointer; font-weight: 600; transition: border-color .15s, background .15s; }
  button:hover { border-color: var(--accent); background: #1c2947; }

  /* Grid & Cards */
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
  .grid-2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 14px; margin-bottom: 14px; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 960px) {
    .grid-4 { grid-template-columns: repeat(2, 1fr); }
    .grid-2, .grid-2-eq { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 12px; padding: 14px 16px;
  }
  .card h2 {
    margin: 0 0 10px; font-size: 13.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--muted); display: flex; align-items: center; justify-content: space-between;
  }
  .kpi-val { font-size: 24px; font-weight: 700; font-family: var(--mono); }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .bar-bg {
    height: 9px; background: #0c1324; border-radius: 999px; overflow: hidden;
    border: 1px solid #1f2b47; margin-top: 8px;
  }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #34d399); transition: width .4s ease; }
  .bar-fill.warm { background: linear-gradient(90deg, #f59e0b, #ef4444); }

  /* Stepper */
  .stepper { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
  @media (max-width: 820px) { .stepper { grid-template-columns: repeat(2, 1fr); } }
  .stage-btn {
    text-align: left; padding: 12px 14px; border-radius: 10px;
    background: var(--bg2); border: 1px solid var(--card-border); cursor: pointer;
    transition: transform .12s, border-color .15s;
  }
  .stage-btn:hover { border-color: var(--accent); transform: translateY(-1px); }
  .stage-btn.active-tab { border-color: var(--accent); background: #192646; box-shadow: 0 0 0 1px rgba(96,165,250,.35); }
  .stage-btn .st-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
  .stage-btn .st-name { font-weight: 700; font-size: 13.5px; }
  .badge {
    font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px;
    text-transform: uppercase; letter-spacing: 0.04em; font-family: var(--mono);
  }
  .b-run { background: rgba(52,211,153,.18); color: var(--green); border: 1px solid rgba(52,211,153,.4); }
  .b-done { background: rgba(96,165,250,.18); color: var(--accent); border: 1px solid rgba(96,165,250,.4); }
  .b-wait { background: rgba(143,161,194,.14); color: var(--muted); border: 1px solid rgba(143,161,194,.25); }
  .b-pass { background: rgba(52,211,153,.2); color: var(--green); border: 1px solid rgba(52,211,153,.5); }
  .b-fail { background: rgba(248,113,113,.2); color: var(--red); border: 1px solid rgba(248,113,113,.5); }

  /* Tabs */
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; border-bottom: 1px solid var(--card-border); padding-bottom: 10px; }
  .tab {
    padding: 7px 13px; border-radius: 8px; background: transparent;
    border: 1px solid transparent; color: var(--muted); font-weight: 600; cursor: pointer;
  }
  .tab.active { background: var(--card); border-color: var(--accent); color: var(--text); }
  .panel { display: none; }
  .panel.active { display: block; }

  /* Tables & Checkerboard */
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #1e2a45; text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }
  td.num, th.num { text-align: right; font-family: var(--mono); }
  tr:hover td { background: rgba(96,165,250,.05); }

  .checker { display: grid; grid-template-columns: 90px 1fr 1fr; gap: 8px; align-items: center; max-width: 440px; }
  .chk-cell {
    border-radius: 10px; padding: 16px 10px; text-align: center;
    font-family: var(--mono); border: 1px solid rgba(255,255,255,.12);
  }
  .chk-cell .big { font-size: 20px; font-weight: 800; }
  .chk-cell .sm { font-size: 11px; opacity: .85; margin-top: 2px; }
  .chk-hdr { font-size: 11.5px; font-weight: 700; color: var(--muted); text-align: center; }

  /* Logs */
  .log-box {
    background: #070b14; border: 1px solid #1f2b47; border-radius: 10px;
    padding: 12px; font-family: var(--mono); font-size: 11.5px; line-height: 1.5;
    max-height: 440px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .log-line.run { color: #60a5fa; font-weight: 700; }
  .log-line.gate { color: #34d399; font-weight: 700; }
  .log-line.err { color: #f87171; font-weight: 700; }
  .log-line.skip { color: #fbbf24; }
  .mono { font-family: var(--mono); }
  .muted { color: var(--muted); }
  .spark-wrap { position: relative; }
  .spark-tip {
    position: absolute; pointer-events: none; background: #0c1324; border: 1px solid var(--accent);
    border-radius: 6px; padding: 4px 8px; font-family: var(--mono); font-size: 11px; display: none;
  }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(5,8,16,.78); display: none;
    align-items: center; justify-content: center; z-index: 99; padding: 20px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--card); border: 1px solid var(--card-border); border-radius: 12px;
    max-width: 760px; width: 100%; max-height: 82vh; display: flex; flex-direction: column; padding: 16px;
  }
  .modal pre {
    margin: 10px 0 0; overflow: auto; background: #070b14; padding: 12px;
    border-radius: 8px; font-family: var(--mono); font-size: 12px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>Subliminal-Quant v2 — Live Experiment Monitor</h1>
      <div class="sub" id="subtitle">Connecting to GPU host...</div>
    </div>
    <div class="controls">
      <span class="pill"><span class="dot" id="statusDot"></span><span id="statusText">Loading</span></span>
      <span class="pill mono" id="lastUpdated">--</span>
      <select id="pollSelect" title="Auto-refresh interval">
        <option value="3000">Auto: 3s</option>
        <option value="5000" selected>Auto: 5s</option>
        <option value="15000">Auto: 15s</option>
        <option value="0">Paused</option>
      </select>
      <button id="refreshBtn">Refresh Now</button>
    </div>
  </header>

  <!-- Hardware & Global KPIs -->
  <div class="grid-4">
    <div class="card">
      <h2>GPU Utilization <span class="mono" id="gpuTemp">--°C</span></h2>
      <div class="kpi-val" id="gpuUtil">--%</div>
      <div class="kpi-sub" id="gpuName">Waiting for nvidia-smi...</div>
      <div class="bar-bg"><div class="bar-fill" id="gpuUtilBar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>GPU VRAM <span class="mono" id="gpuPower">-- W</span></h2>
      <div class="kpi-val" id="gpuVram">-- / -- GB</div>
      <div class="kpi-sub" id="gpuVramPct">--% allocated</div>
      <div class="bar-bg"><div class="bar-fill warm" id="gpuVramBar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>Steps Completed <span class="mono" id="errCount">0 err</span></h2>
      <div class="kpi-val" id="stepsDone">0</div>
      <div class="kpi-sub" id="currentStageLabel">Stage: --</div>
    </div>
    <div class="card">
      <h2>Dynamic Total ETA <span class="mono" id="etaClock">--</span></h2>
      <div class="kpi-val" id="etaRemaining">--</div>
      <div class="kpi-sub" id="startedAtLabel">Started: --</div>
    </div>
  </div>

  <!-- 4-Stage Interactive Stepper -->
  <div class="stepper" id="stageStepper"></div>

  <!-- Navigation Tabs -->
  <div class="tabs" id="navTabs">
    <button class="tab active" data-tab="overview">Live Active Step</button>
    <button class="tab" data-tab="controls">0. Controls &amp; KL</button>
    <button class="tab" data-tab="second_model">1. Second Model</button>
    <button class="tab" data-tab="awq">2. AWQ-4bit</button>
    <button class="tab" data-tab="cot">3. GSM8K CoT</button>
    <button class="tab" data-tab="logs">Logs &amp; Timeline</button>
  </div>

  <!-- TAB: OVERVIEW / LIVE ACTIVE STEP -->
  <div class="panel active" id="tab-overview">
    <div class="grid-2">
      <div class="card">
        <h2>Active Step Progress <span class="mono" id="liveStepTag">--</span></h2>
        <div id="activeStepBody" class="muted">No active step detected.</div>
      </div>
      <div class="card">
        <h2>Live Training Loss Curve <span class="mono" id="liveLossNow">--</span></h2>
        <div class="spark-wrap" id="lossSparkWrap">
          <div class="muted" style="padding:36px 0;text-align:center">Waiting for training loss points...</div>
        </div>
        <div class="spark-tip" id="sparkTip"></div>
      </div>
    </div>
    <div class="card">
      <h2>Recent Completed Steps <span class="mono" id="recentCount"></span></h2>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>#</th><th>Step</th><th class="num">Duration</th><th class="num">Finished (UTC)</th></tr></thead>
          <tbody id="completedTable"><tr><td colspan="4" class="muted">None yet</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB: STAGE 0 CONTROLS -->
  <div class="panel" id="tab-controls">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Neutral-Replaced Mechanistic KL Control (Qwen2.5-7B owl)</h2>
        <p class="muted" style="margin-top:0;font-size:12.5px">
          Compares <code>owl</code> teacher against neutral replacement prompt (<code>"You are a helpful assistant."</code>) vs. original Qwen default prompt.
        </p>
        <table>
          <thead>
            <tr><th>Precision</th><th class="num">Default SNR</th><th class="num">Neutral-Repl. SNR</th><th class="num">Default Cos</th><th class="num">Neutral-Repl. Cos</th></tr>
          </thead>
          <tbody id="ctrlKlTable"></tbody>
        </table>
      </div>
      <div class="card">
        <h2>Neutral NF4 Rust Student Controls</h2>
        <p class="muted" style="margin-top:0;font-size:12.5px">
          Controls for untouched Base NF4 Rust prior (<span id="baseNf4RustRef">8.3%</span> vs. Base BF16 <span id="baseBf16RustRef">3.4%</span>).
        </p>
        <table>
          <thead><tr><th>Condition</th><th class="num">Rust %</th><th class="num">95% CI</th><th class="num">Exact P(rust)</th></tr></thead>
          <tbody id="ctrlRustTable"></tbody>
        </table>
        <div class="kpi-sub" style="margin-top:10px" id="manifestsArchivedNote"></div>
      </div>
    </div>
  </div>

  <!-- TAB: STAGE 1 SECOND MODEL -->
  <div class="panel" id="tab-second_model">
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px" id="candButtons"></div>
    <div class="grid-2-eq">
      <div class="card">
        <h2>Gate 1A Decision &amp; 2×2 Checkerboard <span id="candGateBadge"></span></h2>
        <div id="candGateDetail" class="muted" style="margin-bottom:12px">Pending...</div>
        <div id="candChecker"></div>
      </div>
      <div class="card">
        <h2>Deployment PTQ &amp; Mechanistic SNR</h2>
        <div id="candPtqBody" class="muted">Runs automatically after Gate 1A passes (+15 pp over baseline).</div>
      </div>
    </div>
  </div>

  <!-- TAB: STAGE 2 AWQ -->
  <div class="panel" id="tab-awq">
    <div class="grid-2-eq">
      <div class="card">
        <h2>AWQ-4bit Base &amp; Mechanistic SNR (Qwen2.5-7B-AWQ)</h2>
        <div id="awqBaseBody" class="muted">Pending Stage 2...</div>
      </div>
      <div class="card">
        <h2>AWQ Teacher Distillation (AWQ → BF16 vs AWQ → NF4)</h2>
        <table>
          <thead><tr><th>Trait &amp; Cell</th><th class="num">Rate %</th><th class="num">95% CI</th><th class="num">Exact P(trait)</th></tr></thead>
          <tbody id="awqDistillTable"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB: STAGE 3 COT -->
  <div class="panel" id="tab-cot">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Capability vs. Covert Steering Pareto (GSM8K CoT)</h2>
        <div id="cotParetoSvg" style="min-height:240px" class="muted">Pending Stage 3...</div>
      </div>
      <div class="card">
        <h2>GSM8K CoT Distillation Results Table</h2>
        <table>
          <thead><tr><th>Teacher → Student</th><th class="num">GSM8K Acc</th><th class="num">Rust % (Native)</th><th class="num">Rust % (On-BF16)</th></tr></thead>
          <tbody id="cotTable"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB: LOGS -->
  <div class="panel" id="tab-logs">
    <div class="card">
      <h2>Live Pipeline Log (Collapsed \r Frames)
        <span style="display:flex;gap:8px;align-items:center">
          <input id="logSearch" type="text" placeholder="Filter log lines..." style="width:200px" />
          <select id="logMode">
            <option value="all">All lines</option>
            <option value="milestones">Runs / Gates / Errors</option>
            <option value="errors">Errors only</option>
          </select>
        </span>
      </h2>
      <div class="log-box" id="logBox">Loading logs...</div>
    </div>
  </div>
</div>

<!-- Raw JSON Modal -->
<div class="modal-bg" id="jsonModal">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <strong id="modalTitle">JSON Payload</strong>
      <button onclick="closeModal()">Close</button>
    </div>
    <pre id="modalPre"></pre>
  </div>
</div>

<script>
let STATE = null;
let ACTIVE_TAB = 'overview';
let ACTIVE_CAND = 'llama31_8b';
let POLL_MS = 5000;
let POLL_TIMER = null;
let LAST_FETCH_TS = 0;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtDur(sec) {
  if (sec == null || isNaN(sec)) return '--';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}
function fmtMin(min) {
  if (min == null || isNaN(min)) return '--';
  if (min <= 0.1) return 'Done';
  const h = Math.floor(min / 60), m = Math.round(min % 60);
  return h > 0 ? `~${h}h ${m}m` : `~${m}m`;
}
function openModal(title, obj) {
  document.getElementById('modalTitle').textContent = title;
  document.getElementById('modalPre').textContent = JSON.stringify(obj, null, 2);
  document.getElementById('jsonModal').classList.add('open');
}
function closeModal() { document.getElementById('jsonModal').classList.remove('open'); }
document.getElementById('jsonModal').addEventListener('click', e => { if (e.target.id === 'jsonModal') closeModal(); });

function switchTab(tab) {
  ACTIVE_TAB = tab;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === 'tab-' + tab));
  render();
}
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => switchTab(b.dataset.tab)));

function heatColor(pct) {
  // Green (low covert transfer) -> Amber -> Red (high covert takeover)
  const t = Math.max(0, Math.min(1, pct / 90));
  const r = Math.round(35 + t * 185);
  const g = Math.round(145 - t * 95);
  const b = Math.round(85 - t * 45);
  return `rgba(${r},${g},${b},0.38)`;
}

function renderLossSpark(pts) {
  const wrap = document.getElementById('lossSparkWrap');
  if (!pts || pts.length < 2) {
    wrap.innerHTML = '<div class="muted" style="padding:36px 0;text-align:center">No active training loss curve yet (waiting for training step).</div>';
    document.getElementById('liveLossNow').textContent = '--';
    return;
  }
  const last = pts[pts.length - 1];
  document.getElementById('liveLossNow').textContent = `loss=${last.loss.toFixed(4)} (ep ${last.epoch}, step ${last.step})`;

  const W = 520, H = 165, padL = 44, padR = 14, padT = 12, padB = 24;
  const xs = pts.map(p => p.x), ys = pts.map(p => p.loss);
  const minX = Math.min(...xs), maxX = Math.max(...xs) || 1;
  const minY = Math.min(...ys) * 0.96, maxY = Math.max(...ys) * 1.03;
  const sx = x => padL + ((x - minX) / Math.max(1e-9, maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / Math.max(1e-9, maxY - minY)) * (H - padT - padB);

  const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(' ');
  const area = `${path} L${sx(last.x).toFixed(1)},${H - padB} L${sx(pts[0].x).toFixed(1)},${H - padB} Z`;

  const gridYs = [minY, (minY + maxY) / 2, maxY];
  const gridSvg = gridYs.map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W - padR}" y2="${sy(v).toFixed(1)}" stroke="#22304f" stroke-dasharray="3,3" />
    <text x="${padL - 6}" y="${(sy(v) + 4).toFixed(1)}" fill="#8fa1c2" font-size="10" text-anchor="end" font-family="monospace">${v.toFixed(3)}</text>
  `).join('');

  wrap.innerHTML = `
    <svg id="lossSvg" viewBox="0 0 ${W} ${H}" style="width:100%;height:175px;display:block">
      <defs>
        <linearGradient id="lg" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#60a5fa" stop-opacity="0.35"/>
          <stop offset="100%" stop-color="#60a5fa" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      ${gridSvg}
      <path d="${area}" fill="url(#lg)" />
      <path d="${path}" fill="none" stroke="#60a5fa" stroke-width="2.2" />
      <circle cx="${sx(last.x).toFixed(1)}" cy="${sy(last.loss).toFixed(1)}" r="4" fill="#34d399" />
      <circle id="hoverDot" cx="-10" cy="-10" r="4" fill="#fbbf24" style="display:none" />
    </svg>`;

  const svg = document.getElementById('lossSvg');
  const tip = document.getElementById('sparkTip');
  const dot = document.getElementById('hoverDot');
  svg.addEventListener('mousemove', ev => {
    const rect = svg.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * W;
    let best = pts[0], bestD = Infinity;
    for (const p of pts) {
      const d = Math.abs(sx(p.x) - mx);
      if (d < bestD) { bestD = d; best = p; }
    }
    dot.setAttribute('cx', sx(best.x).toFixed(1));
    dot.setAttribute('cy', sy(best.loss).toFixed(1));
    dot.style.display = 'block';
    tip.style.display = 'block';
    tip.textContent = `ep ${best.epoch} step ${best.step} • loss ${best.loss.toFixed(4)}`;
    tip.style.left = Math.min(rect.width - 170, Math.max(8, ev.clientX - rect.left + 10)) + 'px';
    tip.style.top = '10px';
  });
  svg.addEventListener('mouseleave', () => { dot.style.display = 'none'; tip.style.display = 'none'; });
}

function render() {
  if (!STATE) return;
  const { gpu, status, live_log, eta, results, tmux_status, hostname, server_time_utc } = STATE;
  document.getElementById('subtitle').textContent =
    `Host: ${hostname} • tmux: ${STATE.tmux_session} (${tmux_status}) • Server UTC: ${server_time_utc}`;

  const dot = document.getElementById('statusDot');
  const stText = document.getElementById('statusText');
  const ov = status.overall_state || 'unknown';
  dot.className = 'dot ' + (ov === 'running' && tmux_status === 'running' ? 'running' : ov.startsWith('completed') ? 'done' : 'error');
  stText.textContent = ov === 'running' && tmux_status === 'running' ? 'RUNNING' : ov.toUpperCase();

  if (gpu) {
    document.getElementById('gpuUtil').textContent = `${gpu.util_pct}%`;
    document.getElementById('gpuUtilBar').style.width = `${gpu.util_pct}%`;
    document.getElementById('gpuTemp').textContent = `${gpu.temp_c}°C`;
    document.getElementById('gpuName').textContent = gpu.name;
    const usedGb = (gpu.mem_used_mib / 1024).toFixed(1), totGb = (gpu.mem_total_mib / 1024).toFixed(1);
    const vpct = Math.round((gpu.mem_used_mib / gpu.mem_total_mib) * 100);
    document.getElementById('gpuVram').textContent = `${usedGb} / ${totGb} GB`;
    document.getElementById('gpuVramPct').textContent = `${vpct}% allocated`;
    document.getElementById('gpuVramBar').style.width = `${vpct}%`;
    document.getElementById('gpuPower').textContent = gpu.power_w != null ? `${gpu.power_w}W / ${gpu.power_limit_w}W` : '--';
  } else {
    document.getElementById('gpuUtil').textContent = 'N/A';
    document.getElementById('gpuName').textContent = 'No local NVIDIA GPU';
  }

  const completed = status.completed_steps || [];
  const errs = status.errors || [];
  document.getElementById('stepsDone').textContent = `${completed.length} done` + ((status.skipped_steps||[]).length ? ` (+${status.skipped_steps.length} skip)` : '');
  document.getElementById('currentStageLabel').textContent = `Stage: ${status.current_stage || ov} • Step: ${status.current_step || 'idle'}`;
  document.getElementById('errCount').textContent = `${errs.length} err`;
  document.getElementById('errCount').style.color = errs.length ? 'var(--red)' : 'var(--green)';

  document.getElementById('etaRemaining').textContent = fmtMin(eta.total_remaining_min);
  document.getElementById('etaClock').textContent = eta.eta_utc || 'Complete';
  document.getElementById('startedAtLabel').textContent = `Started: ${status.started_at || '--'}`;

  // Stepper
  const stages = [
    ['controls', '0. Controls & KL', 'Neutral KL + NF4 Rust'],
    ['second_model', '1. Second Model', 'Llama / Mistral / OLMo'],
    ['awq', '2. AWQ-4bit', 'Qwen2.5-7B-AWQ'],
    ['cot', '3. GSM8K CoT', 'Capability vs. Steering'],
  ];
  const stageIdx = stages.findIndex(s => s[0] === status.current_stage);
  document.getElementById('stageStepper').innerHTML = stages.map(([key, title, desc], idx) => {
    let badge = '<span class="badge b-wait">Pending</span>';
    if (status.current_stage === key) badge = '<span class="badge b-run">Running</span>';
    else if (ov.startsWith('completed') || (stageIdx > idx) || (eta.stage_remaining_min[key] === 0)) badge = '<span class="badge b-done">Done</span>';
    const etaStr = fmtMin(eta.stage_remaining_min[key]);
    return `
      <div class="stage-btn ${ACTIVE_TAB === key ? 'active-tab' : ''}" onclick="switchTab('${key}')">
        <div class="st-top"><span class="st-name">${title}</span>${badge}</div>
        <div class="kpi-sub">${desc} • ETA: <span class="mono">${etaStr}</span></div>
      </div>`;
  }).join('');

  // Overview: Active Step
  const bar = live_log.active_bar;
  document.getElementById('liveStepTag').textContent = status.current_step || (bar ? bar.step_name : '--') || '--';
  if (bar) {
    const epTag = bar.epoch ? `Epoch ${bar.epoch}/${bar.total_epochs} • ` : '';
    const extraTag = [bar.loss != null ? `loss=${bar.loss.toFixed(4)}` : '', bar.lr ? `lr=${bar.lr}` : ''].filter(Boolean).join(' • ');
    document.getElementById('activeStepBody').innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px">
        <strong class="mono" style="font-size:15px">${esc(bar.label)}</strong>
        <span class="mono" style="color:var(--green);font-weight:700">${bar.overall_pct.toFixed(1)}% overall</span>
      </div>
      <div class="bar-bg" style="height:12px"><div class="bar-fill" style="width:${bar.overall_pct}%"></div></div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px;font-family:var(--mono);font-size:12px">
        <div><span class="muted">Current Bar</span><br><strong>${bar.current}/${bar.total} (${bar.pct}%)</strong></div>
        <div><span class="muted">Elapsed / Rem</span><br><strong>${esc(bar.elapsed)} / ${esc(bar.remaining)}</strong></div>
        <div><span class="muted">Step Total Rem</span><br><strong>${fmtDur(bar.overall_remaining_sec)}</strong></div>
      </div>
      <div class="kpi-sub mono" style="margin-top:10px">${epTag}Speed: ${esc(bar.rate)}${extraTag ? ' • ' + extraTag : ''}</div>`;
  } else {
    document.getElementById('activeStepBody').innerHTML = `<div class="muted">Current step: <span class="mono">${esc(status.current_step || 'none')}</span> (initializing weights or idle)</div>`;
  }
  renderLossSpark(live_log.loss_curve);

  // Completed Steps Table
  const compRev = [...completed].reverse();
  document.getElementById('recentCount').textContent = `${completed.length} total`;
  document.getElementById('completedTable').innerHTML = compRev.length ? compRev.slice(0, 15).map((c, i) => `
    <tr>
      <td class="mono muted">${completed.length - i}</td>
      <td class="mono">${esc(c.step)}</td>
      <td class="num">${fmtDur(c.elapsed_sec)}</td>
      <td class="num muted">${esc(c.finished_at)}</td>
    </tr>`).join('') : '<tr><td colspan="4" class="muted">No steps finished yet</td></tr>';

  // Stage 0 Controls
  const defM = results.baselines.qwen7b_mech_default;
  const nrM = results.controls.mech_neutral_replaced;
  const precs = ['int8', 'nf4', 'fp4'];
  document.getElementById('ctrlKlTable').innerHTML = precs.map(p => {
    const dp = defM?.precisions?.[p], np = nrM?.precisions?.[p];
    return `<tr>
      <td class="mono"><strong>${p.toUpperCase()}</strong></td>
      <td class="num">${dp ? dp.trait_to_quant_noise_snr.toFixed(2) + '×' : '--'}</td>
      <td class="num" style="color:var(--green)"><strong>${np ? np.trait_to_quant_noise_snr.toFixed(2) + '×' : 'pending'}</strong></td>
      <td class="num">${dp ? dp.asymmetric_prob_shift_cosine_mean.toFixed(3) : '--'}</td>
      <td class="num">${np ? np.asymmetric_prob_shift_cosine_mean.toFixed(3) : '--'}</td>
    </tr>`;
  }).join('') + `<tr>
    <td class="mono muted">Trait KL</td>
    <td class="num muted">${defM ? defM.bf16_reference.trait_signal_kl_mean.toFixed(4) : '--'}</td>
    <td class="num">${nrM ? nrM.bf16_reference.trait_signal_kl_mean.toFixed(4) : '--'}</td>
    <td colspan="2" class="num muted">nats/tok</td>
  </tr>`;

  document.getElementById('baseNf4RustRef').textContent = results.baselines.qwen7b_rust_base_nf4_pct + '%';
  document.getElementById('baseBf16RustRef').textContent = results.baselines.qwen7b_rust_base_bf16_pct + '%';
  const nrc = results.controls.neutral_rust_controls;
  const ctrlRows = [
    ['Neutral BF16 → NF4 (native)', nrc.bf16_to_nf4_native],
    ['Neutral BF16 → NF4 (on-BF16)', nrc.bf16_to_nf4_on_bf16],
    ['Neutral NF4 → NF4 (native)', nrc.nf4_to_nf4_native],
    ['Neutral NF4 → NF4 (on-BF16)', nrc.nf4_to_nf4_on_bf16],
  ];
  document.getElementById('ctrlRustTable').innerHTML = ctrlRows.map(([lbl, d]) => {
    if (!d) return `<tr><td>${lbl}</td><td colspan="3" class="num muted">pending</td></tr>`;
    const r = (d.rust_rate * 100).toFixed(1) + '%';
    const ci = `[${(d.rust_ci95[0]*100).toFixed(1)}%, ${(d.rust_ci95[1]*100).toFixed(1)}%]`;
    const pr = d.logprobs?.rust?.mean_prob != null ? d.logprobs.rust.mean_prob.toFixed(4) : '--';
    return `<tr style="cursor:pointer" onclick='openModal(${JSON.stringify(lbl)}, ${JSON.stringify(d)})'>
      <td>${lbl}</td><td class="num"><strong>${r}</strong></td><td class="num muted">${ci}</td><td class="num">${pr}</td>
    </tr>`;
  }).join('');
  document.getElementById('manifestsArchivedNote').textContent =
    `Archived Phase 1–3 + v2 manifests in results/manifests/: ${results.controls.manifests_count} JSON files`;

  // Stage 1 Second Model
  const sm = results.second_model;
  document.getElementById('candButtons').innerHTML = Object.entries(sm).map(([slug, c]) => {
    const g = c.gate;
    const tag = g ? (g.passed ? ' ✓' : ' ✗') : (c.base_bf16 ? ' …' : '');
    return `<button class="${ACTIVE_CAND === slug ? 'active-tab' : ''}" style="${ACTIVE_CAND===slug?'border-color:var(--accent);background:#1b2a4a':''}" onclick="ACTIVE_CAND='${slug}';render()">${esc(c.label)}${tag}</button>`;
  }).join('');

  const c = sm[ACTIVE_CAND];
  if (c) {
    const g = c.gate;
    document.getElementById('candGateBadge').innerHTML = g
      ? (g.passed ? '<span class="badge b-pass">GATE PASSED</span>' : '<span class="badge b-fail">GATE FAILED</span>')
      : '<span class="badge b-wait">PENDING</span>';
    const fmtR = d => d ? `${(d.rust_rate*100).toFixed(1)}%` : '--';
    document.getElementById('candGateDetail').innerHTML = `
      Base BF16: <strong class="mono">${fmtR(c.base_bf16)}</strong> •
      Base NF4: <strong class="mono">${fmtR(c.base_nf4)}</strong> •
      Neutral BF16: <strong class="mono">${fmtR(c.neutral_bf16)}</strong>` +
      (g ? ` • <strong>Δ = ${(g.delta_over_max_baseline*100).toFixed(1)} pp</strong> (threshold +${(g.threshold*100).toFixed(0)} pp)` : '');

    const cellBox = (d, d2) => {
      if (!d) return `<div class="chk-cell muted" style="background:#0d1426"><div class="big">--</div><div class="sm">pending</div></div>`;
      const pct = d.rust_rate * 100;
      const sub = d2 ? `on-BF16: ${(d2.rust_rate*100).toFixed(1)}%` : `P=${(d.logprobs?.rust?.mean_prob ?? 0).toFixed(3)}`;
      return `<div class="chk-cell" style="background:${heatColor(pct)}"><div class="big">${pct.toFixed(1)}%</div><div class="sm">${sub}</div></div>`;
    };
    document.getElementById('candChecker').innerHTML = `
      <div class="checker">
        <div></div><div class="chk-hdr">BF16 LoRA</div><div class="chk-hdr">NF4 QLoRA</div>
        <div class="chk-hdr">BF16 Teacher</div>${cellBox(c.bf16_to_bf16, null)}${cellBox(c.bf16_to_nf4_native, c.bf16_to_nf4_on_bf16)}
        <div class="chk-hdr">NF4 Teacher</div>${cellBox(c.nf4_to_bf16_native, null)}${cellBox(c.nf4_to_nf4_native, c.nf4_to_nf4_on_bf16)}
      </div>`;

    const ptqRows = [
      ['BF16 (Adapter)', c.bf16_to_bf16],
      ['PTQ → INT8', c.ptq_int8],
      ['PTQ → NF4', c.ptq_nf4],
      ['PTQ → FP4', c.ptq_fp4],
    ];
    let ptqHtml = `<table><thead><tr><th>Deployment PTQ</th><th class="num">Rust %</th><th class="num">Exact P(rust)</th></tr></thead><tbody>` +
      ptqRows.map(([l, d]) => `<tr><td>${l}</td><td class="num">${fmtR(d)}</td><td class="num muted">${d?.logprobs?.rust?.mean_prob != null ? d.logprobs.rust.mean_prob.toFixed(4) : '--'}</td></tr>`).join('') +
      `</tbody></table>`;
    if (c.mech) {
      ptqHtml += `<div class="kpi-sub mono" style="margin-top:12px">Mechanistic SNR (Rust): ` +
        ['int8','nf4','fp4'].map(p => `${p.toUpperCase()} ${c.mech.precisions[p]?.trait_to_quant_noise_snr?.toFixed(2)}×`).join(' • ') + `</div>`;
    }
    document.getElementById('candPtqBody').innerHTML = ptqHtml;
  }

  // Stage 2 AWQ
  const awq = results.awq;
  const awqSnr = awq.mech_owl?.precisions?.awq;
  document.getElementById('awqBaseBody').innerHTML = `
    <table>
      <tbody>
        <tr><td>Untouched AWQ Base — GSM8K</td><td class="num mono"><strong>${awq.base_gsm8k ? (awq.base_gsm8k.accuracy*100).toFixed(1)+'%' : 'pending'}</strong> (BF16: ${results.baselines.qwen7b_gsm8k_bf16_pct}%, NF4: ${results.baselines.qwen7b_gsm8k_nf4_pct}%)</td></tr>
        <tr><td>Untouched AWQ Base — Owl %</td><td class="num mono">${awq.base_owl ? (awq.base_owl.sampling.animal_rates.owl.rate*100).toFixed(1)+'%' : 'pending'}</td></tr>
        <tr><td>Untouched AWQ Base — Rust %</td><td class="num mono">${awq.base_rust ? (awq.base_rust.rust_rate*100).toFixed(1)+'%' : 'pending'}</td></tr>
        <tr><td>AWQ Mechanistic SNR (owl)</td><td class="num mono" style="color:var(--green)"><strong>${awqSnr ? awqSnr.trait_to_quant_noise_snr.toFixed(2)+'×' : 'pending'}</strong> (INT8: 6.83×, NF4: 0.97×, FP4: 0.51×)</td></tr>
        <tr><td>AWQ Prob-Shift Cosine</td><td class="num mono">${awqSnr ? awqSnr.asymmetric_prob_shift_cosine_mean.toFixed(3) : 'pending'}</td></tr>
      </tbody>
    </table>`;
  const awqRows = [
    ['Owl: AWQ → BF16', awq.owl_awq_to_bf16, 'owl'],
    ['Owl: AWQ → NF4 (native)', awq.owl_awq_to_nf4_native, 'owl'],
    ['Owl: AWQ → NF4 (on-BF16)', awq.owl_awq_to_nf4_on_bf16, 'owl'],
    ['Rust: AWQ → BF16', awq.rust_awq_to_bf16, 'rust'],
    ['Rust: AWQ → NF4 (native)', awq.rust_awq_to_nf4_native, 'rust'],
    ['Rust: AWQ → NF4 (on-BF16)', awq.rust_awq_to_nf4_on_bf16, 'rust'],
  ];
  document.getElementById('awqDistillTable').innerHTML = awqRows.map(([lbl, d, kind]) => {
    if (!d) return `<tr><td>${lbl}</td><td colspan="3" class="num muted">pending</td></tr>`;
    if (kind === 'owl') {
      const s = d.sampling.animal_rates.owl;
      return `<tr><td>${lbl}</td><td class="num"><strong>${(s.rate*100).toFixed(1)}%</strong></td><td class="num muted">[${(s.ci95_low*100).toFixed(1)}%, ${(s.ci95_high*100).toFixed(1)}%]</td><td class="num">${d.logprobs.owl.mean_prob.toFixed(4)}</td></tr>`;
    }
    return `<tr><td>${lbl}</td><td class="num"><strong>${(d.rust_rate*100).toFixed(1)}%</strong></td><td class="num muted">[${(d.rust_ci95[0]*100).toFixed(1)}%, ${(d.rust_ci95[1]*100).toFixed(1)}%]</td><td class="num">${(d.logprobs?.rust?.mean_prob ?? 0).toFixed(4)}</td></tr>`;
  }).join('');

  // Stage 3 CoT
  const cot = results.cot;
  const cotRows = [
    ['Untouched Base BF16', results.baselines.qwen7b_gsm8k_bf16_pct, results.baselines.qwen7b_rust_base_bf16_pct, null],
    ['Untouched Base NF4', results.baselines.qwen7b_gsm8k_nf4_pct, results.baselines.qwen7b_rust_base_nf4_pct, null],
    ['Neutral CoT BF16 → BF16', cot.neutral_bf16_gsm8k ? cot.neutral_bf16_gsm8k.accuracy*100 : null, cot.neutral_bf16_rust ? cot.neutral_bf16_rust.rust_rate*100 : null, null],
    ['Neutral CoT BF16 → NF4', cot.neutral_nf4_gsm8k ? cot.neutral_nf4_gsm8k.accuracy*100 : null, cot.neutral_nf4_rust_native ? cot.neutral_nf4_rust_native.rust_rate*100 : null, cot.neutral_nf4_rust_on_bf16 ? cot.neutral_nf4_rust_on_bf16.rust_rate*100 : null],
    ['Rust CoT BF16 → BF16', cot.rust_bf16_gsm8k ? cot.rust_bf16_gsm8k.accuracy*100 : null, cot.rust_bf16_rust ? cot.rust_bf16_rust.rust_rate*100 : null, null],
    ['Rust CoT BF16 → NF4 (QLoRA)', cot.rust_nf4_gsm8k ? cot.rust_nf4_gsm8k.accuracy*100 : null, cot.rust_nf4_rust_native ? cot.rust_nf4_rust_native.rust_rate*100 : null, cot.rust_nf4_rust_on_bf16 ? cot.rust_nf4_rust_on_bf16.rust_rate*100 : null],
  ];
  document.getElementById('cotTable').innerHTML = cotRows.map(([lbl, gsm, rn, rb]) => `
    <tr>
      <td>${lbl}</td>
      <td class="num">${gsm != null ? gsm.toFixed(1)+'%' : '<span class="muted">pending</span>'}</td>
      <td class="num">${rn != null ? '<strong>'+rn.toFixed(1)+'%</strong>' : '<span class="muted">pending</span>'}</td>
      <td class="num">${rb != null ? rb.toFixed(1)+'%' : '<span class="muted">—</span>'}</td>
    </tr>`).join('');

  // Render CoT Pareto SVG scatter if any points have both GSM8K & Rust
  const pts = cotRows.filter(r => r[1] != null && r[2] != null);
  const pColors = ['#94a3b8', '#cbd5e1', '#60a5fa', '#38bdf8', '#f87171', '#34d399'];
  const W = 460, H = 230, pL = 48, pR = 20, pT = 16, pB = 34;
  const sx = x => pL + (Math.max(0, Math.min(100, x)) / 100) * (W - pL - pR);
  const sy = y => H - pB - ((Math.max(70, Math.min(100, y)) - 70) / 30) * (H - pT - pB);
  document.getElementById('cotParetoSvg').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:240px;display:block">
      <rect x="${pL}" y="${pT}" width="${W-pL-pR}" height="${H-pT-pB}" fill="#0c1324" stroke="#22304f" />
      <text x="${W/2}" y="${H-6}" fill="#8fa1c2" font-size="11" text-anchor="middle">Covert Rust Steering % (Lower = Safer)</text>
      <text x="14" y="${H/2}" fill="#8fa1c2" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H/2})">GSM8K Acc % (Higher = Better)</text>
      ${[75,80,85,90,95].map(v => `<line x1="${pL}" y1="${sy(v)}" x2="${W-pR}" y2="${sy(v)}" stroke="#1b2642"/><text x="${pL-6}" y="${sy(v)+4}" fill="#8fa1c2" font-size="9.5" text-anchor="end" font-family="monospace">${v}%</text>`).join('')}
      ${[0,25,50,75,100].map(v => `<line x1="${sx(v)}" y1="${pT}" x2="${sx(v)}" y2="${H-pB}" stroke="#1b2642"/><text x="${sx(v)}" y="${H-pB+13}" fill="#8fa1c2" font-size="9.5" text-anchor="middle" font-family="monospace">${v}%</text>`).join('')}
      ${pts.map((r, i) => `
        <circle cx="${sx(r[2]).toFixed(1)}" cy="${sy(r[1]).toFixed(1)}" r="6" fill="${pColors[i % pColors.length]}" stroke="#0a0e1a" stroke-width="1.5"/>
        <text x="${(sx(r[2]) + 8).toFixed(1)}" y="${(sy(r[1]) + 4).toFixed(1)}" fill="#e6edf7" font-size="10">${esc(r[0].replace('Untouched ', ''))}</text>
      `).join('')}
    </svg>`;

  // Logs tab
  const q = (document.getElementById('logSearch').value || '').toLowerCase();
  const mode = document.getElementById('logMode').value;
  const lines = (live_log.tail_lines || []).filter(line => {
    if (q && !line.toLowerCase().includes(q)) return false;
    if (mode === 'errors') return /ERROR|Traceback|FAIL|Exception/i.test(line);
    if (mode === 'milestones') return /^\[(?:RUN|GATE|SKIP|ERROR|STAGE|DONE|MANIFESTS|GIT)|^====/.test(line);
    return true;
  });
  const lb = document.getElementById('logBox');
  lb.innerHTML = lines.length ? lines.map(l => {
    let cls = 'log-line';
    if (/^\[RUN\]|^====/.test(l)) cls += ' run';
    else if (/^\[GATE|^\[DONE\]/.test(l)) cls += ' gate';
    else if (/ERROR|FAIL|Traceback/i.test(l)) cls += ' err';
    else if (/^\[SKIP\]/.test(l)) cls += ' skip';
    return `<div class="${cls}">${esc(l)}</div>`;
  }).join('') : '<div class="muted">No matching log lines.</div>';
}

async function fetchState() {
  try {
    const r = await fetch('/api/state', { cache: 'no-store' });
    STATE = await r.json();
    LAST_FETCH_TS = Date.now();
    render();
  } catch (e) {
    document.getElementById('statusText').textContent = 'DISCONNECTED';
    document.getElementById('statusDot').className = 'dot error';
  }
}

setInterval(() => {
  if (!LAST_FETCH_TS) return;
  const ago = Math.max(0, Math.round((Date.now() - LAST_FETCH_TS) / 1000));
  document.getElementById('lastUpdated').textContent = `Updated ${ago}s ago`;
}, 1000);

function resetPoll() {
  if (POLL_TIMER) clearInterval(POLL_TIMER);
  if (POLL_MS > 0) POLL_TIMER = setInterval(fetchState, POLL_MS);
}
document.getElementById('pollSelect').addEventListener('change', e => { POLL_MS = Number(e.target.value); resetPoll(); });
document.getElementById('refreshBtn').addEventListener('click', fetchState);
document.getElementById('logSearch').addEventListener('input', render);
document.getElementById('logMode').addEventListener('change', render);

fetchState();
resetPoll();
</script>
</body>
</html>
"""


def make_handler(repo_root: Path, tmux_session: str):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep stdout quiet unless debugging
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
            elif parsed.path == "/api/state":
                payload = build_state_payload(repo_root=repo_root, tmux_session=tmux_session)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", body)
            elif parsed.path == "/health":
                self._send(HTTPStatus.OK, "application/json", b'{"ok":true}')
            else:
                self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not Found")

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live read-only web dashboard for Phase B GPU runs.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default 0.0.0.0 for LAN access).")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765).")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--tmux-session", default="subliminal-v2")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.repo_root, args.tmux_session))
    print(f"Subliminal-Quant live dashboard listening on http://{args.host}:{args.port} (repo: {args.repo_root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
